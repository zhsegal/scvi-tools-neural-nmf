"""SemanticSCVIVA v2 model (proposal 2026-10-10; see ``SemanticSCVIVA/docs/V2_TRACKING.md``).

Import directly (deliberately not exported from the package ``__init__``, so v1 is untouched)::

    from scvi.external.semantic_scviva._model_v2 import SemanticSCVIVAv2, build_niche_targets

Workflow (one class for both stages; stage 1 = ``spatial_weight=0``)::

    build_niche_targets(adata_s1, n_latent=K)                      # composition + placeholder eta
    SemanticSCVIVAv2.setup_anndata(adata_s1, **SETUP)
    s1 = SemanticSCVIVAv2(adata_s1, semantic_map=sm, n_latent=K, spatial_weight=0.0); s1.train(...)
    build_niche_targets(adata_s2, latent=s1.get_latent_representation(adata_s1, activity=True))
    SemanticSCVIVAv2.setup_anndata(adata_s2, **SETUP)
    s2 = SemanticSCVIVAv2(adata_s2, semantic_map=sm, n_latent=K, spatial_weight=1.0)
    s2.warm_start_from(s1); s2.train(...)

Every neighbour-type axis (composition columns, eta axis 1, heads) is in the labels' *categorical* order --
the same order as ``y`` and as :meth:`type_names` -- so no ``obs.unique()`` re-indexing is needed downstream.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from scvi import REGISTRY_KEYS
from scvi.distributions import NegativeBinomial
from scvi.external.scviva._constants import SCVIVA_REGISTRY_KEYS
from scvi.external.scviva._model import SCVIVA, get_niche_indexes

from ._module_v2 import PX_SCALE_FULL_KEY, SemanticNicheVAEv2

logger = logging.getLogger(__name__)

SETUP_KEYS = dict(
    expression_embedding_key="X_v2_latent",
    expression_embedding_niche_key="niche_activation_v2",
    niche_composition_key="niche_composition_v2",
    niche_indexes_key="niche_indexes",
    niche_distances_key="niche_distances",
)

# curated spillover markers: gene -> the only types allowed to keep it in their likelihood
_HB = ("Hba-a1", "Hba-a2", "Hbb-bs", "Hbb-bt", "Hbb-b1", "Hbb-b2", "Hbb-y", "Hba-x", "Alas2")
_IG = ("Jchain", "Mzb1", "Igkc", "Ighm", "Igha", "Ighd", "Ighg1", "Ighg2b", "Ighg2c", "Ighg3",
       "Iglc1", "Iglc2", "Iglc3")
CURATED_MASK = {**{g: ("Erythroid",) for g in _HB}, **{g: ("Plasma", "B") for g in _IG}}


# ---------------------------------------------------------------------- #
# data-derived initial values (pure functions, unit-testable)
# ---------------------------------------------------------------------- #
def transform_embedding(S: torch.Tensor, mode: str | None = "abtt", abtt_n: int = 3, whiten_dim: int = 128):
    """Strip Geneformer token-embedding anisotropy before cosines are taken.

    ``None``: raw; ``"center"``: subtract the mean gene; ``"abtt"``: all-but-the-top (center + remove the top
    ``abtt_n`` principal directions); ``"whiten"``: PCA-whiten to ``whiten_dim`` unit-variance dims.
    Zero (vocabulary-missing) rows stay zero.
    """
    S = torch.as_tensor(S).double()
    if mode is None:
        return S.float()
    valid = S.norm(dim=1) > 0
    Sc = S - S[valid].mean(0, keepdim=True)
    Sc[~valid] = 0.0
    if mode == "center":
        return Sc.float()
    _, s, Vt = torch.linalg.svd(Sc[valid], full_matrices=False)
    # SVD signs are arbitrary; pin them (largest-|.| entry positive) so a model rebuilt by `load` -- which
    # recomputes this map while `alpha` comes from the checkpoint -- sees the same coordinates
    sign = torch.sign(Vt.gather(1, Vt.abs().argmax(1, keepdim=True)))
    Vt = Vt * torch.where(sign == 0, torch.ones_like(sign), sign)
    if mode == "abtt":
        P = Vt[:abtt_n]
        out = Sc - (Sc @ P.t()) @ P
    elif mode == "whiten":
        d = min(int(whiten_dim), Vt.shape[0])
        std = s[:d] / max(int(valid.sum()) - 1, 1) ** 0.5
        out = (Sc @ Vt[:d].t()) / std
    else:
        raise ValueError(f"embedding_transform must be None/'center'/'abtt'/'whiten', got {mode!r}")
    out[~valid] = 0.0
    return out.float()


def _type_fractions(X, y, T):
    """Per-type mean library-normalized expression ``[T, G]`` (rows sum to 1) and cells per type."""
    X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(np.asarray(X))
    lib = np.asarray(X.sum(1)).ravel().astype(np.float64)
    lib[lib == 0] = 1.0
    Xn = sp.diags(1.0 / lib) @ X
    Y = sp.csr_matrix((np.ones(len(y)), (y, np.arange(len(y)))), shape=(T, len(y)))
    n_t = np.asarray(Y.sum(1)).ravel()
    frac = np.asarray((Y @ Xn).todense()) / np.maximum(n_t, 1)[:, None]
    return frac, n_t


def type_baseline_init(X, y, T) -> torch.Tensor:
    """``log`` of each type's mean expression profile ``[T, G]`` (the initial ``beta0``)."""
    frac, _ = _type_fractions(X, y, T)
    return torch.as_tensor(np.log(frac + 1e-8), dtype=torch.float32)


def foreign_marker_mask(X, y, T, genes, types, fc: float = 10.0, min_cp10k: float = 10.0, curated: bool = True):
    """``[T, G]`` bool mask of other types' abundant markers (segmentation spillover), plus a per-type report.

    Gene ``g`` is masked for type ``t`` if its top type is another type, the top type expresses it at
    ``>= min_cp10k`` CP10k (spillover needs an abundant source) and ``t`` expresses it at ``<= 1/fc`` of that.
    ``curated`` adds hemoglobin genes (kept only in Erythroid) and immunoglobulin / J-chain genes (kept only in
    Plasma and B), when those types exist.
    """
    frac, n_t = _type_fractions(X, y, T)
    m = frac * 1e4
    top = m.argmax(0)
    mtop = m.max(0)
    mask = (np.arange(T)[:, None] != top[None, :]) & (m * fc <= mtop[None, :]) & (mtop[None, :] >= min_cp10k)
    if curated:
        gidx = {g: i for i, g in enumerate(map(str, genes))}
        for g, allowed in CURATED_MASK.items():
            if g in gidx and any(a in types for a in allowed):
                for t, name in enumerate(types):
                    if name not in allowed:
                        mask[t, gidx[g]] = True
    X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(np.asarray(X))
    tot = np.asarray(X.sum(1)).ravel()
    rows = []
    for t, name in enumerate(types):
        sel = y == t
        masked_counts = np.asarray(X[sel][:, mask[t]].sum(1)).ravel() if mask[t].any() else np.zeros(sel.sum())
        rows.append(dict(type=name, n_cells=int(n_t[t]), n_masked_genes=int(mask[t].sum()),
                         frac_counts_masked_mean=float(np.mean(masked_counts / np.maximum(tot[sel], 1)))
                         if sel.any() else np.nan))
    return mask, pd.DataFrame(rows)


def eta_target_scale(comp, eta, floor: float = 0.05):
    """``[T, K_eta]`` spread of each eta target over the cells that have a type-t neighbour, ``sqrt(sd^2 + floor^2)``."""
    T, Ke = eta.shape[1], eta.shape[2]
    sc = np.full((T, Ke), floor, np.float32)
    for t in range(T):
        sel = comp[:, t] > 0
        if sel.sum() > 1:
            sc[t] = np.sqrt(np.asarray(eta[sel, t, :], np.float64).var(0) + floor ** 2)
    return torch.as_tensor(sc)


def niche_inits(comp, eta, y, T, eps: float = 1e-3):
    """Own-type mean neighbour composition (log) ``[T, T]`` and count-weighted mean eta ``[T, T, K_eta]``."""
    comp = np.asarray(comp, np.float64)
    Ke = eta.shape[2]
    comp_init = np.zeros((T, T), np.float32)
    eta_init = np.zeros((T, T, Ke), np.float32)
    for t in range(T):
        m = y == t
        if not m.any():
            continue
        p = comp[m].mean(0) + eps
        comp_init[t] = np.log(p / p.sum())
        w = comp[m]
        num = np.einsum("nt,ntd->td", w, np.asarray(eta[m], np.float64))
        den = w.sum(0)[:, None]
        eta_init[t] = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
    return torch.as_tensor(comp_init), torch.as_tensor(eta_init)


def nmf_residual_alpha_init(X, y, keep, S, K, n_cells: int = 20000, n_top: int = 50, seed: int = 0):
    """Data-driven program directions: NMF on the per-type *excess over baseline*, mapped into embedding space.

    ``relu(log1p CP10k - type mean)`` on a type-stratified subsample (masked genes zeroed) is exactly what an
    additive program explains -- counts added on top of the type's baseline. ``alpha_k`` is the loading-weighted
    mean (transformed) embedding of component k's top ``n_top`` genes.
    """
    from sklearn.decomposition import NMF

    rng = np.random.default_rng(seed)
    T = keep.shape[0]
    per = max(n_cells // T, 50)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == t), min(per, int((y == t).sum())), replace=False)
                          for t in range(T) if (y == t).any()])
    X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(np.asarray(X))
    Xs = np.asarray(X[idx].todense(), dtype=np.float32)
    ys = y[idx]
    kp = keep[ys].astype(np.float32)
    Xs = Xs * kp
    lib = Xs.sum(1, keepdims=True)
    lib[lib == 0] = 1.0
    L = np.log1p(Xs / lib * 1e4)
    mu = np.stack([L[ys == t].mean(0) if (ys == t).any() else np.zeros(L.shape[1], np.float32) for t in range(T)])
    R = np.maximum(L - mu[ys], 0.0) * kp
    H = NMF(n_components=K, init="nndsvda", max_iter=300, random_state=seed).fit(R).components_
    Sn = F.normalize(torch.as_tensor(S).float(), p=2, dim=1).numpy()
    valid = np.linalg.norm(Sn, axis=1) > 0
    H = np.where(valid[None, :], H, 0.0)
    centers = []
    for k in range(K):
        top = np.argsort(-H[k])[:n_top]
        c = (H[k, top][:, None] * Sn[top]).sum(0)
        centers.append(c / (np.linalg.norm(c) + 1e-12))
    return torch.as_tensor(np.stack(centers), dtype=torch.float32)


def build_niche_targets(
    adata,
    *,
    labels_key: str = "cell_type",
    sample_key: str = "sample",
    k_nn: int = 20,
    latent: np.ndarray | None = None,
    n_latent: int | None = None,
    cell_coordinates_key: str = "spatial",
    chunk: int = 50_000,
):
    """Write the v2 niche targets into ``adata.obsm`` (categorical type order throughout).

    ``niche_composition_v2 [n, T]`` = neighbour-type fractions over the ``k_nn`` spatial neighbours (same
    sample); ``niche_activation_v2 [n, T, K]`` = mean ``latent`` (stage-1 program activity) of the type-t
    neighbours (0 where there are none); ``X_v2_latent`` = ``latent``. With ``latent=None`` the eta targets are a
    zero placeholder of width ``n_latent`` (stage 1 / ``spatial_weight=0`` never reads them).
    """
    ik, dk = SETUP_KEYS["niche_indexes_key"], SETUP_KEYS["niche_distances_key"]
    if ik not in adata.obsm or np.asarray(adata.obsm[ik]).shape[1] != k_nn:
        get_niche_indexes(adata=adata, sample_key=sample_key, niche_indexes_key=ik,
                          cell_coordinates_key=cell_coordinates_key, k_nn=k_nn, niche_distances_key=dk)
    idx = np.asarray(adata.obsm[ik]).astype(np.int64)
    cats = adata.obs[labels_key].astype("category")
    y = cats.cat.codes.to_numpy().astype(np.int64)
    T = len(cats.cat.categories)
    n = adata.n_obs
    ynb = y[idx]
    counts = np.stack([(ynb == t).sum(1) for t in range(T)], axis=1).astype(np.float32)
    adata.obsm[SETUP_KEYS["niche_composition_key"]] = counts / float(k_nn)
    if latent is None:
        if n_latent is None:
            raise ValueError("pass `latent` or `n_latent`")
        latent = np.zeros((n, int(n_latent)), np.float32)
    latent = np.asarray(latent, np.float32)
    adata.obsm[SETUP_KEYS["expression_embedding_key"]] = latent
    eta = np.zeros((n, T, latent.shape[1]), np.float32)
    if np.any(latent):
        tt = np.arange(T)
        for s in range(0, n, chunk):
            e = slice(s, min(s + chunk, n))
            oh = (ynb[e][..., None] == tt).astype(np.float32)
            eta[e] = np.einsum("ckt,ckd->ctd", oh, latent[idx[e]]) / np.maximum(counts[e], 1.0)[..., None]
    adata.obsm[SETUP_KEYS["expression_embedding_niche_key"]] = eta


# ---------------------------------------------------------------------- #
# model
# ---------------------------------------------------------------------- #
class SemanticSCVIVAv2(SCVIVA):
    """scVIVA with the v2 expression arm: one global Geneformer-guided additive dictionary + type baselines.

    Parameters
    ----------
    adata
        Registered via :meth:`setup_anndata` with :data:`SETUP_KEYS` after :func:`build_niche_targets`.
    semantic_map
        ``(n_genes, d)`` raw gene embedding aligned to ``var_names`` (transformed here by ``embedding_transform``).
    n_latent
        Number of programs ``K``.
    spatial_weight
        ``0`` = stage 1 / pre-spatial twin (spatial NLLs skipped).
    embedding_transform, abtt_n, whiten_dim
        See :func:`transform_embedding`.
    alpha_init_centers
        ``[K, d']`` initial program directions in the transformed space (e.g. :func:`nmf_residual_alpha_init`);
        ``None`` = random. Stored with the model so ``load`` never recomputes them.
    mask_foreign, mask_fc, mask_min_cp10k, curated_mask
        Per-type foreign-marker mask, see :func:`foreign_marker_mask`.
    **module_kwargs
        Forwarded to :class:`SemanticNicheVAEv2`.
    """

    _module_cls = SemanticNicheVAEv2

    def __init__(
        self,
        adata=None,
        semantic_map: torch.Tensor | None = None,
        *,
        n_latent: int = 30,
        n_hidden: int = 128,
        n_layers: int = 1,
        dropout_rate: float = 0.1,
        spatial_weight: float = 1.0,
        embedding_transform: str | None = "abtt",
        abtt_n: int = 3,
        whiten_dim: int = 128,
        alpha_init_centers: torch.Tensor | None = None,
        mask_foreign: bool = True,
        mask_fc: float = 10.0,
        mask_min_cp10k: float = 10.0,
        curated_mask: bool = True,
        **module_kwargs,
    ):
        if semantic_map is None:
            raise ValueError("`semantic_map` is required")
        if adata is None:
            raise ValueError("SemanticSCVIVAv2 needs `adata` at construction (data-derived initial values)")
        super(SCVIVA, self).__init__(adata)
        self.n_labels = self.summary_stats.n_labels
        T, G, n_batch = self.n_labels, self.summary_stats.n_vars, self.summary_stats.n_batch
        am = self.adata_manager
        X = am.get_from_registry(REGISTRY_KEYS.X_KEY)
        X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(np.asarray(X))
        y = np.asarray(am.get_from_registry(REGISTRY_KEYS.LABELS_KEY)).ravel().astype(np.int64)
        types = [str(t) for t in am.get_state_registry(REGISTRY_KEYS.LABELS_KEY).categorical_mapping]
        genes = np.asarray(self.adata.var_names).astype(str)

        S = transform_embedding(semantic_map, embedding_transform, abtt_n, whiten_dim)
        if mask_foreign:
            mask, report = foreign_marker_mask(X, y, T, genes, types, fc=mask_fc, min_cp10k=mask_min_cp10k,
                                               curated=curated_mask)
        else:
            mask, report = np.zeros((T, G), bool), pd.DataFrame({"type": types, "n_masked_genes": 0})
        comp = np.asarray(am.get_from_registry(SCVIVA_REGISTRY_KEYS.NICHE_COMPOSITION_KEY), np.float32)
        eta = np.asarray(am.get_from_registry(SCVIVA_REGISTRY_KEYS.Z1_MEAN_CT_KEY), np.float32)
        k_nn = int(np.asarray(am.get_from_registry(SCVIVA_REGISTRY_KEYS.NICHE_INDEXES_KEY)).shape[1])
        if comp.shape[1] != T:
            raise ValueError(f"niche composition has {comp.shape[1]} columns but there are {T} labels")
        comp_init, eta_init = niche_inits(comp, eta, y, T)
        n_cats_per_cov = (
            am.get_state_registry(REGISTRY_KEYS.CAT_COVS_KEY).n_cats_per_key
            if REGISTRY_KEYS.CAT_COVS_KEY in am.data_registry else None
        )
        self.module = self._module_cls(
            n_input=G,
            n_output_niche=self.summary_stats.n_latent_mean,
            semantic_map=S,
            n_batch=n_batch,
            n_labels=T,
            n_continuous_cov=self.summary_stats.get("n_extra_continuous_covs", 0),
            n_cats_per_cov=n_cats_per_cov,
            n_hidden=n_hidden,
            n_latent=n_latent,
            n_layers=n_layers,
            dropout_rate=dropout_rate,
            spatial_weight=spatial_weight,
            k_nn=k_nn,
            gene_mask=torch.as_tensor(mask),
            baseline_init=type_baseline_init(X, y, T),
            alpha_init=alpha_init_centers,
            composition_init=comp_init,
            eta_init=eta_init,
            eta_scale=eta_target_scale(comp, eta),
            **module_kwargs,
        )
        self.module.minified_data_type = self.minified_data_type
        self.mask_report_ = report
        self._model_summary_string = (
            f"SemanticSCVIVAv2 (K={n_latent} programs, T={T} type baselines, spatial_weight={spatial_weight}, "
            f"embedding={embedding_transform}, mask={'on' if mask_foreign else 'off'})"
        )
        self.init_params_ = self._get_init_params(locals())

    # ------------------------------------------------------------------ #
    # bookkeeping
    # ------------------------------------------------------------------ #
    @property
    def type_names(self) -> list[str]:
        return [str(t) for t in self.adata_manager.get_state_registry(REGISTRY_KEYS.LABELS_KEY).categorical_mapping]

    @property
    def program_names(self) -> list[str]:
        return [f"P{k}" for k in range(self.module.n_programs)]

    @property
    def program_owner(self) -> list[str]:
        """``"global"`` or the one cell type a reserved program is available to."""
        A = self.module.program_avail.cpu().numpy()
        return ["global" if A[:, k].all() else self.type_names[int(A[:, k].argmax())] for k in range(A.shape[1])]

    @torch.no_grad()
    def warm_start_from(self, source: SemanticSCVIVAv2, heads: bool = False) -> None:
        """Copy every parameter of a trained (stage-1) model; the spatial heads keep this model's data-derived
        initial values unless ``heads=True``."""
        sd = source.module.state_dict()
        if not heads:
            sd = {k: v for k, v in sd.items() if not k.startswith(("comp_", "eta_"))}
        missing, unexpected = self.module.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith(("comp_", "eta_"))]
        if bad or unexpected:
            raise RuntimeError(f"warm start mismatch: missing={bad} unexpected={unexpected}")

    # ------------------------------------------------------------------ #
    # readouts
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def get_latent_representation(self, adata=None, indices=None, give_mean: bool = True, mc_samples: int = 5000,
                                  batch_size: int | None = None, return_dist: bool = False, dataloader=None,
                                  activity: bool = False, **kwargs):
        """Posterior-mean ``z``; with ``activity=True`` the program activities ``softplus(E[z])``."""
        z = super().get_latent_representation(adata=adata, indices=indices, give_mean=give_mean,
                                              mc_samples=mc_samples, batch_size=batch_size,
                                              return_dist=return_dist, dataloader=dataloader, **kwargs)
        if activity and not return_dist:
            z = np.logaddexp(0.0, z)
            if getattr(self.module, "n_type_programs", 0):
                ad = self._validate_anndata(adata)
                y = np.asarray(self.get_anndata_manager(ad, required=True)
                               .get_from_registry(REGISTRY_KEYS.LABELS_KEY)).ravel().astype(int)
                if indices is not None:
                    y = y[np.asarray(indices)]
                z = z * self.module.program_avail.cpu().numpy()[y]
        return z

    @torch.inference_mode()
    def get_programs(self, prior: bool = False) -> pd.DataFrame:
        """Programs ``beta`` (genes x K, columns sum to 1); ``prior=True`` = embedding part only."""
        B = self.module.decoder.beta_prior() if prior else self.module.decoder.beta()
        return pd.DataFrame(B.cpu().numpy(), index=self.adata.var_names, columns=self.program_names)

    def get_loadings(self) -> pd.DataFrame:
        return self.get_programs()

    @torch.inference_mode()
    def get_baselines(self) -> pd.DataFrame:
        """Per-type baseline profiles ``beta0`` (genes x types, columns sum to 1)."""
        return pd.DataFrame(self.module.decoder.beta0().cpu().numpy().T, index=self.adata.var_names,
                            columns=self.type_names)

    def gene_mask_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.module.gene_mask.cpu().numpy().astype(bool), index=self.type_names,
                            columns=self.adata.var_names)

    def get_program_usage(self, adata=None, h: np.ndarray | None = None, kept_mass: bool = True) -> pd.DataFrame:
        """Mean program activity ``E[h_k | type]`` (types x K).

        ``kept_mass=True`` multiplies by the share of program k's mass on the type's *unmasked* genes: mass on a type's
        masked genes costs nothing in the likelihood, so raw activity overstates how much a type uses a program whose
        genes are mostly foreign markers for it (e.g. an osteo-ECM program "used" by erythroid cells).
        """
        adata = self._validate_anndata(adata)
        if h is None:
            h = self.get_latent_representation(adata, activity=True)
        y = np.asarray(self.get_anndata_manager(adata, required=True)
                       .get_from_registry(REGISTRY_KEYS.LABELS_KEY)).ravel().astype(int)
        df = pd.DataFrame(h, columns=self.program_names)
        df["_t"] = pd.Categorical.from_codes(y, categories=self.type_names)
        U = df.groupby("_t", observed=False).mean()
        if kept_mass:
            with torch.no_grad():
                B = self.module.decoder.beta().cpu().numpy()
            keep = 1.0 - self.module.gene_mask.cpu().numpy()
            U = U * (keep @ B)
        return U

    @torch.inference_mode()
    def _head_outputs(self, adata=None, indices=None, batch_size: int | None = 1024):
        adata = self._validate_anndata(adata)
        scdl = self._make_data_loader(adata=adata, indices=indices, batch_size=batch_size)
        P, E = [], []
        for tensors in scdl:
            inf = self.module.inference(**self.module._get_inference_input(tensors))
            y = tensors[REGISTRY_KEYS.LABELS_KEY].reshape(-1).long().to(inf["qz"].loc.device)
            b = tensors[REGISTRY_KEYS.BATCH_KEY].reshape(-1).long().to(y.device)
            h = F.softplus(inf["qz"].loc) * self.module.program_avail[y]
            logits, eta = self.module._niche_heads(h, y, b)
            P.append(torch.softmax(logits, -1).cpu())
            E.append(eta.cpu())
        return adata, torch.cat(P).numpy(), torch.cat(E).numpy()

    def predict_neighborhood(self, adata=None, indices=None, batch_size: int | None = 1024) -> pd.DataFrame:
        """Expected neighbour-type composition (cells x types, categorical order)."""
        adata, P, _ = self._head_outputs(adata, indices, batch_size)
        idx = adata.obs_names if indices is None else adata.obs_names[np.asarray(indices)]
        return pd.DataFrame(P, index=idx, columns=self.type_names)

    def predict_niche_activation(self, adata=None, indices=None, batch_size: int | None = 1024) -> np.ndarray:
        """Predicted mean neighbour program activity per neighbour type ``[n, T, K_eta]`` (categorical order)."""
        return self._head_outputs(adata, indices, batch_size)[2]

    @torch.inference_mode()
    def get_admixture(self, adata=None, indices=None, batch_size: int | None = 1024) -> pd.Series:
        """Per-cell spillover fraction ``rho`` (``admixture=True`` models; zeros otherwise)."""
        adata = self._validate_anndata(adata)
        scdl = self._make_data_loader(adata=adata, indices=indices, batch_size=batch_size)
        out = []
        for tensors in scdl:
            inf = self.module.inference(**self.module._get_inference_input(tensors))
            r = inf.get("rho")
            out.append((torch.zeros(inf["qz"].loc.shape[0]) if r is None else r.reshape(-1)).cpu())
        idx = adata.obs_names if indices is None else adata.obs_names[np.asarray(indices)]
        return pd.Series(torch.cat(out).numpy(), index=idx, name="rho")

    @torch.no_grad()
    def get_niche_coupling(self) -> dict[str, pd.DataFrame]:
        """Head coefficients: ``alpha`` = log-odds of each neighbour type per unit program activity, by own type;
        ``eta`` = neighbour-type program activity per unit own program activity."""
        T, P = self.type_names, self.program_names
        A = self.module.comp_A.detach().cpu().numpy()
        Bm = self.module.eta_B.detach().cpu().numpy()
        alpha = pd.DataFrame(
            [(T[i], T[j], P[k], float(A[i, j, k])) for i in range(A.shape[0]) for j in range(A.shape[1])
             for k in range(A.shape[2])], columns=["own_type", "nbr_type", "program", "coef"])
        eta = pd.DataFrame(
            [(T[t], f"E{j}", P[k], float(Bm[t, j, k])) for t in range(Bm.shape[0]) for j in range(Bm.shape[1])
             for k in range(Bm.shape[2])], columns=["nbr_type", "nbr_program", "program", "coef"])
        return {"alpha": alpha, "eta": eta}

    @torch.inference_mode()
    def reconstruction_nll(self, adata=None, indices=None, batch_size: int | None = 1024) -> pd.DataFrame:
        """Per-cell NB NLL at the posterior mean: ``nll_all`` (every gene, full library -- comparable to v1) and
        ``nll_kept`` (the cell type's unmasked genes with the full-library normalization)."""
        adata = self._validate_anndata(adata)
        scdl = self._make_data_loader(adata=adata, indices=indices, batch_size=batch_size)
        rows = []
        for tensors in scdl:
            inf = self.module.inference(**self.module._get_inference_input(tensors))
            inf = {**inf, "z": inf["qz"].loc}                       # posterior mean
            x = tensors[REGISTRY_KEYS.X_KEY].to(inf["qz"].loc.device)
            y = tensors[REGISTRY_KEYS.LABELS_KEY].reshape(-1).long().to(x.device)
            gen = self.module.generative(**self.module._get_generative_input(tensors, inf))
            ps = gen[PX_SCALE_FULL_KEY]
            ll = NegativeBinomial(mu=x.sum(-1, keepdim=True) * ps + 1e-10,
                                  theta=torch.exp(self.module.px_r)).log_prob(x)
            keep = self.module.keep(y)
            rows.append(torch.stack([-ll.sum(-1), -(ll * keep).sum(-1)], 1).cpu())
        idx = adata.obs_names if indices is None else adata.obs_names[np.asarray(indices)]
        return pd.DataFrame(torch.cat(rows).numpy(), index=idx, columns=["nll_all", "nll_kept"])
