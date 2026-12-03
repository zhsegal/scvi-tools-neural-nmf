"""Single-cell-type SemanticSCVIVA ("ST", 2026-12): scVIVA on ONE cell type with a linear program decoder.

Import directly (not exported from the package ``__init__``)::

    from scvi.external.semantic_scviva._model_st import SemanticSCVIVAst, build_st_targets, make_alpha_init

Workflow::

    # all cells: plain scVI latent -> niche targets (categorical type order), then subset
    adata.obsm["X_scVI"] = scvi_model.get_latent_representation()
    build_st_targets(adata, labels_key="cell_type", sample_key="sample", k_nn=20)
    sub = adata[adata.obs["cell_type"] == "Monocyte"].copy()        # keeps all label categories
    SemanticSCVIVAst.setup_anndata(sub, labels_key="cell_type", sample_key="sample", batch_key="sample", **ST_SETUP)
    S_t = transform_embedding(semantic_map, "whiten", whiten_dim=64)
    a0 = make_alpha_init(sub.X, S_t, K, "kmeans_expr")
    pre = SemanticSCVIVAst(sub, semantic_map, n_latent=K, spatial_weight=0.0, alpha_init_centers=a0); pre.train(...)
    post = SemanticSCVIVAst(sub, semantic_map, n_latent=K, spatial_weight=10.0, alpha_init_centers=a0)
    post.warm_start_from(pre); post.train(...)

The spatial arms (alpha ``DirichletDecoder``, eta ``NicheDecoder``) and their losses are upstream scVIVA.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from scvi import REGISTRY_KEYS
from scvi.external.scviva._constants import SCVIVA_REGISTRY_KEYS
from scvi.external.scviva._model import SCVIVA, get_niche_indexes

from ._model_v2 import nmf_residual_alpha_init, transform_embedding, type_baseline_init
from ._module_st import HEAD_PREFIXES, NBR_KEY, RHO_KEY, SemanticNicheVAEst

logger = logging.getLogger(__name__)

ST_SETUP = dict(
    expression_embedding_key="X_scVI",
    expression_embedding_niche_key="niche_activation",
    niche_composition_key="niche_composition",
    niche_indexes_key="niche_indexes",
    niche_distances_key="niche_distances",
)


def build_st_targets(adata, *, labels_key: str = "cell_type", sample_key: str = "sample", k_nn: int = 20,
                     expression_embedding_key: str = "X_scVI", cell_coordinates_key: str = "spatial",
                     chunk: int = 50_000):
    """scVIVA's niche targets on ALL cells, with the neighbour-type axis in the labels' categorical order.

    Same quantities as ``SCVIVA.preprocessing_anndata`` (alpha = neighbour-type fractions over the ``k_nn`` spatial
    neighbours of the same sample; eta = mean stage-1 latent of the type-t neighbours, 0 where there are none), but
    upstream orders the type axis by ``obs[labels_key].unique()``, which no longer matches after subsetting.
    Writes ``obsm`` keys of :data:`ST_SETUP` and ``uns["st_type_order"]``.
    """
    ik, dk = ST_SETUP["niche_indexes_key"], ST_SETUP["niche_distances_key"]
    get_niche_indexes(adata=adata, sample_key=sample_key, niche_indexes_key=ik,
                      cell_coordinates_key=cell_coordinates_key, k_nn=k_nn, niche_distances_key=dk)
    idx = np.asarray(adata.obsm[ik]).astype(np.int64)
    cats = adata.obs[labels_key].astype("category")
    y = cats.cat.codes.to_numpy().astype(np.int64)
    types = [str(c) for c in cats.cat.categories]
    T, n = len(types), adata.n_obs
    ynb = y[idx]
    counts = np.stack([(ynb == t).sum(1) for t in range(T)], axis=1).astype(np.float32)
    adata.obsm[ST_SETUP["niche_composition_key"]] = pd.DataFrame(counts / float(k_nn), index=adata.obs_names,
                                                                columns=types)
    latent = np.asarray(adata.obsm[expression_embedding_key], np.float32)
    eta = np.zeros((n, T, latent.shape[1]), np.float32)
    tt = np.arange(T)
    for s in range(0, n, chunk):
        e = slice(s, min(s + chunk, n))
        oh = (ynb[e][..., None] == tt).astype(np.float32)
        eta[e] = np.einsum("ckt,ckd->ctd", oh, latent[idx[e]]) / np.maximum(counts[e], 1.0)[..., None]
    adata.obsm[ST_SETUP["expression_embedding_niche_key"]] = eta
    adata.uns["st_type_order"] = types


def kmeans_expr_alpha_init(X, S_t, K: int, seed: int = 0) -> torch.Tensor:
    """k-means of the unit gene rows of the transformed map, weighted by detection rate."""
    from sklearn.cluster import KMeans

    S = F.normalize(torch.as_tensor(S_t).float(), p=2, dim=1)
    valid = (S.norm(dim=1) > 0).numpy()
    w = np.asarray((X > 0).mean(0)).ravel()[valid].clip(min=1e-6)
    km = KMeans(n_clusters=K, random_state=seed, n_init=10).fit(S[valid].numpy(), sample_weight=w)
    return F.normalize(torch.as_tensor(km.cluster_centers_, dtype=torch.float32), p=2, dim=1)


def make_alpha_init(X, S_t, K: int, mode: str | None = "kmeans_expr", seed: int = 0) -> torch.Tensor | None:
    """Initial program directions ``[K, d]`` in the transformed space: ``"kmeans_expr"``, ``"nmf_resid"``, ``None``."""
    if mode in (None, "random"):
        return None
    if mode == "kmeans_expr":
        return kmeans_expr_alpha_init(X, S_t, K, seed=seed)
    if mode == "nmf_resid":
        n = X.shape[0]
        return nmf_residual_alpha_init(X, np.zeros(n, np.int64), np.ones((1, X.shape[1]), bool), S_t, K, seed=seed)
    raise ValueError(f"alpha init mode must be kmeans_expr/nmf_resid/random, got {mode!r}")


def _rec(x):
    """A LossOutput record is a tensor or a one-entry dict of tensors."""
    return next(iter(x.values())) if isinstance(x, dict) else x


class SemanticSCVIVAst(SCVIVA):
    """scVIVA restricted to one cell type, with a linear (semantic) program decoder for expression.

    Parameters
    ----------
    adata
        Cells of one type, registered with :meth:`setup_anndata` and :data:`ST_SETUP`; niche targets from
        :func:`build_st_targets` run on all cells. ``labels_key`` must keep every neighbour-type category.
    semantic_map
        ``(n_genes, d)`` raw gene embedding aligned to ``var_names`` (``None`` for ``decoder_kind="free"``).
    n_latent
        Number of programs ``K``.
    spatial_weight
        Weight of the two spatial NLLs (upstream default 10); ``0`` = pre-spatial twin.
    decoder_kind
        ``"additive"`` | ``"free"`` | ``"structural"``, see :mod:`._module_st`.
    embedding_transform, abtt_n, whiten_dim
        See :func:`transform_embedding`.
    alpha_init_centers
        ``[K, d']`` initial program directions (:func:`make_alpha_init`); stored with the model.
    **module_kwargs
        Forwarded to :class:`SemanticNicheVAEst`.
    """

    _module_cls = SemanticNicheVAEst

    def __init__(
        self,
        adata=None,
        semantic_map: torch.Tensor | None = None,
        *,
        n_latent: int = 10,
        n_hidden: int = 128,
        n_layers: int = 2,
        dropout_rate: float = 0.1,
        spatial_weight: float = 10.0,
        decoder_kind: str = "additive",
        embedding_transform: str | None = "whiten",
        abtt_n: int = 3,
        whiten_dim: int = 64,
        alpha_init_centers: torch.Tensor | None = None,
        **module_kwargs,
    ):
        if adata is None:
            raise ValueError("SemanticSCVIVAst needs `adata` at construction (data-derived initial values)")
        if decoder_kind != "free" and semantic_map is None:
            raise ValueError("`semantic_map` is required unless decoder_kind='free'")
        super(SCVIVA, self).__init__(adata)
        self.n_labels = self.summary_stats.n_labels
        T, G, n_batch = self.n_labels, self.summary_stats.n_vars, self.summary_stats.n_batch
        am = self.adata_manager
        X = am.get_from_registry(REGISTRY_KEYS.X_KEY)
        X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(np.asarray(X))
        comp = np.asarray(am.get_from_registry(SCVIVA_REGISTRY_KEYS.NICHE_COMPOSITION_KEY))
        eta = am.get_from_registry(SCVIVA_REGISTRY_KEYS.Z1_MEAN_CT_KEY)
        if comp.shape[1] != T or eta.shape[1] != T:
            raise ValueError(
                f"niche targets have {comp.shape[1]} / {eta.shape[1]} neighbour types but the labels field has {T} "
                "categories: keep every category of `labels_key` when subsetting (no remove_unused_categories)")
        order = self.adata.uns.get("st_type_order")
        if order is not None and [str(t) for t in order] != self.type_names:
            raise ValueError("label categories do not match the neighbour-type order of the niche targets")
        S = None if semantic_map is None else transform_embedding(semantic_map, embedding_transform, abtt_n,
                                                                  whiten_dim)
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
            decoder_kind=decoder_kind,
            baseline_init=type_baseline_init(X, np.zeros(X.shape[0], np.int64), 1)[0],
            alpha_init=alpha_init_centers,
            **module_kwargs,
        )
        self.module.minified_data_type = self.minified_data_type
        self._model_summary_string = (
            f"SemanticSCVIVAst (K={n_latent} programs, decoder={decoder_kind}, {T} neighbour types, "
            f"spatial_weight={spatial_weight}, embedding={embedding_transform})"
        )
        self.init_params_ = self._get_init_params(locals())

    @classmethod
    def setup_anndata(cls, adata, nbr_layer: str | None = None, **kwargs):
        """:meth:`SCVIVA.setup_anndata` plus ``nbr_layer``: layer with the pooled counts of each cell's other-type
        spatial neighbours (needed by ``admixture=True``)."""
        from scvi.data import AnnDataManager
        from scvi.data.fields import LayerField

        SCVIVA.setup_anndata.__func__(cls, adata, **kwargs)
        if nbr_layer is None:
            return
        base = cls._setup_adata_manager_store[adata.uns["_scvi_uuid"]]
        args = dict(base._get_setup_method_args()["setup_args"], nbr_layer=nbr_layer)
        fields = list(base.fields) + [LayerField(NBR_KEY, nbr_layer, is_count_data=False)]
        manager = AnnDataManager(fields=fields, setup_method_args={**base._get_setup_method_args(),
                                                                   "setup_args": args})
        manager.register_fields(adata)
        cls.register_manager(manager)

    @torch.inference_mode()
    def get_admixture(self, adata=None, indices=None, batch_size: int | None = 1024) -> pd.Series:
        """Per-cell neighbour-admixture fraction ``rho``."""
        adata = self._validate_anndata(adata)
        out = []
        for tensors in self._make_data_loader(adata=adata, indices=indices, batch_size=batch_size):
            dev = self.module.foreign_mask.device
            rho, _ = self.module.admixture_rho(tensors[REGISTRY_KEYS.X_KEY].to(dev), tensors[NBR_KEY].to(dev))
            out.append(rho.reshape(-1).cpu())
        idx = adata.obs_names if indices is None else adata.obs_names[np.asarray(indices)]
        return pd.Series(torch.cat(out).numpy(), index=idx, name=RHO_KEY)

    @property
    def type_names(self) -> list[str]:
        return [str(t) for t in self.adata_manager.get_state_registry(REGISTRY_KEYS.LABELS_KEY).categorical_mapping]

    @property
    def program_names(self) -> list[str]:
        return [f"P{k}" for k in range(self.module.n_programs)]

    @torch.no_grad()
    def warm_start_from(self, source: SemanticSCVIVAst, heads: bool = False) -> None:
        """Copy a trained twin's parameters; the spatial heads keep their fresh init unless ``heads=True``."""
        sd = source.module.state_dict()
        if not heads:
            sd = {k: v for k, v in sd.items() if not k.startswith(HEAD_PREFIXES)}
        missing, unexpected = self.module.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith(HEAD_PREFIXES)]
        if bad or unexpected:
            raise RuntimeError(f"warm start mismatch: missing={bad} unexpected={unexpected}")

    @torch.inference_mode()
    def get_latent_representation(self, adata=None, indices=None, give_mean: bool = True, mc_samples: int = 5000,
                                  batch_size: int | None = None, return_dist: bool = False, dataloader=None,
                                  activity: bool = False, **kwargs):
        """Posterior-mean ``z`` (what the spatial arms read); ``activity=True`` = program activities ``h``."""
        z = super().get_latent_representation(adata=adata, indices=indices, give_mean=give_mean,
                                              mc_samples=mc_samples, batch_size=batch_size,
                                              return_dist=return_dist, dataloader=dataloader, **kwargs)
        if activity and not return_dist and self.module.nonneg:
            z = np.logaddexp(0.0, z)
        return z

    @torch.inference_mode()
    def get_programs(self, prior: bool = False) -> pd.DataFrame:
        """Programs (genes x K, columns sum to 1); ``prior=True`` = embedding part only."""
        B = self.module.decoder.beta_prior() if prior else self.module.decoder.beta()
        return pd.DataFrame(B.cpu().numpy(), index=self.adata.var_names, columns=self.program_names)

    def get_loadings(self) -> pd.DataFrame:
        return self.get_programs()

    @torch.inference_mode()
    def get_baseline(self) -> pd.Series:
        return pd.Series(self.module.decoder.beta0()[0].cpu().numpy(), index=self.adata.var_names, name="beta0")

    @torch.inference_mode()
    def eval_losses(self, adata=None, indices=None, batch_size: int | None = 1024) -> pd.DataFrame:
        """Per-cell NB NLL, alpha (Dirichlet) NLL and masked eta NLL at the posterior mean."""
        adata = self._validate_anndata(adata)
        scdl = self._make_data_loader(adata=adata, indices=indices, batch_size=batch_size)
        rows = []
        for tensors in scdl:
            inf = self.module.inference(**self.module._get_inference_input(tensors))
            inf = {**inf, "z": inf["qz"].loc}
            gen = self.module.generative(**self.module._get_generative_input(tensors, inf))
            dev = inf["qz"].loc.device
            out = super(SemanticNicheVAEst, self.module).loss(
                {k: v.to(dev) for k, v in tensors.items()}, inf, gen, kl_weight=1.0)
            rows.append(torch.stack([_rec(out.reconstruction_loss), _rec(out.composition_loss),
                                     _rec(out.niche_loss)], 1).cpu())
        idx = adata.obs_names if indices is None else adata.obs_names[np.asarray(indices)]
        return pd.DataFrame(torch.cat(rows).numpy(), index=idx, columns=["nll_x", "nll_alpha", "nll_eta"])
