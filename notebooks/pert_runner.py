"""Shared scaffolding for the perturbation-prediction notebooks (03 / 04 / 05).

These three notebooks each re-defined the same trainer, batch-code lookup, reconstruction gate
and DEG helper verbatim.  They live here instead, taking explicit arguments rather than reaching
for notebook globals:

``03_perturbation_simple.ipynb``
    scGen-style δ-arithmetic on Parse cytokine PBMC, three holdout regimes
    (leave-donor-out / leave-celltype-out / leave-both-out).  Uses :func:`enumerate_units`.
``04_perturbation_compositional.ipynb``
    CPA-lite learned compositional shift on a frozen latent, leave-(cytokine × celltype)-out.
    Uses ``_cpa_pert.enumerate_ood_combos``.
``05_perturbation_combination.ipynb``
    Additive gene-level shift on Norman 2019, leave-double-out.
    Uses ``_cpa_pert.enumerate_ood_doubles``.

Division of labour: metrics and plots stay in ``_pert_utils.py``, the shift models and their OOD
split enumerators in ``_cpa_pert.py``, and the model/semantic-map machinery in
``benchmark_helpers.py``.  This module is only the glue those three notebooks share.

Semantic arm (2026-09-25): the adopted **structural log-linear** decoder, K=10, Geneformer
(``bench_config.VARIANTS[SEM_VARIANT]``, see :data:`SEM_KWARGS`). The rate-additive decoder it replaced
(``additive_final``) could not express perturbation responses (nb04 oracle LFC R^2 0.17 vs nnLDVAE
0.53): a mixture of normalized programs cannot produce large per-gene fold changes. Notebooks take
``PERT_SEM_VARIANT`` to swap it. For softplus-activity arms ``_pert_utils.encode`` returns the raw
``z`` so shifts are added pre-activation and decoded once.  Genes are restricted to the Geneformer vocabulary minus the
nuisance classes the benchmark excludes (:func:`semantic_gene_subset`).  The previous geometric
penalty arm (``loss_mode='geometric'``, ``coherence_weight=2000``, K=32, GenePT) is kept as
:data:`SEM_KWARGS_GEOMETRIC`; its results stay under the old ``figures/perturbation_*`` dirs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import bench_config
from bench_config import find_nb_dir  # noqa: F401  (re-exported: the notebooks' _find_nb_dir)

__all__ = [
    "find_nb_dir", "slugify", "pick_col",
    "SEM_VARIANT", "SEM_KWARGS", "SEM_KWARGS_GEOMETRIC", "SEM_MAX_EPOCHS", "SEM_WARMUP",
    "SEM_KL_WARMUP", "N_LATENT", "NUISANCE_EXCLUDE", "LDVAE_KWARGS", "SCVI_KWARGS", "TrainSpec",
    "sem_config",
    "semantic_gene_subset",
    "batch_codes_for", "recon_r", "deg_indices", "enumerate_units",
]

# --------------------------------------------------------------------------- #
# Shared model hyperparameters — identical across all three notebooks
# --------------------------------------------------------------------------- #
#: every arm's latent size (the benchmark's K; notebook 01 found K=10 > K_max=24 for the additive arm)
N_LATENT = 10
#: SemanticSCVI, rate-additive semantic NMF on Geneformer -- the notebook-01 adopted config.
SEM_VARIANT = "semantic_v3"


def sem_config(variant=SEM_VARIANT):
    """``(kwargs, max_epochs, warmup_epochs, n_epochs_kl_warmup)`` of a ``bench_config`` variant."""
    v = bench_config.VARIANTS[variant]
    return dict(v["kwargs"]), v["max_epochs"], v["warmup_epochs"], v["n_epochs_kl_warmup"]


SEM_KWARGS, SEM_MAX_EPOCHS, SEM_WARMUP, SEM_KL_WARMUP = sem_config()
#: the previous arm: GenePT-anchored vanilla geometric penalty decoder (K=32 runs).
SEM_KWARGS_GEOMETRIC = dict(loss_mode="geometric", coherence_weight=2000.0, n_gene_sample=1024,
                            n_layers=2, n_hidden=128, dropout_rate=0.1,
                            gene_likelihood="nb", weights_positive=True, use_batch_norm=False)
#: gene classes dropped before training, as in the benchmark's ``cod03_clean`` list
NUISANCE_EXCLUDE = ("ribosomal", "mito", "hemoglobin", "lncrna")
#: non-negative LDVAE ("nmf" arm).
LDVAE_KWARGS = dict(n_hidden=128, n_layers=1, dropout_rate=0.1,
                    gene_likelihood="nb", weights_positive=True, use_batch_norm=False,
                    n_epochs_kl_warmup=bench_config.LDVAE_KL_WARMUP)
#: plain non-linear scVI ("scvi" arm).
SCVI_KWARGS = dict(n_hidden=128, n_layers=2, dropout_rate=0.1, gene_likelihood="nb")


def slugify(s):
    """Filesystem-safe checkpoint-directory name for a holdout label."""
    return "".join(ch if ch.isalnum() else "_" for ch in str(s))


def pick_col(cols, *cands):
    """First of ``cands`` present in ``cols`` (case-insensitive), else ``None``."""
    low = {c.lower(): c for c in cols}
    for cand in cands:
        if cand in low:
            return low[cand]
    return None


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #
@dataclass
class TrainSpec:
    """Everything needed to train or reload the three latent models on one AnnData.

    The encoder is label-free in every arm, so a VAE trained on all cells leaks no perturbation
    label; only the downstream shift model is OOD-split.  Notebook 03 is the exception -- it
    retrains per held-out unit on ``{all cells} - {unit's stimulated arm}``.

    Example
    -------
    >>> spec = pert_runner.TrainSpec(semantic_map=SEMANTIC_MAP, batch_key="donor")   # doctest: +SKIP
    >>> model = spec.train("semantic_additive", train_adata, CKPT_DIR / "semantic_additive" / "L10")  # doctest: +SKIP
    """

    semantic_map: object
    n_latent: int = N_LATENT
    labels_key: str = "cell_type"
    batch_key: str | None = "donor"
    seed: int = 42
    force_train: bool = False
    sem_kwargs: dict = field(default_factory=lambda: dict(SEM_KWARGS))
    sem_max_epochs: int = SEM_MAX_EPOCHS
    sem_warmup: int = SEM_WARMUP
    sem_kl_warmup: int = SEM_KL_WARMUP
    ldvae_kwargs: dict = field(default_factory=lambda: dict(LDVAE_KWARGS))
    ldvae_max_epochs: int = 250
    scvi_kwargs: dict = field(default_factory=lambda: dict(SCVI_KWARGS))
    scvi_max_epochs: int = 200

    def train(self, name, train_adata, cache_dir):
        """Train or reload arm ``name`` (``"semantic*"`` / ``"nmf"`` / ``"scvi"``)."""
        import scvi

        from benchmark_helpers import train_or_load_nonneg_ldvae, train_or_load_semantic_scvi

        scvi.settings.seed = self.seed
        if name.startswith("semantic"):
            # key the checkpoint on the decoder config: a bare `<name>/L<k>` path reloaded whatever
            # semantic model was trained there first, whichever variant the notebook now asks for
            cache_dir = Path(cache_dir) / bench_config.slug(
                {**self.sem_kwargs, "n_latent": self.n_latent, **bench_config.kl_tag(self.sem_kl_warmup)},
                self.sem_max_epochs, self.sem_warmup, self.sem_kl_warmup, None)
            return train_or_load_semantic_scvi(
                train_adata.copy(), self.semantic_map, cache_dir=cache_dir,
                force_train=self.force_train, max_epochs=self.sem_max_epochs,
                warmup_epochs=self.sem_warmup, n_epochs_kl_warmup=self.sem_kl_warmup,
                labels_key=self.labels_key, batch_key=self.batch_key,
                n_latent=self.n_latent, **self.sem_kwargs)
        if name == "nmf":
            # warmup 0 == the pre-fix training, so those checkpoints stay valid; a real warmup gets its own
            w = self.ldvae_kwargs.get("n_epochs_kl_warmup", 0)
            return train_or_load_nonneg_ldvae(
                train_adata.copy(),
                cache_dir=Path(cache_dir) / f"{bench_config.KL_WARMUP_FIX}_w{w}" if w else cache_dir,
                force_train=self.force_train,
                max_epochs=self.ldvae_max_epochs, batch_key=self.batch_key,
                n_latent=self.n_latent, **self.ldvae_kwargs)
        if name == "scvi":
            return self._train_scvi(train_adata.copy(), cache_dir)
        raise ValueError(f"unknown arm {name!r}; expected semantic* / nmf / scvi")

    def _train_scvi(self, ad, cache_dir):
        from scvi.model import SCVI

        cache_dir = Path(cache_dir)
        SCVI.setup_anndata(ad, layer=None, labels_key=self.labels_key, batch_key=self.batch_key)
        if cache_dir.exists() and not self.force_train:
            try:
                return SCVI.load(str(cache_dir), adata=ad)
            except Exception as e:                                    # noqa: BLE001
                print("  scvi load failed, retraining:", e)
        m = SCVI(ad, n_latent=self.n_latent, **self.scvi_kwargs)
        m.train(max_epochs=self.scvi_max_epochs)
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        m.save(str(cache_dir), overwrite=True)
        return m


def semantic_gene_subset(adata, cache_path, *, var_id_key=None, symbol_key="feature_name",
                         keep=(), exclude=NUISANCE_EXCLUDE):
    """Restrict ``adata`` to Geneformer-vocabulary genes minus the ``exclude`` nuisance classes.

    Returns ``(adata_subset, semantic_map, cov)``: the map rows align 1:1 with the subset's var, and
    ``cov`` is the vocabulary coverage of the input gene set.  The full-panel map is cached at
    ``cache_path`` (gene-checked by ``get_or_build_geneformer_map``).  ``keep`` symbols survive both
    filters (Norman's perturbation targets); an out-of-vocabulary kept gene has a zero map row.
    """
    import torch

    from benchmark_helpers import get_or_build_geneformer_map
    from gene_selection import NUISANCE_CLASSES, nuisance_mask

    sm = get_or_build_geneformer_map(adata, cache_path, var_id_key=var_id_key, symbol_key=symbol_key)
    sym = adata.var[symbol_key].astype(str)
    covered = (sm.norm(dim=1) > 0).cpu().numpy()
    nuis = nuisance_mask(sym, exclude)
    forced = sym.isin(set(keep)).to_numpy()
    sel = (covered & ~nuis) | forced
    dropped = {c: sym[nuisance_mask(sym, [c]) & ~forced].tolist() for c in exclude
               if c in NUISANCE_CLASSES}
    print(f"semantic genes: {int(sel.sum())}/{adata.n_vars} kept | out-of-vocab "
          f"{int((~covered & ~forced).sum())} | nuisance "
          + ", ".join(f"{c}={len(v)}" for c, v in dropped.items()) + f" | forced {int(forced.sum())}")
    return adata[:, sel].copy(), sm[torch.as_tensor(sel)], float(covered.mean())


# --------------------------------------------------------------------------- #
# Per-cell bookkeeping
# --------------------------------------------------------------------------- #
def batch_codes_for(model, ad, batch_key, key=None):
    """Per-cell batch codes for ``ad`` in the *model's* trained category order.

    Returns ``None`` when the model was trained without a batch covariate, which is what
    ``_pert_utils.decode`` / ``sample_lognorm`` expect for ``batch_index``.
    """
    from scvi import REGISTRY_KEYS

    if key is None:
        key = REGISTRY_KEYS.BATCH_KEY
    st = model.adata_manager.get_state_registry(key)
    cats = list(st.get("categorical_mapping", []))
    if len(cats) <= 1 and batch_key is None:
        return None
    return pd.Categorical(ad.obs[batch_key].astype(str),
                          categories=[str(c) for c in cats]).codes.astype(int)


def recon_r(model, adata, target_log, *, batch_codes=None, counts_layer="counts",
            n_samples=20, seed=42):
    """Pearson r between the posterior-predictive mean profile and ``target_log``.

    The sanity gate every unit is scored against before its δ is trusted: a model that cannot
    reconstruct the cells it was trained on cannot be asked to transfer a shift.  ``target_log``
    is ``_pert_utils.to_scale_space(adata.layers[counts_layer])`` — pass it in so the notebook
    computes it once rather than per unit.  See ``_pert_utils.reconstruction_gate`` for the
    per-unit variant that also returns the pass/fail flag.
    """
    import _pert_utils as pu

    z = pu.encode(model, adata)
    counts = pu._as_dense(adata.layers[counts_layer])
    lib_log = np.log(np.asarray(counts.sum(1)).reshape(-1) + 1e-8)
    rec = pu.sample_lognorm(model, z, lib_log, batch_index=batch_codes,
                            n_samples=n_samples, seed=seed)
    return float(np.corrcoef(rec.mean(0), target_log.mean(0))[0, 1])


def deg_indices(adata, stim_mask, ctrl_mask, *, topn=100, layer="lognorm"):
    """Column indices of the top-``topn`` genes for ``stim_mask`` vs ``ctrl_mask``.

    Wilcoxon rank-sum on the log-normalised side layer.  One mask-based signature replacing the
    three positional variants the notebooks each grew (``deg_for(pert, ct)``,
    ``deg_for(pert_label)``, ``deg_for(unit_mask)``) — the caller builds whatever masks its
    holdout scheme implies.
    """
    import scanpy as sc

    mask = stim_mask | ctrl_mask
    lab = np.where(stim_mask[mask], "stim", "ctrl")
    sub = sc.AnnData(adata.layers[layer][mask], obs=adata.obs[mask].copy(), var=adata.var)
    sub.obs["grp"] = pd.Categorical(lab, categories=["ctrl", "stim"])
    sc.tl.rank_genes_groups(sub, "grp", groups=["stim"], reference="ctrl", method="wilcoxon")
    names = [sub.uns["rank_genes_groups"]["names"]["stim"][i] for i in range(topn)]
    vi = {g: i for i, g in enumerate(adata.var_names)}
    return np.array([vi[g] for g in names if g in vi])


def enumerate_units(adata, regime, *, is_ctrl, is_stim, donor_key="donor", ct_key="cell_type",
                    min_cells=30, n_holdouts=3, sep="@@"):
    """Up to ``n_holdouts`` ``(label, unit_mask)`` pairs for a δ-arithmetic holdout regime.

    ``regime`` is ``"donor"``, ``"celltype"`` or ``"both"``; units come most-abundant first and
    each ``unit_mask`` spans **both** conditions (the unit's controls stay in training and are the
    prediction input).  A unit is eligible only when it has ``>= min_cells`` on each arm.

    The δ-arithmetic sibling of ``_cpa_pert.enumerate_ood_combos`` (leave-(pert × celltype)-out)
    and ``_cpa_pert.enumerate_ood_doubles`` (leave-double-out), which the compositional and
    combination notebooks use instead.
    """
    donor = adata.obs[donor_key].astype(str)
    ct = adata.obs[ct_key].astype(str)

    def enough(m):
        return (int((m & is_stim).sum()) >= min_cells
                and int((m & is_ctrl).sum()) >= min_cells)

    out = []
    if regime == "donor":
        for d in donor.value_counts().index:
            m = (donor == d).to_numpy()
            if enough(m):
                out.append((f"donor={d}", m))
    elif regime == "celltype":
        for c in ct.value_counts().index:
            m = (ct == c).to_numpy()
            if enough(m):
                out.append((f"ct={c}", m))
    elif regime == "both":
        for g in (donor + sep + ct).value_counts().index:
            d, c = g.split(sep)
            m = ((donor == d) & (ct == c)).to_numpy()
            if enough(m):
                out.append((f"{d}{sep}{c}", m))
    else:
        raise ValueError(f"unknown regime {regime!r}; expected donor / celltype / both")
    return out[:n_holdouts]
