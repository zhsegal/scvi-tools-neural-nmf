"""Config factory for the six-modality factor-model benchmark.

Replaces the ~200-line config cell that used to head every ``benchmark_modalities_*``
notebook (and the ``%%sentinel%%`` templating in the retired
``archive/modalities/_gen_notebooks.py``).  One call returns a plain ``dict`` whose keys are
exactly the globals those notebooks already read, so nothing downstream had to change::

    import bench_config
    cfg = bench_config.make_config("haniffa_cd8", variant="structural")
    globals().update(cfg)

Two decoder variants are supported:

``structural``
    ``W = softplus(s_k * cos(S_g, alpha_k) - b_k)`` -- the loadings are an explicit function of
    the gene embedding.  Config comes from Round E's ``final_config.json`` when it exists,
    otherwise the frozen Round C default.  This is the current arm.
``geometric``
    the previous SemanticSCVI: ``decoder_mode='penalty'`` with ``loss_mode='geometric'`` and
    ``coherence_weight=2000``, where the semantic map only *regularizes* a free weight matrix.

The cache slug hashes the full kwargs dict together with the embedding, gene set and batch key,
so the two variants can never collide and an unchanged variant always reloads.

See ``docs/BENCHMARK_INDEX.md`` for which notebook consumes what.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

__all__ = ["DATASETS", "VARIANTS", "GENE_SELECTIONS", "find_nb_dir", "slug", "make_config"]

# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
_HANIFFA_BIO = ["cell_type", "Status", "Status_on_day_collection_summary", "Sex"]
_HANIFFA_BATCH = ["Site", "donor_id"]

#: ``stem``          -> ``data/<stem>.h5ad`` and the ``<stem>_*`` semantic-map caches
#: ``lib2``          -> ``data/<lib2>.gmt`` (the cell-type C7 library; lib1_immune is universal)
#: ``batch_key``     -> batch/condition key for the VAEs and EXPIMAP
#: ``bio_vars``      -> modality 5 biological obs columns (higher association = better)
#: ``batch_vars``    -> modality 5 technical obs columns (lower association = better)
#: ``context``       -> one line of biological context handed to the modality-6 LLM judge
DATASETS = {
    "haniffa_cd8": dict(
        stem="haniffa_cd8_clean", lib2="lib2_cd8", batch_key="Site",
        bio_vars=_HANIFFA_BIO, batch_vars=_HANIFFA_BATCH,
        title="Haniffa CD8 T",
        context="tissue-infiltrating CD8+ T cells (Haniffa COVID-19 blood/tissue atlas)"),
    # same cells as haniffa_cd8, every gene detected in >= 5 cells instead of the seurat_v3 top-4000
    # (scripts/_preprocess_haniffa_cd8.py --hvg-n 0); pick the gene universe in 00_gene_selection
    "haniffa_cd8_full": dict(
        stem="haniffa_cd8_full", lib2="lib2_cd8", batch_key="Site",
        bio_vars=_HANIFFA_BIO, batch_vars=_HANIFFA_BATCH,
        title="Haniffa CD8 T",
        context="tissue-infiltrating CD8+ T cells (Haniffa COVID-19 blood/tissue atlas)"),
    "haniffa_cd4": dict(
        stem="haniffa_cd4_clean", lib2="lib2_cd4", batch_key="Site",
        bio_vars=_HANIFFA_BIO, batch_vars=_HANIFFA_BATCH,
        title="Haniffa CD4 T",
        context="CD4+ T cells (Haniffa COVID-19 blood/tissue atlas)"),
    "haniffa_mono": dict(
        stem="haniffa_mono_clean", lib2="lib2_monocyte", batch_key="Site",
        bio_vars=_HANIFFA_BIO, batch_vars=_HANIFFA_BATCH,
        title="Haniffa classical monocytes",
        context="classical monocytes (Haniffa COVID-19 blood/tissue atlas)"),
    "haniffa_nk": dict(
        stem="haniffa_nk_clean", lib2="lib2_nk", batch_key="Site",
        bio_vars=_HANIFFA_BIO, batch_vars=_HANIFFA_BATCH,
        title="Haniffa NK cells",
        context="NK cells (Haniffa COVID-19 blood/tissue atlas)"),
    "haniffa_b": dict(
        stem="haniffa_b_clean", lib2="lib2_bcell", batch_key="Site",
        bio_vars=_HANIFFA_BIO, batch_vars=_HANIFFA_BATCH,
        title="Haniffa B cells",
        context="B cells (Haniffa COVID-19 blood/tissue atlas)"),
    # single cell_type and single disease value -> the biological half of mod5 is degenerate
    "cellxgene_mono": dict(
        stem="monocytes_clean", lib2="lib2_monocyte", batch_key="donor_id",
        bio_vars=["cell_type"], batch_vars=["donor_id"],
        title="CELLxGENE classical monocytes",
        context="classical monocytes (CELLxGENE healthy blood)"),
    "tonsil_b": dict(
        stem="tonsil_b_clean", lib2="lib2_bcell", batch_key="donor_id",
        bio_vars=["cell_type"], batch_vars=["donor_id", "assay"],
        title="Tonsil B cells",
        context="tonsillar B cells spanning the germinal-centre trajectory"),
    "zheng_cd8": dict(
        stem="zheng_cd8_clean", lib2="lib2_cd8", batch_key="donor_id",
        bio_vars=["cell_type", "disease"], batch_vars=["donor_id"],
        title="Zheng pan-cancer CD8 T",
        context="tumor-infiltrating CD8+ T cells (Zheng pan-cancer atlas)"),
    # Perez et al. 2022 SLE lupus -- disease (SLE/normal) + ancestry design factor
    "perez_sle_mono": dict(
        stem="perez_sle_mono_clean", lib2="lib2_monocyte", batch_key="donor_id",
        bio_vars=["cell_type", "disease", "self_reported_ethnicity", "sex"],
        batch_vars=["donor_id", "assay"],
        title="Perez SLE classical monocytes",
        context="classical monocytes from SLE patients and healthy controls (Perez et al. 2022)"),
    "perez_sle_cd4": dict(
        stem="perez_sle_cd4_clean", lib2="lib2_cd4", batch_key="donor_id",
        bio_vars=["cell_type", "disease", "self_reported_ethnicity", "sex"],
        batch_vars=["donor_id", "assay"],
        title="Perez SLE CD4 T",
        context="CD4+ T cells from SLE patients and healthy controls (Perez et al. 2022)"),
    # COMBAT blood atlas -- `Source` = healthy / COVID mild-severe-critical / sepsis / influenza
    "combat_mono": dict(
        stem="combat_mono_clean", lib2="lib2_monocyte", batch_key="donor_id",
        bio_vars=["cell_type", "Source"], batch_vars=["donor_id", "Pool_ID"],
        title="COMBAT classical monocytes",
        context="classical monocytes across COVID-19, sepsis and influenza (COMBAT blood atlas)"),
    "combat_cd8": dict(
        stem="combat_cd8_clean", lib2="lib2_cd8", batch_key="donor_id",
        bio_vars=["cell_type", "Source"], batch_vars=["donor_id", "Pool_ID"],
        title="COMBAT CD8 T",
        context="CD8+ T cells across COVID-19, sepsis and influenza (COMBAT blood atlas)"),
}

# --------------------------------------------------------------------------- #
# Semantic-decoder variants
# --------------------------------------------------------------------------- #
#: shared trunk -- identical across both variants so the comparison isolates the decoder
_SEM_TRUNK = dict(n_layers=2, n_hidden=128, dropout_rate=0.1, gene_likelihood="nb",
                  weights_positive=True, use_batch_norm=False)

#: frozen Round C structural config -- every number in Rounds C and D was measured on this
_ROUND_C_STRUCT = dict(
    _SEM_TRUNK,
    decoder_mode="structural", scale_mode="decoupled",
    logit_scale_init=15.0, logit_scale_min=5.0, logit_scale_max=30.0, learn_scale=True,
    b_mode="quantile", b_quantile=0.90, b_slack=0.0, b_detach=True,
    alpha_init="kmeans_expr", learn_alpha=True,
    missing_residual=False, usage_balance_weight=0.0, usage_balance_mode="entropy",
)

#: the previous SemanticSCVI arm, recovered verbatim from
#: ``archive/rounds/benchmark_modalities_haniffa_cd8_structural.ipynb`` (``SEM_PENALTY_KWARGS``).
#: ``decoder_mode`` is left unset because it defaults to ``'penalty'`` -- setting it explicitly
#: would change the cache slug and force a needless retrain.
_GEOMETRIC = dict(_SEM_TRUNK, loss_mode="geometric", coherence_weight=2000.0, n_gene_sample=1024)

#: Stage 1 of the 2026-09 rethink (plan: ~/.claude-wis/plans/we-have-the-new-harmonic-willow.md).
#: R1a -- the structural decoder with prune-only L0 gates on every gene x factor loading: the
#: embedding still decides which factor a gene CAN load on, the data decides whether it does.
_GATED = dict(_ROUND_C_STRUCT, gate_mode="gene_factor", gate_l0_weight=5.0, gate_init=3.0)
#: R1b -- rate-additive semantic NMF: rate = beta_0 + sum_k h_k beta_k, beta_k = softmax_g(s_k cos),
#: h = softplus(z) >= 0. The sharpness range is wider than the log-linear one because a topic's
#: breadth now has a likelihood counter-force (mass conservation) instead of pinning at the cap.
_ADDITIVE = dict(_SEM_TRUNK, decoder_mode="additive", scale_mode="decoupled",
                 logit_scale_init=15.0, logit_scale_min=2.0, logit_scale_max=60.0, learn_scale=True,
                 alpha_init="kmeans_expr", learn_alpha=True, activity="softplus")
#: the activity ablation on its own: structural decoder, non-negative activities
_STRUCT_NN = dict(_ROUND_C_STRUCT, activity="softplus")
#: breadth control for large universes: b_quantile=0.90 puts 10 % of genes above the knee, i.e.
#: ~250 genes per factor at 2500 genes but ~820 at cod03_all's 8200. 0.97 restores ~250 there.
_STRUCT_Q97 = dict(_ROUND_C_STRUCT, b_quantile=0.97)

VARIANTS = {
    # name -> (model name used in every figure/table, cache subdir, kwargs, epochs)
    "structural": dict(model_name="semantic_structural", cache_sub="semantic_structural",
                       embedding="geneformer", kwargs=_ROUND_C_STRUCT,
                       max_epochs=200, warmup_epochs=0, n_epochs_kl_warmup=100,
                       provenance="Round C frozen default (Round E has not run)"),
    "geometric": dict(model_name="semantic_geom", cache_sub="semantic_geom",
                      embedding="geneformer", kwargs=_GEOMETRIC,
                      max_epochs=200, warmup_epochs=20, n_epochs_kl_warmup=100,
                      provenance="pre-structural geometric arm (penalty decoder, "
                                 "coherence_weight=2000)"),
    # gates are penalized from epoch 20 (SemanticWarmupCallback), so the factor directions form
    # before pruning starts
    "gated": dict(model_name="semantic_gated", cache_sub="semantic_gated",
                  embedding="geneformer", kwargs=_GATED,
                  max_epochs=200, warmup_epochs=20, n_epochs_kl_warmup=100,
                  provenance="Stage 1 R1a: structural + gene x factor L0 gates"),
    "additive": dict(model_name="semantic_additive", cache_sub="semantic_additive",
                     embedding="geneformer", kwargs=_ADDITIVE,
                     max_epochs=200, warmup_epochs=0, n_epochs_kl_warmup=100,
                     provenance="Stage 1 R1b: rate-additive semantic NMF"),
    "structural_q97": dict(model_name="semantic_struct_q97", cache_sub="semantic_struct_q97",
                           embedding="geneformer", kwargs=_STRUCT_Q97,
                           max_epochs=200, warmup_epochs=0, n_epochs_kl_warmup=100,
                           provenance="structural, breadth-matched (b_quantile=0.97)"),
    # Stage 2 (winner = additive on the 2160-gene cod03_all): K_max, the KL collapses unused units
    # and the benchmark drops them (active units, benchmark_modalities.drop_inactive_factors)
    "additive_k24": dict(model_name="semantic_additive_k24", cache_sub="semantic_additive_k24",
                         embedding="geneformer", kwargs=_ADDITIVE, n_latent=24,
                         max_epochs=200, warmup_epochs=0, n_epochs_kl_warmup=100,
                         provenance="Stage 2: additive, K_max=24, inactive units dropped"),
    # does Geneformer add knowledge, or would the data's own gene geometry do? (Ahlmann-Eltze 2025)
    "additive_pca": dict(model_name="semantic_additive_pca", cache_sub="semantic_additive_pca",
                         embedding="pca", kwargs=_ADDITIVE,
                         max_epochs=200, warmup_epochs=0, n_epochs_kl_warmup=100,
                         provenance="Stage 2 control: additive on a PCA-of-data gene embedding"),
    "structural_nn": dict(model_name="semantic_struct_nn", cache_sub="semantic_struct_nn",
                          embedding="geneformer", kwargs=_STRUCT_NN,
                          max_epochs=200, warmup_epochs=0, n_epochs_kl_warmup=100,
                          provenance="Stage 1: structural + softplus activities"),
}


def _sweep_finalist(overrides, *, max_epochs=200, n_epochs_kl_warmup=100, provenance):
    # same model_name / cache_sub / kwargs layout as scripts/sweep_additive.py, so a finalist
    # reloads the sweep's checkpoint instead of retraining
    return dict(model_name="semantic_additive", cache_sub="semantic_additive",
                embedding="geneformer", kwargs=dict(_ADDITIVE, **overrides),
                max_epochs=max_epochs, warmup_epochs=0, n_epochs_kl_warmup=n_epochs_kl_warmup,
                provenance=provenance)


#: Step b finalists (benchmark_results/haniffa_cd8_additive_sweep/summary_s1s2.csv): every one
#: fixes the sharpness at s=20 -- the only change whose gain (label_r 0.79 vs 0.755, cell type
#: within donor 0.54 vs 0.52) held on a second seed. s=20 alone is kept to test the add-ons.
_S20 = dict(learn_scale=False, logit_scale_init=20.0)
VARIANTS.update({
    "additive_s20": _sweep_finalist(_S20, provenance="Step b: additive, fixed sharpness s=20"),
    "additive_s20_d300": _sweep_finalist(dict(_S20, decorrelation_loss_weight=300),
                                         provenance="Step b: s=20 + decorrelation 300"),
    "additive_s20_ep400": _sweep_finalist(_S20, max_epochs=400,
                                          provenance="Step b: s=20 + 400 epochs"),
    "additive_s20_klw50": _sweep_finalist(_S20, n_epochs_kl_warmup=50,
                                          provenance="Step b: s=20 + KL warmup 50"),
})
#: Step b pick (benchmark_results/stepb_finalists_comparison.csv): no finalist beat the incumbent on
#: the 2-seed judge (5.5-5.8, all within 0.3), so the tie-break decided -- s=20 alone has the best
#: cell type within donor (0.542 vs 0.520) plus label_r 0.79 vs 0.755 and Hallmark 0.65 vs 0.4, on
#: both seeds. Same kwargs as ``additive_s20``, so it reloads that checkpoint.
VARIANTS["additive_final"] = _sweep_finalist(
    _S20, provenance="Step b final: additive, fixed sharpness s=20 (= additive_s20)")
#: v2 finalists (benchmark_results/haniffa_cd8_additive_sweep/summary_s3.csv): a width floor on each
#: program's effective genes is the only change that ends the 1-2-gene collapse (3-5/10 programs in
#: every earlier config); per-factor cosine standardisation alone does not, NMF init alone makes it worse.
_STD25 = dict(logit_norm="std", logit_scale_init=2.5, logit_scale_min=0.5, logit_scale_max=10.0)
VARIANTS.update({
    "additive_v2_m20w100": _sweep_finalist(
        dict(_S20, min_eff_genes=20, width_weight=100), provenance="v2: s=20 + width floor 20 (w=100)"),
    "additive_v2_std25_m30w30": _sweep_finalist(
        dict(_S20, **_STD25, min_eff_genes=30, width_weight=30),
        provenance="v2: standardised cosines s=2.5 + width floor 30 (w=30)"),
    "additive_v2_std25_m20w100": _sweep_finalist(
        dict(_S20, **_STD25, min_eff_genes=20, width_weight=100),
        provenance="v2: standardised cosines s=2.5 + width floor 20 (w=100)"),
})
#: v3 (soft anchoring): the embedding is each program's prior, a free per-gene x factor logit residual
#: (L1 weight w; w=0 = free programs from a semantic init) lets the data correct it. Every hard-anchored
#: decoder could only express embedding neighbourhoods -- nb04 oracle LFC R^2 0.17-0.19 vs nnLDVAE 0.53.
#: Both links: additive (on the width-floor v2) and log-linear structural (Round C, signed z).
def _v3(base, w, cache_sub):
    b = VARIANTS[base]
    return dict(b, cache_sub=cache_sub, kwargs=dict(b["kwargs"], residual=True, residual_weight=w),
                provenance=f"v3: {base} + logit residual, L1 weight {w}")


VARIANTS.update({f"v3_add_r{w}": _v3("additive_v2_m20w100", w, "semantic_additive")
                 for w in (300, 100, 30, 10, 0)})
VARIANTS.update({f"v3_str_r{w}": _v3("structural", w, "semantic_structural") for w in (100, 10, 0)})
VARIANTS["v3_str_r0"]["provenance"] = "v3: structural + unpenalized logit residual"
VARIANTS["v3_str_none"] = dict(VARIANTS["structural"], provenance="v3 reference: structural, no residual")
#: the adopted semantic arm (2026-09-25): structural log-linear decoder, signed z, Geneformer, K=10 --
#: judge 6.0 (2 seeds, impact readout) vs 4.8 shuffled-embedding control; perturbation latent-z R^2
#: ~ nnLDVAE and > scVI in nb03/04/05 (benchmark_results/v3_arms_comparison.csv,
#: impact_readout_comparison.csv). Same kwargs/cache_sub as `structural`, so it reloads that model.
VARIANTS["semantic_v3_learnscale"] = dict(VARIANTS["structural"],
                                          provenance="first adopted semantic_v3: structural, learned s_k (5-30)")
#: re-pointed 2026-09-26 after the S5 sweep (benchmark_results/s5_finalists_comparison.csv): fixed
#: sharpness s=15 -- 2-seed judge 6.5 vs 6.0, shuffled-embedding gap 2.5, nb04 latent-z R^2 0.953 vs
#: nnLDVAE 0.927 -- and trained with the KL-warmup fix (KL_WARMUP_FIX), so all its checkpoints are new.
VARIANTS["semantic_v3"] = dict(VARIANTS["structural"],
                               kwargs=dict(VARIANTS["structural"]["kwargs"], learn_scale=False),
                               n_epochs_kl_warmup=0,
                               provenance="adopted: structural log-linear, fixed s=15, full KL from epoch 0, "
                                          "impact readout")
#: sensitivity: the same arm with a 100-epoch KL warmup (judge 5.4/5.5, nb04 latent 0.974, LFC oracle 0.26)
VARIANTS["semantic_v3_klw100"] = dict(VARIANTS["semantic_v3"], n_epochs_kl_warmup=100,
                                      provenance="semantic_v3 with 100-epoch KL warmup (sensitivity)")
VARIANTS["additive_final_pca"] = dict(
    VARIANTS["additive_final"], model_name="semantic_additive_pca", cache_sub="semantic_additive_pca",
    embedding="pca", provenance="Step b final control: additive_final on a PCA-of-data gene embedding")


# --------------------------------------------------------------------------- #
# Gene universes
# --------------------------------------------------------------------------- #
#: name -> how ``00_gene_selection.ipynb`` builds the list ``data/<stem>_genes_<name>.txt``, all
#: within the Geneformer ∩ GenePT vocabulary. ``min_codetect``: keep a gene only if, among the
#: cells that detect it, at least this fraction of their kNN neighbours detect it too
#: (``gene_selection.knn_codetection``). That is a population-aware floor that needs no clustering:
#: a flat floor drops G2M genes (0.3 % overall, 6-16 % in proliferating cells), and a Leiden floor
#: drops them whenever the clustering misses that 1.3 % state. ``method`` then ranks the survivors
#: (``gene_selection.select_genes``); ``batch_aware`` passes the dataset's ``batch_key``;
#: ``n_top=None`` keeps every survivor. The Round A-E set is not listed here: it is the
#: ``gene_selection=None`` default (``bothvocab``, seurat_v3 top 2500 run inline).
GENE_SELECTIONS = {}
for _thr in (0.03, 0.05):
    _p = f"cod{round(_thr * 100):02d}"
    GENE_SELECTIONS[f"{_p}_all"] = dict(min_codetect=_thr, method="all", n_top=None)
    for _tag, _method, _ba in (("hvg", "seurat_v3", False), ("hvgb", "seurat_v3", True),
                               ("dev", "deviance", False), ("pr", "pearson_residuals", False)):
        GENE_SELECTIONS[f"{_p}_{_tag}_1500"] = dict(min_codetect=_thr, method=_method,
                                                    batch_aware=_ba, n_top=1500)
    # for the full-gene pool (haniffa_cd8_full), where "all survivors" can run to ~10k genes.
    # Deviance is not offered here: on the 4000-gene pool it dropped every G2M gene (it ranks by
    # abundance, and cell-cycle genes are rare).
    for _n in (4000, 6000):
        for _tag, _method, _ba in (("hvg", "seurat_v3", False), ("hvgb", "seurat_v3", True),
                                   ("pr", "pearson_residuals", False)):
            GENE_SELECTIONS[f"{_p}_{_tag}_{_n}"] = dict(min_codetect=_thr, method=_method,
                                                        batch_aware=_ba, n_top=_n)
del _thr, _p, _tag, _method, _ba, _n
#: ``derived_from`` entries are another list minus nuisance classes (``gene_selection.NUISANCE_CLASSES``),
#: computed from the base list file, not re-selected. cod03_clean = the adopted cod03_all without
#: ribosomal / mito / hemoglobin / MALAT1-NEAT1 genes (user decision 2026-09-24).
GENE_SELECTIONS["cod03_clean"] = dict(derived_from="cod03_all",
                                      exclude=("ribosomal", "mito", "hemoglobin", "lncrna"),
                                      n_top=None)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def find_nb_dir() -> Path:
    """Locate ``notebooks/`` from anywhere inside the tree (the notebooks' ``_find_nb_dir``)."""
    for p in [Path.cwd(), *Path.cwd().parents]:
        for cand in (
            p / "notebooks" / "benchmark_helpers.py",
            p / "benchmark_helpers.py",
            p / "scvi-tools-neural-nmf" / "notebooks" / "benchmark_helpers.py",
        ):
            if cand.exists():
                return cand.parent.resolve()
    raise FileNotFoundError(
        f"benchmark_helpers.py not found from {Path.cwd()}. "
        "Launch jupyter under the scvi-tools-neural-nmf tree, or pass nb_dir= explicitly."
    )


#: cache-key tag for the LDVAE-family arms (LDVAE+ and every SemanticSCVI variant). Until 2026-09-26 their
#: loss hid `kl_weight` from scvi's TrainingPlan, so n_epochs_kl_warmup was a no-op and every checkpoint was
#: trained at kl_weight=1 from epoch 0; the tag keeps those checkpoints from reloading under the fixed code.
KL_WARMUP_FIX = "klw_on"
#: KL warmup of the LDVAE+ baseline. 0 = full KL from epoch 0, the schedule the semantic arm uses and the
#: one every LDVAE-family model effectively trained with before the fix (LDVAE+ with 100 warmup epochs:
#: judge 6.4 vs 5.7, kept as a sensitivity run under *_klw100).
LDVAE_KL_WARMUP = 0


def kl_tag(kl_warmup):
    """Cache-key field for the KL fix. Warmup 0 trains exactly as the pre-fix code did (kl_weight=1
    throughout), so its checkpoints keep their old key; any real warmup gets the tag."""
    return {"kl_fix": KL_WARMUP_FIX} if kl_warmup else {}


def slug(kwargs, max_epochs, warmup, kl_warmup, hvg, n=10):
    """sha1 of one arm's hyperparameters -- the cache key its checkpoint depends on.

    Byte-compatible with the ``_slug`` that was inlined in the notebooks; changing the blob
    layout rotates every cache directory and forces a full retrain.
    """
    blob = json.dumps({"kwargs": dict(sorted(kwargs.items())), "max_epochs": max_epochs,
                       "warmup_epochs": warmup, "n_epochs_kl_warmup": kl_warmup,
                       "hvg_top_n": hvg}, default=str, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:n]


# --------------------------------------------------------------------------- #
# The factory
# --------------------------------------------------------------------------- #
def make_config(dataset, variant="structural", *, restrict_to_vocab=True, gene_selection=None,
                rand_control=True, seed=None, out_suffix=None, nb_dir=None, overrides=None):
    """Build the benchmark config dict for ``dataset`` under one semantic-decoder ``variant``.

    Parameters
    ----------
    dataset
        Key into :data:`DATASETS`.
    variant
        ``"structural"`` (current) or ``"geometric"`` (the previous penalty decoder).
    restrict_to_vocab
        Keep only genes present in *both* embedding vocabularies before the HVG step.
        This is part of the MODEL, not a preprocessing nicety: with ``missing_residual=False``
        every out-of-vocabulary gene gets the identical structural loading row ``softplus(-b)``,
        and on haniffa_cd8 that was 450/2500 HVGs (18 %) -- the decoder's response was to turn
        one factor into a near-constant dump holding 45 % of the total amplitude (Round A fault
        F2).  Every Round A-E number was measured with this on.  Turning it off rotates every
        cache slug: all five models retrain.
    gene_selection
        A :data:`GENE_SELECTIONS` key: train every arm on the fixed list
        ``data/<stem>_genes_<key>.txt`` written by ``00_gene_selection.ipynb`` instead of the
        inline seurat_v3 top-2500. The key becomes the gene-set name, so every cache slug and
        ``OUT_DIR``/``FIGURES_DIR`` (``_<key>`` suffix) rotate. ``None`` = the Round A-E set.
    rand_control
        Train the row-shuffled-embedding control arm. Off for exploratory variants (one GPU run
        each); on for the winner.
    seed
        ``scvi.settings.seed`` for the semantic arm (and its control). ``None`` leaves the global
        seed alone, i.e. every pre-Stage-2 run; a value enters the cache slug and ``OUT_DIR``
        (``_s<seed>``), so replicates never reload each other.
    out_suffix
        Appended to ``OUT_DIR`` / ``FIGURES_DIR`` so a second variant does not overwrite the
        first.  Defaults to ``""`` for ``structural`` and ``"_geometric"`` otherwise.
    overrides
        Shallow ``dict`` merged into the result last -- an escape hatch for one-off sweeps.

    Returns
    -------
    dict
        Every global the benchmark notebooks read, plus ``SEM_ARMS`` for callers that go
        through :func:`benchmark_modalities.train_all_models` instead of training inline.
    """
    if dataset not in DATASETS:
        raise KeyError(f"unknown dataset {dataset!r}; known: {sorted(DATASETS)}")
    if variant not in VARIANTS:
        raise KeyError(f"unknown variant {variant!r}; known: {sorted(VARIANTS)}")
    ds = DATASETS[dataset]
    var = VARIANTS[variant]

    NB_DIR = Path(nb_dir).resolve() if nb_dir is not None else find_nb_dir()
    DATA_DIR = NB_DIR / "data"
    if out_suffix is None:
        out_suffix = "" if variant == "structural" else f"_{variant}"

    # ---- gene set -------------------------------------------------------- #
    gene_set = "bothvocab" if restrict_to_vocab else "allhvg"
    HVG_TOP_N = 2500
    GENE_LIST_PATH = None
    if gene_selection is not None:
        if gene_selection not in GENE_SELECTIONS:
            raise KeyError(f"unknown gene_selection {gene_selection!r}; known: {sorted(GENE_SELECTIONS)}")
        if not restrict_to_vocab:
            raise ValueError("gene_selection lists are built inside the embedding vocabulary; "
                             "restrict_to_vocab=False has no list to load")
        gene_set = gene_selection
        HVG_TOP_N = GENE_SELECTIONS[gene_selection]["n_top"]
        GENE_LIST_PATH = DATA_DIR / f"{ds['stem']}_genes_{gene_selection}.txt"
        out_suffix = f"{out_suffix}_{gene_selection}"
    if seed is not None:
        out_suffix = f"{out_suffix}_s{int(seed)}"
    CNMF_N_ITER = 1
    CNMF_LOADINGS = "tpm"
    # cNMF variance-scales every gene before factorizing, so on a universe much larger than a
    # typical HVG set (cod03_all: 8200 genes) it would amplify thousands of low-variance genes.
    # There it runs as published instead -- factorize its own top-2000 HVGs, refit the TPM spectra
    # on every gene -- so its loadings still cover the whole universe.
    _n_genes = (len(GENE_LIST_PATH.read_text().split())
                if GENE_LIST_PATH is not None and GENE_LIST_PATH.exists() else HVG_TOP_N)
    CNMF_NUM_HIGHVAR_GENES = 2000 if (_n_genes is None or _n_genes > 2500) else None
    _cnmf_hv = "" if CNMF_NUM_HIGHVAR_GENES is None else f"_hv{CNMF_NUM_HIGHVAR_GENES}"
    N_LATENT = 10
    BATCH_KEY = ds["batch_key"]

    # ---- semantic arm ---------------------------------------------------- #
    # Round E writes final_config.json once its adoption rule has run; until then fall back to
    # the frozen Round C config.  Only the structural arm has a Round E sweep.
    round_e = NB_DIR / "benchmark_results" / "haniffa_cd8_roundE_sweep" / "final_config.json"
    sem_embedding = var["embedding"]
    # a variant may widen only the semantic arm (K_max); the baselines stay at N_LATENT and reload
    sem_kwargs = dict(var["kwargs"], n_latent=var.get("n_latent", N_LATENT))
    sem_max_epochs = var["max_epochs"]
    sem_warmup = var["warmup_epochs"]
    sem_kl_warmup = var["n_epochs_kl_warmup"]
    sem_provenance = var["provenance"]
    if variant == "structural" and round_e.exists():
        _re = json.loads(round_e.read_text())
        sem_embedding = _re["embedding"]
        sem_kwargs = dict(_re["kwargs"])
        sem_max_epochs = _re["max_epochs"]
        sem_warmup = _re["warmup_epochs"]
        sem_kl_warmup = _re["n_epochs_kl_warmup"]
        sem_provenance = f"Round E '{_re['label']}'"

    MODEL_CACHE_DIR = NB_DIR / "cache" / f".model_cache_{dataset}"
    if variant == "geometric" and not restrict_to_vocab:
        # The pre-structural checkpoints predate both `emb` and `gene_set` in the slug blob and
        # live under the old `semantic_scvi/` subdir.  Reproduce that key exactly so the legacy
        # allhvg geometric run reloads instead of burning 200 epochs -- but note its gene set
        # differs from the structural arm's, so the two are NOT directly comparable.
        SEM_CACHE = MODEL_CACHE_DIR / "semantic_scvi" / slug(
            {**sem_kwargs, "batch_key": BATCH_KEY},
            sem_max_epochs, sem_warmup, sem_kl_warmup, HVG_TOP_N)
    else:
        SEM_CACHE = MODEL_CACHE_DIR / var["cache_sub"] / slug(
            {**sem_kwargs, "emb": sem_embedding, "gene_set": gene_set, "batch_key": BATCH_KEY,
             **kl_tag(sem_kl_warmup), **({"seed": int(seed)} if seed is not None else {})},
            sem_max_epochs, sem_warmup, sem_kl_warmup, HVG_TOP_N)

    # ---- random-embedding control ---------------------------------------- #
    # Same decoder, same kwargs, same epoch budget, trained on a ROW-PERMUTED embedding
    # (`benchmark_helpers.shuffled_semantic_map`): the cosine geometry is untouched and only the
    # gene->vector correspondence is destroyed.  Its own subdir AND two extra slug fields
    # (`emb` sentinel + the permutation seed), so it can never reload the real arm's checkpoint --
    # nothing about the semantic map itself enters `train_or_load_semantic_scvi`'s cache key.
    RAND_NAME = "semantic_rand"
    RAND_MAP_SEED = 0
    SEM_RAND_CACHE = MODEL_CACHE_DIR / f"{var['cache_sub']}_randmap" / slug(
        {**sem_kwargs, "emb": f"{sem_embedding}_shuffled", "shuffle_map_seed": RAND_MAP_SEED,
         "gene_set": gene_set, "batch_key": BATCH_KEY, **kl_tag(sem_kl_warmup),
         **({"seed": int(seed)} if seed is not None else {})},
        sem_max_epochs, sem_warmup, sem_kl_warmup, HVG_TOP_N)
    RUN_RAND_CONTROL = bool(rand_control)

    # ---- EXPIMAP --------------------------------------------------------- #
    EXPIMAP_MASK_TERMS = [
        "HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_IL2_STAT5_SIGNALING",
        "HALLMARK_TNFA_SIGNALING_VIA_NFKB", "HALLMARK_INFLAMMATORY_RESPONSE",
        "HALLMARK_OXIDATIVE_PHOSPHORYLATION", "HALLMARK_GLYCOLYSIS",
        "HALLMARK_MTORC1_SIGNALING", "HALLMARK_HYPOXIA",
        "HALLMARK_E2F_TARGETS", "HALLMARK_G2M_CHECKPOINT",
    ]
    EXPIMAP_KWARGS = dict(condition_key=BATCH_KEY, recon_loss="nb", hidden_layer_sizes=(256, 256))
    EXPIMAP_N_EPOCHS, EXPIMAP_ALPHA = 400, 0.7
    EXPIMAP_ALPHA_KL, EXPIMAP_ALPHA_EPOCH_ANNEAL = 0.5, 130
    # the mask is gene-set dependent: a mask built on allhvg has the wrong number of rows once
    # restrict_to_vocab drops genes, so key the file on the gene set too
    EXPIMAP_MASK_GMT = DATA_DIR / f"{ds['stem']}_{gene_set}_expimap_hallmark.gmt"
    # mod4 held-out eval: drop EXPIMAP's own mask programs from H/C2 (applied to ALL models) so
    # its enrichment isn't circular -- its factors ARE those HALLMARK terms.  C7 is mask-disjoint.
    if EXPIMAP_MASK_GMT.exists():
        mod4_held_out = [ln.split("\t")[0]
                         for ln in EXPIMAP_MASK_GMT.read_text().splitlines() if ln.strip()]
    else:
        mod4_held_out = list(EXPIMAP_MASK_TERMS)

    GEOM_SPACES = ("geneformer", "genept")

    cfg = {
        # ---- identity ----
        "DATASET": dataset,
        "VARIANT": variant,
        "SEM_NAME": var["model_name"],
        # ---- paths ----
        "NB_DIR": NB_DIR,
        "DATA_DIR": DATA_DIR,
        "ADATA_PATH": DATA_DIR / f"{ds['stem']}.h5ad",
        "GENEPT_PICKLE_PATH": DATA_DIR / "GenePT_gene_protein_embedding_model_3_text.pickle",
        "LIB1_GMT": DATA_DIR / "lib1_immune.gmt",
        "LIB2_GMT": DATA_DIR / f"{ds['lib2']}.gmt",
        "OUT_DIR": NB_DIR / "benchmark_results" / f"{dataset}_modalities{out_suffix}",
        "FIGURES_DIR": NB_DIR / "figures" / f"benchmark_modalities_{dataset}{out_suffix}",
        "MODEL_CACHE_DIR": MODEL_CACHE_DIR,
        # ---- preprocessing / shared ----
        "RESTRICT_TO_VOCAB": restrict_to_vocab,
        "_GENE_SET": gene_set,
        "SEMANTIC_CACHE_GENEFORMER": DATA_DIR / f"{ds['stem']}_geneformer_{gene_set}.pt",
        "SEMANTIC_CACHE_GENEPT": DATA_DIR / f"{ds['stem']}_genept_{gene_set}.pt",
        "GENEFORMER_FULL_CACHE": DATA_DIR / f"{ds['stem']}_geneformer.pt",      # all genes
        "GENEPT_FULL_CACHE": DATA_DIR / f"{ds['stem']}_genept_3large.pt",       # ditto
        "HVG_TOP_N": HVG_TOP_N,
        "HVG_FLAVOR": "seurat_v3",
        "GENE_SELECTION": gene_selection,
        "GENE_LIST_PATH": GENE_LIST_PATH,   # None -> inline seurat_v3 top HVG_TOP_N
        "SUBSAMPLE_N": 40000,
        "N_LATENT": N_LATENT,
        "BATCH_KEY": BATCH_KEY,
        "GENE_MAPPING": ("feature_id", "feature_name"),
        # the random-embedding control is a full model (it has a cell latent), so it rides this one
        # list into every modality -- no separate loadings-only name list any more
        "MODEL_NAMES": ([var["model_name"], "ldvae_nn", "schpf_k10", "cnmf_k10", "expimap_k10"]
                        + ([RAND_NAME] if RUN_RAND_CONTROL else [])),
        # ---- semantic arm ----
        "SEM_EMBEDDING": sem_embedding,
        "SEM_SEED": None if seed is None else int(seed),
        # the judge's embedding-compactness evidence always reads Geneformer, whatever the arm was
        # trained on -- otherwise a PCA-embedding arm would be judged partly by its own embedding
        "JUDGE_EMBEDDING": "geneformer",
        "SEM_KWARGS": sem_kwargs,
        "SEM_MAX_EPOCHS": sem_max_epochs,
        "SEM_WARMUP": sem_warmup,
        "SEM_KL_WARMUP": sem_kl_warmup,
        "SEM_PROVENANCE": sem_provenance,
        "SEM_CACHE": SEM_CACHE,
        # ---- random-embedding control (row-permuted map, same architecture) ----
        "RUN_RAND_CONTROL": RUN_RAND_CONTROL,
        "RAND_NAME": RAND_NAME,
        "RAND_MAP_SEED": RAND_MAP_SEED,
        "SEM_RAND_CACHE": SEM_RAND_CACHE,
        # for callers that go through bm.train_all_models rather than training inline; the
        # slugged SEM_ARMS path is the only one that cannot reload another variant's checkpoint
        "SEM_ARMS": {var["model_name"]: dict(
            embedding=sem_embedding, kwargs=sem_kwargs, max_epochs=sem_max_epochs,
            warmup_epochs=sem_warmup, n_epochs_kl_warmup=sem_kl_warmup)},
        # ---- LDVAE+ ----
        "LDVAE_MAX_EPOCHS": 250,
        "LDVAE_KWARGS": dict(n_hidden=128, n_latent=N_LATENT, n_layers=1, dropout_rate=0.1,
                             gene_likelihood="nb", weights_positive=True, use_batch_norm=False,
                             n_epochs_kl_warmup=LDVAE_KL_WARMUP),
        "LDVAE_CACHE": MODEL_CACHE_DIR / (f"ldvae_nn_{gene_set}_batch_{BATCH_KEY or 'none'}"
                                          + (f"_{KL_WARMUP_FIX}_w{LDVAE_KL_WARMUP}" if LDVAE_KL_WARMUP else "")),
        # ---- scHPF / cNMF ----
        "N_FACTORS": N_LATENT,
        "SCHPF_CACHE": MODEL_CACHE_DIR / f"schpf_k10_{gene_set}.pkl",
        # n_iter and the spectra choice are part of the cache key: neither is hashed anywhere else,
        # so without them changing either silently reloads the previous pickle.
        "CNMF_CACHE": MODEL_CACHE_DIR / f"cnmf_k10_{gene_set}_n{CNMF_N_ITER}_{CNMF_LOADINGS}{_cnmf_hv}.pkl",
        "CNMF_RUN_SUB": f"cnmf_k10_{gene_set}_n{CNMF_N_ITER}{_cnmf_hv}_run",
        # 1 replicate = single-run parity with the VAE arms, which get one seed each.  The published
        # cNMF default is 20; that run's cache stays readable under its own name, so both can be
        # reported side by side rather than silently redefining "cNMF".
        "CNMF_N_ITER": CNMF_N_ITER,
        "CNMF_DENSITY_THRESHOLD": 0.5,     # consensus outlier-spectra filter
        "CNMF_NUM_HIGHVAR_GENES": CNMF_NUM_HIGHVAR_GENES,   # None -> ALL pipeline genes
        "CNMF_BETA_LOSS": "frobenius",
        "CNMF_INIT": "random",
        # "tpm" (non-negative, expression units) NOT "score": gene_spectra_score is already z-scored
        # across programs, so it would be transformed twice; tpm is also the count-scale loading the
        # "impact" readout expects of an additive (NMF-type) arm.
        "CNMF_LOADINGS": CNMF_LOADINGS,
        # ---- EXPIMAP ----
        "EXPIMAP_MASK_TERMS": EXPIMAP_MASK_TERMS,
        "EXPIMAP_SOURCE_GMT": DATA_DIR / "lib1_immune.gmt",
        "EXPIMAP_MASK_GMT": EXPIMAP_MASK_GMT,
        "EXPIMAP_N_EPOCHS": EXPIMAP_N_EPOCHS,
        "EXPIMAP_ALPHA": EXPIMAP_ALPHA,
        "EXPIMAP_ALPHA_KL": EXPIMAP_ALPHA_KL,
        "EXPIMAP_ALPHA_EPOCH_ANNEAL": EXPIMAP_ALPHA_EPOCH_ANNEAL,
        "EXPIMAP_KWARGS": EXPIMAP_KWARGS,
        "EXPIMAP_CACHE": MODEL_CACHE_DIR / "expimap_k10" / slug(
            {**EXPIMAP_KWARGS, "terms": tuple(EXPIMAP_MASK_TERMS), "gene_set": gene_set,
             "alpha": EXPIMAP_ALPHA, "alpha_kl": EXPIMAP_ALPHA_KL,
             "alpha_epoch_anneal": EXPIMAP_ALPHA_EPOCH_ANNEAL},
            EXPIMAP_N_EPOCHS, 0, EXPIMAP_ALPHA_EPOCH_ANNEAL, HVG_TOP_N),
        # ---- force-retrain switches ----
        "FORCE_TRAIN": dict(semantic=False, ldvae=False, schpf=False, cnmf=False, expimap=False,
                            rand=False),
        # ---- modality knobs ----
        "SPARSITY_MASS_FRAC": 0.9,   # mod1: #genes to reach this fraction of loading mass
        "SPARSITY_EPS": 1e-9,        # mod1: |loading|>eps counts as "used" (structural-zero safe)
        "COLLIN_THRESHOLD": 0.5,     # mod2: |r| above this counts as a redundant program pair
        "N_TOP": 30,                 # mod4: top genes per factor for enrichment
        "Q_THRESH": 0.05,            # mod4: BH-adjusted p threshold
        "ER_THRESH": 2.0,            # mod4: fold-enrichment ("large effect") threshold
        "BEST_BY": "pval",           # mod4: best program per factor by "pval" or "ER"
        # mod4 / mod6 / mod10 ranking basis, applied to EVERY arm. "impact" (2026-09-25,
        # benchmark_modalities.impact_loadings) ranks genes by each factor's effect on expected
        # expression; "specificity" (per-gene z across factors) ignored expression and named log-linear
        # factors by genes whose counts barely move (structural 4.8 -> 6.1, LDVAE+ 2.9 -> 5.7).
        "MOD4_MOD6_RANK_BY": "impact",
        "BIO_VARS": list(ds["bio_vars"]),
        "BATCH_VARS": list(ds["batch_vars"]),
        # mod5b: donors nest the donor-level biology; the batch key nests donors when it is a
        # site/centre (haniffa: Site), and is the donor itself elsewhere -> no site stratum
        "DONOR_KEY": "donor_id",
        "SITE_KEY": BATCH_KEY if BATCH_KEY != "donor_id" else None,
        "MOD5B_N_PERM": 1000,
        "MOD4_HELD_OUT_TERMS": mod4_held_out,
        # ---- modality 6: factor biology-quality judge (0-10, LLM) ----
        "RUN_QUALITY_AGENT": True,   # a few `claude -p` calls; cached, so re-runs are free
        "CELL_TYPE_CONTEXT": ds["context"],
        "QUALITY_MODEL": "sonnet",   # claude -p alias; "haiku" for cheap iterations
        "N_CONTROLS": 12,            # random gene lists calibrating the 0-10 floor
        "QUALITY_CACHE": NB_DIR / "cache" / "factor_quality_cache.pkl",   # shared across notebooks
        # The floor for this modality is the trained random-embedding arm (`RUN_RAND_CONTROL`),
        # which replaced Round A's data-free k-means-on-the-embedding control.  Round A's warning
        # still stands: k-means scored 4.3 against the trained decoder's 5.4, and Rounds A-E never
        # separated a real embedding from a shuffled one on modalities 1-7 -- only the zero-shot
        # held-out-gene axis did.
        # ---- report sections (mod3 stability is not computed; see the notebook's note) ----
        "REPORT_SECTIONS": ("sparsity", "collinearity", "best_program", "metadata",
                            "quality", "geometry"),
        # ---- modality 7: gene-pair geometry (embedding space vs learned loading space) ----
        "GEOM_N_GENES": 1500,        # shared random sample of genes valid in every map
        "GEOM_SEED": 0,
        "GEOM_WHITEN_PCS": 2,        # top-PC deflation for the whitened variant
        "GEOM_KNN_K": 20,            # local kNN-Jaccard column; None to skip
        "GEOM_SPACES": GEOM_SPACES,
        # held out = whichever embedding the semantic arm was NOT trained on
        "GEOM_HELDOUT": tuple(s for s in GEOM_SPACES if s != sem_embedding),
        # ---- modality 9: held-out-gene zero-shot recovery ----
        # Constants are Round C's, reused verbatim (they were pre-registered before any r was
        # computed; see benchmark_results/haniffa_cd8_roundC_pregistered/).  One gene split, one
        # training seed: Round C's 2x2 replication is not repeated here.
        "MOD9_GENE_HOLDOUT_FRAC": 0.2,
        "MOD9_SPLIT_SEED": 1,          # split seed 0 is retired (it produced Round B's artifact)
        "MOD9_TRAIN_SEED": 0,
        "MOD9_MIN_DETECTION_RATE": 0.10,   # PRIMARY power filter, model-free
        "MOD9_SENSITIVITY_THRESHOLDS": (0.05, 0.10, 0.20),
        "MOD9_CELL_FIT_FRAC": 0.5,     # cells for the oracle ridge fit; scoring is on the rest
        "MOD9_KNN_K": 15,              # prior-only baseline neighbourhood
        "MOD9_ORACLE_L2": 1e-3,
        "MOD9_MIN_CELLS_PER_BATCH": 200,
        "MOD9_SHUFFLE_MAP_SEED": 0,    # matched null: row-permuted embedding
        "MOD9_LEAK_TOL": 0.05,         # cell-shuffled prediction must land below this
    }
    if overrides:
        cfg.update(overrides)
    cfg["OUT_DIR"].mkdir(parents=True, exist_ok=True)
    cfg["FIGURES_DIR"].mkdir(parents=True, exist_ok=True)
    return cfg


def describe(cfg):
    """The provenance banner the notebooks print after ``globals().update(cfg)``."""
    return (f"NB_DIR = {cfg['NB_DIR']}\n"
            f"OUT_DIR = {cfg['OUT_DIR']}\n"
            f"SemanticSCVI: {cfg['SEM_PROVENANCE']} | arm={cfg['SEM_NAME']} "
            f"| decoder={cfg['SEM_KWARGS'].get('decoder_mode', 'penalty')} "
            f"| embedding={cfg['SEM_EMBEDDING']} | gene set={cfg['_GENE_SET']} "
            f"| held-out geometry={cfg['GEOM_HELDOUT']}\n"
            f"cache = {cfg['SEM_CACHE']}"
            f"{'' if cfg['SEM_CACHE'].exists() else '   (MISSING -> will train)'}\n"
            f"mod4 held-out terms ({len(cfg['MOD4_HELD_OUT_TERMS'])}): "
            f"{cfg['MOD4_HELD_OUT_TERMS']}")


# --------------------------------------------------------------------------- #
# S5: one-at-a-time parameter sweep around the adopted structural arm (semantic_v3)
# --------------------------------------------------------------------------- #
#: name -> (kwargs overrides, train overrides); benchmark_results/haniffa_cd8_additive_sweep/grid_s5.json
#: is generated from this, so the sweep script and nb01/nb04 (variants s5_<name>) share cache slugs.
S5_GRID = {
    "ref": ({}, {}),
    "bq80": ({"b_quantile": 0.8}, {}),
    "bq95": ({"b_quantile": 0.95}, {}),
    "smax20": ({"logit_scale_max": 20.0}, {}),
    "smax60": ({"logit_scale_max": 60.0}, {}),
    "sfix15": ({"learn_scale": False}, {}),
    "decor0": ({"decorrelation_loss_weight": 0}, {}),
    "decor30": ({"decorrelation_loss_weight": 30}, {}),
    "akmeans": ({"alpha_init": "kmeans"}, {}),
    "anmf": ({"alpha_init": "nmf"}, {}),
    "hid256": ({"n_hidden": 256}, {}),
    "klw50": ({}, {"n_epochs_kl_warmup": 50}),
    "ep400": ({}, {"max_epochs": 400}),
    "softplus": ({"activity": "softplus"}, {}),
}
for _n, (_kw, _tr) in S5_GRID.items():
    _b = VARIANTS["semantic_v3_learnscale"]   # S5 ran around the first semantic_v3
    VARIANTS[f"s5_{_n}"] = dict(
        _b, kwargs=dict(_b["kwargs"], **_kw),
        max_epochs=_tr.get("max_epochs", _b["max_epochs"]),
        n_epochs_kl_warmup=_tr.get("n_epochs_kl_warmup", _b["n_epochs_kl_warmup"]),
        provenance=f"S5 sweep around semantic_v3: {_n} {_kw or ''}{_tr or ''}".strip())
