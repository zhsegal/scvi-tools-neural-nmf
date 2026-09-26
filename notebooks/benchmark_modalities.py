"""Modality factor-model comparison (companion to ``four_way_benchmark_*``).

Self-contained metrics + plots + HTML report for comparing factor models
(SemanticSCVI, LDVAE+, scHPF, cNMF, EXPIMAP) along seven interpretable axes:

  1. gene sparsity        — few important genes per factor (good) vs all genes
  2. program independence — pairwise factor collinearity (some allowed, not too much)
  3. stability            — retrain on fewer cells -> matched factors recur
  4. MSigDB best-program  — fraction of factors whose best library program is
                            significant (BH q) AND large-effect (fold enrichment)
  5. factor<->metadata     — factors track biological metadata, not batch
  6. factor biology quality — evidence-grounded LLM judge, integer 0-10 per factor
                            (10 = textbook single program, 5 = mixture, 0 = garbage),
                            calibrated against random-gene control lists
  7. gene-pair geometry   — Spearman r between gene-pair distances in gene-embedding
                            space and in the model's loading space; scored on a HELD-OUT
                            embedding (the training one is circular) + a shuffled-gene null

Reuses the training wrappers in ``benchmark_helpers`` / ``train_schpf`` for
stability retrains. Every adapter exposes ``.get_loadings()`` (genes x factors DataFrame
indexed by ``adata.var_names``) and ``.get_latent_representation()`` (cells x K).
"""
from __future__ import annotations

import base64
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from scipy.stats import hypergeom
from statsmodels.stats.multitest import multipletests

LIB_ORDER = ("H", "C2_immune", "C7")
LIB_TITLES = {"H": "Hallmark", "C2_immune": "Curated immune", "C7": "Immune signatures"}


# --------------------------------------------------------------------------- #
# Shared figure style — public-facing labels, one colour per arm, one rcParams set
# --------------------------------------------------------------------------- #
#: model slug -> the name that goes on a figure. Keep these free of internal jargon:
#: the figures are read outside this repo, where `expimap_k10` or `semantic_rand` mean nothing.
DISPLAY_NAMES = {
    "semantic_structural": "SemanticSCVI",
    "semantic_geom": "SemanticSCVI",
    "ldvae_nn": "LDVAE+",
    "schpf_k10": "scHPF",
    "cnmf_k10": "cNMF",
    "expimap_k10": "expiMap",
    "semantic_rand": "Random embedding",
    "semantic_gated": "SemanticSCVI (gated)",
    "semantic_additive": "SemanticSCVI (additive)",
    "semantic_struct_nn": "SemanticSCVI (non-neg z)",
    "semantic_struct_q97": "SemanticSCVI (q=0.97)",
    "semantic_additive_k24": "SemanticSCVI (additive, K≤24)",
    "semantic_additive_pca": "Additive (PCA embedding)",
    # perturbation-transfer arms (notebooks 03-05): the same three latents under different slugs
    "semantic": "SemanticSCVI",
    "nmf": "LDVAE+",
    "scvi": "scVI",
}

#: one stable colour per arm so a model keeps its colour across every modality figure
MODEL_COLORS = {
    "semantic_structural": "#1a4d7a",
    "semantic_geom": "#1a4d7a",
    "ldvae_nn": "#4c94c4",
    "schpf_k10": "#2a9d8f",
    "cnmf_k10": "#e9c46a",
    "expimap_k10": "#f4a261",
    "semantic_rand": "#b8bcc0",
    "semantic_gated": "#6a3d9a",
    "semantic_additive": "#b2182b",
    "semantic_struct_nn": "#2c7f6f",
    "semantic_struct_q97": "#3a6ea5",
    "semantic_additive_k24": "#b2182b",
    "semantic_additive_pca": "#d6604d",
    "semantic": "#1a4d7a",
    "nmf": "#4c94c4",
    "scvi": "#2a9d8f",
}
_FALLBACK_COLOR = "#9aa0a6"

#: shift-estimator -> label/colour for the perturbation notebooks. Same ramp as MODEL_COLORS so a
#: figure grouped by estimator reads as part of the same system as one grouped by model; the
#: oracle is the grey upper bound, matching how `semantic_rand` marks the floor above.
ESTIMATOR_NAMES = {"learned": "Learned", "hand": "Global δ", "oracle": "Oracle δ"}
ESTIMATOR_COLORS = {"learned": "#1a4d7a", "hand": "#e9c46a", "oracle": "#b8bcc0"}

#: gene-set library colours, drawn from the same ramp as MODEL_COLORS so the enrichment bars
#: read as part of the same figure system rather than a separate palette
LIB_COLORS = {"H": "#1a4d7a", "C2_immune": "#4c94c4", "C7": "#83c5be"}
_LIB_FALLBACK = ("#2a9d8f", "#e9c46a", "#f4a261")


def _lib_pal(libs):
    """One colour per gene-set library, in the given order."""
    return [LIB_COLORS.get(l, _LIB_FALLBACK[i % len(_LIB_FALLBACK)])
            for i, l in enumerate(libs)]

_STYLE = {
    "figure.dpi": 110,
    "savefig.bbox": "tight",
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.titleweight": "medium",
    "axes.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "figure.titlesize": 8.5,
    "legend.frameon": False,
}


def apply_style():
    """Apply the shared rcParams. Idempotent, so a module reload in a live kernel is safe."""
    mpl.rcParams.update(_STYLE)


apply_style()


def _labels(order):
    """Public-facing tick labels for a list of model slugs."""
    return [DISPLAY_NAMES.get(m, m) for m in order]


def _pal(order):
    """One colour per model slug, in the given order."""
    return [MODEL_COLORS.get(m, _FALLBACK_COLOR) for m in order]


#: public aliases -- the perturbation notebooks plot inline rather than through the plot_*
#: functions here, so they need the same label/colour/tick helpers by a public name.
labels = _labels
palette = _pal


def estimator_labels(order):
    """Public-facing legend labels for a list of shift-estimator slugs."""
    return [ESTIMATOR_NAMES.get(e, e) for e in order]


def estimator_palette(order):
    """One colour per shift-estimator slug, in the given order."""
    return [ESTIMATOR_COLORS.get(e, _FALLBACK_COLOR) for e in order]


#: obs column -> figure label, so metadata axes do not show raw column names
VAR_LABELS = {
    "cell_type": "Cell type", "cell_type_lowres": "Cell type", "Source": "Tissue source",
    "Status": "Disease status", "Site": "Site", "donor_id": "Donor", "Pool_ID": "Sequencing pool",
    "batch": "Batch", "Sample": "Sample", "patient_id": "Patient",
}


def _var_label(v):
    return VAR_LABELS.get(v, str(v).replace("_", " ").capitalize())


def _model_ticks(ax, order, *, rotation=30):
    """Consistent x-axis model labels: display names, right-aligned, no axis label."""
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(_labels(order), rotation=rotation,
                       ha="right" if rotation else "center")
    ax.set_xlabel("")
    ax.grid(axis="x", visible=False)


model_ticks = _model_ticks


# --------------------------------------------------------------------------- #
# Figure export — hybrid SVG (editable text + rasterized data points)
# --------------------------------------------------------------------------- #
def _rasterize(*axes):
    """Rasterize the data-point artists (scatter/strip collections, heatmaps) on each ax,
    so a hybrid SVG keeps axes/text as vector paths but pixelates dense point clouds."""
    for ax in axes:
        for coll in ax.collections:
            coll.set_rasterized(True)


def _save(fig, png_path, svg_path=None, dpi_png=150, dpi_svg=300):
    """Save PNG (for the HTML report) and, if requested, a paper-ready hybrid SVG:
    text stays editable (``svg.fonttype='none'``), rasterized artists render at high dpi."""
    fig.savefig(png_path, dpi=dpi_png, bbox_inches="tight")
    if svg_path is not None:
        with mpl.rc_context({"svg.fonttype": "none"}):
            fig.savefig(svg_path, format="svg", dpi=dpi_svg, bbox_inches="tight")


# --------------------------------------------------------------------------- #
# Shared extraction
# --------------------------------------------------------------------------- #
def get_loadings_dict(models):
    """{name: genes x factors DataFrame} from each adapter's ``.get_loadings()``."""
    return {name: m.get_loadings() for name, m in models.items()}


def get_latent_dict(models):
    """{name: cells x K ndarray} from each adapter's ``.get_latent_representation()``."""
    return {name: np.asarray(m.get_latent_representation()) for name, m in models.items()}


def drop_inactive_factors(loadings_dict, latent_dict, models, *, thr=0.01):
    """Drop the latent units a VAE switched off (active-unit criterion, Burda et al. 2016).

    With K_max above what the data needs, the KL term collapses spare units onto the prior. Their
    posterior mean is flat across cells (Var_cells E[z_k] < ``thr``), and their loadings stay
    wherever the embedding put them. Judging such a unit would score the prior, not the model. At
    K=10 the additive decoder's two collapsed units had variance 0.000 / 0.001 against >= 0.2 for
    every live one, so the cut is not delicate. Only ``models`` are touched.

    Returns ``(loadings_dict, latent_dict, report)``, where report = {model: (kept, total)}.
    """
    loadings_dict, latent_dict, report = dict(loadings_dict), dict(latent_dict), {}
    for m in models:
        if m not in latent_dict:
            continue
        Z = np.asarray(latent_dict[m])
        keep = Z.var(axis=0) >= thr
        report[m] = (int(keep.sum()), int(keep.size))
        latent_dict[m] = Z[:, keep]
        loadings_dict[m] = loadings_dict[m].loc[:, keep]
    return loadings_dict, latent_dict, report


def specificity_loadings(loadings_dict, *, eps=1e-9):
    """Per-gene z across factors — the SAME ranking basis for every arm.

    Modalities 4 and 6 rank a factor's genes with ``L[f].nlargest(n_top)``, so what they measure
    depends on what kind of object an arm hands over. cNMF's ``gene_spectra_score`` is already
    z-scored across programs (a *specificity* ranking) while every other arm hands raw decoder
    weights (an *abundance* ranking dominated by mean expression) — on haniffa_cd8 the two rankings
    share only 9 of 30 genes per factor, so 70 % of the list cNMF was judged on came from that
    choice alone, and the semantic arm paid for it with a ribosomal-protein factor and a platelet
    factor. This puts every arm on the specificity footing:

        Z[g, k] = (W[g, k] - mean_k W[g, :]) / std_k W[g, :])

    A row with ``std <= eps`` (EXPIMAP's genes outside every mask program, any constant row) becomes
    all-zero rather than NaN — ``nlargest`` must never see NaN. Mixed-sign input is fine; the output
    is signed and zero-mean by construction, so ``nlargest(n)`` reads as "furthest above this gene's
    own cross-factor mean".

    Scoped to mod4/mod6 on purpose. It is WRONG for mod1 (:func:`compute_sparsity` reads structural
    zeros), mod7 (:func:`compute_gene_geometry` filters genes on ``|L|.sum(1) > 0``), mod8 and mod9,
    which all need the raw pre-link scale.
    """
    out = {}
    for name, L in loadings_dict.items():
        W = L.to_numpy(dtype=float)
        mu = W.mean(axis=1, keepdims=True)
        sd = W.std(axis=1, keepdims=True)
        ok = sd > eps
        Z = np.where(ok, (W - mu) / np.where(ok, sd, 1.0), 0.0)
        out[name] = pd.DataFrame(Z, index=L.index, columns=L.columns)
    return out


#: arms whose decoder is log-linear, ``px = softmax_g(sum_k h_k W_gk + ...)`` -- for them a loading is a
#: log-fold-change, not an amount of expression (see :func:`impact_loadings`)
_LOGLINEAR_ARMS = ("semantic_structural", "semantic_struct", "semantic_geom", "semantic_gated",
                   "semantic_scvi", "ldvae", "expimap")


def _arm_link(name, names):
    """``"loglinear"`` or ``"count"``; the shuffled-map control takes its real arm's link."""
    if name.startswith("semantic_rand"):
        real = [n for n in names if n.startswith("semantic") and not n.startswith("semantic_rand")]
        name = real[0] if real else name
    return "loglinear" if name.startswith(_LOGLINEAR_ARMS) else "count"


def impact_loadings(loadings_dict, adata, *, layer=None):
    """Each factor's effect on each gene's expected expression share, centred across factors.

    Specificity z ranks a gene by where its loading sits among the factors, whatever the gene's
    expression, which for a log-linear decoder names factors by genes whose counts barely move: a
    loading there is a log-fold-change, and ``d px_g / d h_k = px_g (W_gk - sum_g' px_g' W_g'k)``
    puts the expression share ``px_g`` in front of it. Count-scale arms already carry the effect in
    their loading (additive ``beta_gk``: ``d px_g / d h_k`` is proportional to ``beta_gk - px_g``;
    cNMF / scHPF gene scores are their own expression-effect readouts), so they are only centred.
    Centring across factors (per gene) removes the part every factor shares, as the z does.
    ``px_g`` = mean over cells of each cell's library-normalized counts.
    """
    import scipy.sparse as sp

    X = adata.layers[layer] if layer is not None else (
        adata.layers["counts"] if "counts" in adata.layers else adata.X)
    lib = np.asarray(X.sum(axis=1)).ravel()
    lib[lib == 0] = 1.0
    Xn = sp.diags(1.0 / lib) @ X if sp.issparse(X) else X / lib[:, None]
    px = pd.Series(np.asarray(Xn.mean(axis=0)).ravel(), index=adata.var_names.astype(str))
    names = list(loadings_dict)
    out = {}
    for name, L in loadings_dict.items():
        W = L.to_numpy(dtype=float)
        if _arm_link(name, names) == "loglinear":
            p = px.reindex(L.index.astype(str)).fillna(0.0).to_numpy()[:, None]
            p = p / max(p.sum(), 1e-12)
            E = p * (W - (p * W).sum(axis=0, keepdims=True))
        else:
            E = W
        out[name] = pd.DataFrame(E - E.mean(axis=1, keepdims=True), index=L.index, columns=L.columns)
    return out


def _rank_basis(loadings_dict, rank_by, keep_genes=None, adata=None):
    """Loadings as mod4/mod6 should rank them. ``rank_by`` is ``"specificity"``, ``"raw"`` or
    ``"impact"`` (:func:`impact_loadings`, needs ``adata``).

    ``keep_genes`` restricts which genes may be ranked — the same set for every arm. On the Round
    A-E gene set 50-68 % of each VAE arm's top-30 were genes detected in <1 % of cells, which the
    specificity z (per-gene, across factors) saturates on. Row subsetting commutes with that z, so
    filtering before or after is the same thing; the impact readout is computed on every gene first.
    """
    if rank_by == "impact":
        if adata is None:
            raise ValueError("rank_by='impact' needs adata (expression shares)")
        loadings_dict = impact_loadings(loadings_dict, adata)
    if keep_genes is not None:
        keep = pd.Index(keep_genes)
        loadings_dict = {k: L[L.index.isin(keep)] for k, L in loadings_dict.items()}
    if rank_by == "specificity":
        return specificity_loadings(loadings_dict)
    if rank_by in ("raw", "impact"):
        return loadings_dict
    raise ValueError(f"rank_by must be 'specificity', 'raw' or 'impact', got {rank_by!r}")


def symbol_map(adata, gene_mapping):
    """Return (id->symbol dict, universe set of symbols) from ``adata.var``.

    ``gene_mapping = (source_col, target_col)`` e.g. ("feature_id", "feature_name").
    Loadings are indexed by ``adata.var_names``; map those to symbols.
    """
    src, tgt = gene_mapping
    var = adata.var
    if src in var and (var.index == var[src]).all():
        idmap = dict(zip(var.index, var[tgt]))
    elif src in var:
        idmap = dict(zip(var[src], var[tgt]))
    else:
        idmap = dict(zip(var.index, var[tgt])) if tgt in var else {}
    universe = set(idmap.values()) if idmap else set(var.index)
    return idmap, universe


# --------------------------------------------------------------------------- #
# Modality 1 — gene sparsity
# --------------------------------------------------------------------------- #
def _gini(w):
    x = np.sort(np.abs(np.asarray(w, float)))
    n = x.size
    s = x.sum()
    if n == 0 or s == 0:
        return np.nan
    idx = np.arange(1, n + 1)
    return float(np.sum((2 * idx - n - 1) * x) / (n * s))


def _eff_genes(w):
    """Inverse participation ratio of normalized |loadings| (lower = sparser)."""
    x = np.abs(np.asarray(w, float))
    s = x.sum()
    if s == 0:
        return np.nan
    p = x / s
    return float(1.0 / np.sum(p ** 2))


def _genes_to_mass(w, frac):
    x = np.sort(np.abs(np.asarray(w, float)))[::-1]
    s = x.sum()
    if s == 0:
        return np.nan
    c = np.cumsum(x) / s
    return int(np.searchsorted(c, frac) + 1)


def _eff_n(p):
    """Effective number of components = exp(entropy) of a normalized weight vector."""
    p = np.asarray(p, float)
    s = p.sum()
    if not np.isfinite(s) or s <= 0:
        return np.nan
    p = p / s
    return float(np.exp(-np.sum(p * np.log(p + 1e-12))))


def compute_factor_usage(loadings_dict, latent_dict, *, dead_frac=0.01, mass_frac=0.5,
                         active_var=0.01):
    """Modality 8 — how much of the factor budget a model actually uses.

    None of modalities 1-7 can see factor collapse: ``frac_used`` is ~1.0 by construction for any
    softplus decoder, mod4/mod6 score ``nlargest(30)`` (a zero-usage factor still yields a perfect
    gene list), mod5 reduces with ``max`` over factors, and mod2's ``nanmean`` drops constant latent
    columns. Measured on haniffa_cd8, the random-embedding structural control had 6 of 10 factors
    reduced to 1-2 genes and still topped two leaderboard columns.

    The amplitude used here is **gauge-invariant**::

        u_k = std_cells(z_k) * std_genes(W[:, k])

    ``px_scale = softmax_genes(W z + offset)``, so (a) adding a constant to a column of ``W`` changes
    nothing, and (b) scaling column ``k`` by ``c`` while scaling ``z_k`` by ``1/c`` changes nothing.
    An L1/L2 column norm therefore counts the softmax **null direction**: a near-constant column looks
    dominant while contributing almost nothing. On the structural model, L1 mass gives an effective K
    of 2.98 vs 5.52 for the spread — the L1 reading overstates the collapse, and an L1-based
    regularizer would be satisfied by inflating null space.

    ``w_null_ratio`` = ``mean_genes(W_k)/std_genes(W_k)`` exposes that separately (> 1 = the column is
    mostly softmax kernel; the random control's dominant factor reaches ~25).

    Returns ``(detail, summary)``. detail: one row per (Model, Factor) with ``usage``, ``amplitude``,
    ``z_std``, ``w_std``, ``w_null_ratio``, ``genes_to_mass``, ``is_dead``, ``is_active_unit``.
    summary: per model ``eff_n_factors`` (exp entropy of usage), ``eff_n_factors_ipr``,
    ``max_usage_share``, ``n_dead``, ``n_active_units``, ``median_breadth``.
    """
    rows = []
    for model, L in loadings_dict.items():
        W = L.to_numpy()
        Z = np.asarray(latent_dict[model], float)
        if Z.shape[1] != W.shape[1]:
            raise ValueError(f"{model}: latent has {Z.shape[1]} factors, loadings {W.shape[1]}")
        z_std, w_std, w_mean = Z.std(0), W.std(0), W.mean(0)
        amp = z_std * w_std
        tot = amp.sum()
        usage = amp / tot if tot > 0 else np.full_like(amp, np.nan)
        z_var = Z.var(0)
        for k, f in enumerate(L.columns):
            rows.append(dict(
                Model=model, Factor=str(f), usage=float(usage[k]), amplitude=float(amp[k]),
                z_std=float(z_std[k]), w_std=float(w_std[k]),
                w_null_ratio=float(w_mean[k] / w_std[k]) if w_std[k] > 0 else np.nan,
                genes_to_mass=_genes_to_mass(W[:, k], mass_frac),
                is_dead=bool(amp[k] < dead_frac * np.nanmax(amp)),
                is_active_unit=bool(z_var[k] > active_var),
            ))
    detail = pd.DataFrame(rows)
    g = detail.groupby("Model", sort=False)
    summary = pd.DataFrame({
        "Model": list(g.groups),
        "eff_n_factors": [_eff_n(d["amplitude"].to_numpy()) for _, d in g],
        "eff_n_factors_ipr": [_eff_genes(d["amplitude"].to_numpy()) for _, d in g],
        "max_usage_share": [float(d["usage"].max()) for _, d in g],
        "n_dead": [int(d["is_dead"].sum()) for _, d in g],
        "n_active_units": [int(d["is_active_unit"].sum()) for _, d in g],
        "median_breadth": [float(d["genes_to_mass"].median()) for _, d in g],
        "max_null_ratio": [float(d["w_null_ratio"].max()) for _, d in g],
        "n_factors": [len(d) for _, d in g],
    })
    return detail, summary


def plot_factor_usage(detail, summary, out_path, model_order=None, svg_path=None):
    """Per-factor gauge-invariant usage (stacked) + effective-K bar + breadth."""
    order = [m for m in (model_order or list(summary["Model"])) if m in set(summary["Model"])]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(max(9, 1.9 * len(order)), 3.2))

    x = np.arange(len(order))
    k_max = int(detail.groupby("Model")["Factor"].count().max())
    cmap = plt.get_cmap("tab20")
    for m_i, m in enumerate(order):
        d = detail[detail.Model == m].sort_values("usage", ascending=False)
        bottom = 0.0
        for j, (_, r) in enumerate(d.iterrows()):
            a1.bar(m_i, r["usage"], bottom=bottom, color=cmap(j % 20), width=0.7,
                   edgecolor="white", linewidth=0.3)
            bottom += r["usage"]
    a1.axhline(1.0 / k_max, ls="--", lw=1, color="#e76f51")
    a1.text(len(order) - 0.5, 1.0 / k_max, " even split", fontsize=6, va="bottom", ha="right",
            color="#e76f51")
    a1.set_xticks(x); a1.set_xticklabels(order, rotation=45, ha="right", fontsize=7)
    a1.set_ylabel("share of usage  std(z)·std(W)")
    a1.set_title("Factor usage (gauge-invariant)", fontsize=8)

    s = summary.set_index("Model").reindex(order)
    a2.bar(x, s["eff_n_factors"], color="#1a4d7a", width=0.6)
    a2.axhline(k_max, ls="--", lw=1, color="0.5")
    a2.text(len(order) - 0.5, k_max, " K", fontsize=6, va="bottom", ha="right", color="0.5")
    for i, (v, nd) in enumerate(zip(s["eff_n_factors"], s["n_dead"], strict=False)):
        a2.text(i, v, f"{v:.1f}\n{int(nd)} dead", ha="center", va="bottom", fontsize=6)
    a2.set_xticks(x); a2.set_xticklabels(order, rotation=45, ha="right", fontsize=7)
    a2.set_ylabel("effective # factors"); a2.set_ylim(0, k_max * 1.25)
    a2.set_title("exp(entropy of usage)", fontsize=8)

    sns.boxplot(data=detail[detail.Model.isin(order)], x="Model", y="genes_to_mass", order=order,
                ax=a3, hue="Model", legend=False, palette="tab10", showfliers=False)
    sns.stripplot(data=detail[detail.Model.isin(order)], x="Model", y="genes_to_mass", order=order,
                  ax=a3, color="0.2", size=3, alpha=0.7)
    a3.set_yscale("log"); a3.set_xlabel(""); a3.set_ylabel("genes to 50% of column mass")
    a3.tick_params(axis="x", rotation=45, labelsize=7)
    a3.set_title("Factor breadth", fontsize=8)
    _save(fig, out_path, svg_path)
    return fig


def compute_program_uniqueness(bp_detail, *, sig_only=True):
    """scE2TM-style TD / ORAU: is the model finding *distinct* programs, or one program K times?

    ``best_program_proportions`` tests every factor independently and never deduplicates
    ``gene_set``, so a model whose factors are all the same program scores ``prop_sig_strong = 1.0``.
    ORAU = unique best programs / number of (significant) factors.
    """
    rows = []
    d = bp_detail[bp_detail["significant"]] if sig_only else bp_detail
    for (model, lib), sub in d.groupby(["Model", "Library"], sort=False):
        rows.append(dict(
            Model=model, Library=lib, n_factors=len(sub),
            n_unique_programs=int(sub["gene_set"].nunique()),
            orau=float(sub["gene_set"].nunique() / len(sub)) if len(sub) else np.nan,
        ))
    return pd.DataFrame(rows)


def usage_weighted(detail, value_col, usage_detail, *, factor_col="Factor"):
    """Re-aggregate a per-factor metric (mod4 ER, mod6 quality) by gauge-invariant usage.

    A factor with ~zero usage contributes ~nothing to the reconstruction, but its top-30 gene list is
    just as clean as any other — on the structural model the three textbook factors (S-phase, IFN-I,
    G2M) carried 5.4% of the amplitude while a quality-1 "disparate epithelial" factor carried 13%.
    Returns a DataFrame with ``<value_col>_unweighted``, ``<value_col>_usage_weighted`` and
    ``<value_col>_live_only`` (dead factors dropped) per model.
    """
    u = usage_detail.set_index(["Model", factor_col])[["usage", "is_dead"]]
    d = detail.join(u, on=["Model", factor_col])
    out = []
    for model, sub in d.groupby("Model", sort=False):
        v = sub[value_col].to_numpy(float)
        w = sub["usage"].to_numpy(float)
        ok = np.isfinite(v) & np.isfinite(w)
        live = ok & ~sub["is_dead"].to_numpy(bool)
        out.append({
            "Model": model,
            f"{value_col}_unweighted": float(np.nanmean(v)),
            f"{value_col}_usage_weighted": (float(np.sum(v[ok] * w[ok]) / np.sum(w[ok]))
                                           if w[ok].sum() > 0 else np.nan),
            f"{value_col}_live_only": float(v[live].mean()) if live.any() else np.nan,
            "n_live": int(live.sum()),
        })
    return pd.DataFrame(out)


def compute_sparsity(loadings_dict, mass_frac=0.9, eps=1e-9):
    """Per-factor sparsity. Higher gini / lower eff_genes / lower genes_to_mass = sparser.

    Two extra columns are robust to *structural* zeros (e.g. masked decoders like EXPIMAP,
    whose loadings are forced to 0 outside each program's gene set — which inflates the
    global Gini without any learned concentration):

    - ``frac_used``    = fraction of genes with |loading| > eps (how many genes a factor
                         actually touches; a masked factor ≈ program_size / n_genes).
    - ``gini_support`` = Gini computed ONLY over the nonzero support (|loading| > eps) —
                         "given the genes you use, do you concentrate?". A masked factor
                         that loads its whole pathway ~uniformly scores LOW here, while a
                         dense model's support ≈ all genes so it ≈ the global Gini.
    """
    rows = []
    for model, L in loadings_dict.items():
        for f in L.columns:
            w = L[f].to_numpy()
            sup = w[np.abs(w) > eps]
            rows.append(dict(
                Model=model, Factor=str(f),
                gini=_gini(w), gini_support=_gini(sup),
                frac_used=float(np.mean(np.abs(w) > eps)),
                eff_genes=_eff_genes(w),
                genes_to_mass=_genes_to_mass(w, mass_frac), n_genes=len(w),
            ))
    return pd.DataFrame(rows)


def plot_sparsity(df, out_path, model_order, mass_frac=0.9, svg_path=None):
    """Within-support Gini per factor: how concentrated a factor's loadings are among the
    genes it actually uses. Global Gini and effective-gene-count are computed but not plotted
    (global Gini is inflated by the structural zeros of mask-based decoders)."""
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    sns.boxplot(data=df, x="Model", y="gini_support", order=model_order, ax=ax,
                hue="Model", legend=False, palette=_pal(model_order), showfliers=False,
                width=0.6, linewidth=0.9)
    sns.stripplot(data=df, x="Model", y="gini_support", order=model_order, ax=ax,
                  color="0.25", size=3, alpha=0.55)
    ax.set_ylabel("Gene concentration (Gini)")
    ax.set_title("Gini index per model")
    _model_ticks(ax, model_order)
    fig.tight_layout()
    _rasterize(ax)
    _save(fig, out_path, svg_path)
    plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Modality 2 — program independence / collinearity
# --------------------------------------------------------------------------- #
def compute_collinearity(latent_dict, threshold=0.5):
    """Pairwise |Pearson| between latent factors (cell program usage)."""
    summary, mats = [], {}
    for model, Z in latent_dict.items():
        Z = np.asarray(Z, float)
        C = np.corrcoef(Z, rowvar=False)
        mats[model] = C
        k = C.shape[0]
        iu = np.triu_indices(k, 1)
        offs = np.abs(C[iu])
        summary.append(dict(
            Model=model,
            mean_abs_offdiag=float(np.nanmean(offs)),
            max_abs_offdiag=float(np.nanmax(offs)),
            frac_redundant=float(np.nanmean(offs > threshold)),
            n_pairs=int(len(offs)),
        ))
    return pd.DataFrame(summary), mats


def _suffix_path(path, suffix):
    """``a/b/mod2_collinearity.png`` -> ``a/b/mod2_collinearity_<suffix>.png``. ``None`` passes through."""
    if path is None:
        return None
    path = Path(path)
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")


def plot_collinearity(mats, summary, out_path, model_order, threshold=0.5, svg_path=None):
    """Two figures. ``out_path``: one |correlation| matrix per model (factor x factor, cell-usage
    space). ``out_path`` with a ``_pairs`` suffix: the off-diagonal |r| distribution per model, with
    ``threshold`` drawn as the redundancy line (near-0 = over-orthogonal, moderate = acceptable)."""
    n = len(model_order)
    fig, axes = plt.subplots(1, n, figsize=(2.1 * n, 2.7), layout="constrained")
    axes = np.atleast_1d(axes)
    mesh = None
    for ax, model in zip(axes, model_order):
        mesh = ax.imshow(np.abs(mats[model]), vmin=0, vmax=1, cmap="rocket_r",
                         interpolation="nearest", rasterized=True)
        r = summary.loc[summary.Model == model].iloc[0]
        ax.set_title(f"{DISPLAY_NAMES.get(model, model)}\nmean |r| = {r.mean_abs_offdiag:.2f}")
        ax.set_xticks([]); ax.set_yticks([])
        ax.grid(visible=False)
    fig.suptitle("Factor correlation per model")
    if mesh is not None:
        cb = fig.colorbar(mesh, ax=axes.tolist(), fraction=0.02, pad=0.02)
        cb.set_label("|correlation|")
        cb.outline.set_visible(False)
    _save(fig, out_path, svg_path)
    plt.show()
    plt.close(fig)

    long = pd.DataFrame([
        dict(Model=model, abs_r=v)
        for model in model_order
        for v in np.abs(mats[model][np.triu_indices(mats[model].shape[0], 1)])
    ])
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    sns.boxplot(data=long, x="Model", y="abs_r", order=model_order, ax=ax,
                hue="Model", legend=False, palette=_pal(model_order), showfliers=False,
                width=0.6, linewidth=0.9)
    sns.stripplot(data=long, x="Model", y="abs_r", order=model_order, ax=ax,
                  color="0.25", size=3, alpha=0.55)
    ax.axhline(threshold, ls="--", lw=0.9, color="#b00")
    ax.set_ylabel("|off-diagonal Pearson r|")
    ax.set_title(f"Factor-pair correlation")
    _model_ticks(ax, model_order)
    fig.tight_layout()
    _rasterize(ax)
    _save(fig, _suffix_path(out_path, "pairs"), _suffix_path(svg_path, "pairs"))
    plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Modality 3 — stability under cell subsampling
# --------------------------------------------------------------------------- #
def match_factors(L_ref, L_sub):
    """Hungarian-matched mean |corr| between reference and subsample loadings.

    Matches on the shared gene index; one-to-one factor assignment maximizing
    absolute Pearson correlation. Returns (mean_matched_abs_corr, corr_matrix).
    """
    common = L_ref.index.intersection(L_sub.index)
    A = L_ref.loc[common].to_numpy(float)
    B = L_sub.loc[common].to_numpy(float)
    A = A - A.mean(0)
    B = B - B.mean(0)
    A /= (np.linalg.norm(A, axis=0) + 1e-12)
    B /= (np.linalg.norm(B, axis=0) + 1e-12)
    C = np.abs(A.T @ B)
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].mean()), C


def _canonical_corrs(A, B):
    """Canonical correlations between the column-spaces of ``A`` and ``B``.

    ``A``/``B`` share rows (genes or cells) and have K columns. Columns are
    mean-centered, orthonormalized via economy QR, then the singular values of
    ``Qa.T @ Qb`` give the cosines of the principal angles (= canonical
    correlations) in ``[0, 1]``. Invariant to any rotation/permutation/sign of the
    K columns. Returns ``(mean, vector)``; ``(nan, [])`` if either is rank-empty.
    """
    A = np.asarray(A, float); B = np.asarray(B, float)
    # Drop rows non-finite in either matrix (e.g. a model that failed to converge on a
    # subsample). If a whole factor column is NaN the mask empties -> nan, not a crash.
    keep = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    A, B = A[keep], B[keep]
    A = A - A.mean(0, keepdims=True)
    B = B - B.mean(0, keepdims=True)
    if A.shape[0] < 2 or A.shape[1] == 0 or B.shape[1] == 0:
        return np.nan, np.array([])
    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        return np.nan, np.array([])
    try:
        Qa, _ = np.linalg.qr(A)
        Qb, _ = np.linalg.qr(B)
        M = Qa.T @ Qb
        if not np.isfinite(M).all():
            return np.nan, np.array([])
        s = np.linalg.svd(M, compute_uv=False)
    except np.linalg.LinAlgError:
        return np.nan, np.array([])
    s = np.clip(s, 0.0, 1.0)
    return float(s.mean()), s


def subspace_stability(L_ref, L_sub):
    """Rotation-invariant stability of gene-loading subspaces (full vs subsample).

    Mean canonical correlation between the K-dim column-spaces of the two
    ``genes x K`` loading matrices, on their shared genes.
    """
    common = L_ref.index.intersection(L_sub.index)
    if len(common) < 2:
        return np.nan
    return _canonical_corrs(L_ref.loc[common].to_numpy(float),
                            L_sub.loc[common].to_numpy(float))[0]


def embedding_stability(Z_ref_df, Z_sub_df):
    """Rotation-invariant stability of cell embeddings on the shared cells.

    Mean canonical correlation (CCA) between the two ``cells x K`` latent matrices
    restricted to the cells present in both (subsample cells ⊆ full cells).
    """
    common = Z_ref_df.index.intersection(Z_sub_df.index)
    if len(common) < 2:
        return np.nan
    return _canonical_corrs(Z_ref_df.loc[common].to_numpy(float),
                            Z_sub_df.loc[common].to_numpy(float))[0]


_STABILITY_TITLES = {
    "subspace_corr": "Loading-subspace CCA (rotation-inv., ↑ better)",
    "embed_corr": "Cell-embedding CCA (rotation-inv., ↑ better)",
    "matched_corr": "Per-axis Hungarian |corr| (legacy, ↑ better)",
}


def plot_stability(df, out_path, model_order,
                   value_cols=("embed_corr", "matched_corr"), svg_path=None):
    """One error-bar panel per metric in ``value_cols`` present in ``df``.

    ``df`` columns: Model, fraction, seed, + any of the stability metric columns.
    """
    cols = [c for c in value_cols if c in df.columns]
    if not cols:
        cols = ["matched_corr"]
    palette = dict(zip(model_order, sns.color_palette("tab10", len(model_order))))
    fig, axes = plt.subplots(1, len(cols), figsize=(5.0 * len(cols), 4.2),
                             squeeze=False)
    for ax, col in zip(axes[0], cols):
        agg = df.groupby(["Model", "fraction"])[col].agg(["mean", "std"]).reset_index()
        for model in model_order:
            g = agg[agg.Model == model].sort_values("fraction")
            if g.empty:
                continue
            ax.errorbar(g["fraction"], g["mean"], yerr=g["std"].fillna(0),
                        marker="o", capsize=3, color=palette[model], label=model)
        ax.set_xlabel("subsample fraction of cells")
        ax.set_ylabel(col)
        ax.set_ylim(0, 1.02)
        ax.set_title(_STABILITY_TITLES.get(col, col), fontsize=9)
    axes[0][-1].legend(fontsize=7, ncol=2)
    fig.suptitle("Stability — factor/representation recovery under fewer cells", y=1.02)
    fig.tight_layout()
    _save(fig, out_path, svg_path)
    plt.show()
    plt.close(fig)


def _param_slug(kwargs, max_epochs, warmup, kl_warmup, n=10):
    """sha1 of a semantic arm's hyperparameters — the cache key its checkpoint depends on."""
    import hashlib
    import json

    blob = json.dumps({"kwargs": dict(sorted(kwargs.items())), "max_epochs": max_epochs,
                       "warmup_epochs": warmup, "n_epochs_kl_warmup": kl_warmup},
                      default=str, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:n]


def train_all_models(adata, maps, cfg, cache_dir, seed=0, force=False):
    """Train/load all models on ``adata``; return ``{name: adapter}``.

    ``maps`` = {"geneformer": tensor, "genept": tensor} aligned to ``adata.var``
    (gene order; unaffected by cell subsampling). ``cfg`` carries hyperparameters
    (see the notebook config cell). ``cache_dir`` is the per-run cache root.

    ``cfg["SEM_ARMS"]`` (optional) replaces the historical geneformer+genept pair with an explicit
    ``{name: {embedding, kwargs, max_epochs, warmup_epochs, n_epochs_kl_warmup}}`` spec, and keys
    each arm's cache on a hash of those hyperparameters. The default pair deliberately keeps its
    unhashed ``semantic_geom`` / ``semantic_genept`` subdir names so the sibling
    ``modalities/*`` notebooks' caches stay valid — but that means changing a model variant
    without ``SEM_ARMS`` silently reloads the previous variant's checkpoint from these dirs.
    """
    import scvi

    from benchmark_helpers import (
        _ExpimapAdapter, _ScviAdapter,
        build_expimap_mask_gmt, train_or_load_expimap,
        train_or_load_nonneg_ldvae, train_or_load_pickle,
        train_or_load_semantic_scvi,
    )
    from train_cnmf import train_cnmf_model
    from train_schpf import train_schpf_model

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    scvi.settings.seed = seed
    bk = cfg["BATCH_KEY"]
    models = {}

    arms = cfg.get("SEM_ARMS")
    slug_arms = arms is not None
    if arms is None:
        arms = {
            "semantic_geom": dict(
                embedding="geneformer", kwargs=cfg["SEM_GEOM_KWARGS"],
                max_epochs=cfg["SEM_GEOM_MAX_EPOCHS"], warmup_epochs=cfg["SEM_GEOM_WARMUP"],
                n_epochs_kl_warmup=cfg["SEM_GEOM_KL_WARMUP"]),
            "semantic_genept": dict(
                embedding="genept", kwargs=cfg["SEM_GENEPT_KWARGS"],
                max_epochs=cfg["SEM_GENEPT_MAX_EPOCHS"], warmup_epochs=cfg["SEM_GENEPT_WARMUP"],
                n_epochs_kl_warmup=cfg["SEM_GENEPT_KL_WARMUP"]),
        }
    for name, spec in arms.items():
        sub = cache_dir / name
        if slug_arms:
            sub = sub / _param_slug({**spec["kwargs"], "emb": spec["embedding"], "batch_key": bk},
                                    spec["max_epochs"], spec["warmup_epochs"],
                                    spec["n_epochs_kl_warmup"])
        a = adata.copy()
        m = train_or_load_semantic_scvi(
            a, maps[spec["embedding"]], cache_dir=sub, force_train=force,
            max_epochs=spec["max_epochs"], warmup_epochs=spec["warmup_epochs"],
            n_epochs_kl_warmup=spec["n_epochs_kl_warmup"], batch_key=bk, **spec["kwargs"],
        )
        models[name] = _ScviAdapter(m, a)

    a = adata.copy()
    ldvae = train_or_load_nonneg_ldvae(
        a, cache_dir=cache_dir / "ldvae_nn", force_train=force,
        max_epochs=cfg["LDVAE_MAX_EPOCHS"], batch_key=bk, **cfg["LDVAE_KWARGS"],
    )
    models["ldvae_nn"] = _ScviAdapter(ldvae, a)

    models["schpf_k10"] = train_or_load_pickle(
        "scHPF", lambda: train_schpf_model(adata, n_factors=cfg["N_FACTORS"]),
        cache_path=cache_dir / "schpf_k10.pkl", force_train=force,
    )

    models["cnmf_k10"] = train_or_load_pickle(
        "cNMF",
        lambda: train_cnmf_model(
            adata, n_factors=cfg["N_FACTORS"], output_dir=cache_dir / "cnmf_k10_run",
            name="cnmf_k10", n_iter=cfg["CNMF_N_ITER"],
            density_threshold=cfg["CNMF_DENSITY_THRESHOLD"],
            num_highvar_genes=cfg.get("CNMF_NUM_HIGHVAR_GENES"), seed=seed,
            beta_loss=cfg["CNMF_BETA_LOSS"], init=cfg["CNMF_INIT"],
            loadings=cfg["CNMF_LOADINGS"],
        ),
        cache_path=cache_dir / "cnmf_k10.pkl", force_train=force,
    )

    mask_gmt = Path(cfg["EXPIMAP_MASK_GMT"])
    if not mask_gmt.exists():
        build_expimap_mask_gmt(adata, cfg["EXPIMAP_SOURCE_GMT"],
                               cfg["EXPIMAP_MASK_TERMS"], mask_gmt)
    a = adata.copy()
    expimap = train_or_load_expimap(
        a, gmt_path=mask_gmt, cache_dir=cache_dir / "expimap_k10", force_train=force,
        n_epochs=cfg["EXPIMAP_N_EPOCHS"], alpha_kl=cfg["EXPIMAP_ALPHA_KL"],
        alpha=cfg["EXPIMAP_ALPHA"], alpha_epoch_anneal=cfg["EXPIMAP_ALPHA_EPOCH_ANNEAL"],
        **cfg["EXPIMAP_KWARGS"],
    )
    models["expimap_k10"] = _ExpimapAdapter(expimap, a)
    return models


def train_semantic_variants(adata, maps, cfg, cache_dir, seed=0, force=False):
    """Train one ``SemanticSCVI`` per gene embedding in ``maps``; return ``{name: adapter}``.

    The *embedding-sweep* analogue of :func:`train_all_models`: the model is held
    fixed (shared ``cfg["SEM_KWARGS"]`` / epochs / warmup) and only the semantic-map
    prior differs, so the five modalities compare *embeddings* rather than models.

    ``maps`` = {embedding_name: (n_genes, d) tensor} aligned to ``adata.var`` (gene
    order; unaffected by cell subsampling — so this is reusable for stability
    retrains). The special key ``"none"`` is an architecture-identical no-prior
    ablation: ``coherence_weight=0`` (the semantic loss contributes nothing).
    """
    import scvi

    from benchmark_helpers import _ScviAdapter, train_or_load_semantic_scvi

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    scvi.settings.seed = seed
    bk = cfg["BATCH_KEY"]
    models = {}
    for name, smap in maps.items():
        kw = dict(cfg["SEM_KWARGS"])
        if name == "none":
            kw["coherence_weight"] = 0.0
        a = adata.copy()
        m = train_or_load_semantic_scvi(
            a, smap, cache_dir=cache_dir / f"semantic_{name}", force_train=force,
            max_epochs=cfg["SEM_MAX_EPOCHS"], warmup_epochs=cfg["SEM_WARMUP"],
            n_epochs_kl_warmup=cfg["SEM_KL_WARMUP"], batch_key=bk, **kw,
        )
        models[name] = _ScviAdapter(m, a)
    return models


# --------------------------------------------------------------------------- #
# Modality 4 — MSigDB best-program-per-factor
# --------------------------------------------------------------------------- #
def _split_hallmark(gene_sets):
    """Split a GMT-derived ``{name: set(genes)}`` into ``(hallmark, rest)``.

    Inlined from the retired ``benchmarking.py`` (now ``archive/benchmarking.py``), which was
    this module's last dependency on it.
    """
    h, c2 = {}, {}
    for name, genes in gene_sets.items():
        if str(name).startswith("HALLMARK_"):
            h[name] = genes
        else:
            c2[name] = genes
    return h, c2


def _load_gmt(path):
    gene_sets = {}
    with open(path) as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                gene_sets[parts[0]] = set(g for g in parts[2:] if g)
    return gene_sets


def load_libraries(lib1_gmt, lib2_gmt, exclude_terms=None):
    """{"H":..., "C2_immune":..., "C7":...} (H/C2 split from lib1; C7 = lib2).

    ``exclude_terms`` drops gene sets by name from every library (held-out evaluation).
    Use it to remove an annotation-supervised model's mask terms (e.g. EXPIMAP's HALLMARK
    programs) so its modality-4 enrichment isn't circular — applied uniformly to all models.
    """
    libs = {}
    if lib1_gmt:
        h, c2 = _split_hallmark(_load_gmt(lib1_gmt))
        libs["H"], libs["C2_immune"] = h, c2
    if lib2_gmt:
        libs["C7"] = _load_gmt(lib2_gmt)
    if exclude_terms:
        drop = set(exclude_terms)
        for label in libs:
            before = len(libs[label])
            libs[label] = {k: v for k, v in libs[label].items() if k not in drop}
            removed = before - len(libs[label])
            if removed:
                print(f"  held-out: removed {removed} term(s) from {label} "
                      f"({before} -> {len(libs[label])})")
    return libs


def _hg_rows(p_genes, library, universe):
    """ER + one-sided hypergeometric p for each gene set (mirrors benchmarking._hg_enrichment_rows)."""
    f = set(p_genes) & universe
    G = len(universe)
    n_f = len(f)
    if n_f == 0 or G == 0:
        return []
    out = []
    for s_name, s_genes in library.items():
        c = s_genes & universe
        n_c = len(c)
        if n_c == 0:
            continue
        overlap = len(f & c)
        er = (overlap / n_c) / (n_f / G)
        pval = float(hypergeom.sf(overlap - 1, G, n_c, n_f))
        out.append(dict(gene_set=s_name, overlap=overlap, set_size=n_c,
                        factor_size=n_f, G=G, ER=er, pvalue=pval))
    return out


def best_program_proportions(loadings_dict, libraries, adata, gene_mapping,
                             n_top=30, q_thresh=0.05, er_thresh=2.0, best_by="pval",
                             rank_by="specificity", keep_genes=None):
    """Per (model, library): best program per factor + proportion sig / sig-strong.

    For each factor, top-``n_top`` genes are tested (one-sided HG) vs every set in
    the library; **BH (fdr_bh) correction is applied across all factor×geneset tests
    within each (model, library) block**. Each factor's "best fitting" program is the
    smallest-p set (``best_by="pval"``) or the largest-ER set (``best_by="ER"``).
    A factor is a hit if its best program has q < ``q_thresh`` AND ER > ``er_thresh``.

    ``rank_by="specificity"`` (default) ranks each factor's genes through
    :func:`specificity_loadings` so every arm is ranked on the same basis; ``"raw"`` is the
    pre-parity behaviour, which reads whatever scale each arm happens to hand over.

    ``keep_genes`` (see :func:`_rank_basis`) also becomes the hypergeometric universe: a gene that
    can never be drawn must not sit in the background either.
    """
    idmap, universe = symbol_map(adata, gene_mapping)
    if keep_genes is not None:
        universe = {idmap.get(g, g) for g in keep_genes}
    detail = []
    for model, L in _rank_basis(loadings_dict, rank_by, keep_genes, adata=adata).items():
        for lib_label, library in libraries.items():
            flat, ranges = [], []
            for f in L.columns:
                top = L[f].nlargest(n_top).index.tolist()
                genes = set(idmap.get(g, g) for g in top)
                recs = _hg_rows(genes, library, universe)
                start = len(flat)
                flat.extend(r["pvalue"] for r in recs)
                ranges.append((f, recs, start, len(flat)))
            if not flat:
                continue
            _, q_all, _, _ = multipletests(flat, method="fdr_bh")
            for f, recs, s, e in ranges:
                if not recs:
                    continue
                qs = q_all[s:e]
                if best_by == "ER":
                    bi = max(range(len(recs)), key=lambda i: recs[i]["ER"])
                else:
                    bi = min(range(len(recs)), key=lambda i: recs[i]["pvalue"])
                best = recs[bi]
                q = float(qs[bi])
                detail.append(dict(
                    Model=model, Library=lib_label, Factor=str(f),
                    gene_set=best["gene_set"], ER=best["ER"], pvalue=best["pvalue"],
                    qvalue=q, overlap=best["overlap"], set_size=best["set_size"],
                    factor_size=best["factor_size"],
                    significant=bool(q < q_thresh),
                    sig_strong=bool(q < q_thresh and best["ER"] > er_thresh),
                ))
    detail = pd.DataFrame(detail)
    # ``prop_sig_strong`` saturates at 1.0 for any coherent model (a best-of-library match
    # almost always exists), so it can't discriminate the top. Add graded columns:
    #   median_ER     — median fold-enrichment of each factor's best match (effect size).
    #   median_ER_sig — same, restricted to factors whose best match is BH-significant.
    # These stay graded (no ceiling), so SemanticSCVI vs cNMF vs EXPIMAP separate cleanly.
    summary = (detail.groupby(["Library", "Model"])
               .agg(n_factors=("Factor", "size"),
                    prop_sig=("significant", "mean"),
                    prop_sig_strong=("sig_strong", "mean"),
                    median_ER=("ER", "median")).reset_index())
    sig_med = (detail[detail["significant"]].groupby(["Library", "Model"])["ER"]
               .median().rename("median_ER_sig").reset_index())
    summary = summary.merge(sig_med, on=["Library", "Model"], how="left")
    return detail, summary


def _lib_bars(ax, piv, model_order, libs, pal, ylabel, title, *, hline=None, ymax=None):
    """Grouped bars, one group per model and one bar per gene-set library."""
    piv = piv.reindex(model_order)[libs]
    x = np.arange(len(model_order))
    w = 0.8 / len(libs)
    for i, lib in enumerate(libs):
        ax.bar(x + i * w, piv[lib].to_numpy(dtype=float), width=w,
               color=pal[i], label=LIB_TITLES.get(lib, lib))
    if hline is not None:
        ax.axhline(hline, ls="--", lw=1, color="0.45")
    ax.set_xticks(x + 0.4 - w / 2)
    ax.set_xticklabels(_labels(model_order), rotation=30, ha="right")
    ax.grid(axis="x", visible=False)
    if ymax is not None:
        ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def plot_best_program(detail, out_path, model_order, q_thresh, er_thresh, lib_order=None,
                      svg_path=None):
    """4-panel modality-4 view (grouped bars per model × library throughout):

      (1) median best-match fold-enrichment (effect size),
      (2) median best-match −log10(BH q) (significance),
      (3) % factors with best program q<q_thresh AND ER>er_thresh,
      (4) % factors with best program q<q_thresh only (p-cutoff).
    """
    d = detail.copy()
    libs = ([l for l in LIB_ORDER if l in d["Library"].unique()]
            if lib_order is None else list(lib_order))
    d["nlq"] = -np.log10(d["qvalue"].to_numpy(dtype=float) + 1e-300)
    pal = _lib_pal(libs)

    er_med = d.groupby(["Model", "Library"])["ER"].median().unstack("Library")
    nlq_med = d.groupby(["Model", "Library"])["nlq"].median().unstack("Library")
    sig = d["qvalue"].to_numpy(dtype=float) < q_thresh
    strong = d["ER"].to_numpy(dtype=float) > er_thresh
    p_ss = d.assign(_m=sig & strong).groupby(["Model", "Library"])["_m"].mean().mul(100).unstack("Library")
    p_s = d.assign(_m=sig).groupby(["Model", "Library"])["_m"].mean().mul(100).unstack("Library")

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.4))
    _lib_bars(axes[0, 0], er_med, model_order, libs, pal,
              "Fold enrichment (median)", "Fold enrichment", hline=er_thresh)
    _lib_bars(axes[0, 1], nlq_med, model_order, libs, pal,
              "−log10 adjusted p (median)", "Adjusted p-value", hline=-np.log10(q_thresh))
    _lib_bars(axes[1, 0], p_ss, model_order, libs, pal,
              "Factors (%)", "Factors passing both cutoffs", ymax=100)
    _lib_bars(axes[1, 1], p_s, model_order, libs, pal,
              "Factors (%)", "Significant factors", ymax=100)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(libs),
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Gene-set enrichment per model")
    fig.tight_layout()
    _save(fig, out_path, svg_path)
    plt.show()
    plt.close(fig)


def plot_best_program_hits(detail, out_path, model_order, q_thresh, er_thresh, lib_order=None,
                           svg_path=None):
    """Single-panel modality-4 view: % of factors whose best library program clears BOTH the
    significance and the effect-size cutoff — panel (3) of ``plot_best_program`` on its own."""
    d = detail.copy()
    libs = ([l for l in LIB_ORDER if l in d["Library"].unique()]
            if lib_order is None else list(lib_order))
    pal = _lib_pal(libs)
    hit = ((d["qvalue"].to_numpy(dtype=float) < q_thresh)
           & (d["ER"].to_numpy(dtype=float) > er_thresh))
    p_ss = (d.assign(_m=hit).groupby(["Model", "Library"])["_m"]
            .mean().mul(100).unstack("Library"))

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    _lib_bars(ax, p_ss, model_order, libs, pal,
              "Factors with a matched program (%)",
              "Matched factors per model", ymax=100)
    ax.legend(ncol=len(libs), loc="upper center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    _save(fig, out_path, svg_path)
    plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Modality 5 — factor <-> metadata association
# --------------------------------------------------------------------------- #
def _eta2(values, labels):
    """Correlation ratio η² (categorical->continuous), SS_between/SS_total."""
    d = pd.DataFrame({"v": np.asarray(values, float), "g": np.asarray(labels)}).dropna()
    if d.empty:
        return np.nan
    grand = d["v"].mean()
    ss_tot = float(((d["v"] - grand) ** 2).sum())
    if ss_tot == 0:
        return np.nan
    ss_between = float(d.groupby("g")["v"].apply(
        lambda x: len(x) * (x.mean() - grand) ** 2).sum())
    return ss_between / ss_tot


def compute_metadata_assoc(latent_dict, obs, bio_vars, batch_vars):
    """Per (model, var): max η² over factors. Good model = high bio, low batch."""
    rows = []
    groups = {"bio": bio_vars, "batch": batch_vars}
    for model, Z in latent_dict.items():
        Z = np.asarray(Z, float)
        for grp, vars_ in groups.items():
            for v in vars_:
                labels = obs[v].to_numpy()
                etas = [_eta2(Z[:, k], labels) for k in range(Z.shape[1])]
                valid = [e for e in etas if e == e]
                rows.append(dict(
                    Model=model, group=grp, var=v,
                    max_eta2=float(np.nanmax(etas)) if valid else np.nan,
                    mean_top3=float(np.mean(sorted(valid, reverse=True)[:3])) if valid else np.nan,
                ))
    detail = pd.DataFrame(rows)
    summary = (detail.groupby("Model").apply(lambda g: pd.Series({
        "bio_mean": g.loc[g.group == "bio", "max_eta2"].mean(),
        "batch_mean": g.loc[g.group == "batch", "max_eta2"].mean(),
    }), include_groups=False).reset_index())
    summary["bio_minus_batch"] = summary["bio_mean"] - summary["batch_mean"]
    return detail, summary


def plot_metadata(detail, out_path, model_order, svg_path=None):
    """Association of the best factor with each biological variable. The batch/technical
    variables are still computed and reported in the table (``bio_minus_batch``); only the
    biological panel is plotted."""
    palette = dict(zip(model_order, _pal(model_order)))
    sub = detail[detail.group == "bio"]

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    sns.barplot(data=sub, x="var", y="max_eta2", hue="Model", hue_order=model_order,
                palette=palette, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("Association with cell state (η²)")
    ax.set_title("Metadata association per model")
    ax.set_xticks(np.arange(sub["var"].nunique()))
    ax.set_xticklabels([_var_label(v) for v in sub["var"].unique()])
    ax.grid(axis="x", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    if ax.legend_:
        ax.legend_.remove()
    ax.legend(handles, _labels(labels), ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout()
    _save(fig, out_path, svg_path)
    plt.show()
    plt.close(fig)


def _eta2_matrix(Z, labels, weights=None):
    """(Weighted) η² of every column of ``Z`` [n, K] against ``labels``; NaN labels dropped."""
    lab = pd.Categorical(labels)
    ok = lab.codes >= 0
    Z, c = np.asarray(Z, float)[ok], lab.codes[ok]
    w = np.ones(len(c)) if weights is None else np.asarray(weights, float)[ok]
    cnt = np.bincount(c, weights=w, minlength=len(lab.categories)).astype(float)
    sums = np.zeros((len(cnt), Z.shape[1]))
    np.add.at(sums, c, Z * w[:, None])
    grand = (Z * w[:, None]).sum(axis=0) / w.sum()
    nz = cnt > 0
    ss_b = (cnt[nz, None] * (sums[nz] / cnt[nz, None] - grand) ** 2).sum(axis=0)
    ss_t = (w[:, None] * (Z - grand) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ss_t > 0, ss_b / ss_t, np.nan)


def _adj_r2(y, X, w=None):
    """Adjusted R² of a (weighted) least-squares fit of ``y`` [n, K] on design ``X`` [n, p]
    (intercept added), clipped at 0."""
    n = len(y)
    w = np.ones(n) if w is None else np.asarray(w, float)
    D = np.column_stack([np.ones(n), X]) if X.size else np.ones((n, 1))
    sw = np.sqrt(w)[:, None]
    beta, *_ = np.linalg.lstsq(D * sw, y * sw, rcond=None)
    rss = (w[:, None] * (y - D @ beta) ** 2).sum(axis=0)
    ybar = (w[:, None] * y).sum(axis=0) / w.sum()
    tss = (w[:, None] * (y - ybar) ** 2).sum(axis=0)
    p = D.shape[1] - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1.0 - (rss / tss) * (n - 1) / max(n - p - 1, 1)
    return np.clip(np.where(tss > 0, r2, np.nan), 0.0, 1.0)


def _dummies(df):
    return pd.get_dummies(df.astype(str), drop_first=True).to_numpy(float) if df.shape[1] else np.empty((len(df), 0))


def compute_metadata_nested(latent_dict, obs, bio_vars, *, donor_key, site_key=None, n_perm=1000,
                            min_cells=20, seed=0):
    """Factor↔metadata association that respects the donor nesting.

    On haniffa_cd8 every biological variable except cell_type is constant within a donor (Status,
    severity, Sex; 121 donors) and every donor sits in one Site. Per-cell η² then fails twice:
    η²(donor) ≥ η²(any donor-level variable) by construction — a finer partition can only raise
    SS_between — so :func:`compute_metadata_assoc`'s ``bio_minus_batch`` charges every
    disease-tracking factor for tracking donors; and a donor's cells are pseudo-replicates of one
    donor-level observation.

    Each variable is scored at the level it varies on (auto-detected from ``obs``):

    * **cell-level** (varies within donor, e.g. cell_type): η² of the donor-centred activity,
      ``eta2`` — biology no donor effect can fake.
    * **donor-level** (constant within donor): η² of the per-donor mean activity across donors
      (donors with ≥ ``min_cells`` cells), each donor weighted by its cell count, with a
      permutation p that shuffles the variable across donors *within Site*. ``p_perm`` is per
      factor; ``p_family`` is for the max over factors. The weights matter. A donor mean's noise
      scales as 1 / n_d, and on haniffa_cd8 the groups differ in cells per donor. Unweighted,
      pure-noise factors reached p < 0.05 in 13-17 % of runs for Status / severity; weighted, the
      noise variance is the same for every donor, and the test is calibrated.
    * **nuisance** (``nuisance`` table): per factor, the donor ICC (η² of donor on cells) split into
      the share explained by the donor-level biology (adjusted R², joint cell-weighted least squares
      on the donor means), by
      Site, and the residual — donor variance nothing recorded explains.

    Returns ``(detail, nuisance, summary)``.
    """
    rng = np.random.default_rng(seed)
    obs = obs.copy()
    donors = obs[donor_key].astype(str).to_numpy()
    by_donor = obs.groupby(donor_key, observed=True)
    level = {v: ("donor" if by_donor[v].nunique(dropna=False).max() == 1 else "cell")
             for v in bio_vars if v != donor_key}
    donor_vars = [v for v, lv in level.items() if lv == "donor"]
    dcount = pd.Series(donors).value_counts()
    keep_d = dcount.index[dcount >= min_cells]
    n_d = dcount.loc[keep_d].to_numpy(float)   # donor weights: a donor mean's noise ~ 1 / n_d
    dmeta = by_donor.first().loc[keep_d]
    site_strata = (dmeta[site_key].astype(str).to_numpy() if site_key
                   else np.zeros(len(keep_d), dtype=object))

    detail, nuis, summ = [], [], []
    for model, Z in latent_dict.items():
        Z = np.asarray(Z, float)
        cols = [f"Z_{k}" for k in range(Z.shape[1])]
        Zdf = pd.DataFrame(Z, columns=cols)
        dmean_all = Zdf.groupby(donors).mean()
        M = dmean_all.loc[keep_d].to_numpy()
        Zc = Z - dmean_all.loc[donors].to_numpy()
        s = dict(Model=model)
        for v, lv in level.items():
            if lv == "cell":
                eta = _eta2_matrix(Zc, obs[v].to_numpy())
                for k, e in enumerate(eta):
                    detail.append(dict(Model=model, Factor=cols[k], var=v, level="cell (within donor)",
                                       eta2=e, p_perm=np.nan))
                s[f"{v}_within_donor"] = float(np.nanmax(eta))
                continue
            lab = dmeta[v].to_numpy()
            ok = pd.notna(lab)
            eta = _eta2_matrix(M[ok], lab[ok], n_d[ok])
            null = np.empty((n_perm, M.shape[1]))
            for b in range(n_perm):
                perm = lab.copy()
                for st in np.unique(site_strata):
                    ix = np.where(site_strata == st)[0]
                    perm[ix] = perm[rng.permutation(ix)]
                okp = pd.notna(perm)
                null[b] = _eta2_matrix(M[okp], perm[okp], n_d[okp])
            p_k = (1 + (null >= eta).sum(axis=0)) / (1 + n_perm)
            p_fam = (1 + (np.nanmax(null, axis=1) >= np.nanmax(eta)).sum()) / (1 + n_perm)
            for k, e in enumerate(eta):
                detail.append(dict(Model=model, Factor=cols[k], var=v, level="donor", eta2=e,
                                   p_perm=p_k[k]))
            s[f"{v}_donor"] = float(np.nanmax(eta))
            s[f"{v}_donor_p"] = float(p_fam)
        icc = _eta2_matrix(Z, donors)
        # _dummies casts to str first, so a missing value becomes its own "nan" level; fillna would
        # fail on categorical columns (a new category)
        Xb = _dummies(dmeta[donor_vars]) if donor_vars else np.empty((len(M), 0))
        Xs = _dummies(dmeta[[site_key]]) if site_key else np.empty((len(M), 0))
        r2_bio, r2_site = _adj_r2(M, Xb, n_d), _adj_r2(M, Xs, n_d)
        r2_all = _adj_r2(M, np.column_stack([Xb, Xs]), n_d)
        for k in range(Z.shape[1]):
            nuis.append(dict(Model=model, Factor=cols[k], donor_icc=icc[k], r2_bio=r2_bio[k],
                             r2_site=r2_site[k], r2_all=r2_all[k],
                             share_bio=icc[k] * r2_bio[k], share_site=icc[k] * r2_site[k],
                             share_resid=icc[k] * (1 - r2_all[k])))
        nk = pd.DataFrame(nuis[-Z.shape[1]:])
        s.update(donor_icc_mean=float(nk.donor_icc.mean()), share_bio_mean=float(nk.share_bio.mean()),
                 share_site_mean=float(nk.share_site.mean()),
                 share_resid_mean=float(nk.share_resid.mean()))
        summ.append(s)
    return pd.DataFrame(detail), pd.DataFrame(nuis), pd.DataFrame(summ)


def plot_metadata_nested(detail, out_path, model_order, svg_path=None, title=None):
    """Best factor per variable, each at its own level (within-donor for cell-level variables,
    across donors for donor-level ones). Stars mark factors with a within-Site permutation p < 0.05."""
    palette = dict(zip(model_order, _pal(model_order)))
    best = (detail.sort_values("eta2", ascending=False)
            .groupby(["Model", "var"], as_index=False).first())
    vars_ = list(dict.fromkeys(detail["var"]))
    if title is None:
        lead = best.groupby("Model")["eta2"].mean().reindex(model_order).idxmax()
        title = f"{_labels([lead])[0]} tracks biology best at the right level"
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.barplot(data=best, x="var", y="eta2", hue="Model", hue_order=model_order, order=vars_,
                palette=palette, ax=ax)
    for patch, (_, r) in zip(ax.patches, best.set_index(["Model", "var"])
                             .reindex(pd.MultiIndex.from_product([model_order, vars_])).iterrows()):
        if r.get("p_perm", np.nan) < 0.05:
            ax.text(patch.get_x() + patch.get_width() / 2, patch.get_height(), "*",
                    ha="center", va="bottom", fontsize=8)
    lv = best.drop_duplicates("var").set_index("var")["level"]
    ax.set_xticks(np.arange(len(vars_)))
    ax.set_xticklabels([f"{_var_label(v)}\n({'across donors' if lv[v] == 'donor' else 'within donor'})"
                        for v in vars_], fontsize=7)
    ax.set_xlabel("")
    ax.set_ylabel("Best-factor η²")
    ax.set_title(title, fontsize=9)
    ax.grid(axis="x", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    if ax.legend_:
        ax.legend_.remove()
    ax.legend(handles, _labels(labels), ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28),
              fontsize=7)
    fig.tight_layout()
    _save(fig, out_path, svg_path)
    plt.show()
    plt.close(fig)


def _lognorm_csr(adata, layer=None, target_sum=1e4):
    import scipy.sparse as sp

    X = adata.layers[layer] if layer is not None else adata.X
    X = sp.csr_matrix(X, dtype=np.float32, copy=True)
    lib = np.asarray(X.sum(axis=1)).ravel()
    lib[lib == 0] = 1.0
    X = sp.diags((target_sum / lib).astype(np.float32)) @ X
    X.data = np.log1p(X.data)
    return X.tocsr()


def name_activity_consistency(loadings_dict, latent_dict, adata, *, n_top=30, rank_by="specificity",
                              keep_genes=None, layer=None):
    """Does the gene list that NAMES a factor also drive its ACTIVITY?

    mod4/mod6 judge a factor by its top-``n_top`` genes; every downstream claim about it (metadata
    association, perturbation shifts) is made with its cell activity ``z_k``. They agree only if the
    named genes are the ones whose expression moves with ``z_k``:

        r_k = Pearson(z_k, s_k),  s_k = mean over the named genes of per-gene-standardized log-expression

    On the Round A-E gene set the structural arm's specificity lists were 51 % genes detected in
    <1 % of cells, while the same factors' expressed genes (by W x detection) were a different,
    coherent program — e.g. a factor judged "G2M" whose expressed genes were GZMK/CD74/CCL5.
    Also reports ``activity_var`` (the active-unit statistic Var_cells z_k) and the named genes'
    detection. Latent columns must be in the loadings' column order (every adapter's contract).

    Returns ``(detail, summary)``.
    """
    E = _lognorm_csr(adata, layer)
    mu = np.asarray(E.mean(axis=0)).ravel()
    sd = np.sqrt(np.maximum(np.asarray(E.multiply(E).mean(axis=0)).ravel() - mu ** 2, 0.0))
    det = np.asarray((E > 0).mean(axis=0)).ravel()
    var_idx = pd.Index(adata.var_names)
    rows = []
    for model, L in _rank_basis(loadings_dict, rank_by, keep_genes, adata=adata).items():
        Z = np.asarray(latent_dict[model], float)
        if Z.shape != (adata.n_obs, L.shape[1]):
            print(f"  ! {model}: latent {Z.shape} vs loadings {L.shape} on {adata.n_obs} cells -- skipped")
            continue
        for j, f in enumerate(L.columns):
            top = var_idx.get_indexer(L[f].nlargest(n_top).index)
            top = top[top >= 0]
            top = top[sd[top] > 0]
            w = np.zeros(adata.n_vars, np.float32)
            w[top] = 1.0 / sd[top]
            s, z = np.asarray(E @ w).ravel(), Z[:, j]
            r = float(np.corrcoef(z, s)[0, 1]) if z.std() > 0 and s.std() > 0 else np.nan
            rows.append(dict(Model=model, Factor=str(f), r_name_activity=r,
                             activity_var=float(z.var()),
                             top_median_det=float(np.median(det[top])) if top.size else np.nan,
                             top_frac_det_lt1pct=float(np.mean(det[top] < 0.01)) if top.size else np.nan))
    detail = pd.DataFrame(rows)
    summary = detail.groupby("Model").agg(
        median_r=("r_name_activity", "median"),
        frac_r_gt_0p3=("r_name_activity", lambda x: float((x > 0.3).mean())),
        frac_r_lt_0p1=("r_name_activity", lambda x: float((x < 0.1).mean())),
        top_frac_det_lt1pct=("top_frac_det_lt1pct", "mean")).reset_index()
    return detail, summary


def plot_name_activity(detail, out_path, model_order, svg_path=None, title=None):
    """Per-factor r(activity, named-gene score), one strip per model."""
    palette = dict(zip(model_order, _pal(model_order)))
    order = [m for m in model_order if m in set(detail["Model"])]
    if title is None:
        worst = detail.groupby("Model")["r_name_activity"].median().reindex(order).idxmin()
        frac = float((detail.loc[detail.Model == worst, "r_name_activity"] < 0.1).mean())
        title = f"{_labels([worst])[0]}: {frac:.0%} of factor labels miss their activity"
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.boxplot(data=detail, x="Model", y="r_name_activity", order=order, palette=palette,
                hue="Model", legend=False, fliersize=0, width=0.55, ax=ax)
    sns.stripplot(data=detail, x="Model", y="r_name_activity", order=order, color="#333333",
                  size=3, jitter=0.15, ax=ax)
    ax.axhline(0.1, ls="--", lw=0.8, color="#888888")
    ax.set_ylabel("r(activity, named genes)")
    ax.set_xlabel("")
    ax.set_title(title, fontsize=9)
    _model_ticks(ax, order)
    fig.tight_layout()
    _save(fig, out_path, svg_path)
    plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- #
# HTML report
# --------------------------------------------------------------------------- #
def _embed(path, alt):
    path = Path(path)
    if not path.exists():
        return f"<p><em>(missing: {alt})</em></p>"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<div class="fig"><img src="data:image/png;base64,{b64}" alt="{alt}"></div>'


def _table(df):
    def fmt(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else f"{v:.3f}"
        return str(v)
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{fmt(r[c])}</td>" for c in df.columns) + "</tr>"
                   for _, r in df.iterrows())
    return f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def build_modalities_report(out_dir, model_names, adata_shape, knobs, tables, notes="", only=None):
    """Render ``out_dir/report_modalities.html`` from the modality PNGs + tables.

    ``knobs`` = dict of config knobs; ``tables`` = dict with optional keys
    ``leaderboard``, ``sparsity``, ``collinearity``, ``best_program``,
    ``metadata``, ``stability``, ``quality``, ``geometry``, ``heldout_genes``
    (each a DataFrame).

    ``only`` restricts which modality sections are rendered (e.g. ``("heldout_genes",)`` for a run that
    computed modality 9 alone) — without it a partial run's report is mostly "(missing: ...)" notes.
    Any table with no modality section of its own is appended as a plain table rather than dropped.
    """
    out_dir = Path(out_dir)
    knob_tbl = _table(pd.DataFrame({"knob": list(knobs), "value": [str(v) for v in knobs.values()]}))
    sections = []

    def sec(title, png, alt, key, blurb):
        t = tables.get(key)
        tbl = _table(t) if isinstance(t, pd.DataFrame) and not t.empty else ""
        pngs = (png,) if isinstance(png, str) else tuple(png)
        figs = "".join(_embed(out_dir / f, alt) for f in pngs)
        return (key, f'<section><h2>{title}</h2><p class="blurb">{blurb}</p>'
                     f'{figs}{tbl}</section>')

    if "leaderboard" in tables:
        sections.append(("leaderboard",
                         f'<section><h2>Leaderboard</h2>{_table(tables["leaderboard"])}</section>'))
    if "acceptance" in tables:
        sections.append(("acceptance",
                         f'<section><h2>Acceptance checks</h2>{_table(tables["acceptance"])}</section>'))
    sections.append(sec("8 · Factor usage &amp; liveness", "mod8_factor_usage.png", "factor usage",
                        "factor_usage",
                        "Gauge-invariant per-factor amplitude <code>u_k = std_cells(z_k) · "
                        "std_genes(W_k)</code>, and the effective number of factors "
                        "<code>exp(entropy(u))</code>. This is the one modality that can see factor "
                        "collapse: <code>frac_used</code> (modality 1) is ~1.0 by construction for any "
                        "softplus decoder, modalities 4/6 score the top-30 genes of a factor whether or "
                        "not it is used at all, and modality 5 reduces with <code>max</code> over "
                        "factors. An L1/L2 column norm is <b>not</b> usable here: under the "
                        "<code>softmax_genes</code> link a near-constant column is pure null space, so "
                        "L1 credits a dump factor for magnitude that does nothing (measured: L1 "
                        "effective-K 2.98 vs 5.52 for the spread). <code>w_null_ratio</code> = "
                        "<code>mean/std</code> per column flags that separately (&gt;1 = mostly softmax "
                        "kernel)."))
    sections.append(sec("1 · Gene sparsity", "mod1_sparsity.png", "sparsity", "sparsity",
                        "How concentrated each factor's loadings are. The panel shows "
                        "<i>within-support</i> Gini — concentration among the genes a factor actually "
                        "uses. <b>Note:</b> global Gini is inflated by <i>structural</i> zeros for "
                        "mask-based models like EXPIMAP (its decoder is forced to 0 outside each "
                        "pathway); it and <i>fraction of genes used</i> stay in the table below."))
    sections.append(sec("2 · Program independence",
                        ("mod2_collinearity.png", "mod2_collinearity_pairs.png"), "collinearity",
                        "collinearity",
                        "Pairwise |Pearson r| between latent programs (cell usage), one matrix per "
                        "model. Want mostly independent programs; some collinearity is acceptable and "
                        "near-0 is over-orthogonal. Per-model mean/max and the redundant-pair "
                        "fraction are in the table."))
    sections.append(sec("3 · Stability", "mod3_stability.png", "stability", "stability",
                        "Retrained on subsampled cells; Hungarian-matched |corr| of subsample "
                        "factors vs the full-data model. Higher = more reproducible."))
    sections.append(sec("4 · MSigDB best-program", "mod4_best_program.png", "best_program",
                        "best_program",
                        "For each factor, the best-fitting library program (BH-corrected per "
                        "model×library). Four panels, grouped bars per model × library: "
                        "(1) median best-match fold-enrichment (effect size); (2) median best-match "
                        "−log10(BH q) (significance); (3) % factors passing both q and effect-size "
                        "cutoffs; (4) % factors passing the q cutoff only. <b>Held-out:</b> EXPIMAP's mask "
                        "programs are removed from H/C2 for all models (its factors ARE those "
                        "HALLMARK terms); C7 (lib2) is mask-disjoint. Note EXPIMAP is "
                        "annotation-supervised, so its enrichment reflects construction, not discovery."))
    sections.append(sec("5 · Factor↔metadata", "mod5_metadata.png", "metadata", "metadata",
                        "Max η² of any factor with each metadata variable. The panel shows the "
                        "biological variables (higher = better); the batch/technical variables and the "
                        "<code>bio_minus_batch</code> contrast are in the table."))
    sections.append(sec("6 · Factor biology quality (LLM judge)", "mod6_quality.png", "quality",
                        "quality",
                        "Integer 0-10 per factor from an evidence-grounded LLM judge (10 = textbook "
                        "single program, 5 = mixture, 0 = garbage); bar = model mean, dots = individual "
                        "factors, dashed line = the random-gene floor. The judge sees the top genes plus "
                        "in-population co-expression, curated enrichment and embedding compactness — "
                        "not gene names alone. Calibrated against random-gene control lists: "
                        "<code>ctrl_percentile</code> ≈ 0.5 means a factor sits at the random floor."))
    sections.append(sec("7 · Gene-pair geometry", "mod7_geometry.png", "geometry", "geometry",
                        "Spearman correlation between gene-pair distances in gene-embedding space "
                        "and in each model's decoder-loading space (all pairs over one shared gene "
                        "sample); the figure shows the <i>whitened</i> variant only. <b>Read the held-out "
                        "embedding column</b> (e.g. GenePT): the "
                        "training embedding (Geneformer) is what the semantic loss optimizes — and "
                        "with <code>decoder_mode='structural'</code> the loadings are a "
                        "deterministic function of it — so that column is a fidelity check, not "
                        "evidence of generalization. <i>whitened</i> = top-PCs deflated, removing "
                        "the anisotropic cosine floor a random embedding also has (the raw variant stays in "
                        "the table); "
                        "<code>spearman_r_null</code> (shuffled gene labels) is the ≈0 floor. "
                        "<b>Two limits to keep in mind:</b> the Geneformer column is literally the "
                        "penalty model's training objective (<code>loss_mode='geometric'</code> fits "
                        "that exact Gram), so it can only ever rank that arm first — it is off the "
                        "leaderboard for that reason; and row cosines depend on the per-factor gauge, "
                        "so pass <code>column_scale=std_cells(z_k)</code> or a model whose amplitude "
                        "is concentrated in one factor scores ~0 <i>because</i> of the concentration "
                        "(<code>gauge_fixed</code> records whether this was applied)."))
    sections.append(sec("9 · Held-out gene recovery", "mod9_heldout_recovery.png",
                        "held-out gene recovery", "heldout_genes",
                        "A fraction of the genes is withheld from training entirely and predicted "
                        "zero-shot: <code>W = softplus(s_k·cos(S_g, alpha_k) - b_k)</code> is a function "
                        "of the frozen embedding, so an unseen gene still has a loading row, while a "
                        "free-<code>W</code> decoder has none. Per-gene Spearman across cells, computed "
                        "<b>within batch</b> and on the pre-link scale, because the decoder's per-gene "
                        "batch offset (and intercept, if <code>bias=True</code>) are free parameters an "
                        "unseen gene cannot have — within a batch they are constants that drop out of a "
                        "rank correlation. Read three rows together: <code>emb_knn</code> is the "
                        "prior-only bar (held-out gene = cosine-weighted mean of its nearest TRAIN "
                        "genes' observed profiles, no model at all), <code>oracle_*</code> is the "
                        "ceiling (ridge fit of the gene's loading on the frozen latent, which uses the "
                        "gene's own counts), and a row-permuted embedding is the matched null. Beating "
                        "the ceiling's ⅔ while beating the null is the claim; failing to beat "
                        "<code>emb_knn</code> means the decoder is a smoothed embedding lookup."))

    if only is not None:
        keep = tuple(only) + ("leaderboard", "acceptance")
        sections = [(k, h) for k, h in sections if k in keep]
    # a table with no modality section of its own would otherwise be silently dropped from the report
    _shown = {k for k, _ in sections}
    for _key, _t in tables.items():
        if _key in _shown or not isinstance(_t, pd.DataFrame) or _t.empty:
            continue
        _head = _t if len(_t) <= 200 else _t.head(200)
        _note = "" if len(_t) <= 200 else f'<p class="meta">first 200 of {len(_t)} rows</p>'
        sections.append((_key, f'<section><h2>{_key}</h2>{_note}{_table(_head)}</section>'))
    sections = [h for _, h in sections]

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Modality factor benchmark</title><style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#222}}
h1{{border-bottom:2px solid #333}} h2{{margin-top:2.2rem;color:#1a4d7a}}
.blurb{{color:#555;font-size:.92rem}} .fig img{{max-width:100%;border:1px solid #ddd;border-radius:4px}}
table{{border-collapse:collapse;margin:1rem 0;font-size:.85rem}}
th,td{{border:1px solid #ccc;padding:3px 8px;text-align:right}} th{{background:#f0f4f8}}
td:first-child,th:first-child{{text-align:left}} .meta{{color:#666;font-size:.85rem}}
</style></head><body>
<h1>Factor-model modality benchmark</h1>
<p class="meta">Models: {', '.join(model_names)} · data {adata_shape[0]}×{adata_shape[1]}</p>
<p class="meta">{notes}</p>
<h2>Knobs</h2>{knob_tbl}
{''.join(sections)}
</body></html>"""
    path = out_dir / "report_modalities.html"
    path.write_text(html)
    return path


# --------------------------------------------------------------------------- #
# Modality 6 — evidence-grounded 0-10 factor biology-quality judge
# --------------------------------------------------------------------------- #
def _agent_payloads(loadings_or_lists, adata, gene_mapping, libraries, semantic_map,
                    n_top, layer, pop_mask):
    """Build ``{label: {"genes", "evidence"}}`` payloads for the judge.

    ``loadings_or_lists`` is either a genes×factors DataFrame (top-``n_top`` genes
    per column) or a ``{label: [symbols]}`` dict (used as-is, e.g. controls /
    planted programs). Evidence bundles are built once per factor, trimmed for the
    prompt: top-2 enriched sets and embedding compactness without the (verbose)
    per-gene neighbour lists.
    """
    import factor_evidence as fe
    idmap, universe = symbol_map(adata, gene_mapping)
    symbol_col = gene_mapping[1] if gene_mapping[1] in adata.var.columns else None
    var_symbols = [idmap.get(v, v) for v in adata.var_names]

    def _payload(genes):
        ev = fe.build_factor_evidence(
            genes, adata, symbol_col=symbol_col or "feature_name", layer=layer,
            pop_mask=pop_mask, libraries=libraries, universe=universe,
            semantic_map=semantic_map, var_symbols=var_symbols,
            n_top_enriched=2, n_semantic_query=0)
        return {"genes": list(genes), "evidence": ev}

    if isinstance(loadings_or_lists, dict):
        return {lbl: _payload(g) for lbl, g in loadings_or_lists.items()}
    L = loadings_or_lists
    out = {}
    for f in L.columns:
        top = L[f].nlargest(n_top).index.tolist()
        out[str(f)] = _payload([idmap.get(g, g) for g in top])
    return out


def make_control_lists(adata, gene_mapping, *, n_top=30, n_controls=20, seed=0):
    """``n_controls`` random gene lists of size ``n_top`` drawn from the symbol
    universe — the negative-control floor the agent must score below."""
    _, universe = symbol_map(adata, gene_mapping)
    pool = sorted(universe)
    rng = np.random.default_rng(seed)
    return {f"__control_{i}": list(rng.choice(pool, size=min(n_top, len(pool)), replace=False))
            for i in range(n_controls)}


def score_factor_quality(loadings_dict, adata, gene_mapping, libraries, *,
                         cell_type_context, semantic_map=None, scorer=None,
                         backend="cli", model=None, cache_path=None,
                         n_top=30, n_controls=12, control_seed=0, layer=None,
                         pop_mask=None, max_workers=4, batch_size=20,
                         rank_by="specificity", keep_genes=None):
    """Score every factor of every model 0-10 for biological quality.

    Each factor's top-``n_top`` genes get an evidence bundle
    (``factor_evidence.build_factor_evidence``: in-population co-expression,
    curated enrichment, embedding compactness) and an integer 0-10 quality score
    from ``llm_scorers.FactorQualityScorer`` (10 = textbook single program,
    5 = mixture, 0 = garbage). ``n_controls`` random gene lists are scored once to
    calibrate: each factor gets a ``ctrl_percentile`` (fraction of controls it
    out-scores, ties half-weighted, so a factor at the random floor sits at ~0.5).

    All models' factors are submitted in ONE ``score_factors`` call so batches fill
    across models — the dominant token cost is the fixed per-call prefix, not the
    per-factor payload. ``backend="cli"`` (default) scores via the Claude Code CLI
    (no API key); ``backend="api"`` uses the Anthropic API.

    ``rank_by="specificity"`` (default) picks each factor's top-``n_top`` genes through
    :func:`specificity_loadings`, so the judge sees the same kind of gene list for every arm; the
    ranking variant is folded into the scorer's cache key, so switching it re-scores rather than
    silently reusing a score computed from a different list. ``keep_genes`` restricts which genes
    may be ranked (:func:`_rank_basis`); the filtered lists are new gene lists, so they re-score.

    Returns ``(detail_df, summary_df, ctrl_scores)``.
    """
    from llm_scorers import FactorQualityScorer
    if scorer is None:
        scorer = FactorQualityScorer(model=model, backend=backend, cache_path=cache_path,
                                     cell_type_context=cell_type_context,
                                     max_workers=max_workers, batch_size=batch_size,
                                     list_variant="" if rank_by == "raw" else rank_by)

    # controls (model-independent; scored once, cached by gene list). They are random gene lists,
    # not loadings, so `rank_by` cannot apply to them: score them under the bare cache key so the
    # random floor stays the same number across ranking variants instead of being re-judged.
    ctrl_scores = np.array([], float)
    if n_controls:
        controls = make_control_lists(adata, gene_mapping, n_top=n_top,
                                      n_controls=n_controls, seed=control_seed)
        cp = _agent_payloads(controls, adata, gene_mapping, libraries, semantic_map,
                             n_top, layer, pop_mask)
        _variant = getattr(scorer, "list_variant", "")
        scorer.list_variant = ""
        try:
            cv = scorer.score_factors(cp)
        finally:
            scorer.list_variant = _variant
        ctrl_scores = np.array([v["quality"] for v in cv.values()
                                if v.get("quality") == v.get("quality")], float)
        if ctrl_scores.size:
            print(f"  random-gene control floor: mean {ctrl_scores.mean():.1f}, "
                  f"max {ctrl_scores.max():.0f} (n={ctrl_scores.size})")

    payloads, index = {}, []
    for model_name, L in _rank_basis(loadings_dict, rank_by, keep_genes, adata=adata).items():
        for lbl, p in _agent_payloads(L, adata, gene_mapping, libraries, semantic_map,
                                      n_top, layer, pop_mask).items():
            payloads[f"{model_name}::{lbl}"] = p
            index.append((model_name, lbl))
    rows_out = scorer.score_factors(payloads)

    rows = []
    for model_name, lbl in index:
        v = rows_out.get(f"{model_name}::{lbl}", {})
        q = v.get("quality", float("nan"))
        pct = (float((ctrl_scores < q).mean() + 0.5 * (ctrl_scores == q).mean())
               if ctrl_scores.size and q == q else float("nan"))
        rows.append(dict(Model=model_name, Factor=lbl, quality=q,
                         program=v.get("program"), reason=v.get("reason"),
                         ctrl_percentile=pct))
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail, pd.DataFrame(), ctrl_scores

    summary = (detail.groupby("Model").agg(
        n_factors=("Factor", "size"),
        n_scored=("quality", "count"),
        mean_quality=("quality", "mean"),
        median_quality=("quality", "median"),
        frac_good=("quality", lambda s: float((s >= 7).mean())),
        frac_garbage=("quality", lambda s: float((s <= 3).mean())),
        mean_ctrl_percentile=("ctrl_percentile", "mean"),
        frac_above_ctrl95=("ctrl_percentile", lambda s: float((s > 0.95).mean())),
    ).reset_index())
    for r in summary.itertuples():
        if r.n_scored < r.n_factors:
            print(f"  ! {r.Model}: {r.n_factors - r.n_scored}/{r.n_factors} factors unscored "
                  "— rerun the cell to fill them (NaNs are not cached)")
    return detail, summary, ctrl_scores


def plot_factor_quality(detail, summary, ctrl_scores, out_path, model_order=None,
                        svg_path=None):
    """Per-model 0-10 biology quality: mean bar + per-factor dots against the random-gene
    floor. ``frac_good``/``frac_garbage`` stay in the summary table, not the figure."""
    d = summary.set_index("Model")
    if model_order:
        d = d.reindex([m for m in model_order if m in d.index])
    order = list(d.index)
    x = np.arange(len(order))
    ctrl_mean = float(np.mean(ctrl_scores)) if len(ctrl_scores) else float("nan")

    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.bar(x, d["mean_quality"].values, color=_pal(order), width=0.6)
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        q = detail.loc[detail["Model"] == m, "quality"].dropna().values
        ax.scatter(i + rng.uniform(-0.16, 0.16, q.size), q, s=14, color="0.25",
                   edgecolor="none", alpha=0.7, zorder=3, rasterized=True)
    if ctrl_mean == ctrl_mean:
        ax.axhline(ctrl_mean, ls="--", lw=1, color="#e76f51")
        ax.text(len(order) - 0.4, ctrl_mean + 0.2, "random-gene floor", fontsize=6,
                ha="right", color="#e76f51")
    ax.set_ylabel("Quality score (0–10)"); ax.set_ylim(0, 10.5)
    ax.set_title("Quality score per model")
    _model_ticks(ax, order)
    fig.tight_layout()
    _save(fig, out_path, svg_path)
    plt.show()
    plt.close(fig)
    return fig


# --------------------------------------------------------------------------- #
# Modality 7 — gene-pair geometry: embedding space vs learned loading space
# --------------------------------------------------------------------------- #
# For a fixed set of gene pairs, correlate the pairwise distance in gene-embedding
# space with the pairwise distance in the model's decoder-loading space. Higher
# Spearman r = the learned gene space carries more of the embedding's geometry.
#
# Circularity warning: for SemanticSCVI this IS the training objective
# (`SemanticLDVAE.loss`, loss_mode='geometric', compares the cosine Gram of the
# effective loadings to the cosine Gram of the semantic map), and with
# decoder_mode='structural' the loadings are a deterministic function of the
# embedding. So rank models on a HELD-OUT embedding (one no model was trained on);
# the training-embedding column only confirms the loss did what it optimizes.
# Two further guards: a whitened variant (center + deflate the top PCs) because
# raw Geneformer cosines are anisotropic — a model can match that constant floor
# without learning biology — and a shuffled-gene null giving the r ≈ 0 floor.


def _l2norm(M, eps=1e-12):
    M = np.asarray(M, dtype=np.float64)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + eps)


def _whiten_rows(S, n_pc_remove=2):
    """Column-center, deflate the top-``n_pc_remove`` PCs, L2 row-normalize.

    Strips the anisotropic constant floor + dominant global axes (gene frequency /
    detection) that a random embedding also has. ``S`` must already be restricted
    to valid (non-zero) rows.
    """
    S = np.asarray(S, dtype=np.float64) - np.asarray(S, dtype=np.float64).mean(0, keepdims=True)
    if n_pc_remove and n_pc_remove > 0:
        _, _, Vt = np.linalg.svd(S, full_matrices=False)
        P = Vt[:n_pc_remove]
        S = S - (S @ P.T) @ P
    return _l2norm(S)


def _cos_dist_matrix(M):
    """Cosine-distance matrix (1 - cosine) of the rows of ``M``."""
    Mn = _l2norm(M)
    return 1.0 - (Mn @ Mn.T)


def _upper(D):
    """Strict upper triangle of a square matrix as a 1-D vector (no diagonal)."""
    i, j = np.triu_indices(D.shape[0], k=1)
    return D[i, j]


def _rank(x):
    """Average-tie ranks (Spearman = Pearson on these)."""
    from scipy.stats import rankdata
    return rankdata(x)


def _corr(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.size < 3 or not np.isfinite(a).all() or not np.isfinite(b).all():
        return float("nan")
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return float("nan")
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


def _rowwise_rank(D):
    """Per-gene ranks of the OFF-DIAGONAL distances: drop each row's self-pair (a
    zero distance that agrees in every space and would inflate every per-gene r),
    then rank the remaining n-1 entries."""
    n = D.shape[0]
    off = D[~np.eye(n, dtype=bool)].reshape(n, n - 1)
    order = np.argsort(off, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.float64)
    np.put_along_axis(ranks, order, np.arange(n - 1, dtype=np.float64), axis=1)
    return ranks


def _rowwise_corr(A, B):
    """Pearson r per row between two same-shape matrices."""
    A = A - A.mean(1, keepdims=True)
    B = B - B.mean(1, keepdims=True)
    num = (A * B).sum(1)
    den = np.sqrt((A ** 2).sum(1) * (B ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _double_center(G):
    return G - G.mean(1, keepdims=True) - G.mean(0, keepdims=True) + G.mean()


def _knn_jaccard(D_emb, D_mod, k):
    """Mean over genes of the Jaccard overlap between each gene's ``k`` nearest
    neighbours in embedding space and in loading space. Local-geometry complement
    to the global pair correlation; neighbours are ranked on the double-centered
    similarity (= -distance) so the anisotropy floor doesn't dominate the ranking."""
    n = D_emb.shape[0]
    k = min(int(k), n - 1)
    if k < 1:
        return float("nan")

    def _sets(D):
        S = _double_center(-D)
        np.fill_diagonal(S, -np.inf)
        return np.argpartition(-S, k, axis=1)[:, :k]

    A, B = _sets(D_emb), _sets(D_mod)
    inter = np.array([len(set(a) & set(b)) for a, b in zip(A, B)], float)
    return float(np.mean(inter / (2 * k - inter)))


def compute_gene_geometry(loadings_dict, semantic_maps, *, n_genes=1500, seed=0,
                          whiten_pcs=2, knn_k=20, heldout=("genept",), column_scale=None):
    """Correlate gene-pair distances in embedding space vs in each model's loading space.

    ``semantic_maps`` = ``{name: (n_genes_total, d) tensor/array}`` with rows aligned
    to the loadings index (the ``maps`` dict the notebooks already build). Genes with
    a zero row (missing from the embedding vocabulary) are dropped — in every map, so
    all spaces and all models are scored on the SAME genes. One seeded sample of
    ``n_genes`` of them is used (``None`` → all valid), and all pairs among them.

    Per (Model, embedding, variant ∈ {raw, whitened}) the summary reports the global
    Spearman/Pearson r over pairs, the shuffled-gene null (permuted loading rows), a
    top-``knn_k`` neighbourhood Jaccard, and the mean/median per-gene r. ``heldout``
    names the spaces no model was trained on — those rows get ``heldout=True`` and are
    the honest ranking; the training-embedding rows are a fidelity check only.

    ⚠️ Two caveats this metric cannot escape, both learned the hard way on haniffa_cd8:

    1. **It is the penalty model's training objective.** ``loss_mode='geometric'`` fits the gene-gene
       cosine Gram of the loadings to the embedding Gram, which is exactly what is correlated here, so
       the trained-embedding column ranks "who optimized this quantity", not who is better. Keep it as
       a fidelity check; do not put it on a leaderboard.
    2. **Row cosines depend on the per-column gauge.** The columns of ``W`` are only pinned by the KL
       term, so a single high-amplitude column can dominate every gene's row direction. Pass
       ``column_scale`` (e.g. ``std_cells(z_k)`` from ``compute_factor_usage``) to put every model in
       the identifiable gauge before the cosines are taken. Without it, a model whose amplitude is
       concentrated in one factor scores near 0 *because* of the concentration: the structural arm's
       mean squared gene-row cosine was 0.615 vs the penalty arm's 0.114.

    ``column_scale`` = ``{model: [K] array}``; each loading column is multiplied by its scale before
    distances are computed (row cosines are invariant to per-gene scaling, not per-factor).

    Returns ``(detail, summary)``: detail has one row per (Model, embedding, variant,
    Gene) with that gene's ``gene_r``.
    """
    names = list(semantic_maps)
    if not names:
        raise ValueError("semantic_maps is empty")
    genes_index = next(iter(loadings_dict.values())).index
    n_total = len(genes_index)

    maps = {}
    valid = np.ones(n_total, bool)
    for nm, S in semantic_maps.items():
        S = np.asarray(S.cpu().numpy() if hasattr(S, "cpu") else S, dtype=np.float64)
        if S.shape[0] != n_total:
            raise ValueError(f"semantic_maps['{nm}'] has {S.shape[0]} rows, "
                             f"loadings have {n_total} genes")
        maps[nm] = S
        valid &= np.linalg.norm(S, axis=1) > 0
    for L in loadings_dict.values():
        valid &= np.isfinite(L.to_numpy()).all(1) & (np.abs(L.to_numpy()).sum(1) > 0)

    idx = np.where(valid)[0]
    if idx.size < 10:
        raise ValueError(f"only {idx.size} genes have a valid row in every embedding")
    if n_genes is not None and idx.size > n_genes:
        idx = np.sort(np.random.default_rng(seed).choice(idx, size=int(n_genes), replace=False))
    genes = [str(g) for g in genes_index[idx]]
    n_pairs = idx.size * (idx.size - 1) // 2
    print(f"  gene-pair geometry: {idx.size} genes shared across "
          f"{len(maps)} embedding(s) -> {n_pairs:,} pairs")

    # embedding-side distances (raw + whitened), computed once per space
    emb = {}
    for nm, S in maps.items():
        Sv = S[idx]
        emb[(nm, "raw")] = _cos_dist_matrix(Sv)
        emb[(nm, "whitened")] = _cos_dist_matrix(_whiten_rows(Sv, n_pc_remove=whiten_pcs))

    perm = np.random.default_rng(seed + 1).permutation(idx.size)
    rows, det_rows = [], []
    for model, L in loadings_dict.items():
        W = L.to_numpy()[idx]
        if column_scale is not None and model in column_scale:
            cs = np.asarray(column_scale[model], float)
            if cs.shape[0] != W.shape[1]:
                raise ValueError(f"column_scale['{model}'] has {cs.shape[0]} entries, "
                                 f"loadings have {W.shape[1]} factors")
            W = W * cs[None, :]
        D_mod = _cos_dist_matrix(W)
        D_null = D_mod[np.ix_(perm, perm)]
        up_mod, up_null = _upper(D_mod), _upper(D_null)
        r_mod = _rank(up_mod)
        mod_rank_rows = _rowwise_rank(D_mod)
        for (nm, variant), D_emb in emb.items():
            up_emb = _upper(D_emb)
            sp = _corr(_rank(up_emb), r_mod)
            rows.append(dict(
                Model=model, embedding=nm, variant=variant, heldout=nm in tuple(heldout),
                gauge_fixed=bool(column_scale is not None and model in column_scale),
                n_genes=int(idx.size), n_pairs=int(n_pairs),
                spearman_r=sp, pearson_r=_corr(up_emb, up_mod),
                spearman_r_null=_corr(_rank(up_emb), _rank(up_null)),
                knn_jaccard=_knn_jaccard(D_emb, D_mod, knn_k) if knn_k else float("nan"),
            ))
            gene_r = _rowwise_corr(_rowwise_rank(D_emb), mod_rank_rows)
            det_rows.append(pd.DataFrame(dict(
                Model=model, embedding=nm, variant=variant, Gene=genes, gene_r=gene_r)))
    detail = pd.concat(det_rows, ignore_index=True) if det_rows else pd.DataFrame()
    summary = pd.DataFrame(rows)
    if not summary.empty:
        g = detail.groupby(["Model", "embedding", "variant"])["gene_r"]
        summary = summary.merge(
            g.mean().rename("mean_gene_r").reset_index(), on=["Model", "embedding", "variant"]
        ).merge(
            g.median().rename("median_gene_r").reset_index(), on=["Model", "embedding", "variant"])
    return detail, summary


def plot_gene_geometry(detail, summary, out_path, model_order=None, svg_path=None,
                       heldout_first=True):
    """Gene-pair geometry, WHITENED variant only (the raw cosines are anisotropic, so a model
    can match that floor without learning anything): per-model Spearman r for the held-out and
    the training embedding, against the shuffled-gene null. ``detail`` (per-gene r) is kept in
    the signature and in the CSV, but is no longer plotted."""
    order = [m for m in (model_order or sorted(summary["Model"].unique()))
             if m in set(summary["Model"])]
    s_w = summary[summary.variant == "whitened"]
    s_w = s_w if not s_w.empty else summary
    combos = (s_w[["embedding", "variant", "heldout"]].drop_duplicates()
              .sort_values(["heldout", "embedding"], ascending=[not heldout_first, True]))
    x = np.arange(len(order))
    width = 0.8 / max(len(combos), 1)
    palette = ["#1a4d7a", "#83c5be", "#e9c46a", "#f4a261"]

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for c, (_, row) in enumerate(combos.iterrows()):
        sub = s_w[(s_w.embedding == row.embedding) & (s_w.variant == row.variant)]
        sub = sub.set_index("Model").reindex(order)
        lbl = "Held-out embedding" if row.heldout else "Training embedding"
        ax.bar(x + (c - (len(combos) - 1) / 2) * width, sub["spearman_r"].values, width,
               label=lbl, color=palette[c % len(palette)])
    null = float(np.nanmean(s_w["spearman_r_null"])) if len(s_w) else float("nan")
    if null == null:
        ax.axhline(null, ls="--", lw=1, color="#e76f51")
        ax.text(len(order) - 0.4, null, " shuffled control", fontsize=6, va="bottom",
                ha="right", color="#e76f51")
    ax.axhline(0, lw=0.6, color="0.5")
    ax.set_ylabel("Geometry preserved (Spearman r)")
    ax.set_title("Geometry correlation per model")
    _model_ticks(ax, order)
    ax.legend(ncol=len(combos), loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    _save(fig, out_path, svg_path)
    plt.show()
    plt.close(fig)
    return fig


# --------------------------------------------------------------------------- #
# Modality 9 — held-out GENE recovery (zero-shot generalization to unseen genes)
# --------------------------------------------------------------------------- #
# Only a structural decoder can be asked this question: W = softplus(s_k cos(S, alpha_k) - b_k) is a
# function of the frozen gene embedding, so a gene absent from the training gene set still has a row.
# A free-W decoder (`penalty`, `ldvae_nn`, scHPF, cNMF) has no row for it at all — their entry here is
# an ORACLE that fits the held-out gene's loading on its own observed counts, i.e. an upper bound on
# what any linear-in-z model could achieve, not a competitor.
#
# Scored on the pre-link scale (`W_g . z`) rather than on `px_scale`: the softmax normalizer and the
# library size are per-CELL scalars, so including them would let a gene's score depend on the other
# genes in the union. A per-gene rank correlation across cells is invariant to any per-gene monotone
# transform, which is exactly the freedom the missing per-gene terms represent.
#
# Two per-gene free parameters are unavailable for an unseen gene and are handled by scoring WITHIN
# batch: the decoder's `covariate_layer` is `nn.Linear(n_batch, G)` and (with bias=True) there is a
# per-gene intercept. Within one batch both are constants for gene g, so they drop out of an
# across-cell rank correlation. Pooling across batches instead would charge the model for a term it
# structurally cannot have.


def split_genes_holdout(adata, *, frac=0.2, seed=0, layer=None, n_strata=10):
    """Boolean train mask over ``adata.var_names`` + a short id for cache slugs.

    Held-out genes are sampled *within* mean-expression deciles, so the held-out set is not the
    low-expressed tail (which would be trivially unpredictable and would make every arm look equally
    bad). Returns ``(train_mask, heldout_mask, split_id)``.
    """
    X = adata.layers[layer] if layer is not None else adata.X
    mean = np.asarray(X.mean(axis=0)).ravel()
    rng = np.random.default_rng(seed)
    order = np.argsort(mean, kind="stable")
    heldout = np.zeros(adata.n_vars, dtype=bool)
    for stratum in np.array_split(order, n_strata):
        n_take = int(round(frac * len(stratum)))
        if n_take:
            heldout[rng.choice(stratum, size=n_take, replace=False)] = True
    train = ~heldout
    split_id = f"g{adata.n_vars}f{int(frac * 100)}s{seed}"
    return train, heldout, split_id


def heldout_targets(adata, heldout_mask, *, layer=None, target_sum=1e4):
    """Observed library-normalized expression of the held-out genes, [n_cells, n_heldout].

    Normalized by each cell's total over ALL genes (train + held-out): the target must not depend on
    which genes a given model happened to be trained on.
    """
    import scipy.sparse as sp

    X = adata.layers[layer] if layer is not None else adata.X
    total = np.asarray(X.sum(axis=1)).ravel()
    total[total == 0] = 1.0
    Xh = X[:, heldout_mask]
    Xh = Xh.toarray() if sp.issparse(Xh) else np.asarray(Xh)
    # float32: the train-gene matrix this also builds is [n_cells, ~2000] and only feeds a rank
    # correlation / a kNN average, neither of which needs double precision
    return ((Xh / total[:, None]) * target_sum).astype(np.float32)


def heldout_detection_rate(adata, heldout_mask, *, cells=None, layer=None):
    """Fraction of scored cells in which each held-out gene is detected, [n_heldout].

    The POWER FILTER for modality 9, and deliberately model-free: a per-gene Spearman across cells is
    computed over ranks, so a gene detected in 2% of cells is ~98% ties and its ``r`` is pinned near
    zero no matter how good the predictor is. Round B pooled such genes into the median and measured
    the noise floor (oracle ceiling 0.028 median over 486 genes, 63% of them below 0.05). Selecting on
    an oracle instead would condition on the gene's own counts *and* on some model's latent; detection
    rate uses neither, so the threshold can be fixed before any predictor exists.
    """
    import scipy.sparse as sp

    X = adata.layers[layer] if layer is not None else adata.X
    if cells is not None:
        X = X[np.asarray(cells)]
    Xh = X[:, heldout_mask]
    nz = (Xh > 0).sum(axis=0)
    nz = np.asarray(nz.todense() if sp.issparse(nz) else nz).ravel()
    return nz / float(Xh.shape[0])


def predict_from_loadings(W_heldout, z):
    """Model prediction for held-out genes: ``z @ W.T`` -> [n_cells, n_heldout]."""
    return np.asarray(z, dtype=np.float64) @ np.asarray(W_heldout, dtype=np.float64).T


def fit_oracle_loadings(target, z, *, l2=1e-3, nonneg=True):
    """ORACLE loadings for the held-out genes: ridge-regress each gene's observed profile on the
    frozen latent. Uses the held-out gene's own counts, so it is a ceiling, not a prediction — it
    answers "how much of this gene is expressible as a non-negative combination of these K factors".
    """
    Z = np.asarray(z, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    A = Z.T @ Z + l2 * np.eye(Z.shape[1])
    W = np.linalg.solve(A, Z.T @ Y).T  # [G_hold, K]
    if nonneg:
        W = np.clip(W, 0.0, None)
    return W


def fit_embedding_probe(S_train, W_train, *, l2_grid=(1e-2, 1e-1, 1.0, 10.0, 100.0), n_folds=5,
                        seed=0):
    """POST-HOC PROBE: ridge-regress a model's *fitted* loadings on the gene embedding.

    The competitor this exists to test: take a free-``W`` factor model that has no row for an unseen
    gene, learn a linear map ``S_g -> W_g`` from its training-gene loadings after the fact, and use
    that to fill in the held-out rows. If it matches ``structural_zeroshot``, the structural
    decoder's built-in map is worth nothing over a regression bolted on afterwards and the result is
    a post-hoc probe result, not a model result.

    Contrast with :func:`fit_oracle_loadings`, which regresses the held-out gene's **own observed
    counts** on the latent (a ceiling). This function never sees held-out counts *or* held-out
    embedding rows: ``l2`` is chosen by K-fold CV over the training genes predicting their own
    loadings, so the baseline gets its strongest honest form.

    Returns ``(A, l2_chosen)`` with ``A`` of shape [D, K]; predict via
    ``np.clip(S_heldout @ A, 0, None)`` to match the positive-weight decoder.
    """
    S = np.asarray(S_train, dtype=np.float64)
    W = np.asarray(W_train, dtype=np.float64)
    if S.shape[0] != W.shape[0]:
        raise ValueError(f"S_train has {S.shape[0]} rows but W_train has {W.shape[0]}")

    def _solve(Sf, Wf, l2):
        return np.linalg.solve(Sf.T @ Sf + l2 * np.eye(Sf.shape[1]), Sf.T @ Wf)

    l2_grid = tuple(float(x) for x in l2_grid)
    if len(l2_grid) > 1:
        folds = np.arange(S.shape[0]) % int(n_folds)
        folds = np.random.default_rng(seed).permutation(folds)
        errs = []
        for l2 in l2_grid:
            e = 0.0
            for f in range(int(n_folds)):
                tr, va = folds != f, folds == f
                e += float(((S[va] @ _solve(S[tr], W[tr], l2) - W[va]) ** 2).sum())
            errs.append(e)
        l2_chosen = l2_grid[int(np.argmin(errs))]
    else:
        l2_chosen = l2_grid[0]
    return _solve(S, W, l2_chosen), l2_chosen


def predict_emb_knn(semantic_map, train_mask, heldout_mask, observed_train, *, k=15):
    """PRIOR-ONLY baseline: a held-out gene's profile is the cosine-weighted mean of the observed
    profiles of its ``k`` nearest *training* genes in embedding space. No expression data for the
    held-out gene and no trained model anywhere — if a model cannot beat this, its decoder is a
    smoothed embedding lookup.

    ``observed_train`` is [n_cells, n_train] library-normalized expression of the training genes.
    """
    S = np.asarray(semantic_map, dtype=np.float64)
    S = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-12)
    St, Sh = S[train_mask], S[heldout_mask]
    C = Sh @ St.T  # [G_hold, G_train] cosine
    k = min(int(k), C.shape[1])
    idx = np.argpartition(-C, k - 1, axis=1)[:, :k]
    pred = np.empty((observed_train.shape[0], C.shape[0]), dtype=np.float64)
    for j in range(C.shape[0]):
        nb = idx[j]
        w = np.clip(C[j, nb], 0, None)
        w = w / w.sum() if w.sum() > 0 else np.full(k, 1.0 / k)
        pred[:, j] = observed_train[:, nb] @ w
    return pred


def _colwise_spearman(A, B):
    """Spearman r per column between two [n, G] matrices (rank once, then Pearson).

    A column that is constant in either matrix (e.g. a gene with zero counts in this batch) has zero
    rank variance and comes back NaN rather than 0 — it carries no information either way.
    """
    from scipy.stats import rankdata

    Ra = rankdata(np.asarray(A, dtype=np.float64), axis=0)
    Rb = rankdata(np.asarray(B, dtype=np.float64), axis=0)
    Ra = Ra - Ra.mean(0, keepdims=True)
    Rb = Rb - Rb.mean(0, keepdims=True)
    num = (Ra * Rb).sum(0)
    den = np.sqrt((Ra ** 2).sum(0) * (Rb ** 2).sum(0))
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _summarize_recovery(detail):
    return (detail.groupby("Predictor")["r"]
            .agg(median_r="median", mean_r="mean",
                 q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75),
                 frac_pos=lambda s: float((s > 0).mean()), n_genes="count")
            .reset_index())


def compute_heldout_gene_recovery(predictions, target, gene_names, *, batch_labels=None,
                                  min_cells_per_batch=200, detection=None,
                                  min_detection_rate=None):
    """Score every predictor of the held-out genes. ``predictions`` = {name: [n_cells, n_heldout]}.

    Per gene: Spearman across cells, computed within each batch and averaged weighted by cell count
    (see the note at the top of this section — the per-gene batch offset a zero-shot prediction cannot
    have is constant within a batch). With ``batch_labels=None`` it is a single pooled correlation.

    ``detection`` (from :func:`heldout_detection_rate`) plus ``min_detection_rate`` splits the report
    in two: ``subset='powered'`` over genes at or above the threshold — the PRIMARY statistic — and
    ``subset='all'`` over every gene, kept only as the secondary number. Genes below the threshold are
    ~all ties in the rank correlation, so pooling them measures the metric's noise floor rather than
    any predictor (Round B: pooled ceiling 0.028, powered ceiling ~0.15). The threshold must be fixed
    before ``r`` is inspected; ``recovery_sensitivity`` reports the pre-declared alternatives.
    """
    if batch_labels is None:
        groups = [("all", np.ones(target.shape[0], dtype=bool))]
    else:
        lab = np.asarray(batch_labels)
        groups = [(str(b), lab == b) for b in pd.unique(lab)]
        groups = [(b, m) for b, m in groups if m.sum() >= min_cells_per_batch]

    rows = []
    for name, P in predictions.items():
        acc = np.zeros((len(groups), len(gene_names))) * np.nan
        wts = np.zeros(len(groups))
        for gi, (_, m) in enumerate(groups):
            acc[gi] = _colwise_spearman(target[m], P[m])
            wts[gi] = m.sum()
        with np.errstate(invalid="ignore"):
            num = np.nansum(acc * wts[:, None], axis=0)
            den = np.nansum(np.where(np.isfinite(acc), wts[:, None], 0.0), axis=0)
            r = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        rows.append(pd.DataFrame(dict(Predictor=name, gene=list(gene_names), r=r)))
    detail = pd.concat(rows, ignore_index=True)

    if detection is not None:
        det = pd.Series(np.asarray(detection, dtype=float), index=list(gene_names))
        detail["detection"] = detail["gene"].map(det)
        if min_detection_rate is not None:
            detail["powered"] = detail["detection"] >= float(min_detection_rate)

    if "powered" in detail:
        summary = pd.concat(
            [_summarize_recovery(detail[detail["powered"]]).assign(subset="powered"),
             _summarize_recovery(detail).assign(subset="all")],
            ignore_index=True)
    else:
        summary = _summarize_recovery(detail).assign(subset="all")
    return detail, summary


def add_recovery_contrasts(detail, summary, *, reference="emb_knn", ceiling=None):
    """Per-predictor gene-paired contrasts against the prior-only baseline (and, if given, the
    fraction of the oracle ceiling reached), computed WITHIN each ``subset`` of ``summary``.

    Paired on genes, because gene difficulty dominates the spread of ``r`` — a median difference of
    medians would hide it. Subset-aware because a contrast pooled over undetected genes is what turned
    Round B's powered-subset win (93% of ceiling) into a reported ``frac_of_ceiling`` of 0.48.
    ``p_vs_ref`` is a paired Wilcoxon signed-rank test against ``reference`` on that subset's genes.
    """
    from scipy.stats import wilcoxon

    out = summary.copy()
    for col in ("median_r_minus_ref", "frac_genes_beat_ref", "frac_of_ceiling", "p_vs_ref"):
        out[col] = np.nan
    subsets = out["subset"].unique() if "subset" in out else ["all"]
    for sub in subsets:
        d_sub = detail[detail["powered"]] if (sub == "powered" and "powered" in detail) else detail
        wide = d_sub.pivot_table(index="gene", columns="Predictor", values="r")
        rows = out["subset"] == sub if "subset" in out else slice(None)
        if reference in wide:
            d = wide.sub(wide[reference], axis=0)
            out.loc[rows, "median_r_minus_ref"] = out.loc[rows, "Predictor"].map(d.median())
            out.loc[rows, "frac_genes_beat_ref"] = out.loc[rows, "Predictor"].map((d > 0).mean())
            pvals = {}
            for c in wide.columns:
                if c == reference:
                    continue
                pair = wide[[c, reference]].dropna()
                # all-zero differences (or <2 pairs) leave wilcoxon undefined rather than significant
                pvals[c] = (float(wilcoxon(pair[c], pair[reference]).pvalue)
                            if len(pair) > 1 and (pair[c] - pair[reference]).abs().sum() > 0
                            else np.nan)
            out.loc[rows, "p_vs_ref"] = out.loc[rows, "Predictor"].map(pvals)
        if ceiling is not None and ceiling in wide:
            out.loc[rows, "frac_of_ceiling"] = out.loc[rows, "Predictor"].map(
                wide.median() / max(float(wide[ceiling].median()), 1e-12))
    return out


def recovery_sensitivity(detail, *, thresholds=(0.05, 0.10, 0.20), reference="emb_knn",
                         ceiling=None):
    """Pre-declared SECONDARY table: the primary medians as a function of the detection-rate cut.

    Declared alongside the primary threshold so that reading it cannot become threshold shopping — the
    point is to show the reader how the verdict moves with the filter, not to pick the best row.
    """
    if "detection" not in detail:
        raise ValueError("recovery_sensitivity needs a `detection` column — pass `detection=` to "
                         "compute_heldout_gene_recovery")
    rows = []
    for t in thresholds:
        sub = detail[detail["detection"] >= t]
        wide = sub.pivot_table(index="gene", columns="Predictor", values="r")
        if not len(wide):
            continue
        med = wide.median()
        ceil_med = float(med[ceiling]) if (ceiling is not None and ceiling in med) else np.nan
        for pred in wide.columns:
            d = (wide[pred] - wide[reference]) if reference in wide else pd.Series(dtype=float)
            rows.append(dict(
                min_detection_rate=t, Predictor=pred, n_genes=int(wide[pred].notna().sum()),
                median_r=float(med[pred]),
                median_r_minus_ref=float(d.median()) if len(d) else np.nan,
                frac_genes_beat_ref=float((d > 0).mean()) if len(d) else np.nan,
                frac_of_ceiling=float(med[pred] / ceil_med) if np.isfinite(ceil_med)
                and abs(ceil_med) > 1e-12 else np.nan))
    return pd.DataFrame(rows)


def plot_heldout_recovery(detail, summary, out_path, predictor_order=None, svg_path=None,
                          reference="emb_knn", min_detection_rate=None,
                          sensitivity_thresholds=(0.0, 0.02, 0.05, 0.10, 0.20, 0.30)):
    """Panels 1-2 show the PRIMARY (powered) subset; panel 3 shows why that subset is the primary one.

    With ``min_detection_rate`` set, panels 1-2 are restricted to genes at or above it and panel 3
    sweeps the cut, so the collapse of the oracle ceiling on undetected genes is visible rather than
    something the reader has to infer from a median.
    """
    order = predictor_order or list(summary["Predictor"])
    has_det = "detection" in detail
    d_plot = (detail[detail["detection"] >= min_detection_rate]
              if has_det and min_detection_rate is not None else detail)
    n_panels = 3 if has_det else 2
    widths = [1.35, 1, 1.1][:n_panels]
    fig, axes = plt.subplots(1, n_panels, figsize=(4.2 + 3.5 * n_panels, 4.2),
                             gridspec_kw={"width_ratios": widths})
    ax = axes[0]
    sns.boxplot(data=d_plot, x="Predictor", y="r", order=order, ax=ax, hue="Predictor",
                legend=False, palette="tab10", showfliers=False)
    sns.stripplot(data=d_plot, x="Predictor", y="r", order=order, ax=ax, color="0.2",
                  size=2, alpha=0.35)
    ax.axhline(0, color="0.6", lw=1, ls=":")
    _n = d_plot["gene"].nunique()
    ax.set_title(f"per held-out gene Spearman r (within batch)\n"
                 + (f"detection >= {min_detection_rate:.0%}, n={_n} genes"
                    if min_detection_rate is not None else f"all n={_n} genes"), fontsize=10)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=90, labelsize=8)

    ax2 = axes[1]
    wide = d_plot.pivot_table(index="gene", columns="Predictor", values="r")
    if reference in wide:
        others = [c for c in order if c != reference and c in wide]
        for c in others:
            ax2.scatter(wide[reference], wide[c], s=6, alpha=0.45, label=c)
        lim = np.nanpercentile(wide[[c for c in order if c in wide]].to_numpy(), [1, 99])
        ax2.plot(lim, lim, color="0.4", lw=1, ls="--")
        ax2.set_xlabel(f"{reference} r  (prior-only baseline)")
        ax2.set_ylabel("predictor r")
        ax2.legend(fontsize=7, frameon=False)
    ax2.set_title("paired per gene — above the diagonal beats the prior", fontsize=10)

    if has_det:
        ax3 = axes[2]
        for c in order:
            xs, ys = [], []
            for t in sensitivity_thresholds:
                sub = detail[(detail["detection"] >= t) & (detail["Predictor"] == c)]["r"]
                if sub.notna().sum():
                    xs.append(t); ys.append(float(sub.median()))
            ax3.plot(xs, ys, marker="o", ms=3, lw=1.2, label=c)
        ax3.axhline(0, color="0.6", lw=1, ls=":")
        if min_detection_rate is not None:
            ax3.axvline(min_detection_rate, color="0.3", lw=1, ls="--")
        ax3.set_xlabel("min detection rate (fraction of scored cells)")
        ax3.set_ylabel("median r")
        ax3.set_title("the ceiling only exists on detected genes\n"
                      "(dashed = pre-registered primary cut)", fontsize=10)
        ax3.legend(fontsize=7, frameon=False)

    fig.suptitle("Modality 9 — zero-shot recovery of genes withheld from training",
                 y=1.03, fontsize=11)
    fig.tight_layout()
    _rasterize(*axes)
    _save(fig, out_path, svg_path)
    plt.show()
    plt.close(fig)
