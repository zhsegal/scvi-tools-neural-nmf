"""scGen-style perturbation-prediction utilities for the scvi-family models.

Latent vector arithmetic (Lotfollahi/Wolf/Theis, Nat. Methods 2019):
    delta   = mean(z | stimulated) - mean(z | control)
    predict = decode(z_control + delta)

The one per-model subtlety is decoding an arbitrary latent ``z`` through the
fork's ``generative()``. scvi-tools has no public "decode this z" call, so we
hit ``model.module.generative`` directly. Verified signature (VAE.generative):
    generative(z, library, batch_index, cont_covs=None, cat_covs=None,
               size_factor=None, y=None, transform_batch=None) -> {"px": NB, ...}
``px.scale`` is the library-free normalized fraction (softmax over the model's
input genes) -- the space we compare in; ``px.mean`` is library-scaled counts.
"""

from __future__ import annotations

import numpy as np
import torch


def _as_dense(x):
    """Return a dense 2-D float array from an array / sparse matrix."""
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, dtype=np.float64)


@torch.no_grad()
def encode(model, adata=None, give_mean: bool = True):
    """Posterior-mean latent (N, L) for the model's registered cells, in the space ``generative()``
    takes. A SemanticSCVI with softplus activities (the additive decoder) reports
    softplus(E[z]) by default, and decoding that would apply softplus twice, so raw z is requested
    and every shift is done in z. Other models do not take the keyword."""
    kw = {"activity": False} if getattr(model.module, "activity", None) == "softplus" else {}
    return model.get_latent_representation(adata, give_mean=give_mean, **kw)


def _generative_px(model, z, library_log, batch_index=None, y=None):
    """Run the fitted ``generative()`` at latent ``z`` and return the ``px``
    distribution (NB) plus the torch device. Shared by ``decode`` and
    ``sample_lognorm`` so both hit the identical, verified call signature.
    """
    m = model.module
    dev = next(m.parameters()).device

    z = torch.as_tensor(np.asarray(z), dtype=torch.float32, device=dev)
    lib = torch.as_tensor(np.asarray(library_log), dtype=torch.float32, device=dev).reshape(-1, 1)

    n = z.shape[0]
    if batch_index is None:
        bi = torch.zeros((n, 1), dtype=torch.long, device=dev)
    else:
        bi = torch.as_tensor(np.asarray(batch_index), dtype=torch.long, device=dev).reshape(-1, 1)

    kw = {}
    if y is not None:
        kw["y"] = torch.as_tensor(np.asarray(y), dtype=torch.long, device=dev).reshape(-1, 1)

    return m.generative(z=z, library=lib, batch_index=bi, **kw)["px"], dev


@torch.no_grad()
def decode(model, z, library_log, batch_index=None, y=None, space: str = "scale"):
    """Decode an arbitrary latent ``z`` through the fitted generative model.

    Parameters
    ----------
    z
        (N, L) latent array/tensor.
    library_log
        (N,) or (N, 1) log-library (natural log of per-cell total counts). Sets
        the scale of ``px.mean``; irrelevant to ``px.scale``.
    batch_index
        (N,) or (N, 1) integer batch codes; ``None`` -> zeros. Required
        positionally by ``generative`` even when the model was trained without a
        batch key (then the zeros column is inert).
    y
        (N,) or (N, 1) integer label codes (cell_type). Only used when
        ``dispersion == 'gene-label'``; harmless otherwise.
    space
        ``"scale"`` -> library-free normalized fraction (``px.scale``); ``"mean"``
        -> library-scaled counts (``px.mean``). NB: ``px.scale`` is the NB *rate*
        ``E[fraction]``; ``log1p(scale)`` is a *log-of-mean* quantity and is NOT
        the right estimator of ``mean_cells(log1p(counts))`` -- use
        ``sample_lognorm`` for scGen-comparable mean-expression eval.

    Returns
    -------
    (N, G) numpy array.
    """
    px, _ = _generative_px(model, z, library_log, batch_index, y)
    out = px.scale if space == "scale" else px.mean
    return out.detach().cpu().numpy()


@torch.no_grad()
def sample_lognorm(model, z, library_log, batch_index=None, y=None,
                   n_samples: int = 20, target_sum: float = 1e4, seed: int = 0):
    """Posterior-predictive log-norm expression at latent ``z`` (scGen metric).

    Draws counts from the fitted NB (``px.sample``) and pushes them through the
    *identical* pipeline the real target uses (``normalize_total(target_sum)`` +
    ``log1p``), averaged over draws. Because sampling reintroduces the count
    noise + dropout, ``mean_cells`` of this quantity is an unbiased estimate of
    ``mean_cells(log1p(observed_fraction * target_sum))`` -- the same mean-of-log
    quantity scGen's Gaussian decoder estimates directly. This removes the
    Jensen bias in ``log1p(px.scale)`` (log-of-mean), which systematically
    inflates low-expression genes.

    Returns
    -------
    (N, G) numpy array of per-cell log-norm expression (mean over ``n_samples``).
    """
    px, dev = _generative_px(model, z, library_log, batch_index, y)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    acc = None
    for _ in range(int(n_samples)):
        counts = px.sample().to(torch.float32)          # (N, G) raw counts
        row = counts.sum(1, keepdim=True)
        row = torch.where(row == 0, torch.ones_like(row), row)
        ln = torch.log1p(counts / row * target_sum)     # normalize_total + log1p
        acc = ln if acc is None else acc + ln
    return (acc / float(n_samples)).detach().cpu().numpy()


def _condition_masks(obs, cond_key, ctrl, stim):
    is_ctrl = (obs[cond_key] == ctrl).to_numpy()
    is_stim = (obs[cond_key] == stim).to_numpy()
    return is_ctrl, is_stim


def _balance_index(labels, rng):
    """Upsample each label group to the largest group's size (scGen ``balancer``).

    Returns positional indices into ``labels`` so that every unique label is
    represented ``max_group_size`` times, sampled with replacement.
    """
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    n_max = max(int((labels == u).sum()) for u in uniq)
    parts = [rng.choice(np.where(labels == u)[0], size=n_max, replace=True) for u in uniq]
    return np.concatenate(parts)


def compute_delta(model, adata, cond_key="condition", ctrl="control", stim="stimulated",
                  z=None, ct_key="cell_type", balance=False, exclude=None, seed=0):
    """delta = mean(z | stim) - mean(z | ctrl).

    Parameters
    ----------
    balance
        If True, equalize cell-type composition within each condition before
        averaging (scGen ``balancer``) so the shift is not dominated by abundant
        cell types (monocytes/CD4). Composition is balanced independently per
        condition; the two balanced pools then define the mean shift.
    exclude
        Optional boolean mask (len N) of cells to drop before computing delta.
        Used to keep the held-out target's stimulated cells out of the shift so
        the prediction stays genuinely out-of-sample (no leak).
    """
    if z is None:
        z = encode(model, adata)
    is_ctrl, is_stim = _condition_masks(adata.obs, cond_key, ctrl, stim)
    if exclude is not None:
        keep = ~np.asarray(exclude)
        is_ctrl = is_ctrl & keep
        is_stim = is_stim & keep
    if not balance:
        return z[is_stim].mean(0) - z[is_ctrl].mean(0), z
    rng = np.random.default_rng(seed)
    ct = adata.obs[ct_key].to_numpy()
    ci, si = np.where(is_ctrl)[0], np.where(is_stim)[0]
    ci = ci[_balance_index(ct[ci], rng)]
    si = si[_balance_index(ct[si], rng)]
    return z[si].mean(0) - z[ci].mean(0), z


def predict_perturbation(model, adata, held_out=None, cond_key="condition", ctrl="control",
                         stim="stimulated", ct_key="cell_type", batch_codes=None,
                         label_codes=None, counts_layer="counts", balance=False, seed=0,
                         n_samples=20, target_sum=1e4, held_mask=None):
    """scGen latent arithmetic for one held-out group.

    The held-out group is either a cell type (``held_out``, back-compat) or an
    arbitrary boolean ``held_mask`` over all cells (donor / celltype / donor x
    celltype -- see the v2 regime loop). Exactly one of the two must be given.
    The delta is always estimated with the held-out group's *stimulated* cells
    excluded, so the prediction stays out-of-sample.

    ``balance`` toggles scGen-style composition balancing of the delta.

    Prediction is posterior-predictive (``sample_lognorm``): decoded counts are
    sampled from the NB and processed through the same ``normalize_total`` +
    ``log1p`` pipeline as the real target, so the returned array is directly on
    scGen's mean-of-log metric (no Jensen inflation from ``log1p(px.scale)``).

    Returns
    -------
    pred_log    : (n_ctrl_heldout, G) predicted-stim in log-norm space (mean over
                  ``n_samples`` posterior draws).
    delta       : (L,) latent shift.
    tgt         : (N,) boolean mask of the held-out control cells that were shifted.
    z_ctrl_mean : (L,) mean latent of the held-out control cells (no shift).
    z_pred_mean : (L,) mean latent of the *predicted* held-out stim (``z[tgt]+delta``).
    """
    if (held_out is None) == (held_mask is None):
        raise ValueError("pass exactly one of held_out= or held_mask=")
    if held_mask is None:
        held_group = (adata.obs[ct_key] == held_out).to_numpy()
    else:
        held_group = np.asarray(held_mask, dtype=bool)

    is_ctrl, is_stim = _condition_masks(adata.obs, cond_key, ctrl, stim)
    exclude = held_group & is_stim  # never let the held-out target's stim leak into delta
    delta, z = compute_delta(model, adata, cond_key, ctrl, stim, ct_key=ct_key,
                             balance=balance, exclude=exclude, seed=seed)
    tgt = held_group & is_ctrl

    counts = adata.layers[counts_layer][tgt]
    lib = np.asarray(_as_dense(counts).sum(1)).reshape(-1)
    lib_log = np.log(lib + 1e-8)

    bi = None if batch_codes is None else np.asarray(batch_codes)[tgt]
    y = None if label_codes is None else np.asarray(label_codes)[tgt]
    z_shift = z[tgt] + delta
    pred_log = sample_lognorm(model, z_shift, lib_log, batch_index=bi, y=y,
                              n_samples=n_samples, target_sum=target_sum, seed=seed)
    return pred_log, delta, tgt, z[tgt].mean(0), z_shift.mean(0)


# ---------------------------------------------------------------------------
# Comparison space + metrics
# ---------------------------------------------------------------------------


def to_scale_space(counts, target_sum: float = 1e4):
    """Real counts -> the same space as decoded ``px.scale``.

    ``px.scale`` is a softmax over the model's input (HVG) genes, i.e. a per-cell
    fraction summing to 1 across those genes. Renormalize real HVG counts the
    same way, then ``* target_sum`` and ``log1p`` -- identical to what we apply
    to the decoded fractions -- so R^2 is not skewed by a normalization mismatch.
    """
    x = _as_dense(counts)
    row = x.sum(1, keepdims=True)
    row[row == 0] = 1.0
    frac = x / row
    return np.log1p(frac * target_sum)


def scale_to_logspace(pred_scale, target_sum: float = 1e4):
    """Decoded ``px.scale`` fractions -> the same log1p space as ``to_scale_space``."""
    return np.log1p(np.asarray(pred_scale, dtype=np.float64) * target_sum)


def r2_mean(pred, real, genes_idx=None):
    """R^2 of mean expression (pred vs real) = pearson^2 over genes.

    ``pred``/``real`` are (cells, genes); compared on per-gene means. ``genes_idx``
    restricts to a gene subset (e.g. top-DEG indices).
    """
    from scipy.stats import pearsonr

    p = np.asarray(pred, dtype=np.float64).mean(0)
    r = np.asarray(real, dtype=np.float64).mean(0)
    if genes_idx is not None:
        p, r = p[genes_idx], r[genes_idx]
    return float(pearsonr(p, r)[0] ** 2)


def r2_control_baseline(ctrl_log, real_stim_log, genes_idx=None):
    """Do-nothing baseline R^2: predict stim := mean(real control).

    Any model whose R^2 falls below this is *hurting* — its latent arithmetic
    distorts the profile more than simply leaving the control cells untouched.
    This is the honest floor that contextualizes absolute R^2 values.
    """
    return r2_mean(ctrl_log, real_stim_log, genes_idx)


def _pearson2(a, b):
    from scipy.stats import pearsonr

    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(pearsonr(a, b)[0] ** 2)


def r2_latent(z_pred_mean, z_real_mean):
    """R^2 of the mean latent state = pearson^2 over the L latent dimensions.

    ``z_pred_mean`` = mean over held-out control cells of (z_ctrl + delta);
    ``z_real_mean`` = mean latent of the real held-out *stimulated* cells. Tests
    whether the predicted latent centroid lands on the real perturbed centroid.
    """
    return _pearson2(z_pred_mean, z_real_mean)


def lfc(stim_log, ctrl_log):
    """Per-gene log-fold-change = mean_cells(stim_log) - mean_cells(ctrl_log).

    ``*_log`` are (cells, genes) in the shared log-norm space (``to_scale_space``
    / ``sample_lognorm``). Difference of two mean-of-log profiles = log ratio of
    normalized geometric means -- the perturbation signature, baseline removed.
    """
    return (np.asarray(stim_log, dtype=np.float64).mean(0)
            - np.asarray(ctrl_log, dtype=np.float64).mean(0))


def r2_lfc(pred_stim_log, held_ctrl_log, real_stim_log, genes_idx=None):
    """R^2 of the per-gene log-fold-change (predicted vs real).

    predicted LFC = mean(pred_stim) - mean(held_ctrl);
    real LFC      = mean(real_stim) - mean(held_ctrl).
    Both LFCs share the *same* held-out control baseline, so this isolates how
    well the model transfers the perturbation *direction/magnitude* -- unlike
    absolute mean-expression R^2, it cannot be won by the shared baseline alone.
    ``genes_idx`` restricts to a subset (e.g. top-100 DEG indices).
    """
    p = lfc(pred_stim_log, held_ctrl_log)
    r = lfc(real_stim_log, held_ctrl_log)
    if genes_idx is not None:
        p, r = p[genes_idx], r[genes_idx]
    return _pearson2(p, r)


def reconstruction_gate(model, adata, real_logspace, batch_codes=None, label_codes=None,
                        counts_layer="counts", thresh: float = 0.9, n_samples=20,
                        target_sum: float = 1e4, seed: int = 0):
    """MANDATORY sanity gate: encode real cells, decode with NO delta, correlate
    mean expression against the real cells in the same log space.

    Reconstruction uses posterior-predictive sampling (``sample_lognorm``) so it
    lands on the identical mean-of-log space as ``real_logspace``
    (``to_scale_space``) -- the deterministic ``log1p(px.scale)`` path used to
    cap this correlation at ~0.89 purely from the Jensen bias.

    Returns the correlation; asserts it exceeds ``thresh``. A failure means the
    ``generative()`` call is mis-wired (batch/library) -- fix that, not the figures.
    """
    z = encode(model, adata)
    counts = _as_dense(adata.layers[counts_layer])
    lib_log = np.log(counts.sum(1) + 1e-8)
    rec_log = sample_lognorm(model, z, lib_log, batch_index=batch_codes, y=label_codes,
                             n_samples=n_samples, target_sum=target_sum, seed=seed)
    r = float(np.corrcoef(rec_log.mean(0), np.asarray(real_logspace).mean(0))[0, 1])
    assert r > thresh, f"decode() path wrong (mean-expr corr={r:.3f} <= {thresh}); fix generative() call"
    return r


# ---------------------------------------------------------------------------
# scGen reg_mean_plot (hand-rolled; not in the fork)
# ---------------------------------------------------------------------------
#: Panel accents, taken from the shared figure system in `benchmark_modalities`
#: (MODEL_COLORS / _FALLBACK_COLOR) so these grids read as part of the same set.
#: The warm accent is the one colour in that ramp not bound to a model arm, which is
#: what a highlighted gene subset needs -- it must not read as "this is cNMF".
_C_ALL_GENES = "#9aa0a6"
_C_DEG = "#e76f51"
#: font sizes stay relative to the shared rcParams `font.size` rather than absolute,
#: so `benchmark_modalities.apply_style()` governs the scale here too.
_FS_ANNOT = "small"
_FS_STAT = "small"



def reg_mean_plot(ax, pred_log, real_log, gene_names, deg_idx=None, top_label=10,
                  title=None):
    """scGen-style mean-expression regression scatter on a given Axes.

    Scatters mean(pred) vs mean(real) over all genes, overlays the DEG subset,
    annotates R^2(all) and R^2(top-DEG), labels the top up-DEGs, draws y=x.
    Returns (r2_all, r2_deg).
    """
    p = np.asarray(pred_log, dtype=np.float64).mean(0)
    r = np.asarray(real_log, dtype=np.float64).mean(0)
    r2_all = r2_mean(pred_log, real_log)
    r2_deg = r2_mean(pred_log, real_log, deg_idx) if deg_idx is not None else np.nan

    ax.scatter(r, p, s=6, alpha=0.4, color=_C_ALL_GENES, label="all genes", rasterized=True)
    if deg_idx is not None:
        ax.scatter(r[deg_idx], p[deg_idx], s=14, alpha=0.8, color=_C_DEG, label="top-100 DEG")
        # label the top up-DEGs (highest real mean among DEGs)
        order = np.asarray(deg_idx)[np.argsort(r[deg_idx])[::-1][:top_label]]
        for gi in order:
            ax.annotate(str(gene_names[gi]), (r[gi], p[gi]), fontsize=_FS_ANNOT, alpha=0.8)

    lo = float(min(r.min(), p.min()))
    hi = float(max(r.max(), p.max()))
    ax.plot([lo, hi], [lo, hi], ls="--", lw=0.8, color="black", alpha=0.6)
    txt = f"$R^2_{{all}}$={r2_all:.3f}"
    if deg_idx is not None:
        txt += f"\n$R^2_{{top100}}$={r2_deg:.3f}"
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, va="top", fontsize=_FS_STAT)
    ax.set_xlabel("real stimulated (mean, log)")
    ax.set_ylabel("predicted stimulated (mean, log)")
    if title:
        ax.set_title(title)
    ax.legend(loc="lower right", frameon=False)
    return r2_all, r2_deg


def reg_lfc_plot(ax, pred_stim_log, held_ctrl_log, real_stim_log, gene_names,
                 deg_idx=None, top_label=10, title=None):
    """LFC regression scatter: predicted vs real per-gene log-fold-change.

    The v2 analogue of ``reg_mean_plot`` -- scatters predicted LFC vs real LFC
    (baseline removed), overlays the DEG subset, annotates R^2(LFC all) and
    R^2(LFC top-DEG), labels the strongest up-DEGs, draws y=x. Returns
    (r2_lfc_all, r2_lfc_deg).
    """
    r = lfc(real_stim_log, held_ctrl_log)
    p = lfc(pred_stim_log, held_ctrl_log)
    r2_all = _pearson2(p, r)
    r2_deg = _pearson2(p[deg_idx], r[deg_idx]) if deg_idx is not None else np.nan

    ax.scatter(r, p, s=6, alpha=0.4, color=_C_ALL_GENES, label="all genes", rasterized=True)
    if deg_idx is not None:
        ax.scatter(r[deg_idx], p[deg_idx], s=14, alpha=0.8, color=_C_DEG, label="top-100 DEG")
        order = np.asarray(deg_idx)[np.argsort(r[deg_idx])[::-1][:top_label]]
        for gi in order:
            ax.annotate(str(gene_names[gi]), (r[gi], p[gi]), fontsize=_FS_ANNOT, alpha=0.8)

    lo = float(min(r.min(), p.min()))
    hi = float(max(r.max(), p.max()))
    ax.plot([lo, hi], [lo, hi], ls="--", lw=0.8, color="black", alpha=0.6)
    ax.axhline(0, lw=0.5, color="black", alpha=0.3)
    ax.axvline(0, lw=0.5, color="black", alpha=0.3)
    txt = f"$R^2_{{LFC,all}}$={r2_all:.3f}"
    if deg_idx is not None:
        txt += f"\n$R^2_{{LFC,top100}}$={r2_deg:.3f}"
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, va="top", fontsize=_FS_STAT)
    ax.set_xlabel("real LFC (stim - ctrl, log)")
    ax.set_ylabel("predicted LFC (stim - ctrl, log)")
    if title:
        ax.set_title(title)
    ax.legend(loc="lower right", frameon=False)
    return r2_all, r2_deg


# ---------------------------------------------------------------------------
# Latent-space UMAP (CPA disentangled-latent panel)
# ---------------------------------------------------------------------------


def latent_umap(ax, z, labels, *, bg_labels=(), emphasize=(), palette=None,
                seed=0, title=None, s_bg=4, s_fg=16, legend=True, n_neighbors=15):
    """UMAP of a frozen latent on a given Axes, colored by `labels`.

    Computes ``sc.pp.neighbors`` + ``sc.tl.umap`` (both seeded) on ``z`` (N, L) and
    scatters the 2-D embedding colored by the string array ``labels``.
    ``bg_labels`` categories are drawn first in grey (context, e.g. control /
    unrelated perturbations); ``emphasize`` categories are drawn last with a larger
    marker + black edge (e.g. predicted-double clouds). Returns the (N, 2) coords so
    a caller can overlay extra points in the *same* embedding by stacking them into
    ``z`` beforehand. Keeps UMAP compute inside the notebook — not the login node.
    """
    import matplotlib.pyplot as plt
    import scanpy as sc

    labels = np.asarray(labels).astype(str)
    ad = sc.AnnData(np.asarray(z, dtype=np.float32))
    sc.pp.neighbors(ad, use_rep="X", n_neighbors=n_neighbors, random_state=seed)
    sc.tl.umap(ad, random_state=seed)
    xy = ad.obsm["X_umap"]

    bg = set(map(str, bg_labels))
    emph = set(map(str, emphasize))
    fg_cats = [c for c in dict.fromkeys(labels) if c not in bg]
    cmap = plt.get_cmap("tab20" if len(fg_cats) > 10 else "tab10")
    palette = dict(palette or {})
    for i, c in enumerate(fg_cats):         # fill any categories the caller didn't color
        palette.setdefault(c, cmap(i % cmap.N))

    for c in bg:                            # context only — kept out of the legend
        m = labels == c
        if m.any():
            ax.scatter(xy[m, 0], xy[m, 1], s=s_bg, alpha=0.3, color="#c8ccd0",
                       linewidths=0, rasterized=True)
    for c in fg_cats:
        if c in emph:
            continue
        m = labels == c
        ax.scatter(xy[m, 0], xy[m, 1], s=s_bg + 2, alpha=0.6, color=palette[c],
                   linewidths=0, label=c if legend else None, rasterized=True)
    for c in fg_cats:                       # emphasized drawn on top
        if c not in emph:
            continue
        m = labels == c
        ax.scatter(xy[m, 0], xy[m, 1], s=s_fg, alpha=0.9, color=palette[c],
                   edgecolors="black", linewidths=0.3, label=c if legend else None)

    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    if title:
        ax.set_title(title)
    if legend:
        ax.legend(loc="best", frameon=False, markerscale=1.5)
    return xy
