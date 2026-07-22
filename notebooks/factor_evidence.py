"""Evidence bundles for the evidence-grounded factor-scoring agent.

Given a factor's top genes and the cell population it was learned on, assemble
the *quantitative evidence* an LLM judge should verify against instead of
free-associating from gene names (cf. GeneAgent, 2024; Ideker et al., Nat.
Methods 2024). Three orthogonal views:

1. In-population co-expression — do the top genes actually co-vary in *these*
   cells? Module-eigengene variance explained (PC1 of the top-gene submatrix)
   + mean pairwise Spearman (rank-based, dropout-robust). A random gene list
   has ~0 mean correlation and low eigengene VE.
2. Curated enrichment — top gene sets by fold-enrichment / hypergeometric p over
   the supplied MSigDB libraries (mirrors ``benchmark_modalities._hg_rows``).
3. Semantic neighborhood — tightness of the top genes in gene-embedding space
   (GenePT/Geneformer) + each gene's nearest neighbors.

These are *inputs to the agent* (``llm_scorers.EvidenceGroundedScorer``), not a
standalone score. Pure numpy/scipy; no scanpy dependency.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.stats import hypergeom, spearmanr

try:
    from statsmodels.stats.multitest import multipletests
except Exception:  # pragma: no cover - statsmodels optional
    multipletests = None


# --------------------------------------------------------------------------- #
# 1. In-population co-expression
# --------------------------------------------------------------------------- #
def _to_dense(x):
    return np.asarray(x.todense()) if sparse.issparse(x) else np.asarray(x)


def _looks_like_counts(x) -> bool:
    """Heuristic: nonneg integers with a wide range => raw counts (need log1p)."""
    if x.size == 0:
        return False
    sample = x[: min(len(x), 2000)]
    return bool(x.min() >= 0 and x.max() > 30 and np.allclose(sample, np.round(sample)))


def coexpression_coherence(genes, adata, *, symbol_col="feature_name", layer=None,
                           pop_mask=None, max_genes=40):
    """Module-eigengene VE + mean pairwise Spearman of ``genes`` within a population.

    ``genes`` are HGNC symbols; they are located in ``adata`` via ``symbol_col``
    (falling back to ``var_names``). ``pop_mask`` (bool over cells) restricts to
    the population; ``layer`` picks the expression matrix (raw counts are
    log1p-ed automatically). Returns a dict with ``eigengene_ve`` (fraction of
    variance on PC1), ``mean_spearman`` (signed, off-diagonal), ``frac_strong``
    (|r|>0.3 pairs), ``n_found``, ``n_requested``.
    """
    genes = list(dict.fromkeys(genes))  # dedupe, keep order
    out = dict(n_requested=len(genes), n_found=0, eigengene_ve=float("nan"),
               mean_spearman=float("nan"), frac_strong=float("nan"))

    if symbol_col in adata.var.columns:
        sym = np.asarray(adata.var[symbol_col].astype(str))
    else:
        sym = np.asarray(adata.var_names.astype(str))
    pos = {s: i for i, s in enumerate(sym)}  # first occurrence wins
    cols = [pos[g] for g in genes if g in pos][:max_genes]
    out["n_found"] = len(cols)
    if len(cols) < 3:
        return out

    X = adata.layers[layer] if layer else adata.X
    if pop_mask is not None:
        X = X[pop_mask]
    X = _to_dense(X[:, cols]).astype(np.float64)
    if _looks_like_counts(X):
        X = np.log1p(X)

    # drop zero-variance genes (constant within the population)
    v = X.var(axis=0)
    X = X[:, v > 0]
    if X.shape[1] < 3:
        return out

    # module eigengene: PC1 variance-explained on standardized genes
    Xz = (X - X.mean(0)) / X.std(0)
    s = np.linalg.svd(Xz, compute_uv=False)
    out["eigengene_ve"] = float((s[0] ** 2) / (s ** 2).sum())

    # mean pairwise Spearman (rank-based; invariant to log1p / normalization)
    rho = spearmanr(X).correlation
    rho = np.atleast_2d(rho)
    off = rho[~np.eye(rho.shape[0], dtype=bool)]
    off = off[~np.isnan(off)]
    if off.size:
        out["mean_spearman"] = float(off.mean())
        out["frac_strong"] = float((np.abs(off) > 0.3).mean())
    return out


# --------------------------------------------------------------------------- #
# 2. Curated-library enrichment
# --------------------------------------------------------------------------- #
def _hg_rows(p_genes, library, universe):
    """ER + one-sided hypergeometric p per gene set (mirrors benchmark_modalities._hg_rows)."""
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
        if overlap == 0:
            continue
        er = (overlap / n_c) / (n_f / G)
        pval = float(hypergeom.sf(overlap - 1, G, n_c, n_f))
        out.append(dict(gene_set=s_name, overlap=overlap, set_size=n_c,
                        ER=er, pvalue=pval))
    return out


def top_enriched_sets(genes, libraries, universe, *, top_n=3, q_thresh=0.05):
    """Top ``top_n`` enriched sets across all libraries (BH-corrected per library).

    ``genes`` and ``universe`` are symbol sets/lists. Returns a list of dicts
    sorted by q then descending ER: ``{library, gene_set, ER, qvalue, overlap,
    set_size, significant}``.
    """
    genes = set(genes)
    recs = []
    for lib_label, library in (libraries or {}).items():
        rows = _hg_rows(genes, library, set(universe))
        if not rows:
            continue
        pvals = [r["pvalue"] for r in rows]
        if multipletests is not None:
            _, qs, _, _ = multipletests(pvals, method="fdr_bh")
        else:
            qs = pvals
        for r, q in zip(rows, qs):
            recs.append(dict(library=lib_label, gene_set=r["gene_set"], ER=r["ER"],
                             qvalue=float(q), pvalue=r["pvalue"], overlap=r["overlap"],
                             set_size=r["set_size"], significant=bool(q < q_thresh)))
    recs.sort(key=lambda r: (r["qvalue"], -r["ER"]))
    return recs[:top_n]


def best_set_overlap(genes, libraries, universe):
    """Best single gene set for ``genes`` by overlap fraction (for verification).

    Returns ``{library, gene_set, overlap, set_size, overlap_frac, ER}`` or None.
    ``overlap_frac = |genes ∩ set| / |genes|`` — how much of the claimed program
    actually co-occurs in *some* curated set (GeneAgent-style grounding).
    """
    genes = set(genes)
    n = len(genes & set(universe)) or len(genes)
    best = None
    for lib_label, library in (libraries or {}).items():
        for rec in _hg_rows(genes, library, set(universe)):
            frac = rec["overlap"] / n if n else 0.0
            if best is None or frac > best["overlap_frac"]:
                best = dict(library=lib_label, gene_set=rec["gene_set"],
                            overlap=rec["overlap"], set_size=rec["set_size"],
                            overlap_frac=frac, ER=rec["ER"])
    return best


# --------------------------------------------------------------------------- #
# 3. Semantic-embedding neighborhood
# --------------------------------------------------------------------------- #
def semantic_neighborhood(genes, semantic_map, var_symbols, *, n_neighbors=5,
                          max_query=8):
    """Embedding tightness of ``genes`` + each query gene's nearest neighbors.

    ``semantic_map`` is (n_genes, d) row-aligned to ``var_symbols`` (symbols per
    row, e.g. from ``adata.var[symbol_col]``). Returns ``{centroid_cosine,
    n_found, neighbors: {gene: [symbols]}}``. ``centroid_cosine`` = mean cosine of
    the query embeddings to their (unit) centroid — high = compact program.
    """
    import numpy as _np
    S = _np.asarray(semantic_map, dtype=_np.float64)
    var_symbols = [str(s) for s in var_symbols]
    pos = {s: i for i, s in enumerate(var_symbols)}
    idx = [pos[g] for g in genes if g in pos]
    out = dict(centroid_cosine=float("nan"), n_found=len(idx), neighbors={})
    if len(idx) < 3:
        return out

    norms = _np.linalg.norm(S, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    U = S / norms  # unit rows

    sub = U[idx]
    centroid = sub.mean(0)
    cn = _np.linalg.norm(centroid)
    if cn > 0:
        out["centroid_cosine"] = float((sub @ (centroid / cn)).mean())

    # nearest neighbors (across all covered genes) for the first few query genes
    covered = norms.ravel() > 1e-8
    for gi, g in [(i, var_symbols[i]) for i in idx[:max_query]]:
        sims = U @ U[gi]
        sims[gi] = -_np.inf
        sims[~covered] = -_np.inf
        nn = _np.argpartition(-sims, n_neighbors)[:n_neighbors]
        nn = nn[_np.argsort(-sims[nn])]
        out["neighbors"][g] = [var_symbols[j] for j in nn if _np.isfinite(sims[j])]
    return out


# --------------------------------------------------------------------------- #
# Bundle
# --------------------------------------------------------------------------- #
def build_factor_evidence(genes, adata, *, symbol_col="feature_name", layer=None,
                          pop_mask=None, libraries=None, universe=None,
                          semantic_map=None, var_symbols=None,
                          n_top_enriched=3, n_semantic_neighbors=5):
    """Assemble the evidence bundle for one factor's top ``genes`` (symbols).

    Any evidence source whose inputs are missing is skipped (its key is absent).
    ``universe`` defaults to all symbols in ``adata.var[symbol_col]``.
    ``var_symbols`` (aligned to ``semantic_map`` rows) defaults to the same.
    """
    if symbol_col in adata.var.columns:
        all_syms = list(adata.var[symbol_col].astype(str))
    else:
        all_syms = list(adata.var_names.astype(str))
    if universe is None:
        universe = set(all_syms)
    if var_symbols is None:
        var_symbols = all_syms

    ev = {"n_genes": len(genes), "genes": list(genes)}
    ev["coexpression"] = coexpression_coherence(
        genes, adata, symbol_col=symbol_col, layer=layer, pop_mask=pop_mask)
    if libraries:
        ev["top_enriched"] = top_enriched_sets(
            genes, libraries, universe, top_n=n_top_enriched)
        ev["best_set_overlap"] = best_set_overlap(genes, libraries, universe)
    if semantic_map is not None:
        ev["semantic"] = semantic_neighborhood(
            genes, semantic_map, var_symbols, n_neighbors=n_semantic_neighbors)
    return ev


def format_evidence(ev) -> str:
    """Render an evidence bundle as compact text for the LLM prompt."""
    lines = []
    ce = ev.get("coexpression", {})
    if ce.get("n_found", 0) >= 3:
        lines.append(
            f"  co-expression (in this population, {ce['n_found']}/{ce['n_requested']} genes found): "
            f"eigengene_VE={ce['eigengene_ve']:.2f}, mean_Spearman={ce['mean_spearman']:+.2f}, "
            f"frac|r|>0.3={ce['frac_strong']:.2f}"
        )
    else:
        lines.append("  co-expression: too few genes found in this dataset to assess")
    te = ev.get("top_enriched")
    if te:
        for r in te:
            sig = "sig" if r["significant"] else "ns"
            lines.append(
                f"  enriched[{r['library']}]: {r['gene_set']} "
                f"(ER={r['ER']:.1f}, q={r['qvalue']:.1e}, overlap {r['overlap']}/{r['set_size']}, {sig})"
            )
    elif "top_enriched" in ev:
        lines.append("  enriched: no gene set overlaps the top genes")
    sm = ev.get("semantic")
    if sm and sm.get("n_found", 0) >= 3:
        lines.append(f"  embedding compactness (centroid cosine): {sm['centroid_cosine']:.2f}")
        nbr = "; ".join(f"{g}->[{', '.join(n[:4])}]" for g, n in list(sm["neighbors"].items())[:5])
        if nbr:
            lines.append(f"  embedding neighbors: {nbr}")
    return "\n".join(lines)
