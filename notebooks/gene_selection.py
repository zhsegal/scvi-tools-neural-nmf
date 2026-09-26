"""Gene-universe selection for the factor-model benchmark.

The Round A-E gene set (Geneformer ∩ GenePT vocabulary -> seurat_v3 top 2500) put 46 % of its
genes below 1 % detection on haniffa_cd8. A log-linear decoder loads such genes for free (a gene
with ~no counts costs no likelihood whatever its loading), the specificity ranking then surfaces
them, and the factor gets named after genes that do not move with its activity (AIRE, NANOS3,
RHOXF1 topped a "garbage" factor whose expressed genes were IL7R/ANXA1/LTB).

A flat detection floor is the wrong fix: G2M genes sit at 0.3 % overall (PLK1, CCNB2, AURKA)
because proliferating cells are 1.3 % of the population, yet are detected in 6-16 % of those cells.
The floor here is therefore *population-aware* and clustering-free (:func:`knn_codetection`). A gene
stays if the cells that detect it have neighbours that detect it too, which is true of a rare but
coherent state and false of scattered dropouts. A ranking method then picks ``n_top`` among the
survivors. :func:`population_detection` (per-cluster detection) is kept as a comparison: it loses G2M
whenever the clustering does not isolate the proliferating cells.

Used by ``00_gene_selection.ipynb``, which writes the candidate lists to
``data/<stem>_genes_<name>.txt``; ``bench_config.GENE_SELECTIONS`` names them and the benchmark
notebooks subset to the chosen list.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

__all__ = ["CANONICAL_PROGRAMS", "NUISANCE_CLASSES", "nuisance_mask", "derive_gene_list",
           "quick_clusters", "population_detection", "knn_codetection",
           "binomial_deviance",
           "select_genes", "gene_set_overlap", "gene_set_diagnostics"]

#: short, textbook marker lists for the programs a CD8 T factor model should be able to find. Used
#: only to check that a candidate gene set has not thrown them away -- never for selection.
CANONICAL_PROGRAMS = {
    "cytotoxic": ["GZMB", "PRF1", "GNLY", "NKG7", "GZMH", "FGFBP2", "CX3CR1", "GZMA", "KLRD1", "CST7"],
    "gzmk_memory": ["GZMK", "CD74", "CCL5", "DUSP2", "CD27", "CXCR3", "EOMES", "CCL4"],
    "naive": ["CCR7", "SELL", "LEF1", "TCF7", "BACH2", "LRRN3", "SATB1", "NOSIP"],
    "memory_il7r": ["IL7R", "ANXA1", "LTB", "KLF6", "CRIP1", "S100A11", "AHNAK", "ITGB1"],
    "exhaustion": ["PDCD1", "TOX", "HAVCR2", "LAG3", "TIGIT", "CTLA4", "ENTPD1", "CXCL13"],
    "trm": ["ITGAE", "CXCR6", "ZNF683", "ITGA1", "CD69", "RGS1"],
    "mait": ["SLC4A10", "KLRB1", "ZBTB16", "RORC", "CCR6", "IL23R", "DPP4", "ME1"],
    "g2m": ["MKI67", "TOP2A", "CCNB1", "CCNB2", "CDK1", "PLK1", "AURKA", "CENPF", "BUB1", "KIF11"],
    "s_phase": ["MCM2", "MCM4", "MCM5", "GINS2", "PCNA", "E2F1", "CDC6", "CLSPN"],
    "ifn_i": ["IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "OAS3", "ISG15", "IFI44L", "RSAD2", "IFI6"],
    "ap1_ieg": ["FOS", "FOSB", "JUN", "JUNB", "EGR1", "NR4A1", "ATF3", "IER2", "DUSP1"],
    "heat_shock": ["HSPA1A", "HSPA1B", "HSP90AA1", "DNAJB1", "HSPH1", "HSPA8", "HSPD1"],
}


#: gene classes removed from a model's universe when a GENE_SELECTIONS entry lists them in
#: ``exclude``. Ribosomal proteins form a "translation" factor in every model on haniffa_cd8 (51
#: RPL/RPS genes pass the co-detection floor), which is abundance, not a program. The ribosomal
#: pattern is anchored so it keeps kinases (RPS6KA1) and paralogs (RPL22L1, RPL39L).
#: Mitochondrial-ribosome genes (MRPL/MRPS) are OXPHOS biology and are not in any class.
NUISANCE_CLASSES = {
    "ribosomal": r"^(RP[SL]\d+[AXY]?\d*|RPLP[0-2]|RPSA)$",
    "mito": r"^MT-",
    "hemoglobin": r"^HB(A1|A2|B|D|E1|G1|G2|M|Q1|Z)$",
    "lncrna": r"^(MALAT1|NEAT1)$",
}


def nuisance_mask(symbols, classes):
    """Boolean mask (True = drop) over gene ``symbols`` for the listed :data:`NUISANCE_CLASSES`."""
    import re

    rx = re.compile("|".join(f"(?:{NUISANCE_CLASSES[c]})" for c in classes))
    return np.array([bool(rx.match(str(s))) for s in symbols])


def derive_gene_list(base_ids, symbol_of, exclude):
    """``base_ids`` minus the genes whose symbol falls in the ``exclude`` classes (order kept).

    Returns ``(kept_ids, dropped)`` where ``dropped`` maps class -> symbols removed.
    """
    import re

    base_ids = list(base_ids)
    syms = [symbol_of.get(g, g) for g in base_ids]
    drop = nuisance_mask(syms, exclude)
    dropped = {c: [s for s in syms if re.match(NUISANCE_CLASSES[c], s)] for c in exclude}
    return [g for g, d in zip(base_ids, drop) if not d], dropped


def _counts(adata, layer=None):
    X = adata.layers[layer] if layer is not None else adata.X
    return X.tocsr() if sp.issparse(X) else sp.csr_matrix(X)


def _lognorm(X, target_sum=1e4):
    """log1p(library-normalized counts) of a CSR matrix, float32, CSR."""
    X = sp.csr_matrix(X, dtype=np.float32, copy=True)
    lib = np.asarray(X.sum(axis=1)).ravel()
    lib[lib == 0] = 1.0
    X = sp.diags((target_sum / lib).astype(np.float32)) @ X
    X.data = np.log1p(X.data)
    return X.tocsr()


def quick_clusters(adata, *, layer=None, n_cells=30000, n_pcs=30, resolution=1.0, seed=0):
    """Leiden clusters on a log-normalized PCA of a cell subsample.

    Returns ``(obs_names, labels)`` for the subsampled cells. Fine clusters are the point: a rare
    state (proliferating cells, 1.3 % on haniffa_cd8) must get its own group, or its markers look
    unexpressed to :func:`population_detection`.
    """
    import scanpy as sc

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(adata.n_obs, min(n_cells, adata.n_obs), replace=False))
    ad = sc.AnnData(X=_lognorm(_counts(adata, layer)[idx]))
    sc.pp.pca(ad, n_comps=n_pcs, random_state=seed)
    sc.pp.neighbors(ad, random_state=seed)
    sc.tl.leiden(ad, resolution=resolution, random_state=seed, flavor="igraph",
                 n_iterations=2, directed=False)
    return adata.obs_names[idx], ad.obs["leiden"].to_numpy()


def population_detection(adata, groups, *, cells=None, layer=None, min_group_size=50):
    """Per-gene detection rate within each group, plus ``max`` over groups and ``overall``.

    ``groups`` labels the cells in ``cells`` (``adata.obs_names`` if None). Groups smaller than
    ``min_group_size`` are dropped from the ``max`` so a handful of doublets cannot rescue a gene.
    """
    X = _counts(adata, layer)
    if cells is not None:
        X = X[adata.obs_names.get_indexer(cells)]
    B = (X > 0).astype(np.float32)
    lab = pd.Categorical(np.asarray(groups))
    G = sp.csr_matrix((np.ones(len(lab), np.float32), (lab.codes, np.arange(len(lab)))),
                      shape=(len(lab.categories), len(lab)))
    n = np.asarray(G.sum(axis=1)).ravel()
    ok = n >= min_group_size
    det = np.asarray((G @ B).todense())[ok] / n[ok, None]
    out = pd.DataFrame(det.T, index=adata.var_names,
                       columns=[str(c) for c in np.asarray(lab.categories)[ok]])
    out["max"] = det.max(axis=0)
    out["overall"] = np.asarray(B.mean(axis=0)).ravel()
    return out


def knn_codetection(adata, *, layer=None, n_cells=30000, n_pcs=30, n_neighbors=30, seed=0,
                    gene_chunk=256):
    """Resolution-free population-aware floor: neighbour co-detection per gene.

    ``codetect_g`` = among the cells that detect gene g, the mean fraction of their
    ``n_neighbors`` nearest cells (self excluded, PCA of log-normalized counts) that detect it too.

    A Leiden floor depends on whether the clustering happens to isolate a rare state: on a 5k-cell
    haniffa_cd8 subsample it did not isolate the 1.3 % proliferating cells, and PLK1 / AURKA fell
    below 5 % in every cluster. A kNN-smoothed detection quantile is resolution-free but granular
    (steps of 1 / (k + 1)), and scattered dropouts still reach 2 / 31 somewhere, so 29–36 % of
    hitchhiker genes passed a 5 % cut. Co-detection separates the two cases directly. Scattered
    dropouts of an unexpressed gene have neighbours at the gene's overall rate (AIRE ~0.4 %). A
    coherent rare state gives its markers a high rate among their own neighbours (PLK1 in
    proliferating cells), however few cells it holds.

    Returns a frame indexed by var_names with ``codetect``, ``overall`` and ``enrichment``
    (codetect / overall).
    """
    import scanpy as sc

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(adata.n_obs, min(n_cells, adata.n_obs), replace=False))
    X = _counts(adata, layer)[idx]
    ad = sc.AnnData(X=_lognorm(X))
    sc.pp.pca(ad, n_comps=n_pcs, random_state=seed)
    sc.pp.neighbors(ad, n_neighbors=n_neighbors, random_state=seed)
    A = (ad.obsp["distances"] > 0).astype(np.float32)
    A.setdiag(0)
    A.eliminate_zeros()
    A = sp.diags(1.0 / np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1)) @ A
    B = (X > 0).astype(np.float32).tocsc()
    n_det = np.asarray(B.sum(axis=0)).ravel()
    co = np.empty(B.shape[1])
    for lo in range(0, B.shape[1], gene_chunk):
        Bc = B[:, lo:lo + gene_chunk]
        co[lo:lo + gene_chunk] = np.asarray(Bc.multiply(A @ Bc).sum(axis=0)).ravel()
    overall = n_det / len(idx)
    with np.errstate(divide="ignore", invalid="ignore"):
        codetect = np.where(n_det > 0, co / n_det, 0.0)
        enrich = np.where(overall > 0, codetect / overall, 0.0)
    return pd.DataFrame({"codetect": codetect, "overall": overall, "enrichment": enrich},
                        index=adata.var_names)


def binomial_deviance(adata, *, layer=None, chunk=20000):
    """Binomial deviance per gene against a constant-proportion null (Townes et al. 2019).

    ``D_j = 2 Σ_i [y log(y / n_i π_j) + (n_i - y) log((n_i - y) / n_i (1 - π_j))]`` with ``n_i`` the
    cell's total over ALL genes of ``adata`` and ``π_j`` the pooled proportion. Zeros contribute
    ``-n_i log(1 - π_j)``, so only the nonzeros are ever touched (chunked over cells).
    """
    X = _counts(adata, layer)
    n = np.asarray(X.sum(axis=1), dtype=np.float64).ravel()
    pi = np.asarray(X.sum(axis=0), dtype=np.float64).ravel() / n.sum()
    dev_nz = np.zeros(X.shape[1])
    n_nz = np.zeros(X.shape[1])
    for lo in range(0, X.shape[0], chunk):
        C = X[lo:lo + chunk].tocoo()
        y = C.data.astype(np.float64)
        ni, pj = n[lo + C.row], pi[C.col]
        rest = ni - y
        with np.errstate(divide="ignore", invalid="ignore"):
            t2 = np.where(rest > 0, rest * np.log(rest / (ni * (1.0 - pj))), 0.0)
        dev_nz += np.bincount(C.col, weights=y * np.log(y / (ni * pj)) + t2, minlength=X.shape[1])
        n_nz += np.bincount(C.col, weights=ni, minlength=X.shape[1])
    dev_zero = -(n.sum() - n_nz) * np.log1p(-pi)
    return pd.Series(2.0 * (dev_nz + dev_zero), index=adata.var_names, name="deviance")


def select_genes(adata, *, method, n_top=None, keep=None, batch_key=None, layer=None):
    """Pick ``n_top`` genes among ``keep`` by ``method``; returns var_names in ``adata`` order.

    ``method``: ``"all"`` (every gene in ``keep``), ``"seurat_v3"`` (counts-based, optionally
    ``batch_key``-aware), ``"deviance"`` (:func:`binomial_deviance`, library size over all genes of
    ``adata``), ``"pearson_residuals"`` (scanpy experimental, optionally ``batch_key``-aware).
    """
    import scanpy as sc

    keep = np.ones(adata.n_vars, bool) if keep is None else np.asarray(keep, bool)
    pool = adata.var_names[keep]
    if method == "all" or n_top is None or n_top >= len(pool):
        return pool
    obs = adata.obs[[batch_key]].copy() if batch_key else None
    if method == "seurat_v3":
        ad = sc.AnnData(X=_counts(adata, layer)[:, keep], obs=obs, var=pd.DataFrame(index=pool))
        sc.pp.highly_variable_genes(ad, n_top_genes=n_top, flavor="seurat_v3",
                                    batch_key=batch_key, subset=False)
        chosen = pool[ad.var["highly_variable"].to_numpy()]
    elif method == "pearson_residuals":
        ad = sc.AnnData(X=_counts(adata, layer)[:, keep].astype(np.float32), obs=obs,
                        var=pd.DataFrame(index=pool))
        sc.experimental.pp.highly_variable_genes(ad, flavor="pearson_residuals", n_top_genes=n_top,
                                                 batch_key=batch_key, subset=False)
        chosen = pool[ad.var["highly_variable"].to_numpy()]
    elif method == "deviance":
        chosen = binomial_deviance(adata, layer=layer)[keep].nlargest(n_top).index
    else:
        raise ValueError(f"unknown method {method!r}")
    return adata.var_names[adata.var_names.isin(chosen)]


def gene_set_overlap(gene_sets):
    """Pairwise Jaccard between named gene sets."""
    names = list(gene_sets)
    sets = {k: set(v) for k, v in gene_sets.items()}
    J = [[len(sets[a] & sets[b]) / max(len(sets[a] | sets[b]), 1) for b in names] for a in names]
    return pd.DataFrame(J, index=names, columns=names)


def _eta2_columns(E, codes, n_groups):
    """η² of every column of sparse ``E`` against integer group ``codes`` (vectorized)."""
    G = sp.csr_matrix((np.ones(len(codes), np.float32), (codes, np.arange(len(codes)))),
                      shape=(n_groups, len(codes)))
    cnt = np.asarray(G.sum(axis=1)).ravel()
    sums = np.asarray((G @ E).todense(), dtype=np.float64)
    grand = sums.sum(axis=0) / cnt.sum()
    ss_b = (sums ** 2 / np.maximum(cnt, 1)[:, None]).sum(axis=0) - cnt.sum() * grand ** 2
    ss_t = np.asarray(E.multiply(E).sum(axis=0), dtype=np.float64).ravel() - cnt.sum() * grand ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ss_t > 0, ss_b / ss_t, np.nan)


def _knn_same(X, labels, k, seed):
    """Mean fraction of each cell's k neighbours sharing its label, and that over the random rate."""
    from sklearn.neighbors import NearestNeighbors

    lab = pd.Categorical(np.asarray(labels))
    ok = lab.codes >= 0
    X, c = X[ok], lab.codes[ok]
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    same = float((c[nn] == c[:, None]).mean())
    p = np.bincount(c) / len(c)
    return same, same / float((p ** 2).sum())


def gene_set_diagnostics(adata, gene_sets, *, group_det, floor_col="codetect", floor_thr=0.03,
                         semantic_map=None, programs=CANONICAL_PROGRAMS, libraries=None,
                         symbol_col="feature_name", cell_type_key="cell_type", donor_key="donor_id",
                         site_key="Site", layer=None, n_cells=20000, n_pcs=30, k=15, seed=0):
    """One row per candidate gene set: what it keeps, and what signal it carries.

    Columns
    -------
    ``n_genes``; ``det_median`` / ``frac_det_lt1pct`` (overall detection); ``frac_below_floor``
    (``group_det[floor_col] < floor_thr``); ``prog_<name>`` (fraction of each canonical program's
    genes that are present in ``adata`` AND kept) and ``prog_mean``; ``lib_<name>`` (mean kept
    fraction over library sets with >= 5 genes in ``adata`` — relative to the pool, so it cannot
    compare pools); ``libabs_<name>`` (median fraction of each set's genes kept, against the whole
    set) and ``libge5_<name>`` (fraction of sets with >= 5 kept genes, i.e. testable by
    enrichment); ``eta2_<key>_median`` (per-gene η² of
    log-expression on cell type / donor / Site, cell subsample); ``knn_<key>_lift`` (PCA-kNN
    same-label rate over the random rate: high for cell type = biology, near 1 for Site = mixed);
    ``emb_knn_cos`` (mean cosine of each gene to its 10 nearest set members in the embedding — how
    dense a prior the structural decoder gets on this set).

    ``gene_sets`` maps name -> var_names; ``group_det`` is indexed by var_names and holds an
    ``overall`` column plus ``floor_col`` (:func:`knn_codetection` output, or
    :func:`population_detection` with ``floor_col="max"``); ``semantic_map`` is aligned to
    ``adata.var_names``.
    """
    import scanpy as sc

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(adata.n_obs, min(n_cells, adata.n_obs), replace=False))
    E = _lognorm(_counts(adata, layer)[idx])
    obs = adata.obs.iloc[idx]
    eta = {}
    for key in (cell_type_key, donor_key, site_key):
        if key and key in obs:
            lab = pd.Categorical(obs[key].astype(str))
            eta[key] = pd.Series(_eta2_columns(E, lab.codes, len(lab.categories)),
                                 index=adata.var_names)
    sym = (pd.Series(adata.var[symbol_col].astype(str).to_numpy(), index=adata.var_names)
           if symbol_col in adata.var else pd.Series(adata.var_names, index=adata.var_names))
    present = set(sym)
    S = None
    if semantic_map is not None:
        S = np.asarray(semantic_map, dtype=np.float32)
        S = S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12)

    rows = []
    for name, genes in gene_sets.items():
        genes = pd.Index(genes)
        pos = adata.var_names.get_indexer(genes)
        kept_sym = set(sym.iloc[pos])
        r = dict(set=name, n_genes=len(genes),
                 det_median=float(group_det["overall"].iloc[pos].median()),
                 frac_det_lt1pct=float((group_det["overall"].iloc[pos] < 0.01).mean()),
                 frac_below_floor=float((group_det[floor_col].iloc[pos] < floor_thr).mean()))
        fr = []
        for p, gl in programs.items():
            have = [g for g in gl if g in present]
            r[f"prog_{p}"] = len(set(have) & kept_sym) / len(have) if have else np.nan
            fr.append(r[f"prog_{p}"])
        r["prog_mean"] = float(np.nanmean(fr))
        for lib, sets in (libraries or {}).items():
            vals = [len(set(g) & kept_sym) / len(set(g) & present)
                    for g in sets.values() if len(set(g) & present) >= 5]
            r[f"lib_{lib}"] = float(np.mean(vals)) if vals else np.nan
            # absolute: against the whole set, so pools of different size compare honestly
            big = [set(g) for g in sets.values() if len(g) >= 10]
            r[f"libabs_{lib}"] = float(np.median([len(g & kept_sym) / len(g) for g in big]))
            r[f"libge5_{lib}"] = float(np.mean([len(g & kept_sym) >= 5 for g in big]))
        for key, e in eta.items():
            r[f"eta2_{key}_median"] = float(e.iloc[pos].median())
        ad = sc.AnnData(X=E[:, pos])
        sc.pp.scale(ad, max_value=10)
        sc.pp.pca(ad, n_comps=min(n_pcs, len(genes) - 1), random_state=seed)
        for key in (cell_type_key, donor_key, site_key):
            if key and key in obs:
                r[f"knn_{key}_same"], r[f"knn_{key}_lift"] = _knn_same(
                    ad.obsm["X_pca"], obs[key].astype(str), k, seed)
        if S is not None:
            Ss = S[pos]
            C = Ss @ Ss.T
            np.fill_diagonal(C, -np.inf)
            r["emb_knn_cos"] = float(np.sort(C, axis=1)[:, -10:].mean())
        rows.append(r)
    return pd.DataFrame(rows).set_index("set")
