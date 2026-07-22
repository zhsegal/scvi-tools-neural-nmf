"""Unified gene-embedding loaders for the SemanticSCVI embedding sweep.

Extends the two builders in ``benchmark_helpers`` (Geneformer, GenePT) with the
static per-gene sources from ``get_and_use_gene_embeddings.md`` — gene2vec, the
scGPT gene-token table, the scPRINT ESM2 parquet — plus ``pca`` / ``random`` /
``none`` controls, behind one dispatcher with the same contract as the existing
``get_or_build_*_map`` helpers::

    get_or_build_embedding_map(adata, source, cache_path, ...) -> torch.FloatTensor (n_genes, d)

Every map aligns 1:1 to ``adata.var`` (uppercase gene-symbol match unless a source
is keyed otherwise), zero-fills genes with no vector, prints coverage %, and caches
to ``cache_path`` via ``torch.save``.

Row standardization
-------------------
The SemanticSCVI *geometric* loss L2-normalizes semantic-map rows **internally**
before building its cosine-similarity target (``SemanticLDVAE.loss`` in
``src/scvi/module/_vae.py``), so per-row scale only changes the importance-sampling
weights (``sampling_probs``), not the target geometry. We therefore load every
source **raw** by default (``l2_normalize=False``): this keeps the Geneformer /
GenePT maps byte-identical to the cached modalities run (reproducible spot-check)
and treats all sources the same way. Set ``l2_normalize=True`` and/or
``project_dim=<k>`` to experiment with uniform standardization / dimensionality.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from benchmark_helpers import get_or_build_geneformer_map, get_or_build_genept_map

# Sources built here (geneformer / genept are delegated to benchmark_helpers).
STATIC_SOURCES = ("gene2vec", "scgpt", "scprint")
CONTROL_SOURCES = ("pca", "random", "none")
ALL_SOURCES = ("geneformer", "genept", *STATIC_SOURCES, *CONTROL_SOURCES)

PCA_N_COMPONENTS = 50
RANDOM_DIM = 256


# --------------------------------------------------------------------------- #
# Alignment / standardization helpers
# --------------------------------------------------------------------------- #
def _symbols(adata, symbol_key):
    col = adata.var[symbol_key] if symbol_key in adata.var else adata.var_names
    return col.astype(str).str.upper().tolist()


def _align(vec_by_symbol, symbols, dim, source):
    """Build an (n_genes, dim) tensor from a {UPPER_SYMBOL: vector} dict; zero-fill misses."""
    sm = torch.zeros(len(symbols), dim, dtype=torch.float32)
    missing = 0
    for i, g in enumerate(symbols):
        v = vec_by_symbol.get(g)
        if v is None:
            missing += 1
            continue
        sm[i] = torch.as_tensor(np.asarray(v, dtype=np.float32))
    mapped = len(symbols) - missing
    print(f"{source}: {mapped}/{len(symbols)} genes mapped "
          f"({100 * mapped / len(symbols):.1f}% coverage), {missing} zero-filled (d={dim})")
    return sm


def _standardize(sm, l2_normalize, project_dim):
    if l2_normalize:
        sm = torch.nn.functional.normalize(sm, p=2, dim=1)
    if project_dim is not None and project_dim < sm.shape[1]:
        x = sm - sm.mean(dim=0, keepdim=True)
        _, s, vh = torch.linalg.svd(x, full_matrices=False)
        sm = x @ vh[:project_dim].T  # (n_genes, project_dim) PCA scores
    return sm.contiguous().float()


# --------------------------------------------------------------------------- #
# Per-source builders (static per-gene tables — no forward pass / GPU needed)
# --------------------------------------------------------------------------- #
def build_gene2vec_map(adata, txt_path, *, symbol_key="feature_name"):
    """Gene2vec (co-expression, 200-d): whitespace ``SYMBOL v1 .. v200`` per line."""
    txt_path = Path(txt_path)
    emb, dim = {}, None
    with open(txt_path) as fh:
        for line in fh:
            p = line.split()
            if len(p) < 3:
                continue
            emb[p[0].upper()] = np.asarray(p[1:], dtype=np.float32)
            dim = len(p) - 1
    return _align(emb, _symbols(adata, symbol_key), dim, "gene2vec")


def build_scgpt_map(adata, ckpt_path, vocab_path, *, symbol_key="feature_name"):
    """scGPT gene-token embedding table (512-d): static ``encoder.embedding.weight`` + vocab."""
    ckpt_path, vocab_path = Path(ckpt_path), Path(vocab_path)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = sd.get("model_state_dict", sd) if isinstance(sd, dict) else sd
    key = next((k for k in sd if k.endswith("encoder.embedding.weight")), None)
    if key is None:
        raise KeyError(f"no '*encoder.embedding.weight' in scGPT checkpoint; keys: {list(sd)[:8]}")
    weight = sd[key].float().numpy()  # (n_tokens, 512)
    vocab = json.loads(Path(vocab_path).read_text())  # {symbol: row index}
    emb = {sym.upper(): weight[idx] for sym, idx in vocab.items() if 0 <= int(idx) < weight.shape[0]}
    return _align(emb, _symbols(adata, symbol_key), weight.shape[1], "scgpt")


def build_scprint_map(adata, parquet_path, *, symbol_key="feature_name"):
    """scPRINT static per-gene ESM2 matrix: a parquet indexed by gene symbol/ensembl."""
    import pandas as pd
    parquet_path = Path(parquet_path)
    if parquet_path.is_dir():  # accept the download dir; pick the first parquet
        cands = sorted(parquet_path.glob("*.parquet"))
        if not cands:
            raise FileNotFoundError(f"no .parquet under {parquet_path}")
        parquet_path = cands[0]
    df = pd.read_parquet(parquet_path)
    df = df.select_dtypes("number")
    emb = {str(k).upper(): row for k, row in zip(df.index, df.to_numpy(dtype=np.float32))}
    return _align(emb, _symbols(adata, symbol_key), df.shape[1], "scprint")


# --------------------------------------------------------------------------- #
# Controls
# --------------------------------------------------------------------------- #
def build_pca_map(adata, *, n_components=PCA_N_COMPONENTS, layer="counts", seed=0):
    """Raw-PCA control (doc-mandated): gene embeddings = gene loadings on the top-k PCs
    of log1p-CP10k-normalized expression. A known-competitive, non-LLM baseline. Uses a
    randomized truncated solver so it stays cheap on large cell counts."""
    import scipy.sparse as sp
    from sklearn.decomposition import PCA
    X = adata.layers[layer] if layer in adata.layers else adata.X
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    X = X.astype(np.float32)
    lib = X.sum(1, keepdims=True)
    lib[lib == 0] = 1.0
    X = np.log1p(X / lib * 1e4)                      # cells x genes (PCA centers internally)
    k = min(n_components, min(X.shape) - 1)
    pca = PCA(n_components=k, svd_solver="randomized", random_state=seed)
    pca.fit(X)
    genes_by_pc = pca.components_.T                  # (n_genes, k) loadings = gene embedding
    print(f"pca: {adata.n_vars} genes, d={k} (top PCs of log1p-CP10k expression)")
    return torch.as_tensor(np.ascontiguousarray(genes_by_pc), dtype=torch.float32)


def build_random_map(adata, *, dim=RANDOM_DIM, seed=0):
    """Random-embedding floor: seeded Gaussian per gene (no biological signal)."""
    g = torch.Generator().manual_seed(seed)
    print(f"random: {adata.n_vars} genes, d={dim} (seeded N(0,1))")
    return torch.randn(adata.n_vars, dim, generator=g, dtype=torch.float32)


# --------------------------------------------------------------------------- #
# Dispatcher
# --------------------------------------------------------------------------- #
def get_or_build_embedding_map(
    adata,
    source,
    cache_path,
    *,
    symbol_key="feature_name",
    genept_pickle_path=None,
    gene2vec_txt=None,
    scgpt_ckpt=None,
    scgpt_vocab=None,
    scprint_parquet=None,
    l2_normalize=False,
    project_dim=None,
    pca_n_components=PCA_N_COMPONENTS,
    random_dim=RANDOM_DIM,
    seed=0,
):
    """Return a ``(n_genes, d)`` semantic map for ``source``, aligned to ``adata.var``.

    ``geneformer`` / ``genept`` delegate to the existing builders (their own
    download + cache). All other sources build here, apply optional
    ``l2_normalize`` / ``project_dim`` standardization, and cache to ``cache_path``.
    ``none`` returns the ``random`` map (the caller sets ``coherence_weight=0`` so it
    is never used — an architecture-identical no-prior ablation).
    """
    source = source.lower()
    cache_path = Path(cache_path)

    if source == "geneformer":
        return get_or_build_geneformer_map(adata, cache_path)
    if source == "genept":
        if genept_pickle_path is None:
            raise ValueError("genept requires genept_pickle_path")
        return get_or_build_genept_map(adata, cache_path, genept_pickle_path, symbol_key=symbol_key)

    if cache_path.exists():
        print(f"Loading cached {source} map from {cache_path}")
        return torch.load(cache_path, weights_only=False)

    if source == "gene2vec":
        sm = build_gene2vec_map(adata, gene2vec_txt, symbol_key=symbol_key)
    elif source == "scgpt":
        sm = build_scgpt_map(adata, scgpt_ckpt, scgpt_vocab, symbol_key=symbol_key)
    elif source == "scprint":
        sm = build_scprint_map(adata, scprint_parquet, symbol_key=symbol_key)
    elif source == "pca":
        sm = build_pca_map(adata, n_components=pca_n_components, seed=seed)
    elif source in ("random", "none"):
        sm = build_random_map(adata, dim=random_dim, seed=seed)
    else:
        raise ValueError(f"unknown source {source!r}; expected one of {ALL_SOURCES}")

    sm = _standardize(sm, l2_normalize, project_dim)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sm, cache_path)
    print(f"  cached {source} map -> {cache_path}  {tuple(sm.shape)}")
    return sm
