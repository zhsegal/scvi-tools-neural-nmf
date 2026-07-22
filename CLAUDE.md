# scvi-tools-neural-nmf

Fork of `scvi-tools` adding **SemanticSCVI**: linear VAE with positive-weight decoder + gene-embedding semantic loss. NMF-like factor model with biological priors.

- Analysis: `notebooks/`. Library: `src/scvi/`.
- Two parallel workflows: **immune four-way benchmark** (SemanticSCVI vs LDVAE+/scHPF/cNMF) and **MF CTCL atlas** (MRVI).
- Progress: log significant changes/additions to Notion per the protocol in root `../.claude/CLAUDE.md` (MF subdir → mf-ctcl page; rest → scvi-semantic page).

## Where things live

- `src/scvi/model/_semantic_scvi.py` — `SemanticSCVI` (LinearSCVI subclass, `SemanticWarmupCallback`)
- `src/scvi/module/_vae.py` — `SemanticLDVAE` (~ lines 952–1072): centroid/geometric loss, positive weights via softplus, decorrelation, effective-loadings extraction
- `src/scvi/external/semantic_scviva/` — **SemanticSCVIVA** (spatial extension; subclasses `SCVIVA`/`nicheVAE`): structured gated latent `n_latent×(1+n_labels)`, semantic NMF expression arm + scVIVA niche/composition arms, two-stage warm-start (`from_semantic_scvi`). Own project + Notion page (`SemanticSCVIVA`); log changes there. See `../SemanticSCVIVA/`.
- `notebooks/benchmarking.py` — `SemanticBenchmark` (11 metrics: silhouette, Omega, Jaccard, GPT, enrichment); `run_figures()` non-LLM, `run_grading()` LLM-resumable
- `notebooks/benchmark_helpers.py` — semantic-map builders (`build_geneformer_semantic_map`, `get_or_build_genept_map`), `train_or_load_*` caching wrappers (incl. `train_or_load_semantic_scviva`), `_ScviAdapter` (UUID collision fix), `_SemanticScvivaAdapter`, `NMFWrapper`, `plot_training_curves`, `build_report`
- `notebooks/llm_scorers.py` — `ClaudeCLIScorer`, sha256-keyed disk cache
- `notebooks/train_schpf.py` — scHPF baseline wrapper
- `notebooks/MF/` — CTCL atlas (MRVI, inferCNV); see `MF/CTCL_atlas_*.md`

## Datasets (in `notebooks/`)

| File | Cells | Notes |
|---|---|---|
| `monocytes_clean.h5ad` | ~20k | classical monocytes |
| `zheng_cd8_clean.h5ad` | ~200k | tumor-infiltrating CD8 T |
| `haniffa_cd8_clean.h5ad` | ~120k | tissue CD8 T |
| `tonsil_b_clean.h5ad` | — | B-cell trajectory |

Conventions: raw counts in `.layers["counts"]`, `cell_type` obs, `donor_id` batch, HVG-subset (~3k).

Semantic maps cached as `<dataset>_geneformer.pt` (1152-d) and `<dataset>_genept_3large.pt` (3072-d). Per `GENE_EMBEDDINGS_REPORT.md`: **GenePT preferred over Geneformer**.

Gene sets: `lib1_immune.gmt` (hallmark+C2), `lib2_{monocyte,cd8,bcell}.gmt` (C7 IMMUNESIGDB).

## Four-way benchmark protocol

Templates: `four_way_benchmark{,_genept,_cd8,_cd8_genept,_bcell,_haniffa_cd8}.ipynb` + `*_sweep.ipynb`.

Flow: load adata → build/cache semantic maps → **per-model `adata.copy()`** (scvi UUID collision; use `_ScviAdapter`) → train 5 models → `SemanticBenchmark.run_figures()` → `run_grading()` (LLM) → `build_report()` HTML.

Sweep axes: `SEMANTIC_WARMUP_EPOCHS`, `SEMANTIC_N_EPOCHS_KL_WARMUP`, `coherence_weight`.

Results: `notebooks/benchmark_results/<task>_four_way[_genept|_sweep]/`.

## SemanticSCVI essentials

- `loss_mode='centroid'` (gene → factor centroids) or `'geometric'` (similarity-matrix isometry, importance-sampled, Huber)
- `coherence_weight` typ. 10–3000; `warmup_epochs` typ. 10–20 (semantic loss off then on via `SemanticWarmupCallback`)
- Positive-weight decoder (softplus); effective loadings = `W_raw × (γ / σ_BN)`
- Touch `_semantic_scvi.py` / `SemanticLDVAE` directly before changing training/loss internals — don't infer from notebooks.

## MF folder

MF = **Mycosis Fungoides / CTCL atlas** (Li et al. 2024, ~420k cells, 36 donors, scRNA + Visium). Uses **MRVI** (`scvi.external.MRVI`), **not** SemanticSCVI. Long DE/training via `MF/jobs/*.sh` (bsub, ~200 GB RAM). Specs in `MF/CTCL_atlas_download_and_preliminary_analysis.md` and `MF/CTCL_atlas_notebook_replication_spec.md`.

## Execution

- Conda env: `neural_nmf_env`
- GPU notebook run: `bash _run_nb.sh <notebook>` (`jupyter nbconvert --execute --inplace`, no timeout)
- bsub: `run_benchmark_on_gpu.sh` (queue `gsla_high_gpu`, GPU exclusive, 32 GB / 72h default)
- Logs: `notebooks/*.bsub.log`

## Jupyter rules

- **Never use the Jupyter MCP** (`mcp__jupyter__*`). Edit `.ipynb` with the built-in `NotebookEdit` tool only. Do not start the MCP server or touch `scripts/start_jupyter_for_mcp.sh`.
- **Don't execute notebooks yourself.** The user runs cells on the GPU kernel (`neural_nmf_env`). Make the edits, then hand back to the user to run — don't launch heavy training/inference/UMAP jobs on the CPU. (Light, non-heavy checks via `Bash` reading cached files are fine.)
- ⚠️ **Login node is fragile.** Heavy jobs AND big/expensive Bash commands (recursive find/rg over the whole tree, huge reads) can crash the login kernel and lock the user out for a long time. Keep commands cheap+scoped; hand heavy runs to the user's GPU kernel.
- Paired jupytext files: edit `.py`, not `.ipynb`.
- **Outputs**: never print secrets. Prefer `.head() / .shape / .describe()`; for AnnData print `adata` (not `.to_df()`); for arrays print shape + dtype. `nbstripout` before commit.
- **Install**: `%pip install …` (not `!pip install`) so it lands in the running kernel.
- **Reproducibility**: set seeds for scVI training, UMAP, train/test splits.

## Common pitfalls

- Each scvi model needs its own `adata.copy()` (UUID collision) — wrap with `_ScviAdapter`.
- GenePT (~33k genes) and Geneformer (~20k vocab): missing genes → zero-fill (default `fill_missing="zero"`).
- Warmup epochs matter: semantic loss is **off** for the first 10–20 epochs to stabilize the latent before the prior kicks in.
- `polars > pandas` for big frames; `pathlib > os.path` (per global rules).
