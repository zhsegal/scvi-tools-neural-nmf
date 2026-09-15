# Prompt: Download and integrate alternative gene embeddings into SemanticVAE

Paste this to Claude (Code) inside the `SemanticVAE` repo. It downloads each embedding
source, aligns it to the model's genes, and wires it into the gene-embedding slot that
currently consumes Geneformer. Companion doc: `gene_embedding_alternatives.pdf`.

---

## Role & goal

You are working in the `SemanticVAE` fork of scvi-tools. We currently feed **Geneformer**
gene embeddings into `SemanticSCVI` / `SemanticLDVAE` as the per-gene prior/initialization.
I want to swap in and benchmark alternative gene embeddings. Build a small, reusable
`gene_embeddings/` utility that (a) fetches each source, (b) produces a
`(n_genes, dim)` matrix aligned to `adata.var_names`, and (c) plugs into the model the
same way Geneformer does today.

**Before writing code:** read how Geneformer embeddings are currently loaded and passed in
(grep for `geneformer`, `gene_embedding`, `precpt_gene_emb`, and how the matrix reaches
`SemanticLDVAE`). Match that interface exactly. Keep everything CPU-friendly and use the
project's synthetic fixture (`scripts/quick_test.py`) to smoke-test.

## Hard requirements

- One unified loader with a common return contract: `get_embedding(name, var_names) ->
  np.ndarray (n_genes, dim)` plus a boolean `covered` mask for genes with no vector.
- Handle **gene-symbol alignment**: match on uppercase symbol; report coverage %; fill
  missing rows with the column mean (or zeros) and log which genes were missed.
- **Standardize** every source before use: L2-normalize rows, then optionally PCA/linear-
  project to the model's factor dimension so sources are comparable. Make the projection
  a toggle.
- Cache downloads under `notebooks/` (gitignored) — do NOT commit large files.
- Add a `--source` flag to the training path so I can select
  `{geneformer, scgpt, genept, gene2vec, scprint, tahoex1, state}`.
- Write a 3-tier smoke test (construct → forward/backward → 1 epoch on the synthetic
  fixture) that runs for each downloaded source.

## Sources — how to get each one

### Static per-gene (no GPU, plug-and-play) — do these first

**GenePT** (GPT text embeddings of NCBI/UniProt gene summaries; 1536 or 3072 dim)
```bash
# CC-BY-4.0, ~574 MB
wget -O notebooks/genept.zip "https://zenodo.org/records/10833191/files/GenePT_emebdding_v2.zip?download=1"
unzip notebooks/genept.zip -d notebooks/genept/
```
```python
import pickle, numpy as np
emb = pickle.load(open("notebooks/genept/GenePT_gene_embedding_ada_text.pickle","rb"))  # {GENE: (1536,)}
vec = emb["TP53"]
```

**Gene2vec** (co-expression, 200 dim)
```bash
wget -O notebooks/gene2vec_dim_200_iter_9.txt \
  https://raw.githubusercontent.com/jingcheng-du/Gene2vec/master/pre_trained_emb/gene2vec_dim_200_iter_9.txt
```
```python
emb = {}
for line in open("notebooks/gene2vec_dim_200_iter_9.txt"):
    p = line.split(); emb[p[0]] = np.asarray(p[1:], dtype=float)  # 200-d
```

**scPRINT** (newer; static per-gene ESM2 matrix for ~43k genes — a parquet you can reuse
without running the model)
```bash
pip install scprint            # or: git clone https://github.com/cantinilab/scPRINT
# weights + gene-embedding parquet: https://huggingface.co/jkobject/scPRINT
huggingface-cli download jkobject/scPRINT --local-dir notebooks/scprint
```
```python
import pandas as pd
ge = pd.read_parquet("notebooks/scprint/<gene_embeddings>.parquet")  # index = gene symbol/ensembl
# If absent, use scPRINT's generate_gene_embeddings notebook (needs ESM2) to build it once.
```

### Foundation models (extract per-gene embeddings; GPU recommended)

**scGPT** (512-d gene-token table; MIT)
```bash
# whole-human checkpoint: see README at https://github.com/bowang-lab/scGPT
# CZI mirror: aws s3 cp --no-sign-request s3://czi-scgenept-public/models/pretrained/scgpt/ notebooks/scgpt/ --recursive
# precomputed gene embeddings: s3://czi-scgenept-public/gene_embeddings/
```
```python
import torch, json
sd = torch.load("notebooks/scgpt/best_model.pt", map_location="cpu")
emb = sd["encoder.embedding.weight"].numpy()          # (n_tokens, 512)
vocab = json.load(open("notebooks/scgpt/vocab.json"))  # symbol -> row index
```

**Tahoe-X1** (newer scGPT successor; gene-embedding export flag)
```python
# https://huggingface.co/tahoebio/Tahoe-x1  ·  https://github.com/tahoebio/tahoe-x1
from tahoe_x1 import ComposerTX          # exact import per repo README
model = ComposerTX.from_hf("70m")        # "70m" | "1b" | "3b"  (use 70m on modest hardware)
# run over adata with return_gene_embeddings=True to write gene embeddings
# precomputed dataset: https://huggingface.co/datasets/tahoebio/Tahoe-x1-embeddings
```

**Arc STATE — SE-600M** (newer Geneformer-style contextual)
```bash
pip install arc-state             # provides the `state` CLI
huggingface-cli download arcinstitute/SE-600M --local-dir notebooks/se600m
state emb --model-folder notebooks/se600m --input <cells>.h5ad --output notebooks/se_emb.h5ad
# precomputed: https://huggingface.co/datasets/VirtualCell2025/SE600M-embedding
```

> Verify exact import names / file names against each repo's current README — versions drift.
> If a HuggingFace or S3 path 404s, stop and tell me; do not fabricate a working path.

## Integration steps

1. Create `src/scvi/utils/gene_embeddings.py` (or match where Geneformer loading lives) with
   the unified `get_embedding(name, var_names, project_dim=None)` API and per-source loaders.
2. Align each source to `adata.var_names` (uppercase symbol match); print coverage and a
   short list of missed genes.
3. L2-normalize; if `project_dim` set, fit PCA/linear projection to that dim.
4. Route the resulting matrix into `SemanticSCVI`/`SemanticLDVAE` exactly where Geneformer
   goes today; add the `--source` flag to `scripts/run.py` (or the training entrypoint).
5. Run the 3-tier synthetic smoke test per source (kill any run with no output in 30s).
6. Benchmark all sources with `SemanticBenchmark.run_all()` and produce a small table of
   metrics per source (include current Geneformer as the baseline).

## Report back (≤100 lines)

- The loader API + file:line where it hooks into the model.
- Coverage % per source against our genes.
- Smoke-test pass/fail per source.
- Benchmark metric table vs Geneformer, and a one-line recommendation.

**Reminder:** bigger/newer ≠ better on our task — a PCA baseline is a known-competitive
control, so keep Geneformer and a raw-PCA baseline in every comparison.
