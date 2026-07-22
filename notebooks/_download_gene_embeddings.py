"""Fetch the raw gene-embedding sources for the SemanticSCVI embedding sweep.

Downloads the static per-gene tables used by ``gene_embeddings.py`` into
``notebooks/data/`` (gitignored). Idempotent: skips a source whose files already
exist. Run once on a node with internet (e.g. the GPU node)::

    python notebooks/_download_gene_embeddings.py                 # all static sources
    python notebooks/_download_gene_embeddings.py gene2vec scgpt  # a subset

Sources & exact locations (per ``get_and_use_gene_embeddings.md``):
  * gene2vec  — raw GitHub txt (200-d co-expression)                → data/gene2vec_dim_200_iter_9.txt
  * scgpt     — CZI S3 mirror of the whole-human checkpoint (512-d) → data/scgpt/
  * scprint   — HuggingFace ``jkobject/scPRINT`` (static ESM2)      → data/scprint/

GenePT + Geneformer are handled by their own builders in ``benchmark_helpers`` and
are already on disk. GPU foundation models (Tahoe-X1, Arc STATE) are out of scope.
If a URL 404s, this stops with a clear message rather than fabricating a path.
"""
from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

GENE2VEC_URL = (
    "https://raw.githubusercontent.com/jingcheng-du/Gene2vec/master/"
    "pre_trained_emb/gene2vec_dim_200_iter_9.txt"
)
# CZI public mirror of the whole-human scGPT checkpoint, served over plain HTTPS
# (the `aws` CLI is not on the LSF compute-node PATH, so we fetch by URL instead).
SCGPT_BASE = "https://czi-scgenept-public.s3.amazonaws.com/models/pretrained/scgpt"
SCGPT_FILES = ("best_model.pt", "vocab.json", "args.json")
SCPRINT_REPO = "jkobject/scPRINT"


def _run(cmd):
    print("  $", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def get_gene2vec():
    out = DATA_DIR / "gene2vec_dim_200_iter_9.txt"
    if out.exists():
        print(f"gene2vec: present ({out})")
        return
    print(f"gene2vec: downloading -> {out}")
    urllib.request.urlretrieve(GENE2VEC_URL, out)
    print(f"  done ({out.stat().st_size / 1e6:.1f} MB)")


def get_scgpt():
    out = DATA_DIR / "scgpt"
    if (out / "best_model.pt").exists() and (out / "vocab.json").exists():
        print(f"scgpt: present ({out})")
        return
    out.mkdir(parents=True, exist_ok=True)
    print(f"scgpt: fetching whole-human checkpoint from CZI HTTPS mirror -> {out}")
    for fn in SCGPT_FILES:
        dst = out / fn
        if dst.exists():
            continue
        print(f"  {fn} ...", flush=True)
        urllib.request.urlretrieve(f"{SCGPT_BASE}/{fn}", dst)
    print(f"  done ({(out / 'best_model.pt').stat().st_size / 1e6:.0f} MB checkpoint)")


def get_scprint():
    out = DATA_DIR / "scprint"
    if out.exists() and any(out.rglob("*.parquet")):
        print(f"scprint: present ({out})")
        return
    out.mkdir(parents=True, exist_ok=True)
    print(f"scprint: downloading {SCPRINT_REPO} -> {out}")
    _run(["huggingface-cli", "download", SCPRINT_REPO, "--local-dir", str(out)])
    if not any(out.rglob("*.parquet")):
        print("  WARNING: no .parquet in the scPRINT repo — its static gene-embedding "
              "matrix may need to be generated once via scPRINT's generate_gene_embeddings "
              "notebook (needs ESM2). See get_and_use_gene_embeddings.md.")


BUILDERS = {"gene2vec": get_gene2vec, "scgpt": get_scgpt, "scprint": get_scprint}


def main(argv):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sources = argv or list(BUILDERS)
    unknown = [s for s in sources if s not in BUILDERS]
    if unknown:
        sys.exit(f"unknown source(s) {unknown}; choose from {list(BUILDERS)}")
    for s in sources:
        try:
            BUILDERS[s]()
        except FileNotFoundError as e:
            print(f"{s}: FAILED — required CLI missing ({e}). Install it and re-run.")
        except subprocess.CalledProcessError as e:
            print(f"{s}: FAILED — download command errored ({e}). "
                  "Check the URL/README in get_and_use_gene_embeddings.md; do not fabricate a path.")


if __name__ == "__main__":
    main(sys.argv[1:])
