#!/usr/bin/env bash
# Inner script: activate env and fetch the raw gene-embedding sources (CPU-only, needs internet).
set -eu
NB_DIR="/home/projects/nyosef/zvise/scvi-tools-neural-nmf/notebooks"

source /home/projects/nyosef/zvise/.local/share/mamba/etc/profile.d/mamba.sh
mamba activate neural_nmf_env

cd "$NB_DIR"
echo "[$(date)] host=$(hostname)  pwd=$(pwd)"
echo "python: $(which python) | aws: $(which aws) | hf: $(which huggingface-cli)"

exec python -u _download_gene_embeddings.py "$@"
