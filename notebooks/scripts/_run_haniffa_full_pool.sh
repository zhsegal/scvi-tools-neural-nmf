#!/usr/bin/env bash
# bsub job: Haniffa atlas -> haniffa_cd8_full.h5ad (every gene in >= 5 cells) -> 00_gene_selection.
# Every step is skipped when its output already exists, so a resubmit resumes where it stopped.
# MEMLIMIT is the per-slot rusage (11.7 G at 12000 killed-risk for the ~12 GB raw CSR), so ask
# 40 GB per slot:
#   bsub -q short -n 4 -R "affinity[thread] span[hosts=1] rusage[mem=40000]" -J haniffa_full \
#        -o notebooks/haniffa_full_pool.bsub.log -e notebooks/haniffa_full_pool.bsub.log \
#        bash notebooks/scripts/_run_haniffa_full_pool.sh
set -euo pipefail

NB_DIR=/home/projects/nyosef/zvise/scvi-tools-neural-nmf/notebooks
DATA=$NB_DIR/data
RAW=$DATA/haniffa_covid_pbmc_raw.h5ad
FULL=$DATA/haniffa_cd8_full.h5ad
URL=https://covid19.cog.sanger.ac.uk/submissions/release1/haniffa21.processed.h5ad
RAW_BYTES=7187322881

source /home/projects/nyosef/zvise/.local/share/mamba/etc/profile.d/mamba.sh
mamba activate neural_nmf_env
export OMP_NUM_THREADS=${LSB_DJOB_NUMPROC:-8} NUMBA_NUM_THREADS=${LSB_DJOB_NUMPROC:-8}
cd "$NB_DIR"
echo "[$(date)] host=$(hostname) cpus=$OMP_NUM_THREADS"

# 1. raw atlas (haniffa21.processed.h5ad, Stephenson et al. 2021), resumable
if [[ ! -f "$RAW" || "$(stat -c %s "$RAW")" != "$RAW_BYTES" ]]; then
    echo "[$(date)] downloading $URL"
    curl -fL --retry 5 -C - -o "$RAW" "$URL"
fi
[[ "$(stat -c %s "$RAW")" == "$RAW_BYTES" ]] || { echo "raw atlas size mismatch"; exit 1; }
echo "[$(date)] raw atlas ok ($(du -h "$RAW" | cut -f1))"

# 2. CD8 subset, no HVG cap
if [[ ! -f "$FULL" ]]; then
    python -u scripts/_preprocess_haniffa_cd8.py --in "$RAW" --out "$FULL" --hvg-n 0 --min-cells 5
fi
echo "[$(date)] $FULL ok"

# 3. gene-universe selection (builds + caches the Geneformer / GenePT maps for the new genes)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
    00_gene_selection.ipynb
echo "[$(date)] done"
