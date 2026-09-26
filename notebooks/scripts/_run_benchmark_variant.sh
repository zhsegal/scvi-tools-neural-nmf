#!/usr/bin/env bash
# bsub job: execute one benchmark notebook for one (dataset, gene set, variant) into notebooks/runs/,
# leaving the source notebook untouched. The notebook's config cell reads BENCH_DATASET,
# BENCH_GENE_SELECTION, BENCH_VARIANT, BENCH_RAND_CONTROL from the environment (bsub forwards the
# submitting shell's environment).
#   BENCH_DATASET=haniffa_cd8_full BENCH_GENE_SELECTION=cod03_all BENCH_VARIANT=gated BENCH_RAND_CONTROL=0 \
#   bsub -q gsla_high_gpu -n 4 -gpu "num=1:j_exclusive=yes" -R "span[hosts=1] rusage[mem=48000]" \
#        -J bench_gated -o notebooks/runs/bench_gated.bsub.log -e notebooks/runs/bench_gated.bsub.err \
#        bash notebooks/scripts/_run_benchmark_variant.sh 01_benchmark_model_structural.ipynb 01_gated.ipynb
set -euo pipefail

NB="${1:?notebook}"
OUT="${2:?output notebook name}"
NB_DIR=/home/projects/nyosef/zvise/scvi-tools-neural-nmf/notebooks

source /home/projects/nyosef/zvise/.local/share/mamba/etc/profile.d/mamba.sh
mamba activate neural_nmf_env
export OMP_NUM_THREADS=${LSB_DJOB_NUMPROC:-4} NUMBA_NUM_THREADS=${LSB_DJOB_NUMPROC:-4}
cd "$NB_DIR"
mkdir -p runs
echo "[$(date)] host=$(hostname) nb=$NB -> runs/$OUT"
env | grep '^BENCH_' || true
python -c "import torch; print('cuda:', torch.cuda.is_available())"

jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output-dir runs --output "$OUT" "$NB"
echo "[$(date)] done"
