#!/usr/bin/env bash
# LSF job-array element for the Step-b additive sweep: config #$LSB_JOBINDEX of $GRID.
#   GRID=notebooks/benchmark_results/haniffa_cd8_additive_sweep/grid_s1.json SEED= \
#   bsub -J "sweep_s1[2-16]%4" -q gsla_high_gpu -n 2 -gpu "num=1:j_exclusive=yes" \
#        -R "span[hosts=1] rusage[mem=32000]" -o notebooks/runs/sweep_%J_%I.log \
#        -e notebooks/runs/sweep_%J_%I.err bash notebooks/scripts/_run_sweep.sh
set -euo pipefail

NB_DIR=/home/projects/nyosef/zvise/scvi-tools-neural-nmf/notebooks
source /home/projects/nyosef/zvise/.local/share/mamba/etc/profile.d/mamba.sh
mamba activate neural_nmf_env
export OMP_NUM_THREADS=${LSB_DJOB_NUMPROC:-2} NUMBA_NUM_THREADS=${LSB_DJOB_NUMPROC:-2}
cd "$NB_DIR"
echo "[$(date)] host=$(hostname) grid=$GRID index=${LSB_JOBINDEX} seed=${SEED:-none} base=${BASE:-additive}"
python -u scripts/sweep_additive.py --grid "$GRID" --index "$LSB_JOBINDEX" ${SEED:+--seed "$SEED"} ${BASE:+--base "$BASE"}
echo "[$(date)] done"
