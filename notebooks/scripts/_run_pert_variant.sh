#!/usr/bin/env bash
# bsub job: execute a perturbation notebook with the semantic arm swapped to a bench_config variant,
# writing the executed copy to notebooks/runs/ (source notebook untouched). nmf / scvi reload from the
# shared checkpoints; only the semantic arm trains.
#   PERT_SEM_VARIANT=additive_v2 bsub -q short-gpu -n 2 -gpu "num=1:j_exclusive=yes" \
#        -R "span[hosts=1] rusage[mem=32000]" -o notebooks/runs/p04_v2.log -e notebooks/runs/p04_v2.err \
#        bash notebooks/scripts/_run_pert_variant.sh 04_perturbation_compositional.ipynb
set -euo pipefail

NB="${1:?notebook}"
NB_DIR=/home/projects/nyosef/zvise/scvi-tools-neural-nmf/notebooks
VAR="${PERT_SEM_VARIANT:?set PERT_SEM_VARIANT}"
export PERT_SEM_VARIANT="$VAR"

source /home/projects/nyosef/zvise/.local/share/mamba/etc/profile.d/mamba.sh
mamba activate neural_nmf_env
export OMP_NUM_THREADS=${LSB_DJOB_NUMPROC:-2} NUMBA_NUM_THREADS=${LSB_DJOB_NUMPROC:-2}
cd "$NB_DIR"
mkdir -p runs
echo "[$(date)] host=$(hostname) nb=$NB variant=$VAR"
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output-dir runs --output "${NB%.ipynb}_${VAR}.ipynb" "$NB"
echo "[$(date)] done"
