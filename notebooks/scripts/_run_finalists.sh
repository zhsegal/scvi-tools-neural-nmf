#!/usr/bin/env bash
# Step-b finalists: LSF array element #$LSB_JOBINDEX -> one (variant, seed) nb01 run on cod03_clean.
# Sweep checkpoints reload (same cache slug); seed-1 runs of S2 configs train in the notebook.
#   bsub -J "fin[1-9]%3" -q short-gpu -n 2 -gpu "num=1:j_exclusive=yes" \
#        -R "span[hosts=1] rusage[mem=32000]" -o notebooks/runs/fin_%I.log -e notebooks/runs/fin_%I.err \
#        bash notebooks/scripts/_run_finalists.sh
set -euo pipefail

RUNS=(
  "additive:1"
  "additive_s20:" "additive_s20:1"
  "additive_s20_d300:" "additive_s20_d300:1"
  "additive_s20_ep400:" "additive_s20_ep400:1"
  "additive_s20_klw50:" "additive_s20_klw50:1"
)
IFS=: read -r VAR SEED <<< "${RUNS[$((LSB_JOBINDEX - 1))]}"
export BENCH_DATASET=haniffa_cd8 BENCH_GENE_SELECTION=cod03_clean BENCH_VARIANT="$VAR" \
       BENCH_RAND_CONTROL=0 BENCH_SEED="$SEED"
exec bash /home/projects/nyosef/zvise/scvi-tools-neural-nmf/notebooks/scripts/_run_benchmark_variant.sh \
    01_benchmark_model_structural.ipynb "b_${VAR}${SEED:+_s$SEED}.ipynb"
