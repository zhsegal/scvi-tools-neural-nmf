#!/usr/bin/env bash
# v2 finalists: LSF array element #$LSB_JOBINDEX -> one (variant, seed) nb01 run on cod03_clean.
set -euo pipefail
RUNS=(
  "additive_v2_m20w100:" "additive_v2_m20w100:1"
  "additive_v2_std25_m30w30:" "additive_v2_std25_m30w30:1"
  "additive_v2_std25_m20w100:" "additive_v2_std25_m20w100:1"
)
IFS=: read -r VAR SEED <<< "${RUNS[$((LSB_JOBINDEX - 1))]}"
export BENCH_DATASET=haniffa_cd8 BENCH_GENE_SELECTION=cod03_clean BENCH_VARIANT="$VAR" \
       BENCH_RAND_CONTROL=0 BENCH_SEED="$SEED"
exec bash /home/projects/nyosef/zvise/scvi-tools-neural-nmf/notebooks/scripts/_run_benchmark_variant.sh \
    01_benchmark_model_structural.ipynb "b_${VAR}${SEED:+_s$SEED}.ipynb"
