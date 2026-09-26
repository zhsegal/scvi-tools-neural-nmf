#!/usr/bin/env bash
# Step-b final controls: array element #$LSB_JOBINDEX -> additive_final + shuffled map, or the PCA arm.
set -euo pipefail
RUNS=("additive_final::1" "additive_final:1:1" "additive_final_pca::0" "additive_final_pca:1:0")
IFS=: read -r VAR SEED RAND <<< "${RUNS[$((LSB_JOBINDEX - 1))]}"
export BENCH_DATASET=haniffa_cd8 BENCH_GENE_SELECTION=cod03_clean BENCH_VARIANT="$VAR" \
       BENCH_RAND_CONTROL="$RAND" BENCH_SEED="$SEED"
exec bash /home/projects/nyosef/zvise/scvi-tools-neural-nmf/notebooks/scripts/_run_benchmark_variant.sh \
    01_benchmark_model_structural.ipynb "b_${VAR}${SEED:+_s$SEED}.ipynb"
