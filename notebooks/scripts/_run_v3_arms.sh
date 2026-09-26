#!/usr/bin/env bash
# v3 soft-anchoring arms: LSF array element #$LSB_JOBINDEX -> one variant, run through
#   MODE=nb01  01_benchmark_model_structural.ipynb (haniffa_cd8 cod03_clean, judge; sweep checkpoints reload)
#   MODE=nb04  04_perturbation_compositional.ipynb (Parse; only the semantic arm trains)
set -euo pipefail
ARMS=(v3_add_r300 v3_add_r100 v3_add_r30 v3_add_r10 v3_add_r0 v3_str_none v3_str_r100 v3_str_r10 v3_str_r0)
VAR="${ARMS[$((LSB_JOBINDEX - 1))]}"
S=/home/projects/nyosef/zvise/scvi-tools-neural-nmf/notebooks/scripts
case "${MODE:?MODE=nb01|nb04}" in
  nb01) export BENCH_DATASET=haniffa_cd8 BENCH_GENE_SELECTION=cod03_clean BENCH_VARIANT="$VAR" \
               BENCH_RAND_CONTROL=0 BENCH_SEED=
        exec bash $S/_run_benchmark_variant.sh 01_benchmark_model_structural.ipynb "b_${VAR}.ipynb" ;;
  nb04) export PERT_SEM_VARIANT="$VAR"
        exec bash $S/_run_pert_variant.sh 04_perturbation_compositional.ipynb ;;
esac
