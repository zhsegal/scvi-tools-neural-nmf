#!/usr/bin/env bash
# Re-score arms under the impact readout (BENCH_RANK_BY=impact): array element #$LSB_JOBINDEX -> one
# variant through nb01 on cod03_clean; checkpoints reload, only mod4/6/10 change.
set -euo pipefail
ARMS=(v3_str_none v3_str_r100 v3_str_r10 additive_v2_m20w100 v3_add_r100)
VAR="${ARMS[$((LSB_JOBINDEX - 1))]}"
export BENCH_DATASET=haniffa_cd8 BENCH_GENE_SELECTION=cod03_clean BENCH_VARIANT="$VAR" \
       BENCH_RAND_CONTROL=0 BENCH_SEED= BENCH_RANK_BY=impact
exec bash /home/projects/nyosef/zvise/scvi-tools-neural-nmf/notebooks/scripts/_run_benchmark_variant.sh \
    01_benchmark_model_structural.ipynb "b_${VAR}_impact.ipynb"
