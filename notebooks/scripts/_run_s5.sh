#!/usr/bin/env bash
# S5 structural sweep arms: LSF array element #$LSB_JOBINDEX -> bench_config variant s5_<name> (order of
# grid_s5.json), run through MODE=nb01 (haniffa_cd8 cod03_clean, judge; sweep checkpoints reload) or
# MODE=nb04 (Parse perturbation; only the semantic arm trains).
set -euo pipefail
NB_DIR=/home/projects/nyosef/zvise/scvi-tools-neural-nmf/notebooks
GRID=$NB_DIR/benchmark_results/haniffa_cd8_additive_sweep/grid_s5.json
NAME=$(python3 -c "import json,sys; print(json.load(open('$GRID'))['configs'][int(sys.argv[1])-1]['name'])" "$LSB_JOBINDEX")
VAR="s5_${NAME}"
case "${MODE:?MODE=nb01|nb04}" in
  nb01) export BENCH_DATASET=haniffa_cd8 BENCH_GENE_SELECTION=cod03_clean BENCH_VARIANT="$VAR" \
               BENCH_RAND_CONTROL=0 BENCH_SEED= BENCH_RANK_BY=
        exec bash $NB_DIR/scripts/_run_benchmark_variant.sh 01_benchmark_model_structural.ipynb "b_${VAR}.ipynb" ;;
  nb04) export PERT_SEM_VARIANT="$VAR"
        exec bash $NB_DIR/scripts/_run_pert_variant.sh 04_perturbation_compositional.ipynb ;;
esac
