#!/usr/bin/env bash
#SBATCH -J conv_bench
#SBATCH -p cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o /work/tpclimateweb/tfm_benchmark/logs/%x_%j.out
#
# Conventional matched-context baselines (CatBoost / LightGBM / MLP). CPU-only.
# Pass conv_benchmark.py args through, e.g.:
#   sbatch run_conv.sbatch --models catboost,lightgbm,mlp --contexts 1000 --seeds 1 --eval val --eval-n 20000
#   sbatch run_conv.sbatch --models catboost,lightgbm,mlp --contexts 1000,5000,10000,20000,30000,50000 --seeds 5 --final
set -uo pipefail

WORK=/work/tpclimateweb
ROOT=$WORK/tfm_benchmark
export TFM_DATA=$ROOT/tfm_data
export TFM_RESULTS=$ROOT/results

source "$WORK/miniconda3/etc/profile.d/conda.sh"
conda activate "$ROOT/env"

cd "$ROOT/code"
echo "=== node: $(hostname)  $(date) ==="
echo "=== running: conv_benchmark.py $* ==="
python conv_benchmark.py "$@"
echo "=== done $(date) ==="
