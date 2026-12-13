#!/bin/bash -l
#SBATCH -J tfm_climateweb
#SBATCH --partition=dev_accelerated-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /hkfs/work/workspace/scratch/%u-climateweb/logs/%x_%j.out
#
# HoreKa port of run_tfm.sbatch (DWS), dev-queue ladder per thesis CLAUDE.md:
# 1h wall, one H100-94 of 4. Split work into ≤1h slices:
#   sbatch run_tfm_horeka.sbatch --model tabfm --contexts 50000 --seed-start 2 --seeds 1 --final
#   IMP_TIME_BUDGET=3000 sbatch --export=ALL run_tfm_horeka.sbatch --model tabfm --context 10000 --importance
set -uo pipefail

# HoreKa module env (thesis rule 1) — harmless for pip-torch, avoids node-default env
module load compiler/gnu/14 devel/cuda/12.9 2>/dev/null || true

WS=${WS:-/hkfs/work/workspace/scratch/${USER}-climateweb}
export WS
export HF_HOME=$WS/hf_cache
export TFM_DATA=$WS/tfm_data
export TFM_RESULTS=${TFM_RESULTS:-$WS/results_h100}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TABFM_WEIGHTS=$WS/tabfm_weights
# Corrected Run-H config: linear memory (~1 GB / 1k ctx rows)
export TABFM_NEST=${TABFM_NEST:-1}
export TABFM_BATCH=${TABFM_BATCH:-256}
export PRED_BATCH=${PRED_BATCH:-2000}

source "$WS/miniconda3/etc/profile.d/conda.sh"
conda activate "$WS/env"

cd "$WS/code"
echo "=== node: $(hostname)  $(date) ==="
nvidia-smi -L || echo "(no GPU visible)"
echo "=== env: NEST=$TABFM_NEST BATCH=$TABFM_BATCH PRED=$PRED_BATCH BUDGET=${IMP_TIME_BUDGET:-0} RESULTS=$TFM_RESULTS ==="
echo "=== running: tfm_benchmark.py $* ==="
python tfm_benchmark.py "$@"
rc=$?
echo "=== done rc=$rc $(date) ==="
exit $rc
