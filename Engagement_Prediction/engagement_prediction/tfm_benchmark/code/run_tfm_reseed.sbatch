#!/usr/bin/env bash
#SBATCH -J tfm_bench
#SBATCH -p gpu-vram-94gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o /work/tpclimateweb/tfm_benchmark/logs/%x_%j.out
#
# Good-citizen footprint: ONE H100 (of 8), leaves the rest free.
# Pass tfm_benchmark.py args through, e.g.:
#   sbatch run_tfm.sbatch --model tabpfn3 --contexts 1000 --seeds 1 --eval val
#   sbatch -t 00:30:00 -p gpu-vram-48gb run_tfm.sbatch --model hgb --contexts 1000 --seeds 1   # cheap smoke
set -uo pipefail

WORK=/work/tpclimateweb
ROOT=$WORK/tfm_benchmark
export HF_HOME=$ROOT/hf_cache
export TFM_DATA=$ROOT/tfm_data
export TFM_RESULTS=$ROOT/results_reseed30k
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # reduce fragmentation / OOM
export TABFM_WEIGHTS=$ROOT/tabfm_weights          # TabFM .bin weights (converted from safetensors)
export TABFM_NEST=${TABFM_NEST:-8}                 # TabFM ensemble size (32 = full TabFM-Ensemble)
# TabPFN-3 uses OPEN weights (Prior-Labs/tabpfn_3 from HF) via model_path — no token needed.
export TABPFN_CKPT=$ROOT/tabpfn_weights/regressor_default.ckpt

source "$WORK/miniconda3/etc/profile.d/conda.sh"
conda activate "$ROOT/env"

cd "$ROOT/code"
echo "=== node: $(hostname)  $(date) ==="
nvidia-smi -L || echo "(no GPU visible)"
echo "=== running: tfm_benchmark.py $* ==="
python tfm_benchmark.py "$@"
echo "=== done $(date) ==="
