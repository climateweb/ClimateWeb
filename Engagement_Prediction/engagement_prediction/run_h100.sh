#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_h100.sh — SLURM job script for the engagement prediction pipeline
#
# Submit with:  sbatch run_h100.sh
# Monitor with: squeue -u $USER
# Cancel with:  scancel <job_id>
# ─────────────────────────────────────────────────────────────────────────────

#SBATCH --job-name=engagement_pred
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
# partition / time / cpus-per-task / mem passed by submit.sh at submission time
#SBATCH --output=/pfs/work9/workspace/scratch/%u-topic_modeling_data/engagement_prediction/logs/slurm_%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/%u-topic_modeling_data/engagement_prediction/logs/slurm_%j.err

set -e

WORKSPACE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data"
PROJECT_DIR="$HOME/ClimateWeb/Engagement_Prediction/engagement_prediction"
ENV_DIR="$HOME/venv/autogluon_env"

# ── Logs dir ──────────────────────────────────────────────────────────────────
mkdir -p "$WORKSPACE/engagement_prediction/logs"

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║           Engagement Prediction — AutoGluon GPU Job             ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo " Job ID    : $SLURM_JOB_ID"
echo " Node      : $SLURMD_NODENAME"
echo " Partition : $SLURM_JOB_PARTITION"
echo " Preset    : ${AG_PRESETS:-extreme}"
echo " Budget    : ${AG_TIME_LIMIT:-43200}s"
echo " Start     : $(date)"
echo ""

# ── Load modules (BWUniCluster 3.0) ───────────────────────────────────────────
module purge
module load compiler/gnu/14.2
module load devel/python/3.11.7-gnu-14.2
module load devel/cuda/12.8

echo "✓ Modules loaded"
echo " Python : $(python --version)"
echo " CUDA   : $(nvcc --version | grep release | awk '{print $6}' | tr -d ',')"
echo ""

# ── Create virtual environment (first run only) ───────────────────────────────
if [ ! -d "$ENV_DIR" ]; then
    echo "📦 Creating AutoGluon virtual environment (first run — ~10 min) …"
    python -m venv "$ENV_DIR"
    source "$ENV_DIR/bin/activate"

    pip install --upgrade pip --quiet

    # Install PyTorch with CUDA 12.4 wheel (compatible with CUDA 12.8 runtime)
    echo "   Installing PyTorch (CUDA 12.4 wheel) …"
    pip install torch --index-url https://download.pytorch.org/whl/cu124 --quiet

    # Install AutoGluon tabular + tabarena extras (Mitra, TabICL, TabDPT, TabM, TabPFNMix)
    echo "   Installing AutoGluon tabular + tabarena …"
    pip install "autogluon.tabular[all,tabarena]" --quiet

    echo "   Installing analysis dependencies …"
    pip install shap matplotlib --quiet

    echo "✓ Environment created at $ENV_DIR"
else
    source "$ENV_DIR/bin/activate"
    echo "✓ Virtual environment activated"
fi

echo " Packages: autogluon $(pip show autogluon.tabular 2>/dev/null | grep Version | awk '{print $2}')"
echo ""

# ── GPU check ─────────────────────────────────────────────────────────────────
if command -v nvidia-smi &>/dev/null; then
    echo "🎮 GPU Status:"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
    export CUDA_VISIBLE_DEVICES=0
else
    echo "🖥️  CPU-only run — no GPU available"
fi
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export TOKENIZERS_PARALLELISM=false

# ── Run pipeline ──────────────────────────────────────────────────────────────
cd "$PROJECT_DIR"

echo "[1/3] Preprocessing …"
python preprocess.py

echo "[2/3] Training (preset=${AG_PRESETS:-extreme}, budget=${AG_TIME_LIMIT:-43200}s) …"
python train.py

echo "[3/3] Analysis (Feature Importance + SHAP + Group Stats) …"
python analyze.py

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║  Done: $(date)"
echo "║  Results : $WORKSPACE/engagement_prediction/outputs/results/"
echo "║  SHAP    : $WORKSPACE/engagement_prediction/outputs/shap/"
echo "╚══════════════════════════════════════════════════════════════════╝"
