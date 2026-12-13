#!/bin/bash
# run_shap.sh — Run Layer 2 SHAP analysis only (no preprocess / no train).
#
# Submit with:
#   sbatch run_shap.sh                           (20 000 samples, cpu_il, 8 h)
#   AG_SHAP_SAMPLE=5000 sbatch run_shap.sh       (quick test)
#
#SBATCH --job-name=shap_only
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --partition=cpu_il
#SBATCH --time=08:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/%u-topic_modeling_data/engagement_prediction/logs/shap_%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/%u-topic_modeling_data/engagement_prediction/logs/shap_%j.err

set -e

WORKSPACE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data"
PROJECT_DIR="$HOME/ClimateWeb/Engagement_Prediction/engagement_prediction"
ENV_DIR="$HOME/venv/autogluon_env"

mkdir -p "$WORKSPACE/engagement_prediction/logs"

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║              SHAP-Only Analysis — Layer 2                       ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo " Job ID  : $SLURM_JOB_ID"
echo " Node    : $SLURMD_NODENAME"
echo " Preset  : ${AG_PRESETS:-best_v150}"
echo " Samples : ${AG_SHAP_SAMPLE:-20000}"
echo " Start   : $(date)"
echo ""

module purge
module load compiler/gnu/14.2
module load devel/python/3.11.7-gnu-14.2

source "$ENV_DIR/bin/activate"
echo "✓ Virtual environment activated"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export TOKENIZERS_PARALLELISM=false

cd "$PROJECT_DIR"

echo "Running full analysis (AG_SHAP_SAMPLE=${AG_SHAP_SAMPLE:-20000}) …"
python analyze.py

echo ""
echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║  Done: $(date)"
echo "║  SHAP : $WORKSPACE/engagement_prediction/outputs/${AG_PRESETS:-best_v150}/shap/"
echo "╚══════════════════════════════════════════════════════════════════╝"
