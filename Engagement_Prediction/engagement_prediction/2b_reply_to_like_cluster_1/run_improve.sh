#!/bin/bash
# run_improve.sh — SLURM CPU job for improve.py (Phases 1–4).
# No GPU needed — Phases 1–3 use only LightGBM and CatBoost.
#
# Submit via submit.sh (recommended):
#   ./submit.sh --improve 1
#   ./submit.sh --improve 2
#
# Or directly:
#   sbatch --export=ALL,AG_PHASE=1,AG_TIME_LIMIT=900 run_improve.sh

#SBATCH --job-name=improve_p${AG_PHASE:-1}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --partition=cpu_il
#SBATCH --time=00:30:00
#SBATCH --output=/logs/slurm_%j.out
#SBATCH --error=/logs/slurm_%j.err

set -e

WORKSPACE="$SLURM_SUBMIT_DIR"
PROJECT_DIR="$HOME/ClimateWeb/Engagement_Prediction/engagement_prediction"
ENV_DIR="$HOME/venv/autogluon_env"

mkdir -p "$WORKSPACE/engagement_prediction/logs"

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║              improve.py — Phase ${AG_PHASE:-1}                              ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo " Job ID  : $SLURM_JOB_ID"
echo " Node    : $SLURMD_NODENAME"
echo " Phase   : ${AG_PHASE:-1}"
echo " Budget  : ${AG_TIME_LIMIT:-900}s"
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

if [ "${AG_PREPROCESS_V2:-0}" == "1" ]; then
    echo "Running: AG_SPLITS_V2=1 python preprocess.py"
    AG_SPLITS_V2=1 python preprocess.py
    echo ""
    echo "╔══════════════════════════════════════════════════════════════════╗"
    echo "║  Done: $(date)"
    echo "║  splits_v2: $WORKSPACE/engagement_prediction/outputs/splits_v2/"
    echo "╚══════════════════════════════════════════════════════════════════╝"
elif [ "${AG_PHASE5_RECOVER:-0}" == "1" ]; then
    echo "Running: python recover_phase5.py  (subdir=${AG_RECOVER_SUBDIR:-improve_p5})"
    python recover_phase5.py
    echo ""
    echo "╔══════════════════════════════════════════════════════════════════╗"
    echo "║  Done: $(date)"
    echo "║  Recovery results: $WORKSPACE/engagement_prediction/outputs/${AG_RECOVER_SUBDIR:-improve_p5}/results/"
    echo "╚══════════════════════════════════════════════════════════════════╝"
else
    python improve.py

    if [ "${AG_PHASE:-0}" == "5" ] && [ "${AG_PHASE5_RECOVER_AFTER:-0}" == "1" ]; then
        echo ""
        echo "Running post-phase5 recovery: python recover_phase5.py  (subdir=${AG_RECOVER_SUBDIR:-improve_p5})"
        AG_RECOVER_SUBDIR="${AG_RECOVER_SUBDIR:-improve_p5}" python recover_phase5.py
    fi

    echo ""
    echo "╔══════════════════════════════════════════════════════════════════╗"
    echo "║  Done: $(date)"
    echo "║  Results: $WORKSPACE/engagement_prediction/outputs/improve_p${AG_PHASE:-1}/"
    echo "╚══════════════════════════════════════════════════════════════════╝"
fi
