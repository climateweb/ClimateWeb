#!/bin/bash
# run_type2.sh — SLURM job script for Type II institutional engagement prediction.
#
# Submit via submit_type2.sh (recommended):
#   ./2c_engagement_institutional/submit_type2.sh --train
#   ./2c_engagement_institutional/submit_type2.sh --postprocess
#   ./2c_engagement_institutional/submit_type2.sh --postprocess-fi

#SBATCH --job-name=type2_eng
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=230G
#SBATCH --partition=cpu_il
#SBATCH --time=12:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/%u-topic_modeling_data/engagement_prediction/logs/type2_%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/%u-topic_modeling_data/engagement_prediction/logs/type2_%j.err

set -e

WORKSPACE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data"
PROJECT_DIR="$HOME/ClimateWeb/Engagement_Prediction/engagement_prediction"
ENV_DIR="$HOME/venv/autogluon_env"

mkdir -p "$WORKSPACE/engagement_prediction/logs"

echo "================================================================"
echo "  Type II Institutional — Engagement Prediction"
echo "================================================================"
echo " Job ID  : $SLURM_JOB_ID"
echo " Node    : $SLURMD_NODENAME"
echo " Mode    : ${RUN_MODE:-train}"
echo " Budget  : ${AG_TIME_LIMIT:-39600}s"
echo " Start   : $(date)"
echo ""

module purge
module load compiler/gnu/14.2
module load devel/python/3.11.7-gnu-14.2

source "$ENV_DIR/bin/activate"
echo "Virtual environment activated"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-64}
export TOKENIZERS_PARALLELISM=false

cd "$PROJECT_DIR"

if [ "${RUN_MODE}" == "postprocess" ]; then
    python 2c_engagement_institutional/postprocess_type2.py
elif [ "${RUN_MODE}" == "postprocess-fi" ]; then
    AG_FEAT_IMP=1 python 2c_engagement_institutional/postprocess_type2.py
else
    python 2c_engagement_institutional/train_type2.py
fi

echo ""
echo "================================================================"
echo "  Done: $(date)"
echo "  Results: $WORKSPACE/engagement_prediction/outputs/type2_institutional/"
echo "================================================================"
