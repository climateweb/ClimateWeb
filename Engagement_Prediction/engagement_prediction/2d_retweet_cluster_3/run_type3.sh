#!/bin/bash
# run_type3.sh — SLURM job script for Type III citizen engagement prediction.
#
# Submit via submit_type3.sh (recommended):
#   ./2d_retweet_cluster_3/submit_type3.sh --train
#   ./2d_retweet_cluster_3/submit_type3.sh --postprocess
#   ./2d_retweet_cluster_3/submit_type3.sh --postprocess-fi

#SBATCH --job-name=type3_citizen_eng
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=230G
#SBATCH --partition=cpu_il
#SBATCH --time=12:00:00
#SBATCH --output=/logs/slurm_%j.out
#SBATCH --error=/logs/slurm_%j.err

set -e

WORKSPACE="$SLURM_SUBMIT_DIR"
PROJECT_DIR="$SLURM_SUBMIT_DIR"
ENV_DIR="$HOME/venv/autogluon_env"

# mkdir -p "$WORKSPACE/logs"

echo "================================================================"
echo "  Type III Citizen — Engagement Prediction"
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
    python postprocess_type3.py
elif [ "${RUN_MODE}" == "postprocess-fi" ]; then
    AG_FEAT_IMP=1 python postprocess_type3.py
else
    python train_type3.py
fi

echo ""
echo "================================================================"
echo "  Done: $(date)"
echo "  Results: $WORKSPACE/outputs/type3_citizen/"
echo "================================================================"
