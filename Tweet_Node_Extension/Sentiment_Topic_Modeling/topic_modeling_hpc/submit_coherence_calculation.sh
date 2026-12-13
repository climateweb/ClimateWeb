#!/bin/bash
#SBATCH --job-name=coherence_calc
#SBATCH --partition=cpuonly
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=76
#SBATCH --mem=500G
#SBATCH --output=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/logs/coherence_%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/logs/coherence_%j.err

# ============================================
# Calculate Coherence for All Experiments
# ============================================
# Run this AFTER all outlier reduction experiments complete
# This will add coherence scores to all metadata.json files
# ============================================

set -e

WORKSPACE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data"
RUN_DIR="$WORKSPACE/topic_modeling_hpc"

cd "$RUN_DIR" || exit 1

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║          Batch Coherence Calculation                             ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $SLURM_NODELIST"
echo "CPUs:        76"
echo "Memory:      500GB"
echo "Start:       $(date)"
echo ""

# Load modules
module purge
module load compiler/gnu/14.2

# Activate environment
source "$HOME/venv/bertopic_env/bin/activate"

# Set parallel processing (limit to 32 to save memory)
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=32
export MKL_NUM_THREADS=32
export OPENBLAS_NUM_THREADS=32
export NUMEXPR_NUM_THREADS=32

# Run coherence calculation
python calculate_coherence_batch.py

EXIT_CODE=$?

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Coherence calculation completed"
else
    echo "❌ Coherence calculation failed (exit: $EXIT_CODE)"
fi
echo "End: $(date)"
echo ""

exit $EXIT_CODE
