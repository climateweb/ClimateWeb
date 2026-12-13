#!/bin/bash
#SBATCH --job-name=bertopic_qwen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

# ============================================
# SLURM Batch Job Script for BERTopic Training
# BwUniCluster 3.0
# ============================================

# Change to script directory FIRST (before any other operations)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

# Create logs directory if it doesn't exist (in script directory)
mkdir -p "$SCRIPT_DIR/logs" || {
    echo "Warning: Could not create logs directory, using current directory"
    mkdir -p logs
}

# Print job information
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Script Directory: $SCRIPT_DIR"
echo "Current Directory: $(pwd)"
echo "Start Time: $(date)"
echo "=========================================="

# Load necessary modules
# Using available modules on BwUniCluster 3.0
module load compiler/gnu/14.2
module load devel/python/3.11.7-gnu-14.2
module load devel/cuda/12.8

# Activate your virtual environment (if you have one)
# Uncomment and adjust path if using a virtual environment
source ~/venv/bertopic_env/bin/activate

# Alternative: Use conda environment
# Uncomment and adjust if using conda
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate bertopic_env

# Set environment variables
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TOKENIZERS_PARALLELISM=false

# Print environment information
echo "Python version: $(python --version 2>&1)"
echo "Python path: $(which python)"
echo "CUDA version: $(nvcc --version 2>/dev/null || echo 'CUDA not available')"
echo "GPU information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null || echo "No GPU information available"
echo "=========================================="

# ============================================
# Path Configuration for BwUniCluster 3.0
# ============================================

# INPUT_FILE: Path to your input CSV file on HPC
INPUT_FILE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data/tweet_attributes_final_by_Nash.csv"

# OUTPUT_DIR: Will be created in the script directory
OUTPUT_DIR="$SCRIPT_DIR/output_$(date +%Y%m%d_%H%M%S)"

# Optional: Adjust these parameters as needed
SAMPLE_SIZE=""  # Leave empty for full dataset, or set to number (e.g., 10000)
MIN_CLUSTER_SIZE=150
RANDOM_STATE=42
BATCH_SIZE=1024  # Batch size for embeddings (32=default, 256-1024 recommended for A100 80GB)

# Build command with absolute path to script
PYTHON_SCRIPT="$SCRIPT_DIR/topic_modeling_qwen.py"

# Verify script exists
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "ERROR: Python script not found at: $PYTHON_SCRIPT"
    echo "Current directory: $(pwd)"
    echo "Files in current directory:"
    ls -la
    exit 1
fi

CMD="python $PYTHON_SCRIPT"
CMD="$CMD --input $INPUT_FILE"
CMD="$CMD --output-dir $OUTPUT_DIR"
CMD="$CMD --embedding-model BAAI/bge-base-en-v1.5"
CMD="$CMD --min-cluster-size $MIN_CLUSTER_SIZE"
CMD="$CMD --random-state $RANDOM_STATE"
CMD="$CMD --batch-size $BATCH_SIZE"
CMD="$CMD --save-embeddings"
CMD="$CMD --log-level INFO"

# Add sample size if specified
if [ ! -z "$SAMPLE_SIZE" ]; then
    CMD="$CMD --sample-size $SAMPLE_SIZE"
fi

# Print command
echo "Executing command:"
echo "$CMD"
echo "=========================================="

# Run the script
$CMD

# Check exit status
EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    echo "=========================================="
    echo "Job completed successfully!"
    echo "End Time: $(date)"
    echo "Results saved to: $OUTPUT_DIR"
    echo "=========================================="
else
    echo "=========================================="
    echo "Job failed with exit code: $EXIT_CODE"
    echo "End Time: $(date)"
    echo "=========================================="
    exit $EXIT_CODE
fi