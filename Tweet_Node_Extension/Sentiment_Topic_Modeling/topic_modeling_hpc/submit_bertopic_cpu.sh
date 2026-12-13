#!/bin/bash
#SBATCH --job-name=bertopic_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=350G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
# Partition: Comment out or change based on your cluster's available partitions
# Run 'sinfo' to see available partitions on your cluster
#SBATCH --partition=cpu
#SBATCH --output=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/logs/slurm_cpu_%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/logs/slurm_cpu_%j.err

# ============================================
# SLURM Batch Job Script for BERTopic CPU Phase
# BwUniCluster 3.0
# ============================================
#
# This script runs Phase 1 (CPU-only):
# - Data loading and preprocessing
# - Embedding computation
# - UMAP dimensionality reduction
# - HDBSCAN clustering
# - Basic representation (KeyBERT + MMR)
#
# After completion, run submit_bertopic_gpu.sh for LLM labeling
# ============================================

# Workspace directory (where logs and output will be stored)
WORKSPACE_DIR="/pfs/work9/workspace/scratch/$USER-topic_modeling_data/topic_modeling_hpc"

# Change to workspace directory
cd "$WORKSPACE_DIR" || exit 1

# Create logs directory if it doesn't exist
mkdir -p "$WORKSPACE_DIR/logs" || {
    echo "ERROR: Could not create logs directory at $WORKSPACE_DIR/logs"
    exit 1
}

# Script directory (where Python scripts are located)
SCRIPT_DIR="$WORKSPACE_DIR"

# Print job information
echo "=========================================="
echo "BERTopic Phase 1: CPU Processing"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory: $SLURM_MEM_PER_NODE MB"
echo "Script Directory: $SCRIPT_DIR"
echo "Current Directory: $(pwd)"
echo "Start Time: $(date)"
echo "=========================================="

# Load necessary modules (CPU-only, no CUDA needed)
module load compiler/gnu/14.2
module load devel/python/3.11.7-gnu-14.2

# Activate your virtual environment
# Uncomment and adjust path if using a virtual environment
# source ~/venv/bertopic_env/bin/activate

# Set environment variables for CPU optimization (AMD EPYC 96-core)
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-96}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-96}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK:-96}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-96}
export NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-96}
export VECLIB_MAXIMUM_THREADS=${SLURM_CPUS_PER_TASK:-96}
export TOKENIZERS_PARALLELISM=false

# OpenMP optimization for AMD EPYC
export OMP_PROC_BIND=spread
export OMP_PLACES=threads
export GOMP_CPU_AFFINITY="0-95"

# Print environment information
echo "Python version: $(python --version 2>&1)"
echo "Python path: $(which python)"
echo "OMP_NUM_THREADS: $OMP_NUM_THREADS"
echo "=========================================="

# ============================================
# Path Configuration
# ============================================

# INPUT_FILE: Path to your input CSV file on HPC
INPUT_FILE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data/tweet_attributes_final_by_Nash.csv"

# OUTPUT_DIR: Will be created in the workspace (shared between CPU and GPU phases)
OUTPUT_DIR="/pfs/work9/workspace/scratch/$USER-topic_modeling_data/bertopic_output_$(date +%Y%m%d_%H%M%S)"

# Parameters
SAMPLE_SIZE=""  # Leave empty for full dataset, or set to number (e.g., 10000)
MIN_CLUSTER_SIZE=100
RANDOM_STATE=42
BATCH_SIZE=1024  # High-RAM CPU batch size (AMD EPYC with 384GB RAM)

# Build command with absolute path to script
PYTHON_SCRIPT="$SCRIPT_DIR/bertopic_cpu.py"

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
    echo "CPU Phase completed successfully!"
    echo "End Time: $(date)"
    echo "Results saved to: $OUTPUT_DIR"
    echo ""
    echo "=========================================="
    echo "NEXT STEP: Run GPU phase for LLM labeling"
    echo "=========================================="
    echo "Edit submit_bertopic_gpu.sh and set:"
    echo "  INPUT_DIR=\"$OUTPUT_DIR\""
    echo ""
    echo "Then submit: sbatch submit_bertopic_gpu.sh"
    echo "=========================================="
    
    # Save output directory path for GPU phase
    echo "$OUTPUT_DIR" > "$SCRIPT_DIR/logs/last_cpu_output_${SLURM_JOB_ID}.txt"
else
    echo "=========================================="
    echo "Job failed with exit code: $EXIT_CODE"
    echo "End Time: $(date)"
    echo "=========================================="
    exit $EXIT_CODE
fi

