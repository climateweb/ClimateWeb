#!/bin/bash
#SBATCH --job-name=bertopic_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --output=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/logs/slurm_gpu_%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/logs/slurm_gpu_%j.err

# ============================================
# SLURM Batch Job Script for BERTopic GPU Phase
# BwUniCluster 3.0
# ============================================
#
# This script runs Phase 2 (GPU-only):
# - Load intermediate results from CPU phase
# - Initialize QWEN 2.5 7B model on GPU
# - Generate LLM-based topic labels
# - Save final results and visualizations
#
# Prerequisites: Run submit_bertopic_cpu.sh first!
# ============================================

# Workspace directory
WORKSPACE_DIR="/pfs/work9/workspace/scratch/$USER-topic_modeling_data/topic_modeling_hpc"

# Change to workspace directory
cd "$WORKSPACE_DIR" || exit 1

# Create logs directory if it doesn't exist
mkdir -p "$WORKSPACE_DIR/logs" || {
    echo "ERROR: Could not create logs directory at $WORKSPACE_DIR/logs"
    exit 1
}

# Script directory
SCRIPT_DIR="$WORKSPACE_DIR"

# Print job information
echo "=========================================="
echo "BERTopic Phase 2: GPU LLM Labeling"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Script Directory: $SCRIPT_DIR"
echo "Current Directory: $(pwd)"
echo "Start Time: $(date)"
echo "=========================================="

# Load necessary modules
module load compiler/gnu/14.2
module load devel/python/3.11.7-gnu-14.2
module load devel/cuda/12.8

# Activate your virtual environment
# Uncomment and adjust path if using a virtual environment
# source ~/venv/bertopic_env/bin/activate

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
# Path Configuration
# ============================================

# INPUT_DIR: Path to CPU phase output directory
# *** IMPORTANT: Update this path after running CPU phase ***
# You can find this in: logs/last_cpu_output_<job_id>.txt
INPUT_DIR="/pfs/work9/workspace/scratch/$USER-topic_modeling_data/bertopic_output_YYYYMMDD_HHMMSS"

# Check if INPUT_DIR exists
if [ ! -d "$INPUT_DIR" ]; then
    echo "=========================================="
    echo "ERROR: Input directory not found!"
    echo "Expected: $INPUT_DIR"
    echo ""
    echo "Please update INPUT_DIR in this script with the"
    echo "output directory from the CPU phase."
    echo ""
    echo "Check logs/last_cpu_output_*.txt for the path."
    echo "=========================================="
    
    # Try to find the most recent CPU output
    LATEST_OUTPUT=$(ls -t "$SCRIPT_DIR/logs/last_cpu_output_"*.txt 2>/dev/null | head -1)
    if [ -f "$LATEST_OUTPUT" ]; then
        echo "Found recent CPU output path:"
        cat "$LATEST_OUTPUT"
    fi
    
    exit 1
fi

# LLM Model
LLM_MODEL="Qwen/Qwen2.5-7B-Instruct"

# Build command
PYTHON_SCRIPT="$SCRIPT_DIR/bertopic_gpu_labeling.py"

# Verify script exists
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "ERROR: Python script not found at: $PYTHON_SCRIPT"
    echo "Current directory: $(pwd)"
    echo "Files in current directory:"
    ls -la
    exit 1
fi

CMD="python $PYTHON_SCRIPT"
CMD="$CMD --input-dir $INPUT_DIR"
CMD="$CMD --llm-model $LLM_MODEL"
CMD="$CMD --log-level INFO"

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
    echo "GPU Phase completed successfully!"
    echo "End Time: $(date)"
    echo "=========================================="
    echo "Final results saved to: $INPUT_DIR"
    echo ""
    echo "Key output files:"
    echo "  - $INPUT_DIR/results/topic_info.csv"
    echo "  - $INPUT_DIR/results/document_topics.csv"
    echo "  - $INPUT_DIR/results/topic_details.json"
    echo "  - $INPUT_DIR/results/topic_visualization.html"
    echo "  - $INPUT_DIR/model_final/bertopic_model/"
    echo "=========================================="
else
    echo "=========================================="
    echo "Job failed with exit code: $EXIT_CODE"
    echo "End Time: $(date)"
    echo "=========================================="
    exit $EXIT_CODE
fi

