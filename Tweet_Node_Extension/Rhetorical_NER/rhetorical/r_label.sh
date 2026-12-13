#!/bin/bash
# --------------------------------------------------------------------------
# SLURM JOB SCRIPT: QWEN INFERENCE FOR RHETORIC MODEL
# --------------------------------------------------------------------------

# =================================================================
# 1. SLURM RESOURCE REQUESTS
# =================================================================

#SBATCH --job-name=Rhetoric_Infer 
#SBATCH --partition=gpu_h100       
#SBATCH --nodes=1                  
#SBATCH --ntasks-per-node=1        
#SBATCH --gpus-per-node=1          
#SBATCH --cpus-per-task=16 
#SBATCH --mem-per-gpu=90000mb 
#SBATCH --time=00:30:00            
#SBATCH --output=slurm-%j.out      
#SBATCH --error=slurm-%j.err       

# Change to the directory where the script was submitted
cd "$SLURM_SUBMIT_DIR"

module purge
module load devel/python/3.11.7-gnu-14.2
module load devel/cuda/12.8         

# Create and activate Python Virtual Environment (VENV)
VENV_DIR="$SLURM_SUBMIT_DIR/venv_rhetoric"
echo "Creating/Sourcing VENV at: $VENV_DIR"

if [ ! -d "$VENV_DIR" ]; then
    python -m venv $VENV_DIR
fi

source $VENV_DIR/bin/activate

# Set environment variable to target the first GPU
export CUDA_VISIBLE_DEVICES=0

ENV_FILE="$SLURM_SUBMIT_DIR/.env"

if [ -f "$ENV_FILE" ]; then
    echo "Sourcing environment variables from .env file..."
    set -a
    source "$ENV_FILE" 
    set +a
    echo "Environment variables loaded."
else
    echo "WARNING: .env file not found at $ENV_FILE. Proceeding without it."
fi

if [ -z "${HUGGING_FACE_API_KEY}" ]; then
    echo "WARNING: HUGGING_FACE_API_KEY is not set. Assuming public models."
else
    echo "Logging into Hugging Face Hub..."
    hf auth login --token $HUGGING_FACE_API_KEY
fi

python r_label.py 

deactivate
echo "Job finished."