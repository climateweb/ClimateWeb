#!/bin/bash
#SBATCH --job-name=recover_topic_model
#SBATCH --partition=dev_gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

# Recovery script - only runs the final c-TF-IDF update
# Should complete in < 5 minutes

# Load modules
module purge
module load compiler/gnu/14.2
module load devel/cuda/12.8

# Activate environment
source ~/venv/bertopic_env/bin/activate

# Paths (adjust as needed)
WORK_DIR="/pfs/work9/workspace/scratch/${USER}-topic_modeling_data"
OUTPUT_DIR="${WORK_DIR}/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_top10keywords"
# Use the FILTERED documents from exp15 (2.27M English tweets that match the model)
DOCUMENTS="${WORK_DIR}/topic_modeling_hpc/experiments/exp15_ctfidf_020_emb_075/results/document_topics.csv"

# Create logs directory
mkdir -p logs

echo "Starting recovery at $(date)"
echo "Output directory: ${OUTPUT_DIR}"

python recover_final_model.py \
    --output-dir "${OUTPUT_DIR}" \
    --documents "${DOCUMENTS}" \
    --text-column "text" \
    --target-topics 50

echo "Recovery completed at $(date)"
