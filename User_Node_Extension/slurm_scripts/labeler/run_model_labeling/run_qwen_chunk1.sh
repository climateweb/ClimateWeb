#!/bin/bash
#SBATCH --job-name=qwen_chunk1
#SBATCH --partition=gpu_a100_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=127500M
#SBATCH --time=00:30:00
#SBATCH --output=logs/labeling/qwen_chunk1_%j.out
#SBATCH --error=logs/labeling/qwen_chunk1_%j.err

echo "=========================================="
echo "Qwen Chunk 1"
echo "=========================================="
echo "Start time: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "=========================================="

# Activate environment
source .venv_tp/bin/activate

# Create logs and results directories if they don't exist
mkdir -p logs results

# Run labeling
# Note: We need to rerun LLM labeling due to revise the definition, and we adjusted to include user_list argument for consistency
# If it is the first running, we can remove the --user_list argument
python scripts/run_llm_labeling.py \
    --model qwen \
    --data_source parquet \
    --data_path data/user_documents/active_user_document_clean.parquet \
    --user_list results/sampled_users.txt \
    --chunk_start 0 \
    --chunk_end 3000 \
    --output_dir results/llm_labeling \
    --output_name labeled_users_qwen_chunk1.csv

echo "=========================================="
echo "End time: $(date)"
echo "=========================================="