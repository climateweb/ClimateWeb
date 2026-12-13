#!/bin/bash
#SBATCH --job-name=llama_chunk4
#SBATCH --partition=gpu_a100_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=127500M
#SBATCH --time=00:30:00
#SBATCH --output=logs/labeling/llama_chunk4_%j.out
#SBATCH --error=logs/labeling/llama_chunk4_%j.err

echo "=========================================="
echo "Llama Chunk 4: Users 18001-24318"
echo "=========================================="
echo "Start time: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "=========================================="

source .venv_tp/bin/activate
mkdir -p logs results

python scripts/run_llm_labeling.py \
    --model llama \
    --data_source parquet \
    --data_path data/user_documents/active_user_document_clean.parquet \
    --user_list results/sampled_users.txt \
    --chunk_start 9000 \
    --chunk_end 12000 \
    --output_dir results/llm_labeling \
    --output_name labeled_users_llama_chunk4.csv

echo "=========================================="
echo "End time: $(date)"
echo "=========================================="