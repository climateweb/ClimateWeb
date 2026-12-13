#!/bin/bash
#SBATCH --job-name=mixtral
#SBATCH --partition=gpu_a100_il
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=127500M
#SBATCH --time=48:00:00
#SBATCH --output=logs/labeling/mixtral_%j.out
#SBATCH --error=logs/labeling/mixtral_%j.err

echo "=========================================="
echo "Mixtral LLM Labeling Job"
echo "=========================================="
echo "Start time: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "=========================================="

source .venv_tp/bin/activate
mkdir -p logs results

python scripts/run_llm_labeling.py \
    --model mixtral \
    --data_source parquet \
    --data_path data/user_documents/active_user_document_full_text.parquet \
    --user_list results/sampled_users.txt \
    --output_dir results/labeling \
    --output_name labeled_users_mixtral.csv

echo "=========================================="
echo "End time: $(date)"
echo "=========================================="