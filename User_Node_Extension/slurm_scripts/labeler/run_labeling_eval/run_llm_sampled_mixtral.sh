#!/bin/bash
#SBATCH --job-name=llm_labeling_eval 
#SBATCH --partition=gpu_h100_il
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=127500M
#SBATCH --time=03:30:00
#SBATCH --output=logs/labeling/llm_labeling_eval_%j.out
#SBATCH --error=logs/labeling/llm_labeling_eval_%j.err

echo "=========================================="
echo "LLM Evaluation - labeling on 800"
echo "=========================================="
echo "Start time: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "=========================================="

source .venv_tp/bin/activate
mkdir -p logs results
mkdir -p results/llm_labeling_eval

python scripts/run_llm_labeling.py \
    --model mixtral \
    --data_source parquet \
    --data_path data/user_documents/active_user_document_clean.parquet \
    --user_list results/sampled_users_hitl.txt \
    --output_dir results/llm_labeling_eval \
    --output_name labeled_users_mixtral_hitl_clean_simplified.csv

python scripts/run_llm_labeling.py \
    --model mixtral \
    --data_source parquet \
    --data_path data/user_documents/active_user_document_full_text.parquet \
    --user_list results/sampled_users_hitl.txt \
    --output_dir results/llm_labeling_eval \
    --output_name labeled_users_mixtral_hitl_full_simplified.csv

echo "=========================================="
echo "End time: $(date)"
echo "=========================================="