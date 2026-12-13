#!/bin/bash
#SBATCH --job-name=recover_model_docs
#SBATCH --partition=dev_gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:15:00
#SBATCH --output=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_top10keywords/logs/slurm_%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_top10keywords/logs/slurm_%j.err

echo "Starting recovery with model docs at $(date)"

# Load modules
module purge
module load compiler/gnu/14.2
module load devel/cuda/12.8

# Activate environment
source ~/venv/bertopic_env/bin/activate

# Run recovery
cd /pfs/work9/workspace/scratch/${USER}-topic_modeling_data/topic_modeling_hpc/llm_topic_reduction

python recover_with_model_docs.py

echo "Recovery completed at $(date)"
