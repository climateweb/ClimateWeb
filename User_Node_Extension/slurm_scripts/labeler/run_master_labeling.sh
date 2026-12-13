#!/bin/bash
# run_master_labeling.sh - Master script to submit all LLM labeling jobs sequentially
# 
# Usage:
#   bash slurm_scripts/labeler/run_master_labeling.sh qwen      # Submit all Qwen chunks
#   bash slurm_scripts/labeler/run_master_labeling.sh mixtral   # Submit all Mixtral chunks
#   bash slurm_scripts/labeler/run_master_labeling.sh llama     # Submit all Llama chunks on the same group of users

set -e

MODEL=$1

if [ -z "$MODEL" ]; then
    echo "Usage: bash slurm_scripts/labeler/run_master_labeling.sh [qwen|mixtral|llama]"
    exit 1
fi

mkdir -p logs results

echo "=========================================="
echo "LLM LABELING - SEQUENTIAL JOB SUBMISSION"
echo "=========================================="
echo "Model: $MODEL"
echo "Partition: gpu_a100_short"
echo "Start time: $(date)"
echo "=========================================="

if [ "$MODEL" == "qwen" ]; then
    echo ""
    echo "Submitting Qwen Chunks (7 jobs, sequential on gpu_a100_short)"
    echo "------------------------------------------"
    
    # Job 1: Chunk 1
    echo "Job 1: Chunk 1"
    JOB1=$(sbatch slurm_scripts/labeler/run_model_labeling/run_qwen_chunk1.sh | awk '{print $4}')
    echo "  Job ID: $JOB1"
    
    # Job 2: Chunk 2 
    echo "Job 2: Chunk 2"
    JOB2=$(sbatch --dependency=afterok:$JOB1 slurm_scripts/labeler/run_model_labeling/run_qwen_chunk2.sh | awk '{print $4}')
    echo "  Job ID: $JOB2 (starts after $JOB1)"
    
    # Job 3: Chunk 3
    echo "Job 3: Chunk 3"
    JOB3=$(sbatch --dependency=afterok:$JOB2 slurm_scripts/labeler/run_model_labeling/run_qwen_chunk3.sh | awk '{print $4}')
    echo "  Job ID: $JOB3 (starts after $JOB2)"
    
    # Job 4: Chunk 4
    echo "Job 4: Chunk 4"
    JOB4=$(sbatch --dependency=afterok:$JOB3 slurm_scripts/labeler/run_model_labeling/run_qwen_chunk4.sh | awk '{print $4}')
    echo "  Job ID: $JOB4 (starts after $JOB3)"

    # Job 5: Chunk 5
    echo "Job 5: Chunk 5"
    JOB5=$(sbatch --dependency=afterok:$JOB4 slurm_scripts/labeler/run_model_labeling/run_qwen_chunk5.sh | awk '{print $4}')
    echo "  Job ID: $JOB5 (starts after $JOB4)"

    # Job 6: Chunk 6
    echo "Job 6: Chunk 6"
    JOB6=$(sbatch --dependency=afterok:$JOB5 slurm_scripts/labeler/run_model_labeling/run_qwen_chunk6.sh | awk '{print $4}')
    echo "  Job ID: $JOB6 (starts after $JOB5)"
    
    # Job 7: Chunk 7
    echo "Job 7: Chunk 7"
    JOB7=$(sbatch --dependency=afterok:$JOB6 slurm_scripts/labeler/run_model_labeling/run_qwen_chunk7.sh | awk '{print $4}')
    echo "  Job ID: $JOB7 (starts after $JOB6)"
    
    # # Job 8: Chunk 8
    # echo "Job 8: Chunk 8"
    # JOB8=$(sbatch --dependency=afterok:$JOB7 slurm_scripts/labeler/run_model_labeling/run_qwen_chunk8.sh | awk '{print $4}')
    # echo "  Job ID: $JOB8 (starts after $JOB7)"
    
    echo ""
    echo "=========================================="
    echo "All Qwen jobs submitted!"
    echo "=========================================="
    echo "Job chain: $JOB1 → $JOB2 → $JOB3 → $JOB4 → $JOB5 → $JOB6 → $JOB7 → $JOB8"
    echo ""
    echo "Monitor progress:"
    echo "  squeue -u \$USER"
    echo ""
    echo "After all jobs complete, merge results:"
    echo "  python scripts/llm_labeling_helper.py --model qwen"
    
elif [ "$MODEL" == "mixtral" ]; then
    echo ""
    echo "Submitting Mixtral Chunks (4 jobs, sequential on gpu_a100_il)"
    echo "------------------------------------------"
    
    echo "Job 1: Chunk 1"
    JOB1=$(sbatch slurm_scripts/labeler/run_model_labeling/run_mixtral.sh | awk '{print $4}')
    echo "  Job ID: $JOB1"
    
    echo ""
    echo "=========================================="
    echo "Mixtral job submitted!"
    echo "=========================================="
    echo ""
    echo "Monitor progress:"
    echo "  squeue -u \$USER"
    echo ""


elif [ "$MODEL" == "llama" ]; then
    echo ""
    echo "Submitting Llama Chunks (4 jobs, sequential on gpu_a100_short)"
    echo "------------------------------------------"
    
    # Job 1: Chunk 1
    echo "Job 1: Chunk 1"
    JOB1=$(sbatch slurm_scripts/labeler/run_model_labeling/run_llama_chunk1.sh | awk '{print $4}')
    echo "  Job ID: $JOB1"
    
    # Job 2: Chunk 2
    echo "Job 2: Chunk 2"
    JOB2=$(sbatch --dependency=afterok:$JOB1 slurm_scripts/labeler/run_model_labeling/run_llama_chunk2.sh | awk '{print $4}')
    echo "  Job ID: $JOB2 (starts after $JOB1)"
    
    # Job 3: Chunk 3
    echo "Job 3: Chunk 3)"
    JOB3=$(sbatch --dependency=afterok:$JOB2 slurm_scripts/labeler/run_model_labeling/run_llama_chunk3.sh | awk '{print $4}')
    echo "  Job ID: $JOB3 (starts after $JOB2)"
    
    # Job 4: Chunk 4
    echo "Job 4: Chunk 4"
    JOB4=$(sbatch --dependency=afterok:$JOB3 slurm_scripts/labeler/run_model_labeling/run_llama_chunk4.sh | awk '{print $4}')
    echo "  Job ID: $JOB4 (starts after $JOB3)"

    # Job 5: Chunk 5
    echo "Job 5: Chunk 5"
    JOB5=$(sbatch --dependency=afterok:$JOB4 slurm_scripts/labeler/run_model_labeling/run_llama_chunk5.sh | awk '{print $4}')
    echo "  Job ID: $JOB5 (starts after $JOB4)"

    # Job 6: Chunk 6
    echo "Job 6: Chunk 6"
    JOB6=$(sbatch --dependency=afterok:$JOB5 slurm_scripts/labeler/run_model_labeling/run_llama_chunk6.sh | awk '{print $4}')
    echo "  Job ID: $JOB6 (starts after $JOB5)"

    # Job 7: Chunk 7
    echo "Job 7: Chunk 7"
    JOB7=$(sbatch --dependency=afterok:$JOB6 slurm_scripts/labeler/run_model_labeling/run_llama_chunk7.sh | awk '{print $4}')
    echo "  Job ID: $JOB7 (starts after $JOB6)"

    # # Job 8: Chunk 8
    # echo "Job 8: Chunk 8"
    # JOB8=$(sbatch --dependency=afterok:$JOB7 slurm_scripts/labeler/run_model_labeling/run_llama_chunk8.sh | awk '{print $4}')
    # echo "  Job ID: $JOB8 (starts after $JOB7)"
    
    echo ""
    echo "=========================================="
    echo "All Llama jobs submitted!"
    echo "=========================================="
    echo "Job chain: $JOB1 → $JOB2 → $JOB3 → $JOB4 → $JOB5 → $JOB6 → $JOB7 → $JOB8"
    echo ""
    echo "Monitor progress:"
    echo "  squeue -u \$USER"
    echo ""
    echo "After all jobs complete, merge results:"
    echo "  python scripts/llm_labeling_helper.py --model llama"
    
else
    echo "ERROR: Unknown model '$MODEL'"
    echo "Usage: bash slurm_scripts/run_master_labeling.sh [qwen|mixtral|llama]"
    exit 1
fi

echo ""
echo "=========================================="
echo "Checkpoint files will be saved every 1000 users in:"
echo "  results/llm_labeling/checkpoint_labeled_users_*_1000.csv"
echo "  results/llm_labeling/checkpoint_labeled_users_*_2000.csv"
echo "  ..."
echo "=========================================="