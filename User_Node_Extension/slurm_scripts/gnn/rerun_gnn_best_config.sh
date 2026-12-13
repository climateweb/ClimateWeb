#!/bin/bash

################################################################################
# LR Sweep for Final Best Model (Exp 7)
# 
# Purpose: Fine-tune learning rate for DeepGraphSAGE 4L 128H with gentle weights
# Configuration: 4 LRs × 5 seeds = 20 runs (all parallel)
# Partition: gpu_a100_short (30 min limit)
# Expected runtime: ~30-40 minutes total
# Usage: bash slurm_scripts/gnn/rerun_gnn_best_config.sh
################################################################################

echo "========================================================================"
echo "LR Sweep for Final Model (Exp 7)"
echo "========================================================================"
echo "Model: DeepGraphSAGE 4L 128H dropout=0.3 + gentle weights"
echo "Learning Rates: 0.0001, 0.001, 0.005, 0.01"
echo "Seeds per LR: 13, 42, 100, 512, 2026"
echo "Total experiments: 4 LRs × 5 seeds = 20 runs"
echo "========================================================================"
echo ""

# ============================================================================
# Configuration
# ============================================================================

RESULTS_DIR="results/gnn/lr_sweep_exp7"
SEEDS=(13 42 128 512 2560)
LEARNING_RATES=(0.0001 0.001 0.005 0.01)

# Model configuration (Exp 7 - Final Best Model)
MODEL_NAME="DeepGraphSAGE"
NUM_LAYERS="4"
HIDDEN_CHANNELS="128"
DROPOUT="0.3"
CLASS_WEIGHTS="gentle"
EPOCHS="300"
EARLY_STOPPING_PATIENCE="50"
LR_SCHEDULER_PATIENCE="15"
WEIGHT_DECAY="5e-4"

# SLURM configuration
PARTITION="gpu_a100_short"
TIME="00:30:00"
MEM="100G"
CPUS="24"

# ============================================================================
# Setup
# ============================================================================

# Create directory structure
mkdir -p ${RESULTS_DIR}/slurm_logs

for LR in "${LEARNING_RATES[@]}"; do
    LR_DIR="${RESULTS_DIR}/lr_${LR}"
    mkdir -p ${LR_DIR}/checkpoints
    mkdir -p ${LR_DIR}/logs
    mkdir -p ${LR_DIR}/metrics
done

echo "Directory structure created at: ${RESULTS_DIR}"
echo ""

# ============================================================================
# Submit Jobs
# ============================================================================

echo "Submitting 20 parallel jobs..."
echo ""

TOTAL_JOBS=0
declare -a JOB_IDS

for LR in "${LEARNING_RATES[@]}"; do
    LR_DIR="${RESULTS_DIR}/lr_${LR}"
    
    for SEED in "${SEEDS[@]}"; do
        # Job configuration
        JOB_NAME="lr${LR}_s${SEED}"
        RUN_NAME="lr_${LR}_seed${SEED}"
        
        # Log files
        STDOUT_LOG="${RESULTS_DIR}/slurm_logs/${JOB_NAME}_%j.out"
        STDERR_LOG="${RESULTS_DIR}/slurm_logs/${JOB_NAME}_%j.err"
        
        # Submit job
        JOB_ID=$(sbatch --parsable \
            --job-name="${JOB_NAME}" \
            --partition="${PARTITION}" \
            --nodes=1 \
            --ntasks=1 \
            --cpus-per-task=${CPUS} \
            --gres=gpu:1 \
            --mem=${MEM} \
            --time=${TIME} \
            --output="${STDOUT_LOG}" \
            --error="${STDERR_LOG}" \
            --wrap="
                set -e
                
                # Module loading
                module purge
                module load devel/python/3.11.7-gnu-14.2
                module load devel/cuda/12.8
                
                # Environment activation
                source .venv_tp/bin/activate
                
                # Navigate to project directory
                cd \${SLURM_SUBMIT_DIR}
                
                # Job header
                echo '=================================================='
                echo 'LR Sweep Job: ${JOB_NAME}'
                echo '=================================================='
                echo 'Job ID:        '\${SLURM_JOB_ID}
                echo 'Node:          '\${SLURM_NODELIST}
                echo 'Learning Rate: ${LR}'
                echo 'Seed:          ${SEED}'
                echo 'Start Time:    '\$(date)
                echo '=================================================='
                echo ''
                
                # Run training
                python scripts/run_train_gnn.py \\
                    --mode train \\
                    --model-name ${MODEL_NAME} \\
                    --num-layers ${NUM_LAYERS} \\
                    --hidden-channels ${HIDDEN_CHANNELS} \\
                    --dropout ${DROPOUT} \\
                    --use-class-weights \\
                    --class-weight-strategy gentle \\
                    --learning-rate ${LR} \\
                    --weight-decay ${WEIGHT_DECAY} \\
                    --epochs ${EPOCHS} \\
                    --early-stopping-patience ${EARLY_STOPPING_PATIENCE} \\
                    --seed ${SEED} \\
                    --run-name ${RUN_NAME} \\
                    --results-dir ${LR_DIR} \\
                    --skip-neo4j-writeback
                
                EXIT_CODE=\$?
                
                # Job footer
                echo ''
                echo '=================================================='
                echo 'Job Status:    '\$([ \${EXIT_CODE} -eq 0 ] && echo 'SUCCESS' || echo 'FAILED')
                echo 'Exit Code:     '\${EXIT_CODE}
                echo 'End Time:      '\$(date)
                echo 'Duration:      '\${SECONDS}' seconds'
                echo '=================================================='
                
                exit \${EXIT_CODE}
            ")
        
        JOB_IDS+=("${JOB_ID}")
        TOTAL_JOBS=$((TOTAL_JOBS + 1))
        
        # Print submission confirmation
        printf "[%2d/20] Job %-8s | LR=%-7s | Seed=%-4s\n" \
            "${TOTAL_JOBS}" "${JOB_ID}" "${LR}" "${SEED}"
    done
done

# ============================================================================
# Summary
# ============================================================================

echo ""
echo "========================================================================"
echo "Submission Complete"
echo "========================================================================"
echo "Total jobs submitted: ${TOTAL_JOBS}"
echo "Job IDs: ${JOB_IDS[@]}"
echo ""
echo "Results directory:"
echo "  ${RESULTS_DIR}/"
echo ""
echo "Monitoring commands:"
echo "  squeue -u \$USER"
echo "  squeue -u \$USER | grep -E 'lr0\\.'"
echo "  watch -n 5 'squeue -u \$USER | grep -E \"lr0\\.\"'"
echo ""
echo "Check logs:"
echo "  ls ${RESULTS_DIR}/slurm_logs/"
echo "  tail -f ${RESULTS_DIR}/slurm_logs/lr*_s13_*.out"
echo ""
echo "Expected completion: ~30-40 minutes (all jobs run in parallel)"
echo "========================================================================"