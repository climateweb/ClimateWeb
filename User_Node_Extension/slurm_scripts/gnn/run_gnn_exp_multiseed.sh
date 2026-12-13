#!/bin/bash

# ============================================================================
# GNN Ablation Study with Multiple Seeds
# ============================================================================
# Purpose: Systematic ablation with 5 random seeds for statistical robustness
# Runtime: ~4.5-7 hours (11 experiments × 5 seeds × ~5-8 min each)
# Usage: bash slurm_scripts/gnn/run_gnn_exp_multiseed.sh
# ============================================================================

PARTITION="gpu_a100_short"  
# options: gpu_a100_short, gpu_h100_il, gpu_a100_il, check available via 'sinfo_t_idle'

RESULTS_BASE="results/gnn/ablation_multiseed"

# ============================================================================
# MULTIPLE SEEDS (for statistical robustness)
# ============================================================================
SEEDS=(13 42 128 512 2560)  # 5 different seeds

# ============================================================================
# UNIVERSAL HYPERPARAMETERS
# ============================================================================
LEARNING_RATE="0.005"
WEIGHT_DECAY="5e-4"
EARLY_STOPPING_PATIENCE="50"
LR_SCHEDULER_PATIENCE="15"
WARMUP_EPOCHS="15"
EPOCHS="300"

# Create results directory
mkdir -p $RESULTS_BASE/logs
mkdir -p $RESULTS_BASE/aggregated

echo "=========================================="
echo "GNN ABLATION STUDY WITH MULTIPLE SEEDS"
echo "=========================================="
echo "Configuration:"
echo "  - Seeds: ${SEEDS[@]}"
echo "  - Learning Rate: $LEARNING_RATE"
echo "  - Weight Decay: $WEIGHT_DECAY"
echo "  - LR Schedule Patience: $LR_SCHEDULER_PATIENCE"
echo "  - Early Stopping Patience: $EARLY_STOPPING_PATIENCE"
echo "  - Warmup Epochs: $WARMUP_EPOCHS"
echo "  - Epochs: $EPOCHS"
echo "=========================================="
echo "Starting 11 experiments × 5 seeds = 55 total runs"
echo "Estimated completion: ~4.5-7 hours"
echo "Results directory: $RESULTS_BASE"
echo "Original results preserved in: results/gnn/ablation/"
echo "=========================================="

# ============================================================================
# EXPERIMENT 1: Baseline (2 layers, no weights)
# ============================================================================
echo ""
echo "Experiment 1/11: Baseline (GraphSAGE, 2L, 128H, no weights)"
for SEED in "${SEEDS[@]}"; do
    echo "  - Running with seed $SEED..."
    sbatch --parsable --partition=$PARTITION <<SCRIPT1
#!/bin/bash
#SBATCH --job-name=exp1_s${SEED}
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:25:00
#SBATCH --output=$RESULTS_BASE/logs/exp1_seed${SEED}_%j.out
#SBATCH --error=$RESULTS_BASE/logs/exp1_seed${SEED}_%j.err

source .venv_tp/bin/activate
cd \$SLURM_SUBMIT_DIR

python scripts/run_train_gnn.py \\
    --mode train \\
    --model-name GraphSAGE \\
    --hidden-channels 128 \\
    --num-layers 2 \\
    --dropout 0.3 \\
    --epochs $EPOCHS \\
    --learning-rate $LEARNING_RATE \\
    --weight-decay $WEIGHT_DECAY \\
    --early-stopping-patience $EARLY_STOPPING_PATIENCE \\
    --seed $SEED \\
    --run-name exp1_baseline_2L_128H_seed${SEED} \\
    --results-dir $RESULTS_BASE/exp1

echo "Experiment 1 (seed $SEED) completed: \$(date)"
SCRIPT1
    sleep 1
done

# ============================================================================
# EXPERIMENT 2: Baseline + Weights
# ============================================================================
echo "Experiment 2/11: Baseline + Gentle Weights"
for SEED in "${SEEDS[@]}"; do
    echo "  - Running with seed $SEED..."
    sbatch --parsable --partition=$PARTITION <<SCRIPT2
#!/bin/bash
#SBATCH --job-name=exp2_s${SEED}
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:25:00
#SBATCH --output=$RESULTS_BASE/logs/exp2_seed${SEED}_%j.out
#SBATCH --error=$RESULTS_BASE/logs/exp2_seed${SEED}_%j.err

source .venv_tp/bin/activate
cd \$SLURM_SUBMIT_DIR

python scripts/run_train_gnn.py \\
    --mode train \\
    --model-name GraphSAGE \\
    --hidden-channels 128 \\
    --num-layers 2 \\
    --dropout 0.3 \\
    --epochs $EPOCHS \\
    --learning-rate $LEARNING_RATE \\
    --weight-decay $WEIGHT_DECAY \\
    --early-stopping-patience $EARLY_STOPPING_PATIENCE \\
    --use-class-weights \\
    --class-weight-strategy gentle \\
    --seed $SEED \\
    --run-name exp2_baseline_2L_128H_gentle_seed${SEED} \\
    --results-dir $RESULTS_BASE/exp2

echo "Experiment 2 (seed $SEED) completed: \$(date)"
SCRIPT2
    sleep 1
done

# ============================================================================
# EXPERIMENT 3: Deep 3 Layers
# ============================================================================
echo "Experiment 3/11: DeepGraphSAGE (3L, 256H, no weights)"
for SEED in "${SEEDS[@]}"; do
    echo "  - Running with seed $SEED..."
    sbatch --parsable --partition=$PARTITION <<SCRIPT3
#!/bin/bash
#SBATCH --job-name=exp3_s${SEED}
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:25:00
#SBATCH --output=$RESULTS_BASE/logs/exp3_seed${SEED}_%j.out
#SBATCH --error=$RESULTS_BASE/logs/exp3_seed${SEED}_%j.err

source .venv_tp/bin/activate
cd \$SLURM_SUBMIT_DIR

python scripts/run_train_gnn.py \\
    --mode train \\
    --model-name DeepGraphSAGE \\
    --hidden-channels 128 \\
    --num-layers 3 \\
    --dropout 0.3 \\
    --epochs $EPOCHS \\
    --learning-rate $LEARNING_RATE \\
    --weight-decay $WEIGHT_DECAY \\
    --early-stopping-patience $EARLY_STOPPING_PATIENCE \\
    --seed $SEED \\
    --run-name exp3_deep_3L_256H_seed${SEED} \\
    --results-dir $RESULTS_BASE/exp3

echo "Experiment 3 (seed $SEED) completed: \$(date)"
SCRIPT3
    sleep 1
done

# ============================================================================
# EXPERIMENT 4: Deep 4 Layers
# ============================================================================
echo "Experiment 4/11: DeepGraphSAGE (4L, 128H, no weights) - KEY EXPERIMENT"
for SEED in "${SEEDS[@]}"; do
    echo "  - Running with seed $SEED..."
    sbatch --parsable --partition=$PARTITION <<SCRIPT4
#!/bin/bash
#SBATCH --job-name=exp4_s${SEED}
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:25:00
#SBATCH --output=$RESULTS_BASE/logs/exp4_seed${SEED}_%j.out
#SBATCH --error=$RESULTS_BASE/logs/exp4_seed${SEED}_%j.err

source .venv_tp/bin/activate
cd \$SLURM_SUBMIT_DIR

python scripts/run_train_gnn.py \\
    --mode train \\
    --model-name DeepGraphSAGE \\
    --hidden-channels 128 \\
    --num-layers 4 \\
    --dropout 0.3 \\
    --epochs $EPOCHS \\
    --learning-rate $LEARNING_RATE \\
    --weight-decay $WEIGHT_DECAY \\
    --early-stopping-patience $EARLY_STOPPING_PATIENCE \\
    --seed $SEED \\
    --run-name exp4_deep_4L_128H_seed${SEED} \\
    --results-dir $RESULTS_BASE/exp4

echo "Experiment 4 (seed $SEED) completed: \$(date)"
SCRIPT4
    sleep 1
done

# ============================================================================
# EXPERIMENT 5: Deep 5 Layers (Overfit test)
# ============================================================================
echo "Experiment 5/11: DeepGraphSAGE (5L, 128H, no weights) - Overfit test"
for SEED in "${SEEDS[@]}"; do
    echo "  - Running with seed $SEED..."
    sbatch --parsable --partition=$PARTITION <<SCRIPT5
#!/bin/bash
#SBATCH --job-name=exp5_s${SEED}
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:28:00
#SBATCH --output=$RESULTS_BASE/logs/exp5_seed${SEED}_%j.out
#SBATCH --error=$RESULTS_BASE/logs/exp5_seed${SEED}_%j.err

source .venv_tp/bin/activate
cd \$SLURM_SUBMIT_DIR

python scripts/run_train_gnn.py \\
    --mode train \\
    --model-name DeepGraphSAGE \\
    --hidden-channels 128 \\
    --num-layers 5 \\
    --dropout 0.3 \\
    --epochs $EPOCHS \\
    --learning-rate $LEARNING_RATE \\
    --weight-decay $WEIGHT_DECAY \\
    --early-stopping-patience $EARLY_STOPPING_PATIENCE \\
    --seed $SEED \\
    --run-name exp5_deep_5L_128H_seed${SEED} \\
    --results-dir $RESULTS_BASE/exp5

echo "Experiment 5 (seed $SEED) completed: \$(date)"
SCRIPT5
    sleep 1
done

# ============================================================================
# EXPERIMENT 6: Deep 4L, 256H (Depth vs Capacity)
# ============================================================================
echo "Experiment 6/11: DeepGraphSAGE (4L, 256H) - Depth vs Capacity"
for SEED in "${SEEDS[@]}"; do
    echo "  - Running with seed $SEED..."
    sbatch --parsable --partition=$PARTITION <<SCRIPT6
#!/bin/bash
#SBATCH --job-name=exp6_s${SEED}
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:25:00
#SBATCH --output=$RESULTS_BASE/logs/exp6_seed${SEED}_%j.out
#SBATCH --error=$RESULTS_BASE/logs/exp6_seed${SEED}_%j.err

source .venv_tp/bin/activate
cd \$SLURM_SUBMIT_DIR

python scripts/run_train_gnn.py \\
    --mode train \\
    --model-name DeepGraphSAGE \\
    --hidden-channels 256 \\
    --num-layers 4 \\
    --dropout 0.3 \\
    --epochs $EPOCHS \\
    --learning-rate $LEARNING_RATE \\
    --weight-decay $WEIGHT_DECAY \\
    --early-stopping-patience $EARLY_STOPPING_PATIENCE \\
    --seed $SEED \\
    --run-name exp6_deep_4L_256H_seed${SEED} \\
    --results-dir $RESULTS_BASE/exp6

echo "Experiment 6 (seed $SEED) completed: \$(date)"
SCRIPT6
    sleep 1
done

# ============================================================================
# EXPERIMENT 7: Deep 4L + Weights
# ============================================================================
echo "Experiment 7/11: DeepGraphSAGE (4L, 128H, gentle weights)"
for SEED in "${SEEDS[@]}"; do
    echo "  - Running with seed $SEED..."
    sbatch --parsable --partition=$PARTITION <<SCRIPT7
#!/bin/bash
#SBATCH --job-name=exp7_s${SEED}
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:25:00
#SBATCH --output=$RESULTS_BASE/logs/exp7_seed${SEED}_%j.out
#SBATCH --error=$RESULTS_BASE/logs/exp7_seed${SEED}_%j.err

source .venv_tp/bin/activate
cd \$SLURM_SUBMIT_DIR

python scripts/run_train_gnn.py \\
    --mode train \\
    --model-name DeepGraphSAGE \\
    --hidden-channels 128 \\
    --num-layers 4 \\
    --dropout 0.3 \\
    --epochs $EPOCHS \\
    --learning-rate $LEARNING_RATE \\
    --weight-decay $WEIGHT_DECAY \\
    --early-stopping-patience $EARLY_STOPPING_PATIENCE \\
    --use-class-weights \\
    --class-weight-strategy gentle \\
    --seed $SEED \\
    --run-name exp7_deep_4L_128H_gentle_seed${SEED} \\
    --results-dir $RESULTS_BASE/exp7

echo "Experiment 7 (seed $SEED) completed: \$(date)"
SCRIPT7
    sleep 1
done

# ============================================================================
# EXPERIMENT 8: Higher Capacity with 384 Channel (Overfit test)
# ============================================================================
echo "Experiment 8/11: DeepGraphSAGE (4L, 384H, no weights) - Capacity test"
for SEED in "${SEEDS[@]}"; do
    echo "  - Running with seed $SEED..."
    sbatch --parsable --partition=$PARTITION <<SCRIPT8
#!/bin/bash
#SBATCH --job-name=exp8_s${SEED}
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:28:00
#SBATCH --output=$RESULTS_BASE/logs/exp8_seed${SEED}_%j.out
#SBATCH --error=$RESULTS_BASE/logs/exp8_seed${SEED}_%j.err

source .venv_tp/bin/activate
cd \$SLURM_SUBMIT_DIR

python scripts/run_train_gnn.py \\
    --mode train \\
    --model-name DeepGraphSAGE \\
    --hidden-channels 384 \\
    --num-layers 4 \\
    --dropout 0.3 \\
    --epochs $EPOCHS \\
    --learning-rate $LEARNING_RATE \\
    --weight-decay $WEIGHT_DECAY \\
    --early-stopping-patience $EARLY_STOPPING_PATIENCE \\
    --seed $SEED \\
    --run-name exp8_deep_4L_384H_seed${SEED} \\
    --results-dir $RESULTS_BASE/exp8

echo "Experiment 8 (seed $SEED) completed: \$(date)"
SCRIPT8
    sleep 1
done

# ============================================================================
# EXPERIMENT 9: Lower Dropout (Regularization test)
# ============================================================================
echo "Experiment 9/11: DeepGraphSAGE (4L, 128H, dropout 0.2) - Regularization test"
for SEED in "${SEEDS[@]}"; do
    echo "  - Running with seed $SEED..."
    sbatch --parsable --partition=$PARTITION <<SCRIPT9
#!/bin/bash
#SBATCH --job-name=exp9_s${SEED}
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:25:00
#SBATCH --output=$RESULTS_BASE/logs/exp9_seed${SEED}_%j.out
#SBATCH --error=$RESULTS_BASE/logs/exp9_seed${SEED}_%j.err

source .venv_tp/bin/activate
cd \$SLURM_SUBMIT_DIR

python scripts/run_train_gnn.py \\
    --mode train \\
    --model-name DeepGraphSAGE \\
    --hidden-channels 128 \\
    --num-layers 4 \\
    --dropout 0.2 \\
    --epochs $EPOCHS \\
    --learning-rate $LEARNING_RATE \\
    --weight-decay $WEIGHT_DECAY \\
    --early-stopping-patience $EARLY_STOPPING_PATIENCE \\
    --seed $SEED \\
    --run-name exp9_deep_4L_128H_drop02_seed${SEED} \\
    --results-dir $RESULTS_BASE/exp9

echo "Experiment 9 (seed $SEED) completed: \$(date)"
SCRIPT9
    sleep 1
done

# ============================================================================
# EXPERIMENT 10: Higher Dropout (Regularization test)
# ============================================================================
echo "Experiment 10/11: DeepGraphSAGE (4L, 128H, dropout 0.4) - Higher regularization test"
for SEED in "${SEEDS[@]}"; do
    echo "  - Running with seed $SEED..."
    sbatch --parsable --partition=$PARTITION <<SCRIPT10
#!/bin/bash
#SBATCH --job-name=exp10_s${SEED}
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:25:00
#SBATCH --output=$RESULTS_BASE/logs/exp10_seed${SEED}_%j.out
#SBATCH --error=$RESULTS_BASE/logs/exp10_seed${SEED}_%j.err

source .venv_tp/bin/activate
cd \$SLURM_SUBMIT_DIR

python scripts/run_train_gnn.py \\
    --mode train \\
    --model-name DeepGraphSAGE \\
    --hidden-channels 128 \\
    --num-layers 4 \\
    --dropout 0.4 \\
    --epochs $EPOCHS \\
    --learning-rate $LEARNING_RATE \\
    --weight-decay $WEIGHT_DECAY \\
    --early-stopping-patience $EARLY_STOPPING_PATIENCE \\
    --seed $SEED \\
    --run-name exp10_deep_4L_128H_drop04_seed${SEED} \\
    --results-dir $RESULTS_BASE/exp10

echo "Experiment 10 (seed $SEED) completed: \$(date)"
SCRIPT10
    sleep 1
done

# ============================================================================
# EXPERIMENT 11: Max Aggregation (Aggregate function test)
# ============================================================================
echo "Experiment 11/11: DeepGraphSAGE (4L, 128H, aggr max) - Aggregation test"
for SEED in "${SEEDS[@]}"; do
    echo "  - Running with seed $SEED..."
    sbatch --parsable --partition=$PARTITION <<SCRIPT11
#!/bin/bash
#SBATCH --job-name=exp11_s${SEED}
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:25:00
#SBATCH --output=$RESULTS_BASE/logs/exp11_seed${SEED}_%j.out
#SBATCH --error=$RESULTS_BASE/logs/exp11_seed${SEED}_%j.err

source .venv_tp/bin/activate
cd \$SLURM_SUBMIT_DIR

python scripts/run_train_gnn.py \\
    --mode train \\
    --model-name DeepGraphSAGE \\
    --hidden-channels 128 \\
    --num-layers 4 \\
    --dropout 0.3 \\
    --aggr max \\
    --epochs $EPOCHS \\
    --learning-rate $LEARNING_RATE \\
    --weight-decay $WEIGHT_DECAY \\
    --early-stopping-patience $EARLY_STOPPING_PATIENCE \\
    --seed $SEED \\
    --run-name exp11_deep_4L_128H_aggmax_seed${SEED} \\
    --results-dir $RESULTS_BASE/exp11

echo "Experiment 11 (seed $SEED) completed: \$(date)"
SCRIPT11
    sleep 1
done

echo ""
echo "=========================================="
echo "ALL 55 EXPERIMENTS SUBMITTED! (11 configs × 5 seeds)"
echo "=========================================="
echo "Monitor with: squeue -u \$USER"
echo "Check queue: squeue --start -u \$USER"
echo ""
echo "Results directory structure:"
echo "  $RESULTS_BASE/exp{1-11}/"
echo "    ├── checkpoints/"
echo "    ├── logs/"
echo "    └── metrics/"
echo ""
echo "After completion, run aggregation script:"
echo "  python scripts/aggregate_multiseed_results.py --results-dir $RESULTS_BASE"
echo "=========================================="