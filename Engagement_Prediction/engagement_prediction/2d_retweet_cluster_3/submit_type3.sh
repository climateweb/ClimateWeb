#!/bin/bash
# submit_type3.sh — Submit Type III citizen engagement prediction jobs.
#
# Usage:
#   ./2d_retweet_cluster_3/submit_type3.sh --train            # Train (cpu_il, 12h, 256GB)
#   ./2d_retweet_cluster_3/submit_type3.sh --postprocess      # Group stats + MAE/MSE (cpu_il, 2h)
#   ./2d_retweet_cluster_3/submit_type3.sh --postprocess-fi   # + permutation importance (cpu_il, 8h)

WORKSPACE="${SLURM_SUBMIT_DIR:-$PWD}"
LOGS_DIR="$WORKSPACE/logs"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# mkdir -p "$LOGS_DIR"
echo "Logs directory: $LOGS_DIR"

if [ "$1" == "--train" ]; then
    sbatch \
        --partition=cpu_il \
        --time=12:00:00 \
        --mem=230G \
        --cpus-per-task=64 \
        --export=ALL,AG_TIME_LIMIT=39600,RUN_MODE=train \
        --output="$LOGS_DIR/slurm-%j.out" \
        --error="$LOGS_DIR/slurm-%j.err" \
        "$SCRIPT_DIR/run_type3.sh"
    echo "Type III training submitted (cpu_il, 12h, 256GB, 11h budget)"

elif [ "$1" == "--postprocess" ]; then
    sbatch \
        --partition=cpu_il \
        --time=02:00:00 \
        --mem=150G \
        --cpus-per-task=16 \
        --export=ALL,RUN_MODE=postprocess \
        --output="$LOGS_DIR/slurm-%j.out" \
        --error="$LOGS_DIR/slurm-%j.err" \
        "$SCRIPT_DIR/run_type3.sh"
    echo "Type III postprocessing submitted (cpu_il, 2h, 150GB)"

elif [ "$1" == "--postprocess-fi" ]; then
    sbatch \
        --partition=cpu_il \
        --time=20:00:00 \
        --mem=150G \
        --cpus-per-task=16 \
        --export=ALL,RUN_MODE=postprocess-fi \
        --output="$LOGS_DIR/slurm-%j.out" \
        --error="$LOGS_DIR/slurm-%j.err" \
        "$SCRIPT_DIR/run_type3.sh"
    echo "Type III postprocessing + feature importance submitted (cpu_il, 20h, 150GB)"

else
    echo "Usage:"
    echo "  $0 --train            Train model (12h)"
    echo "  $0 --postprocess      Group stats + MAE/MSE (2h)"
    echo "  $0 --postprocess-fi   + permutation importance (20h)"
    exit 1
fi

echo ""
echo "Monitor: squeue -u \$USER"
echo "Results: outputs/type3_citizen/"
