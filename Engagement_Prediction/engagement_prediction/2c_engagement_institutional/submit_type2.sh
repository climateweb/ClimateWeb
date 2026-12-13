#!/bin/bash
# submit_type2.sh — Submit Type II institutional engagement prediction jobs.
#
# Usage:
#   ./2c_engagement_institutional/submit_type2.sh --train            # Train (cpu_il, 12h, 256GB)
#   ./2c_engagement_institutional/submit_type2.sh --postprocess      # Group stats + MAE/MSE (cpu_il, 2h)
#   ./2c_engagement_institutional/submit_type2.sh --postprocess-fi   # + permutation importance (cpu_il, 8h)

WORKSPACE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data"
LOGS_DIR="$WORKSPACE/engagement_prediction/logs"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$LOGS_DIR"
echo "Logs directory: $LOGS_DIR"

if [ "$1" == "--train" ]; then
    sbatch \
        --partition=cpu_il \
        --time=12:00:00 \
        --mem=230G \
        --cpus-per-task=64 \
        --export=ALL,AG_TIME_LIMIT=39600,RUN_MODE=train \
        "$SCRIPT_DIR/run_type2.sh"
    echo "Type II training submitted (cpu_il, 12h, 256GB, 11h budget)"

elif [ "$1" == "--postprocess" ]; then
    sbatch \
        --partition=cpu_il \
        --time=02:00:00 \
        --mem=150G \
        --cpus-per-task=16 \
        --export=ALL,RUN_MODE=postprocess \
        "$SCRIPT_DIR/run_type2.sh"
    echo "Type II postprocessing submitted (cpu_il, 2h, 150GB)"

elif [ "$1" == "--postprocess-fi" ]; then
    sbatch \
        --partition=cpu_il \
        --time=08:00:00 \
        --mem=150G \
        --cpus-per-task=16 \
        --export=ALL,RUN_MODE=postprocess-fi \
        "$SCRIPT_DIR/run_type2.sh"
    echo "Type II postprocessing + feature importance submitted (cpu_il, 8h, 150GB)"

else
    echo "Usage:"
    echo "  $0 --train            Train model (12h)"
    echo "  $0 --postprocess      Group stats + MAE/MSE (2h)"
    echo "  $0 --postprocess-fi   + permutation importance (8h)"
    exit 1
fi

echo ""
echo "Monitor: squeue -u \$USER"
echo "Results: outputs/type2_institutional/"
