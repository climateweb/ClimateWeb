#!/bin/bash
# submit.sh — Use this instead of calling sbatch directly.
#
# Usage:
#   ./submit.sh                  (test:          gpu_a100_short, 30 min,  preset=medium)
#   ./submit.sh --preprocess-v2  (preprocess v2: gpu_a100_short, 30 min,  generate splits_v2/)
#   ./submit.sh --improve 1      (improve phase: gpu_a100_short, 30 min,  improve.py phase 1)
#   ./submit.sh --improve 2      (improve phase: gpu_a100_short, 30 min,  improve.py phase 2)
#   ./submit.sh --improve 4b     (improve phase: gpu_a100_short, 30 min,  improve.py phase 4B embeddings)
#   ./submit.sh --improve 7      (improve phase: gpu_a100_short, 30 min,  improve.py phase 7 hurdle)
#   ./submit.sh --phase5-cpu     (final run:     cpu_il,         12 h,    improve.py phase 5 → outputs/improve_p5/)
#   ./submit.sh --phase5-recover (recover only:  cpu_il,         2 h,     evaluate/export from saved outputs/improve_p5/)
#   ./submit.sh --phase6         (TFM benchmark: gpu_a100_il,    8 h,     improve.py phase 6 → outputs/improve_p6/)
#
# Why this exists:
#   #SBATCH --output paths must exist BEFORE the job starts.
#   This script creates the logs directory first, then submits.

WORKSPACE="${SLURM_SUBMIT_DIR:-$PWD}"
LOGS_DIR="$WORKSPACE/logs"

# Ensure log directory exists before SLURM tries to write to it
mkdir -p "$LOGS_DIR"
echo "✓ Logs directory ready: $LOGS_DIR"

if [ "$1" == "--preprocess-v2" ]; then
    sbatch \
        --partition=gpu_a100_short \
        --gres=gpu:1 \
        --time=00:30:00 \
        --export=ALL,AG_PREPROCESS_V2=1 \
        --output="$LOGS_DIR/slurm-%j.out" \
        --error="$LOGS_DIR/slurm-%j.err" \
        run_improve.sh
    echo "✓ Preprocess-v2 submitted  (gpu_a100_short, 30min → outputs/splits_v2/)"

elif [ "$1" == "--phase6" ]; then
    # TFM benchmark: A100-IL (GPU required for TFMs), 8h wall (7h budget)
    # Trains ONLY Tabular Foundation Models (FTTransformer, TabM, and tabarena
    # models if installed). All GBM/tree/standard-NN types are excluded.
    # Training data is randomly subsampled to 20% (~295K rows) for TFM speed.
    sbatch \
        --partition=gpu_a100_il \
        --gres=gpu:1 \
        --time=08:00:00 \
        --export=ALL,AG_PHASE=6,AG_TIME_LIMIT=25200 \
        --output="$LOGS_DIR/slurm-%j.out" \
        --error="$LOGS_DIR/slurm-%j.err" \
        run_improve.sh
    echo "✓ Phase 6 submitted  (gpu_a100_il, 8h wall, budget=7h, 20% subsample → outputs/improve_p6/)"

elif [ "$1" == "--phase7" ]; then
    # Dedicated Phase 7 run (hurdle + bagging/stacking enabled in improve.py)
    # Needs more budget than short test queue.
    sbatch \
        --partition=gpu_a100_il \
        --gres=gpu:1 \
        --time=03:00:00 \
        --export=ALL,AG_PHASE=7,AG_TIME_LIMIT=7200 \
        --output="$LOGS_DIR/slurm-%j.out" \
        --error="$LOGS_DIR/slurm-%j.err" \
        run_improve.sh
    echo "✓ Phase 7 submitted  (gpu_a100_il, 3h wall, 2h budget → outputs/improve_p7/)"
elif [ "$1" == "--phase5-cpu" ]; then
    # Final run: CPU-IL, 12h wall (11h budget + ~1h overhead for bagging/stacking)
    # --mem=0 requests all available node memory (bypasses SLURM cgroup default)
    # cpu_il chosen over gpu_a100_il: best_quality_v150 is GBM-dominated (LightGBM,
    # CatBoost, XGBoost) — these are CPU-native and benefit more from high core
    # count + full RAM than from GPU acceleration.
    # Uses ID-aligned embeddings built for splits_v2 order:
    # outputs/embeddings/phase5_aligned_from_conversation.npy
    sbatch \
        --partition=cpu_il \
        --cpus-per-task=32 \
        --time=24:00:00 \
        --mem=230G \
        --export=ALL,AG_PHASE=5,AG_TIME_LIMIT=72000,AG_EMBEDDINGS_PATH=outputs/embeddings/phase5_aligned_from_conversation.npy,AG_PHASE5_RECOVER_AFTER=1,AG_FI_SHUFFLES=3,AG_FI_SUBSAMPLE=3000 \
        --output="$LOGS_DIR/slurm-%j.out" \
        --error="$LOGS_DIR/slurm-%j.err" \
        run_improve.sh
    echo "✓ Phase 5 submitted  (cpu_il, 13h wall, budget=11h; uses aligned embeddings; auto-recover → outputs/improve_p5/)"

elif [ "$1" == "--phase5-recover" ]; then
    # Recovery-only run: load saved improve_p5 models and export metrics/leaderboards
    sbatch \
        --partition=cpu_il \
        --time=02:00:00 \
        --export=ALL,AG_PHASE5_RECOVER=1,AG_RECOVER_SUBDIR=improve_p5 \
        --output="$LOGS_DIR/slurm-%j.out" \
        --error="$LOGS_DIR/slurm-%j.err" \
        run_improve.sh
    echo "✓ Phase 5 recovery submitted  (cpu_il, 2h wall → outputs/improve_p5/results/)"

elif [ "$1" == "--improve" ]; then
    PHASE="${2:-1}"
    if [[ ! "$PHASE" =~ ^([1-7]|4b|4B)$ ]]; then
        echo "Usage: ./submit.sh --improve <phase>   (phase = 1, 2, 3, 4, 4b, 5, 6, or 7)"
        exit 1
    fi
        sbatch \
            --partition=gpu_a100_short \
            --gres=gpu:1 \
            --time=00:30:00 \
            --export=ALL,AG_PHASE=${PHASE},AG_TIME_LIMIT=900 \
            --output="$LOGS_DIR/slurm-%j.out" \
            --error="$LOGS_DIR/slurm-%j.err" \
            run_improve.sh
        echo "✓ Improve phase ${PHASE} submitted  (gpu_a100_short, 30min wall, 15min budget → outputs/improve_p${PHASE}/)"
fi

echo ""
echo "Monitor : squeue -u \$USER"
echo "Logs    : $LOGS_DIR"
