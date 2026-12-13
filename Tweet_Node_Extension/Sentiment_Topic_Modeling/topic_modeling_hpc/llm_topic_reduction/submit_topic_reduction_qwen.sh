#!/bin/bash
#SBATCH --job-name=llm_topic_reduction
#SBATCH --partition=gpu_h100              # H100 partition
#SBATCH --time=06:00:00                   # 6 hours (more time for 2k topics + labeling)
#SBATCH --nodes=1
#SBATCH --ntasks=1                        # 1 task for 1 GPU
#SBATCH --mem=128G                        # H100 has plenty, 128G is fine
#SBATCH --gres=gpu:1                      # 1x H100 80GB - enough for Qwen3-30B
#SBATCH --output=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/llm_topic_reduction/output/logs/slurm_%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/llm_topic_reduction/output/logs/slurm_%j.err

# ============================================
# LLM-Assisted Topic Reduction with QWEN 30B
# ============================================
# Input: exp15_best_overall model (2,255 topics)
# Output: Reduced model (target topics)
# Method: Iterative merging with Qwen3-30B-A3B
# Hardware: 1x H100 80GB VRAM
# Expected runtime: 4-6 hours with labeling
# ============================================

set -e

# === CONFIGURATION ===
WORKSPACE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data"
RUN_DIR="$WORKSPACE/topic_modeling_hpc/llm_topic_reduction"
INPUT_MODEL="$WORKSPACE/topic_modeling_hpc/experiments/exp15_ctfidf_020_emb_075/model/bertopic_model"
DOCUMENTS="$WORKSPACE/topic_modeling_hpc/experiments/exp15_ctfidf_020_emb_075/results/document_topics.csv"
TEXT_COLUMN="text"
OUTPUT_DIR="$RUN_DIR/output/qwen_30b_enriched"
TARGET_TOPICS=200                         # Conservative first reduction (2k→200)
NUM_GPUS=1                                # Single H100 80GB

# Enriched topic info (from local enrich_topic_info.py output)
TOPIC_INFO="$RUN_DIR/topic_info_enriched.csv"

# === SETUP ===
cd "$RUN_DIR" || exit 1
mkdir -p "$OUTPUT_DIR/logs"

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║       LLM-Assisted Topic Reduction (QWEN 3-30B-A3B)             ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""
echo "Job: $SLURM_JOB_ID on $SLURM_NODELIST"
echo "Start: $(date)"
echo "GPUs: $NUM_GPUS x H100 80GB"
echo "Target: $TARGET_TOPICS topics"
echo ""

# === LOAD MODULES ===
module purge
module load compiler/gnu/14.2
module load devel/cuda/12.8

echo "✓ Modules loaded"
echo ""

# === ACTIVATE ENVIRONMENT ===
source "$HOME/venv/bertopic_env/bin/activate"
echo "✓ Virtual environment activated"
echo ""

# === ENV VARS ===
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export TRANSFORMERS_CACHE="$WORKSPACE/.cache/huggingface"
export HF_HOME="$WORKSPACE/.cache/huggingface"

# === GPU CHECK ===
echo "🎮 GPU Status:"
nvidia-smi -L
echo ""
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
echo ""

# === INSTALL REQUIRED PACKAGES (if needed) ===
echo "📦 Checking dependencies..."
pip list | grep -E "transformers|bertopic|accelerate|bitsandbytes" || {
    echo "Installing missing packages..."
    pip install -q transformers>=4.35.0 bertopic accelerate bitsandbytes>=0.41.0
}
echo ""

# === RUN TOPIC REDUCTION ===
SCRIPT="$RUN_DIR/topic_reduction_qwen.py"

if [ ! -f "$SCRIPT" ]; then
    echo "❌ Script not found: $SCRIPT"
    exit 1
fi

CMD="python $SCRIPT"
CMD="$CMD --input-model $INPUT_MODEL"
CMD="$CMD --documents $DOCUMENTS"
CMD="$CMD --text-column $TEXT_COLUMN"
CMD="$CMD --output-dir $OUTPUT_DIR"
CMD="$CMD --target-topics $TARGET_TOPICS"
CMD="$CMD --model-name Qwen/Qwen3-30B-A3B"
CMD="$CMD --representation-type top10_keywords"
CMD="$CMD --num-gpus $NUM_GPUS"
CMD="$CMD --checkpoint-micro 10"     # Every 10 merges
CMD="$CMD --checkpoint-model 50"     # Every 50 merges
CMD="$CMD --checkpoint-eval 100"     # Every 100 merges

# Add enriched topic info if available
if [ -f "$TOPIC_INFO" ]; then
    echo "✓ Using enriched topic info: $TOPIC_INFO"
    CMD="$CMD --topic-info $TOPIC_INFO"
else
    echo "⚠️  No enriched topic info found (run enrich_topic_info.py first)"
fi

echo "📝 Running:"
echo "  $CMD"
echo ""
echo "⏱️  Max runtime: 28 minutes (checkpoint every 10 merges)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# === EXECUTE ===
$CMD
EXIT_CODE=$?

# === SUMMARY ===
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "End: $(date)"

if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ COMPLETE! All 50 topics generated."
    echo ""
    echo "Output saved to:"
    echo "  Model: $OUTPUT_DIR/model/bertopic_model"
    echo "  Results: $OUTPUT_DIR/results/"
    echo "  Logs: $OUTPUT_DIR/logs/"
    echo ""
    
    # Show final metrics if available
    METRICS="$OUTPUT_DIR/evaluation/metrics_over_time.csv"
    if [ -f "$METRICS" ]; then
        echo "Final Metrics:"
        tail -n 1 "$METRICS"
    fi
else
    echo "⏱️  Session ended (timeout or in-progress)"
    echo ""
    echo "Progress saved to: $OUTPUT_DIR/checkpoints/"
    echo ""
    
    # Show progress
    LATEST_CHECKPOINT=$(ls -t "$OUTPUT_DIR/checkpoints/micro"/*.json 2>/dev/null | head -1)
    if [ -f "$LATEST_CHECKPOINT" ]; then
        echo "📊 Current Progress:"
        python3 -c "import json; data=json.load(open('$LATEST_CHECKPOINT')); print(f\"  Iteration: {data['iteration']}, Topics remaining: {data['topics_remaining']}\")" 2>/dev/null || echo "  Check logs for details"
        echo ""
    fi
    
    echo "🔄 To continue, re-submit:"
    echo "   sbatch submit_topic_reduction_qwen.sh"
    echo ""
    echo "   Auto-resumes from last checkpoint."
fi

exit $EXIT_CODE
