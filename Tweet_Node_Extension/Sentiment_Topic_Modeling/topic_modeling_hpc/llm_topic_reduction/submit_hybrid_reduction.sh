#!/bin/bash
#SBATCH --job-name=hybrid_topic_reduction
#SBATCH --partition=gpu_h100              # H100 partition (use dev_gpu_h100 for testing)
#SBATCH --time=04:00:00                   # 4 hours (more LLM calls: 600→60 = 540 merges)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=128G
#SBATCH --gres=gpu:1                      # 1x H100 80GB
#SBATCH --output=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/llm_topic_reduction/output/logs/hybrid_%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/llm_topic_reduction/output/logs/hybrid_%j.err

# ============================================
# HYBRID Topic Reduction: BERTopic + LLM
# ============================================
# Stage 1: BERTopic reduce_topics() → 2255→600 (~minutes)
# Stage 2: LLM-assisted merging → 600→60 (~3 hours, 540 LLM calls)
# 
# Expected runtime: 3-4 hours total
# ============================================

set -e

# === CONFIGURATION ===
WORKSPACE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data"
RUN_DIR="$WORKSPACE/topic_modeling_hpc/llm_topic_reduction"
INPUT_MODEL="$WORKSPACE/topic_modeling_hpc/experiments/exp15_ctfidf_020_emb_075/model/bertopic_model"
DOCUMENTS="$WORKSPACE/topic_modeling_hpc/experiments/exp15_ctfidf_020_emb_075/results/document_topics.csv"
TEXT_COLUMN="text"
OUTPUT_DIR="$RUN_DIR/output/hybrid_reduction"

# Reduction targets - LESS AGGRESSIVE STAGE 1 to prevent mega-topics
STAGE1_TARGET=600     # BERTopic native: 2255 → 600 (conservative)
STAGE2_TARGET=60      # LLM refinement: 600 → 60 (540 LLM merge calls)
MAX_TOPIC_SHARE=0.20  # Max 20% of docs in one topic (prevents dominance)

NUM_GPUS=1

# === SETUP ===
cd "$RUN_DIR" || exit 1
mkdir -p "$OUTPUT_DIR/logs"

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║       HYBRID Topic Reduction: BERTopic + LLM                    ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""
echo "Job: $SLURM_JOB_ID on $SLURM_NODELIST"
echo "Start: $(date)"
echo ""
echo "Stage 1: BERTopic → $STAGE1_TARGET topics (fast, ~5 min)"
echo "Stage 2: LLM → $STAGE2_TARGET topics (~120 LLM calls)"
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

# === RUN HYBRID REDUCTION ===
SCRIPT="$RUN_DIR/topic_reduction_hybrid.py"

if [ ! -f "$SCRIPT" ]; then
    echo "❌ Script not found: $SCRIPT"
    exit 1
fi

CMD="python $SCRIPT"
CMD="$CMD --input-model $INPUT_MODEL"
CMD="$CMD --documents $DOCUMENTS"
CMD="$CMD --text-column $TEXT_COLUMN"
CMD="$CMD --output-dir $OUTPUT_DIR"
CMD="$CMD --stage1-target $STAGE1_TARGET"
CMD="$CMD --stage2-target $STAGE2_TARGET"
CMD="$CMD --max-topic-share $MAX_TOPIC_SHARE"
CMD="$CMD --model-name Qwen/Qwen3-30B-A3B"
CMD="$CMD --num-gpus $NUM_GPUS"

echo "📝 Running:"
echo "  $CMD"
echo ""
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
    echo "✅ COMPLETE!"
    echo ""
    echo "Output saved to:"
    echo "  Model: $OUTPUT_DIR/model/bertopic_model"
    echo "  Results: $OUTPUT_DIR/results/"
    echo "  Stage 1: $OUTPUT_DIR/stage1_bertopic/"
    echo "  Stage 2: $OUTPUT_DIR/stage2_llm/"
    echo ""
    
    # Show final topic count
    if [ -f "$OUTPUT_DIR/metadata.json" ]; then
        echo "📊 Summary:"
        python3 -c "import json; data=json.load(open('$OUTPUT_DIR/metadata.json')); print(f\"  Final topics: {data['final_topics']}\")" 2>/dev/null || true
    fi
else
    echo "❌ Job failed with exit code: $EXIT_CODE"
    echo ""
    echo "Check logs in: $OUTPUT_DIR/logs/"
fi

exit $EXIT_CODE
