#!/bin/bash
#SBATCH --job-name=outlier_reduction
#SBATCH --partition=cpu_normal           
#SBATCH --time=3:00:00                   
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --output=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/bertopic_run/logs/slurm_%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/bertopic_run/logs/slurm_%j.err 

# ============================================
# BERTopic Outlier Reduction ONLY
# ============================================
# Load existing model and apply outlier reduction
# No training, no embeddings computation required
# Expected runtime: 10-60 min (depending on settings)
# ============================================

set -e

# === CONFIGURATION (modify these) ===
WORKSPACE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data"
RUN_DIR="$WORKSPACE/topic_modeling_hpc/bertopic_run"

# Input paths (from previous run)
MODEL_DIR="$RUN_DIR/model/bertopic_model"
INTERMEDIATE_DIR="$RUN_DIR/intermediate"

# Optional: provide embeddings for embedding-based strategies
EMBEDDINGS_PATH="$WORKSPACE/bertopic_output_20251214_123954/embeddings.npy"

# Output directory
OUTPUT_DIR="$RUN_DIR/output_with_outlier_reduction"

# Outlier reduction settings
THRESHOLD=0.05                     
SKIP_EMBEDDINGS="true"        

# === SETUP ===
cd "$RUN_DIR" || exit 1
mkdir -p "$RUN_DIR/logs"

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║              BERTopic Outlier Reduction                          ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""
echo "Job: $SLURM_JOB_ID on $SLURM_NODELIST"
echo "Start: $(date)"
echo ""

# === LOAD MODULES ===
module purge
module load compiler/gnu/14.2
module load devel/cuda/12.8

# === ACTIVATE ENVIRONMENT ===
source "$HOME/venv/bertopic_env/bin/activate" 2>/dev/null || echo "Using system Python"

# === ENV VARS ===
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

# === GPU CHECK ===
echo ""
echo "🎮 GPU Status:"
nvidia-smi -L 2>/dev/null || echo "GPU query failed"
echo ""

# === CHECK FILES ===
echo "📂 Input Files Status:"
[ -d "$MODEL_DIR" ] && echo "   ✓ Model: $MODEL_DIR" || { echo "   ✗ Model not found!"; exit 1; }
[ -f "$INTERMEDIATE_DIR/abstracts.pickle" ] && echo "   ✓ Abstracts: $INTERMEDIATE_DIR/abstracts.pickle" || { echo "   ✗ Abstracts not found!"; exit 1; }
[ -f "$INTERMEDIATE_DIR/topics.npy" ] && echo "   ✓ Topics: $INTERMEDIATE_DIR/topics.npy" || { echo "   ✗ Topics not found!"; exit 1; }
[ -n "$EMBEDDINGS_PATH" ] && [ -f "$EMBEDDINGS_PATH" ] && echo "   ✓ Embeddings: $EMBEDDINGS_PATH" || echo "   ○ Embeddings: Not provided (optional)"
echo ""

# === BUILD COMMAND ===
SCRIPT="$RUN_DIR/outlier_reduction_only.py"

CMD="python $SCRIPT"
CMD="$CMD --model-dir $MODEL_DIR"
CMD="$CMD --intermediate-dir $INTERMEDIATE_DIR"
CMD="$CMD --output-dir $OUTPUT_DIR"
CMD="$CMD --threshold $THRESHOLD"

[ "$SKIP_EMBEDDINGS" = "true" ] && CMD="$CMD --skip_embeddings"
[ -n "$EMBEDDINGS_PATH" ] && [ -f "$EMBEDDINGS_PATH" ] && CMD="$CMD --embeddings-path $EMBEDDINGS_PATH"

echo "📝 Running: $CMD"
echo ""

# === RUN ===
$CMD
EXIT_CODE=$?

# === DONE ===
echo ""
echo "End: $(date)"
[ $EXIT_CODE -eq 0 ] && echo "✅ Success!" || echo "❌ Failed (exit $EXIT_CODE)"

exit $EXIT_CODE
