#!/bin/bash
#SBATCH --job-name=bertopic_gpu
#SBATCH --partition=gpu_a100_il         # PROD: A100 partition with high memory
#SBATCH --time=3:00:00                 # PROD: 24 hours for full dataset
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=300G                      # PROD: 300GB for BERTopic model building
#SBATCH --gres=gpu:1
#SBATCH --output=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/bertopic_run/logs/slurm_%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/bertopic_run/logs/slurm_%j.err

# ============================================
# BERTopic GPU Processing - PRODUCTION RUN
# ============================================
# Resume from checkpoints (UMAP + HDBSCAN already complete)
# Expected runtime: ~30 min (BERTopic model building only)
# ============================================

set -e

# === CONFIGURATION (modify these) ===
WORKSPACE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data"
RUN_DIR="$WORKSPACE/topic_modeling_hpc/bertopic_run"
INPUT_FILE="$WORKSPACE/tweet_attributes_final_by_Nash.csv"
LOAD_EMBEDDINGS="$WORKSPACE/bertopic_output_20251214_123954/embeddings.npy"

# RESUME: Use pre-computed UMAP and cluster labels from previous run
LOAD_UMAP="$RUN_DIR/intermediate/umap_embeddings_5d.npy"
LOAD_CLUSTERS="$RUN_DIR/intermediate/cluster_labels.npy"

# PROD: Full dataset (no sampling)
# SAMPLE_SIZE=5000
SAMPLE_SIZE=""

SKIP_2D_UMAP="true"
MIN_CLUSTER_SIZE=100
OUTLIER_THRESHOLD=0.10
SKIP_OUTLIER_REDUCTION="false" 

# === SETUP ===
cd "$RUN_DIR" || exit 1
mkdir -p "$RUN_DIR/logs"

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║              BERTopic GPU Processing                             ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""
echo "Job: $SLURM_JOB_ID on $SLURM_NODELIST"
echo "Start: $(date)"
echo ""

# === LOAD MODULES ===
module purge
module load compiler/gnu/14.2
module load devel/cuda/12.8

# Try cuML for GPU-accelerated UMAP/HDBSCAN
module load lib/cuml 2>/dev/null && echo "✓ cuML loaded" || echo "⚠️ cuML not available"

# === ACTIVATE ENVIRONMENT ===
source "$HOME/venv/bertopic_env/bin/activate" 2>/dev/null || echo "Using system Python"

# === MINIMAL ENV VARS (let SLURM handle GPU) ===
export TOKENIZERS_PARALLELISM=false
# OMP_NUM_THREADS with fallback for cases where SLURM var is empty
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

# === GPU CHECK ===
echo ""
echo "🎮 GPU Status:"
nvidia-smi -L 2>/dev/null || echo "GPU query failed"
echo ""

# === RESUME STATUS ===
echo "📂 Resume Status:"
[ -f "$LOAD_UMAP" ] && echo "   ✓ UMAP checkpoint: $LOAD_UMAP" || echo "   ✗ No UMAP checkpoint (will compute)"
[ -f "$LOAD_CLUSTERS" ] && echo "   ✓ Cluster checkpoint: $LOAD_CLUSTERS" || echo "   ✗ No cluster checkpoint (will compute)"
echo ""

# === BUILD COMMAND ===
SCRIPT="$RUN_DIR/bertopic_h100_optimized.py"

CMD="python $SCRIPT"
CMD="$CMD --input $INPUT_FILE"
CMD="$CMD --output-dir $RUN_DIR"
CMD="$CMD --embedding-model BAAI/bge-base-en-v1.5"
CMD="$CMD --min-cluster-size $MIN_CLUSTER_SIZE"
CMD="$CMD --batch-size 2048"
CMD="$CMD --random-state 42"
CMD="$CMD --sample-size 20627"

[ -n "$SAMPLE_SIZE" ] && CMD="$CMD --sample-size $SAMPLE_SIZE"
# Only use pre-computed embeddings when NOT sampling (full dataset)
# Sampling creates a mismatch between embeddings and abstracts
[ -z "$SAMPLE_SIZE" ] && [ -f "$LOAD_EMBEDDINGS" ] && CMD="$CMD --load-embeddings $LOAD_EMBEDDINGS"
[ "$SKIP_2D_UMAP" = "true" ] && CMD="$CMD --skip-2d-umap"
[ "$SKIP_OUTLIER_REDUCTION" = "true" ] && CMD="$CMD --skip-outlier-reduction"
CMD="$CMD --outlier-threshold $OUTLIER_THRESHOLD"

# Resume from checkpoints (skip UMAP/HDBSCAN if files exist)
[ -n "$LOAD_UMAP" ] && [ -f "$LOAD_UMAP" ] && CMD="$CMD --load-umap $LOAD_UMAP"
[ -n "$LOAD_CLUSTERS" ] && [ -f "$LOAD_CLUSTERS" ] && CMD="$CMD --load-clusters $LOAD_CLUSTERS"

echo "📝 Running: $CMD"
echo ""

# === RUN (SLURM handles GPU via #SBATCH --gres=gpu:1) ===
$CMD
EXIT_CODE=$?

# === DONE ===
echo ""
echo "End: $(date)"
[ $EXIT_CODE -eq 0 ] && echo "✅ Success!" || echo "❌ Failed (exit $EXIT_CODE)"

exit $EXIT_CODE
