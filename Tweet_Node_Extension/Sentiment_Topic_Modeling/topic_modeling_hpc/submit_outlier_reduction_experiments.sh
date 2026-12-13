#!/bin/bash
#SBATCH --job-name=outlier_exp
#SBATCH --partition=dev_cpu
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96x
#SBATCH --mem=380G
#SBATCH --array=1-23
#SBATCH --output=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/experiments/logs/slurm_%A_%a.out
#SBATCH --error=/pfs/work9/workspace/scratch/%u-topic_modeling_data/topic_modeling_hpc/experiments/logs/slurm_%A_%a.err

# ============================================
# BERTopic Outlier Reduction Experiments - PARALLEL
# ============================================
# Run comprehensive threshold experiments in parallel:
# 1. c-TF-IDF only: 0.05, 0.1, 0.15, 0.2, 0.25 (5 experiments)
# 2. c-TF-IDF × Embeddings: 5 × 3 = 15 combinations (15 experiments)
# 3. Embeddings only: 0.75, 0.80, 0.85 (3 experiments)
# Total: 23 experiments running as array jobs
# Each experiment: 1 node, 96 CPUs, 380GB RAM, 30 min
# ============================================

set -e

# === CONFIGURATION ===
WORKSPACE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data"
RUN_DIR="$WORKSPACE/topic_modeling_hpc"

# Input paths
MODEL_DIR="$RUN_DIR/bertopic_run/model/bertopic_model"
INTERMEDIATE_DIR="$RUN_DIR/bertopic_run/intermediate"
EMBEDDINGS_PATH="$WORKSPACE/bertopic_output_20251214_123954/embeddings.npy"

# Base output directory
BASE_OUTPUT="$RUN_DIR/experiments"

# === SETUP ===
cd "$RUN_DIR" || exit 1
mkdir -p "$BASE_OUTPUT/logs"

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║          BERTopic Outlier Reduction Experiments                  ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""
echo "Job ID:      $SLURM_JOB_ID (array task $SLURM_ARRAY_TASK_ID)"
echo "Node:        $SLURM_NODELIST"
echo "CPUs:        96"
echo "Memory:      380GB"
echo "Start:       $(date)"
echo ""

# === LOAD MODULES ===
module purge
module load compiler/gnu/14.2

# === ACTIVATE ENVIRONMENT ===
source "$HOME/venv/bertopic_env/bin/activate"

# === ENV VARS - Use all 96 CPUs ===
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=96
export MKL_NUM_THREADS=96
export OPENBLAS_NUM_THREADS=96
export NUMEXPR_NUM_THREADS=96

# === VERIFY FILES ===
echo "📂 Verifying input files..."
[ -d "$MODEL_DIR" ] || { echo "❌ Model not found!"; exit 1; }
[ -f "$INTERMEDIATE_DIR/abstracts.pickle" ] || { echo "❌ Abstracts not found!"; exit 1; }
[ -f "$INTERMEDIATE_DIR/topics.npy" ] || { echo "❌ Topics not found!"; exit 1; }
[ -f "$EMBEDDINGS_PATH" ] || { echo "❌ Embeddings not found!"; exit 1; }
echo "✓ All input files verified"
echo ""

# === DEFINE ALL EXPERIMENTS ===
declare -A EXPERIMENTS=(
    [1]="exp01_ctfidf_005|--ctfidf-threshold 0.05 --skip-embeddings"
    [2]="exp02_ctfidf_010|--ctfidf-threshold 0.10 --skip-embeddings"
    [3]="exp03_ctfidf_015|--ctfidf-threshold 0.15 --skip-embeddings"
    [4]="exp04_ctfidf_020|--ctfidf-threshold 0.20 --skip-embeddings"
    [5]="exp05_ctfidf_025|--ctfidf-threshold 0.25 --skip-embeddings"
    
    [6]="exp06_ctfidf_005_emb_075|--ctfidf-threshold 0.05 --embedding-threshold 0.75"
    [7]="exp07_ctfidf_005_emb_080|--ctfidf-threshold 0.05 --embedding-threshold 0.80"
    [8]="exp08_ctfidf_005_emb_085|--ctfidf-threshold 0.05 --embedding-threshold 0.85"
    
    [9]="exp09_ctfidf_010_emb_075|--ctfidf-threshold 0.10 --embedding-threshold 0.75"
    [10]="exp10_ctfidf_010_emb_080|--ctfidf-threshold 0.10 --embedding-threshold 0.80"
    [11]="exp11_ctfidf_010_emb_085|--ctfidf-threshold 0.10 --embedding-threshold 0.85"
    
    [12]="exp12_ctfidf_015_emb_075|--ctfidf-threshold 0.15 --embedding-threshold 0.75"
    [13]="exp13_ctfidf_015_emb_080|--ctfidf-threshold 0.15 --embedding-threshold 0.80"
    [14]="exp14_ctfidf_015_emb_085|--ctfidf-threshold 0.15 --embedding-threshold 0.85"
    
    [15]="exp15_ctfidf_020_emb_075|--ctfidf-threshold 0.20 --embedding-threshold 0.75"
    [16]="exp16_ctfidf_020_emb_080|--ctfidf-threshold 0.20 --embedding-threshold 0.80"
    [17]="exp17_ctfidf_020_emb_085|--ctfidf-threshold 0.20 --embedding-threshold 0.85"
    
    [18]="exp18_ctfidf_025_emb_075|--ctfidf-threshold 0.25 --embedding-threshold 0.75"
    [19]="exp19_ctfidf_025_emb_080|--ctfidf-threshold 0.25 --embedding-threshold 0.80"
    [20]="exp20_ctfidf_025_emb_085|--ctfidf-threshold 0.25 --embedding-threshold 0.85"
    
    [21]="exp21_emb_only_075|--skip-ctfidf --embedding-threshold 0.75"
    [22]="exp22_emb_only_080|--skip-ctfidf --embedding-threshold 0.80"
    [23]="exp23_emb_only_085|--skip-ctfidf --embedding-threshold 0.85"
)

# === GET EXPERIMENT FOR THIS ARRAY TASK ===
TASK_ID=$SLURM_ARRAY_TASK_ID
EXP_CONFIG="${EXPERIMENTS[$TASK_ID]}"

if [ -z "$EXP_CONFIG" ]; then
    echo "❌ No experiment configuration for task ID: $TASK_ID"
    exit 1
fi

# Parse experiment name and arguments
IFS='|' read -r EXP_NAME EXP_ARGS <<< "$EXP_CONFIG"
OUTPUT_DIR="$BASE_OUTPUT/$EXP_NAME"

# ═══════════════════════════════════════════════════════════════════════
# CHECK IF ALREADY COMPLETED (Resume mechanism)
# ═══════════════════════════════════════════════════════════════════════
if [ -f "$OUTPUT_DIR/metadata.json" ]; then
    echo "════════════════════════════════════════════════════════════════"
    echo "✓ Experiment $TASK_ID/23: $EXP_NAME"
    echo "════════════════════════════════════════════════════════════════"
    echo "ℹ️  Already completed - skipping"
    echo "   Output: $OUTPUT_DIR/metadata.json"
    echo "   To rerun, delete: rm -rf $OUTPUT_DIR"
    echo "════════════════════════════════════════════════════════════════"
    echo ""
    exit 0
fi

# ═══════════════════════════════════════════════════════════════════════
# RUN EXPERIMENT (Array Job - runs one experiment per task)
# ═══════════════════════════════════════════════════════════════════════
echo "════════════════════════════════════════════════════════════════"
echo "🔬 Experiment $TASK_ID/23: $EXP_NAME"
echo "════════════════════════════════════════════════════════════════"
echo "Job ID:      $SLURM_JOB_ID (array task $SLURM_ARRAY_TASK_ID)"
echo "Node:        $SLURM_NODELIST"
echo "CPUs:        96"
echo "Memory:      380GB"
echo "Time Limit:  30 minutes"
echo "Start:       $(date)"
echo ""

python outlier_reduction_only.py \
    --model-dir "$MODEL_DIR" \
    --intermediate-dir "$INTERMEDIATE_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --embeddings-path "$EMBEDDINGS_PATH" \
    --calculate-metrics \
    $EXP_ARGS

EXIT_CODE=$?

# === RESULT ===
echo ""
echo "════════════════════════════════════════════════════════════════"
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Completed: $EXP_NAME"
    echo "   Output: $OUTPUT_DIR/metadata.json"
elif [ $EXIT_CODE -eq 124 ] || [ $EXIT_CODE -eq 137 ]; then
    echo "⏱️  Timeout: $EXP_NAME (exit code: $EXIT_CODE)"
    echo "   Job exceeded 30 minute time limit"
    echo "   To retry: sbatch --array=$TASK_ID submit_outlier_reduction_experiments.sh"
else
    echo "❌ Failed: $EXP_NAME (exit code: $EXIT_CODE)"
    echo "   Check logs: $BASE_OUTPUT/logs/slurm_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
fi
echo "End: $(date)"
echo "════════════════════════════════════════════════════════════════"
echo ""

exit $EXIT_CODE
