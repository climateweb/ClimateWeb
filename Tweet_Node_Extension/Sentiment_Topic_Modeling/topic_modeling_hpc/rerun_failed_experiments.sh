#!/bin/bash

# ============================================
# Rerun Failed/Incomplete Experiments
# ============================================
# This script identifies which experiments are incomplete
# and resubmits only those array tasks
# ============================================

WORKSPACE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data"
BASE_OUTPUT="$WORKSPACE/topic_modeling_hpc/experiments"

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║          Checking Experiment Completion Status                   ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""

# Check which experiments are incomplete
incomplete_tasks=()

for i in {1..23}; do
    # Map task ID to experiment name
    case $i in
        1) exp_name="exp01_ctfidf_005" ;;
        2) exp_name="exp02_ctfidf_010" ;;
        3) exp_name="exp03_ctfidf_015" ;;
        4) exp_name="exp04_ctfidf_020" ;;
        5) exp_name="exp05_ctfidf_025" ;;
        6) exp_name="exp06_ctfidf_005_emb_075" ;;
        7) exp_name="exp07_ctfidf_005_emb_080" ;;
        8) exp_name="exp08_ctfidf_005_emb_085" ;;
        9) exp_name="exp09_ctfidf_010_emb_075" ;;
        10) exp_name="exp10_ctfidf_010_emb_080" ;;
        11) exp_name="exp11_ctfidf_010_emb_085" ;;
        12) exp_name="exp12_ctfidf_015_emb_075" ;;
        13) exp_name="exp13_ctfidf_015_emb_080" ;;
        14) exp_name="exp14_ctfidf_015_emb_085" ;;
        15) exp_name="exp15_ctfidf_020_emb_075" ;;
        16) exp_name="exp16_ctfidf_020_emb_080" ;;
        17) exp_name="exp17_ctfidf_020_emb_085" ;;
        18) exp_name="exp18_ctfidf_025_emb_075" ;;
        19) exp_name="exp19_ctfidf_025_emb_080" ;;
        20) exp_name="exp20_ctfidf_025_emb_085" ;;
        21) exp_name="exp21_emb_only_075" ;;
        22) exp_name="exp22_emb_only_080" ;;
        23) exp_name="exp23_emb_only_085" ;;
    esac
    
    metadata_file="$BASE_OUTPUT/$exp_name/metadata.json"
    
    if [ ! -f "$metadata_file" ]; then
        incomplete_tasks+=($i)
        echo "❌ Task $i: $exp_name - INCOMPLETE"
    else
        echo "✅ Task $i: $exp_name - Complete"
    fi
done

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "Summary:"
echo "  Total experiments: 23"
echo "  Completed: $((23 - ${#incomplete_tasks[@]}))"
echo "  Incomplete: ${#incomplete_tasks[@]}"
echo "════════════════════════════════════════════════════════════════"
echo ""

if [ ${#incomplete_tasks[@]} -eq 0 ]; then
    echo "✅ All experiments completed!"
    echo ""
    echo "Next steps:"
    echo "  1. Create comparison table: python create_comparison_table.py"
    exit 0
fi

# Build array list for resubmission
array_list=$(IFS=,; echo "${incomplete_tasks[*]}")

echo "📋 Incomplete tasks: $array_list"
echo ""
echo "To rerun failed experiments, execute:"
echo ""
echo "  sbatch --array=$array_list submit_outlier_reduction_experiments.sh"
echo ""
echo "This will rerun only the incomplete experiments."
echo "The script will skip already completed ones automatically."
echo ""

# Optional: Auto-resubmit
read -p "Would you like to resubmit now? (y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Resubmitting tasks: $array_list"
    sbatch --array=$array_list submit_outlier_reduction_experiments.sh
    echo ""
    echo "✓ Jobs submitted! Monitor with: squeue -u $USER"
fi
