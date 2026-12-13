#!/bin/bash
#SBATCH --job-name=llm_analysis
#SBATCH --partition=dev_cpu_il
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=logs/consensus/llm_analysis_%j.out
#SBATCH --error=logs/consensus/llm_analysis_%j.err

# ==============================================================================
#
# Expected directory structure:
#   results/labeling/
#   ├── labeled_users_qwen.csv
#   ├── labeled_users_llama*.csv
#   └── labeled_users_mixtral.csv
#
# ==============================================================================

echo "=============================================================="
echo "LLM Consensus Voting and Analysis Pipeline"
echo "=============================================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory: $SLURM_MEM_PER_NODE MB"
echo "Start Time: $(date)"
echo "=============================================================="

# Create output directories
mkdir -p results/consensus
mkdir -p results/consensus/analysis


# Load modules
module purge
module load devel/python/3.11.7-gnu-14.2

# Activate environment
source .venv_tp/bin/activate

# Navigate to project directory
cd $SLURM_SUBMIT_DIR
echo "Working directory: $(pwd)"

# ==============================================================================
# Check User Consistency
# ==============================================================================
echo ""
echo "=============================================================="
echo "CHECKING USER CONSISTENCY"
echo "=============================================================="

python scripts/llm_labeling_helper.py check-consistency \
    --qwen results/labeling/labeled_users_qwen.csv \
    --llama results/labeling/labeled_users_llama.csv \
    --mixtral results/labeling/labeled_users_mixtral.csv

if [ $? -ne 0 ]; then
    echo ""
    echo "⚠ WARNING: User sets do not match!"
    echo "Proceeding with consensus computation on common users..."
    echo ""
fi

# ==============================================================================
# Consensus Voting and Analysis
# ==============================================================================
echo ""
echo "=============================================================="
echo "CONSENSUS VOTING AND ANALYSIS"
echo "=============================================================="

python scripts/llm_labeling_analysis.py \
    --qwen_results results/labeling/labeled_users_qwen.csv \
    --llama_results results/labeling/labeled_users_llama.csv \
    --mixtral_results results/labeling/labeled_users_mixtral.csv \
    --user_data data/user_documents/active_user_document_clean.parquet \
    --output_dir results/consensus \
    --analysis_dir results/consensus/analysis

EXIT_CODE=$?

if [ $EXIT_CODE -ne 0 ]; then
    echo ""
    echo "ERROR: Consensus voting/analysis failed!"
    exit $EXIT_CODE
fi

# ==============================================================================
# Summary
# ==============================================================================
echo ""
echo "=============================================================="
echo "PIPELINE COMPLETED SUCCESSFULLY!"
echo "=============================================================="
echo "End Time: $(date)"
echo "Duration: $SECONDS seconds"
echo ""
echo "Output files:"
echo "  Consensus (minimal):  results/consensus/labeled_users_consensus.csv"
echo "  Consensus (full):     results/consensus/labeled_users_consensus_with_data.csv"
echo "  Statistics:           results/consensus/voting_statistics.json"
echo ""
echo "Analysis results:"
echo "  Directory:            results/consensus/analysis/"
echo "  Plots:                results/consensus/analysis/*.png"
echo "  Feature stats:        results/consensus/analysis/rich_features_by_llm_and_class.csv"
echo "  Disagreement stats:   results/consensus/analysis/disagreement_statistics.json"
echo "  Controversial samples: results/consensus/analysis/controversial_samples.csv"
echo ""
echo "Next steps:"
echo "  1. Review voting statistics:"
echo "     cat results/consensus/voting_statistics.json"
echo ""
echo "  2. Inspect Krippendorff's Alpha:"
echo "     grep krippendorff_alpha results/consensus/voting_statistics.json"
echo ""
echo "  3. View analysis plots:"
echo "     ls results/consensus/analysis/*.png"
echo ""
echo "  4. Review controversial samples for HITL validation:"
echo "     head -20 results/consensus/analysis/controversial_samples.csv"
echo ""
echo "  5. Use consensus labels for GNN training:"
echo "     labeled_path = 'results/consensus/labeled_users_consensus.csv'"
echo "=============================================================="

exit $EXIT_CODE