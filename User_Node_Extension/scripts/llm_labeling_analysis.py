#!/usr/bin/env python3
"""
LLM Labeling Analysis Script
=============================

Main orchestrator for consensus voting and comparative analysis.

Pipeline:
1. Load LLM labeling results (Qwen, Llama, Mixtral)
2. Compute consensus via majority voting
3. Calculate agreement metrics (Krippendorff's Alpha, Cohen's Kappa)
4. Save consensus labels (minimal + full with user data)
5. Run comparative analysis (class distributions, disagreements, rich features)

Usage:
  # Activate virtual environment
  source .venv_tp/bin/activate

  python scripts/llm_labeling_analysis.py \
      --qwen_results results/llm_labeling/labeled_users_qwen.csv \
      --llama_results results/llm_labeling/labeled_users_llama.csv \
      --mixtral_results results/llm_labeling/labeled_users_mixtral.csv \
      --user_data data/user_documents/active_user_document_xxx.parquet \
      --output_dir results/consensus
  
  # Skip analysis (consensus only)
  python scripts/llm_labeling_analysis.py \
      --qwen_results ... \
      --skip_analysis

SLURM Usage:
  sbatch slurm_scripts/labeler/run_llm_voting.sh
"""

from __future__ import annotations

import sys
import argparse
import logging
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from master.User_Node_Extension.src.labeling.consensus import (
    compute_consensus,
    save_consensus,
    save_statistics
)
from master.User_Node_Extension.src.labeling.analysis import run_full_analysis


def setup_logging():
    """Configure logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )


def main():
    setup_logging()
    logger = logging.getLogger(__name__)
    
    parser = argparse.ArgumentParser(
        description='LLM Labeling Analysis - Consensus voting and improved comparative analysis',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # ========================================================================
    # Input files
    # ========================================================================
    parser.add_argument(
        '--qwen_results',
        type=Path,
        required=True,
        help='Path to Qwen labeling results CSV'
    )
    parser.add_argument(
        '--llama_results',
        type=Path,
        required=True,
        help='Path to Llama labeling results CSV'
    )
    parser.add_argument(
        '--mixtral_results',
        type=Path,
        required=True,
        help='Path to Mixtral labeling results CSV'
    )
    parser.add_argument(
        '--user_data',
        type=Path,
        default=None,
        help='Path to user documents parquet file (optional, for full analysis)'
    )
    
    # ========================================================================
    # Output configuration
    # ========================================================================
    parser.add_argument(
        '--output_dir',
        type=Path,
        default=Path('results/consensus'),
        help='Output directory for consensus results'
    )
    parser.add_argument(
        '--save_minimal',
        action='store_true',
        default=True,
        help='Save minimal consensus CSV (for GNN training)'
    )
    parser.add_argument(
        '--save_full',
        action='store_true',
        default=True,
        help='Save full consensus CSV with user data (for HITL validation)'
    )
    
    # ========================================================================
    # Analysis options
    # ========================================================================
    parser.add_argument(
        '--skip_analysis',
        action='store_true',
        help='Skip comparative analysis (consensus only)'
    )
    parser.add_argument(
        '--analysis_dir',
        type=Path,
        default=None,
        help='Analysis output directory (default: {output_dir}/analysis)'
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.qwen_results.exists():
        logger.error(f"Qwen results not found: {args.qwen_results}")
        return 1
    if not args.llama_results.exists():
        logger.error(f"Llama results not found: {args.llama_results}")
        return 1
    if not args.mixtral_results.exists():
        logger.error(f"Mixtral results not found: {args.mixtral_results}")
        return 1
    
    if args.user_data is not None and not args.user_data.exists():
        logger.error(f"User data not found: {args.user_data}")
        return 1
    
    # Set analysis directory
    if args.analysis_dir is None:
        args.analysis_dir = args.output_dir / 'analysis'
    
    # ========================================================================
    # STEP 1: Compute Consensus
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 1: COMPUTING CONSENSUS (src/labeling/consensus.py)")
    logger.info("="*80 + "\n")
    
    try:
        consensus_df, statistics = compute_consensus(
            qwen_path=args.qwen_results,
            llama_path=args.llama_results,
            mixtral_path=args.mixtral_results,
            user_data_path=args.user_data
        )
    except Exception as e:
        logger.error(f"Consensus computation failed: {e}")
        logger.exception(e)
        return 1
    
    # ========================================================================
    # STEP 2: Save Consensus Results
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 2: SAVING CONSENSUS RESULTS")
    logger.info("="*80 + "\n")
    
    try:
        save_consensus(
            consensus_df=consensus_df,
            output_dir=args.output_dir,
            save_minimal=args.save_minimal,
            save_full=args.save_full
        )
        
        save_statistics(
            statistics=statistics,
            output_path=args.output_dir / 'voting_statistics.json'
        )
    except Exception as e:
        logger.error(f"Failed to save consensus: {e}")
        logger.exception(e)
        return 1
    
    # ========================================================================
    # STEP 3: Run Improved Comparative Analysis 
    # ========================================================================
    if not args.skip_analysis:
        logger.info("\n" + "="*80)
        logger.info("STEP 3: IMPROVED COMPARATIVE ANALYSIS (src/labeling/analysis.py)")
        logger.info("="*80 + "\n")
        
        if args.user_data is None:
            logger.warning(
                "⚠ User data not provided - rich feature analysis will be limited.\n"
                "To enable full analysis, provide --user_data argument."
            )
            logger.warning("Proceeding with available data...")
        
        try:
            run_full_analysis(
                consensus_df=consensus_df,
                output_dir=args.analysis_dir
            )
        except Exception as e:
            logger.error(f"Analysis failed: {e}")
            logger.exception(e)
            logger.error("⚠ Consensus results were saved successfully despite analysis failure.")
            return 1
    else:
        logger.info("\n" + "="*80)
        logger.info("STEP 3: SKIPPED (--skip_analysis)")
        logger.info("="*80 + "\n")
    
    # ========================================================================
    # Summary
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("✓ PIPELINE COMPLETE!")
    logger.info("="*80)
    
    logger.info("\n📁 Output files:")
    logger.info(f"  Consensus (minimal):  {args.output_dir}/labeled_users_consensus.csv")
    if args.save_full:
        logger.info(f"  Consensus (full):     {args.output_dir}/labeled_users_consensus_with_data.csv")
    logger.info(f"  Statistics:           {args.output_dir}/voting_statistics.json")
    
    if not args.skip_analysis:
        logger.info(f"\n📊 Analysis results:")
        logger.info(f"  Directory:            {args.analysis_dir}/")
        
        logger.info("\n  Metrics:")
        logger.info(f"    - agreement_metrics.json         (Kappa, per-class agreement)")
        logger.info(f"    - disagreement_statistics.json   (Controversial samples stats)")
        
        logger.info("\n  Visualizations (IMPROVED):")
        logger.info(f"    Class Distributions (3 charts):")
        logger.info(f"      - class_distribution_llm_comparison.png   (Qwen, Llama, Mixtral)")
        logger.info(f"      - consensus_distribution.png               (Consensus only)")
        logger.info(f"      - agreement_rate_by_class.png              (Per-class accuracy)")
        
        logger.info(f"\n    Confusion Matrices (LLM vs Consensus):")
        logger.info(f"      - confusion_qwen_vs_consensus.png")
        logger.info(f"      - confusion_llama_vs_consensus.png")
        logger.info(f"      - confusion_mixtral_vs_consensus.png")
        logger.info(f"      - confusion_qwen_vs_llama.png")
        logger.info(f"      - confusion_qwen_vs_mixtral.png")
        logger.info(f"      - confusion_llama_vs_mixtral.png")
        
        logger.info(f"\n    Feature Analysis:")
        logger.info(f"      - disagreement_feature_comparison.png      (Agreement vs Disagreement)")
        logger.info(f"      - llm_comparison_action_verbs.png          (3 LLM heatmaps)")
        logger.info(f"      - llm_comparison_behavioral.png            (3 LLM heatmaps)")
        logger.info(f"      - llm_comparison_domain_keywords.png       (3 LLM heatmaps)")
        
        logger.info("\n  Data Files:")
        logger.info(f"    - disagreement_feature_importance.csv      (Top disagreement features)")
        logger.info(f"    - llm_feature_statistics.csv               (Detailed stats per LLM/class)")
        logger.info(f"    - controversial_samples_for_hitl.csv       (Samples for manual review)")
    
    logger.info("\nNext steps:")
    logger.info("  1. Review voting_statistics.json and agreement_metrics.json")
    if not args.skip_analysis:
        logger.info("  2. Inspect visualization plots:")
        logger.info("     - Check class distribution bias across LLMs")
        logger.info("     - Review confusion matrices for systematic errors")
        logger.info("     - Analyze disagreement-causing features")
        logger.info("  3. Review controversial_samples_for_hitl.csv for manual validation")
        logger.info("  4. Compare feature patterns across LLMs in llm_feature_statistics.csv")
    logger.info(f"  {4 if not args.skip_analysis else 2}. Use consensus labels for GNN training:")
    logger.info(f"     labeled_users_path = '{args.output_dir}/labeled_users_consensus.csv'")
    logger.info("="*80 + "\n")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())