#!/usr/bin/env python3
"""
LLM Labeling Helper Script
===========================

CLI tool for data preparation tasks:
1. Extract user list from first LLM results (for consistent sampling)
2. Merge chunk files into final datasets

Usage:
  # Activate virtual environment
  source .venv_tp/bin/activate
  # Extract user list from Qwen results
  python scripts/llm_labeling_helper.py extract \
      --input results/labeling/labeled_users_qwen.csv \
      --output results/sampled_users.txt
  
  # Merge Qwen chunks
  python scripts/llm_labeling_helper.py merge \
      --model qwen \
      --results_dir results/llm_labeling \
      --output results/labeling/labeled_users_qwen.csv
  
  # Merge Llama chunks
  python scripts/llm_labeling_helper.py merge \
      --model llama \
      --results_dir results/llm_labeling \
      --output results/labeling/labeled_users_llama.csv
  
  # Merge Mixtral chunks
  python scripts/llm_labeling_helper.py merge \
      --model mixtral \
      --results_dir results/llm_labeling \
      --output results/labeling/labeled_users_mixtral.csv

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

from master.User_Node_Extension.src.labeling.utils import (
    extract_user_list,
    merge_llm_chunks,
    validate_merged_data,
    check_user_consistency
)


def setup_logging():
    """Configure logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s'
    )


def cmd_extract(args):
    """Extract user list from labeled results."""
    n_users = extract_user_list(
        labeled_results_path=args.input,
        output_path=args.output
    )
    
    print(f"\n{'='*60}")
    print("NEXT STEPS")
    print(f"{'='*60}")
    print(f"1. Use this user list for other LLMs:")
    print(f"   bash slurm_scripts/labeler/run_master_labeling.sh llama")
    print(f"   bash slurm_scripts/labeler/run_master_labeling.sh mixtral")
    print(f"{'='*60}\n")
    
    return 0


def cmd_merge(args):
    """Merge chunk files for a given model."""
    # Determine output path
    if args.output is None:
        args.output = args.results_dir / f"labeled_users_{args.model}.csv"
    
    # Merge chunks
    merged_df = merge_llm_chunks(
        model=args.model,
        results_dir=args.results_dir,
        output_path=args.output
    )
    
    # Validate
    is_valid = validate_merged_data(merged_df, args.model)
    
    if not is_valid:
        print(f"\n⚠ WARNING: Validation failed for {args.model}!")
        return 1
    
    print(f"\n{'='*60}")
    print("NEXT STEPS")
    print(f"{'='*60}")
    print(f"1. Merge other models:")
    print(f"   python scripts/llm_labeling_helper.py merge --model llama")
    print(f"   python scripts/llm_labeling_helper.py merge --model mixtral")
    print(f"")
    print(f"2. Run consensus voting and analysis:")
    print(f"   python scripts/llm_labeling_analysis.py")
    print(f"{'='*60}\n")
    
    return 0


def cmd_check_consistency(args):
    """Check if all LLMs labeled the same users."""
    is_consistent = check_user_consistency(
        qwen_path=args.qwen,
        llama_path=args.llama,
        mixtral_path=args.mixtral
    )
    
    if is_consistent:
        print("\n✓ All LLMs labeled the same users!")
        print("\nReady for consensus voting:")
        print("  python scripts/llm_labeling_analysis.py")
        return 0
    else:
        print("\n⚠ WARNING: User sets do not match!")
        print("\nPlease investigate why some users are missing.")
        return 1


def main():
    setup_logging()
    
    parser = argparse.ArgumentParser(
        description='LLM Labeling Helper - Data preparation utilities',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # ========================================================================
    # Subcommand: extract
    # ========================================================================
    extract_parser = subparsers.add_parser(
        'extract',
        help='Extract user list from labeled results'
    )
    extract_parser.add_argument(
        '--input',
        type=Path,
        required=True,
        help='Path to first LLM results (e.g., labeled_users_qwen.csv)'
    )
    extract_parser.add_argument(
        '--output',
        type=Path,
        required=True,
        help='Path to save username list (e.g., sampled_users.txt)'
    )
    extract_parser.set_defaults(func=cmd_extract)
    
    # ========================================================================
    # Subcommand: merge
    # ========================================================================
    merge_parser = subparsers.add_parser(
        'merge',
        help='Merge chunk files into final dataset'
    )
    merge_parser.add_argument(
        '--model',
        type=str,
        required=True,
        choices=['qwen', 'llama', 'mixtral'],
        help='Which model chunks to merge'
    )
    merge_parser.add_argument(
        '--results_dir',
        type=Path,
        default=Path('results/llm_labeling'),
        help='Directory containing chunk files (default: results/llm_labeling)'
    )
    merge_parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='Output path (default: results/llm_labeling/labeled_users_{model}.csv)'
    )
    merge_parser.set_defaults(func=cmd_merge)
    
    # ========================================================================
    # Subcommand: check-consistency
    # ========================================================================
    check_parser = subparsers.add_parser(
        'check-consistency',
        help='Verify all LLMs labeled the same users'
    )
    check_parser.add_argument(
        '--qwen',
        type=Path,
        required=True,
        help='Path to Qwen results'
    )
    check_parser.add_argument(
        '--llama',
        type=Path,
        required=True,
        help='Path to Llama results'
    )
    check_parser.add_argument(
        '--mixtral',
        type=Path,
        required=True,
        help='Path to Mixtral results'
    )
    check_parser.set_defaults(func=cmd_check_consistency)
    
    # ========================================================================
    # Parse and execute
    # ========================================================================
    args = parser.parse_args()
    
    if not hasattr(args, 'func'):
        parser.print_help()
        return 1
    
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())