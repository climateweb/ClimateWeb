#!/usr/bin/env python3.11
"""
LLM Labeling Pipeline with Chunking Support

Data Source Options:
    - Neo4j database
    - CSV file
    - Parquet file (default)

Model Options:
    - Qwen locally hosted
    - Llama locally hosted
    - Mixtral locally hosted

Usage:
  see folder slurm_scripts/labeler/run_model_labeling and slurm_scripts/labeler/run_master_labeling.sh mastering all chunks
  # Activate virtual environment
  source .venv_tp/bin/activate
  # Test mode (10 users)
  python scripts/run_llm_labeling.py --model qwen --test_mode
  
  # Full run with default 10% sampling (Qwen - will sample 10% stratified)
  python scripts/run_llm_labeling.py --model qwen 
  
  # Full run with custom sampling ratio (e.g., 20% = 0.2)
  python scripts/run_llm_labeling.py --model qwen --sample_p 0.2
  
  # Llama using same users as Qwen (requires user list from Qwen results)
  # After running Qwen labeling and merging results, extract user list:
  #   source .venv_tp/bin/activate
  #   python scripts/llm_labeling_helper.py extract \
  #       --input results/llm_labeling/labeled_users_qwen.csv \
  #       --output results/llm_labeling/sampled_users.txt
  # Then run Llama labeling:
  #   python scripts/run_llm_labeling.py --model llama \
  #       --user_list results/llm_labeling/sampled_users.txt

  # Mixtral (same as Llama)
  #   python scripts/run_llm_labeling.py --model mixtral \
  #       --user_list results/llm_labeling/sampled_users.txt

  # Chunked mode for parallel processing (handled by SLURM scripts)
  #   python scripts/run_llm_labeling.py --model qwen \
  #       --chunk_start 0 --chunk_end 6000

"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

# Add root directory to path
ROOT_DIR = Path(__file__).resolve().parent.parent  # Go up from scripts/ to root
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from master.User_Node_Extension.src.labeling.llm_labeler import run_labeling_pipeline
from master.User_Node_Extension.config import LLAMA_CONFIG, QWEN_CONFIG, MIXTRAL_CONFIG, Neo4jConfig, PipelineConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description='LLM Labeling Pipeline with Chunking Support'
    )
    
    # Model selection
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        choices=['qwen', 'llama', 'mixtral'],
        help='Which model to use (qwen, llama, or mixtral)'
    )
    
    # Data source
    parser.add_argument(
        '--data_source',
        type=str,
        default='parquet',
        choices=['neo4j', 'csv', 'parquet'],
        help='Data source type'
    )
    
    parser.add_argument(
        '--data_path',
        type=Path,
        default=ROOT_DIR / "data" / "user_documents" / "active_user_document_clean.parquet",
        help='Path to data file (if not using neo4j)'
    )
    
    # User list for matching samples
    parser.add_argument(
        '--user_list',
        type=Path,
        default=None,
        help='Path to text file with usernames (one per line) to label exact same users'
    )

    # Sampling parameters
    parser.add_argument(
        '--sample_p',
        type=float,
        default=0.1,
        help='Sample ratio for stratified sampling (0.0-1.0, default: 0.1 = 10%%)'
    )
    
    # Chunking parameters
    parser.add_argument(
        '--chunk_start',
        type=int,
        default=None,
        help='Start index for chunking (0-based, inclusive)'
    )
    
    parser.add_argument(
        '--chunk_end',
        type=int,
        default=None,
        help='End index for chunking (exclusive)'
    )
    
    # Test mode
    parser.add_argument(
        '--test_mode',
        action='store_true',
        help='Run on only 10 users for testing'
    )
    
    # Output configuration
    parser.add_argument(
        '--output_dir',
        type=Path,
        default=ROOT_DIR / "results",
        help='Directory to save results'
    )
    
    parser.add_argument(
        '--output_name',
        type=str,
        default=None,
        help='Custom output filename (default: auto-generated)'
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Select model config defined in config.py
    if args.model == 'qwen':
        chosen_config = QWEN_CONFIG
    elif args.model == 'llama':
        chosen_config = LLAMA_CONFIG
    elif args.model == 'mixtral':
        chosen_config = MIXTRAL_CONFIG
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    # Validate data path
    if args.data_source != "neo4j" and not args.data_path.exists():
        print(f"ERROR: Data file not found at {args.data_path}")
        return 1
    
    # Validate user list if provided
    if args.user_list and not args.user_list.exists():
        print(f"ERROR: User list file not found at {args.user_list}")
        return 1
    
    # Validate sample_p
    if args.sample_p <= 0 or args.sample_p > 1:
        print(f"ERROR: sample_p must be between 0.0 and 1.0 (got {args.sample_p})")
        return 1

    
    # Determine mode
    if args.test_mode:
        mode_str = "TEST MODE (10 users)"
        chunk_str = "N/A"
    elif args.user_list:
        mode_str = "USER LIST MODE (matching specific users)"
        chunk_str = f"From {args.user_list}"
    elif args.chunk_start is not None and args.chunk_end is not None:
        mode_str = "CHUNKED MODE"
        chunk_str = f"{args.chunk_start} - {args.chunk_end}"
    else:
        mode_str = f"FULL MODE ({args.sample_p*100:.0f}% stratified sample)"
        chunk_str = "All"
    
    # Print configuration
    print(f"\n{'='*60}")
    print(f"LLM LABELING PIPELINE")
    print(f"{'='*60}")
    print(f"Model: {chosen_config.model_id}")
    print(f"Provider: {chosen_config.provider}")
    print(f"Mode: {mode_str}")
    print(f"User range: {chunk_str}")
    print(f"Data source: {args.data_source}")
    if args.data_source != "neo4j":
        print(f"Data path: {args.data_path}")
    if args.user_list:
        print(f"User list: {args.user_list}")
    print(f"Output dir: {args.output_dir}")
    print(f"{'='*60}\n")
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate output filename if not provided
    # CSV as default output for compatibility with merge/agreement scripts
    if args.output_name is None:
        if args.test_mode:
            args.output_name = f"labeled_users_{args.model}_test.csv"
        elif args.chunk_start is not None:
            chunk_id = args.chunk_start // 6000 + 1
            args.output_name = f"labeled_users_{args.model}_chunk{chunk_id}.csv"
        else:
            args.output_name = f"labeled_users_{args.model}_full.csv"
    
    output_path = args.output_dir / args.output_name
    print(f"Output will be saved to: {output_path}\n")
    
    neo4j_config = Neo4jConfig()
    pipeline_config = PipelineConfig()
    
    # Run the labeling pipeline
    try:
        stats = run_labeling_pipeline(
            config=chosen_config,
            sample_p=args.sample_p,
            test_mode=args.test_mode,
            data_source=args.data_source,
            data_path=args.data_path if args.data_source != "neo4j" else None,
            user_list_path=args.user_list,
            chunk_start=args.chunk_start,
            chunk_end=args.chunk_end,
            output_path=output_path,
            neo4j_config=neo4j_config,
            pipeline_config=pipeline_config,
        )
        
        print(f"\n{'='*60}")
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"{'='*60}")
        print(f"Total users processed: {stats['total_processed']}")
        print(f"Errors: {stats['errors']}")
        print(f"\n✓ Results saved to: {output_path}")
        
        print(f"\nLabel distribution:")
        for label, count in sorted(stats['label_counts'].items(), key=lambda x: -x[1]):
            pct = count / stats['total_processed'] * 100 if stats['total_processed'] > 0 else 0
            print(f"  {label}: {count} ({pct:.1f}%)")
        
        print(f"{'='*60}\n")
        
        return 0
        
    except Exception as e:
        print(f"\nERROR: Pipeline failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())