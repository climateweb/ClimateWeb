#!/usr/bin/env python3.11
"""
GNN Training Script for User Classification on Climate Discourse Graph

Data Source Options:
    - Neo4j database
    - CSV file
    - Parquet file (default)

Model Options:
    - GraphSAGE as baseline
    - DeepGraphSAGE with enhancements

Mode Options:
    - test: Quick pipeline test (2 epochs, small subset)
    - train: Full training mode
    - inference: Only run inference on trained model

Input Data:
    - Preprocessed graph data with train/val/test masks titled 'data/graph_with_masks.pt'

Key Features:
    - Semi-supervised learning on ~213k nodes (20k labeled)
    - Class imbalance handling with weighted loss
    - Early stopping and learning rate scheduling
    - Comprehensive experiment tracking
    - SLURM cluster integration

Usage:
    See scripts/run_train_gnn.py for CLI interface
    See slurm_scripts/gnn/train_gnn.sh for cluster deployment

    # Activate virtual environment
    source .venv_tp/bin/activate
    # Test mode (quick pipeline validation)
    python scripts/run_train_gnn.py --mode test
    # Full training mode
    python scripts/run_train_gnn.py --mode train
    # Inference only mode
    python scripts/run_train_gnn.py --mode inference

Architecture:
    src/gnn/models.py - GNN architectures (GraphSAGE, DeepGraphSAGE)
    src/gnn/train.py - Training loop, evaluation, inference
    src/gnn/utils.py - Utilities (seed setting, early stopping, logging)

"""
from __future__ import annotations

import sys
import argparse
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from master.User_Node_Extension.src.gnn.train import main as train_main
from master.User_Node_Extension.config import GNNConfig, GNNTrainingConfig, GraphExportConfig, PipelineConfig


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Train GNN for user classification on climate discourse graph",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # ============================================================================
    # Mode Selection
    # ============================================================================
    parser.add_argument(
        '--mode',
        type=str,
        choices=['test', 'train', 'inference'],
        default='train',
        help="""
        Execution mode:
        - test: Quick pipeline test (2 epochs, small subset)
        - train: Full training mode
        - inference: Only run inference on trained model
        """
    )
    
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume training from checkpoint'
    )
    
    # ============================================================================
    # Model Configuration
    # ============================================================================
    parser.add_argument(
        '--model-name',
        type=str,
        default='DeepGraphSAGE',
        choices=['GraphSAGE', 'DeepGraphSAGE'],
        help='GNN model architecture'
    )
    
    parser.add_argument(
        '--hidden-channels',
        type=int,
        default=128,
        help='Hidden layer dimension'
    )
    
    parser.add_argument(
        '--num-layers',
        type=int,
        default=3,
        help='Number of GNN layers'
    )
    
    parser.add_argument(
        '--dropout',
        type=float,
        default=0.3,
        help='Dropout rate'
    )
    
    parser.add_argument(
        '--aggr',
        type=str,
        default='mean',
        choices=['mean', 'max', 'lstm'],
        help='Aggregation method for GraphSAGE'
    )
    
    # ============================================================================
    # Training Configuration
    # ============================================================================
    parser.add_argument(
        '--epochs',
        type=int,
        default=200,
        help='Number of training epochs (ignored in test mode)'
    )
    
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=0.01,
        help='Learning rate'
    )
    
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=5e-4,
        help='Weight decay (L2 regularization)'
    )
    
    parser.add_argument(
        '--early-stopping-patience',
        type=int,
        default=20,
        help='Early stopping patience'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )

    parser.add_argument(
        '--use-class-weights',
        action='store_true',  #  Changed from type=bool
        help='Enable class weights to solve class imbalance (default: disabled)'
    )

    parser.add_argument(
        '--class-weight-strategy',
        type=str,
        default='gentle',
        choices=['uniform', 'gentle', 'inverse', 'effective_num', 'inverse_sqrt', 'inverse_sqrt_capped'],
        help='Class weight strategy (only used if --use-class-weights is set)',
    )
    
    # ============================================================================
    # Experiment Tracking
    # ============================================================================
    parser.add_argument(
        '--run-name',
        type=str,
        default='graphsage_run1',
        help='Experiment name for logging and checkpointing'
    )
    
    parser.add_argument(
        '--results-dir',
        type=str,
        default='results/gnn',
        help='Directory for saving results'
    )
    
    parser.add_argument(
        '--use-tensorboard',
        action='store_true',
        help='Enable TensorBoard logging'
    )
    
    # ============================================================================
    # Data Configuration
    # ============================================================================
    parser.add_argument(
        '--data-path',
        type=str,
        default='data',
        help='Path to data directory'
    )
    
    parser.add_argument(
        '--skip-neo4j-writeback',
        action='store_true',
        help='Skip writing predictions back to Neo4j (useful for testing)'
    )
    
    return parser.parse_args()


def create_configs_from_args(args):
    """
    Create configuration objects from command line arguments.
    
    Args:
        args: Parsed command line arguments
        
    Returns:
        Tuple of (GNNConfig, GNNTrainingConfig, GraphExportConfig, PipelineConfig)
    """
    # GNN Model Config
    gnn_config = GNNConfig(
        model_name=args.model_name,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        dropout=args.dropout,
        aggr=args.aggr,
    )
    
    # Training Config
    training_config = GNNTrainingConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.early_stopping_patience,
        seed=args.seed,
        results_dir=Path(args.results_dir),
        run_name=args.run_name,
        use_tensorboard=args.use_tensorboard,
        use_class_weights=args.use_class_weights,
        class_weight_strategy=args.class_weight_strategy,
    )
    
    # Modify config for test mode
    if args.mode == 'test':
        print("=" * 60)
        print("TEST MODE ACTIVATED")
        print("=" * 60)
        print("Running quick pipeline test with:")
        print("  - Epochs: 2 (override)")
        print("  - Early stopping: disabled")
        print("  - Checkpointing: disabled")
        print("  - Neo4j write-back: skipped")
        print("=" * 60)
        
        training_config.epochs = 2  # Quick test
        training_config.early_stopping_patience = 999  # Disable early stopping
        training_config.save_checkpoints = False  # Don't save checkpoints
        training_config.log_interval = 1  # Log every epoch
        args.skip_neo4j_writeback = True  # Skip write-back in test mode
    
    # Graph Export Config (for loading data)
    export_config = GraphExportConfig()
    
    # Pipeline Config (for Neo4j operations)
    pipeline_config = PipelineConfig()
    
    return gnn_config, training_config, export_config, pipeline_config


def main():
    """Main entry point with argument parsing"""
    
    # Parse arguments
    args = parse_args()
    
    # Create configs
    gnn_config, training_config, export_config, pipeline_config = create_configs_from_args(args)
    
    # Print configuration
    print("\n" + "=" * 60)
    print("CONFIGURATION")
    print("=" * 60)
    print(f"Mode: {args.mode}")
    print(f"Model: {args.model_name}")
    print(f"Hidden Channels: {args.hidden_channels}")
    print(f"Num Layers: {args.num_layers}")
    print(f"Dropout: {args.dropout}")
    print(f"Epochs: {training_config.epochs}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Seed: {args.seed}")
    print(f"Run Name: {args.run_name}")
    print(f"Results Dir: {args.results_dir}")
    print(f"Resume: {args.resume}")
    print(f"Skip Neo4j Write-back: {args.skip_neo4j_writeback}")
    print("=" * 60 + "\n")
    
    # Execute based on mode
    if args.mode == 'test':
        print("=" * 60)
        print("TEST MODE ACTIVATED")
        print("=" * 60)
        
        # Create test-specific config
        training_config = GNNTrainingConfig.create_test_config(
            base_config=training_config
        )
        args.skip_neo4j_writeback = True

        print("\nRunning in TEST mode - validating pipeline...")
        train_main(
            export_config=export_config,
            gnn_config=gnn_config,
            training_config=training_config,
            pipeline_config=pipeline_config if not args.skip_neo4j_writeback else None,
            resume=args.resume,
            test_mode=True,
        )

        print("\n" + "=" * 60)
        print("TEST MODE COMPLETED SUCCESSFULLY!")
        print("Pipeline is working correctly. Ready for full training.")
        print("=" * 60)
        
    elif args.mode == 'train':
        # Full training mode
        print("Running in TRAIN mode - full training...")
        train_main(
            export_config=export_config,
            gnn_config=gnn_config,
            training_config=training_config,
            pipeline_config=pipeline_config if not args.skip_neo4j_writeback else None,
            resume=args.resume,
            test_mode=False,
        )
        
    elif args.mode == 'inference':
        # Inference only mode
        print("Running in INFERENCE mode - predictions only...")
        from master.User_Node_Extension.src.gnn.train import run_inference, write_back
        
        # Run inference
        rows = run_inference(
            export_config=export_config,
            gnn_config=gnn_config,
            training_config=training_config,
        )
        
        # Write back (if not skipped)
        if not args.skip_neo4j_writeback:
            write_back(rows, pipeline_config=pipeline_config)
        else:
            print(f"Skipping Neo4j write-back. Generated {len(rows)} predictions.")
            # Optionally save to file
            import pandas as pd
            output_path = Path(args.results_dir) / 'predictions' / f'{args.run_name}_predictions.csv'
            output_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(output_path, index=False)
            print(f"Predictions saved to: {output_path}")


if __name__ == "__main__":
    main()