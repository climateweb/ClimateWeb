from __future__ import annotations

import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import accuracy_score, f1_score, classification_report

from master.User_Node_Extension.config import GNNConfig, GraphExportConfig, GNNTrainingConfig
from master.User_Node_Extension.src.gnn.models import build_model as build_registered_model, MODEL_REGISTRY
from master.User_Node_Extension.src.gnn.utils import EarlyStopping, MetricsLogger, set_seed
from master.User_Node_Extension.src.neo4j_utils import batch_update_nodes


logger = logging.getLogger(__name__)


def load_data(export_config) -> Data:
    """
    Load exported graph data with masks from disk.
    
    Args:
        export_config: GraphExportConfig for output path
        
    Returns:
        PyG Data object with train/val/test masks
    """
    export_cfg = export_config or GraphExportConfig()
    
    # Load data with masks
    masked_data_path = Path("./data/graph_data_with_masks.pt")
    # masked_data_path = Path("./data/graph_data_with_masks_other.pt")
    print("load masked data successfully with masked_data_path:", masked_data_path)
    
    if not masked_data_path.exists():
        raise FileNotFoundError(
            f"Masked data not found at {masked_data_path}. "
            f"Please run scripts/run_create_masks.py first."
        )
    
    data: Data = torch.load(masked_data_path)
    logger.info(f"Loaded graph data with masks from {masked_data_path}")
    logger.info(f"Total nodes: {data.num_nodes}, Features: {data.num_features}")
    logger.info(f"Train nodes: {data.train_mask.sum()}, Val nodes: {data.val_mask.sum()}, Test nodes: {data.test_mask.sum()}")

    # Validation
    required_attrs = ['x', 'edge_index', 'y', 'train_mask', 'val_mask', 'test_mask']
    missing = [attr for attr in required_attrs if not hasattr(data, attr)]
    if missing:
        raise ValueError(f"Graph data missing required attributes: {missing}")
    
    return data

# Check class distribution
def validate_split_distribution(data):
    """Ensure all classes present in train/val/test."""
    train_labels = data.y[data.train_mask]
    val_labels = data.y[data.val_mask]
    test_labels = data.y[data.test_mask]
    
    train_classes = set(train_labels.unique().tolist())
    val_classes = set(val_labels.unique().tolist())
    test_classes = set(test_labels.unique().tolist())
    
    if len(train_classes) != len(val_classes):
        logger.warning(f"Class mismatch: Train has {len(train_classes)}, Val has {len(val_classes)}")
    
    return train_classes, val_classes, test_classes

def compute_class_weights(
    y: torch.Tensor,
    num_classes: int,
    strategy: str = "inverse_sqrt",
    smooth: float = 0.0
) -> torch.Tensor:
    """
    Compute class weights for imbalanced classification.
    
    Args:
        y: Label tensor [num_nodes], with -1 for unlabeled nodes
        num_classes: Total number of classes
        strategy: Weighting strategy
            - "uniform": No weighting (baseline)
            - "inverse": weight_i = 1 / count_i (aggressive)
            - "inverse_sqrt": weight_i = 1 / sqrt(count_i) (RECOMMENDED)
            - "effective_num": Based on effective number of samples (advanced)
        smooth: Smoothing factor to prevent extreme weights (0.0 = no smoothing)
        
    Returns:
        Class weights [num_classes]
        
    Example:
        >>> y = torch.tensor([0, 0, 0, 0, 1, 1, 2, -1, -1])  # 4:2:1 ratio, 2 unlabeled
        >>> weights = compute_class_weights(y, num_classes=3, strategy="inverse_sqrt")
        >>> print(weights)  # [0.5, 0.71, 1.0] (normalized)
    """
    # Count labeled samples per class
    labeled_mask = y >= 0
    y_labeled = y[labeled_mask]
    
    if len(y_labeled) == 0:
        raise ValueError("No labeled samples found")
    
    class_counts = torch.bincount(y_labeled, minlength=num_classes).float()
    
    # Check for empty classes
    empty_classes = (class_counts == 0).nonzero(as_tuple=True)[0]
    if len(empty_classes) > 0:
        raise ValueError(f"Classes {empty_classes.tolist()} have no samples")
    
    # Compute weights based on strategy
    if strategy == "uniform":
        weights = torch.ones(num_classes)
    
    elif strategy == "inverse":
        # Aggressive: weight_i = 1 / count_i
        weights = 1.0 / (class_counts + 1e-6)
    
    elif strategy == "gentle":
        # Fourth root for very soft weighting
        weights = 1.0 / (torch.pow(class_counts, 0.25) + 1e-6)
    
    elif strategy == "inverse_sqrt":
        # Balanced (RECOMMENDED): weight_i = 1 / sqrt(count_i)
        weights = 1.0 / (torch.sqrt(class_counts) + 1e-6)
    
    elif strategy == "effective_num":
        # Based on "Class-Balanced Loss Based on Effective Number of Samples" (Cui et al., CVPR 2019)
        # Effective number accounts for overlap in data distribution
        beta = 0.9999  # Hyperparameter (0.9999 for high imbalance)
        effective_num = 1.0 - torch.pow(beta, class_counts)
        weights = (1.0 - beta) / (effective_num + 1e-6)

    elif strategy == "inverse_sqrt_capped":
        # Balanced: weight_i = 1 / sqrt(count_i), but cap max weight
        raw_weights = 1.0 / (torch.sqrt(class_counts) + 1e-6)
        
        # Cap maximum weight to 3× average (prevents extreme upweighting)
        max_allowed = raw_weights.median() * 3.0
        weights = torch.clamp(raw_weights, max=max_allowed)
        
        logger.info(f"Capped weights: max_allowed={max_allowed:.3f}")
    
    elif strategy == "balanced_ratio":
        """
        Inverse sqrt with  max/min ratio.
        """
        # Compute inverse sqrt
        raw_weights = 1.0 / (torch.sqrt(class_counts) + 1e-6)
        
        # Find min and max
        min_w = raw_weights.min()
        max_w = raw_weights.max()
        
        # Set target ratio (e.g., 4:1)
        target_ratio = 4.0
        
        # Scale weights to fit within ratio
        if max_w / min_w > target_ratio:
            # Linear interpolation between uniform (1:1) and raw weights
            alpha = target_ratio / (max_w / min_w)
            uniform = torch.ones_like(raw_weights)
            weights = alpha * raw_weights + (1 - alpha) * uniform
        else:
            weights = raw_weights
        
        # Normalize
        weights = weights / weights.sum() * num_classes
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    # Apply smoothing (optional)
    if smooth > 0:
        # Interpolate between computed weights and uniform weights
        uniform_weights = torch.ones(num_classes)
        weights = (1 - smooth) * weights + smooth * uniform_weights
    
    # Normalize so weights sum to num_classes
    # This ensures average loss magnitude stays similar to unweighted loss
    weights = weights / weights.sum() * num_classes
    
    return weights


def log_class_weights(
    class_weights: torch.Tensor,
    class_names: Optional[List[str]] = None,
    class_counts: Optional[torch.Tensor] = None
) -> None:
    """
    Log class weights in human-readable format.
    
    Args:
        class_weights: Weight tensor [num_classes]
        class_names: Optional list of class names
        class_counts: Optional tensor of sample counts per class
    """
    num_classes = len(class_weights)
    
    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]
    
    logger.info("=" * 70)
    logger.info("CLASS WEIGHTS FOR IMBALANCED DATA")
    logger.info("=" * 70)
    
    # Header
    if class_counts is not None:
        logger.info(f"{'Class':<20} {'Count':>8} {'Weight':>8} {'Relative':>10}")
    else:
        logger.info(f"{'Class':<20} {'Weight':>8} {'Relative':>10}")
    
    logger.info("-" * 70)
    
    # Rows
    avg_weight = class_weights.mean().item()
    for i, (name, weight) in enumerate(zip(class_names, class_weights)):
        relative = weight / avg_weight
        
        if class_counts is not None:
            count = int(class_counts[i].item())
            logger.info(f"{name:<20} {count:>8} {weight:>8.3f} {relative:>10.2f}×")
        else:
            logger.info(f"{name:<20} {weight:>8.3f} {relative:>10.2f}×")
    
    logger.info("=" * 70)
    logger.info(f"Average weight: {avg_weight:.3f}")
    logger.info(f"Weight ratio (max/min): {class_weights.max() / class_weights.min():.2f}×")
    logger.info("=" * 70)

def get_warmup_multiplier(epoch: int, warmup_epochs: int, strategy: str) -> float:
    """
    Compute learning rate multiplier for warmup.
    
    Args:
        epoch: Current epoch (1-indexed)
        warmup_epochs: Total warmup epochs
        strategy: "linear", "cosine", or "none"
        
    Returns:
        LR multiplier (0-1)
    """
    if epoch >= warmup_epochs:
        return 1.0
    
    if strategy == "linear":
        return epoch / warmup_epochs
    elif strategy == "cosine":
        import math
        return 0.5 * (1 + math.cos(math.pi * (warmup_epochs - epoch) / warmup_epochs))
    else:
        return 1.0

def evaluate_with_per_class(
    model: torch.nn.Module,
    data: Data,
    mask: torch.Tensor,
    device: torch.device,
    class_weights: Optional[torch.Tensor] = None,
    track_per_class: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate model with optional per-class metrics.
    
    Returns:
        Dictionary with loss, accuracy, f1_macro, and optionally per_class_f1
    """
    model.eval()
    
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        
        # Loss (with optional class weights)
        if class_weights is not None:
            loss = F.cross_entropy(out[mask], data.y[mask], weight=class_weights).item()
        else:
            loss = F.cross_entropy(out[mask], data.y[mask]).item()
        
        # Predictions
        pred = out[mask].argmax(dim=-1)
        y_true = data.y[mask].cpu().numpy()
        y_pred = pred.cpu().numpy()
        
        # Metrics
        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        metrics = {
            'loss': loss,
            'accuracy': accuracy,
            'f1_macro': f1_macro,
        }
        
        # Per-class metrics
        if track_per_class:
            per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
            metrics['per_class_f1'] = per_class_f1.tolist()
    
    return metrics

def train_epoch(
    model: torch.nn.Module,
    data: Data,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    class_weights: Optional[torch.Tensor] = None,
    max_grad_norm: float = 1.0,
) -> float:
    """
    Train model for one epoch.
    
    Args:
        model: GNN model
        data: Graph data
        optimizer: Optimizer
        device: Device to train on
        
    Returns:
        Average training loss
    """
    model.train()
    optimizer.zero_grad()
    
    # Forward pass
    out = model(data.x, data.edge_index)
    
    # Compute loss only on training nodes
    # Use weighted loss
    if class_weights is not None:
        loss = F.cross_entropy(
            out[data.train_mask], 
            data.y[data.train_mask],
            weight=class_weights  # ← Apply class weights
        )
    else:
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    
    
    # Backward pass
    loss.backward()
    # Gradient clipping for stability when needed
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    
    return loss.item()


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    data: Data,
    mask: torch.Tensor,
    device: torch.device,
    class_weights: Optional[torch.Tensor] = None,
) -> Tuple[float, float, float]:
    """
    Evaluate model on a specific split.
    
    Args:
        model: GNN model
        data: Graph data
        mask: Boolean mask for the split (train/val/test)
        device: Device to evaluate on
        
    Returns:
        Tuple of (loss, accuracy, f1_macro)
    """
    model.eval()
    
    # Forward pass
    out = model(data.x, data.edge_index)
    
    # Compute loss
    # Use same loss as training for fair comparison
    if class_weights is not None:
        loss = F.cross_entropy(out[mask], data.y[mask], weight=class_weights).item()
    else:
        loss = F.cross_entropy(out[mask], data.y[mask]).item()
    
    # Compute predictions
    pred = out[mask].argmax(dim=-1)
    y_true = data.y[mask].cpu().numpy()
    y_pred = pred.cpu().numpy()
    
    # Compute metrics
    accuracy = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    return loss, accuracy, f1_macro


def train_model(
    gnn_config: Optional[GNNConfig] = None,
    training_config: Optional[GNNTrainingConfig] = None,
    export_config: Optional[GraphExportConfig] = None,
) -> Tuple[torch.nn.Module, Dict]:
    """
    Train GNN model with early stopping and learning rate scheduling.
    
    Args:
        gnn_config: GNN architecture configuration
        training_config: Training hyperparameters
        export_config: Graph data export configuration
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    # Initialize configs
    gnn_cfg = gnn_config or GNNConfig()
    train_cfg = training_config or GNNTrainingConfig()
    
    # Set random seed
    set_seed(train_cfg.seed)
    
    # Load data and infer number of classes
    data = load_data(export_config=export_config)
    clean_labels = data.y[data.y >= 0]
    num_classes = int(clean_labels.max().item() + 1)
    
    logger.info(f"Dataset: {data.num_nodes} nodes, {num_classes} classes")
    logger.info(f"Labeled: {len(clean_labels)} ({100 * len(clean_labels) / data.num_nodes:.1f}%)")  

    # Check the data distribution
    validate_split_distribution(data)

    # Class imbalance handling
    if training_config.use_class_weights:
        class_weights = compute_class_weights(
            y=data.y,
            num_classes=num_classes,
            strategy=training_config.class_weight_strategy
        )
        
        class_names = ["activist", "citizen", "journalist", "ngo",
                      "organization", "politician", "scientist/academic"]
        class_counts = torch.bincount(clean_labels, minlength=num_classes)
        log_class_weights(class_weights, class_names, class_counts)
    else:
        class_weights = None
    
    
    # Build model
    model = build_registered_model(
        gnn_cfg.model_name,
        data.num_features,
        gnn_cfg.hidden_channels,
        num_classes,
        gnn_cfg.dropout,
        num_layers=gnn_cfg.num_layers,
        use_batch_norm=gnn_cfg.use_batch_norm,
        use_residual=gnn_cfg.use_residual,
        aggr=gnn_cfg.aggr,
    )
    logger.info(f"Built {gnn_cfg.model_name} model")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    data = data.to(device)
    if class_weights is not None:
        class_weights = class_weights.to(device)
    logger.info(f"Using device: {device}")
    
    # Setup optimizer and scheduler
    optimizer = Adam(model.parameters(),
        lr=train_cfg.learning_rate, 
        weight_decay=train_cfg.weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=train_cfg.lr_scheduler_factor,
        patience=train_cfg.lr_scheduler_patience,
        min_lr=train_cfg.lr_scheduler_min,
        verbose=True
    )
    
    # Setup early stopping and logging
    early_stopping = EarlyStopping(
        patience=train_cfg.early_stopping_patience,
        min_delta=train_cfg.early_stopping_delta,
        mode='min'
    )
    
    metrics_logger = MetricsLogger(
        log_dir=train_cfg.results_dir / 'logs',
        experiment_name=f"{gnn_cfg.model_name}_{train_cfg.run_name}"
    )
    
    # Training loop
    logger.info("Starting training...")
    training_history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [],
        'val_loss': [], 'val_acc': [], 'val_f1': [],
        'learning_rates': []
    }

    if train_cfg.track_per_class_metrics:
        training_history['train_per_class_f1'] = []
        training_history['val_per_class_f1'] = []
    
    best_val_loss = float('inf')
    best_model_state = None
    
    for epoch in range(1, train_cfg.epochs + 1):
        # learning rate warmup
        if epoch <= train_cfg.warmup_epochs:
            lr_mult = get_warmup_multiplier(epoch, train_cfg.warmup_epochs, train_cfg.warmup_strategy)
            for param_group in optimizer.param_groups:
                param_group['lr'] = train_cfg.learning_rate * lr_mult

        # Train
        # train_loss = train_epoch(model, data, optimizer, device)
        train_loss = train_epoch(
            model, data, optimizer, device,
            class_weights=class_weights,
            max_grad_norm=train_cfg.max_grad_norm
        )
        
        # Evaluate on train and val
        train_metrics = evaluate_with_per_class(
            model, data, data.train_mask, device,
            class_weights=class_weights,
            track_per_class=train_cfg.track_per_class_metrics
        )
        val_metrics = evaluate_with_per_class(
            model, data, data.val_mask, device,
            class_weights=class_weights,
            track_per_class=train_cfg.track_per_class_metrics
        )

        # Learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        # Store metrics
        training_history['train_loss'].append(train_metrics['loss'])
        training_history['train_acc'].append(train_metrics['accuracy'])
        training_history['train_f1'].append(train_metrics['f1_macro'])
        training_history['val_loss'].append(val_metrics['loss'])
        training_history['val_acc'].append(val_metrics['accuracy'])
        training_history['val_f1'].append(val_metrics['f1_macro'])
        training_history['learning_rates'].append(current_lr)
        
        if train_cfg.track_per_class_metrics:
            training_history['train_per_class_f1'].append(train_metrics['per_class_f1'])
            training_history['val_per_class_f1'].append(val_metrics['per_class_f1'])
        
        # Log metrics
        metrics_logger.log_epoch(
            epoch=epoch,
            train_loss=train_metrics['loss'],
            train_acc=train_metrics['accuracy'],
            train_f1=train_metrics['f1_macro'],
            val_loss=val_metrics['loss'],
            val_acc=val_metrics['accuracy'],
            val_f1=val_metrics['f1_macro'],
            lr=current_lr
        )
        
        # Print progress
        if epoch % train_cfg.log_interval == 0:
            logger.info(
                f"Epoch {epoch:03d} | "
                f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.4f} F1: {train_metrics['f1_macro']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} F1: {val_metrics['f1_macro']:.4f} | "
                f"LR: {current_lr:.6f}"
            )
        
        # Save best model
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            best_model_state = model.state_dict().copy()
            
            if train_cfg.save_checkpoints:
                checkpoint_path = train_cfg.results_dir / 'checkpoints' / f"best_model_{train_cfg.run_name}.pt"
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': best_model_state,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_metrics['loss'],
                    'val_acc': val_metrics['accuracy'],
                    'val_f1': val_metrics['f1_macro'],
                    'class_weights': class_weights,
                    'config': {
                        'gnn_config': gnn_cfg,
                        'training_config': train_cfg,
                    }
                }, checkpoint_path)
                
                logger.info(f"Saved checkpoint: {checkpoint_path}")
        
        # Learning rate scheduling
        # scheduler.step(val_loss)
        if epoch > train_cfg.warmup_epochs:
            scheduler.step(val_metrics['loss'])
        
        # Early stopping
        early_stopping(val_metrics['loss'])
        if early_stopping.should_stop:
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        logger.info("Loaded best model from training")
    
    # Save training history
    metrics_logger.save_history(training_history)
    metrics_logger.close()

    return model, training_history

def train_model_with_resume(
    gnn_config: Optional[GNNConfig] = None,
    training_config: Optional[GNNTrainingConfig] = None,
    export_config: Optional[GraphExportConfig] = None,
    resume_from_checkpoint: bool = False,
) -> Tuple[torch.nn.Module, Dict]:
    """
    Train GNN model with option to resume from checkpoint.
    
    Args:
        gnn_config: GNN architecture configuration
        training_config: Training hyperparameters
        export_config: Graph data export configuration
        resume_from_checkpoint: Whether to resume from existing checkpoint
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    # Initialize configs
    gnn_cfg = gnn_config or GNNConfig()
    train_cfg = training_config or GNNTrainingConfig()
    
    # Set random seed
    set_seed(train_cfg.seed)
    
    # Load data and infer number of classes
    data = load_data(export_config=export_config)
    clean_labels = data.y[data.y >= 0]
    num_classes = int(clean_labels.max().item() + 1)
    
    logger.info(f"Dataset: {data.num_nodes} nodes, {num_classes} classes")
    logger.info(f"Labeled: {len(clean_labels)} ({100 * len(clean_labels) / data.num_nodes:.1f}%)")
    
    # Check the data distribution
    validate_split_distribution(data)
    
    # Class imbalance handling
    if training_config.use_class_weights:
        class_weights = compute_class_weights(
            y=data.y,
            num_classes=num_classes,
            strategy=training_config.class_weight_strategy
        )
        
        class_names = ["activist", "citizen", "journalist", "ngo",
                      "organization", "politician", "scientist/academic"]
        class_counts = torch.bincount(clean_labels, minlength=num_classes)
        log_class_weights(class_weights, class_names, class_counts)
    else:
        class_weights = None
    
    # Build model
    model = build_registered_model(
        gnn_cfg.model_name,
        data.num_features,
        gnn_cfg.hidden_channels,
        num_classes,
        gnn_cfg.dropout,
        num_layers=gnn_cfg.num_layers,
        use_batch_norm=gnn_cfg.use_batch_norm,
        use_residual=gnn_cfg.use_residual,
        aggr=gnn_cfg.aggr,
    )

    logger.info(f"Built {gnn_cfg.model_name} model")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    data = data.to(device)
    if class_weights is not None:
        class_weights = class_weights.to(device)
    logger.info(f"Using device: {device}")
    
    # Setup optimizer
    optimizer = Adam(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay
    )
    
    # Initialize training state
    start_epoch = 1
    training_history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [],
        'val_loss': [], 'val_acc': [], 'val_f1': [],
        'learning_rates': []
    }

    if train_cfg.track_per_class_metrics:
        training_history['train_per_class_f1'] = []
        training_history['val_per_class_f1'] = []
    
    best_val_loss = float('inf')
    
    # Resume from checkpoint if requested
    if resume_from_checkpoint:
        checkpoint_path = train_cfg.results_dir / 'checkpoints' / f"best_model_{train_cfg.run_name}.pt"
        
        if checkpoint_path.exists():
            logger.info(f"Resuming from checkpoint: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint['val_loss']
            
            # Load previous training history if exists
            history_file = train_cfg.results_dir / 'logs' / f"{gnn_cfg.model_name}_{train_cfg.run_name}_history.json"
            if history_file.exists():
                with open(history_file, 'r') as f:
                    training_history = json.load(f)
            
            logger.info(f"Resumed from epoch {checkpoint['epoch']}, best val_loss: {best_val_loss:.4f}")
        else:
            logger.warning(f"Checkpoint not found at {checkpoint_path}, starting from scratch")
    
    # Setup scheduler
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=train_cfg.lr_scheduler_factor,
        patience=train_cfg.lr_scheduler_patience,
        min_lr=train_cfg.lr_scheduler_min,
        verbose=True
    )
    
    # Setup early stopping and logging
    early_stopping = EarlyStopping(
        patience=train_cfg.early_stopping_patience,
        min_delta=train_cfg.early_stopping_delta,
        mode='min'
    )
    if resume_from_checkpoint and best_val_loss < float('inf'):
        early_stopping.best_score = best_val_loss  # Restore from checkpoint
    
    metrics_logger = MetricsLogger(
        log_dir=train_cfg.results_dir / 'logs',
        experiment_name=f"{gnn_cfg.model_name}_{train_cfg.run_name}"
    )
    
    # Training loop (starting from start_epoch)
    logger.info(f"Starting training from epoch {start_epoch}...")
    best_model_state = None
    
    for epoch in range(start_epoch, train_cfg.epochs + 1):
        # Learning rate warmup
        if epoch <= train_cfg.warmup_epochs:
            lr_mult = get_warmup_multiplier(epoch, train_cfg.warmup_epochs, train_cfg.warmup_strategy)
            for param_group in optimizer.param_groups:
                param_group['lr'] = train_cfg.learning_rate * lr_mult
        
        # Train
        train_loss = train_epoch(
            model, data, optimizer, device,
            class_weights=class_weights,
            max_grad_norm=train_cfg.max_grad_norm
        )
        
        # Evaluate on train and val
        train_metrics = evaluate_with_per_class(
            model, data, data.train_mask, device,
            class_weights=class_weights,
            track_per_class=train_cfg.track_per_class_metrics
        )
        val_metrics = evaluate_with_per_class(
            model, data, data.val_mask, device,
            class_weights=class_weights,
            track_per_class=train_cfg.track_per_class_metrics
        )
        
        # Learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        # Store metrics
        training_history['train_loss'].append(train_metrics['loss'])
        training_history['train_acc'].append(train_metrics['accuracy'])
        training_history['train_f1'].append(train_metrics['f1_macro'])
        training_history['val_loss'].append(val_metrics['loss'])
        training_history['val_acc'].append(val_metrics['accuracy'])
        training_history['val_f1'].append(val_metrics['f1_macro'])
        training_history['learning_rates'].append(current_lr)
        
        if train_cfg.track_per_class_metrics:
            training_history['train_per_class_f1'].append(train_metrics['per_class_f1'])
            training_history['val_per_class_f1'].append(val_metrics['per_class_f1'])
        
        # Log metrics
        metrics_logger.log_epoch(
            epoch=epoch,
            train_loss=train_metrics['loss'],
            train_acc=train_metrics['accuracy'],
            train_f1=train_metrics['f1_macro'],
            val_loss=val_metrics['loss'],
            val_acc=val_metrics['accuracy'],
            val_f1=val_metrics['f1_macro'],
            lr=current_lr
        )
        
        # Print progress
        if epoch % train_cfg.log_interval == 0:
            logger.info(
                f"Epoch {epoch:03d} | "
                f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.4f} F1: {train_metrics['f1_macro']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} F1: {val_metrics['f1_macro']:.4f} | "
                f"LR: {current_lr:.6f}"
            )
        
        # Save best model
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            best_model_state = model.state_dict().copy()
            
            if train_cfg.save_checkpoints:
                checkpoint_path = train_cfg.results_dir / 'checkpoints' / f"best_model_{train_cfg.run_name}.pt"
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': best_model_state,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_metrics['loss'],
                    'val_acc': val_metrics['accuracy'],
                    'val_f1': val_metrics['f1_macro'],
                    'class_weights': class_weights,
                    'config': {
                        'gnn_config': gnn_cfg,
                        'training_config': train_cfg,
                    }
                }, checkpoint_path)
                
                logger.info(f"Saved checkpoint: {checkpoint_path}")
        
        # Learning rate scheduling
        if epoch > train_cfg.warmup_epochs:
            scheduler.step(val_metrics['loss'])
        
        # Early stopping
        early_stopping(val_metrics['loss'])
        if early_stopping.should_stop:
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        logger.info("Loaded best model from training")
    
    # Save training history
    metrics_logger.save_history(training_history)
    metrics_logger.close()
    
    return model, training_history

def test_model(
    model: torch.nn.Module,
    data: Data,
    device: torch.device,
    training_config: Optional[GNNTrainingConfig] = None,
) -> Dict[str, float]:
    """
    Evaluate trained model on test set and save detailed metrics.
    
    Args:
        model: Trained GNN model
        data: Graph data
        device: Device
        training_config: Training configuration
        
    Returns:
        Dictionary of test metrics
    """
    train_cfg = training_config or GNNTrainingConfig()
    
    # Evaluate
    test_loss, test_acc, test_f1 = evaluate(model, data, data.test_mask, device)
    
    logger.info(f"Test Results | Loss: {test_loss:.4f} Acc: {test_acc:.4f} F1: {test_f1:.4f}")
    
    # Detailed classification report
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out[data.test_mask].argmax(dim=-1).cpu().numpy()
        y_true = data.y[data.test_mask].cpu().numpy()
    
    report = classification_report(y_true, pred, output_dict=True, zero_division=0)
    
    # Save metrics
    test_metrics = {
        'test_loss': test_loss,
        'test_accuracy': test_acc,
        'test_f1_macro': test_f1,
        'classification_report': report
    }
    
    metrics_path = train_cfg.results_dir / 'metrics' / f"test_metrics_{train_cfg.run_name}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(metrics_path, 'w') as f:
        json.dump(test_metrics, f, indent=2)
    
    logger.info(f"Saved test metrics to {metrics_path}")
    logger.info(f"\nClassification Report:\n{classification_report(y_true, pred, zero_division=0)}")
    
    return test_metrics


def run_inference(
    export_config: Optional[GraphExportConfig] = None,
    gnn_config: Optional[GNNConfig] = None,
    training_config: Optional[GNNTrainingConfig] = None,
    save_csv: bool = True,
) -> List[Dict[str, Any]]:
    """
    Run inference on all nodes in the graph using trained model.
    
    Args:
        export_config: GraphExportConfig for data path
        gnn_config: GNNConfig for model settings
        training_config: Training configuration
        save_csv: If True, save predictions to CSV file
        
    Returns:
        List of prediction dictionaries with id, prediction, confidence
    """
    import pandas as pd
    
    train_cfg = training_config or GNNTrainingConfig()
    gnn_cfg = gnn_config or GNNConfig()
    
    # Load data
    data = load_data(export_config=export_config)
    
    # Infer number of classes
    clean_labels = data.y[data.y >= 0]
    num_classes = int(clean_labels.max().item() + 1)
    
    # Load best model
    checkpoint_path = train_cfg.results_dir / 'checkpoints' / f"best_model_{train_cfg.run_name}.pt"
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    model = build_registered_model(
        gnn_cfg.model_name,
        data.num_features,
        gnn_cfg.hidden_channels,
        num_classes,
        gnn_cfg.dropout,
        num_layers=gnn_cfg.num_layers,
        use_batch_norm=gnn_cfg.use_batch_norm,
        use_residual=gnn_cfg.use_residual,
        aggr=gnn_cfg.aggr,
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    logger.info(f"Loaded model from {checkpoint_path}")
    logger.info(f"Model trained for {checkpoint['epoch']} epochs with val_loss={checkpoint['val_loss']:.4f}")
    
    # Move to device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    data = data.to(device)

    # Run inference
    logger.info("Running inference on full graph...")
    logger.info(f"Total nodes: {data.num_nodes:,}")
    
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probs = torch.softmax(logits, dim=-1)
        predictions = probs.argmax(dim=-1)
    
    logger.info("Inference completed. Collecting results...")
    
    if hasattr(data, 'label_mapping') and data.label_mapping:
        # label_mapping is {string_label: idx}
        idx_to_label = {v: k for k, v in data.label_mapping.items()}
        logger.info(f"Using stored label mapping: {data.label_mapping}")
    else:
        # Fallback: use default 8-class mapping
        idx_to_label = {
            0: "activist",
            1: "citizen",
            2: "journalist",
            3: "ngo",
            4: "organization",
            # 5: "other",
            5: "politician",
            6: "scientist/academic"
        }
        logger.warning("No label mapping found in data. Using default 8-class mapping.")
    
    # Get node IDs (usernames)
    node_ids = getattr(data, "node_ids", None)
    if node_ids is None:
        logger.warning("No node_ids found in data. Using numeric indices as IDs.")
        node_ids = list(range(data.num_nodes))
    
    rows = []
    for idx, node_id in enumerate(node_ids):
        pred_idx = int(predictions[idx].item())
        pred_label = idx_to_label.get(pred_idx, f"unknown_{pred_idx}")
        
        rows.append({
            "username": str(node_id),           # Username (string)
            "actor_type": pred_label,            # Predicted class (string)
            "prediction_idx": pred_idx,          # Class index (int) - for Neo4j
            "confidence": float(probs[idx].max().item()),  # Confidence score
        })
    
    logger.info(f"Generated predictions for {len(rows):,} nodes")
    
    if save_csv:
        # Create predictions directory
        predictions_dir = train_cfg.results_dir / 'predictions'
        predictions_dir.mkdir(parents=True, exist_ok=True)
        
        # Create DataFrame
        df = pd.DataFrame(rows)
        
        # Save full predictions (all columns)
        full_csv_path = predictions_dir / f'predictions_{train_cfg.run_name}.csv'
        df.to_csv(full_csv_path, index=False)
        logger.info(f"Saved full predictions to: {full_csv_path}")
        logger.info(f"  Columns: {list(df.columns)}")
        
        logger.info("=" * 70)
        logger.info("PREDICTION STATISTICS")
        logger.info("=" * 70)
        
        # Class distribution
        class_counts = df['actor_type'].value_counts().sort_index()
        logger.info(f"Predicted class distribution:")
        for actor_type, count in class_counts.items():
            percentage = 100 * count / len(df)
            logger.info(f"  {actor_type:20s}: {count:7,} ({percentage:5.2f}%)")
        
        # Confidence statistics
        logger.info(f"\nConfidence statistics:")
        logger.info(f"  Mean:   {df['confidence'].mean():.4f}")
        logger.info(f"  Median: {df['confidence'].median():.4f}")
        logger.info(f"  Std:    {df['confidence'].std():.4f}")
        logger.info(f"  Min:    {df['confidence'].min():.4f}")
        logger.info(f"  Max:    {df['confidence'].max():.4f}")
        
        # High confidence predictions
        high_conf = (df['confidence'] > 0.9).sum()
        logger.info(f"\nHigh confidence (>0.9): {high_conf:,} ({100*high_conf/len(df):.2f}%)")
        
        # Low confidence predictions
        low_conf = (df['confidence'] < 0.5).sum()
        logger.info(f"Low confidence (<0.5):  {low_conf:,} ({100*low_conf/len(df):.2f}%)")
        
        logger.info("=" * 70)
        
        # Save statistics to file
        stats_path = predictions_dir / f'prediction_stats_{train_cfg.run_name}.txt'
        with open(stats_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("PREDICTION STATISTICS\n")
            f.write("=" * 70 + "\n")
            f.write(f"Total predictions: {len(df):,}\n")
            f.write(f"Model: {gnn_cfg.model_name}\n")
            f.write(f"Checkpoint: {checkpoint_path}\n")
            f.write(f"Trained epochs: {checkpoint['epoch']}\n\n")
            
            f.write("Class distribution:\n")
            for actor_type, count in class_counts.items():
                percentage = 100 * count / len(df)
                f.write(f"  {actor_type:20s}: {count:7,} ({percentage:5.2f}%)\n")
            
            f.write(f"\nConfidence statistics:\n")
            f.write(f"  Mean:   {df['confidence'].mean():.4f}\n")
            f.write(f"  Median: {df['confidence'].median():.4f}\n")
            f.write(f"  Std:    {df['confidence'].std():.4f}\n")
            f.write(f"  Min:    {df['confidence'].min():.4f}\n")
            f.write(f"  Max:    {df['confidence'].max():.4f}\n")
            
        logger.info(f"Saved statistics to: {stats_path}")
    
    return rows

def write_back(
    rows: List[Dict[str, float]],
    pipeline_config = None,
) -> None:
    """
    Write predictions back to Neo4j.
    
    Args:
        rows: List of prediction dictionaries
        pipeline_config: PipelineConfig for Cypher update query
    """
    if not rows:
        logger.warning("No rows to write back to Neo4j.")
        return
    
    try:
        from master.User_Node_Extension.config import PipelineConfig
        pipeline_cfg = pipeline_config or PipelineConfig()
        
        batch_update_nodes(
            rows, 
            cypher_template=pipeline_cfg.cypher_queries["update_gnn_prediction"]
        )
        logger.info(f"Successfully wrote {len(rows)} predictions to Neo4j.")
    
    except Exception as e:
        logger.error(f"Failed to write to Neo4j: {e}")
        logger.info("Saving predictions to file as fallback...")
        
        # Fallback: Save to CSV
        # which is not the best
        import pandas as pd
        fallback_path = Path("results/gnn/predictions/fallback_predictions.csv")
        fallback_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(fallback_path, index=False)
        logger.info(f"Predictions saved to {fallback_path}")


def main(
    export_config: Optional[GraphExportConfig] = None,
    gnn_config: Optional[GNNConfig] = None,
    training_config: Optional[GNNTrainingConfig] = None,
    pipeline_config = None,
    resume: bool = False,
    test_mode: bool = False,
) -> None:
    """
    Main training and inference pipeline.
    
    Args:
        export_config: GraphExportConfig for data paths
        gnn_config: GNNConfig for model settings
        training_config: Training configuration
        pipeline_config: PipelineConfig for Neo4j queries
        resume: Whether to resume from checkpoint
        test_mode: If True, run quick test with limited data
        exam_mode: If True, skip run inference and write back to neo4j
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger.info("="*60)
    logger.info("Starting GNN Training Pipeline")
    if test_mode:
        logger.info("MODE: TEST (Quick validation)")
    if resume:
        logger.info("MODE: Resume from checkpoint")
    logger.info("="*60)
    
    # Load data
    data = load_data(export_config=export_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(device)
    
    # Optional: Subset data for test mode
    if test_mode:
        logger.info("TEST MODE: Using subset of data for quick validation")
        # Use only 10% of nodes for testing
        num_test_nodes = min(50000, data.num_nodes)  # Cap at 50k for speed
        test_indices = torch.randperm(data.num_nodes)[:num_test_nodes]
        
        # Note: For simplicity, keep full graph but only train on subset
        # Proper subgraph sampling would require more complex logic
        logger.info(f"TEST MODE: Using {num_test_nodes} nodes")
    
    # Train model
    logger.info("\n" + "="*60)
    logger.info("PHASE 1: Model Training")
    logger.info("="*60)
    
    if resume:
        model, history = train_model_with_resume(
            gnn_config=gnn_config,
            training_config=training_config,
            export_config=export_config,
            resume_from_checkpoint=True
        )
    else:
        model, history = train_model(
            gnn_config=gnn_config,
            training_config=training_config,
            export_config=export_config
        )
    
    # Test model
    logger.info("\n" + "="*60)
    logger.info("PHASE 2: Model Testing")
    logger.info("="*60)
    test_metrics = test_model(model, data, device, training_config=training_config)
    
    # Skip inference and write-back in test mode
    if test_mode:
        logger.info("\n" + "="*60)
        logger.info("TEST MODE: Skipping full graph inference and Neo4j write-back")
        logger.info("="*60)
        logger.info("Pipeline validation complete!")
        return
    
    # Run inference (full mode only)
    logger.info("\n" + "="*60)
    logger.info("PHASE 3: Full Graph Inference")
    logger.info("="*60)
    rows = run_inference(
        export_config=export_config,
        gnn_config=gnn_config,
        training_config=training_config
    )
    
    # Write back to Neo4j (if pipeline_config provided)
    if pipeline_config is not None:
        logger.info("\n" + "="*60)
        logger.info("PHASE 4: Write Back to Neo4j")
        logger.info("="*60)
        write_back(rows, pipeline_config=pipeline_config)
    else:
        logger.info("\n" + "="*60)
        logger.info("PHASE 4: Neo4j Write-back SKIPPED")
        logger.info("="*60)
    
    logger.info("\n" + "="*60)
    logger.info("GNN Pipeline Completed Successfully!")
    logger.info("="*60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    args = parser.parse_args()
    
    main(resume=args.resume)