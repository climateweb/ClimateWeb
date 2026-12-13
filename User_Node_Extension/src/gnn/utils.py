from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional
from typing import Dict, List, Any, Optional

import numpy as np
import torch
import os


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for practical reproducibility.
    
    Note: This provides practical determinism (sufficient for research)
    but not strict determinism (which requires 2-3x more GPU memory).
    Variance typically <1% accuracy across runs.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Memory-efficient setting for large graphs
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    print(f"Seed {seed} set (practical determinism mode)")


class EarlyStopping:
    """
    Early stopping utility to stop training when validation metric stops improving.
    """
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'min'
    ):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'min' for loss, 'max' for accuracy
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False
        
    def __call__(self, score: float) -> None:
        """
        Update early stopping state.
        
        Args:
            score: Current validation metric
        """
        if self.best_score is None:
            self.best_score = score
            return
        
        # Check if improved
        if self.mode == 'min':
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
    
    def state_dict(self) -> Dict:
        """Get state for checkpointing."""
        return {
            'best_score': self.best_score,
            'counter': self.counter,
            'should_stop': self.should_stop,
        }
    
    def load_state_dict(self, state: Dict) -> None:
        """Restore state from checkpoint."""
        self.best_score = state['best_score']
        self.counter = state['counter']
        self.should_stop = state['should_stop']


class MetricsLogger:
    """
    Logger for training metrics with support for file and TensorBoard logging.
    """
    
    def __init__(
        self,
        log_dir: Path,
        experiment_name: str = 'experiment',
        use_tensorboard: bool = False
    ):
        """
        Args:
            log_dir: Directory to save logs
            experiment_name: Name of experiment
            use_tensorboard: Whether to use TensorBoard (requires tensorboard installation)
        """
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # File logging
        self.log_file = self.log_dir / f"{experiment_name}.jsonl"
        
        # TensorBoard logging (optional)
        self.writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                tb_dir = self.log_dir / 'tensorboard' / experiment_name
                self.writer = SummaryWriter(log_dir=str(tb_dir))
            except ImportError:
                print("TensorBoard not installed. Skipping TensorBoard logging.")
    
    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        train_f1: float,
        val_loss: float,
        val_acc: float,
        val_f1: float,
        lr: float
    ) -> None:
        """
        Log metrics for one epoch.
        
        Args:
            epoch: Epoch number
            train_loss: Training loss
            train_acc: Training accuracy
            train_f1: Training F1 score
            val_loss: Validation loss
            val_acc: Validation accuracy
            val_f1: Validation F1 score
            lr: Learning rate
        """
        # File logging
        log_entry = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'train_f1': train_f1,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_f1': val_f1,
            'lr': lr
        }
        
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
        
        # TensorBoard logging
        if self.writer:
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/val', val_acc, epoch)
            self.writer.add_scalar('F1/train', train_f1, epoch)
            self.writer.add_scalar('F1/val', val_f1, epoch)
            self.writer.add_scalar('Learning_Rate', lr, epoch)
    
    def save_history(self, history: dict) -> None:
        """
        Save complete training history to JSON file.
        
        Args:
            history: Dictionary of training history
        """
        history_file = self.log_dir / f"{self.experiment_name}_history.json"
        with open(history_file, 'w') as f:
            json.dump(history, f, indent=2)
    
    def close(self) -> None:
        """Close TensorBoard writer if exists."""
        if self.writer:
            self.writer.close()