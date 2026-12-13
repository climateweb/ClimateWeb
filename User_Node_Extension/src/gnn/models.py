from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv, BatchNorm


# ============================================================================
# Original Simple Models (Keep for baseline comparison)
# ============================================================================

class GraphSAGEModel(nn.Module):
    """
    Original 2-layer GraphSAGE - Simple baseline
    Hamilton, W., Ying, Z., & Leskovec, J. (2017). Inductive Representation Learning on Large Graphs. NeurIPS 2017.

    agg: default "mean"
    """
    def __init__(
        self, in_channels: int, hidden_channels: int, num_classes: int, dropout: float = 0.3
    ):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index):
        """
        Forward pass through DeepGraphSAGE.
        
        Args:
            x: Node feature matrix [num_nodes, in_channels]
            edge_index: Edge connectivity [2, num_edges]
            
        Returns:
            Node embeddings [num_nodes, num_classes] (logits, not probabilities)
        """
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x

# ============================================================================
# Enhanced Models
# ============================================================================

class DeepGraphSAGEModel(nn.Module):
    """
    Enhanced GraphSAGE with:
    - Configurable depth (3-4 layers recommended)
    - Residual connections for gradient flow
    - Batch normalization for stability
    - Flexible aggregation methods
    
    Recommended for climate discourse with complex multi-hop patterns.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        num_layers: int = 4,
        dropout: float = 0.3,
        aggr: str = 'mean',
        use_batch_norm: bool = True,
        use_residual: bool = True,
    ):
        super().__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_batch_norm = use_batch_norm
        self.use_residual = use_residual
        
        # Input projection for residual
        if use_residual and in_channels != hidden_channels:
            self.input_proj = nn.Linear(in_channels, hidden_channels)
        else:
            self.input_proj = None
        
        # GNN layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        # First layer
        self.convs.append(SAGEConv(in_channels, hidden_channels, aggr=aggr))
        if use_batch_norm:
            self.batch_norms.append(BatchNorm(hidden_channels))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels, aggr=aggr))
            if use_batch_norm:
                self.batch_norms.append(BatchNorm(hidden_channels))
        
        # Output layer
        self.convs.append(SAGEConv(hidden_channels, num_classes, aggr=aggr))
        
    def forward(self, x, edge_index):
        # Input projection for residual
        if self.input_proj is not None:
            identity = self.input_proj(x)
        else:
            identity = x
        
        # First layer
        x = self.convs[0](x, edge_index)
        if self.use_batch_norm:
            x = self.batch_norms[0](x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Add residual connection
        if self.use_residual and x.size(-1) == identity.size(-1):
            x = x + identity
        
        # Hidden layers
        for i in range(1, self.num_layers - 1):
            identity = x
            
            x = self.convs[i](x, edge_index)
            if self.use_batch_norm:
                x = self.batch_norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            
            # Residual connection
            if self.use_residual:
                x = x + identity
        
        # Output layer
        x = self.convs[-1](x, edge_index)
        
        return x

# ============================================================================
# Model Registry and Builder
# ============================================================================

MODEL_REGISTRY = {
    "GraphSAGE": GraphSAGEModel,
    "DeepGraphSAGE": DeepGraphSAGEModel,
}


def build_model(
    model_name: str,
    in_channels: int,
    hidden_channels: int,
    num_classes: int,
    dropout: float,
    num_layers: int = 3,
    use_batch_norm: bool = True,
    use_residual: bool = True,
    aggr: str = 'mean',
) -> nn.Module:
    """
    Build a GNN model from the registry.
    
    Args:
        model_name: Name of the model
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimension
        num_classes: Number of output classes
        dropout: Dropout rate
        num_layers: Number of layers for deep models
        use_batch_norm: Use batch normalization (deep models)
        use_residual: Use residual connections (deep models)
        aggr: Aggregation method for SAGE ('mean', 'max', 'lstm')
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Model '{model_name}' not recognized. Options: {list(MODEL_REGISTRY.keys())}")
    
    # Simple models (original)
    if model_name == "GraphSAGE":
        return GraphSAGEModel(in_channels, hidden_channels, num_classes, dropout=dropout)
    
    # Enhanced models
    elif model_name == "DeepGraphSAGE":
        return DeepGraphSAGEModel(
            in_channels, hidden_channels, num_classes,
            num_layers=num_layers,
            dropout=dropout,
            aggr=aggr,
            use_batch_norm=use_batch_norm,
            use_residual=use_residual,
        )
    
    else:
        raise ValueError(f"Model '{model_name}' not implemented in builder.")