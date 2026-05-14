# src/models/stgnn.py
"""
Spatial-Temporal Graph Neural Network.

Architecture:
  1. Temporal Encoder (GRU or Transformer) → per-stock temporal embedding
  2. Spatial Encoder (R-GAT with multi-relational edges) → graph-aware embedding
  3. Prediction Head (MLP) → unbounded score per stock
"""

import torch
import torch.nn as nn

from src.models.temporal_encoder import GRUTemporalEncoder, build_temporal_encoder
from src.models.spatial_encoder import MultiRelationalSpatialEncoder
from src.models.heads import PredictionHead


class STGNN(nn.Module):
    def __init__(self,
                 num_node_features=7,
                 temporal_hidden_dim=64,
                 temporal_num_layers=2,
                 temporal_dropout=0.2,
                 temporal_type="gru",
                 spatial_hidden_dim=64,
                 num_relations=3,
                 spatial_heads=4,
                 spatial_dropout=0.3,
                 head_hidden_dim=32,
                 head_dropout=0.2):
        super().__init__()
        
        # Temporal component
        if temporal_type == "transformer":
            from src.models.temporal_encoder import TransformerTemporalEncoder
            self.temporal_encoder = TransformerTemporalEncoder(
                input_dims=num_node_features,
                hidden_dims=temporal_hidden_dim,
                num_layers=temporal_num_layers,
                dropout=temporal_dropout
            )
        else:
            self.temporal_encoder = GRUTemporalEncoder(
                input_dims=num_node_features,
                hidden_dims=temporal_hidden_dim,
                num_layers=temporal_num_layers,
                dropout=temporal_dropout
            )
        
        # Spatial component
        self.spatial_encoder = MultiRelationalSpatialEncoder(
            in_channel=temporal_hidden_dim,
            hidden_channel=spatial_hidden_dim,
            num_relations=num_relations,
            heads_layer1=spatial_heads,
            dropout=spatial_dropout
        )
        
        # Output component
        self.prediction_head = PredictionHead(
            in_features=spatial_hidden_dim,
            hidden_features=head_hidden_dim,
            dropout=head_dropout
        )
        
    def forward(self, x_window, edge_indices, edge_types):
        """
        Args:
            x_window: [B, N, T, F] — batch of temporal feature windows
            edge_indices: List of B tensors, each [2, E_b]
            edge_types: List of B tensors, each [E_b]
            
        Returns:
            scores: [B, N] — unbounded prediction score per stock
        """
        # Process the entire batch's time-series in parallel
        temporal_emb = self.temporal_encoder(x_window)  # [B, N, H_temporal]
        
        B, N, _ = temporal_emb.shape

        # Process each graph in the batch independently
        # (graphs have different edge counts, can't batch naively)
        spatial_outs = []
        for i in range(B):
            x_i = temporal_emb[i]           # [N, H_temporal]
            edge_index_i = edge_indices[i]  # [2, E_i]
            edge_type_i = edge_types[i]     # [E_i]
            
            spatial_out_i = self.spatial_encoder(x_i, edge_index_i, edge_type_i)
            spatial_outs.append(spatial_out_i)
        
        spatial_emb = torch.stack(spatial_outs, dim=0)  # [B, N, H_spatial]
        
        scores = self.prediction_head(spatial_emb)  # [B, N, 1]
        return scores.squeeze(-1)  # [B, N]
    
    @classmethod
    def from_config(cls, config: dict) -> 'STGNN':
        """Create an STGNN model from a config dictionary."""
        temporal_cfg = config['model'].get('temporal_encoder', {})
        spatial_cfg = config['model'].get('spatial_encoder', {})
        head_cfg = config['model'].get('prediction_head', {})
        
        return cls(
            num_node_features=len(config['data']['features']),
            temporal_hidden_dim=temporal_cfg.get('hidden_dim', 64),
            temporal_num_layers=temporal_cfg.get('num_layers', 2),
            temporal_dropout=temporal_cfg.get('dropout', 0.2),
            temporal_type=temporal_cfg.get('type', 'gru'),
            spatial_hidden_dim=spatial_cfg.get('hidden_dim', 64),
            num_relations=spatial_cfg.get('num_relations', 3),
            spatial_heads=spatial_cfg.get('heads_layer1', 4),
            spatial_dropout=spatial_cfg.get('dropout', 0.3),
            head_hidden_dim=head_cfg.get('hidden_dim', 32),
            head_dropout=head_cfg.get('dropout', 0.2),
        )
