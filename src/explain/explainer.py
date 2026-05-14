# src/explain/explainer.py
"""
GNNExplainer integration for the ST-GNN model.
Identifies which edges and features the model relies on for each prediction.
"""

import torch
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger(__name__)


class STGNNExplainer:
    """
    Wrapper around edge-importance analysis for the spatial encoder.
    
    Since our ST-GNN has a temporal + spatial pipeline, we explain the 
    spatial encoder's decisions by analyzing attention weights from the 
    R-GAT layers and computing gradient-based edge importance.
    """
    
    def __init__(self, model, universe_manager):
        self.model = model
        self.universe = universe_manager
        self.model.eval()
    
    def explain_stock(
        self,
        x_window: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        target_node_idx: int,
        top_k: int = 10
    ) -> Dict:
        """
        Explain the prediction for a single stock on a given day.
        
        Args:
            x_window: [1, N, T, F] input features for one day.
            edge_index: [2, E] edge index tensor.
            edge_type: [E] edge type tensor.
            target_node_idx: Index of the stock to explain.
            top_k: Number of top edges to return.
            
        Returns:
            Dictionary with edge importances, feature importances, and 
            human-readable descriptions.
        """
        # Get temporal embeddings
        temporal_emb = self.model.temporal_encoder(x_window)  # [1, N, H]
        x = temporal_emb.squeeze(0)  # [N, H]
        
        # Enable gradients for this forward pass to compute importance
        x_grad = x.clone().requires_grad_(True)
        x_grad.retain_grad()
        
        # Forward through spatial encoder
        spatial_out = self.model.spatial_encoder(x_grad, edge_index, edge_type)
        
        # Get the prediction for the target node
        target_score = self.model.prediction_head(spatial_out[target_node_idx:target_node_idx+1])
        
        # Compute gradients w.r.t. input (gradient-based importance)
        target_score.backward()
        node_importance = x_grad.grad.abs().sum(dim=-1)  # [N]
        
        # --- Edge importance via attention proxy ---
        # For each edge connected to the target node, compute importance
        # as the gradient magnitude of the source node
        target_edges_mask = (edge_index[1] == target_node_idx)
        target_edge_indices = torch.where(target_edges_mask)[0]
        
        edge_importances = []
        for edge_idx in target_edge_indices:
            source_node = edge_index[0, edge_idx].item()
            e_type = edge_type[edge_idx].item()
            importance = node_importance[source_node].item()
            
            edge_importances.append({
                'source_idx': source_node,
                'source_ticker': self.universe.get_ticker(source_node),
                'target_idx': target_node_idx,
                'target_ticker': self.universe.get_ticker(target_node_idx),
                'edge_type': _edge_type_name(e_type),
                'importance': importance
            })
        
        # Sort by importance and take top-k
        edge_importances.sort(key=lambda x: x['importance'], reverse=True)
        top_edges = edge_importances[:top_k]
        
        # Feature importance for the target node
        if x_grad.grad is not None:
            feature_importance = x_grad.grad[target_node_idx].abs().cpu().numpy()
        else:
            feature_importance = np.zeros(x.shape[-1])
        
        return {
            'target_ticker': self.universe.get_ticker(target_node_idx),
            'target_score': target_score.item(),
            'top_edges': top_edges,
            'node_importance': node_importance.cpu().numpy(),
            'feature_importance': feature_importance,
            'total_edges_to_target': len(target_edge_indices),
        }
    
    def explain_top_bottom(
        self,
        x_window: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        scores: torch.Tensor,
        n: int = 5,
        top_k_edges: int = 5
    ) -> Dict:
        """
        Explain the top-N and bottom-N ranked stocks.
        
        Returns explanations for the most confident long and short picks.
        """
        scores_np = scores.cpu().numpy()
        sorted_indices = np.argsort(scores_np)
        
        top_indices = sorted_indices[-n:][::-1]  # Highest scores (long candidates)
        bottom_indices = sorted_indices[:n]       # Lowest scores (short candidates)
        
        explanations = {'long_picks': [], 'short_picks': []}
        
        for idx in top_indices:
            exp = self.explain_stock(x_window, edge_index, edge_type, int(idx), top_k_edges)
            explanations['long_picks'].append(exp)
        
        for idx in bottom_indices:
            exp = self.explain_stock(x_window, edge_index, edge_type, int(idx), top_k_edges)
            explanations['short_picks'].append(exp)
        
        return explanations


def _edge_type_name(edge_type: int) -> str:
    """Convert edge type index to human-readable name."""
    names = {0: "Sector", 1: "Supply Chain", 2: "Correlation"}
    return names.get(edge_type, f"Unknown({edge_type})")
