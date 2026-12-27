# src/models/temporal_encoder.py
"""
Temporal encoding modules for the ST-GNN.

Two options, selectable via config['model']['temporal_encoder']['type']:
  - "gru": Standard GRU (default, fast, reliable)
  - "transformer": Lightweight Transformer with rotary positional encoding
"""

import torch
import torch.nn as nn
import math


class GRUTemporalEncoder(nn.Module):
    """
    GRU-based temporal encoder.
    Input:  [B, N, T, F]  — batch of N stocks, T timesteps, F features
    Output: [B, N, H]     — one temporal embedding per stock
    """
    def __init__(self, 
                 input_dims=7, 
                 hidden_dims=64, 
                 num_layers=2,
                 dropout=0.2):
        super().__init__() 
        self.hidden_dims = hidden_dims 
        self.num_layers = num_layers 

        self.gru = nn.GRU(
            input_size=input_dims, 
            hidden_size=hidden_dims,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0, 
            batch_first=True
        )
        
    def forward(self, x):
        B, N, T, F = x.shape 
        x_flat = x.view(B * N, T, F)
        _, h_n = self.gru(x_flat)
        final_state = h_n[-1]  # Last layer hidden state: [B*N, H]
        return final_state.view(B, N, self.hidden_dims)


class RotaryPositionalEncoding(nn.Module):
    """
    Rotary Positional Encoding (RoPE).
    Unlike absolute positional encoding, RoPE encodes relative positions,
    which is more meaningful for financial time series where absolute 
    position (day 1 vs day 100) is irrelevant — only relative order matters.
    """
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for RoPE, got {d_model}")
        # Precompute rotation frequencies for D/2 pairs
        inv_freq = 1.0 / (10000 ** (torch.arange(0, d_model, 2).float() / d_model))
        self.register_buffer('inv_freq', inv_freq)
        self.max_len = max_len
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D] tensor
        Returns:
            Rotary-encoded tensor of same shape
        """
        T = x.shape[1]
        t = torch.arange(T, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)  # [T, D/2]

        cos_emb = freqs.cos().unsqueeze(0)  # [1, T, D/2]
        sin_emb = freqs.sin().unsqueeze(0)  # [1, T, D/2]

        # Rotate consecutive pairs (2k, 2k+1) using frequency inv_freq[k]
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]

        x_rotated = torch.empty_like(x)
        x_rotated[..., 0::2] = x1 * cos_emb - x2 * sin_emb
        x_rotated[..., 1::2] = x1 * sin_emb + x2 * cos_emb

        return x_rotated


class TransformerTemporalEncoder(nn.Module):
    """
    Lightweight Transformer temporal encoder with Rotary Positional Encoding.
    
    Input:  [B, N, T, F]  — batch of N stocks, T timesteps, F features
    Output: [B, N, H]     — one temporal embedding per stock (mean-pooled)
    """
    def __init__(self,
                 input_dims=7,
                 hidden_dims=64,
                 num_layers=2,
                 num_heads=4,
                 dropout=0.2):
        super().__init__()
        self.hidden_dims = hidden_dims
        
        # Project raw features to model dimension
        self.input_proj = nn.Linear(input_dims, hidden_dims)
        
        # Rotary positional encoding
        self.rope = RotaryPositionalEncoding(hidden_dims)
        
        # Standard Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dims,
            nhead=num_heads,
            dim_feedforward=hidden_dims * 4,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # LayerNorm for output
        self.norm = nn.LayerNorm(hidden_dims)
    
    def forward(self, x):
        B, N, T, F = x.shape
        x_flat = x.view(B * N, T, F)
        
        # Project to hidden dim
        x_proj = self.input_proj(x_flat)  # [B*N, T, H]
        
        # Apply rotary encoding
        x_rope = self.rope(x_proj)
        
        # Transformer encoding
        x_encoded = self.transformer(x_rope)  # [B*N, T, H]
        
        # Mean-pool over time dimension
        x_pooled = self.norm(x_encoded.mean(dim=1))  # [B*N, H]
        
        return x_pooled.view(B, N, self.hidden_dims)


def build_temporal_encoder(config: dict) -> nn.Module:
    """Factory function to build the appropriate temporal encoder from config."""
    enc_config = config['model']['temporal_encoder']
    enc_type = enc_config.get('type', 'gru')
    
    num_features = len(config['data']['features'])
    hidden_dim = enc_config.get('hidden_dim', 64)
    num_layers = enc_config.get('num_layers', 2)
    dropout = enc_config.get('dropout', 0.2)
    
    if enc_type == 'transformer':
        return TransformerTemporalEncoder(
            input_dims=num_features,
            hidden_dims=hidden_dim,
            num_layers=num_layers,
            num_heads=enc_config.get('num_heads', 4),
            dropout=dropout
        )
    else:
        return GRUTemporalEncoder(
            input_dims=num_features,
            hidden_dims=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        )
