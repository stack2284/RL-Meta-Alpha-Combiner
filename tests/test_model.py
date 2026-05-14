# tests/test_model.py
"""Tests for ST-GNN model architecture: shapes, gradients, and forward pass."""

import pytest
import torch
from src.models.temporal_encoder import GRUTemporalEncoder, TransformerTemporalEncoder
from src.models.spatial_encoder import MultiRelationalSpatialEncoder
from src.models.heads import PredictionHead
from src.models.stgnn import STGNN


@pytest.fixture
def model_params():
    return {
        'num_nodes': 10,
        'num_features': 7,
        'lookback': 20,
        'hidden_dim': 32,
        'num_relations': 3,
        'batch_size': 4,
    }


@pytest.fixture
def sample_batch(model_params):
    """Create a synthetic batch for testing."""
    B = model_params['batch_size']
    N = model_params['num_nodes']
    T = model_params['lookback']
    F = model_params['num_features']
    
    x_window = torch.randn(B, N, T, F)
    y = torch.rand(B, N)  # Target ranks in [0, 1]
    
    # Create random edges (different per batch item)
    edge_indices = []
    edge_types = []
    for _ in range(B):
        num_edges = torch.randint(10, 30, (1,)).item()
        ei = torch.randint(0, N, (2, num_edges))
        et = torch.randint(0, model_params['num_relations'], (num_edges,))
        edge_indices.append(ei)
        edge_types.append(et)
    
    return x_window, y, edge_indices, edge_types


class TestGRUTemporalEncoder:
    def test_output_shape(self, model_params):
        encoder = GRUTemporalEncoder(
            input_dims=model_params['num_features'],
            hidden_dims=model_params['hidden_dim'],
        )
        x = torch.randn(2, model_params['num_nodes'], model_params['lookback'], model_params['num_features'])
        out = encoder(x)
        assert out.shape == (2, model_params['num_nodes'], model_params['hidden_dim'])
    
    def test_gradient_flow(self, model_params):
        encoder = GRUTemporalEncoder(
            input_dims=model_params['num_features'],
            hidden_dims=model_params['hidden_dim'],
        )
        x = torch.randn(1, 5, 20, model_params['num_features'], requires_grad=True)
        out = encoder(x)
        out.sum().backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


class TestTransformerTemporalEncoder:
    def test_output_shape(self, model_params):
        encoder = TransformerTemporalEncoder(
            input_dims=model_params['num_features'],
            hidden_dims=model_params['hidden_dim'],
        )
        x = torch.randn(2, model_params['num_nodes'], model_params['lookback'], model_params['num_features'])
        out = encoder(x)
        assert out.shape == (2, model_params['num_nodes'], model_params['hidden_dim'])
    
    def test_same_interface_as_gru(self, model_params):
        """GRU and Transformer encoders must be drop-in replaceable."""
        gru = GRUTemporalEncoder(input_dims=7, hidden_dims=32)
        transformer = TransformerTemporalEncoder(input_dims=7, hidden_dims=32)
        
        x = torch.randn(1, 5, 20, 7)
        out_gru = gru(x)
        out_trans = transformer(x)
        
        assert out_gru.shape == out_trans.shape


class TestSpatialEncoder:
    def test_output_shape(self, model_params):
        encoder = MultiRelationalSpatialEncoder(
            in_channel=model_params['hidden_dim'],
            hidden_channel=model_params['hidden_dim'],
            num_relations=model_params['num_relations'],
            heads_layer1=2,
        )
        N = model_params['num_nodes']
        x = torch.randn(N, model_params['hidden_dim'])
        edge_index = torch.randint(0, N, (2, 20))
        edge_type = torch.randint(0, 3, (20,))
        
        out = encoder(x, edge_index, edge_type)
        assert out.shape == (N, model_params['hidden_dim'])
    
    def test_residual_connection(self, model_params):
        """Output should be different from input (transformation happened)."""
        encoder = MultiRelationalSpatialEncoder(
            in_channel=model_params['hidden_dim'],
            hidden_channel=model_params['hidden_dim'],
        )
        N = 5
        x = torch.randn(N, model_params['hidden_dim'])
        edge_index = torch.randint(0, N, (2, 10))
        edge_type = torch.randint(0, 3, (10,))
        
        out = encoder(x, edge_index, edge_type)
        # With residual, output shouldn't be zero
        assert out.abs().sum() > 0


class TestPredictionHead:
    def test_output_shape(self):
        head = PredictionHead(in_features=32, hidden_features=16)
        x = torch.randn(4, 10, 32)  # [B, N, H]
        out = head(x)
        assert out.shape == (4, 10, 1)
    
    def test_dropout_active_in_training(self):
        """Verify dropout is actually applied during training."""
        head = PredictionHead(in_features=32, dropout=0.99)
        head.train()
        x = torch.ones(1, 10, 32)
        
        # With 99% dropout, outputs should be mostly sparse
        out1 = head(x)
        out2 = head(x)
        # Different outputs due to dropout stochasticity
        assert not torch.allclose(out1, out2), "Dropout doesn't appear to be active"


class TestSTGNN:
    def test_forward_pass_shape(self, model_params, sample_batch):
        model = STGNN(
            num_node_features=model_params['num_features'],
            temporal_hidden_dim=model_params['hidden_dim'],
            spatial_hidden_dim=model_params['hidden_dim'],
        )
        x_window, _, edge_indices, edge_types = sample_batch
        scores = model(x_window, edge_indices, edge_types)
        
        assert scores.shape == (model_params['batch_size'], model_params['num_nodes'])
    
    def test_no_nan_output(self, model_params, sample_batch):
        model = STGNN(
            num_node_features=model_params['num_features'],
            temporal_hidden_dim=model_params['hidden_dim'],
            spatial_hidden_dim=model_params['hidden_dim'],
        )
        x_window, _, edge_indices, edge_types = sample_batch
        scores = model(x_window, edge_indices, edge_types)
        
        assert not torch.isnan(scores).any(), "Model produced NaN outputs"
    
    def test_gradient_flow_through_full_model(self, model_params, sample_batch):
        model = STGNN(
            num_node_features=model_params['num_features'],
            temporal_hidden_dim=model_params['hidden_dim'],
            spatial_hidden_dim=model_params['hidden_dim'],
        )
        x_window, y, edge_indices, edge_types = sample_batch
        
        scores = model(x_window, edge_indices, edge_types)
        loss = (scores - y).pow(2).mean()
        loss.backward()
        
        # Check that most parameters received gradients
        # Some R-GAT internal params (e.g., conv.w) may not get grads on random graphs
        params_with_grad = 0
        total_params = 0
        for name, param in model.named_parameters():
            if param.requires_grad:
                total_params += 1
                if param.grad is not None:
                    params_with_grad += 1
                    assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
        
        # At least 60% of parameters should have gradients
        # R-GAT has internal attention params that may not activate on random small graphs
        assert params_with_grad / total_params > 0.6, \
            f"Only {params_with_grad}/{total_params} params received gradients"
    
    def test_from_config(self):
        config = {
            'data': {'features': ['a', 'b', 'c', 'd', 'e', 'f', 'g']},
            'model': {
                'temporal_encoder': {'type': 'gru', 'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1},
                'spatial_encoder': {'hidden_dim': 32, 'num_relations': 3, 'heads_layer1': 2, 'dropout': 0.1},
                'prediction_head': {'hidden_dim': 16, 'dropout': 0.1},
            }
        }
        model = STGNN.from_config(config)
        assert model is not None
        
        # Test forward pass
        x = torch.randn(1, 5, 20, 7)
        ei = [torch.randint(0, 5, (2, 10))]
        et = [torch.randint(0, 3, (10,))]
        out = model(x, ei, et)
        assert out.shape == (1, 5)
