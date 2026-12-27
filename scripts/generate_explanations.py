"""
Generate model explanations for the top and bottom stocks over the OOS period
and save them for the dashboard.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import pandas as pd
import json
import logging
from tqdm import tqdm

from src.models.stgnn import STGNN
from src.data.dataset import STGNNDataset
from src.data.universe import UniverseManager
from src.utils.helpers import set_seed
from src.explain.explainer import STGNNExplainer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_explanations():
    set_seed(42)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load data
    universe = UniverseManager()
    dataset = STGNNDataset(
        feature_path="data/processed/features.parquet",
        graphs_dir="data/processed/graphs",
        lookback_window=20
    )
    
    # We need the most recent model (from the last fold)
    # Just grab the last available model
    models_dir = Path("data/processed/models")
    model_files = sorted(models_dir.glob("best_model_fold_*.pt"))
    if not model_files:
        logger.error("No trained models found.")
        return
    
    last_model_path = model_files[-1]
    logger.info(f"Loading model: {last_model_path}")
    
    # We don't have the config here easily without loading yaml, 
    # but we can infer from the model load if we use from_config
    import yaml
    with open("configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    model = STGNN.from_config(config).to(device)
    model.load_state_dict(torch.load(last_model_path, map_location=device, weights_only=True))
    model.eval()
    
    explainer = STGNNExplainer(model, universe)
    
    # Generate explanations for the last 20 valid days of the dataset to keep file size small
    num_days = len(dataset)
    recent_indices = range(max(0, num_days - 20), num_days)
    
    all_explanations = {}
    
    for idx in tqdm(recent_indices, desc="Generating Explanations"):
        item = dataset[idx]
        date_str = str(item['date'])
        
        x_w = item['x_window'].unsqueeze(0).to(device)
        e_idx = item['edge_index'].to(device)
        e_typ = item['edge_type'].to(device)
        
        with torch.no_grad():
            scores = model(x_w, [e_idx], [e_typ]).squeeze(0)
            
        # explain_top_bottom does backward passes, so we need to pass the tensors 
        # But wait, explain_top_bottom calls explain_stock which expects e_idx and e_typ without batch list!
        # Let's check explainer.py:
        # spatial_out = self.model.spatial_encoder(x_grad, edge_index, edge_type)
        # Yes, it expects single graph tensors.
        
        # We need to temporarily disable torch.no_grad() for the explainer because it uses backward
        with torch.enable_grad():
            # explain_top_bottom expects unbatched edge_index, but stgnn spatial encoder expects them... wait.
            # In STGNNExplainer.explain_stock:
            # spatial_out = self.model.spatial_encoder(x_grad, edge_index, edge_type)
            # x_grad is [N, H]. edge_index is [2, E]. This is a single PyG graph.
            # But STGNN spatial encoder is MultiRelationalSpatialEncoder which takes x, edge_index, edge_type.
            
            explanations = explainer.explain_top_bottom(
                item['x_window'].unsqueeze(0).to(device),
                item['edge_index'].to(device),
                item['edge_type'].to(device),
                scores,
                n=5,
                top_k_edges=5
            )
            
            # Convert numpy arrays to lists for JSON serialization
            for pick_type in ['long_picks', 'short_picks']:
                for pick in explanations[pick_type]:
                    pick['node_importance'] = pick['node_importance'].tolist()
                    pick['feature_importance'] = pick['feature_importance'].tolist()
                    
            all_explanations[date_str] = explanations
            
    # Save to JSON
    out_path = Path("data/processed/explanations.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_explanations, f)
        
    logger.info(f"Saved explanations for {len(all_explanations)} days to {out_path}")

if __name__ == "__main__":
    generate_explanations()
