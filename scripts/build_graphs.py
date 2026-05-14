#!/usr/bin/env python3
# scripts/build_graphs.py
"""
Precompute all daily graph snapshots and save as .pt files.

Usage:
    python -m scripts.build_graphs
    # or from project root:
    python scripts/build_graphs.py
"""

import sys
import logging
import yaml
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.graph_builder import GraphBuilder

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    # Load config for regime thresholds
    config_path = Path("configs/default.yaml")
    regime_thresholds = {'calm': 0.80, 'volatile': 0.60}
    
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
        graph_cfg = config.get('graph', {})
        thresholds_cfg = graph_cfg.get('regime_thresholds', {})
        regime_thresholds = {
            'calm': thresholds_cfg.get('calm', 0.80),
            'volatile': thresholds_cfg.get('volatile', 0.60)
        }
        lookback = graph_cfg.get('rolling_corr_window', 30)
    else:
        lookback = 30
    
    logger.info("Initializing Graph Builder...")
    builder = GraphBuilder(
        lookback_window=lookback,
        regime_thresholds=regime_thresholds
    )
    
    builder.precompute_all_graphs()
    logger.info("Done! Graph snapshots saved to data/processed/graphs/")


if __name__ == "__main__":
    main()
