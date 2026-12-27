import torch 
from torch.utils.data import Dataset 
import pandas as pd 
import numpy as np 
from pathlib import Path 
import logging 

logger = logging.getLogger(__name__) 

class STGNNDataset(Dataset) : 

    def __init__(self,
                 feature_path = "data/processed/features.parquet",
                 graphs_dir= "data/processed/graphs",
                 lookback_window= 20 , 
                 start_date=None , 
                 end_date=None 
                 ):
        self.look_back = lookback_window
        self.feature_path = str(feature_path)
        self.graphs_dir = str(graphs_dir)

        df = pd.read_parquet(feature_path).sort_index()

        if start_date:
            df = df[df.index.get_level_values('Date') >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df.index.get_level_values('Date') <= pd.to_datetime(end_date)]

        self.dates = sorted(df.index.get_level_values('Date').unique())
        self.tickers = sorted(df.index.get_level_values('Ticker').unique().tolist())
        self.num_nodes = len(self.tickers)

        feature_cols = ['ret_1d', 'ret_5d', 'ret_20d', 'vol_10d', 'vol_20d', 'log_volume', 'log_dollar_volume']

        unstacked_x = df[feature_cols].unstack(level='Ticker').reindex(index=self.dates)
        # Columns are MultiIndex (feature, ticker) -> reshape (T, F, N) then transpose to (T, N, F)
        num_features = len(feature_cols)
        num_timesteps = len(self.dates)

        x_arr = np.stack(
            [unstacked_x[col].reindex(columns=self.tickers).values for col in feature_cols],
            axis=-1,
        )
        assert x_arr.shape == (num_timesteps, self.num_nodes, num_features)
        self.x = torch.tensor(x_arr, dtype=torch.float32)
        self.x = torch.nan_to_num(self.x, nan=0.0, posinf=0.0, neginf=0.0)

        y_arr = df['target_rank'].unstack(level='Ticker').reindex(
            index=self.dates, columns=self.tickers
        ).values
        self.y = torch.tensor(y_arr, dtype=torch.float32)
        self.y = torch.nan_to_num(self.y, nan=0.0, posinf=0.0, neginf=0.0)

        valid_dates_df = pd.read_csv(Path(self.graphs_dir) / "valid_dates.csv", parse_dates=[0])
        valid_graph_dates = set(pd.to_datetime(valid_dates_df.iloc[:, 0]))

        self.valid_indices = []

        for t in range(self.look_back, len(self.dates)):
            target_date = self.dates[t]
            if target_date in valid_graph_dates:
                self.valid_indices.append(t)
        logger.info(f"INITIALIZED DATASET WITH {len(self.valid_indices)} SAMPLES (LOOKBACK={self.look_back})")

    def __len__(self):
        return len(self.valid_indices) 
    
    def __getitem__(self, idx):
        t = self.valid_indices[idx] 
        target_date = self.dates[t] 

        x_window = self.x[t - self.look_back : t] 
        x_window = x_window.transpose(0 ,1) 

        y_target = self.y[t] 

        graph_data = torch.load(self.graphs_dir+"/"+ f"graph_{target_date.strftime('%Y%m%d')}.pt", weights_only=True)
        return {
            'x_window': x_window,
            'edge_index': graph_data['edge_index'],
            'edge_type': graph_data['edge_type'],
            'edge_weight': graph_data['edge_weight'],
            'y': y_target,
            'date': target_date
        }

def stgnn_collate_fn(batch) : 
    """
        need custom collate function here 
        cause variable graph soze and edges 
    """

    x_window = torch.stack([item['x_window'] for item in batch]) 
    y_window = torch.stack([item['y'] for item in batch]) 

    dates = [item['date'] for item in batch] 

    edge_indices= [item['edge_index'] for item in batch]
    edge_types= [item['edge_type'] for item in batch]
    edge_weights= [item['edge_weight'] for item in batch]

    return {
        'x_window': x_window,
        'y': y_window,
        'edge_indices': edge_indices,
        'edge_types': edge_types,
        'edge_weights': edge_weights,
        'dates': dates
    }


