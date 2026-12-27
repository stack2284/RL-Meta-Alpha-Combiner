import pandas as pd 
import numpy as np 
import logging 
from pathlib import Path 

logger = logging.getLogger(__name__) 

def compute_features(df: pd.DataFrame) -> pd.DataFrame: 
    df = df.sort_index() 

    df['target_ret_1d']= df['Close'].pct_change().shift(-1) 

    df['ret_1d'] = df['Close'].pct_change() 
    df['raw_ret_1d'] = df['ret_1d']
    df['ret_5d'] = df['Close'].pct_change(periods=5) 
    df['ret_20d'] = df['Close'].pct_change(periods=20) 
    
    df['vol_10d'] = df['ret_1d'].rolling(window=10).std()
    df['vol_20d'] = df['ret_1d'].rolling(window=20).std() 

    # liquidity features 
    # epsilon for zero division 
    eps = 1e-8 

    df['log_volume'] = np.log(df['Volume'] + eps) 
    df['log_dollar_volume'] = np.log((df['Close']*df['Volume'])+eps) 
    return df.dropna() 

def cross_sectional_zscore(df: pd.DataFrame, features_cols: list) -> pd.DataFrame: 
    def zscore(x): 
        return (x - x.mean()) / (x.std() + 1e-8) 

    for col in features_cols: 
        df[col] = df.groupby(level='Date')[col].transform(zscore)

    return df 

def process_all_features(raw_data_path: str = "data/raw/nasdaq100_ohlcv.parquet", output_path: str = "data/processed/features.parquet"): 
    logger.info("Loading data...") 

    df = pd.read_parquet(raw_data_path) 

    logger.info("Computing temporal features...")

    processed_dfs = [] 

    for ticker, group in df.groupby('Ticker'): 
        # group = group.set_index('Date') 

        feat_df = compute_features(group) 

        feat_df['Ticker'] = ticker 
            
        processed_dfs.append(feat_df) 

    master_df = pd.concat(processed_dfs) 
    
    master_df = master_df.reset_index()
    master_df = master_df.set_index(['Date', 'Ticker'])
    feature_columns = [
        'ret_1d', 'ret_5d', 'ret_20d', 
        'vol_10d', 'vol_20d', 
        'log_volume', 'log_dollar_volume'
    ]

    logger.info("Applying cross-sectional z-score normalization...")
    master_df = cross_sectional_zscore(master_df, feature_columns)

    logger.info("Computing cross-sectional target rankings...")
    master_df['target_rank'] = master_df.groupby(level='Date')['target_ret_1d'].rank(pct=True)
    
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    master_df.to_parquet(out_file, engine='pyarrow')
    
    logger.info(f"Feature engineering complete. Saved to {out_file}")
    return master_df

if __name__ == '__main__': 
    logging.basicConfig(level=logging.INFO) 
    process_all_features()
