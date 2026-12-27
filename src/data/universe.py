import pandas as pd 
from pathlib import Path 
import logging 

logger = logging.getLogger(__name__) 

class UniverseManager: 
    def __init__(self, raw_data_path: str = "data/raw/nasdaq100_ohlcv.parquet", tickers: list = None):
        self.raw_data_path = Path(raw_data_path) 
        self.tickers = [] 
        self.ticker_to_idx = {} 
        self.idx_to_ticker = {} 
        
        if tickers is not None:
            self._set_tickers(tickers)
        else:
            self._initialize_universe()

    def _set_tickers(self, tickers: list):
        self.tickers = sorted(set(tickers))
        self.ticker_to_idx = {ticker: idx for idx, ticker in enumerate(self.tickers)}
        self.idx_to_ticker = {idx: ticker for idx, ticker in enumerate(self.tickers)}

    def _initialize_universe(self): 
        if not self.raw_data_path.exists(): 
            logger.warning("Raw data not found, run download script.") 
            return 

        df = pd.read_parquet(self.raw_data_path, columns=['Ticker']) 
        self._set_tickers(df['Ticker'].unique().tolist())
        logger.info(f"Initialized universe with {len(self.tickers)} tickers.")

    def get_num_nodes(self) -> int: 
        return len(self.tickers)

    def get_index(self, ticker: str) -> int: 
        return self.ticker_to_idx.get(ticker, -1) 

    def get_ticker(self, idx: int) -> str: 
        return self.idx_to_ticker.get(idx, "UNKNOWN")
