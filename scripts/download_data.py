import yfinance as yf 
import pandas as pd 
import numpy as np 
import logging 
import time 
from pathlib import Path 
from requests.exceptions import HTTPError 

logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__) 

START_DATE = "2022-01-01" 
END_DATE = "2025-01-01" 

RAW_DATA_DIR = Path("data/raw") 
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True) 

NASDAQ_100_TICKERS = [
    "AAPL", "MSFT", "AMZN", "NVDA", "META", "AVGO", "GOOGL", "GOOG", "TSLA", "COST",
    "AMD", "NFLX", "PEP", "ADBE", "CSCO", "TMUS", "INTC", "CMCSA", "INTU", "QCOM",
    "AMGN", "TXN", "HON", "AMAT", "ISRG", "SBUX", "BKNG", "VRTX", "GILD", "MDLZ",
    "ADI", "PANW", "ADP", "LRCX", "REGN", "MU", "SNPS", "MELI", "CDNS", "KLAC",
    "CSX", "PYPL", "MAR", "CTAS", "ORLY", "ASML", "CRWD", "NXPI", "MNST", "FTNT",
    "LULU", "PCAR", "CHTR", "WDAY", "MRVL", "KDP", "MCHP", "ABNB", "PAYX", "KHC",
    "AEP", "ROST", "IDXX", "EXC", "CTSH", "BIIB", "AZN", "EA", "ODFL", "FAST",
    "KMI", "GEHC", "CEG", "VRSK", "CSGP", "BKR", "ON", "CPRT", "DLTR", "FANG",
    "GFS", "WBD", "MDB", "TEAM", "DDOG", "ZS", "CRSP", "ENPH", "FSLR", "SIRI",
    "WBA", "ILMN", "ALGN", "LCID", "JD", "PDD", "BIDU", "NTES", "ZM", "DOCU"
]

def download_ticker_data(ticker: str, retries: int = 3) -> pd.DataFrame:
    for attempt in range(retries): 
        try: 
            logger.info(f"Downloading {ticker} (Attempt {attempt + 1}/{retries})")
            df = yf.download(
                ticker, 
                start=START_DATE, 
                end=END_DATE, 
                progress=False, 
                auto_adjust=True
            )

            if df.empty: 
                logger.warning(f"No data found for {ticker}") 
                return pd.DataFrame() 

            if isinstance(df.columns, pd.MultiIndex): 
                df.columns = df.columns.get_level_values(0) 
            
            df.index.name = 'Date' 
            df['Ticker'] = ticker 

            return df 

        except Exception as e: 
            wait_time = 2 ** attempt 
            logger.error(f"Failed download {ticker} : {e}")
            time.sleep(wait_time) 

    logger.error(f"Failed to download {ticker}") 
    return pd.DataFrame() 

def main(): 
    logger.info(f"Starting download for {len(NASDAQ_100_TICKERS)} tickers") 
    all_data = [] 
    failed_tickers = [] 

    for ticker in NASDAQ_100_TICKERS: 
        df = download_ticker_data(ticker) 
        
        if not df.empty: 
            all_data.append(df) 
        else: 
            failed_tickers.append(ticker) 
        
        time.sleep(0.5) 

    if not all_data: 
        logger.error("No data downloaded")
        return 
    
    logger.info("Concatenating data...") 
    master_df = pd.concat(all_data) 

    master_df = master_df.sort_values(['Date', 'Ticker'])

    output_path = RAW_DATA_DIR / "nasdaq100_ohlcv.parquet"
    master_df.to_parquet(output_path, engine='pyarrow') 

    logger.info(f"Saved {len(master_df)} rows to {output_path}") 
    if failed_tickers:
        logger.warning(f"Failed to download data for: {', '.join(failed_tickers)}")

if __name__ == "__main__": 
    main()
