# src/utils/helpers.py
"""Utility functions shared across the project."""

import torch
import logging
import random
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    """Auto-detect the best available device (MPS for Apple Silicon, CUDA, or CPU)."""
    if torch.backends.mps.is_available():
        logger.info("Apple Silicon MPS backend detected.")
        return torch.device("mps")
    elif torch.cuda.is_available():
        logger.info("CUDA GPU detected.")
        return torch.device("cuda")
    else:
        logger.warning("No GPU detected — falling back to CPU.")
        return torch.device("cpu")


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    logger.info(f"Random seed set to {seed}")


def project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent.parent


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it doesn't exist. Returns the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# --- GICS Sector Mapping for NASDAQ-100 ---
# This is a curated static mapping used for fundamental edges and 
# sector-neutrality constraints. Updated for the ~2024 composition.
GICS_SECTOR_MAP = {
    # Information Technology
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "AVGO": "Technology", "AMD": "Technology", "ADBE": "Technology",
    "CSCO": "Technology", "INTC": "Technology", "INTU": "Technology",
    "QCOM": "Technology", "TXN": "Technology", "AMAT": "Technology",
    "ADI": "Technology", "PANW": "Technology", "LRCX": "Technology",
    "MU": "Technology", "SNPS": "Technology", "CDNS": "Technology",
    "KLAC": "Technology", "NXPI": "Technology", "MRVL": "Technology",
    "MCHP": "Technology", "FTNT": "Technology", "CRWD": "Technology",
    "WDAY": "Technology", "ON": "Technology", "GFS": "Technology",
    "CTSH": "Technology", "ASML": "Technology", "TEAM": "Technology",
    "DDOG": "Technology", "ZS": "Technology",
    # Communication Services
    "META": "Communication Services", "GOOGL": "Communication Services",
    "GOOG": "Communication Services", "NFLX": "Communication Services",
    "TMUS": "Communication Services", "CMCSA": "Communication Services",
    "CHTR": "Communication Services", "EA": "Communication Services",
    "WBD": "Communication Services", "ZM": "Communication Services",
    "SIRI": "Communication Services",
    # Consumer Discretionary
    "AMZN": "Consumer Discretionary", "TSLA": "Consumer Discretionary",
    "COST": "Consumer Discretionary", "SBUX": "Consumer Discretionary",
    "BKNG": "Consumer Discretionary", "MAR": "Consumer Discretionary",
    "ORLY": "Consumer Discretionary", "LULU": "Consumer Discretionary",
    "PCAR": "Consumer Discretionary", "ROST": "Consumer Discretionary",
    "CTAS": "Consumer Discretionary", "CPRT": "Consumer Discretionary",
    "ODFL": "Consumer Discretionary", "FAST": "Consumer Discretionary",
    "ABNB": "Consumer Discretionary", "DLTR": "Consumer Discretionary",
    "JD": "Consumer Discretionary", "PDD": "Consumer Discretionary",
    "LCID": "Consumer Discretionary", "DOCU": "Consumer Discretionary",
    # Health Care
    "AMGN": "Health Care", "ISRG": "Health Care", "VRTX": "Health Care",
    "GILD": "Health Care", "REGN": "Health Care", "IDXX": "Health Care",
    "BIIB": "Health Care", "AZN": "Health Care", "ILMN": "Health Care",
    "ALGN": "Health Care", "GEHC": "Health Care", "CRSP": "Health Care",
    # Consumer Staples
    "PEP": "Consumer Staples", "MDLZ": "Consumer Staples",
    "MNST": "Consumer Staples", "KDP": "Consumer Staples",
    "KHC": "Consumer Staples", "WBA": "Consumer Staples",
    # Industrials
    "HON": "Industrials", "CSX": "Industrials", "VRSK": "Industrials",
    "PAYX": "Industrials", "ADP": "Industrials",
    # Financials
    "PYPL": "Financials", "MELI": "Financials", "CSGP": "Financials",
    # Utilities
    "AEP": "Utilities", "EXC": "Utilities", "CEG": "Utilities",
    # Energy
    "FANG": "Energy", "BKR": "Energy", "ENPH": "Energy", "FSLR": "Energy",
    # Real Estate (rarely in NQ100)
    "KMI": "Energy",
    # Others
    "BIDU": "Communication Services", "NTES": "Communication Services",
    "MDB": "Technology",
}
