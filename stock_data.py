import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def ticker_symbol(value: str) -> str:
    symbol = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,19}(?:/[A-Z0-9][A-Z0-9.-]{0,19})?", symbol):
        raise argparse.ArgumentTypeError("Use a ticker such as NVDA, AAPL, or ETH/USD.")
    return symbol


def price_path(symbol: str, data_dir: Path = DATA_DIR) -> Path:
    filename = symbol.lower().replace("/", "_") + "_daily.csv"
    return data_dir / filename


def validate_prices(prices: pd.DataFrame, source: str) -> pd.DataFrame:
    if prices.empty or not {"date", "close"}.issubset(prices.columns):
        raise ValueError(f"{source}: expected nonempty date and close columns.")
    prices = prices[["date", "close"]].copy()
    prices["date"] = pd.to_datetime(prices["date"], format="%Y-%m-%d", errors="raise")
    prices["close"] = pd.to_numeric(prices["close"], errors="raise")
    if prices["date"].isna().any() or prices["date"].duplicated().any():
        raise ValueError(f"{source}: missing or duplicate dates.")
    if not np.isfinite(prices["close"]).all() or (prices["close"] <= 0).any():
        raise ValueError(f"{source}: closes must be finite and positive.")
    return prices.sort_values("date").reset_index(drop=True)


def prices_from_records(records, source: str) -> pd.DataFrame:
    prices = pd.DataFrame(records).rename(columns={"datetime": "date"})
    return validate_prices(prices, source)


def read_prices(symbol: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    path = price_path(symbol, data_dir)
    if not path.exists():
        path = data_dir / (symbol.lower().replace("/", "_") + ".csv")
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run download_prices.py for these symbols first.")
    return validate_prices(pd.read_csv(path), path.name)
