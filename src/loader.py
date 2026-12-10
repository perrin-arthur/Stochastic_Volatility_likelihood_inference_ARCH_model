"""Boilerplate market data fetcher with local CSV caching in data/raw/."""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def fetch_close_prices(
    ticker: str,
    start: str,
    end: str,
    cache_dir: Path = RAW_DATA_DIR,
    force_download: bool = False,
) -> pd.Series:
    """Download daily close prices via yfinance and cache raw CSV in data/raw/.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol (e.g. 'GBPUSD=X', 'BZ=F').
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str
        End date in 'YYYY-MM-DD' format.
    cache_dir : Path
        Directory where raw CSV files are stored.
    force_download : bool
        If True, bypass existing CSV cache and re-download.

    Returns
    -------
    pd.Series
        Cleaned positive daily close prices indexed by DatetimeIndex.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_ticker = ticker.replace("=", "_").replace("^", "").replace("/", "_")
    cache_path = cache_dir / f"{safe_ticker}_{start}_{end}.csv"

    if cache_path.exists() and not force_download:
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
    else:
        import yfinance as yf

        df = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
        )
        if df.empty:
            raise ValueError(f"No data returned by yfinance for {ticker} ({start} -> {end}).")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.to_csv(cache_path)

    if "Close" not in df.columns:
        raise KeyError(f"'Close' column missing in cached data for {ticker}: {list(df.columns)}")

    close = pd.to_numeric(df["Close"], errors="coerce").dropna()
    close = close[close > 0.0]
    close.name = ticker
    return close
