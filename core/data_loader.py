from pathlib import Path
import time

import ccxt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEVELOPMENT_DIR = DATA_DIR / "development"
SEALED_HOLDOUT_DIR = DATA_DIR / "sealed_oos"
DEVELOPMENT_DIR.mkdir(parents=True, exist_ok=True)
SEALED_HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)


def _cache_paths(symbol: str, timeframe: str, days: int) -> tuple[Path, Path, Path]:
    stem = f"{symbol.replace('/', '_').replace(':', '_')}_{timeframe}_{days}d"
    development_file = DEVELOPMENT_DIR / f"{stem}.parquet"
    holdout_file = SEALED_HOLDOUT_DIR / f"{stem}.parquet"
    legacy_full_file = DATA_DIR / f"{stem}.parquet"
    return development_file, holdout_file, legacy_full_file


def _store_split_data(
    full_df: pd.DataFrame,
    development_file: Path,
    holdout_file: Path,
    legacy_full_file: Path,
) -> pd.DataFrame:
    if len(full_df) < 2:
        raise ValueError("Downloaded dataset is too small to split safely.")

    cutoff = int(len(full_df) * 0.80)
    development_df = full_df.iloc[:cutoff].copy()
    sealed_holdout_df = full_df.iloc[cutoff:].copy()
    if development_df.empty or sealed_holdout_df.empty:
        raise ValueError("Dataset split produced an empty partition.")

    development_file.parent.mkdir(parents=True, exist_ok=True)
    holdout_file.parent.mkdir(parents=True, exist_ok=True)
    development_df.to_parquet(development_file)
    sealed_holdout_df.to_parquet(holdout_file)

    # Remove a legacy combined cache only after both isolated partitions are written.
    if legacy_full_file.exists():
        if legacy_full_file.resolve().parent != DATA_DIR.resolve():
            raise RuntimeError("Refusing to remove a full-cache file outside the project data directory.")
        legacy_full_file.unlink()
    return development_df


def fetch_gold_perp_data(
    symbol: str = "PAXG/USDT:USDT",
    timeframe: str = "1h",
    days: int = 365,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Return development bars only; write the final holdout to a separate sealed cache."""
    development_file, holdout_file, legacy_full_file = _cache_paths(symbol, timeframe, days)
    if force_refresh and holdout_file.exists():
        raise RuntimeError(
            "Refresh refused because this dataset already has a sealed holdout. "
            "Use a new dataset version to establish a new seal."
        )
    if (
        development_file.exists()
        and holdout_file.exists()
        and not force_refresh
    ):
        return pd.read_parquet(development_file)
    if holdout_file.exists() and not development_file.exists():
        raise RuntimeError(
            "Development cache is missing while a sealed holdout exists; refusing to rebuild or replace the seal."
        )

    if legacy_full_file.exists() and not force_refresh:
        full_df = pd.read_parquet(legacy_full_file)
        return _store_split_data(full_df, development_file, holdout_file, legacy_full_file)

    exchange = ccxt.binanceusdm({"enableRateLimit": True})
    since_ms = exchange.milliseconds() - days * 24 * 60 * 60 * 1000
    now_ms = exchange.milliseconds()

    # 1. Paginate OHLCV candles
    all_ohlcv = []
    cursor = since_ms
    while cursor < now_ms:
        batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=1000)
        if not batch:
            break
        all_ohlcv.extend(batch)
        last_ts = batch[-1][0]
        if last_ts == cursor:
            break
        cursor = last_ts + 1
        time.sleep(exchange.rateLimit / 1000.0)

    df = pd.DataFrame(all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    if df.empty:
        raise RuntimeError("The exchange returned no OHLCV bars.")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop_duplicates("timestamp").set_index("timestamp").sort_index()

    # 2. Paginate 8-hour Funding Rate history
    all_funding = []
    f_cursor = since_ms
    while f_cursor < now_ms:
        f_batch = exchange.fetch_funding_rate_history(symbol, since=f_cursor, limit=1000)
        if not f_batch:
            break
        all_funding.extend(f_batch)
        last_fts = f_batch[-1]["timestamp"]
        if last_fts == f_cursor:
            break
        f_cursor = last_fts + 1
        time.sleep(exchange.rateLimit / 1000.0)

    if all_funding:
        fdf = pd.DataFrame(
            [(x["timestamp"], float(x["fundingRate"])) for x in all_funding],
            columns=["timestamp", "funding_rate"],
        )
        fdf["timestamp"] = pd.to_datetime(fdf["timestamp"], unit="ms", utc=True)
        fdf = fdf.drop_duplicates("timestamp").set_index("timestamp").sort_index()
        # Snap funding timestamps to exact hourly bar boundaries.
        fdf.index = fdf.index.floor("h")
        fdf = fdf[~fdf.index.duplicated(keep="last")]
        df = df.join(fdf, how="left")
        df["funding_rate"] = df["funding_rate"].fillna(0.0)
    else:
        df["funding_rate"] = 0.0

    return _store_split_data(df, development_file, holdout_file, legacy_full_file)
