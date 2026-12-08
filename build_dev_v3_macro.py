"""Build a versioned, development-only v3 cross-asset feature parquet.

The six PAXG perpetual core columns and index are copied unchanged from v2a.
This script never reads, writes, or modifies data/sealed_oos/.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
import time

import ccxt
import pandas as pd


ROOT = Path(__file__).resolve().parent
CORE_COLS = ["open", "high", "low", "close", "volume", "funding_rate"]
HOUR = pd.Timedelta(hours=1)
HOUR_MS = 3_600_000
DEFAULT_V2A = ROOT / "data" / "development_v2" / "paxgusdt_1h_v2a_perp_dev.parquet"
DEFAULT_OUTPUT = ROOT / "data" / "development_v2" / "paxgusdt_1h_v3_cross_dev.parquet"


def fetch_ohlcv_range(
    exchange: ccxt.Exchange, symbol: str, start_ms: int, end_ms: int, limit: int = 1000
) -> pd.DataFrame:
    rows: list[list[float]] = []
    cursor = start_ms
    while cursor < end_ms:
        batch = exchange.fetch_ohlcv(symbol, timeframe="1h", since=cursor, limit=limit)
        if not batch:
            break
        batch = [row for row in batch if start_ms <= row[0] < end_ms]
        if not batch:
            break
        rows.extend(batch)
        next_cursor = max(row[0] for row in batch) + HOUR_MS
        if next_cursor <= cursor:
            raise RuntimeError(f"OHLCV pagination stopped advancing for {symbol}")
        cursor = next_cursor
        time.sleep(exchange.rateLimit / 1000.0)

    frame = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    if frame.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    return frame.drop_duplicates("timestamp").set_index("timestamp").sort_index()


def fetch_funding_range(
    exchange: ccxt.Exchange, symbol: str, start_ms: int, end_ms: int, limit: int = 1000
) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    cursor = start_ms
    while cursor < end_ms:
        batch = exchange.fetch_funding_rate_history(
            symbol, since=cursor, limit=limit, params={"endTime": end_ms - 1}
        )
        if not batch:
            break
        batch = [row for row in batch if start_ms <= row["timestamp"] < end_ms]
        if not batch:
            break
        rows.extend(
            {"timestamp": row["timestamp"], "funding_rate": float(row["fundingRate"])}
            for row in batch
        )
        next_cursor = max(row["timestamp"] for row in batch) + 1
        if next_cursor <= cursor:
            raise RuntimeError(f"Funding pagination stopped advancing for {symbol}")
        cursor = next_cursor
        time.sleep(exchange.rateLimit / 1000.0)

    if not rows:
        return pd.DataFrame(columns=["funding_rate"], dtype=float)
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    frame = frame.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    frame.index = frame.index.floor("h")
    return frame[~frame.index.duplicated(keep="last")]


def assert_hourly_utc(index: pd.DatetimeIndex, label: str) -> None:
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or str(index.tz) != "UTC":
        raise AssertionError(f"{label}: expected a UTC DatetimeIndex")
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise AssertionError(f"{label}: timestamps are unordered or duplicated")
    if len(index) > 1 and not index.to_series().diff().dropna().eq(HOUR).all():
        raise AssertionError(f"{label}: timestamps are not continuous hourly bars")


def _fetch_aligned(
    exchange: ccxt.Exchange,
    symbol: str,
    start_ms: int,
    end_ms: int,
    index: pd.DatetimeIndex,
    *,
    venue_label: str,
) -> pd.DataFrame:
    print(f"Fetching {symbol} {venue_label} 1h bars...")
    bars = fetch_ohlcv_range(exchange, symbol, start_ms, end_ms)
    if bars.empty:
        raise RuntimeError(f"No OHLCV history returned for {symbol} ({venue_label})")
    aligned = bars.reindex(index)
    missing = aligned[["close", "volume"]].isna().sum()
    if int(missing.sum()) != 0:
        raise AssertionError(
            f"{symbol} does not cover the v2a hourly index: {missing[missing > 0].to_dict()}"
        )
    return aligned


def build_v3(v2a_path: Path = DEFAULT_V2A, out_path: Path = DEFAULT_OUTPUT) -> Path:
    v2a_path = Path(v2a_path).resolve(strict=True)
    out_path = Path(out_path).resolve()
    development_v2_dir = (ROOT / "data" / "development_v2").resolve()
    if not out_path.is_relative_to(development_v2_dir):
        raise ValueError("v3 output must remain under data/development_v2")
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite versioned dataset: {out_path}")

    v2a = pd.read_parquet(v2a_path)
    if list(v2a.columns) != CORE_COLS:
        raise AssertionError(f"Unexpected v2a schema: {list(v2a.columns)}")
    assert_hourly_utc(v2a.index, "v2a")
    start_ts, end_ts = v2a.index.min(), v2a.index.max()
    start_ms = int(start_ts.timestamp() * 1000)
    end_ms = int((end_ts + HOUR).timestamp() * 1000)

    usdm = ccxt.binanceusdm({"enableRateLimit": True})
    spot = ccxt.binance({"enableRateLimit": True})

    btc = _fetch_aligned(usdm, "BTC/USDT:USDT", start_ms, end_ms, v2a.index, venue_label="USD-M perp")
    eth = _fetch_aligned(usdm, "ETH/USDT:USDT", start_ms, end_ms, v2a.index, venue_label="USD-M perp")
    paxg_spot = _fetch_aligned(spot, "PAXG/USDT", start_ms, end_ms, v2a.index, venue_label="spot")

    print("Fetching BTC/USDT:USDT funding history...")
    btc_funding = fetch_funding_range(usdm, "BTC/USDT:USDT", start_ms, end_ms)
    if btc_funding.empty:
        raise RuntimeError("No BTC perpetual funding history returned")

    v3 = v2a.copy()
    v3["btc_close"] = btc["close"]
    v3["btc_volume"] = btc["volume"]
    v3["btc_funding_rate"] = btc_funding["funding_rate"].reindex(v2a.index).fillna(0.0)
    v3["eth_close"] = eth["close"]
    v3["eth_volume"] = eth["volume"]
    v3["paxg_spot_close"] = paxg_spot["close"]
    v3["paxg_spot_volume"] = paxg_spot["volume"]

    pd.testing.assert_frame_equal(v3[CORE_COLS], v2a, check_exact=True)
    assert v3.index.equals(v2a.index)
    if v3.isna().any().any():
        missing = v3.isna().sum()
        raise AssertionError(f"Aligned v3 data contains NaNs: {missing[missing > 0].to_dict()}")
    if not v3.index.equals(v2a.index):
        raise AssertionError("v3 index differs from immutable v2a index")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{out_path.stem}.", suffix=".parquet.tmp", dir=out_path.parent, delete=False
        ) as temp:
            temp_path = Path(temp.name)
        v3.to_parquet(temp_path)
        os.replace(temp_path, out_path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    print(f"Saved {out_path}")
    print(f"  Rows: {len(v3):,}; span: {v3.index[0]} -> {v3.index[-1]}")
    print(f"  Core columns bit-identical to v2a: PASS")
    print(f"  UTC hourly index and aligned feature values: PASS")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2a-path", type=Path, default=DEFAULT_V2A)
    parser.add_argument("--out-path", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build_v3(args.v2a_path, args.out_path)


if __name__ == "__main__":
    main()
