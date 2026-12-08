"""Build a versioned development Parquet by prepending earlier perp history to v1.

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
SCHEMA = ["open", "high", "low", "close", "volume", "funding_rate"]
PERP_LAUNCH_FULL_HOUR = pd.Timestamp("2025-03-27 11:00:00+00:00")
HOUR = pd.Timedelta(hours=1)
HOUR_MS = 3_600_000


def fetch_ohlcv_range(
    exchange: ccxt.Exchange, symbol: str, start_ms: int, end_ms: int, limit: int = 1000
) -> pd.DataFrame:
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        batch = exchange.fetch_ohlcv(symbol, timeframe="1h", since=cursor, limit=limit)
        batch = [row for row in batch if start_ms <= row[0] < end_ms]
        if not batch:
            break
        rows.extend(batch)
        next_cursor = max(row[0] for row in batch) + HOUR_MS
        if next_cursor <= cursor:
            raise RuntimeError("OHLCV pagination stopped advancing")
        cursor = next_cursor
        time.sleep(exchange.rateLimit / 1000.0)

    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    frame = pd.DataFrame(
        rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    return frame.drop_duplicates("timestamp").set_index("timestamp").sort_index()


def fetch_funding_range(
    exchange: ccxt.Exchange, symbol: str, start_ms: int, end_ms: int, limit: int = 1000
) -> pd.DataFrame:
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        batch = exchange.fetch_funding_rate_history(
            symbol, since=cursor, limit=limit, params={"endTime": end_ms - 1}
        )
        batch = [row for row in batch if start_ms <= row["timestamp"] < end_ms]
        if not batch:
            break
        rows.extend(
            {"timestamp": row["timestamp"], "funding_rate": float(row["fundingRate"])}
            for row in batch
        )
        next_cursor = max(row["timestamp"] for row in batch) + 1
        if next_cursor <= cursor:
            raise RuntimeError("Funding pagination stopped advancing")
        cursor = next_cursor
        time.sleep(exchange.rateLimit / 1000.0)

    if not rows:
        return pd.DataFrame(columns=["funding_rate"])
    funding = pd.DataFrame(rows)
    funding["timestamp"] = pd.to_datetime(funding["timestamp"], unit="ms", utc=True)
    funding = funding.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    funding.index = funding.index.floor("h")
    return funding[~funding.index.duplicated(keep="last")]


def _assert_hourly(frame: pd.DataFrame, label: str) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise AssertionError(f"{label}: expected a timezone-aware DatetimeIndex")
    if str(frame.index.tz) != "UTC":
        raise AssertionError(f"{label}: timestamps must be UTC")
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise AssertionError(f"{label}: index is unordered or contains duplicates")
    gaps = frame.index.to_series().diff().dropna()
    if not gaps.eq(HOUR).all():
        bad = gaps[gaps != HOUR].head(5).to_dict()
        raise AssertionError(f"{label}: missing/non-hourly timestamps: {bad}")


def build_backfill(v1_path: Path, out_path: Path) -> Path:
    v1_path = v1_path.resolve(strict=True)
    out_path = out_path.resolve()
    dev_dir = (ROOT / "data" / "development").resolve()
    v2_dir = (ROOT / "data" / "development_v2").resolve()
    if not v1_path.is_relative_to(dev_dir):
        raise ValueError("v1 must be read from data/development")
    if not out_path.is_relative_to(v2_dir):
        raise ValueError("v2 output must be under data/development_v2")
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite versioned dataset: {out_path}")

    v1 = pd.read_parquet(v1_path)
    if list(v1.columns) != SCHEMA:
        raise AssertionError(f"Unexpected v1 schema: {list(v1.columns)}")
    _assert_hourly(v1, "v1")
    v1_start, v1_end = v1.index.min(), v1.index.max()
    if v1_end != pd.Timestamp("2026-09-24 21:00:00+00:00"):
        raise AssertionError(f"Unexpected pinned dev end timestamp: {v1_end}")
    if PERP_LAUNCH_FULL_HOUR >= v1_start:
        raise AssertionError("Perpetual launch hour must precede the v1 start")

    start_ms = int(PERP_LAUNCH_FULL_HOUR.timestamp() * 1000)
    end_ms = int(v1_start.timestamp() * 1000)
    usdm = ccxt.binanceusdm({"enableRateLimit": True})
    print(f"Fetching USD-M PAXG/USDT:USDT [{PERP_LAUNCH_FULL_HOUR} -> {v1_start})...")
    perp_ohlcv = fetch_ohlcv_range(usdm, "PAXG/USDT:USDT", start_ms, end_ms)
    if perp_ohlcv.empty:
        raise RuntimeError("Binance returned no pre-v1 PAXG perpetual candles")
    if perp_ohlcv.index.min() != PERP_LAUNCH_FULL_HOUR:
        raise AssertionError(f"Perpetual history starts at {perp_ohlcv.index.min()}, not launch hour")
    _assert_hourly(perp_ohlcv, "backfilled perpetual OHLCV")
    perp_funding = fetch_funding_range(usdm, "PAXG/USDT:USDT", start_ms, end_ms)
    perp = perp_ohlcv.join(perp_funding, how="left")
    perp["funding_rate"] = perp["funding_rate"].fillna(0.0)
    perp = perp[SCHEMA]

    v2 = pd.concat([perp, v1], axis=0).sort_index()
    v2 = v2[~v2.index.duplicated(keep="last")]
    if list(v2.columns) != SCHEMA:
        raise AssertionError(f"v2 schema mismatch: {list(v2.columns)}")
    _assert_hourly(v2, "v2")
    if v2.index.min() != PERP_LAUNCH_FULL_HOUR or v2.index.max() != v1_end:
        raise AssertionError(f"Unexpected v2 range: {v2.index.min()} -> {v2.index.max()}")

    trailing = v2.loc[v1.index]
    pd.testing.assert_frame_equal(trailing, v1, check_exact=True)
    if len(trailing) != 7008:
        raise AssertionError(f"Expected 7,008 unchanged v1 rows, found {len(trailing)}")
    if float((trailing["close"] - v1["close"]).abs().max()) != 0.0:
        raise AssertionError("v1 close values differ in v2 tail")
    if float((trailing["funding_rate"] - v1["funding_rate"]).abs().max()) != 0.0:
        raise AssertionError("v1 funding values differ in v2 tail")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{out_path.stem}.", suffix=".parquet.tmp", dir=out_path.parent, delete=False
        ) as temp_file:
            temp_name = temp_file.name
        v2.to_parquet(temp_name)
        os.replace(temp_name, out_path)
        temp_name = None
    finally:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)

    print("Integrity: schema, UTC hourly continuity, pinned end, and exact v1 tail all PASS.")
    print(
        f"Saved {out_path}\n"
        f"  Rows: {len(v2)} (added {len(v2) - len(v1)} earlier perp bars)\n"
        f"  Span: {v2.index.min()} -> {v2.index.max()}\n"
        f"  Unchanged v1 tail: {len(trailing)} rows, max |diff| close/funding = 0"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--v1-path", type=Path,
        default=Path("data/development/PAXG_USDT_USDT_1h_365d.parquet"),
    )
    parser.add_argument(
        "--out-path", type=Path,
        default=Path("data/development_v2/paxgusdt_1h_v2a_perp_dev.parquet"),
    )
    args = parser.parse_args()
    build_backfill(args.v1_path, args.out_path)


if __name__ == "__main__":
    main()
