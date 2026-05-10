"""Step 1 — Live web scraping from Binance public REST API.

Run modes:
  python -m src.ingest.scraper --bootstrap   # scrape ~15 min then exit (for offline training)
  python -m src.ingest.scraper --live        # scrape continuously, append to live_buffer

Each tick produces a row {timestamp, symbol, price, qty, quote_qty, is_buyer_maker, case_id}.
Bootstrap data lands in data/raw/<symbol>_<UTCdate>.parquet (one file per UTC day).
Live ticks append to data/live_buffer.parquet (rolling).
"""
from __future__ import annotations

import argparse
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.common.config import Paths, settings

BINANCE_TRADES_URL = "https://api.binance.com/api/v3/trades"
LIVE_BUFFER_MAX_ROWS = 5000


def _fetch_trades(symbol: str, limit: int = 100) -> list[dict]:
    """One HTTP call to Binance public REST. No auth required."""
    resp = requests.get(BINANCE_TRADES_URL, params={"symbol": symbol, "limit": limit}, timeout=10)
    resp.raise_for_status()
    return resp.json()


def _normalize(raw: list[dict], symbol: str) -> pd.DataFrame:
    rows = []
    for t in raw:
        rows.append(
            {
                "case_id": f"{symbol}-{t['id']}-{uuid.uuid4().hex[:6]}",
                "timestamp": datetime.fromtimestamp(t["time"] / 1000, tz=timezone.utc),
                "symbol": symbol,
                "price": float(t["price"]),
                "qty": float(t["qty"]),
                "quote_qty": float(t["quoteQty"]),
                "is_buyer_maker": bool(t["isBuyerMaker"]),
            }
        )
    return pd.DataFrame(rows)


def _append_parquet(df: pd.DataFrame, path: Path) -> None:
    if df.empty:
        return
    if path.exists():
        existing = pd.read_parquet(path)
        df = pd.concat([existing, df], ignore_index=True)
        df = df.drop_duplicates(subset=["case_id"], keep="last")
    df.to_parquet(path, index=False)


def _trim_live_buffer(path: Path, max_rows: int) -> None:
    if not path.exists():
        return
    df = pd.read_parquet(path)
    if len(df) > max_rows:
        df = df.tail(max_rows).reset_index(drop=True)
        df.to_parquet(path, index=False)


def bootstrap(minutes: int) -> Path:
    """Scrape for `minutes` minutes into data/raw/, return the parquet path."""
    symbol = settings.binance_symbol
    end = time.time() + minutes * 60
    out_path = Paths.data_raw / f"{symbol}_{datetime.utcnow().date().isoformat()}.parquet"
    seen = 0
    while time.time() < end:
        try:
            df = _normalize(_fetch_trades(symbol, limit=500), symbol)
            _append_parquet(df, out_path)
            seen += len(df)
            print(f"[bootstrap] {symbol} +{len(df)} rows (total {seen}) -> {out_path.name}")
        except Exception as e:  # noqa: BLE001
            print(f"[bootstrap] error: {e}")
        time.sleep(settings.scrape_interval_sec)
    print(f"[bootstrap] DONE: {seen} rows in {out_path}")
    return out_path


def live() -> None:
    """Append fresh trades to live_buffer.parquet forever."""
    symbol = settings.binance_symbol
    while True:
        try:
            df = _normalize(_fetch_trades(symbol, limit=50), symbol)
            _append_parquet(df, Paths.live_buffer)
            _trim_live_buffer(Paths.live_buffer, LIVE_BUFFER_MAX_ROWS)
            print(f"[live] {symbol} +{len(df)} rows -> {Paths.live_buffer.name}")
        except Exception as e:  # noqa: BLE001
            print(f"[live] error: {e}")
        time.sleep(settings.scrape_interval_sec)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bootstrap", action="store_true")
    p.add_argument("--live", action="store_true")
    p.add_argument("--minutes", type=int, default=settings.scrape_bootstrap_minutes)
    args = p.parse_args()
    if args.bootstrap:
        bootstrap(args.minutes)
    elif args.live:
        live()
    else:
        p.error("specify --bootstrap or --live")


if __name__ == "__main__":
    main()
