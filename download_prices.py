"""
download_prices.py
------------------
Downloads adjusted close prices for all current S&P 500 constituents
plus SPY benchmark from Yahoo Finance, saves as prices.parquet.
"""

import os
import io
import time
import logging
import requests
import pandas as pd
import yfinance as yf

# ── Config ────────────────────────────────────────────────────────────────────
START_DATE = "2006-01-01"
END_DATE   = None           # None = today
OUTPUT     = "prices.parquet"
SLEEP_SEC  = 0.3            # pause between downloads to avoid rate-limiting
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


def get_sp500_tickers() -> list[str]:
    """
    Scrape current S&P 500 constituents from Wikipedia.
    Uses requests with a browser User-Agent to avoid 403 blocks.
    """
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/123.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    tickers = tables[0]["Symbol"].str.replace(".", "-", regex=False).tolist()
    log.info(f"Found {len(tickers)} tickers on Wikipedia")
    return tickers


def download_ticker(ticker: str, start: str, end) -> pd.Series | None:
    """
    Download adjusted close for a single ticker.
    Returns a Series indexed by date, or None on failure.
    """
    try:
        raw = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=True,   # gives true adjusted prices
            progress=False,
        )
        if raw.empty:
            log.warning(f"{ticker}: empty response")
            return None

        close = raw["Close"]

        # yfinance may return a DataFrame with MultiIndex columns when
        # auto_adjust=True; flatten to a plain Series
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

        close.name = ticker
        return close

    except Exception as exc:
        log.warning(f"{ticker}: download failed — {exc}")
        return None


def build_price_matrix(tickers: list[str], start: str, end) -> tuple[pd.DataFrame, list[str]]:
    """
    Iterate over tickers, download each, and assemble a date × ticker matrix.
    Returns the DataFrame and the list of failed tickers.
    """
    series_list: list[pd.Series] = []
    failed: list[str] = []

    for i, ticker in enumerate(tickers, 1):
        log.info(f"[{i}/{len(tickers)}] Downloading {ticker}")
        s = download_ticker(ticker, start, end)
        if s is not None:
            series_list.append(s)
        else:
            failed.append(ticker)
        time.sleep(SLEEP_SEC)

    if not series_list:
        raise RuntimeError("No data downloaded — check connectivity.")

    prices = pd.concat(series_list, axis=1)
    prices.index = pd.to_datetime(prices.index)
    prices.sort_index(inplace=True)
    return prices, failed


def print_summary(prices: pd.DataFrame, failed: list[str]) -> None:
    total_cells = prices.size
    nan_pct = prices.isna().sum().sum() / total_cells * 100

    print("\n" + "=" * 55)
    print("  DOWNLOAD SUMMARY")
    print("=" * 55)
    print(f"  Tickers downloaded : {prices.shape[1]}")
    print(f"  Tickers failed     : {len(failed)}")
    print(f"  Date range         : {prices.index.min().date()} → {prices.index.max().date()}")
    print(f"  Trading days       : {len(prices)}")
    print(f"  NaN share          : {nan_pct:.2f}%")
    if failed:
        print(f"\n  Failed tickers ({len(failed)}):")
        for t in failed:
            print(f"    - {t}")
    print("=" * 55 + "\n")


def main():
    # Step 1: get tickers
    tickers = get_sp500_tickers()

    # Add SPY as benchmark (deduplicate in case it's already there)
    if "SPY" not in tickers:
        tickers = ["SPY"] + tickers

    # Step 2-4: download and assemble
    prices, failed = build_price_matrix(tickers, START_DATE, END_DATE)

    # Step 5: persist
    tmp = OUTPUT + ".tmp"
    prices.to_parquet(tmp)
    os.replace(tmp, OUTPUT)
    log.info(f"Saved → {OUTPUT}  ({prices.shape[0]} rows × {prices.shape[1]} cols)")

    # Step 6: summary
    print_summary(prices, failed)


if __name__ == "__main__":
    main()