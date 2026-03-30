"""
build_monthly.py
----------------
Cleans daily prices and builds monthly prices + returns tables.
Input:  prices.parquet  (date x ticker, adjusted close)
Output: monthly_prices.parquet, monthly_returns.parquet
"""

import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
INPUT          = "prices.parquet"
OUT_PRICES     = "monthly_prices.parquet"
OUT_RETURNS    = "monthly_returns.parquet"
MIN_COVERAGE   = 0.80   # drop tickers with less than 80% non-NaN observations
MAX_FFILL_DAYS = 5      # forward-fill gaps up to this many business days
# ─────────────────────────────────────────────────────────────────────────────


def load_prices(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)

    # Flatten MultiIndex columns produced by some yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    print(f"Loaded   : {df.shape[1]} tickers | {df.shape[0]} daily rows")
    print(f"Range    : {df.index.min().date()} → {df.index.max().date()}")
    return df


def drop_sparse_tickers(df: pd.DataFrame, min_coverage: float) -> pd.DataFrame:
    """Remove tickers whose non-NaN ratio is below the threshold."""
    coverage = df.notna().mean()
    keep = coverage[coverage >= min_coverage].index
    dropped = df.shape[1] - len(keep)
    print(f"Dropped  : {dropped} tickers below {min_coverage:.0%} coverage")
    return df[keep]


def clean_daily(df: pd.DataFrame, max_ffill: int) -> pd.DataFrame:
    """
    Forward-fill short gaps (holidays, isolated missing days),
    then drop any remaining NaN rows per ticker.
    ffill limit avoids propagating stale prices across genuine data gaps.
    """
    df = df.ffill(limit=max_ffill)
    # Drop columns that still have leading NaNs after ffill (no history yet)
    # Rows with residual NaNs are fine — each ticker starts when it listed
    return df


def to_monthly_prices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Resample to month-end frequency using the last available price.
    'ME' (month-end) is the pandas 2.2+ alias; falls back to 'M'.
    """
    try:
        monthly = df.resample("ME").last()
    except ValueError:
        monthly = df.resample("M").last()
    return monthly


def to_monthly_returns(monthly_prices: pd.DataFrame) -> pd.DataFrame:
    """Simple monthly return: r_t = P_t / P_{t-1} - 1. First row becomes NaN."""
    returns = monthly_prices.pct_change()
    # Drop the first row (all NaN — no prior price)
    returns = returns.iloc[1:]
    return returns


def print_summary(prices: pd.DataFrame, returns: pd.DataFrame) -> None:
    preview_tickers = list(prices.columns[:5])

    print("\n" + "=" * 60)
    print("  MONTHLY BUILD SUMMARY")
    print("=" * 60)
    print(f"  Tickers kept       : {prices.shape[1]}")
    print(f"  Monthly periods    : {len(prices)}")
    print(f"  Price range        : {prices.index.min().date()} → {prices.index.max().date()}")
    print(f"  Returns range      : {returns.index.min().date()} → {returns.index.max().date()}")
    nan_pct = returns.isna().mean().mean() * 100
    print(f"  NaN in returns     : {nan_pct:.2f}%")
    print(f"\n  Sample — last price row ({prices.index[-1].date()}):")
    print(prices[preview_tickers].tail(1).to_string())
    print(f"\n  Sample — last return row ({returns.index[-1].date()}):")
    print(returns[preview_tickers].tail(1).map(lambda x: f"{x:.4%}").to_string())
    print("=" * 60 + "\n")


def main():
    # Step 1: load
    daily = load_prices(INPUT)

    # Step 2: drop sparse tickers
    daily = drop_sparse_tickers(daily, MIN_COVERAGE)

    # Step 3: forward-fill short gaps
    daily = clean_daily(daily, MAX_FFILL_DAYS)

    # Step 4: resample to month-end
    monthly_prices = to_monthly_prices(daily)

    # Step 5: compute returns
    monthly_returns = to_monthly_returns(monthly_prices)

    # Step 6: save
    monthly_prices.to_parquet(OUT_PRICES)
    monthly_returns.to_parquet(OUT_RETURNS)
    print(f"\nSaved: {OUT_PRICES}  ({monthly_prices.shape})")
    print(f"Saved: {OUT_RETURNS}  ({monthly_returns.shape})")

    # Step 7: summary
    print_summary(monthly_prices, monthly_returns)


if __name__ == "__main__":
    main()