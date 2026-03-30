"""
build_dataset.py
----------------
Assigns forward return as target and assembles the final ML dataset.

Target definition:
  target_t = return of month t+1, observed from end of month t's perspective.
  Features at month t are used to predict the return of month t+1.

Inputs:  features.parquet        (MultiIndex: Date, Ticker)
         monthly_returns.parquet (wide: Date x Ticker)
Output:  dataset.parquet         (MultiIndex: Date, Ticker)
"""

import pandas as pd
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
IN_FEATURES = "features.parquet"
IN_RETURNS  = "monthly_returns.parquet"
OUTPUT      = "dataset.parquet"
# ─────────────────────────────────────────────────────────────────────────────


def load_data():
    features = pd.read_parquet(IN_FEATURES)
    returns  = pd.read_parquet(IN_RETURNS)
    returns.index = pd.to_datetime(returns.index)
    print(f"Features : {features.shape}  (rows, feature_cols)")
    print(f"Returns  : {returns.shape}   (months, tickers)")
    return features, returns


def build_forward_returns(returns: pd.DataFrame) -> pd.Series:
    """
    Shift returns by -1 per ticker so that each month t gets the return of t+1.
    Result is a long-format Series with MultiIndex (Date, Ticker).
    shift(-1) on the wide DataFrame moves each row up by one period,
    so the value at row t is what was originally at row t+1 — no leakage.
    """
    # shift(-1): row at date t receives the value originally at date t+1
    forward = returns.shift(-1)

    # Stack to long format
    forward_long = forward.stack(future_stack=True)
    forward_long.index.names = ["Date", "Ticker"]
    forward_long.name = "target"
    return forward_long


def assemble_dataset(features: pd.DataFrame,
                     forward_returns: pd.Series) -> pd.DataFrame:
    """Join features with target on (Date, Ticker), then drop incomplete rows."""
    dataset = features.join(forward_returns, how="left")

    before = len(dataset)
    dataset = dataset.dropna()
    after  = len(dataset)
    print(f"\nRows before dropna : {before:,}")
    print(f"Rows after  dropna : {after:,}  (dropped {before - after:,})")
    return dataset


def leakage_check(dataset: pd.DataFrame,
                  returns: pd.DataFrame) -> None:
    """
    Verify for January 2015:
      - features use data through end of January 2015
      - target equals the February 2015 return
    momentum_1m at Jan-2015 must equal the Jan-2015 monthly return.
    target at Jan-2015 must equal the Feb-2015 monthly return.
    """
    jan_2015 = pd.Timestamp("2015-01-31")
    feb_2015 = pd.Timestamp("2015-02-28")

    # Find a ticker present in both months
    tickers_jan = dataset.loc[jan_2015].index.get_level_values("Ticker") \
        if jan_2015 in dataset.index.get_level_values("Date") \
        else pd.Index([])

    if len(tickers_jan) == 0:
        print("\nLeakage check: January 2015 not found in dataset.")
        return

    ticker = tickers_jan[0]

    row        = dataset.loc[(jan_2015, ticker)]
    feat_mom1m = row["momentum_1m"]
    target_val = row["target"]
    feb_return = returns.loc[feb_2015, ticker] if feb_2015 in returns.index else float("nan")

    print("\n" + "─" * 55)
    print("  LEAKAGE CHECK — January 2015")
    print("─" * 55)
    print(f"  Ticker           : {ticker}")
    print(f"  momentum_1m      : {feat_mom1m:.6f}  ← return of Jan 2015 (known at end of Jan)")
    print(f"  target in dataset: {target_val:.6f}  ← should be Feb 2015 return")
    print(f"  Feb 2015 return  : {feb_return:.6f}  ← direct lookup from returns table")
    match = abs(target_val - feb_return) < 1e-10
    print(f"  Match: {'✓ OK — no leakage' if match else '✗ MISMATCH — CHECK SHIFT LOGIC'}")
    print("─" * 55)


def print_summary(dataset: pd.DataFrame) -> None:
    dates   = dataset.index.get_level_values("Date")
    tickers = dataset.index.get_level_values("Ticker")
    target  = dataset["target"]

    print("\n" + "=" * 60)
    print("  DATASET SUMMARY")
    print("=" * 60)
    print(f"  Total observations : {len(dataset):,}")
    print(f"  Unique dates       : {dates.nunique()}")
    print(f"  Unique tickers     : {tickers.nunique()}")
    print(f"  Date range         : {dates.min().date()} → {dates.max().date()}")
    print(f"\n  Target distribution (forward monthly return):")
    desc = target.describe(percentiles=[.05, .25, .5, .75, .95])
    for stat, val in desc.items():
        print(f"    {stat:<6} {val:>10.4f}")
    pct_positive = (target > 0).mean() * 100
    print(f"    {'%>0':<6} {pct_positive:>9.1f}%")
    print("=" * 60 + "\n")


def main():
    features, returns = load_data()

    print("\nBuilding forward returns (shift -1 per ticker)...")
    forward_returns = build_forward_returns(returns)

    print("Joining features + target and dropping NaNs...")
    dataset = assemble_dataset(features, forward_returns)

    # Save
    dataset.to_parquet(OUTPUT)
    print(f"\nSaved → {OUTPUT}  {dataset.shape}")

    # Checks
    leakage_check(dataset, returns)
    print_summary(dataset)


if __name__ == "__main__":
    main()
