"""
build_features.py
-----------------
Builds monthly features for cross-sectional return prediction.
All features for month t use only information available through end of month t.

Inputs:  prices.parquet         (daily,   date x ticker)
         monthly_prices.parquet (monthly, date x ticker)
         monthly_returns.parquet(monthly, date x ticker)
Output:  features.parquet       (MultiIndex: date, ticker)
"""

import pandas as pd
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
IN_DAILY    = "prices.parquet"
IN_MONTHLY_P = "monthly_prices.parquet"
IN_MONTHLY_R = "monthly_returns.parquet"
OUTPUT       = "features.parquet"
# ─────────────────────────────────────────────────────────────────────────────


# ── Loaders ──────────────────────────────────────────────────────────────────

def load_data():
    daily   = pd.read_parquet(IN_DAILY)
    monthly_prices  = pd.read_parquet(IN_MONTHLY_P)
    monthly_returns = pd.read_parquet(IN_MONTHLY_R)

    daily.index = pd.to_datetime(daily.index)
    monthly_prices.index  = pd.to_datetime(monthly_prices.index)
    monthly_returns.index = pd.to_datetime(monthly_returns.index)

    # Flatten MultiIndex columns if yfinance produced them
    for df in (daily, monthly_prices, monthly_returns):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

    print(f"Daily prices    : {daily.shape}")
    print(f"Monthly prices  : {monthly_prices.shape}")
    print(f"Monthly returns : {monthly_returns.shape}")
    return daily, monthly_prices, monthly_returns


# ── Momentum features (monthly) ───────────────────────────────────────────────

def calc_momentum(monthly_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Momentum features for month t, using returns up to and including month t.
    momentum_1m  = r_t
    momentum_3m  = cumulative return over t-2 .. t  = (1+r_{t-2})*(1+r_{t-1})*(1+r_t) - 1
    momentum_12m = cumulative return over t-11 .. t
    No leakage: all returns are already observed by end of month t.
    """
    r = monthly_returns

    mom_1m = r.copy()
    mom_1m.columns.name = None

    # Cumulative product over rolling window: (1+r1)*(1+r2)*...*(1+rN) - 1
    def cum_return(df: pd.DataFrame, window: int) -> pd.DataFrame:
        return (1 + df).rolling(window).apply(np.prod, raw=True) - 1

    mom_3m  = cum_return(r, 3)
    mom_12m = cum_return(r, 12)

    return mom_1m, mom_3m, mom_12m


# ── Volatility features (daily → monthly) ────────────────────────────────────

def calc_volatility(daily: pd.DataFrame,
                    monthly_index: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each month-end date in monthly_index, compute realized volatility
    of daily returns over the trailing 1-month and 3-month windows.
    Window is defined by calendar months, not fixed day counts, to avoid
    accidentally including the first day of the next month.
    """
    daily_returns = daily.pct_change()   # no ffill here — use raw daily gaps

    vol_1m_rows = {}
    vol_3m_rows = {}

    for month_end in monthly_index:
        # Last day of the PREVIOUS month = one day before the window start
        # 1m window: all trading days whose date <= month_end and >= first day of same month
        month_start_1m = month_end - pd.offsets.MonthBegin(1)
        month_start_3m = month_end - pd.offsets.MonthBegin(3)

        mask_1m = (daily_returns.index > month_start_1m) & (daily_returns.index <= month_end)
        mask_3m = (daily_returns.index > month_start_3m) & (daily_returns.index <= month_end)

        slice_1m = daily_returns.loc[mask_1m]
        slice_3m = daily_returns.loc[mask_3m]

        # std(ddof=1); NaN if fewer than 2 observations
        vol_1m_rows[month_end] = slice_1m.std(ddof=1)
        vol_3m_rows[month_end] = slice_3m.std(ddof=1)

    vol_1m = pd.DataFrame(vol_1m_rows).T
    vol_3m = pd.DataFrame(vol_3m_rows).T
    vol_1m.index.name = "Date"
    vol_3m.index.name = "Date"

    return vol_1m, vol_3m


# ── Ratio feature ─────────────────────────────────────────────────────────────

def calc_return_vol_ratio(mom_3m: pd.DataFrame, vol_3m: pd.DataFrame) -> pd.DataFrame:
    """momentum_3m / volatility_3m; NaN where vol == 0 or vol is NaN."""
    ratio = mom_3m / vol_3m.replace(0, np.nan)
    return ratio


# ── Assemble long-format features ────────────────────────────────────────────

def assemble_features(mom_1m, mom_3m, mom_12m,
                      vol_1m, vol_3m, ratio) -> pd.DataFrame:
    """
    Stack each wide DataFrame to long format, then merge on (Date, Ticker).
    Result has MultiIndex (Date, Ticker) and one column per feature.
    """
    def to_long(df: pd.DataFrame, name: str) -> pd.Series:
        s = df.stack(future_stack=True)
        s.index.names = ["Date", "Ticker"]
        s.name = name
        return s

    parts = [
        to_long(mom_1m,  "momentum_1m"),
        to_long(mom_3m,  "momentum_3m"),
        to_long(mom_12m, "momentum_12m"),
        to_long(vol_1m,  "volatility_1m"),
        to_long(vol_3m,  "volatility_3m"),
        to_long(ratio,   "return_vol_ratio_3m"),
    ]

    features = pd.concat(parts, axis=1)
    features.sort_index(inplace=True)
    return features


# ── Leakage sanity check ──────────────────────────────────────────────────────

def leakage_check(features: pd.DataFrame, monthly_returns: pd.DataFrame) -> None:
    """
    Spot-check: momentum_1m for a given (date, ticker) must equal
    the monthly return for that same (date, ticker).
    """
    sample_date   = features.index.get_level_values("Date")[100]
    sample_ticker = features.index.get_level_values("Ticker")[100]

    feat_val   = features.loc[(sample_date, sample_ticker), "momentum_1m"]
    return_val = monthly_returns.loc[sample_date, sample_ticker]

    match = abs(feat_val - return_val) < 1e-10
    print(f"\nLeakage check — {sample_ticker} @ {sample_date.date()}")
    print(f"  momentum_1m in features : {feat_val:.6f}")
    print(f"  monthly_return (source) : {return_val:.6f}")
    print(f"  Match: {'✓ OK' if match else '✗ MISMATCH — CHECK FOR LEAKAGE'}")


# ── Summary ───────────────────────────────────────────────────────────────────

def print_summary(features: pd.DataFrame) -> None:
    print("\n" + "=" * 65)
    print("  FEATURE SUMMARY")
    print("=" * 65)
    print(f"  Total rows (date × ticker) : {len(features):,}")
    print(f"  Dates                      : {features.index.get_level_values('Date').nunique()}")
    print(f"  Tickers                    : {features.index.get_level_values('Ticker').nunique()}")

    print("\n  NaN counts per feature:")
    nan_counts = features.isna().sum()
    nan_pct    = features.isna().mean() * 100
    for col in features.columns:
        print(f"    {col:<25} {nan_counts[col]:>7,} NaNs  ({nan_pct[col]:.1f}%)")

    print("\n  Descriptive statistics:")
    print(features.describe().map(lambda x: f"{x:.4f}").to_string())
    print("=" * 65 + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    daily, monthly_prices, monthly_returns = load_data()

    print("\nCalculating momentum features...")
    mom_1m, mom_3m, mom_12m = calc_momentum(monthly_returns)

    print("Calculating volatility features (iterating over months)...")
    vol_1m, vol_3m = calc_volatility(daily, monthly_returns.index)

    print("Calculating return/vol ratio...")
    ratio = calc_return_vol_ratio(mom_3m, vol_3m)

    print("Assembling long-format feature table...")
    features = assemble_features(mom_1m, mom_3m, mom_12m, vol_1m, vol_3m, ratio)

    # Save
    features.to_parquet(OUTPUT)
    print(f"\nSaved → {OUTPUT}  {features.shape}")

    # Checks
    leakage_check(features, monthly_returns)
    print_summary(features)


if __name__ == "__main__":
    main()