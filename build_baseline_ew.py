"""
build_baseline_ew.py
--------------------
Computes equal-weight (EW) universe baseline: each month, hold all available
tickers with equal weight, rebalance monthly.

Monthly portfolio return = simple cross-sectional mean of all available returns.

Assumptions:
  - No transaction costs (theoretical benchmark)
  - Risk-free rate = 0
  - Annualization: return = (1 + mean_monthly)^12 - 1
                   vol    = std_monthly * sqrt(12)
                   Sharpe = annualized_return / annualized_vol

Input:  monthly_returns.parquet
Output: baseline_ew.parquet
"""

import pandas as pd
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
IN_RETURNS = "monthly_returns.parquet"
OUTPUT     = "baseline_ew.parquet"
RF_ANNUAL  = 0.0
# ─────────────────────────────────────────────────────────────────────────────


def load_returns(path: str) -> pd.DataFrame:
    returns = pd.read_parquet(path)
    returns.index = pd.to_datetime(returns.index)
    returns = returns.sort_index()

    # Drop SPY — it's the market benchmark, not a stock
    if "SPY" in returns.columns:
        returns = returns.drop(columns=["SPY"])

    print(f"Universe loaded : {returns.shape[1]} tickers, {returns.shape[0]} months")
    print(f"Date range      : {returns.index[0].date()} → {returns.index[-1].date()}")
    return returns


def equal_weight_returns(returns: pd.DataFrame) -> pd.DataFrame:
    """
    For each month, average all non-NaN returns across tickers.
    Each ticker gets weight 1/N where N = number of available tickers that month.
    """
    ew_returns = returns.mean(axis=1)   # skipna=True by default
    n_tickers  = returns.notna().sum(axis=1)

    result = pd.DataFrame({
        "returns"  : ew_returns,
        "n_tickers": n_tickers,
    })
    result.index.name = "Date"
    return result


def equity_curve(returns: pd.Series) -> pd.Series:
    curve = (1 + returns).cumprod()
    curve.name = "equity_curve"
    return curve


def max_drawdown(curve: pd.Series) -> float:
    rolling_max = curve.cummax()
    drawdown    = (curve - rolling_max) / rolling_max
    return drawdown.min()


def compute_metrics(returns: pd.Series, rf_annual: float) -> dict:
    mean_monthly = returns.mean()
    std_monthly  = returns.std(ddof=1)

    ann_return   = (1 + mean_monthly) ** 12 - 1
    ann_vol      = std_monthly * np.sqrt(12)
    sharpe       = (ann_return - rf_annual) / ann_vol if ann_vol > 0 else np.nan

    curve        = equity_curve(returns)
    mdd          = max_drawdown(curve)
    total_return = curve.iloc[-1] - 1
    n_years      = len(returns) / 12
    cagr         = (1 + total_return) ** (1 / n_years) - 1

    return {
        "total_return" : total_return,
        "cagr"         : cagr,
        "ann_return"   : ann_return,
        "ann_vol"      : ann_vol,
        "sharpe"       : sharpe,
        "max_drawdown" : mdd,
        "n_months"     : len(returns),
        "rf_assumption": rf_annual,
    }


def print_metrics(metrics: dict, n_tickers_avg: float) -> None:
    print("\n" + "=" * 55)
    print("  EQUAL-WEIGHT UNIVERSE — BASELINE METRICS")
    print("=" * 55)
    print(f"  Assumption : Rf = {metrics['rf_assumption']:.0%}, no transaction costs")
    print(f"  Period     : {metrics['n_months']} months")
    print(f"  Avg tickers/month : {n_tickers_avg:.0f}")
    print(f"\n  Total return       : {metrics['total_return']:>9.2%}")
    print(f"  CAGR               : {metrics['cagr']:>9.2%}")
    print(f"  Ann. return (mean) : {metrics['ann_return']:>9.2%}")
    print(f"  Ann. volatility    : {metrics['ann_vol']:>9.2%}")
    print(f"  Sharpe ratio       : {metrics['sharpe']:>9.4f}")
    print(f"  Max drawdown       : {metrics['max_drawdown']:>9.2%}")
    print("=" * 55 + "\n")


def main():
    returns   = load_returns(IN_RETURNS)
    ew        = equal_weight_returns(returns)
    curve     = equity_curve(ew["returns"])
    metrics   = compute_metrics(ew["returns"], RF_ANNUAL)

    # Assemble output
    baseline = pd.DataFrame({
        "returns"     : ew["returns"],
        "equity_curve": curve,
        "n_tickers"   : ew["n_tickers"],
    })
    baseline.to_parquet(OUTPUT)
    print(f"\nSaved → {OUTPUT}  ({baseline.shape})")

    print_metrics(metrics, ew["n_tickers"].mean())


if __name__ == "__main__":
    main()
