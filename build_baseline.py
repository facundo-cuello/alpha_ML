"""
build_baseline.py
-----------------
Computes SPY buy-and-hold baseline metrics for benchmark comparison.

Assumptions:
  - Risk-free rate = 0 (declared simplification; noted in output)
  - Annualization: return = (1 + mean_monthly)^12 - 1
                   vol    = std_monthly * sqrt(12)
                   Sharpe = annualized_return / annualized_vol

Input:  monthly_returns.parquet
Output: baseline_spy.parquet
"""

import pandas as pd
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
IN_RETURNS  = "monthly_returns.parquet"
OUTPUT      = "baseline_spy.parquet"
RF_ANNUAL   = 0.0    # risk-free rate assumption (declared simplification)
# ─────────────────────────────────────────────────────────────────────────────


def load_spy(path: str) -> pd.Series:
    returns = pd.read_parquet(path)
    returns.index = pd.to_datetime(returns.index)

    if "SPY" not in returns.columns:
        raise ValueError("SPY column not found in monthly_returns.parquet")

    spy = returns["SPY"].dropna()
    spy = spy.sort_index()
    print(f"SPY returns loaded : {len(spy)} months")
    print(f"Date range         : {spy.index[0].date()} → {spy.index[-1].date()}")
    return spy


def equity_curve(returns: pd.Series) -> pd.Series:
    """Compounded equity curve starting at 1.0."""
    curve = (1 + returns).cumprod()
    curve.name = "equity_curve"
    return curve


def max_drawdown(curve: pd.Series) -> float:
    """Maximum peak-to-trough drawdown of the equity curve."""
    rolling_max = curve.cummax()
    drawdown    = (curve - rolling_max) / rolling_max
    return drawdown.min()


def compute_metrics(returns: pd.Series, rf_annual: float) -> dict:
    rf_monthly      = (1 + rf_annual) ** (1 / 12) - 1
    mean_monthly    = returns.mean()
    std_monthly     = returns.std(ddof=1)

    ann_return      = (1 + mean_monthly) ** 12 - 1
    ann_vol         = std_monthly * np.sqrt(12)
    sharpe          = (ann_return - rf_annual) / ann_vol if ann_vol > 0 else np.nan

    curve           = equity_curve(returns)
    mdd             = max_drawdown(curve)
    total_return    = curve.iloc[-1] - 1

    n_years         = len(returns) / 12
    cagr            = (1 + total_return) ** (1 / n_years) - 1

    return {
        "total_return"    : total_return,
        "cagr"            : cagr,
        "ann_return"      : ann_return,
        "ann_vol"         : ann_vol,
        "sharpe"          : sharpe,
        "max_drawdown"    : mdd,
        "n_months"        : len(returns),
        "rf_assumption"   : rf_annual,
    }


def print_metrics(metrics: dict) -> None:
    print("\n" + "=" * 50)
    print("  SPY BUY & HOLD — BASELINE METRICS")
    print("=" * 50)
    print(f"  Assumption: Rf = {metrics['rf_assumption']:.0%} (simplified)")
    print(f"  Period     : {metrics['n_months']} months")
    print(f"\n  Total return       : {metrics['total_return']:>9.2%}")
    print(f"  CAGR               : {metrics['cagr']:>9.2%}")
    print(f"  Ann. return (mean) : {metrics['ann_return']:>9.2%}")
    print(f"  Ann. volatility    : {metrics['ann_vol']:>9.2%}")
    print(f"  Sharpe ratio       : {metrics['sharpe']:>9.4f}")
    print(f"  Max drawdown       : {metrics['max_drawdown']:>9.2%}")
    print("=" * 50 + "\n")


def main():
    spy     = load_spy(IN_RETURNS)
    curve   = equity_curve(spy)
    metrics = compute_metrics(spy, RF_ANNUAL)

    # Assemble output DataFrame
    baseline = pd.DataFrame({
        "returns"     : spy,
        "equity_curve": curve,
    })
    baseline.index.name = "Date"
    baseline.to_parquet(OUTPUT)
    print(f"\nSaved → {OUTPUT}  ({baseline.shape})")

    print_metrics(metrics)


if __name__ == "__main__":
    main()
