"""
evaluate_performance.py
-----------------------
Calculates performance metrics for all strategies and compiles a comparison table.

Metrics:
  1. Total return
  2. CAGR
  3. Annualized volatility
  4. Sharpe ratio (rf=0)
  5. Maximum drawdown
  6. Jensen's alpha (OLS regression vs SPY)
  7. Information ratio vs SPY
  8. Average monthly turnover (ML strategies only)

Input:  portfolio_returns.parquet, baseline_spy.parquet, baseline_ew.parquet
Output: metrics_summary.csv
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# ── Config ────────────────────────────────────────────────────────────────────
IN_PORTFOLIO = "portfolio_returns.parquet"
IN_SPY       = "baseline_spy.parquet"
IN_EW        = "baseline_ew.parquet"
OUTPUT_CSV   = "metrics_summary.csv"
RF_ANNUAL    = 0.0
# ─────────────────────────────────────────────────────────────────────────────


# ── Loaders ──────────────────────────────────────────────────────────────────

def load_all():
    portfolio = pd.read_parquet(IN_PORTFOLIO)
    portfolio.index = pd.to_datetime(portfolio.index)

    spy = pd.read_parquet(IN_SPY)
    spy.index = pd.to_datetime(spy.index)

    ew = pd.read_parquet(IN_EW)
    ew.index = pd.to_datetime(ew.index)

    return portfolio, spy, ew


def align_series(portfolio: pd.DataFrame,
                 spy: pd.DataFrame,
                 ew: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Restrict all series to the common date range (ML portfolio window)."""
    start = portfolio.index.min()
    end   = portfolio.index.max()

    spy_r = spy["returns"].loc[start:end]
    ew_r  = ew["returns"].loc[start:end]

    print(f"Common window: {start.date()} → {end.date()}  ({len(portfolio)} months)")
    print(f"SPY aligned  : {len(spy_r)} months")
    print(f"EW aligned   : {len(ew_r)} months")
    return portfolio, spy_r, ew_r


# ── Metric functions ──────────────────────────────────────────────────────────

def total_return(returns: pd.Series) -> float:
    return (1 + returns).prod() - 1


def cagr(returns: pd.Series) -> float:
    n_years = len(returns) / 12
    return (1 + total_return(returns)) ** (1 / n_years) - 1


def ann_vol(returns: pd.Series) -> float:
    return returns.std(ddof=1) * np.sqrt(12)


def sharpe(returns: pd.Series, rf_annual: float = 0.0) -> float:
    rf_monthly  = (1 + rf_annual) ** (1 / 12) - 1
    excess      = returns - rf_monthly
    ann_excess  = excess.mean() * 12
    vol         = ann_vol(returns)
    return ann_excess / vol if vol > 0 else np.nan


def max_drawdown(returns: pd.Series) -> float:
    curve       = (1 + returns).cumprod()
    rolling_max = curve.cummax()
    dd          = (curve - rolling_max) / rolling_max
    return dd.min()


def jensen_alpha(strategy_returns: pd.Series,
                 benchmark_returns: pd.Series,
                 rf_annual: float = 0.0) -> tuple[float, float]:
    """
    OLS: (r_p - rf) = alpha + beta * (r_b - rf) + e
    Returns (alpha_annualized, beta).
    Monthly alpha is annualized as alpha_monthly * 12.
    """
    rf_monthly = (1 + rf_annual) ** (1 / 12) - 1
    idx        = strategy_returns.index.intersection(benchmark_returns.index)
    y          = (strategy_returns.loc[idx] - rf_monthly).values.reshape(-1, 1)
    X          = (benchmark_returns.loc[idx] - rf_monthly).values.reshape(-1, 1)

    reg        = LinearRegression().fit(X, y)
    alpha_m    = float(reg.intercept_[0])
    beta       = float(reg.coef_[0][0])
    return alpha_m * 12, beta   # annualize alpha


def information_ratio(strategy_returns: pd.Series,
                      benchmark_returns: pd.Series) -> float:
    """IR = (ann_return_strategy - ann_return_benchmark) / tracking_error_annualized."""
    idx            = strategy_returns.index.intersection(benchmark_returns.index)
    active         = strategy_returns.loc[idx] - benchmark_returns.loc[idx]
    active_ann     = active.mean() * 12
    tracking_error = active.std(ddof=1) * np.sqrt(12)
    return active_ann / tracking_error if tracking_error > 0 else np.nan


# ── Build metrics table ───────────────────────────────────────────────────────

def compute_metrics_row(name: str,
                        returns: pd.Series,
                        spy_returns: pd.Series,
                        turnover: pd.Series | None = None) -> dict:
    alpha, beta = jensen_alpha(returns, spy_returns, RF_ANNUAL)
    ir          = information_ratio(returns, spy_returns)

    row = {
        "Strategy"       : name,
        "Total Return"   : total_return(returns),
        "CAGR"           : cagr(returns),
        "Ann. Vol"       : ann_vol(returns),
        "Sharpe"         : sharpe(returns, RF_ANNUAL),
        "Max Drawdown"   : max_drawdown(returns),
        "Jensen Alpha"   : alpha,
        "Beta"           : beta,
        "Info Ratio"     : ir,
        "Avg Turnover"   : turnover.mean() if turnover is not None else np.nan,
    }
    return row


def build_metrics_table(portfolio: pd.DataFrame,
                        spy_r: pd.Series,
                        ew_r: pd.Series) -> pd.DataFrame:
    rows = []

    # Baselines (no turnover data)
    rows.append(compute_metrics_row("SPY B&H",      spy_r, spy_r))
    rows.append(compute_metrics_row("EW Universe",  ew_r,  spy_r))

    # ML strategies (net returns)
    ml_models = ["ridge", "lasso", "rf", "mlp"]
    labels    = {"ridge": "Ridge", "lasso": "Lasso", "rf": "Random Forest", "mlp": "MLP"}

    for model in ml_models:
        ret_col  = f"ret_{model}_net"
        turn_col = f"turnover_{model}"
        returns  = portfolio[ret_col]
        turnover = portfolio[turn_col] if turn_col in portfolio.columns else None
        rows.append(compute_metrics_row(labels[model], returns, spy_r, turnover))

    return pd.DataFrame(rows).set_index("Strategy")


# ── Formatting and output ─────────────────────────────────────────────────────

def format_table(df: pd.DataFrame) -> pd.DataFrame:
    fmt = df.copy()
    pct_cols = ["Total Return", "CAGR", "Ann. Vol", "Max Drawdown",
                "Jensen Alpha", "Avg Turnover"]
    for col in pct_cols:
        if col in fmt.columns:
            fmt[col] = fmt[col].map(lambda x: f"{x:.2%}" if pd.notna(x) else "—")
    for col in ["Sharpe", "Beta", "Info Ratio"]:
        if col in fmt.columns:
            fmt[col] = fmt[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "—")
    return fmt


def print_table(df: pd.DataFrame) -> None:
    print("\n" + "=" * 95)
    print("  PERFORMANCE METRICS SUMMARY")
    print("=" * 95)
    print(df.to_string())
    print("=" * 95 + "\n")


def spy_sanity_check(spy_sharpe: float) -> None:
    ok = 0.3 <= spy_sharpe <= 1.2
    print(f"\nSPY Sharpe sanity check: {spy_sharpe:.4f}  "
          f"{'✓ OK' if ok else '⚠ UNEXPECTED — check date alignment'}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    portfolio, spy, ew = load_all()
    portfolio, spy_r, ew_r = align_series(portfolio, spy, ew)

    metrics = build_metrics_table(portfolio, spy_r, ew_r)

    # Sanity check
    spy_sharpe = float(metrics.loc["SPY B&H", "Sharpe"])
    spy_sanity_check(spy_sharpe)

    # Save raw metrics
    metrics.to_csv(OUTPUT_CSV)
    print(f"Saved → {OUTPUT_CSV}")

    # Print formatted table
    print_table(format_table(metrics))


if __name__ == "__main__":
    main()
