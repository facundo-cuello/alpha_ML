"""
build_portfolios.py
-------------------
Constructs top-10 equal-weight long-only portfolios from model predictions.
Applies realistic transaction costs based on monthly turnover.

Cost assumption:
  - 10 bps per side = 20 bps round-trip per traded position
  - Monthly cost = turnover_fraction * 20 bps
  - First month: full 20 bps (buy everything from cash)

Input:  predictions.parquet
Output: portfolio_returns.parquet, holdings.parquet
"""

import pandas as pd
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
IN_PREDICTIONS  = "predictions.parquet"
OUT_RETURNS     = "portfolio_returns.parquet"
OUT_HOLDINGS    = "holdings.parquet"
TOP_N           = 10
COST_BPS        = 20      # round-trip transaction cost in basis points
MODELS          = ["ridge", "lasso", "rf", "mlp"]
# ─────────────────────────────────────────────────────────────────────────────


def load_predictions(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    print(f"Predictions loaded : {len(df):,} rows")
    print(f"Date range         : {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"Unique months      : {df['date'].nunique()}")
    return df


def build_portfolio_one_model(
    predictions: pd.DataFrame,
    model: str,
    top_n: int,
    cost_bps: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    For a single model, construct monthly top-N portfolios.
    Returns:
      - monthly_returns: DataFrame with date, gross_return, net_return, turnover, cost
      - holdings: DataFrame with date, ticker, weight, pred, actual_return
    """
    pred_col = f"pred_{model}"
    dates    = sorted(predictions["date"].unique())

    monthly_rows  = []
    holding_rows  = []
    prev_holdings = set()

    cost_per_unit = cost_bps / 10_000   # convert bps to decimal

    for date in dates:
        month_df = predictions[predictions["date"] == date].copy()

        # Rank by prediction descending, select top N
        month_df = month_df.nlargest(top_n, pred_col)

        n_selected = len(month_df)
        if n_selected < top_n:
            print(f"  WARNING: {model} | {date.date()} only {n_selected} stocks available")

        current_holdings = set(month_df["ticker"].tolist())
        weight = 1.0 / n_selected

        # Gross return: equal-weight average of actual returns
        gross_return = month_df["actual_return"].mean()

        # Turnover: fraction of portfolio that changed vs previous month
        if len(prev_holdings) == 0:
            # First month: buy everything from cash = full turnover
            turnover = 1.0
        else:
            # Positions that entered or exited (symmetric)
            entered  = current_holdings - prev_holdings
            exited   = prev_holdings - current_holdings
            # Each entry costs 10 bps buy + 10 bps sell for the exit
            # turnover = fraction of portfolio traded
            turnover = len(entered) / top_n   # entered == exited in a top-N portfolio

        cost       = turnover * cost_per_unit
        net_return = gross_return - cost

        monthly_rows.append({
            "date"        : date,
            "gross_return": gross_return,
            "net_return"  : net_return,
            "turnover"    : turnover,
            "cost"        : cost,
            "n_holdings"  : n_selected,
        })

        for _, row in month_df.iterrows():
            holding_rows.append({
                "date"         : date,
                "model"        : model,
                "ticker"       : row["ticker"],
                "weight"       : weight,
                "pred"         : row[pred_col],
                "actual_return": row["actual_return"],
            })

        prev_holdings = current_holdings

    monthly_df = pd.DataFrame(monthly_rows).set_index("date")
    holdings_df = pd.DataFrame(holding_rows)
    return monthly_df, holdings_df


def build_equity_curve(returns: pd.Series) -> pd.Series:
    return (1 + returns).cumprod()


def assemble_portfolio_returns(model_results: dict) -> pd.DataFrame:
    """Combine all model return series into a single wide DataFrame."""
    frames = {}
    for model, (monthly_df, _) in model_results.items():
        frames[f"ret_{model}_gross"] = monthly_df["gross_return"]
        frames[f"ret_{model}_net"]   = monthly_df["net_return"]
        frames[f"eq_{model}_gross"]  = build_equity_curve(monthly_df["gross_return"])
        frames[f"eq_{model}_net"]    = build_equity_curve(monthly_df["net_return"])
        frames[f"turnover_{model}"]  = monthly_df["turnover"]
        frames[f"cost_{model}"]      = monthly_df["cost"]

    return pd.DataFrame(frames)


def print_summary(model_results: dict) -> None:
    print("\n" + "=" * 65)
    print("  PORTFOLIO SUMMARY — TOP-10 EQUAL-WEIGHT")
    print("=" * 65)
    print(f"  {'Model':<10} {'Avg Turnover':>14} {'Avg Cost (bps)':>16} "
          f"{'Gross Ret/m':>13} {'Net Ret/m':>11}")
    print("  " + "-" * 63)
    for model, (monthly_df, _) in model_results.items():
        avg_turnover   = monthly_df["turnover"].mean()
        avg_cost_bps   = monthly_df["cost"].mean() * 10_000
        avg_gross      = monthly_df["gross_return"].mean()
        avg_net        = monthly_df["net_return"].mean()
        print(f"  {model:<10} {avg_turnover:>13.1%} {avg_cost_bps:>15.2f} "
              f"  {avg_gross:>11.4%} {avg_net:>11.4%}")
    print("=" * 65 + "\n")


def verify_holdings(model_results: dict) -> None:
    """Check that each month has exactly TOP_N holdings per model."""
    issues = 0
    for model, (monthly_df, _) in model_results.items():
        bad = monthly_df[monthly_df["n_holdings"] != TOP_N]
        if len(bad) > 0:
            print(f"  WARNING {model}: {len(bad)} months with != {TOP_N} holdings")
            issues += 1
    if issues == 0:
        print(f"  ✓ All months have exactly {TOP_N} holdings for all models")


def main():
    predictions  = load_predictions(IN_PREDICTIONS)
    model_results = {}

    for model in MODELS:
        print(f"\nBuilding portfolio: {model}...")
        monthly_df, holdings_df = build_portfolio_one_model(
            predictions, model, TOP_N, COST_BPS
        )
        model_results[model] = (monthly_df, holdings_df)

    # Verify holdings count
    print("\nVerifying holdings counts...")
    verify_holdings(model_results)

    # Assemble and save portfolio returns
    portfolio_returns = assemble_portfolio_returns(model_results)
    portfolio_returns.index.name = "date"
    portfolio_returns.to_parquet(OUT_RETURNS)
    print(f"\nSaved → {OUT_RETURNS}  {portfolio_returns.shape}")

    # Assemble and save holdings
    all_holdings = pd.concat(
        [res[1] for res in model_results.values()],
        ignore_index=True,
    )
    all_holdings.to_parquet(OUT_HOLDINGS, index=False)
    print(f"Saved → {OUT_HOLDINGS}  {all_holdings.shape}")

    print_summary(model_results)


if __name__ == "__main__":
    main()
