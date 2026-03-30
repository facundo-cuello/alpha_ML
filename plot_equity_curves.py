"""
plot_equity_curves.py
---------------------
Generates equity curve chart for all strategies (ML models + benchmarks).
All curves start at 1.0 on the first common date (2010-01-31).

Input:  portfolio_returns.parquet, baseline_spy.parquet, baseline_ew.parquet
Output: equity_curves.png
"""

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

matplotlib.use("Agg")

# ── Config ────────────────────────────────────────────────────────────────────
IN_PORTFOLIO = "portfolio_returns.parquet"
IN_SPY       = "baseline_spy.parquet"
IN_EW        = "baseline_ew.parquet"
OUT_PNG      = "equity_curves.png"
# ─────────────────────────────────────────────────────────────────────────────

# Strategy display config: (column, label, color, linewidth, linestyle)
STRATEGIES = [
    ("ret_ridge_net",  "Ridge (neto)",         "#1565C0", 2.2, "-"),
    ("ret_rf_net",     "Random Forest (neto)",  "#2E7D32", 1.8, "-"),
    ("ret_mlp_net",    "MLP (neto)",            "#6A1B9A", 1.8, "-"),
    ("ret_lasso_net",  "Lasso (neto)",          "#E65100", 1.8, "--"),
]
BENCHMARKS = [
    ("spy",  "SPY B&H",      "#000000", 1.5, "-"),
    ("ew",   "EW Universo",  "#546E7A", 1.5, ":"),
]


def pick_font() -> str:
    available = {f.name for f in fm.fontManager.ttflist}
    return "Calibri" if "Calibri" in available else "DejaVu Sans"


def load_and_align():
    portfolio = pd.read_parquet(IN_PORTFOLIO)
    portfolio.index = pd.to_datetime(portfolio.index)

    spy = pd.read_parquet(IN_SPY)
    spy.index = pd.to_datetime(spy.index)

    ew = pd.read_parquet(IN_EW)
    ew.index = pd.to_datetime(ew.index)

    # Restrict to ML portfolio window
    start = portfolio.index.min()
    end   = portfolio.index.max()

    spy_r = spy["returns"].loc[start:end]
    ew_r  = ew["returns"].loc[start:end]

    return portfolio, spy_r, ew_r


def equity_curve(returns: pd.Series) -> pd.Series:
    return (1 + returns).cumprod()


def format_pct(x, _):
    """Y-axis formatter: show as multiplier (e.g. 2x, 5x)."""
    return f"{x:.0f}x"


def plot(portfolio, spy_r, ew_r, font: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))

    # Plot ML strategies
    for col, label, color, lw, ls in STRATEGIES:
        if col in portfolio.columns:
            curve = equity_curve(portfolio[col])
            ax.plot(curve.index, curve.values,
                    label=label, color=color, linewidth=lw, linestyle=ls, alpha=0.9)

    # Plot benchmarks
    spy_curve = equity_curve(spy_r)
    ew_curve  = equity_curve(ew_r)
    ax.plot(spy_curve.index, spy_curve.values,
            label="SPY B&H", color="#000000", linewidth=1.5, linestyle="-", alpha=0.7)
    ax.plot(ew_curve.index,  ew_curve.values,
            label="EW Universo", color="#546E7A", linewidth=1.5, linestyle=":", alpha=0.7)

    # Shade major crisis/event periods for context
    events = [
        ("2020-02-01", "2020-04-30", "#FFCCBC", "COVID-19"),
        ("2022-01-01", "2022-12-31", "#E3F2FD", "Suba de tasas"),
    ]
    for start, end, color, label in events:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end),
                   alpha=0.25, color=color, label=label)

    # Reference line at y=1
    ax.axhline(1, color="#BDBDBD", linewidth=0.8, linestyle="--")

    # Formatting
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(format_pct))
    ax.set_ylabel("Valor de $1 invertido (escala log)", fontsize=11, fontfamily=font)
    ax.set_xlabel("", fontsize=10)
    ax.set_title(
        "Curvas de Equity — Estrategias ML vs. Benchmarks (2010–2026)\n"
        "Retornos netos de costos de transacción  |  Rf = 0%",
        fontsize=13, fontweight="bold", fontfamily=font, pad=12
    )

    # Legend — two columns to save vertical space
    legend = ax.legend(
        fontsize=9.5, loc="upper left", ncol=2,
        framealpha=0.92, edgecolor="#CCCCCC",
        prop={"family": font, "size": 9.5},
    )

    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.grid(axis="x", linestyle=":", alpha=0.2)

    # Footer note
    fig.text(
        0.01, 0.01,
        "Fuente: elaboración propia en base a Yahoo Finance. "
        "Costos: 20 bps round-trip. Cartera top-10 equal-weight rebalanceada mensualmente.",
        fontsize=8, color="#616161", fontfamily=font,
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(OUT_PNG, dpi=180, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close()
    print(f"Saved → {OUT_PNG}")


def print_summary(portfolio, spy_r, ew_r) -> None:
    print("\nFinal equity values (starting from $1 in Jan 2010):")
    for col, label, *_ in STRATEGIES:
        if col in portfolio.columns:
            val = equity_curve(portfolio[col]).iloc[-1]
            print(f"  {label:<25}: ${val:.2f}")
    print(f"  {'SPY B&H':<25}: ${equity_curve(spy_r).iloc[-1]:.2f}")
    print(f"  {'EW Universo':<25}: ${equity_curve(ew_r).iloc[-1]:.2f}")


def main():
    font = pick_font()
    print(f"Font: {font}")

    portfolio, spy_r, ew_r = load_and_align()
    plot(portfolio, spy_r, ew_r, font)
    print_summary(portfolio, spy_r, ew_r)


if __name__ == "__main__":
    main()
