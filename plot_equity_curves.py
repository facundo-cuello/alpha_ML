"""
plot_equity_curves.py — BCR format compliant
Title: Franklin Gothic Demi Cond | Labels: Calibri 16 | Legend: Calibri 16 Bold
Ticks: Calibri 14 | Source: Calibri 10 Italic
"""

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker

matplotlib.use("Agg")

IN_PORTFOLIO = "portfolio_returns.parquet"
IN_SPY       = "baseline_spy.parquet"
IN_EW        = "baseline_ew.parquet"
OUT_PNG      = "equity_curves.png"

STRATEGIES = [
    ("ret_ridge_net", "Ridge (neto)",         "#1565C0", 2.2, "-"),
    ("ret_rf_net",    "Random Forest (neto)",  "#2E7D32", 1.8, "-"),
    ("ret_mlp_net",   "MLP (neto)",            "#6A1B9A", 1.8, "-"),
    ("ret_lasso_net", "Lasso (neto)",          "#E65100", 1.8, "--"),
]


def pick_font(candidates: list[str]) -> str:
    available = {f.name for f in fm.fontManager.ttflist}
    for c in candidates:
        if c in available:
            return c
    return "DejaVu Sans"


def equity_curve(returns: pd.Series) -> pd.Series:
    return (1 + returns).cumprod()


def fmt_mult(x, _):
    return f"{x:.0f}x"


def main():
    title_font = pick_font(["Franklin Gothic Demi Cond", "Franklin Gothic Medium Cond",
                             "Arial Narrow", "Impact", "Calibri"])
    body_font  = pick_font(["Calibri", "Arial", "DejaVu Sans"])
    print(f"Title font: {title_font} | Body font: {body_font}")

    portfolio = pd.read_parquet(IN_PORTFOLIO)
    portfolio.index = pd.to_datetime(portfolio.index)
    spy = pd.read_parquet(IN_SPY)
    spy.index = pd.to_datetime(spy.index)
    ew  = pd.read_parquet(IN_EW)
    ew.index  = pd.to_datetime(ew.index)

    start, end = portfolio.index.min(), portfolio.index.max()
    spy_r = spy["returns"].loc[start:end]
    ew_r  = ew["returns"].loc[start:end]

    fig, ax = plt.subplots(figsize=(12, 6.5))

    for col, label, color, lw, ls in STRATEGIES:
        if col in portfolio.columns:
            ax.plot(equity_curve(portfolio[col]).index,
                    equity_curve(portfolio[col]).values,
                    label=label, color=color, linewidth=lw, linestyle=ls, alpha=0.9)

    ax.plot(equity_curve(spy_r).index, equity_curve(spy_r).values,
            label="SPY B&H", color="#000000", linewidth=1.5, alpha=0.75)
    ax.plot(equity_curve(ew_r).index,  equity_curve(ew_r).values,
            label="EW Universo", color="#546E7A", linewidth=1.5, linestyle=":", alpha=0.75)

    ax.axvspan(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30"),
               alpha=0.18, color="#FFCCBC", label="COVID-19")
    ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"),
               alpha=0.12, color="#E3F2FD", label="Suba de tasas")
    ax.axhline(1, color="#BDBDBD", linewidth=0.8, linestyle="--")

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fmt_mult))

    # BCR FORMAT REQUIREMENTS
    # Title: Franklin Gothic Demi Cond, size 14
    ax.set_title("Curvas de Equity — Estrategias ML vs. Benchmarks (2010–2026)",
                 fontsize=14, fontweight="bold", fontfamily=title_font,
                 pad=14, loc="left")

    # Axis labels: Calibri 16
    ax.set_ylabel("Valor de $1 invertido (escala logarítmica)",
                  fontsize=16, fontfamily=body_font)
    ax.set_xlabel("Período", fontsize=16, fontfamily=body_font)

    # Tick labels: Calibri 14
    ax.tick_params(axis="both", labelsize=14)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontfamily(body_font)

    # Legend: Calibri 16 Bold
    ax.legend(fontsize=14, loc="upper left", ncol=2,
              framealpha=0.92, edgecolor="#CCCCCC",
              prop={"family": body_font, "size": 14, "weight": "bold"})

    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.grid(axis="x", linestyle=":", alpha=0.2)

    # Source note: Calibri 10 Italic
    fig.text(0.01, 0.01,
             "Fuente: elaboración propia en base a Yahoo Finance. "
             "Costos: 20 bps round-trip. Cartera top-10 equal-weight rebalanceada mensualmente.",
             fontsize=10, style="italic", color="#616161", fontfamily=body_font)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(OUT_PNG, dpi=180, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close()
    print(f"Saved -> {OUT_PNG}")

    print("\nFinal equity values:")
    for col, label, *_ in STRATEGIES:
        if col in portfolio.columns:
            print(f"  {label:<25}: ${equity_curve(portfolio[col]).iloc[-1]:.2f}")
    print(f"  {'SPY B&H':<25}: ${equity_curve(spy_r).iloc[-1]:.2f}")
    print(f"  {'EW Universo':<25}: ${equity_curve(ew_r).iloc[-1]:.2f}")


if __name__ == "__main__":
    main()