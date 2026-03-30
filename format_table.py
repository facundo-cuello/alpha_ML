"""
format_table.py
---------------
Formats the metrics summary table for inclusion in the final paper.
Produces a clean CSV and a publication-ready PNG table image.

Input:  metrics_summary.csv
Output: metrics_summary_formatted.csv, metrics_table.png
"""

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

matplotlib.use("Agg")

# ── Config ────────────────────────────────────────────────────────────────────
IN_CSV       = "metrics_summary.csv"
OUT_CSV      = "metrics_summary_formatted.csv"
OUT_PNG      = "metrics_table.png"

# Column mapping: raw metric name → display name
COL_MAP = {
    "CAGR"        : "CAGR (%)",
    "Ann. Vol"    : "Vol. Anual (%)",
    "Sharpe"      : "Sharpe",
    "Max Drawdown": "Max DD (%)",
    "Jensen Alpha": "Alpha (%)",
    "Info Ratio"  : "IR",
    "Avg Turnover": "Rotación (%)",
}

# Row display names
ROW_NAMES = {
    "SPY B&H"      : "SPY (B&H)",
    "EW Universe"  : "EW Universo",
    "Ridge"        : "Ridge",
    "Lasso"        : "Lasso",
    "Random Forest": "Random Forest",
    "MLP"          : "MLP",
}

# Columns where LOWER is better (for bold highlighting)
LOWER_IS_BETTER = {"Vol. Anual (%)", "Max DD (%)", "Rotación (%)"}
# ─────────────────────────────────────────────────────────────────────────────


def load_and_select(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path, index_col=0)

    # Keep only the columns we need, in display order
    cols_needed = list(COL_MAP.keys())
    df = raw[[c for c in cols_needed if c in raw.columns]].copy()
    df = df.rename(columns=COL_MAP)
    df = df.rename(index=ROW_NAMES)

    # Ensure row order
    order = list(ROW_NAMES.values())
    df = df.loc[[r for r in order if r in df.index]]
    return df


def clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """
    All values arrive as floats in decimal form (e.g. 0.139 = 13.9%).
    Multiply percentage columns by 100 for display.
    """
    pct_display_cols = {"CAGR (%)", "Vol. Anual (%)", "Max DD (%)",
                        "Alpha (%)", "Rotación (%)"}
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        numeric = pd.to_numeric(df[col], errors="coerce")
        out[col] = numeric * 100 if col in pct_display_cols else numeric
    return out


def format_for_csv(df_num: pd.DataFrame) -> pd.DataFrame:
    """Format numeric values for the clean CSV."""
    fmt = pd.DataFrame(index=df_num.index)
    for col in df_num.columns:
        if col in {"Sharpe", "IR"}:
            fmt[col] = df_num[col].map(lambda x: f"{x:.2f}" if pd.notna(x) else "—")
        else:
            fmt[col] = df_num[col].map(lambda x: f"{x:.1f}" if pd.notna(x) else "—")
    return fmt


def find_best(df_num: pd.DataFrame) -> dict[str, str]:
    """Return {col: best_row_name} for bold highlighting."""
    best = {}
    for col in df_num.columns:
        series = df_num[col].dropna()
        if series.empty:
            continue
        if col in LOWER_IS_BETTER:
            best[col] = series.idxmin()
        else:
            best[col] = series.idxmax()
    return best


def pick_font() -> str:
    """Use Calibri if available, fall back to DejaVu Sans."""
    available = {f.name for f in fm.fontManager.ttflist}
    return "Calibri" if "Calibri" in available else "DejaVu Sans"


def render_png(df_fmt: pd.DataFrame, best: dict, font_name: str, output: str) -> None:
    n_rows, n_cols = df_fmt.shape
    col_widths = [1.8] + [1.25] * n_cols   # first col wider for strategy name

    fig_w = sum(col_widths) + 0.3
    fig_h = 0.42 * (n_rows + 2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    # Build cell text and colors
    header      = ["Estrategia"] + list(df_fmt.columns)
    cell_text   = []
    cell_colors = []

    HEADER_BG   = "#1F4E79"
    HEADER_FG   = "white"
    ROW_ALT     = "#EBF3FB"
    ROW_PLAIN   = "white"
    BEST_BG     = "#D6E4F0"

    for i, (row_name, row) in enumerate(df_fmt.iterrows()):
        row_bg   = ROW_ALT if i % 2 == 1 else ROW_PLAIN
        text_row = [row_name]
        color_row = [row_bg]
        for col in df_fmt.columns:
            val = row[col]
            is_best = best.get(col) == row_name
            text_row.append(val)
            color_row.append(BEST_BG if is_best else row_bg)
        cell_text.append(text_row)
        cell_colors.append(color_row)

    table = ax.table(
        cellText   = cell_text,
        colLabels  = header,
        cellLoc    = "center",
        loc        = "center",
        cellColours= cell_colors,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    # Style header row
    for j in range(len(header)):
        cell = table[0, j]
        cell.set_facecolor(HEADER_BG)
        cell.set_text_props(color=HEADER_FG, fontweight="bold",
                            fontfamily=font_name, fontsize=10)
        cell.set_edgecolor("#1F4E79")

    # Style data rows — bold the best cell text
    for i, (row_name, _) in enumerate(df_fmt.iterrows()):
        # Strategy name column (col 0)
        cell = table[i + 1, 0]
        cell.set_text_props(fontweight="bold", fontfamily=font_name, fontsize=10)
        cell.set_edgecolor("#BDD7EE")

        for j, col in enumerate(df_fmt.columns):
            cell = table[i + 1, j + 1]
            is_best = best.get(col) == row_name
            cell.set_text_props(
                fontweight="bold" if is_best else "normal",
                fontfamily=font_name,
                fontsize=10,
            )
            cell.set_edgecolor("#BDD7EE")

    # Set column widths
    for j, w in enumerate(col_widths):
        for i in range(n_rows + 1):
            table[i, j].set_width(w / sum(col_widths))

    # Row height
    for i in range(n_rows + 1):
        for j in range(n_cols + 1):
            table[i, j].set_height(0.13)

    # Footer note
    fig.text(
        0.01, 0.01,
        "Nota: valores en negrita indican el mejor resultado por columna. "
        "Retornos netos de costos para modelos ML. Rf = 0%.",
        fontsize=7.5, color="#555555", fontfamily=font_name,
    )

    plt.tight_layout(pad=0.3)
    plt.savefig(output, dpi=180, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close()
    print(f"Saved → {output}")


def main():
    font_name = pick_font()
    print(f"Font: {font_name}")

    raw_df  = load_and_select(IN_CSV)
    num_df  = clean_numeric(raw_df)
    fmt_df  = format_for_csv(num_df)
    best    = find_best(num_df)

    # Save clean CSV
    fmt_df.to_csv(OUT_CSV)
    print(f"Saved → {OUT_CSV}")

    # Print to console
    print("\n" + "=" * 80)
    print("  TABLA DE MÉTRICAS — FORMATO FINAL")
    print("=" * 80)
    print(fmt_df.to_string())
    print("=" * 80)
    print("\n  Mejores valores por columna:")
    for col, row in best.items():
        print(f"    {col:<20}: {row}")

    # Render PNG
    render_png(fmt_df, best, font_name, OUT_PNG)


if __name__ == "__main__":
    main()