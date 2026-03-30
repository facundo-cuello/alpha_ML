"""
feature_importance.py — BCR format compliant
Title: Franklin Gothic Demi Cond | Labels: Calibri 16 | Legend: Calibri 16 Bold
Ticks: Calibri 14 | Source: Calibri 10 Italic
"""

import json
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

matplotlib.use("Agg")

from sklearn.linear_model   import Ridge, Lasso
from sklearn.ensemble       import RandomForestRegressor
from sklearn.preprocessing  import StandardScaler

IN_DATASET   = "dataset.parquet"
IN_SPLITS    = "splits.json"
OUT_CSV      = "feature_importance.csv"
OUT_PNG      = "feature_importance.png"

FEATURE_COLS = [
    "momentum_1m", "momentum_3m", "momentum_12m",
    "volatility_1m", "volatility_3m", "return_vol_ratio_3m",
]
TARGET_COL = "target"


def pick_font(candidates: list[str]) -> str:
    available = {f.name for f in fm.fontManager.ttflist}
    for c in candidates:
        if c in available:
            return c
    return "DejaVu Sans"


def load_last_split(dataset_path: str, splits_path: str):
    dataset = pd.read_parquet(dataset_path)
    dataset.index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp(d), t) for d, t in dataset.index], names=["Date", "Ticker"])

    with open(splits_path) as f:
        splits = json.load(f)

    last = splits[-1]
    print(f"Last split: train {last['train_start']} → {last['train_end']} | test {last['test_month']}")

    train_end = pd.Timestamp(last["train_end"])
    dates     = dataset.index.get_level_values("Date")
    train     = dataset.loc[dates <= train_end]

    X = train[FEATURE_COLS].values
    y = train[TARGET_COL].values

    scaler = StandardScaler()
    return scaler.fit_transform(X), y


def train_models(X, y):
    models = {
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01, max_iter=5000),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=5,
                                               random_state=42, n_jobs=-1),
    }
    for name, m in models.items():
        m.fit(X, y)
        print(f"  {name}: done")
    return models


def extract_importances(models):
    ridge_imp = np.abs(models["Ridge"].coef_)
    lasso_imp = np.abs(models["Lasso"].coef_)
    rf_imp    = models["Random Forest"].feature_importances_

    ridge_imp = ridge_imp / ridge_imp.sum() if ridge_imp.sum() > 0 else ridge_imp
    lasso_imp = lasso_imp / lasso_imp.sum() if lasso_imp.sum() > 0 else lasso_imp

    return pd.DataFrame({
        "feature"         : FEATURE_COLS,
        "importance_ridge": ridge_imp,
        "importance_lasso": lasso_imp,
        "importance_rf"   : rf_imp,
    }).set_index("feature")


def plot_importances(df: pd.DataFrame, title_font: str, body_font: str) -> None:
    n  = len(df)
    yp = np.arange(n)
    h  = 0.25
    colors = {"Ridge": "#2196F3", "Lasso": "#FF9800", "Random Forest": "#4CAF50"}

    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.barh(yp + h,  df["importance_ridge"], height=h,
            label="Ridge",         color=colors["Ridge"],         alpha=0.85)
    ax.barh(yp,      df["importance_lasso"], height=h,
            label="Lasso",         color=colors["Lasso"],         alpha=0.85)
    ax.barh(yp - h,  df["importance_rf"],    height=h,
            label="Random Forest", color=colors["Random Forest"], alpha=0.85)

    # BCR FORMAT REQUIREMENTS
    # Title: Franklin Gothic Demi Cond, size 14
    ax.set_title("Importancia de Features por Modelo\n(última ventana walk-forward, normalizada)",
                 fontsize=14, fontweight="bold", fontfamily=title_font,
                 pad=12, loc="left")

    # Axis labels: Calibri 16
    ax.set_xlabel("Importancia Normalizada", fontsize=16, fontfamily=body_font)
    ax.set_ylabel("Feature", fontsize=16, fontfamily=body_font)

    # Tick labels: Calibri 14
    ax.set_yticks(yp)
    ax.set_yticklabels(df.index, fontsize=14, fontfamily=body_font)
    ax.tick_params(axis="x", labelsize=14)
    for lbl in ax.get_xticklabels():
        lbl.set_fontfamily(body_font)

    # Legend: Calibri 16 Bold
    ax.legend(fontsize=14, loc="lower right",
              prop={"family": body_font, "size": 14, "weight": "bold"})

    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    # Source note: Calibri 10 Italic
    fig.text(0.01, 0.01,
             "Fuente: elaboración propia. Importancia calculada en última ventana walk-forward (229 meses de entrenamiento).",
             fontsize=10, style="italic", color="#616161", fontfamily=body_font)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(OUT_PNG, dpi=180, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close()
    print(f"Saved -> {OUT_PNG}")


def main():
    title_font = pick_font(["Franklin Gothic Demi Cond", "Franklin Gothic Medium Cond",
                             "Arial Narrow", "Impact", "Calibri"])
    body_font  = pick_font(["Calibri", "Arial", "DejaVu Sans"])
    print(f"Title font: {title_font} | Body font: {body_font}")

    X, y     = load_last_split(IN_DATASET, IN_SPLITS)
    print("Training models...")
    models   = train_models(X, y)
    imp_df   = extract_importances(models)

    imp_df.to_csv(OUT_CSV)
    print(f"Saved -> {OUT_CSV}")

    plot_importances(imp_df, title_font, body_font)

    print("\nTop feature per model:")
    for col, label in [("importance_ridge","Ridge"),("importance_lasso","Lasso"),("importance_rf","RF")]:
        top = imp_df[col].idxmax()
        print(f"  {label:<15}: {top} ({imp_df.loc[top, col]:.4f})")


if __name__ == "__main__":
    main()