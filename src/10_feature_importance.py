"""
feature_importance.py
---------------------
Extracts feature importances from Ridge, Lasso, and Random Forest
using the last walk-forward window as a proxy for the full walk-forward average.

Ridge/Lasso: absolute value of coefficients (after scaling)
RF:          mean decrease in impurity (.feature_importances_)

Input:  dataset.parquet, splits.json
Output: feature_importance.csv, feature_importance.png
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for file output

from sklearn.linear_model   import Ridge, Lasso
from sklearn.ensemble       import RandomForestRegressor
from sklearn.preprocessing  import StandardScaler

# ── Config ────────────────────────────────────────────────────────────────────
IN_DATASET   = "dataset.parquet"
IN_SPLITS    = "splits.json"
OUT_CSV      = "feature_importance.csv"
OUT_PNG      = "feature_importance.png"
FEATURE_COLS = [
    "momentum_1m",
    "momentum_3m",
    "momentum_12m",
    "volatility_1m",
    "volatility_3m",
    "return_vol_ratio_3m",
]
TARGET_COL   = "target"
# ─────────────────────────────────────────────────────────────────────────────


def load_last_split(dataset_path: str, splits_path: str):
    """Load dataset and extract train/test data for the last walk-forward window."""
    dataset = pd.read_parquet(dataset_path)
    dataset.index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp(d), t) for d, t in dataset.index],
        names=["Date", "Ticker"],
    )

    with open(splits_path) as f:
        splits = json.load(f)

    last_split = splits[-1]
    print(f"Using last split:")
    print(f"  Train: {last_split['train_start']} → {last_split['train_end']}  ({last_split['train_months']} months)")
    print(f"  Test : {last_split['test_month']}")

    train_end  = pd.Timestamp(last_split["train_end"])
    dates      = dataset.index.get_level_values("Date")
    train      = dataset.loc[dates <= train_end]

    X_train = train[FEATURE_COLS].values
    y_train = train[TARGET_COL].values

    scaler    = StandardScaler()
    X_scaled  = scaler.fit_transform(X_train)

    print(f"  Train obs: {len(X_train):,}")
    return X_scaled, y_train


def train_models(X: np.ndarray, y: np.ndarray) -> dict:
    models = {
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01, max_iter=5000),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=5, random_state=42, n_jobs=-1
        ),
    }
    print("\nTraining models on last window...")
    for name, model in models.items():
        model.fit(X, y)
        print(f"  {name}: done")
    return models


def extract_importances(models: dict) -> pd.DataFrame:
    """
    Ridge/Lasso: absolute coefficients (on scaled features = comparable units).
    RF: mean decrease in impurity, already normalized to sum to 1.
    """
    ridge_imp = np.abs(models["Ridge"].coef_)
    lasso_imp = np.abs(models["Lasso"].coef_)
    rf_imp    = models["Random Forest"].feature_importances_

    # Normalize Ridge and Lasso to [0,1] for visual comparability with RF
    ridge_imp = ridge_imp / ridge_imp.sum()
    lasso_imp = lasso_imp / lasso_imp.sum() if lasso_imp.sum() > 0 else lasso_imp

    df = pd.DataFrame({
        "feature"       : FEATURE_COLS,
        "importance_ridge": ridge_imp,
        "importance_lasso": lasso_imp,
        "importance_rf"   : rf_imp,
    }).set_index("feature")

    return df


def plot_importances(df: pd.DataFrame, output_path: str) -> None:
    """Horizontal barplot comparing importances across models."""
    n_features = len(df)
    y_pos      = np.arange(n_features)
    height     = 0.25
    colors     = {"Ridge": "#2196F3", "Lasso": "#FF9800", "Random Forest": "#4CAF50"}

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(y_pos + height,     df["importance_ridge"], height=height,
            label="Ridge",         color=colors["Ridge"],         alpha=0.85)
    ax.barh(y_pos,               df["importance_lasso"], height=height,
            label="Lasso",         color=colors["Lasso"],         alpha=0.85)
    ax.barh(y_pos - height,     df["importance_rf"],    height=height,
            label="Random Forest", color=colors["Random Forest"], alpha=0.85)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df.index, fontsize=11)
    ax.set_xlabel("Normalized Importance", fontsize=11)
    ax.set_title("Feature Importance by Model\n(last walk-forward window, normalized)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved → {output_path}")


def print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 65)
    print("  FEATURE IMPORTANCE (normalized, last walk-forward window)")
    print("=" * 65)
    fmt = df.copy()
    for col in fmt.columns:
        fmt[col] = fmt[col].map(lambda x: f"{x:.4f}")
    print(fmt.to_string())
    print("=" * 65)

    # Print top feature per model
    print("\n  Top feature per model:")
    for col, label in [("importance_ridge","Ridge"),
                       ("importance_lasso","Lasso"),
                       ("importance_rf","RF")]:
        top = df[col].idxmax()
        print(f"    {label:<15}: {top}  ({df.loc[top, col]:.4f})")


def main():
    X_train, y_train = load_last_split(IN_DATASET, IN_SPLITS)
    models           = train_models(X_train, y_train)
    importance_df    = extract_importances(models)

    importance_df.to_csv(OUT_CSV)
    print(f"Saved → {OUT_CSV}")

    plot_importances(importance_df, OUT_PNG)
    print_summary(importance_df)


if __name__ == "__main__":
    main()
