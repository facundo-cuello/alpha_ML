"""
run_models.py
-------------
Trains Ridge, Lasso, Random Forest, and MLP on each walk-forward split
and collects out-of-sample predictions.

All hyperparameters are fixed (no grid search).
Scaler is fit only on training data — never on test.

Input:  dataset.parquet, splits.json
Output: predictions.parquet
"""

import json
import time
import logging
import pandas as pd
import numpy as np
from sklearn.linear_model    import Ridge, Lasso
from sklearn.ensemble        import RandomForestRegressor
from sklearn.neural_network  import MLPRegressor
from sklearn.preprocessing   import StandardScaler

# ── Config ────────────────────────────────────────────────────────────────────
IN_DATASET   = "dataset.parquet"
IN_SPLITS    = "splits.json"
OUTPUT       = "predictions.parquet"
LOG_EVERY    = 10       # print progress every N splits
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

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# ── Model definitions (fixed hyperparameters) ─────────────────────────────────

def make_models() -> dict:
    return {
        "ridge": Ridge(alpha=1.0),
        "lasso": Lasso(alpha=0.01, max_iter=5000),
        "rf"   : RandomForestRegressor(
                     n_estimators=100,
                     max_depth=5,
                     random_state=42,
                     n_jobs=-1,
                 ),
        "mlp"  : MLPRegressor(
                     hidden_layer_sizes=(32,),
                     activation="relu",
                     max_iter=500,
                     random_state=42,
                     early_stopping=True,
                     validation_fraction=0.1,
                     n_iter_no_change=10,
                 ),
    }


# ── Data helpers ──────────────────────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    ds = pd.read_parquet(path)
    ds.index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp(d), t) for d, t in ds.index],
        names=["Date", "Ticker"],
    )
    log.info(f"Dataset loaded: {ds.shape[0]:,} rows, {len(FEATURE_COLS)} features")
    return ds


def get_split_data(dataset: pd.DataFrame, split: dict):
    """Extract train and test slices for a single split."""
    train_end  = pd.Timestamp(split["train_end"])
    test_month = pd.Timestamp(split["test_month"])

    dates = dataset.index.get_level_values("Date")

    train = dataset.loc[dates <= train_end]
    test  = dataset.loc[dates == test_month]

    X_train = train[FEATURE_COLS].values
    y_train = train[TARGET_COL].values
    X_test  = test[FEATURE_COLS].values
    y_test  = test[TARGET_COL].values
    tickers = test.index.get_level_values("Ticker").tolist()

    return X_train, y_train, X_test, y_test, tickers


# ── Single-split runner ───────────────────────────────────────────────────────

def run_split(dataset: pd.DataFrame, split: dict) -> list[dict] | None:
    """
    For one walk-forward window:
      1. Extract train/test
      2. Scale features (fit on train only)
      3. Train all models
      4. Predict on test
      5. Return list of row dicts
    Returns None if split has no usable data.
    """
    X_train, y_train, X_test, y_test, tickers = get_split_data(dataset, split)

    if len(X_train) == 0 or len(X_test) == 0:
        log.warning(f"Split {split['split_index']}: empty train or test — skipped")
        return None

    # Scale: fit on train, apply to both
    scaler   = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models   = make_models()
    preds    = {}

    for name, model in models.items():
        try:
            model.fit(X_train_s, y_train)
            preds[name] = model.predict(X_test_s)
        except Exception as exc:
            log.warning(f"Split {split['split_index']} | {name}: failed — {exc}")
            preds[name] = np.full(len(X_test), np.nan)

    test_month = pd.Timestamp(split["test_month"])
    rows = []
    for i, ticker in enumerate(tickers):
        rows.append({
            "date"         : test_month,
            "ticker"       : ticker,
            "pred_ridge"   : preds["ridge"][i],
            "pred_lasso"   : preds["lasso"][i],
            "pred_rf"      : preds["rf"][i],
            "pred_mlp"     : preds["mlp"][i],
            "actual_return": y_test[i],
        })
    return rows


# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    dataset = load_dataset(IN_DATASET)

    with open(IN_SPLITS) as f:
        splits = json.load(f)

    log.info(f"Starting walk-forward: {len(splits)} splits")
    t0       = time.time()
    all_rows = []

    for split in splits:
        idx = split["split_index"]

        rows = run_split(dataset, split)
        if rows:
            all_rows.extend(rows)

        # Progress log every LOG_EVERY splits
        if (idx + 1) % LOG_EVERY == 0 or idx == len(splits) - 1:
            elapsed  = time.time() - t0
            done     = idx + 1
            remaining = len(splits) - done
            eta      = (elapsed / done) * remaining if done > 0 else 0
            log.info(
                f"[{done:>3}/{len(splits)}] "
                f"test={split['test_month']}  "
                f"elapsed={elapsed/60:.1f}m  "
                f"ETA={eta/60:.1f}m"
            )

    # Assemble results
    predictions = pd.DataFrame(all_rows)
    predictions["date"] = pd.to_datetime(predictions["date"])
    predictions = predictions.sort_values(["date", "ticker"]).reset_index(drop=True)

    predictions.to_parquet(OUTPUT, index=False)

    total_time = time.time() - t0
    log.info(f"Done — total time: {total_time/60:.1f} minutes")

    # Summary
    print("\n" + "=" * 60)
    print("  PREDICTIONS SUMMARY")
    print("=" * 60)
    print(f"  Rows saved         : {len(predictions):,}")
    print(f"  Unique months      : {predictions['date'].nunique()}")
    print(f"  Unique tickers     : {predictions['ticker'].nunique()}")
    print(f"  Date range         : {predictions['date'].min().date()} → {predictions['date'].max().date()}")
    print(f"  Total time         : {total_time/60:.1f} minutes")
    print(f"\n  NaN predictions per model:")
    for col in ["pred_ridge", "pred_lasso", "pred_rf", "pred_mlp"]:
        n_nan = predictions[col].isna().sum()
        print(f"    {col:<14} {n_nan:>5} NaNs")
    print(f"\n  Prediction stats (all models, all months):")
    print(predictions[["pred_ridge","pred_lasso","pred_rf","pred_mlp","actual_return"]]
          .describe().round(4).to_string())
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
