"""
build_splits.py
---------------
Generates walk-forward expanding-window splits for temporal validation.
No models are trained here — only the split structure is defined and saved.

Design:
  - Minimum initial training window: 36 months
  - Each step: train on all data up to month t, test on month t+1
  - Window expands by one month per step (no purge gap needed for monthly data)

Input:  dataset.parquet
Output: splits.json
"""

import json
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
IN_DATASET      = "dataset.parquet"
OUTPUT          = "splits.json"
MIN_TRAIN_MONTHS = 36
# ─────────────────────────────────────────────────────────────────────────────


def load_dates(path: str) -> pd.DatetimeIndex:
    dataset = pd.read_parquet(path)
    dates = (
        dataset.index
        .get_level_values("Date")
        .unique()
        .sort_values()
    )
    print(f"Dataset loaded  : {len(dataset):,} rows")
    print(f"Unique months   : {len(dates)}")
    print(f"Date range      : {dates[0].date()} → {dates[-1].date()}")
    return dates


def generate_splits(dates: pd.DatetimeIndex,
                    min_train_months: int) -> list[dict]:
    """
    For each test month from index min_train_months onward:
      train = dates[0] .. dates[i-1]
      test  = dates[i]
    Returns a list of dicts with string-formatted dates for JSON serialization.
    """
    splits = []

    for i in range(min_train_months, len(dates)):
        train_start = dates[0]
        train_end   = dates[i - 1]
        test_month  = dates[i]

        splits.append({
            "split_index" : len(splits),
            "train_start" : train_start.strftime("%Y-%m-%d"),
            "train_end"   : train_end.strftime("%Y-%m-%d"),
            "test_month"  : test_month.strftime("%Y-%m-%d"),
            "train_months": i,          # number of months in training window
        })

    return splits


def verify_no_overlap(splits: list[dict], dates: pd.DatetimeIndex) -> None:
    """
    Assert that for every split, test_month > train_end.
    Also check that train windows are strictly expanding.
    """
    errors = []
    prev_train_months = 0

    for s in splits:
        train_end  = pd.Timestamp(s["train_end"])
        test_month = pd.Timestamp(s["test_month"])

        if test_month <= train_end:
            errors.append(f"Split {s['split_index']}: test {test_month.date()} <= train_end {train_end.date()}")

        if s["train_months"] <= prev_train_months and s["split_index"] > 0:
            errors.append(f"Split {s['split_index']}: window not expanding")

        prev_train_months = s["train_months"]

    if errors:
        print("\n✗ OVERLAP DETECTED:")
        for e in errors:
            print(f"  {e}")
    else:
        print("\n✓ No overlap detected in any split — walk-forward is clean")


def print_summary(splits: list[dict]) -> None:
    first = splits[0]
    last  = splits[-1]

    print("\n" + "=" * 60)
    print("  WALK-FORWARD SPLITS SUMMARY")
    print("=" * 60)
    print(f"  Total splits         : {len(splits)}")
    print(f"  Min train window     : {MIN_TRAIN_MONTHS} months")
    print(f"  Max train window     : {last['train_months']} months")
    print(f"\n  First split:")
    print(f"    Train : {first['train_start']} → {first['train_end']}  ({first['train_months']} months)")
    print(f"    Test  : {first['test_month']}")
    print(f"\n  Last split:")
    print(f"    Train : {last['train_start']} → {last['train_end']}  ({last['train_months']} months)")
    print(f"    Test  : {last['test_month']}")
    print("=" * 60 + "\n")


def main():
    dates  = load_dates(IN_DATASET)
    splits = generate_splits(dates, MIN_TRAIN_MONTHS)

    # Verify integrity
    verify_no_overlap(splits, dates)

    # Save as JSON (human-readable and easy to inspect)
    with open(OUTPUT, "w") as f:
        json.dump(splits, f, indent=2)
    print(f"Saved → {OUTPUT}  ({len(splits)} splits)")

    print_summary(splits)

    # Spot-check: print 3 sample splits
    print("  Sample splits (first, middle, last):")
    for s in [splits[0], splits[len(splits) // 2], splits[-1]]:
        print(f"    [{s['split_index']:>3}] train {s['train_start']} → {s['train_end']} "
              f"({s['train_months']}m) | test {s['test_month']}")
    print()


if __name__ == "__main__":
    main()
