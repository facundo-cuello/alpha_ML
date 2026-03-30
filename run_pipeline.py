"""
run_pipeline.py
---------------
Master script that runs the complete AlphaML project pipeline in order.
Each step depends on the outputs of the previous one.

Usage:
    python run_pipeline.py              # run all steps
    python run_pipeline.py --from 3     # resume from step 3
    python run_pipeline.py --only 5     # run only step 5

Output files produced:
    prices.parquet
    monthly_prices.parquet
    monthly_returns.parquet
    features.parquet
    dataset.parquet
    splits.json
    baseline_spy.parquet
    baseline_ew.parquet
    predictions.parquet
    portfolio_returns.parquet
    holdings.parquet
    metrics_summary.csv
    metrics_summary_formatted.csv
    metrics_table.png
    feature_importance.csv
    feature_importance.png
    equity_curves.png
"""

import sys
import time
import subprocess
import argparse
from pathlib import Path

# ── Pipeline definition ───────────────────────────────────────────────────────
# Each step: (step_number, script_name, description, expected_outputs)
STEPS = [
    (
        1,
        "download_prices.py",
        "Download S&P 500 adjusted prices from Yahoo Finance",
        ["prices.parquet"],
    ),
    (
        2,
        "build_monthly.py",
        "Clean data and build monthly prices + returns",
        ["monthly_prices.parquet", "monthly_returns.parquet"],
    ),
    (
        3,
        "build_features.py",
        "Engineer monthly features (momentum, volatility)",
        ["features.parquet"],
    ),
    (
        4,
        "build_dataset.py",
        "Assemble features + forward return target",
        ["dataset.parquet"],
    ),
    (
        5,
        "build_splits.py",
        "Generate walk-forward split structure",
        ["splits.json"],
    ),
    (
        6,
        "build_baseline.py",
        "Compute SPY buy-and-hold baseline metrics",
        ["baseline_spy.parquet"],
    ),
    (
        7,
        "build_baseline_ew.py",
        "Compute equal-weight universe baseline metrics",
        ["baseline_ew.parquet"],
    ),
    (
        8,
        "run_models.py",
        "Train Ridge, Lasso, RF, MLP on each walk-forward window",
        ["predictions.parquet"],
    ),
    (
        9,
        "build_portfolios.py",
        "Construct top-10 portfolios and apply transaction costs",
        ["portfolio_returns.parquet", "holdings.parquet"],
    ),
    (
        10,
        "evaluate_performance.py",
        "Calculate performance metrics for all strategies",
        ["metrics_summary.csv"],
    ),
    (
        11,
        "format_table.py",
        "Format metrics table for paper (CSV + PNG)",
        ["metrics_summary_formatted.csv", "metrics_table.png"],
    ),
    (
        12,
        "feature_importance.py",
        "Extract and plot feature importances",
        ["feature_importance.csv", "feature_importance.png"],
    ),
    (
        13,
        "plot_equity_curves.py",
        "Plot equity curves for all strategies",
        ["equity_curves.png"],
    ),
]

# Approximate time warnings (in minutes)
SLOW_STEPS = {
    1: "~20 min (downloads ~500 tickers)",
    8: "~18 min (194 walk-forward windows)",
}
# ─────────────────────────────────────────────────────────────────────────────


def separator(char: str = "─", width: int = 65) -> str:
    return char * width


def check_outputs(outputs: list[str]) -> list[str]:
    """Return list of missing output files."""
    return [f for f in outputs if not Path(f).exists()]


def run_step(step: tuple, python: str = sys.executable) -> bool:
    """
    Run a single pipeline step.
    Returns True on success, False on failure.
    """
    num, script, description, outputs = step

    print(f"\n{separator()}")
    print(f"  STEP {num:>2} / {len(STEPS)}  —  {description}")
    print(f"  Script : {script}")
    if num in SLOW_STEPS:
        print(f"  ⏱  Expected time: {SLOW_STEPS[num]}")
    print(separator())

    if not Path(script).exists():
        print(f"  ✗ ERROR: {script} not found in current directory")
        return False

    t0 = time.time()
    result = subprocess.run(
        [python, script],
        capture_output=False,   # let output stream to console in real time
    )
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"\n  ✗ STEP {num} FAILED  (exit code {result.returncode})")
        print(f"  Fix the error above and re-run with: python run_pipeline.py --from {num}")
        return False

    # Verify expected outputs were created
    missing = check_outputs(outputs)
    if missing:
        print(f"\n  ⚠ Step completed but missing outputs: {missing}")
        return False

    print(f"\n  ✓ Step {num} completed in {elapsed/60:.1f} min")
    print(f"  Outputs: {', '.join(outputs)}")
    return True


def parse_args():
    parser = argparse.ArgumentParser(
        description="AlphaML pipeline runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py              Run all steps from the beginning
  python run_pipeline.py --from 3     Resume from step 3
  python run_pipeline.py --only 8     Run only step 8 (run_models)
  python run_pipeline.py --list       List all steps and exit
        """,
    )
    parser.add_argument("--from", dest="from_step", type=int, default=1,
                        help="Start from this step number (default: 1)")
    parser.add_argument("--only", dest="only_step", type=int, default=None,
                        help="Run only this step number")
    parser.add_argument("--list", action="store_true",
                        help="List all steps and exit")
    return parser.parse_args()


def list_steps() -> None:
    print("\nAlphaML Pipeline — All Steps")
    print(separator("="))
    for num, script, description, outputs in STEPS:
        slow = f"  ⏱ {SLOW_STEPS[num]}" if num in SLOW_STEPS else ""
        print(f"  [{num:>2}] {script:<28} {description}{slow}")
    print(separator("="))


def main():
    args = parse_args()

    print("\n" + separator("="))
    print("  AlphaML — Complete Project Pipeline")
    print("  Evaluación comparativa de algoritmos de ML")
    print("  en la gestión de carteras bajo restricciones minoristas")
    print(separator("="))

    if args.list:
        list_steps()
        return

    # Determine which steps to run
    if args.only_step is not None:
        steps_to_run = [s for s in STEPS if s[0] == args.only_step]
        if not steps_to_run:
            print(f"  ERROR: Step {args.only_step} not found. Use --list to see all steps.")
            sys.exit(1)
    else:
        steps_to_run = [s for s in STEPS if s[0] >= args.from_step]

    print(f"\n  Running {len(steps_to_run)} step(s) starting from step {steps_to_run[0][0]}")
    print(f"  Python: {sys.executable}")

    total_start = time.time()
    failed_step = None

    for step in steps_to_run:
        success = run_step(step, sys.executable)
        if not success:
            failed_step = step[0]
            break

    total_elapsed = time.time() - total_start

    print(f"\n{separator('=')}")
    if failed_step:
        print(f"  ✗ PIPELINE FAILED at step {failed_step}")
        print(f"  Fix the error and resume with: python run_pipeline.py --from {failed_step}")
    else:
        print(f"  ✓ PIPELINE COMPLETE — all {len(steps_to_run)} steps finished")
        print(f"  Total time: {total_elapsed/60:.1f} minutes")
        print(f"\n  Final outputs ready for paper:")
        print(f"    metrics_table.png      — performance comparison table")
        print(f"    equity_curves.png      — equity curves chart")
        print(f"    feature_importance.png — feature importance chart")
        print(f"    metrics_summary.csv    — raw metrics for Excel")
    print(separator("=") + "\n")


if __name__ == "__main__":
    main()
