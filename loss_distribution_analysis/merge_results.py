"""
Merge chunk CSV files from the SLURM array job into final results.

Usage:
    python loss_distribution_analysis/merge_results.py
"""

import pandas as pd
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main():
    chunk_files = sorted(RESULTS_DIR.glob("loss_chunk_*.csv"))
    if not chunk_files:
        print("No chunk files found.")
        return

    print(f"Found {len(chunk_files)} chunk files")
    df = pd.concat([pd.read_csv(f) for f in chunk_files], ignore_index=True)
    print(f"Total samples: {len(df)}")

    # Save combined
    df.to_csv(RESULTS_DIR / "loss_all_splits.csv", index=False)

    # Save per-split
    for split_name, group in df.groupby("split"):
        group.to_csv(RESULTS_DIR / f"loss_{split_name}.csv", index=False)

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    summary = (
        df.groupby("split")
        .agg(
            count=("mae_loss", "count"),
            mae_mean=("mae_loss", "mean"),
            mae_median=("mae_loss", "median"),
            mae_std=("mae_loss", "std"),
            nmape_mean=("nmape", "mean"),
            nmape_median=("nmape", "median"),
        )
        .round(6)
    )
    print(summary.to_string())
    print(f"\nSaved to {RESULTS_DIR}/loss_all_splits.csv")


if __name__ == "__main__":
    main()
