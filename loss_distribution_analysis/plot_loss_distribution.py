"""
Plot loss distributions across train/val/test splits.
Run after evaluate_loss_distribution.py has completed.

Usage:
    python loss_distribution_analysis/plot_loss_distribution.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PLOT_DIR = Path(__file__).resolve().parent / "plots"


def main():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RESULTS_DIR / "loss_all_splits.csv")
    splits = df["split"].unique()

    # 1) Histogram of MAE loss: train (left), val+test overlaid (right)
    fig, (ax_train, ax_valtest) = plt.subplots(1, 2, figsize=(12, 4))
    train_sub = df[df["split"] == "train"]
    ax_train.hist(train_sub["mae_loss"], bins=50, alpha=0.7, edgecolor="black")
    ax_train.set_title(f"train (n={len(train_sub)})")
    ax_train.set_xlabel("MAE Loss")
    ax_train.set_ylabel("Count")
    ax_train.axvline(train_sub["mae_loss"].mean(), color="red", linestyle="--", label=f"mean={train_sub['mae_loss'].mean():.4f}")
    ax_train.axvline(train_sub["mae_loss"].median(), color="orange", linestyle="--", label=f"median={train_sub['mae_loss'].median():.4f}")
    ax_train.legend(fontsize=8)
    for split in ["val", "test"]:
        subset = df[df["split"] == split]
        if len(subset) == 0:
            continue
        ax_valtest.hist(subset["mae_loss"], bins=50, alpha=0.5, edgecolor="black", label=f"{split} (n={len(subset)})")
        ax_valtest.axvline(subset["mae_loss"].mean(), color="red" if split == "val" else "darkred", linestyle="--", label=f"{split} mean={subset['mae_loss'].mean():.4f}")
        ax_valtest.axvline(subset["mae_loss"].median(), color="orange" if split == "val" else "goldenrod", linestyle="--", label=f"{split} median={subset['mae_loss'].median():.4f}")
    ax_valtest.set_title("val & test")
    ax_valtest.set_xlabel("MAE Loss")
    ax_valtest.set_ylabel("Count")
    ax_valtest.legend(fontsize=8)
    fig.suptitle("MAE Loss Distribution by Split")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "mae_loss_histogram.png", dpi=150)
    print(f"Saved {PLOT_DIR / 'mae_loss_histogram.png'}")

    # 2) Histogram of NMAPE: train (left), val+test overlaid (right)
    fig, (ax_train, ax_valtest) = plt.subplots(1, 2, figsize=(12, 4))
    ax_train.hist(train_sub["nmape"], bins=50, alpha=0.7, edgecolor="black")
    ax_train.set_title(f"train (n={len(train_sub)})")
    ax_train.set_xlabel("NMAPE (%)")
    ax_train.set_ylabel("Count")
    ax_train.axvline(train_sub["nmape"].mean(), color="red", linestyle="--", label=f"mean={train_sub['nmape'].mean():.2f}%")
    ax_train.axvline(train_sub["nmape"].median(), color="orange", linestyle="--", label=f"median={train_sub['nmape'].median():.2f}%")
    ax_train.legend(fontsize=8)
    for split in ["val", "test"]:
        subset = df[df["split"] == split]
        if len(subset) == 0:
            continue
        ax_valtest.hist(subset["nmape"], bins=50, alpha=0.5, edgecolor="black", label=f"{split} (n={len(subset)})")
        ax_valtest.axvline(subset["nmape"].mean(), color="red" if split == "val" else "darkred", linestyle="--", label=f"{split} mean={subset['nmape'].mean():.2f}%")
        ax_valtest.axvline(subset["nmape"].median(), color="orange" if split == "val" else "goldenrod", linestyle="--", label=f"{split} median={subset['nmape'].median():.2f}%")
    ax_valtest.set_title("val & test")
    ax_valtest.set_xlabel("NMAPE (%)")
    ax_valtest.set_ylabel("Count")
    ax_valtest.legend(fontsize=8)
    fig.suptitle("NMAPE Distribution by Split")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "nmape_histogram.png", dpi=150)
    print(f"Saved {PLOT_DIR / 'nmape_histogram.png'}")

    # 3) Overlaid KDE-style comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    for split in splits:
        subset = df[df["split"] == split]
        ax1.hist(subset["mae_loss"], bins=50, alpha=0.4, label=split, density=True)
        ax2.hist(subset["nmape"], bins=50, alpha=0.4, label=split, density=True)
    ax1.set_xlabel("MAE Loss")
    ax1.set_ylabel("Density")
    ax1.set_title("MAE Loss (overlaid)")
    ax1.legend()
    ax2.set_xlabel("NMAPE (%)")
    ax2.set_ylabel("Density")
    ax2.set_title("NMAPE (overlaid)")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "loss_comparison_overlaid.png", dpi=150)
    print(f"Saved {PLOT_DIR / 'loss_comparison_overlaid.png'}")

    # 4) Box plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    df.boxplot(column="mae_loss", by="split", ax=ax1)
    ax1.set_title("MAE Loss by Split")
    ax1.set_ylabel("MAE Loss")
    df.boxplot(column="nmape", by="split", ax=ax2)
    ax2.set_title("NMAPE by Split")
    ax2.set_ylabel("NMAPE (%)")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "loss_boxplots.png", dpi=150)
    print(f"Saved {PLOT_DIR / 'loss_boxplots.png'}")

    # Print summary
    print("\nSummary statistics:")
    print(df.groupby("split")[["mae_loss", "nmape"]].describe().round(4).to_string())


if __name__ == "__main__":
    main()
