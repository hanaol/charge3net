"""
Evaluate per-sample loss distribution across train/val/test splits
using the pretrained charge3net_mp checkpoint.

Supports distributed multi-GPU / multi-node via torch.distributed.

Usage:
    # Launch script (handles distributed setup):
    python loss_distribution_analysis/launch_eval.py

Adjust NUM_PROBES, SPLITS, and paths as needed.
"""

import os
import sys
import time
import json
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from torch.distributed import init_process_group, destroy_process_group, barrier
from torch.utils.data import DataLoader

# Make project root importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.charge3net.models.e3 import E3DensityModel
from src.charge3net.data.dataset import (
    DensityData,
    DensityGraphDataset,
    DistributedEvalSampler,
)
from src.charge3net.data.graph_construction import KdTreeGraphConstructor
from src.charge3net.data.split import split_data
from src.charge3net.data.collate import collate_list_of_dicts
from functools import partial


def collate_skip_none(batch, pin_memory=False):
    """Filter out None samples, then collate the rest."""
    batch = [s for s in batch if s is not None]
    if len(batch) == 0:
        return None
    return collate_list_of_dicts(batch, pin_memory=pin_memory)


# ─── Configuration ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = PROJECT_ROOT / "models" / "charge3net_mp.pt"
DATA_DIR = Path("/scratch/gpfs/ROSENGROUP/common/globus_share_OA/mp/charge3net_data")
DATA_ROOT = DATA_DIR / "filelist.txt"
SPLIT_FILE = DATA_DIR / "split.json"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"

NUM_PROBES = 1000
SPLITS = ["train", "validation", "test"]
CHGCAR_GZ = True
CUTOFF = 4.0
# ──────────────────────────────────────────────────────────────────────────────


def run(rank, cfg, env):
    """Main function called on each GPU process."""
    global_rank = env["group_rank"] * cfg["nprocs"] + rank
    world_size = env["world_size"]

    print(f"[Rank {global_rank}] Initializing (node_rank={env['group_rank']}, local_rank={rank})")

    torch.manual_seed(42)
    np.random.seed(42)

    init_process_group(
        backend="nccl",
        init_method="env://",
        rank=global_rank,
        world_size=world_size,
    )
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"

    # Load model
    model = E3DensityModel(
        num_interactions=3, num_neighbors=20, mul=500, lmax=4,
        cutoff=CUTOFF, basis="gaussian", num_basis=20,
    )
    checkpoint = torch.load(str(CHECKPOINT_PATH), map_location=device)
    state_dict = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    if global_rank == 0:
        print(f"Loaded checkpoint (step={checkpoint.get('step', '?')})")

    # Build datasets
    dataset = DensityData(str(DATA_ROOT), chgcar_gz=CHGCAR_GZ)
    gc = KdTreeGraphConstructor(cutoff=CUTOFF, num_probes=NUM_PROBES, disable_pbc=False)
    subsets = split_data(dataset, split_file=str(SPLIT_FILE))

    # Evaluate each split
    tmp_dir = OUTPUT_DIR / ".tmp"
    if global_rank == 0:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
    barrier()

    for split_name in SPLITS:
        graph_ds = DensityGraphDataset(subsets[split_name], gc)
        sampler = DistributedEvalSampler(graph_ds)
        dl = DataLoader(
            graph_ds,
            batch_size=1,
            sampler=sampler,
            num_workers=0,
            collate_fn=partial(collate_skip_none, pin_memory=False),
        )

        if global_rank == 0:
            print(f"\nEvaluating {split_name} ({len(graph_ds)} total, ~{len(dl)} per rank)...")

        results = evaluate(model, dl, split_name, device, global_rank, len(dl))

        # Each rank saves its partial results
        df = pd.DataFrame(results)
        df.to_csv(tmp_dir / f"{split_name}_rank{global_rank:04d}.csv", index=False)

        barrier()

    # Rank 0 merges everything
    if global_rank == 0:
        merge_and_summarize(tmp_dir)

    destroy_process_group()


@torch.no_grad()
def evaluate(model, dataloader, split_name, device, global_rank, total):
    results = []

    for i, batch in enumerate(dataloader):
        if batch is None:
            continue

        batch = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        try:
            t0 = time.time()
            preds = model(batch)
            elapsed = time.time() - t0
        except Exception as e:
            filename = batch["filename"][0] if isinstance(batch["filename"], list) else batch["filename"]
            print(f"  [Rank {global_rank}] Error on {filename}: {e}")
            continue

        targets = batch["probe_target"]
        sample_loss = torch.nn.functional.l1_loss(preds, targets).item()
        nmape = (
            torch.abs(preds - targets).sum() / torch.abs(targets).sum() * 100.0
        ).item()

        filename = (
            batch["filename"][0]
            if isinstance(batch["filename"], list)
            else batch["filename"]
        )

        results.append({
            "filename": filename,
            "split": split_name,
            "mae_loss": sample_loss,
            "nmape": nmape,
            "num_probes": preds.shape[1] if preds.dim() > 1 else preds.shape[0],
            "time_s": elapsed,
        })

        if (i + 1) % 50 == 0 or i == 0:
            if global_rank == 0:
                print(f"  [{i + 1}/{total}] {filename} | MAE={sample_loss:.6f} | NMAPE={nmape:.4f}%")

    return results


def merge_and_summarize(tmp_dir):
    import shutil

    chunk_files = sorted(tmp_dir.glob("*.csv"))
    dfs = [pd.read_csv(f) for f in chunk_files if os.path.getsize(f) > 0]
    if not dfs:
        print("No results to merge.")
        return

    df = pd.concat(dfs, ignore_index=True)

    # Save combined and per-split
    df.to_csv(OUTPUT_DIR / "loss_all_splits.csv", index=False)
    for split_name, group in df.groupby("split"):
        group.to_csv(OUTPUT_DIR / f"loss_{split_name}.csv", index=False)

    # Summary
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
    print(f"\nResults saved to {OUTPUT_DIR}/")

    # Cleanup tmp
    shutil.rmtree(tmp_dir)
