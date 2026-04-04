"""
Launcher for distributed loss evaluation.
Handles multi-node / multi-GPU setup via torch.multiprocessing.spawn.

Usage:
    python loss_distribution_analysis/launch_eval.py

Set NNODES and NPROCS below (or override via env vars).
"""

import os
import subprocess
import sys

import torch.multiprocessing as mp

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_MAX_THREADS"] = "1"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loss_distribution_analysis.evaluate_loss_distribution import run

# ─── Configuration ────────────────────────────────────────────────────────────
NNODES = int(os.environ.get("NNODES", 1))
NPROCS = int(os.environ.get("NPROCS", 4))  # GPUs per node
# ──────────────────────────────────────────────────────────────────────────────


def main():
    cfg = {
        "nnodes": NNODES,
        "nprocs": NPROCS,
    }

    env = {
        "master_port": str(29500),
        "master_addr": "localhost",
        "world_size": NNODES * NPROCS,
        "group_rank": int(os.environ.get("SLURM_NODEID", "0")),
    }

    # Multi-node: get master address from first SLURM node
    if NNODES > 1:
        cmd = "scontrol show hostnames " + os.getenv("SLURM_JOB_NODELIST")
        env["master_addr"] = (
            subprocess.check_output(cmd.split()).decode().splitlines()[0]
        )
        print("master_addr", env["master_addr"])

    os.environ["MASTER_ADDR"] = env["master_addr"]
    os.environ["MASTER_PORT"] = env["master_port"]
    os.environ["WORLD_SIZE"] = str(env["world_size"])

    print(f"Launching {NPROCS} processes on node {env['group_rank']} "
          f"(world_size={env['world_size']})")

    mp.spawn(run, args=(cfg, env), nprocs=NPROCS)


if __name__ == "__main__":
    main()
