#!/usr/bin/env python3
"""
Modal wrapper around the existing BC trainer: `python -m policy.train_bc`.

Setup (once):
  pip install modal && modal setup

Run (80 epochs, A + B in parallel on two GPUs):
  modal run modal_train_bc.py

Re-collect demos locally first; each `modal run` re-uploads data/expert_demos/.
Downloads overwrite ./checkpoints/cond_a_bc.pt and cond_b_bc.pt (--force).

Same trainer as local, only paths/GPU differ:
  python -m policy.train_bc --condition vision --epochs 80 --out-dir checkpoints
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

# Set before `modal run` to change GPU type (e.g. MODAL_GPU=A10 modal run modal_train_bc.py)
GPU_TYPE = os.environ.get("MODAL_GPU", "T4")

APP_NAME = "cs224r-bc-train"
CHECKPOINT_VOLUME = "cs224r-bc-checkpoints"
REPO_ROOT = Path(__file__).resolve().parent

DEMO_DIR = "/data/expert_demos"
CONFIG_PATH = "/root/configs/default.yaml"
OUT_DIR = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "h5py>=3.8.0",
        "PyYAML>=6.0",
        "tqdm>=4.65.0",
        "numpy>=1.21.0",
        "Pillow>=9.0.0",
        "ftfy",
        "regex",
    )
    .pip_install("git+https://github.com/openai/CLIP.git")
    .add_local_python_source("policy", "env", "data")
    .add_local_file("configs/default.yaml", remote_path=CONFIG_PATH)
    .add_local_dir("data/expert_demos", remote_path=DEMO_DIR)
)

checkpoint_volume = modal.Volume.from_name(CHECKPOINT_VOLUME, create_if_missing=True)
app = modal.App(APP_NAME)

CONDITIONS = ["vision", "vision_lang"]  # A then B naming in train_bc


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=60 * 60 * 3,
    volumes={OUT_DIR: checkpoint_volume},
)
def train_bc_remote(condition: str, epochs: int = 80) -> str:
    """Run the same entrypoint as local: python -m policy.train_bc."""
    import sys

    cmd = [
        sys.executable,
        "-m",
        "policy.train_bc",
        "--condition",
        condition,
        "--demo-dir",
        DEMO_DIR,
        "--config",
        CONFIG_PATH,
        "--out-dir",
        OUT_DIR,
        "--epochs",
        str(epochs),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    checkpoint_volume.commit()
    return condition


def _download_checkpoints() -> None:
    out_dir = REPO_ROOT / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("cond_a_bc.pt", "cond_b_bc.pt"):
        dest = out_dir / name
        print(f"Downloading {name} -> {dest}")
        subprocess.run(
            ["modal", "volume", "get", "--force", CHECKPOINT_VOLUME, name, str(dest)],
            check=True,
        )


@app.local_entrypoint()
def main(
    epochs: int = 80,
    parallel: bool = True,
    download: bool = True,
):
    if parallel:
        print(f"Spawning parallel: python -m policy.train_bc ({GPU_TYPE} x2)")
        handles = [train_bc_remote.spawn(c, epochs) for c in CONDITIONS]
        for h in handles:
            print(f"Finished {h.get()}")
    else:
        for c in CONDITIONS:
            print(f"Finished {train_bc_remote.remote(c, epochs)}")

    if download:
        _download_checkpoints()
    else:
        print(f"Checkpoints on volume '{CHECKPOINT_VOLUME}' at /vol/*.pt")


if __name__ == "__main__":
    print("Use: modal run modal_train_bc.py")
