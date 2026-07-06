#!/usr/bin/env python3
"""
Modal GPU runner for Condition C v2: `python -m condition_c_v2.train`.

Setup (once):
  pip install modal && modal setup

Run (500k steps by default, v2 reward, BC reg, demo replay):
  modal run modal_train_sac_v2.py

Requires local checkpoints/cond_b_bc.pt (train BC first or download from BC volume).
Downloads v2 SAC checkpoints into checkpoints/cond_c_sac_v2/.

This mirrors modal_train_sac.py but points at the v2 pipeline and a separate
Modal volume so v1 artifacts are untouched.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

GPU_TYPE = os.environ.get("MODAL_GPU", "T4")
APP_NAME = "cs224r-sac-v2-train"
SAC_VOLUME = "cs224r-sac-v2-checkpoints"
REPO_ROOT = Path(__file__).resolve().parent

CONFIG_PATH = "/root/configs/sac_v2.yaml"
BC_CHECKPOINT_REMOTE = "/root/checkpoints/cond_b_bc.pt"
OUT_DIR = "/vol/sac_v2"

MUJOCO_GL = os.environ.get("MUJOCO_GL", "glx")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "git",
        "xvfb",
        "libglib2.0-0",
        "libgl1",
        "libgl1-mesa-glx",
        "libgl1-mesa-dri",
        "libegl1",
        "libgles2",
        "libglvnd0",
        "libgbm1",
        "libglew2.2",
        "libosmesa6",
        "libosmesa6-dev",
    )
    .pip_install(
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "h5py>=3.8.0",
        "PyYAML>=6.0",
        "tqdm>=4.65.0",
        "numpy>=1.21.0,<2.0",
        "Pillow>=9.0.0",
        "ftfy",
        "regex",
        "opencv-python-headless>=4.8.0",
        "PyOpenGL",
        "PyOpenGL-accelerate",
        "robosuite==1.5.2",
        "mujoco>=3.3.0,<4",
        "gym<0.26",
        # condition_c_v2/sac_bc.py copies SB3 2.8.x SAC.train() and patches it; pin
        # to a tested minor band so a transparent dependency bump doesn't silently
        # diverge from the upstream loop we patched.
        "stable-baselines3>=2.8.0,<2.9",
        "shimmy>=2.0.0",
    )
    .pip_install("git+https://github.com/openai/CLIP.git")
    .env(
        {
            "MUJOCO_GL": MUJOCO_GL,
            "PYOPENGL_PLATFORM": MUJOCO_GL,
        }
    )
    .run_commands("python -m robosuite.scripts.setup_macros || true")
    .add_local_python_source(
        "policy", "env", "data", "condition_c_v2", "eval"
    )
    .add_local_file("configs/sac_v2.yaml", remote_path=CONFIG_PATH)
    .add_local_file(
        "checkpoints/cond_b_bc.pt",
        remote_path=BC_CHECKPOINT_REMOTE,
    )
)

sac_volume = modal.Volume.from_name(SAC_VOLUME, create_if_missing=True)
app = modal.App(APP_NAME)


def _train_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", MUJOCO_GL)
    env.setdefault("PYOPENGL_PLATFORM", MUJOCO_GL)
    if MUJOCO_GL == "egl":
        env.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
    if MUJOCO_GL == "osmesa":
        env.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    return env


def _wrap_xvfb(cmd: list[str]) -> list[str]:
    if MUJOCO_GL == "glx":
        return ["xvfb-run", "-a", *cmd]
    return cmd


def _verify_headless_env() -> None:
    from env.factory import make_reach_over_env

    env = make_reach_over_env(obs_mode="vision_lang", reward_mode="none", seed=0)
    env.reset()
    env.step(env.action_space.sample())
    env.close()
    print("headless env ok", flush=True)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=60 * 60 * 24,
    volumes={OUT_DIR: sac_volume},
)
def train_sac_v2_remote(
    total_timesteps: int | None = None,
    config: str = CONFIG_PATH,
    eval_after: bool = False,
) -> str:
    cmd = [
        sys.executable,
        "-m",
        "condition_c_v2.train",
        "--bc-checkpoint",
        BC_CHECKPOINT_REMOTE,
        "--out-dir",
        OUT_DIR,
        "--config",
        config,
        "--replace",
    ]
    if total_timesteps is not None:
        cmd.extend(["--total-timesteps", str(total_timesteps)])
    if eval_after:
        cmd.append("--eval-after")

    train_env = _train_env()
    print("Running:", " ".join(_wrap_xvfb(cmd)), flush=True)
    print(
        f"MuJoCo GL backend: MUJOCO_GL={train_env['MUJOCO_GL']} "
        f"PYOPENGL_PLATFORM={train_env['PYOPENGL_PLATFORM']}",
        flush=True,
    )
    _verify_headless_env()
    subprocess.run(_wrap_xvfb(cmd), check=True, env=train_env)
    sac_volume.commit()
    return OUT_DIR


def _download_v2_checkpoints() -> None:
    dest_dir = REPO_ROOT / "checkpoints" / "cond_c_sac_v2"
    dest_dir.mkdir(parents=True, exist_ok=True)
    listing = subprocess.run(
        ["modal", "volume", "ls", SAC_VOLUME, "sac_v2"],
        capture_output=True,
        text=True,
        check=False,
    )
    if listing.returncode != 0:
        print("Volume ls failed; downloading known checkpoint names only.")
        names = [
            "cond_c_sac_v2_final.zip",
            "sac_v2_reach_over_50000_steps.zip",
            "sac_v2_reach_over_100000_steps.zip",
            "sac_v2_reach_over_150000_steps.zip",
            "sac_v2_reach_over_200000_steps.zip",
            "sac_v2_reach_over_250000_steps.zip",
            "sac_v2_reach_over_300000_steps.zip",
            "sac_v2_reach_over_350000_steps.zip",
            "sac_v2_reach_over_400000_steps.zip",
            "sac_v2_reach_over_450000_steps.zip",
            "sac_v2_reach_over_500000_steps.zip",
            "demo_buffer.pkl",
        ]
    else:
        names = [
            line.strip().split()[-1]
            for line in listing.stdout.splitlines()
            if line.strip().endswith((".zip", ".pkl"))
        ]
        if not names:
            names = ["cond_c_sac_v2_final.zip"]

    for name in names:
        remote = f"sac_v2/{name}"
        local = dest_dir / name
        print(f"Downloading {remote} -> {local}")
        subprocess.run(
            ["modal", "volume", "get", "--force", SAC_VOLUME, remote, str(local)],
            check=True,
        )


@app.local_entrypoint()
def main(
    total_timesteps: int | None = None,
    download: bool = True,
    eval_after: bool = True,
):
    print(
        f"Spawning SAC v2 on {GPU_TYPE} (v2 reward, BC reg, demo-mixed replay, "
        f"MUJOCO_GL={MUJOCO_GL})"
    )
    out = train_sac_v2_remote.remote(total_timesteps, CONFIG_PATH, eval_after)
    print(f"Finished training; artifacts at {out}")

    if download:
        _download_v2_checkpoints()
    else:
        print(f"Checkpoints on volume '{SAC_VOLUME}' under sac_v2/")


if __name__ == "__main__":
    print("Use: modal run modal_train_sac_v2.py")
