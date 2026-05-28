#!/usr/bin/env python3
"""Visualize saved expert demonstrations (HDF5) or replay them in MuJoCo."""

from __future__ import annotations

import argparse
import os
import time

import h5py
import numpy as np




def list_demos(demo_dir: str) -> list[str]:
    paths = sorted(
        os.path.join(demo_dir, name)
        for name in os.listdir(demo_dir)
        if name.endswith(".h5")
    )
    if not paths:
        raise FileNotFoundError(f"No episode_*.h5 files in {demo_dir}")
    return paths


def load_episode(path: str) -> dict:
    with h5py.File(path, "r") as f:
        images = f["images"][:]
        actions = f["actions"][:]
        attrs = dict(f.attrs)
    return {
        "images": images,
        "actions": actions,
        "instruction": str(attrs.get("instruction", "")),
        "target_color": str(attrs.get("target_color", "red")),
        "distractor_color": str(attrs.get("distractor_color", "blue")),
        "success": bool(int(attrs.get("success", 0))),
        "seed": int(attrs["seed"]) if "seed" in attrs else None,
    }


def view_frames(ep: dict, *, fps: float, loop: bool):
    import matplotlib.pyplot as plt

    delay = 1.0 / max(fps, 0.1)
    plt.ion()
    fig, ax = plt.subplots()
    ax.axis("off")
    title = fig.suptitle("", fontsize=10)

    def show_frame(t: int):
        img = ep["images"][t]
        ax.clear()
        ax.axis("off")
        ax.imshow(img)
        title.set_text(
            f"{ep['instruction']} | t={t}/{len(ep['actions'])-1} | "
            f"target={ep['target_color']} distractor={ep['distractor_color']} | "
            f"success={ep['success']}"
        )
        fig.canvas.draw_idle()
        plt.pause(delay)

    while True:
        for t in range(len(ep["images"])):
            show_frame(t)
        if not loop:
            break

    plt.ioff()
    plt.show()


def replay_live(ep: dict, *, seed: int, delay: float):
    from env.factory import make_raw_env

    env = make_raw_env(
        render=True,
        seed=seed,
        randomize_colors=False,
        target_color=ep["target_color"],
        distractor_color=ep["distractor_color"],
    )
    try:
        env.reset()
        print(f"Instruction: {env.instruction}")
        print(
            f"Replay: target={ep['target_color']}, distractor={ep['distractor_color']}, "
            f"recorded_success={ep['success']}"
        )
        print("Close the MuJoCo window or Ctrl+C to stop.")

        for t, action in enumerate(ep["actions"]):
            env.step(action)
            env.render()
            if delay > 0:
                time.sleep(delay)
            if env._check_success():
                print(f"Target lifted at replay step {t}")
                break
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="View expert demo HDF5 files")
    parser.add_argument("--demo-dir", type=str, default="data/expert_demos")
    parser.add_argument("--episode", type=int, default=0, help="Episode index (episode_NNNN.h5)")
    parser.add_argument(
        "--mode",
        choices=("frames", "live"),
        default="frames",
        help="frames: matplotlib slideshow of saved camera images; live: MuJoCo replay",
    )
    parser.add_argument("--fps", type=float, default=15.0, help="Playback speed (frames mode)")
    parser.add_argument("--loop", action="store_true", help="Loop playback (frames mode)")
    parser.add_argument("--delay", type=float, default=0.02, help="Seconds per step (live mode)")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Env seed for live replay (default: episode index, matching collection)",
    )
    parser.add_argument("--list", action="store_true", help="List episodes and exit")
    args = parser.parse_args()

    paths = list_demos(args.demo_dir)
    if args.list:
        for i, path in enumerate(paths[:20]):
            ep = load_episode(path)
            print(
                f"[{i}] {os.path.basename(path)} | success={ep['success']} | "
                f"{ep['target_color']} vs {ep['distractor_color']} | {len(ep['actions'])} steps"
            )
        if len(paths) > 20:
            print(f"... and {len(paths) - 20} more")
        return

    if args.episode < 0 or args.episode >= len(paths):
        raise SystemExit(f"--episode must be in [0, {len(paths) - 1}]")
    path = paths[args.episode]
    ep = load_episode(path)
    print(f"Loading {path} ({len(ep['actions'])} steps)")

    if args.mode == "frames":
        view_frames(ep, fps=args.fps, loop=args.loop)
    else:
        replay_seed = args.seed if args.seed is not None else (ep.get("seed") or args.episode)
        replay_live(ep, seed=replay_seed, delay=args.delay)


if __name__ == "__main__":
    main()
