#!/usr/bin/env python3
"""Collect scripted expert demonstrations for BC training."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml
from tqdm import tqdm



from env.factory import make_raw_env
from data.oracle import ReachOverOracle


def load_splits(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def episode_color_pair(episode_idx: int, splits: dict) -> tuple[str, str]:
    pairs = splits["train_pairs"] + splits["val_pairs"]
    target, distractor = pairs[episode_idx % len(pairs)]
    return target, distractor


def collect_episode(env, oracle: ReachOverOracle, max_steps: int):
    oracle.reset()
    obs = env.reset()
    images = []
    actions = []
    rewards = []
    dones = []
    eef_positions = []
    target_positions = []
    distractor_positions = []

    success = False
    for _ in range(max_steps):
        action = oracle.get_action(env)
        images.append(np.flipud(obs["agentview_image"]).copy())
        actions.append(action.copy())
        # Gripper + object positions at the state where the action is taken, for the
        # proprioception / object-pose augmented observations (see env/proprio.py). Stored
        # alongside the image so BC builds the same obs the online env wrapper does.
        eef_positions.append(np.asarray(env.get_gripper_position(), dtype=np.float32).copy())
        _objs = env.get_object_positions()
        target_positions.append(np.asarray(_objs["target"], dtype=np.float32).copy())
        distractor_positions.append(np.asarray(_objs["distractor"], dtype=np.float32).copy())

        obs, reward, done, _info = env.step(action)
        rewards.append(reward)
        dones.append(done)

        if env._check_success():
            success = True
            dones[-1] = True
            break
        if done:
            break

    return {
        "images": np.stack(images, axis=0),
        "actions": np.stack(actions, axis=0),
        "rewards": np.array(rewards, dtype=np.float32),
        "dones": np.array(dones, dtype=bool),
        "eef_pos": np.stack(eef_positions, axis=0),
        "target_pos": np.stack(target_positions, axis=0),
        "distractor_pos": np.stack(distractor_positions, axis=0),
        "instruction": env.instruction,
        "target_color": env.target_color_name,
        "distractor_color": env.distractor_color_name,
        "target_is_far": bool(env.target_is_far),
        "success": success,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--out-dir", type=str, default="data/expert_demos")
    parser.add_argument("--splits", type=str, default="configs/splits.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--only-successful",
        action="store_true",
        help="Re-roll failed episodes until n successful demos are saved",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Delete out-dir first so new demos replace old ones",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default="data/collect_log.txt",
        help="Training log path (overwritten each run unless --append-log)",
    )
    parser.add_argument(
        "--append-log",
        action="store_true",
        help="Append to log-file instead of replacing it",
    )
    args = parser.parse_args()

    if args.replace and os.path.isdir(args.out_dir):
        print(f"Removing existing demos in {args.out_dir}")
        shutil.rmtree(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_mode = "a" if args.append_log else "w"
    log_f = open(log_path, log_mode, encoding="utf-8")

    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()

        def flush(self):
            for s in self.streams:
                s.flush()

    sys.stdout = Tee(sys.__stdout__, log_f)
    if not args.append_log:
        print(f"# Demo collection log — overwrites {log_path}")

    splits = load_splits(args.splits)

    oracle = ReachOverOracle()
    successes = 0
    saved = 0
    attempt = 0
    pbar = tqdm(total=args.n_episodes, desc="Collecting demos")

    while saved < args.n_episodes:
        ep = attempt
        episode_seed = args.seed + ep
        target_color, distractor_color = episode_color_pair(ep, splits)
        env = make_raw_env(
            seed=episode_seed,
            randomize_colors=False,
            target_color=target_color,
            distractor_color=distractor_color,
            randomize_layout=True,
        )
        try:
            traj = collect_episode(env, oracle, args.max_steps)
            traj["seed"] = episode_seed
            if args.only_successful and not traj["success"]:
                attempt += 1
                continue
            successes += int(traj["success"])
            out_path = os.path.join(args.out_dir, f"episode_{saved:04d}.h5")
            with h5py.File(out_path, "w") as f:
                for key, val in traj.items():
                    if isinstance(val, str):
                        f.attrs[key] = val
                    elif isinstance(val, (bool, np.bool_)):
                        f.attrs[key] = int(val)
                    elif np.ndim(val) == 0:
                        f.attrs[key] = val.item() if hasattr(val, "item") else val
                    else:
                        f.create_dataset(key, data=val, compression="gzip")
            saved += 1
            pbar.update(1)
        finally:
            env.close()
        attempt += 1
        if attempt > args.n_episodes * 5 and saved < args.n_episodes:
            print("Too many failed attempts; stopping early.")
            break

    pbar.close()
    rate = successes / max(saved, 1)
    print(f"Saved {saved} episodes. Success rate: {rate:.1%} ({successes}/{saved})")
    if rate < 0.5:
        print("Warning: oracle success rate is low; tune data/oracle.py before BC.")


if __name__ == "__main__":
    main()
