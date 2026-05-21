#!/usr/bin/env python3
"""Collect scripted expert demonstrations for BC training."""

from __future__ import annotations

import argparse
import os
import sys

import h5py
import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env_factory import make_raw_env
from experts.reach_over_oracle import ReachOverOracle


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

    success = False
    for _ in range(max_steps):
        action = oracle.get_action(env)
        images.append(np.flipud(obs["agentview_image"]).copy())
        actions.append(action.copy())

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
        "instruction": env.instruction,
        "target_color": env.target_color_name,
        "distractor_color": env.distractor_color_name,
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
    args = parser.parse_args()

    splits = load_splits(args.splits)
    os.makedirs(args.out_dir, exist_ok=True)

    oracle = ReachOverOracle()
    successes = 0
    saved = 0
    attempt = 0
    pbar = tqdm(total=args.n_episodes, desc="Collecting demos")

    while saved < args.n_episodes:
        ep = attempt
        target_color, distractor_color = episode_color_pair(ep, splits)
        env = make_raw_env(
            seed=args.seed + ep,
            randomize_colors=False,
            target_color=target_color,
            distractor_color=distractor_color,
        )
        try:
            traj = collect_episode(env, oracle, args.max_steps)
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
        print("Warning: oracle success rate is low; tune experts/reach_over_oracle.py before BC.")


if __name__ == "__main__":
    main()
