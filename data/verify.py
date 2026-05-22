#!/usr/bin/env python3
"""Verify Step 2: expert demonstration collection (frozen HDF5, do not re-collect)."""

from __future__ import annotations

import argparse
import glob
import os
import re

import h5py
import numpy as np
import yaml

from data.dataset import ExpertDemoDataset
from env.clip_encoder import CLIPEncoder

INSTRUCTION_RE = re.compile(r"^pick up the \w+ block$")


def load_splits(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def check_hdf5_episodes(demo_dir: str, expected_n: int) -> dict:
    paths = sorted(glob.glob(os.path.join(demo_dir, "episode_*.h5")))
    if not paths:
        raise FileNotFoundError(f"No episode_*.h5 in {demo_dir}")

    stats = {
        "n_files": len(paths),
        "successes": 0,
        "total_steps": 0,
        "image_shapes": set(),
        "action_dims": set(),
        "instructions": set(),
        "color_pairs": set(),
    }

    for path in paths:
        with h5py.File(path, "r") as f:
            images = f["images"]
            actions = f["actions"]
            T = len(actions)
            if images.shape[0] != T:
                raise AssertionError(f"{path}: images/actions length mismatch")
            stats["image_shapes"].add(tuple(images.shape[1:]))
            stats["action_dims"].add(actions.shape[1])
            stats["total_steps"] += T
            stats["successes"] += int(f.attrs.get("success", 0))

            instruction = str(f.attrs.get("instruction", ""))
            stats["instructions"].add(instruction)
            if not INSTRUCTION_RE.match(instruction):
                raise AssertionError(f"bad instruction format: {instruction!r}")
            target = str(f.attrs.get("target_color", ""))
            if instruction != f"pick up the {target} block":
                raise AssertionError(
                    f"instruction does not match target_color: {instruction!r} vs {target!r}"
                )

            stats["color_pairs"].add(
                (target, str(f.attrs.get("distractor_color", "")))
            )
            assert "rewards" in f and "dones" in f

    stats["success_rate"] = stats["successes"] / len(paths)
    stats["avg_steps"] = stats["total_steps"] / len(paths)

    if expected_n and len(paths) != expected_n:
        raise AssertionError(f"expected {expected_n} episodes, found {len(paths)}")
    if stats["image_shapes"] != {(256, 256, 3)}:
        raise AssertionError(f"unexpected image shapes: {stats['image_shapes']}")
    if stats["action_dims"] != {7}:
        raise AssertionError(f"unexpected action dims: {stats['action_dims']}")
    if stats["success_rate"] < 0.9:
        raise AssertionError(f"success rate too low: {stats['success_rate']:.1%}")
    # Spec ~200 eps × ~100 steps ≈ 20k; oracle episodes run longer (~130–140 steps)
    if stats["total_steps"] < 15_000:
        raise AssertionError(f"too few transitions: {stats['total_steps']}")

    return stats


def check_dataset_encoding(demo_dir: str, n_sample_episodes: int = 2) -> None:
    encoder = CLIPEncoder()
    paths = sorted(glob.glob(os.path.join(demo_dir, "episode_*.h5")))[:n_sample_episodes]
    if not paths:
        raise FileNotFoundError(demo_dir)

    # Encode a couple episodes only (fast smoke test)
    indices = list(range(min(n_sample_episodes, len(paths))))

    ds_a = ExpertDemoDataset(demo_dir, encoder, condition="vision", episode_indices=indices)
    ds_b = ExpertDemoDataset(demo_dir, encoder, condition="vision_lang", episode_indices=indices)

    obs_a, act_a = ds_a[0]
    obs_b, act_b = ds_b[0]
    assert obs_a.shape[-1] == 512, obs_a.shape
    assert obs_b.shape[-1] == 1024, obs_b.shape
    assert act_a.shape[-1] == 7, act_a.shape
    assert act_b.shape[-1] == 7, act_b.shape
    print(f"dataset vision: {len(ds_a)} transitions, obs dim 512, action dim 7")
    print(f"dataset vision_lang: {len(ds_b)} transitions, obs dim 1024, action dim 7")


def main():
    parser = argparse.ArgumentParser(description="Verify expert demo collection (Step 2)")
    parser.add_argument("--demo-dir", type=str, default="data/expert_demos")
    parser.add_argument("--splits", type=str, default="configs/splits.yaml")
    parser.add_argument("--skip-clip", action="store_true", help="Only check HDF5, not dataset encoding")
    args = parser.parse_args()

    splits = load_splits(args.splits)
    expected_n = splits.get("n_collect_episodes", 200)

    print(f"Checking HDF5 demos in {args.demo_dir} ...")
    stats = check_hdf5_episodes(args.demo_dir, expected_n)
    print(f"  episodes: {stats['n_files']}")
    print(f"  total transitions: {stats['total_steps']}")
    print(f"  success rate: {stats['success_rate']:.1%}")
    print(f"  avg steps/episode: {stats['avg_steps']:.1f}")
    print(f"  unique color pairs: {len(stats['color_pairs'])}")
    print(f"  instructions: {sorted(stats['instructions'])}")
    print("  per-step: images[T,256,256,3] + actions[T,7]")
    print("  per-episode attr: instruction (constant within episode), target/distractor colors")
    print("HDF5 structure: OK")

    if not args.skip_clip:
        print("\nChecking CLIP-encoded dataset (sample episodes) ...")
        check_dataset_encoding(args.demo_dir, n_sample_episodes=2)
        print("Dataset encoding: OK")

    print("\nStep 2 verification passed.")


if __name__ == "__main__":
    main()
