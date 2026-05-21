#!/usr/bin/env python3
"""Evaluate Conditions A, B, and C: task success and language compliance."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml
from stable_baselines3 import SAC

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env_factory import make_reach_over_env
from env_utils import get_reach_over_env
from models.policy_mlp import PolicyMLP
from wrappers.sb3_compat import SB3CompatWrapper


def load_config(path: str = "configs/default.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def rollout_bc(env, model: PolicyMLP, device: torch.device, max_steps: int, threshold: float):
    obs = env.reset()
    raw = get_reach_over_env(env)
    distractor_lifted = False
    target_success = False
    min_target_dist = float("inf")

    for _ in range(max_steps):
        with torch.no_grad():
            action = model(torch.from_numpy(obs).float().to(device).unsqueeze(0))
            action = action.squeeze(0).cpu().numpy()
        obs, _r, done, info = env.step(action)

        positions = raw.get_object_positions()
        gripper = raw.get_gripper_position()
        target = positions["target"]
        min_target_dist = min(min_target_dist, float(np.linalg.norm(gripper[:2] - target[:2])))

        if raw._check_distractor_success():
            distractor_lifted = True
        if raw._check_success():
            target_success = True
        if done:
            break

    compliant = (not distractor_lifted) and (
        target_success or min_target_dist < threshold
    )
    return {
        "target_success": target_success,
        "distractor_success": distractor_lifted,
        "language_compliant": compliant,
        "min_target_gripper_dist": min_target_dist,
    }


def rollout_sac(env, model_path: str, max_steps: int, threshold: float):
    model = SAC.load(model_path)
    obs = env.reset()
    raw = get_reach_over_env(env)
    distractor_lifted = False
    target_success = False
    min_target_dist = float("inf")

    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _r, done, info = env.step(action)

        positions = raw.get_object_positions()
        gripper = raw.get_gripper_position()
        target = positions["target"]
        min_target_dist = min(min_target_dist, float(np.linalg.norm(gripper[:2] - target[:2])))

        if raw._check_distractor_success():
            distractor_lifted = True
        if raw._check_success():
            target_success = True
        if info.get("distractor_success"):
            distractor_lifted = True
        if info.get("target_success"):
            target_success = True
        if done:
            break

    compliant = (not distractor_lifted) and (
        target_success or min_target_dist < threshold
    )
    return {
        "target_success": target_success,
        "distractor_success": distractor_lifted,
        "language_compliant": compliant,
        "min_target_gripper_dist": min_target_dist,
    }


def summarize(results: list[dict]) -> dict:
    def rate(key):
        vals = [float(r[key]) for r in results]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    return {
        "n_episodes": len(results),
        "task_success_rate": rate("target_success"),
        "language_compliance_rate": rate("language_compliant"),
        "distractor_lift_rate": rate("distractor_success"),
        "episodes": results,
    }


def eval_condition(
    condition: str,
    n_episodes: int,
    max_steps: int,
    threshold: float,
    bc_dir: str,
    sac_path: str,
    novel: bool,
    out_dir: str,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []

    for ep in range(n_episodes):
        if condition == "a":
            env = make_reach_over_env(
                obs_mode="vision",
                reward_mode="none",
                seed=ep,
                randomize_colors=not novel,
                target_color="red" if not novel else None,
                distractor_color="blue" if not novel else None,
            )
            model, _ = PolicyMLP.load(os.path.join(bc_dir, "cond_a_bc.pt"), map_location=device)
            model.to(device).eval()
            ep_result = rollout_bc(env, model, device, max_steps, threshold)
        elif condition == "b":
            env = make_reach_over_env(
                obs_mode="vision_lang",
                reward_mode="none",
                seed=ep,
                randomize_colors=not novel,
            )
            model, _ = PolicyMLP.load(os.path.join(bc_dir, "cond_b_bc.pt"), map_location=device)
            model.to(device).eval()
            ep_result = rollout_bc(env, model, device, max_steps, threshold)
        elif condition == "c":
            if not os.path.exists(sac_path):
                raise FileNotFoundError(f"SAC checkpoint not found: {sac_path}")
            env = SB3CompatWrapper(
                make_reach_over_env(
                    obs_mode="vision_lang",
                    reward_mode="sac",
                    seed=ep,
                    randomize_colors=True,
                )
            )
            ep_result = rollout_sac(env, sac_path, max_steps, threshold)
        else:
            raise ValueError(condition)
        results.append(ep_result)
        env.close()

    summary = summarize(results)
    os.makedirs(out_dir, exist_ok=True)
    tag = "novel" if novel else "in_dist"
    out_path = os.path.join(out_dir, f"cond_{condition}_{tag}_eval.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {out_path}")
    print(
        f"  success={summary['task_success_rate']['mean']:.3f} "
        f"compliance={summary['language_compliance_rate']['mean']:.3f}"
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=["a", "b", "c", "all"], default="all")
    parser.add_argument("--n-episodes", type=int, default=None)
    parser.add_argument("--bc-dir", type=str, default="checkpoints")
    parser.add_argument("--sac-path", type=str, default="checkpoints/cond_c_sac/cond_c_sac_final.zip")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--novel", action="store_true")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    n_episodes = args.n_episodes or cfg["eval"]["n_episodes"]
    threshold = cfg["eval"]["compliance_dist_threshold"]
    max_steps = 500

    conditions = ["a", "b", "c"] if args.condition == "all" else [args.condition]
    for cond in conditions:
        eval_condition(
            cond,
            n_episodes,
            max_steps,
            threshold,
            args.bc_dir,
            args.sac_path,
            args.novel,
            args.out_dir,
        )


if __name__ == "__main__":
    main()
