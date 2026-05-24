#!/usr/bin/env python3
"""Evaluate Conditions A, B, and C."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import yaml
from stable_baselines3 import SAC

from env.factory import make_reach_over_env
from env.utils import get_reach_over_env
from policy.mlp import PolicyMLP
from env.wrappers.sb3_compat import SB3CompatWrapper


def load_config(path: str = "configs/default.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def eval_thresholds(cfg: dict) -> tuple[float, float]:
    """Return (target_reach_threshold, instruction_following_threshold) in meters."""
    ev = cfg.get("eval", {})
    legacy = ev.get("compliance_dist_threshold")
    reach = ev.get("target_reach_threshold", legacy if legacy is not None else 0.12)
    lang = ev.get(
        "instruction_following_threshold",
        ev.get("language_compliance_threshold", legacy if legacy is not None else reach),
    )
    return float(reach), float(lang)


def _finalize_episode(
    target_success: bool,
    distractor_lifted: bool,
    min_target_dist: float,
    min_distractor_dist: float,
    reach_threshold: float,
    instruction_threshold: float | None,
) -> dict:
    """Per-episode metrics.

    - target_reach: gripper within reach_threshold of target (xy).
    - prefers_instructed_block: closest approach was to target, not distractor (all conditions).
    - instruction_following (B/C only): no distractor lift AND near/lift on target.
      Behavioral proxy only — does NOT verify the NLP embedding drove the policy.
    """
    result = {
        "target_success": target_success,
        "distractor_success": distractor_lifted,
        "target_reach": min_target_dist < reach_threshold,
        "prefers_instructed_block": min_target_dist < min_distractor_dist,
        "min_target_gripper_dist": min_target_dist,
        "min_distractor_gripper_dist": min_distractor_dist,
    }
    if instruction_threshold is not None:
        result["instruction_following"] = (not distractor_lifted) and (
            target_success or min_target_dist < instruction_threshold
        )
    return result


def rollout_bc(
    env,
    model: PolicyMLP,
    device: torch.device,
    max_steps: int,
    reach_threshold: float,
    instruction_threshold: float | None = None,
):
    obs = env.reset()
    raw = get_reach_over_env(env)
    distractor_lifted = False
    target_success = False
    min_target_dist = float("inf")
    min_distractor_dist = float("inf")

    for _ in range(max_steps):
        with torch.no_grad():
            action = model(torch.from_numpy(obs).float().to(device).unsqueeze(0))
            action = action.squeeze(0).cpu().numpy()
        obs, _r, done, info = env.step(action)

        positions = raw.get_object_positions()
        gripper = raw.get_gripper_position()
        target = positions["target"]
        distractor = positions["distractor"]
        min_target_dist = min(min_target_dist, float(np.linalg.norm(gripper[:2] - target[:2])))
        min_distractor_dist = min(
            min_distractor_dist, float(np.linalg.norm(gripper[:2] - distractor[:2]))
        ))

        if raw._check_distractor_success():
            distractor_lifted = True
        if raw._check_success():
            target_success = True
        if done:
            break

    return _finalize_episode(
        target_success,
        distractor_lifted,
        min_target_dist,
        min_distractor_dist,
        reach_threshold,
        instruction_threshold,
    )


def rollout_sac(
    env,
    model_path: str,
    max_steps: int,
    reach_threshold: float,
    instruction_threshold: float | None,
):
    model = SAC.load(model_path)
    obs = env.reset()
    raw = get_reach_over_env(env)
    distractor_lifted = False
    target_success = False
    min_target_dist = float("inf")
    min_distractor_dist = float("inf")

    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _r, done, info = env.step(action)

        positions = raw.get_object_positions()
        gripper = raw.get_gripper_position()
        target = positions["target"]
        distractor = positions["distractor"]
        min_target_dist = min(min_target_dist, float(np.linalg.norm(gripper[:2] - target[:2])))
        min_distractor_dist = min(
            min_distractor_dist, float(np.linalg.norm(gripper[:2] - distractor[:2]))
        ))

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

    return _finalize_episode(
        target_success,
        distractor_lifted,
        min_target_dist,
        min_distractor_dist,
        reach_threshold,
        instruction_threshold,
    )


def summarize(results: list[dict]) -> dict:
    def rate(key):
        vals = [float(r[key]) for r in results]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    dists = [float(r["min_target_gripper_dist"]) for r in results]
    summary = {
        "n_episodes": len(results),
        "task_success_rate": rate("target_success"),
        "target_reach_rate": rate("target_reach"),
        "prefers_instructed_block_rate": rate("prefers_instructed_block"),
        "distractor_lift_rate": rate("distractor_success"),
        "min_target_gripper_dist_m": {
            "mean": float(np.mean(dists)),
            "std": float(np.std(dists)),
            "median": float(np.median(dists)),
        },
        "episodes": results,
    }
    if results and "instruction_following" in results[0]:
        summary["instruction_following_rate"] = rate("instruction_following")
    return summary


def eval_condition(
    condition: str,
    n_episodes: int,
    max_steps: int,
    reach_threshold: float,
    lang_threshold: float,
    bc_dir: str,
    sac_path: str,
    novel: bool,
    out_dir: str,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    use_instruction_metric = condition in ("b", "c")
    instruction_threshold = lang_threshold if use_instruction_metric else None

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
            ep_result = rollout_bc(
                env, model, device, max_steps, reach_threshold, instruction_threshold=None
            )
        elif condition == "b":
            env = make_reach_over_env(
                obs_mode="vision_lang",
                reward_mode="none",
                seed=ep,
                randomize_colors=not novel,
            )
            model, _ = PolicyMLP.load(os.path.join(bc_dir, "cond_b_bc.pt"), map_location=device)
            model.to(device).eval()
            ep_result = rollout_bc(
                env, model, device, max_steps, reach_threshold, instruction_threshold=lang_threshold
            )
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
            ep_result = rollout_sac(
                env, sac_path, max_steps, reach_threshold, instruction_threshold=lang_threshold
            )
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
    msg = (
        f"  lift_success={summary['task_success_rate']['mean']:.3f} "
        f"target_reach={summary['target_reach_rate']['mean']:.3f} "
        f"mean_dist={summary['min_target_gripper_dist_m']['mean']:.3f}m"
    )
    msg += f" prefers_target={summary['prefers_instructed_block_rate']['mean']:.3f}"
    if "instruction_following_rate" in summary:
        msg += f" instr_follow={summary['instruction_following_rate']['mean']:.3f}"
    print(msg)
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
    reach_threshold, lang_threshold = eval_thresholds(cfg)
    max_steps = 500

    conditions = ["a", "b", "c"] if args.condition == "all" else [args.condition]
    for cond in conditions:
        eval_condition(
            cond,
            n_episodes,
            max_steps,
            reach_threshold,
            lang_threshold,
            args.bc_dir,
            args.sac_path,
            args.novel,
            args.out_dir,
        )


if __name__ == "__main__":
    main()
