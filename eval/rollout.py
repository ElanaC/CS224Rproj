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


def compliance_threshold_m(cfg: dict) -> float:
    ev = cfg.get("eval", {})
    legacy = ev.get("compliance_dist_threshold")
    return float(
        ev.get(
            "task_alignment_threshold",
            ev.get(
                "task_compliance_threshold",
                ev.get("target_alignment_threshold", ev.get("target_reach_threshold", legacy if legacy is not None else 0.12)),
            ),
        )
    )


def _finalize_episode(
    target_success: bool,
    distractor_lifted: bool,
    min_target_dist: float,
    min_distractor_dist: float,
    compliance_threshold: float,
    report_language_compliance: bool,
) -> dict:
    """Episode metrics.

    task_alignment (A/B/C): correct target — no distractor lift, closer to target
    than distractor, within threshold or lifted.

    task_success: target block lifted off the table.

    language_compliance (B/C only): same behavioral test; policy had language input.
    Not proof the NLP embedding was used.
    """
    task_alignment = (not distractor_lifted) and (
        target_success or min_target_dist < compliance_threshold
    ) and (min_target_dist < min_distractor_dist)

    result = {
        "task_success": target_success,
        "distractor_lifted": distractor_lifted,
        "task_alignment": task_alignment,
        "min_target_gripper_dist": min_target_dist,
        "min_distractor_gripper_dist": min_distractor_dist,
    }
    if report_language_compliance:
        result["language_compliance"] = task_alignment
    return result


def _rollout_steps(env, max_steps: int, act_fn):
    raw = get_reach_over_env(env)
    distractor_lifted = False
    target_success = False
    min_target_dist = float("inf")
    min_distractor_dist = float("inf")

    obs = env.reset()
    for _ in range(max_steps):
        action = act_fn(obs)
        obs, _r, done, info = env.step(action)

        positions = raw.get_object_positions()
        gripper = raw.get_gripper_position()
        target = positions["target"]
        distractor = positions["distractor"]
        min_target_dist = min(min_target_dist, float(np.linalg.norm(gripper[:2] - target[:2])))
        min_distractor_dist = min(
            min_distractor_dist, float(np.linalg.norm(gripper[:2] - distractor[:2]))
        )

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

    return target_success, distractor_lifted, min_target_dist, min_distractor_dist


def rollout_bc(
    env,
    model: PolicyMLP,
    device: torch.device,
    max_steps: int,
    compliance_threshold: float,
    report_language_compliance: bool = False,
):
    def act_fn(obs):
        with torch.no_grad():
            action = model(torch.from_numpy(obs).float().to(device).unsqueeze(0))
            return action.squeeze(0).cpu().numpy()

    metrics = _rollout_steps(env, max_steps, act_fn)
    return _finalize_episode(*metrics, compliance_threshold, report_language_compliance)


def rollout_sac(
    env,
    model_path: str,
    max_steps: int,
    compliance_threshold: float,
    report_language_compliance: bool,
):
    model = SAC.load(model_path)

    def act_fn(obs):
        action, _ = model.predict(obs, deterministic=True)
        return action

    metrics = _rollout_steps(env, max_steps, act_fn)
    return _finalize_episode(*metrics, compliance_threshold, report_language_compliance)


def summarize(results: list[dict]) -> dict:
    def rate(key):
        vals = [float(r[key]) for r in results]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    dists = [float(r["min_target_gripper_dist"]) for r in results]
    summary = {
        "n_episodes": len(results),
        "task_success_rate": rate("task_success"),
        "task_alignment_rate": rate("task_alignment"),
        "distractor_lift_rate": rate("distractor_lifted"),
        "min_target_gripper_dist_m": {
            "mean": float(np.mean(dists)),
            "std": float(np.std(dists)),
            "median": float(np.median(dists)),
        },
        "episodes": results,
    }
    if results and "language_compliance" in results[0]:
        summary["language_compliance_rate"] = rate("language_compliance")
    return summary


def eval_condition(
    condition: str,
    n_episodes: int,
    max_steps: int,
    compliance_threshold: float,
    bc_dir: str,
    sac_path: str,
    novel: bool,
    out_dir: str,
    include_proprio: bool = False,
    include_objpose: bool = False,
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
                randomize_layout=True,
                include_proprio=include_proprio,
                include_objpose=include_objpose,
            )
            model, _ = PolicyMLP.load(os.path.join(bc_dir, "cond_a_bc.pt"), map_location=device)
            model.to(device).eval()
            ep_result = rollout_bc(
                env, model, device, max_steps, compliance_threshold, report_language_compliance=False
            )
        elif condition == "b":
            env = make_reach_over_env(
                obs_mode="vision_lang",
                reward_mode="none",
                seed=ep,
                randomize_colors=not novel,
                randomize_layout=True,
                include_proprio=include_proprio,
                include_objpose=include_objpose,
            )
            model, _ = PolicyMLP.load(os.path.join(bc_dir, "cond_b_bc.pt"), map_location=device)
            model.to(device).eval()
            ep_result = rollout_bc(
                env, model, device, max_steps, compliance_threshold, report_language_compliance=True
            )
        elif condition == "c":
            if not os.path.exists(sac_path):
                raise FileNotFoundError(f"SAC checkpoint not found: {sac_path}")
            env = SB3CompatWrapper(
                make_reach_over_env(
                    obs_mode="vision_lang",
                    reward_mode="sac",
                    seed=ep,
                    randomize_colors=not novel,
                    randomize_layout=True,
                    include_proprio=include_proprio,
                    include_objpose=include_objpose,
                )
            )
            ep_result = rollout_sac(
                env, sac_path, max_steps, compliance_threshold, report_language_compliance=True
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
        f"  task_success={summary['task_success_rate']['mean']:.3f} "
        f"task_alignment={summary['task_alignment_rate']['mean']:.3f}"
    )
    if "language_compliance_rate" in summary:
        msg += f" language_compliance={summary['language_compliance_rate']['mean']:.3f}"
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
    parser.add_argument(
        "--proprio",
        action="store_true",
        help="Use gripper-proprioception obs (+3 dims). Checkpoints must be proprio-trained.",
    )
    parser.add_argument(
        "--objpose",
        action="store_true",
        help="Use object-pose obs (+9 dims: gripper + near/far blocks). Checkpoints must be objpose-trained.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    n_episodes = args.n_episodes or cfg["eval"]["n_episodes"]
    compliance_threshold = compliance_threshold_m(cfg)
    max_steps = 500

    conditions = ["a", "b", "c"] if args.condition == "all" else [args.condition]
    for cond in conditions:
        eval_condition(
            cond,
            n_episodes,
            max_steps,
            compliance_threshold,
            args.bc_dir,
            args.sac_path,
            args.novel,
            args.out_dir,
            include_proprio=args.proprio,
            include_objpose=args.objpose,
        )


if __name__ == "__main__":
    main()
