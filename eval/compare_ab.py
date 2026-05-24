#!/usr/bin/env python3
"""Compare Condition A vs B: reach quality and grounding proxies (not lift)."""

from __future__ import annotations

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from env.factory import make_reach_over_env
from eval.rollout import eval_thresholds, load_config, rollout_bc, summarize
from policy.mlp import PolicyMLP


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--bc-dir", type=str, default="checkpoints")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    reach_threshold, lang_threshold = eval_thresholds(cfg)
    os.makedirs(args.out_dir, exist_ok=True)
    summaries = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for cond in ("a", "b"):
        ckpt = os.path.join(args.bc_dir, f"cond_{cond}_bc.pt")
        model, _ = PolicyMLP.load(ckpt, map_location=device)
        model.to(device).eval()
        obs_mode = "vision" if cond == "a" else "vision_lang"
        instr_metric = lang_threshold if cond == "b" else None

        env_results = []
        for ep in range(args.n_episodes):
            env = make_reach_over_env(obs_mode=obs_mode, reward_mode="none", seed=ep, randomize_colors=True)
            env_results.append(
                rollout_bc(env, model, device, 500, reach_threshold, instruction_threshold=instr_metric)
            )
            env.close()
        summaries[cond] = summarize(env_results)

    # --- Plot 1: rates (A and B comparable even when lift success is 0) ---
    reach_cm = reach_threshold * 100
    rate_labels = ["Task success\n(lift target)", f"Target reach\n(<{reach_cm:.0f}cm xy)", "Distractor lift"]
    rate_keys = ["task_success_rate", "target_reach_rate", "distractor_lift_rate"]
    x = np.arange(len(rate_labels))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    ax = axes[0]
    for i, cond in enumerate(("a", "b")):
        means = [summaries[cond][k]["mean"] for k in rate_keys]
        stds = [summaries[cond][k]["std"] for k in rate_keys]
        ax.bar(x + (i - 0.5) * width, means, width, yerr=stds, label=f"Condition {cond.upper()}")

    ax.set_xticks(x)
    ax.set_xticklabels(rate_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title("BC rollout: lift vs reach vs wrong block")
    ax.legend()

    # --- Plot 2: mean gripper–target distance (lower = better reach) ---
    ax = axes[1]
    conds = ["a", "b"]
    dist_cm = [summaries[c]["min_target_gripper_dist_m"]["mean"] * 100 for c in conds]
    dist_std = [summaries[c]["min_target_gripper_dist_m"]["std"] * 100 for c in conds]
    bars = ax.bar(conds, dist_cm, yerr=dist_std, color=["#4c78a8", "#f58518"], capsize=4)
    ax.axhline(reach_threshold * 100, color="gray", linestyle="--", label=f"reach threshold ({reach_threshold*100:.0f} cm)")
    ax.set_ylabel("Mean min gripper–target distance (cm)")
    ax.set_title("Reach quality (BC partially working)")
    ax.legend()
    for bar, val in zip(bars, dist_cm):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.1f}", ha="center", va="bottom", fontsize=10)

    fig.suptitle("Vision-only (A) vs Vision+Language (B)", fontsize=12)
    fig.tight_layout()

    plot_path = os.path.join(args.out_dir, "compare_ab.png")
    fig.savefig(plot_path, dpi=150)
    print(f"Saved plot to {plot_path}")

    fig2, ax2 = plt.subplots(figsize=(4, 4))
    prefs = [summaries[c]["prefers_instructed_block_rate"]["mean"] for c in ("a", "b")]
    ax2.bar(["A", "B"], prefs, color=["#4c78a8", "#f58518"])
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Rate")
    ax2.set_title("Closer to target than distractor\n(grounding proxy, all conditions)")
    fig2.tight_layout()
    proxy_plot = os.path.join(args.out_dir, "compare_ab_grounding.png")
    fig2.savefig(proxy_plot, dpi=150)
    print(f"Saved plot to {proxy_plot}")

    json_path = os.path.join(args.out_dir, "compare_ab.json")
    with open(json_path, "w") as f:
        json.dump(
            {
                "reach_threshold_m": reach_threshold,
                "instruction_following_threshold_m": lang_threshold,
                "a": summaries["a"],
                "b": summaries["b"],
            },
            f,
            indent=2,
        )
    print(f"Saved metrics to {json_path}")

    for cond in ("a", "b"):
        s = summaries[cond]
        print(
            f"Condition {cond.upper()}: lift={s['task_success_rate']['mean']:.1%} "
            f"reach={s['target_reach_rate']['mean']:.1%} "
            f"mean_dist={s['min_target_gripper_dist_m']['mean']*100:.1f}cm "
            f"prefers_target={s['prefers_instructed_block_rate']['mean']:.1%}"
        )
    if "instruction_following_rate" in summaries["b"]:
        print(
            f"Condition B instruction_following (loose): "
            f"{summaries['b']['instruction_following_rate']['mean']:.1%}"
        )


if __name__ == "__main__":
    main()
