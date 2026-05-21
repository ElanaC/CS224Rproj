#!/usr/bin/env python3
"""Compare Condition A vs B: language neglect diagnosis."""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.rollout import eval_condition, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--bc-dir", type=str, default="checkpoints")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    summaries = {}
    for cond in ("a", "b"):
        env_results = []
        # Re-use eval logic inline for paired seeds
        from eval.rollout import rollout_bc, load_config
        import torch
        from env_factory import make_reach_over_env
        from models.policy_mlp import PolicyMLP

        cfg = load_config()
        threshold = cfg["eval"]["compliance_dist_threshold"]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = os.path.join(args.bc_dir, f"cond_{cond}_bc.pt")
        model, _ = PolicyMLP.load(ckpt, map_location=device)
        model.to(device).eval()
        obs_mode = "vision" if cond == "a" else "vision_lang"

        for ep in range(args.n_episodes):
            env = make_reach_over_env(obs_mode=obs_mode, reward_mode="none", seed=ep, randomize_colors=True)
            env_results.append(rollout_bc(env, model, device, 500, threshold))
            env.close()
        summaries[cond] = summarize(env_results)

    labels = ["Task Success", "Language Compliance", "Distractor Lift"]
    metrics = ["task_success_rate", "language_compliance_rate", "distractor_lift_rate"]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, cond in enumerate(("a", "b")):
        means = [summaries[cond][m]["mean"] for m in metrics]
        stds = [summaries[cond][m]["std"] for m in metrics]
        ax.bar(x + (i - 0.5) * width, means, width, yerr=stds, label=f"Condition {cond.upper()}")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title("Vision-only vs Vision+Language BC")
    ax.legend()
    fig.tight_layout()

    plot_path = os.path.join(args.out_dir, "compare_ab.png")
    fig.savefig(plot_path, dpi=150)
    print(f"Saved plot to {plot_path}")

    json_path = os.path.join(args.out_dir, "compare_ab.json")
    with open(json_path, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"Saved metrics to {json_path}")


if __name__ == "__main__":
    main()
