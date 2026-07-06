#!/usr/bin/env python3
"""Compare Condition A vs B: task alignment and task success."""

from __future__ import annotations

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from env.factory import make_reach_over_env
from eval.rollout import compliance_threshold_m, load_config, rollout_bc, summarize
from policy.mlp import PolicyMLP


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--bc-dir", type=str, default="checkpoints")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    threshold = compliance_threshold_m(cfg)
    os.makedirs(args.out_dir, exist_ok=True)
    summaries = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for cond in ("a", "b"):
        ckpt = os.path.join(args.bc_dir, f"cond_{cond}_bc.pt")
        model, _ = PolicyMLP.load(ckpt, map_location=device)
        model.to(device).eval()
        obs_mode = "vision" if cond == "a" else "vision_lang"
        lang_metric = cond == "b"

        env_results = []
        for ep in range(args.n_episodes):
            env = make_reach_over_env(
                obs_mode=obs_mode,
                reward_mode="none",
                seed=ep,
                randomize_colors=True,
                randomize_layout=True,
            )
            env_results.append(
                rollout_bc(
                    env,
                    model,
                    device,
                    500,
                    threshold,
                    report_language_compliance=lang_metric,
                )
            )
            env.close()
        summaries[cond] = summarize(env_results)

    thresh_cm = threshold * 100
    labels = [
        "Task success\n(lift target)",
        f"Task alignment\n(correct block, <{thresh_cm:.0f}cm)",
        "Distractor lift",
    ]
    keys = ["task_success_rate", "task_alignment_rate", "distractor_lift_rate"]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, cond in enumerate(("a", "b")):
        means = [summaries[cond][k]["mean"] for k in keys]
        stds = [summaries[cond][k]["std"] for k in keys]
        ax.bar(x + (i - 0.5) * width, means, width, yerr=stds, label=f"Condition {cond.upper()}")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title("BC with random layout (A vs B)")
    ax.legend()
    fig.tight_layout()
    plot_path = os.path.join(args.out_dir, "compare_ab.png")
    fig.savefig(plot_path, dpi=150)
    print(f"Saved plot to {plot_path}")

    if "language_compliance_rate" in summaries["b"]:
        fig2, ax2 = plt.subplots(figsize=(4, 4))
        lc = summaries["b"]["language_compliance_rate"]["mean"]
        ax2.bar(["B"], [lc], color="#f58518")
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("Rate")
        ax2.set_title("B language compliance\n(vision+language policy)")
        fig2.tight_layout()
        fig2.savefig(os.path.join(args.out_dir, "compare_ab_language_b.png"), dpi=150)

    json_path = os.path.join(args.out_dir, "compare_ab.json")
    with open(json_path, "w") as f:
        json.dump(
            {"task_alignment_threshold_m": threshold, "a": summaries["a"], "b": summaries["b"]},
            f,
            indent=2,
        )
    print(f"Saved metrics to {json_path}")

    for cond in ("a", "b"):
        s = summaries[cond]
        print(
            f"Condition {cond.upper()}: success={s['task_success_rate']['mean']:.1%} "
            f"task_alignment={s['task_alignment_rate']['mean']:.1%}"
        )
    if "language_compliance_rate" in summaries["b"]:
        print(
            f"Condition B language_compliance: "
            f"{summaries['b']['language_compliance_rate']['mean']:.1%}"
        )


if __name__ == "__main__":
    main()
