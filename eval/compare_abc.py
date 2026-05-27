#!/usr/bin/env python3
"""Compare B (BC) vs C (SAC): task alignment, language compliance, task success."""

from __future__ import annotations

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from eval.rollout import compliance_threshold_m, eval_condition, load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--bc-dir", type=str, default="checkpoints")
    parser.add_argument("--sac-path", type=str, default="checkpoints/cond_c_sac/cond_c_sac_final.zip")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--novel", action="store_true")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    threshold = compliance_threshold_m(cfg)
    os.makedirs(args.out_dir, exist_ok=True)

    summaries = {
        "b": eval_condition(
            "b",
            args.n_episodes,
            500,
            threshold,
            args.bc_dir,
            args.sac_path,
            args.novel,
            args.out_dir,
        ),
        "c": eval_condition(
            "c",
            args.n_episodes,
            500,
            threshold,
            args.bc_dir,
            args.sac_path,
            args.novel,
            args.out_dir,
        ),
    }

    labels = [
        "Task success\n(lift)",
        "Task alignment\n(correct block)",
        "Language compliance\n(B/C)",
        "Distractor lift",
    ]
    keys = [
        "task_success_rate",
        "task_alignment_rate",
        "language_compliance_rate",
        "distractor_lift_rate",
    ]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, cond in enumerate(("b", "c")):
        means = []
        stds = []
        for k in keys:
            if k in summaries[cond]:
                means.append(summaries[cond][k]["mean"])
                stds.append(summaries[cond][k]["std"])
            else:
                means.append(0.0)
                stds.append(0.0)
        ax.bar(x + (i - 0.5) * width, means, width, yerr=stds, label=f"Condition {cond.upper()}")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    title = "B (BC) vs C (SAC)" + (" — novel colors" if args.novel else " — in-distribution")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    plot_path = os.path.join(args.out_dir, "compare_bc.png")
    fig.savefig(plot_path, dpi=150)
    print(f"Saved plot to {plot_path}")

    json_path = os.path.join(args.out_dir, "compare_bc.json")
    with open(json_path, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"Saved metrics to {json_path}")


if __name__ == "__main__":
    main()
