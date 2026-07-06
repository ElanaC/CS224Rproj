#!/usr/bin/env python3
"""Compare Conditions A, B, and C on the same metrics and bar chart."""

from __future__ import annotations

import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from eval.rollout import compliance_threshold_m, eval_condition, load_config

CONDITIONS = ("a", "b", "c")
CONDITION_LABELS = {
    "a": "A (BC vision)",
    "b": "B (BC vision+lang)",
    "c": "C (SAC)",
}


def _metric_value(summary: dict, key: str) -> tuple[float, float]:
    if key not in summary:
        return 0.0, 0.0
    return summary[key]["mean"], summary[key]["std"]


def write_episode_table(summaries: dict, path: str) -> None:
    rows = []
    for cond in CONDITIONS:
        for ep_idx, ep in enumerate(summaries[cond].get("episodes", [])):
            rows.append(
                {
                    "condition": cond.upper(),
                    "episode": ep_idx,
                    "task_success": ep.get("task_success"),
                    "task_alignment": ep.get("task_alignment"),
                    "distractor_lifted": ep.get("distractor_lifted"),
                    "language_compliance": ep.get("language_compliance", ""),
                    "min_target_gripper_dist_m": ep.get("min_target_gripper_dist"),
                }
            )
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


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

    summaries = {}
    for cond in CONDITIONS:
        summaries[cond] = eval_condition(
            cond,
            args.n_episodes,
            cfg["oracle"]["max_steps"],
            threshold,
            args.bc_dir,
            args.sac_path,
            args.novel,
            args.out_dir,
        )

    thresh_cm = threshold * 100
    labels = [
        "Task success\n(lift target)",
        f"Task alignment\n(<{thresh_cm:.0f}cm / closer)",
        "Language compliance\n(B/C only)",
        "Distractor lift",
    ]
    keys = [
        "task_success_rate",
        "task_alignment_rate",
        "language_compliance_rate",
        "distractor_lift_rate",
    ]
    x = np.arange(len(labels))
    width = 0.25
    colors = {"a": "#4c78a8", "b": "#f58518", "c": "#54a24b"}

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, cond in enumerate(CONDITIONS):
        means = []
        stds = []
        for k in keys:
            m, s = _metric_value(summaries[cond], k)
            means.append(m)
            stds.append(s)
        offset = (i - 1) * width
        ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            label=CONDITION_LABELS[cond],
            color=colors[cond],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    title = "Conditions A vs B vs C" + (" — novel colors" if args.novel else " — in-distribution")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()

    plot_path = os.path.join(args.out_dir, "compare_all.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {plot_path}")

    json_path = os.path.join(args.out_dir, "compare_all.json")
    with open(json_path, "w") as f:
        json.dump(
            {
                "task_alignment_threshold_m": threshold,
                "novel": args.novel,
                **{c: summaries[c] for c in CONDITIONS},
            },
            f,
            indent=2,
        )
    print(f"Saved metrics to {json_path}")

    table_path = os.path.join(args.out_dir, "compare_all_episode_table.csv")
    write_episode_table(summaries, table_path)
    print(f"Saved per-episode table to {table_path}")

    for cond in CONDITIONS:
        s = summaries[cond]
        line = (
            f"{CONDITION_LABELS[cond]}: success={s['task_success_rate']['mean']:.1%} "
            f"alignment={s['task_alignment_rate']['mean']:.1%}"
        )
        if "language_compliance_rate" in s:
            line += f" lang={s['language_compliance_rate']['mean']:.1%}"
        print(line)


if __name__ == "__main__":
    main()
