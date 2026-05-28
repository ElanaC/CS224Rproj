#!/usr/bin/env python3
"""Build A/B/C bar charts from existing cond_*_eval.json files (no rollouts)."""

from __future__ import annotations

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from eval.compare_all import (
    CONDITIONS,
    CONDITION_LABELS,
    _metric_value,
    write_episode_table,
)
from eval.rollout import compliance_threshold_m, load_config

EPISODE_ALIASES = {
    "task_success": ("task_success", "target_success"),
    "task_alignment": ("task_alignment", "target_reach"),
    "distractor_lifted": ("distractor_lifted", "distractor_success"),
    "language_compliance": ("language_compliance", "language_compliant"),
}

SUMMARY_ALIASES = {
    "task_success_rate": ("task_success_rate",),
    "task_alignment_rate": ("task_alignment_rate", "target_reach_rate"),
    "distractor_lift_rate": ("distractor_lift_rate",),
    "language_compliance_rate": ("language_compliance_rate",),
}


def _ep_field(ep: dict, canonical: str):
    for key in EPISODE_ALIASES[canonical]:
        if key in ep:
            return ep[key]
    return None


def normalize_summary(summary: dict) -> dict:
    """Map legacy rollout JSON fields to current metric names."""
    out = dict(summary)
    for canonical, keys in SUMMARY_ALIASES.items():
        if canonical in out:
            continue
        for key in keys:
            if key in out:
                out[canonical] = out[key]
                break

    episodes = []
    for ep in summary.get("episodes", []):
        episodes.append(
            {
                "task_success": _ep_field(ep, "task_success"),
                "task_alignment": _ep_field(ep, "task_alignment"),
                "distractor_lifted": _ep_field(ep, "distractor_lifted"),
                "language_compliance": _ep_field(ep, "language_compliance"),
                "min_target_gripper_dist": ep.get("min_target_gripper_dist"),
            }
        )
    if episodes:
        out["episodes"] = episodes
        for canonical in EPISODE_ALIASES:
            rate_key = f"{canonical}_rate"
            if rate_key not in out and all(ep[canonical] is not None for ep in episodes):
                vals = [float(ep[canonical]) for ep in episodes]
                out[rate_key] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }
    return out


def load_summaries(results_dir: str, tag: str) -> dict:
    summaries = {}
    for cond in CONDITIONS:
        path = os.path.join(results_dir, f"cond_{cond}_{tag}_eval.json")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing eval JSON: {path}")
        with open(path) as f:
            summaries[cond] = normalize_summary(json.load(f))
    return summaries


def plot_compare_all(summaries: dict, threshold: float, out_dir: str, novel: bool) -> None:
    labels = [
        "Task success\n(lift target)",
        f"Task alignment\n(<{threshold * 100:.0f}cm / closer)",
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
        means, stds = [], []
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
    title = "Conditions A vs B vs C" + (" — novel colors" if novel else " — in-distribution")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()

    plot_path = os.path.join(out_dir, "compare_all.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {plot_path}")

    json_path = os.path.join(out_dir, "compare_all.json")
    with open(json_path, "w") as f:
        json.dump(
            {
                "task_alignment_threshold_m": threshold,
                "novel": novel,
                "from_json": True,
                **{c: summaries[c] for c in CONDITIONS},
            },
            f,
            indent=2,
        )
    print(f"Saved metrics to {json_path}")

    table_path = os.path.join(out_dir, "compare_all_episode_table.csv")
    write_episode_table(summaries, table_path)
    print(f"Saved per-episode table to {table_path}")


def plot_compare_bc(summaries: dict, threshold: float, out_dir: str, novel: bool) -> None:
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
        means, stds = [], []
        for k in keys:
            m, s = _metric_value(summaries[cond], k)
            means.append(m)
            stds.append(s)
        ax.bar(
            x + (i - 0.5) * width,
            means,
            width,
            yerr=stds,
            label=f"Condition {cond.upper()}",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title("Condition B (BC) vs C (SAC)" + (" — novel" if novel else " — in-distribution"))
    ax.legend()
    fig.tight_layout()

    plot_path = os.path.join(out_dir, "compare_abc.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {plot_path}")


def plot_compare_ab(summaries: dict, threshold: float, out_dir: str) -> None:
    labels = [
        "Task success\n(lift)",
        f"Task alignment\n(<{threshold * 100:.0f}cm)",
        "Distractor lift",
    ]
    keys = ["task_success_rate", "task_alignment_rate", "distractor_lift_rate"]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, cond in enumerate(("a", "b")):
        means, stds = [], []
        for k in keys:
            m, s = _metric_value(summaries[cond], k)
            means.append(m)
            stds.append(s)
        ax.bar(x + (i - 0.5) * width, means, width, yerr=stds, label=f"Condition {cond.upper()}")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title("Condition A vs B — in-distribution")
    ax.legend()
    fig.tight_layout()

    plot_path = os.path.join(out_dir, "compare_ab.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {plot_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--tag", type=str, default="in_dist", help="e.g. in_dist or novel")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--novel", action="store_true", help="Use tag=novel eval JSON")
    args = parser.parse_args()

    tag = "novel" if args.novel else args.tag
    cfg = load_config(args.config)
    threshold = compliance_threshold_m(cfg)
    os.makedirs(args.results_dir, exist_ok=True)

    summaries = load_summaries(args.results_dir, tag)
    plot_compare_all(summaries, threshold, args.results_dir, args.novel)
    plot_compare_bc(summaries, threshold, args.results_dir, args.novel)
    plot_compare_ab(summaries, threshold, args.results_dir)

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
