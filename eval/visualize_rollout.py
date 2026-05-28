#!/usr/bin/env python3
"""Save rollout camera frames + gripper/action traces (why lift fails)."""

from __future__ import annotations

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from env.factory import make_reach_over_env
from env.utils import get_reach_over_env
from policy.mlp import PolicyMLP

try:
    from stable_baselines3 import SAC
except ImportError:
    SAC = None


def capture_agentview(raw) -> np.ndarray:
    obs = raw._get_observations()
    return np.flipud(np.asarray(obs["agentview_image"]))


def _resolve_conditions(choice: str) -> list[str]:
    if choice == "both":
        return ["a", "b"]
    if choice == "all":
        return ["a", "b", "c"]
    return [choice]


def rollout_and_record(
    condition: str,
    checkpoint: str | None,
    sac_path: str | None,
    seed: int,
    max_steps: int,
    device: torch.device,
    save_dir: str,
    frame_stride: int,
):
    obs_mode = "vision" if condition == "a" else "vision_lang"
    sac_model = None
    bc_model = None
    if condition == "c":
        if SAC is None:
            raise ImportError("stable-baselines3 required for condition C")
        if not sac_path or not os.path.exists(sac_path):
            raise FileNotFoundError(f"SAC checkpoint not found: {sac_path}")
        sac_model = SAC.load(sac_path)
    else:
        if not checkpoint or not os.path.exists(checkpoint):
            raise FileNotFoundError(f"BC checkpoint not found: {checkpoint}")
        bc_model, _ = PolicyMLP.load(checkpoint, map_location=device)
        bc_model.to(device).eval()

    env = make_reach_over_env(
        obs_mode=obs_mode,
        reward_mode="none",
        seed=seed,
        randomize_colors=True,
        randomize_layout=True,
    )
    raw = get_reach_over_env(env)
    os.makedirs(save_dir, exist_ok=True)
    frames_dir = os.path.join(save_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    obs = env.reset()
    trace = []
    min_dist = float("inf")
    min_dist_step = 0
    target_success = False
    distractor_success = False

    def save_frame(step: int, tag: str = ""):
        rgb = capture_agentview(raw)
        name = f"step_{step:04d}{tag}.png"
        Image.fromarray(rgb).save(os.path.join(frames_dir, name))

    save_frame(0, "_start")

    for step in range(max_steps):
        if sac_model is not None:
            action, _ = sac_model.predict(obs, deterministic=True)
        else:
            with torch.no_grad():
                action = bc_model(torch.from_numpy(obs).float().to(device).unsqueeze(0))
                action = action.squeeze(0).cpu().numpy()

        obs, _r, done, _info = env.step(action)

        gripper = raw.get_gripper_position()
        positions = raw.get_object_positions()
        target = positions["target"]
        distractor = positions["distractor"]
        dist_xy = float(np.linalg.norm(gripper[:2] - target[:2]))
        dist_z = float(gripper[2] - target[2])
        dist_distractor = float(np.linalg.norm(gripper[:2] - distractor[:2]))

        if dist_xy < min_dist:
            min_dist = dist_xy
            min_dist_step = step

        if raw._check_distractor_success():
            distractor_success = True
        if raw._check_success():
            target_success = True

        trace.append(
            {
                "step": step,
                "dist_target_xy_m": dist_xy,
                "dist_distractor_xy_m": dist_distractor,
                "gripper_z_m": float(gripper[2]),
                "target_z_m": float(target[2]),
                "gripper_cmd": float(action[6]),
                "action_xyz": action[:3].tolist(),
                "target_lifted": bool(raw._check_success()),
            }
        )

        if step > 0 and step % frame_stride == 0:
            save_frame(step)

        if done or target_success:
            break

    save_frame(min_dist_step, "_closest_to_target")
    save_frame(trace[-1]["step"], "_end")

    # --- trace plot ---
    steps = [t["step"] for t in trace]
    dists = [t["dist_target_xy_m"] * 100 for t in trace]
    grip_z = [t["gripper_z_m"] * 100 for t in trace]
    tgt_z = [t["target_z_m"] * 100 for t in trace]
    grip_cmd = [t["gripper_cmd"] for t in trace]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(steps, dists, color="#4c78a8")
    axes[0].axhline(12, color="gray", ls="--", lw=1, label="12 cm reach threshold")
    axes[0].axvline(min_dist_step, color="orange", ls=":", label=f"closest (step {min_dist_step})")
    axes[0].set_ylabel("Gripper–target xy (cm)")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(
        f"Condition {condition.upper()} | seed={seed} | "
        f"target={raw.target_color_name} distractor={raw.distractor_color_name}"
    )

    axes[1].plot(steps, grip_z, label="gripper z", color="#4c78a8")
    axes[1].plot(steps, tgt_z, label="target top z", color="#f58518", alpha=0.8)
    axes[1].set_ylabel("Height (cm)")
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(steps, grip_cmd, color="#54a24b")
    axes[2].axhline(-1, color="gray", ls="--", lw=0.8, label="open (-1)")
    axes[2].axhline(1, color="gray", ls="-.", lw=0.8, label="close (+1)")
    axes[2].set_ylabel("Gripper cmd (action[6])")
    axes[2].set_xlabel("Step")
    axes[2].legend(loc="upper right", fontsize=8)

    result = "LIFT OK" if target_success else "NO LIFT"
    if distractor_success:
        result += " (distractor lifted)"
    fig.suptitle(f"{result} | min xy dist={min_dist*100:.1f} cm @ step {min_dist_step}", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "trace.png"), dpi=150)
    plt.close(fig)

    # --- montage: start / closest / end ---
    montage_paths = [
        os.path.join(frames_dir, "step_0000_start.png"),
        os.path.join(frames_dir, f"step_{min_dist_step:04d}_closest_to_target.png"),
        os.path.join(frames_dir, f"step_{trace[-1]['step']:04d}_end.png"),
    ]
    imgs = [Image.open(p) for p in montage_paths if os.path.exists(p)]
    if imgs:
        w, h = imgs[0].size
        montage = Image.new("RGB", (w * len(imgs), h))
        for i, im in enumerate(imgs):
            montage.paste(im, (i * w, 0))
        montage.save(os.path.join(save_dir, "montage_start_closest_end.png"))

    summary = {
        "condition": condition,
        "seed": seed,
        "instruction": raw.instruction,
        "target_color": raw.target_color_name,
        "distractor_color": raw.distractor_color_name,
        "target_success": target_success,
        "distractor_success": distractor_success,
        "min_dist_target_xy_m": min_dist,
        "min_dist_step": min_dist_step,
        "n_steps": len(trace),
        "final_gripper_cmd": trace[-1]["gripper_cmd"] if trace else None,
        "mean_gripper_cmd_last_50": float(
            np.mean([t["gripper_cmd"] for t in trace[-50:]])
        )
        if len(trace) >= 50
        else None,
    }
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    env.close()
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Save rollout frames + traces for A/B (BC) or C (SAC)"
    )
    parser.add_argument(
        "--condition",
        choices=["a", "b", "c", "both", "all"],
        default="both",
    )
    parser.add_argument("--episodes", type=str, default="0,1,2,5,10")
    parser.add_argument("--bc-dir", type=str, default="checkpoints")
    parser.add_argument(
        "--sac-path",
        type=str,
        default="checkpoints/cond_c_sac/cond_c_sac_final.zip",
    )
    parser.add_argument("--out-dir", type=str, default="results/rollout_vis")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--frame-stride", type=int, default=100, help="Save camera frame every N steps")
    parser.add_argument("--live", action="store_true", help="Also open MuJoCo live viewer for first episode")
    args = parser.parse_args()

    episode_ids = [int(x.strip()) for x in args.episodes.split(",") if x.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conditions = _resolve_conditions(args.condition)

    if args.live and episode_ids:
        from eval.view_policies import run_bc_episode, run_sac_episode

        cond = conditions[0]
        seed = episode_ids[0]
        print(f"Live viewer: condition {cond}, seed={seed} (match-eval)")
        if cond == "c":
            run_sac_episode(
                args.sac_path,
                render=True,
                seed=seed,
                max_steps=args.max_steps,
                delay=0.02,
                target_color=None,
                distractor_color=None,
                match_eval=True,
            )
        else:
            ckpt = os.path.join(args.bc_dir, f"cond_{cond}_bc.pt")
            run_bc_episode(
                cond,
                ckpt,
                render=True,
                seed=seed,
                max_steps=args.max_steps,
                delay=0.02,
                target_color=None,
                distractor_color=None,
                match_eval=True,
                device=device,
            )

    all_summaries = {}
    for cond in conditions:
        ckpt = None if cond == "c" else os.path.join(args.bc_dir, f"cond_{cond}_bc.pt")
        if ckpt is not None and not os.path.exists(ckpt):
            raise FileNotFoundError(f"Missing {ckpt}")
        if cond == "c" and not os.path.exists(args.sac_path):
            raise FileNotFoundError(f"Missing {args.sac_path}")
        all_summaries[cond] = []
        for ep in episode_ids:
            ep_dir = os.path.join(args.out_dir, f"cond_{cond}", f"ep_{ep:03d}")
            print(f"Recording {cond} episode seed={ep} -> {ep_dir}")
            summary = rollout_and_record(
                cond,
                ckpt,
                args.sac_path if cond == "c" else None,
                ep,
                args.max_steps,
                device,
                ep_dir,
                args.frame_stride,
            )
            all_summaries[cond].append(summary)
            print(
                f"  min_dist={summary['min_dist_target_xy_m']*100:.1f}cm @ step {summary['min_dist_step']} "
                f"lift={summary['target_success']} final_gripper_cmd={summary['final_gripper_cmd']:.2f}"
            )

    index_path = os.path.join(args.out_dir, "index.json")
    with open(index_path, "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nSaved visuals under {args.out_dir}/")
    print("Open per episode: trace.png, montage_start_closest_end.png, frames/")


if __name__ == "__main__":
    main()
