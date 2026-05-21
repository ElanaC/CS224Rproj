#!/usr/bin/env python3
"""Visualize BC policies: Condition A (vision-only) and B (vision+language)."""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env_factory import make_reach_over_env
from env_utils import get_reach_over_env
from models.policy_mlp import PolicyMLP


def run_bc_episode(
    condition: str,
    checkpoint: str,
    *,
    render: bool,
    seed: int,
    max_steps: int,
    delay: float,
    target_color: str,
    distractor_color: str,
    device: torch.device,
):
    obs_mode = "vision" if condition == "a" else "vision_lang"
    label = "A (vision-only)" if condition == "a" else "B (vision+language)"

    print(f"\n{'=' * 60}")
    print(f"Condition {label}")
    print(f"Checkpoint: {checkpoint}")
    print(f"{'=' * 60}")

    model, _meta = PolicyMLP.load(checkpoint, map_location=device)
    model.to(device).eval()

    env = make_reach_over_env(
        render=render,
        obs_mode=obs_mode,
        reward_mode="none",
        seed=seed,
        randomize_colors=False,
        target_color=target_color,
        distractor_color=distractor_color,
    )
    raw = get_reach_over_env(env)

    obs = env.reset()
    if render:
        raw.render()

    print(f"Instruction: {raw.instruction}")
    print(f"Target: {raw.target_color_name} | Distractor: {raw.distractor_color_name}")
    print("Close the MuJoCo window or Ctrl+C to stop.\n")

    target_success = False
    distractor_success = False

    try:
        for step in range(max_steps):
            with torch.no_grad():
                action = model(torch.from_numpy(obs).float().to(device).unsqueeze(0))
                action = action.squeeze(0).cpu().numpy()

            obs, _reward, done, _info = env.step(action)

            if render:
                raw.render()
            if render and delay > 0:
                time.sleep(delay)

            if raw._check_distractor_success():
                distractor_success = True
            if raw._check_success():
                target_success = True
                print(f"  Step {step}: target lifted (success)")
                break

            if step % 50 == 0:
                eef = raw.get_gripper_position()
                tgt = raw.get_object_positions()["target"]
                dist = float(((eef[:2] - tgt[:2]) ** 2).sum() ** 0.5)
                print(f"  Step {step}: gripper-target dist={dist:.3f} m")

            if done:
                break
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        env.close()

    status = "SUCCESS" if target_success else "FAIL"
    if distractor_success:
        status += " (distractor lifted — language neglect)"
    print(f"\nEpisode result: {status}")


def main():
    parser = argparse.ArgumentParser(description="Watch BC policies A and B in MuJoCo")
    parser.add_argument(
        "--condition",
        choices=["a", "b", "both"],
        default="both",
        help="A=vision-only, B=vision+language",
    )
    parser.add_argument("--render", action="store_true", default=True)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--bc-dir", type=str, default="checkpoints")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--delay", type=float, default=0.02, help="Pause per step when rendering")
    parser.add_argument("--target-color", type=str, default="red")
    parser.add_argument("--distractor-color", type=str, default="blue")
    args = parser.parse_args()

    render = args.render and not args.no_render
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bc_dir = args.bc_dir

    conditions = ["a", "b"] if args.condition == "both" else [args.condition]
    checkpoints = {
        "a": os.path.join(bc_dir, "cond_a_bc.pt"),
        "b": os.path.join(bc_dir, "cond_b_bc.pt"),
    }

    for cond in conditions:
        ckpt = checkpoints[cond]
        if not os.path.exists(ckpt):
            print(f"Missing checkpoint: {ckpt}")
            print("Train BC first: python train_bc.py")
            sys.exit(1)
        run_bc_episode(
            cond,
            ckpt,
            render=render,
            seed=args.seed,
            max_steps=args.max_steps,
            delay=args.delay,
            target_color=args.target_color,
            distractor_color=args.distractor_color,
            device=device,
        )
        if len(conditions) > 1 and cond == "a":
            input("\nPress Enter to continue to Condition B...")


if __name__ == "__main__":
    main()
