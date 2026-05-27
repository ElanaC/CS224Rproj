#!/usr/bin/env python3
"""Live MuJoCo viewer for policies A (BC), B (BC), and C (SAC)."""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
from stable_baselines3 import SAC

from env.factory import make_reach_over_env
from env.utils import get_reach_over_env
from policy.mlp import PolicyMLP


def run_bc_episode(
    condition: str,
    checkpoint: str,
    *,
    render: bool,
    seed: int,
    max_steps: int,
    delay: float,
    target_color: str | None,
    distractor_color: str | None,
    match_eval: bool,
    device: torch.device,
):
    obs_mode = "vision" if condition == "a" else "vision_lang"
    label = "A (vision-only BC)" if condition == "a" else "B (vision+language BC)"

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
        randomize_colors=match_eval,
        randomize_layout=match_eval,
        target_color=None if match_eval else target_color,
        distractor_color=None if match_eval else distractor_color,
    )
    raw = get_reach_over_env(env)

    obs = env.reset()
    if render:
        raw.render()

    print(f"Instruction: {raw.instruction}")
    print(f"Target: {raw.target_color_name} | Distractor: {raw.distractor_color_name}")
    if match_eval:
        print(f"Layout: target_is_far={raw.target_is_far} (same as rollout / compare_all)")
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
                dist = raw.get_gripper_object_distances()["target"]
                print(f"  Step {step}: gripper-target dist={dist:.3f} m")

            if done:
                break
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        env.close()

    _print_episode_result(target_success, distractor_success)


def run_sac_episode(
    sac_path: str,
    *,
    render: bool,
    seed: int,
    max_steps: int,
    delay: float,
    target_color: str | None,
    distractor_color: str | None,
    match_eval: bool,
):
    print(f"\n{'=' * 60}")
    print("Condition C (SAC fine-tuned)")
    print(f"Checkpoint: {sac_path}")
    print(f"{'=' * 60}")

    model = SAC.load(sac_path)

    env = make_reach_over_env(
        render=render,
        obs_mode="vision_lang",
        reward_mode="none",
        seed=seed,
        randomize_colors=match_eval,
        randomize_layout=match_eval,
        target_color=None if match_eval else target_color,
        distractor_color=None if match_eval else distractor_color,
    )
    raw = get_reach_over_env(env)

    obs = env.reset()
    if render:
        raw.render()

    print(f"Instruction: {raw.instruction}")
    print(f"Target: {raw.target_color_name} | Distractor: {raw.distractor_color_name}")
    if match_eval:
        print(f"Layout: target_is_far={raw.target_is_far} (same as rollout / compare_all)")
    print("Close the MuJoCo window or Ctrl+C to stop.\n")

    target_success = False
    distractor_success = False

    try:
        for step in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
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
                dist = raw.get_gripper_object_distances()["target"]
                print(f"  Step {step}: gripper-target dist={dist:.3f} m")

            if done:
                break
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        env.close()

    _print_episode_result(target_success, distractor_success)


def _print_episode_result(target_success: bool, distractor_success: bool) -> None:
    status = "SUCCESS" if target_success else "FAIL"
    if distractor_success:
        status += " (distractor lifted — language neglect)"
    print(f"\nEpisode result: {status}")


def _resolve_conditions(choice: str) -> list[str]:
    if choice == "both":
        return ["a", "b"]
    if choice == "all":
        return ["a", "b", "c"]
    return [choice]


def main():
    parser = argparse.ArgumentParser(description="Watch policies A, B, or C in MuJoCo")
    parser.add_argument(
        "--condition",
        choices=["a", "b", "c", "both", "all"],
        default="all",
        help="a/b/c=one policy; both=a+b; all=a+b+c",
    )
    parser.add_argument("--render", action="store_true", default=True)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--bc-dir", type=str, default="checkpoints")
    parser.add_argument(
        "--sac-path",
        type=str,
        default="checkpoints/cond_c_sac/cond_c_sac_final.zip",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--delay", type=float, default=0.02, help="Pause per step when rendering")
    parser.add_argument("--target-color", type=str, default="red")
    parser.add_argument("--distractor-color", type=str, default="blue")
    parser.add_argument(
        "--match-eval",
        action="store_true",
        help="Random colors + near/far layout from --seed (same as eval.rollout)",
    )
    args = parser.parse_args()

    render = args.render and not args.no_render
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conditions = _resolve_conditions(args.condition)

    bc_checkpoints = {
        "a": os.path.join(args.bc_dir, "cond_a_bc.pt"),
        "b": os.path.join(args.bc_dir, "cond_b_bc.pt"),
    }

    for idx, cond in enumerate(conditions):
        if cond in ("a", "b"):
            ckpt = bc_checkpoints[cond]
            if not os.path.exists(ckpt):
                print(f"Missing checkpoint: {ckpt}")
                print("Train BC first: python -m policy.train_bc")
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
                match_eval=args.match_eval,
                device=device,
            )
        else:
            if not os.path.exists(args.sac_path):
                print(f"Missing SAC checkpoint: {args.sac_path}")
                print("Train SAC first: python -m condition_c.train or modal run modal_train_sac.py")
                sys.exit(1)
            run_sac_episode(
                args.sac_path,
                render=render,
                seed=args.seed,
                max_steps=args.max_steps,
                delay=args.delay,
                target_color=args.target_color,
                distractor_color=args.distractor_color,
                match_eval=args.match_eval,
            )

        if idx < len(conditions) - 1:
            next_cond = conditions[idx + 1].upper()
            input(f"\nPress Enter to continue to Condition {next_cond}...")


if __name__ == "__main__":
    main()
