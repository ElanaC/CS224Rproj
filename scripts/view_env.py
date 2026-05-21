#!/usr/bin/env python3
"""Watch the reach-over scene with random actions (no CLIP, faster startup)."""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env_factory import make_raw_env


def main():
    parser = argparse.ArgumentParser(description="Visualize ReachOverEnv in MuJoCo")
    parser.add_argument("--no-render", action="store_true", help="Disable live viewer")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--target-color", type=str, default="red")
    parser.add_argument("--distractor-color", type=str, default="blue")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    render = not args.no_render

    env = make_raw_env(
        render=render,
        seed=args.seed,
        randomize_colors=False,
        target_color=args.target_color,
        distractor_color=args.distractor_color,
    )
    env.reset()
    print(f"Instruction: {env.instruction}")
    print(
        f"Layout: {env.distractor_color_name} block in front (near robot), "
        f"{env.target_color_name} block behind (reach over to grasp)."
    )
    if render:
        print("MuJoCo window should open. Close it or press Ctrl+C to stop.")

    low, high = env.action_spec
    try:
        for step in range(args.steps):
            action = np.random.uniform(low, high)
            env.step(action)
            if render:
                env.render()
            if env._check_success():
                print(f"Target lifted at step {step}")
                break
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
