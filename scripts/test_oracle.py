#!/usr/bin/env python3
"""Quick oracle success-rate check without saving HDF5."""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env_factory import make_raw_env
from experts.reach_over_oracle import ReachOverOracle


def main():
    parser = argparse.ArgumentParser(description="Test reach-over oracle")
    parser.add_argument("--render", action="store_true", help="Open MuJoCo viewer")
    parser.add_argument("--n-episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0, help="Base seed (episode i uses seed+i)")
    parser.add_argument("--target-color", type=str, default="red")
    parser.add_argument("--distractor-color", type=str, default="blue")
    parser.add_argument("--delay", type=float, default=0.02, help="Seconds between steps when rendering")
    args = parser.parse_args()

    oracle = ReachOverOracle()
    successes = 0

    if args.render:
        print("Rendering enabled. Close the MuJoCo window or Ctrl+C to stop.")
        print(f"Colors: target={args.target_color}, distractor={args.distractor_color}")

    for ep in range(args.n_episodes):
        env = make_raw_env(
            render=args.render,
            seed=args.seed + ep,
            randomize_colors=False,
            target_color=args.target_color,
            distractor_color=args.distractor_color,
        )
        oracle.reset()
        env.reset()
        if args.render:
            env.render()
            print(f"\n--- Episode {ep} | {env.instruction} | phase={oracle.phase.name} ---")

        ok = False
        for step in range(args.max_steps):
            action = oracle.get_action(env)
            env.step(action)
            if args.render:
                env.render()
                if step % 20 == 0:
                    print(f"  step {step}: phase={oracle.phase.name}")
                time.sleep(args.delay)
            if env._check_success():
                ok = True
                if args.render:
                    print(f"  SUCCESS at step {step}")
                break

        successes += int(ok)
        env.close()
        if not args.render:
            print(f"ep {ep}: {'OK' if ok else 'FAIL'} (final phase: {oracle.phase.name})")

    print(f"\nSuccess: {successes}/{args.n_episodes} ({100 * successes / max(args.n_episodes, 1):.0f}%)")


if __name__ == "__main__":
    main()
