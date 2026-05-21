#!/usr/bin/env python3
"""SAC fine-tuning (Condition C) initialized from Condition B BC checkpoint."""

from __future__ import annotations

import argparse
import os
import sys

import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env_factory import make_reach_over_env
from policies.sac_bc_policy import load_bc_into_sac
from wrappers.sb3_compat import SB3CompatWrapper


def load_config(path: str = "configs/default.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-checkpoint", type=str, default="checkpoints/cond_b_bc.pt")
    parser.add_argument("--out-dir", type=str, default="checkpoints/cond_c_sac")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not os.path.exists(args.bc_checkpoint):
        raise FileNotFoundError(f"BC checkpoint not found: {args.bc_checkpoint}")

    sac_cfg = load_config(args.config)["sac"]
    total_timesteps = args.total_timesteps or sac_cfg["total_timesteps"]
    os.makedirs(args.out_dir, exist_ok=True)

    env = SB3CompatWrapper(
        make_reach_over_env(
            obs_mode="vision_lang",
            reward_mode="sac",
            seed=args.seed,
            randomize_colors=True,
        )
    )

    model = SAC(
        "MlpPolicy",
        env,
        verbose=1,
        seed=args.seed,
        learning_rate=sac_cfg["learning_rate"],
        buffer_size=sac_cfg["buffer_size"],
        batch_size=sac_cfg["batch_size"],
        gamma=sac_cfg["gamma"],
        tau=sac_cfg["tau"],
        policy_kwargs=dict(net_arch=dict(pi=[512, 256], qf=[512, 256])),
    )
    load_bc_into_sac(model, args.bc_checkpoint)
    print(f"Initialized SAC actor/critic from {args.bc_checkpoint}")

    checkpoint_cb = CheckpointCallback(
        save_freq=sac_cfg["checkpoint_freq"],
        save_path=args.out_dir,
        name_prefix="sac_reach_over",
    )

    model.learn(total_timesteps=total_timesteps, callback=checkpoint_cb)
    final_path = os.path.join(args.out_dir, "cond_c_sac_final.zip")
    model.save(final_path)
    print(f"SAC training complete. Saved to {final_path}")
    env.close()


if __name__ == "__main__":
    main()
