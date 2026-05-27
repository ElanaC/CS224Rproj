#!/usr/bin/env python3
"""SAC fine-tuning (Condition C) initialized from Condition B BC checkpoint."""

from __future__ import annotations

import argparse
import os
import shutil

import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback



from env.factory import make_reach_over_env
from condition_c.sac_init import load_bc_into_sac
from env.wrappers.sb3_compat import SB3CompatWrapper


def load_config(path: str = "configs/default.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def clear_out_dir(path: str) -> None:
    """Remove checkpoint files inside path without deleting mount points / symlinks."""
    if not os.path.isdir(path):
        if os.path.isfile(path) or os.path.islink(path):
            os.remove(path)
        return
    for name in os.listdir(path):
        entry = os.path.join(path, name)
        if os.path.isdir(entry) and not os.path.islink(entry):
            shutil.rmtree(entry)
        else:
            os.remove(entry)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-checkpoint", type=str, default="checkpoints/cond_b_bc.pt")
    parser.add_argument("--out-dir", type=str, default="checkpoints/cond_c_sac")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Delete out-dir before training (replaces old SAC checkpoints)",
    )
    parser.add_argument(
        "--eval-after",
        action="store_true",
        help="Run 50-episode in-distribution rollout eval for C after training",
    )
    args = parser.parse_args()

    if not os.path.exists(args.bc_checkpoint):
        raise FileNotFoundError(f"BC checkpoint not found: {args.bc_checkpoint}")

    if args.replace and os.path.exists(args.out_dir):
        print(f"Clearing existing SAC checkpoints in {args.out_dir}")
        clear_out_dir(args.out_dir)

    sac_cfg = load_config(args.config)["sac"]
    total_timesteps = args.total_timesteps or sac_cfg["total_timesteps"]
    reward_cfg = sac_cfg.get("reward", {})
    os.makedirs(args.out_dir, exist_ok=True)

    print(
        f"SAC: {total_timesteps} steps, checkpoints every {sac_cfg['checkpoint_freq']}, "
        f"reward sparse + shaped (distance_scale={reward_cfg.get('distance_scale', 2.0)})"
    )

    env = SB3CompatWrapper(
        make_reach_over_env(
            obs_mode="vision_lang",
            reward_mode="sac",
            seed=args.seed,
            randomize_colors=True,
            randomize_layout=True,
            sac_reward=reward_cfg,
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

    if args.eval_after:
        from eval.rollout import compliance_threshold_m, eval_condition, load_config as load_eval_config

        eval_cfg = load_eval_config(args.config)
        n_episodes = eval_cfg["eval"]["n_episodes"]
        print(f"Post-train eval: {n_episodes} episodes (condition C)")
        eval_condition(
            "c",
            n_episodes,
            eval_cfg["oracle"]["max_steps"],
            compliance_threshold_m(eval_cfg),
            os.path.dirname(args.bc_checkpoint) or "checkpoints",
            final_path,
            novel=False,
            out_dir="results",
        )


if __name__ == "__main__":
    main()
