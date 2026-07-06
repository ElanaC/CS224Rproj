#!/usr/bin/env python3
"""
Condition C v2 entrypoint: SAC fine-tune from BC with full init, BC regularization,
demo-mixed replay, and lift-aware shaped reward.

Usage:
  python -m condition_c_v2.train \
      --bc-checkpoint checkpoints/cond_b_bc.pt \
      --out-dir checkpoints/cond_c_sac_v2 \
      --replace --eval-after

  modal run modal_train_sac_v2.py

After training, saves:
  - <out_dir>/cond_c_sac_v2_final.zip   (BCRegularizedSAC; loadable with SAC.load
                                         because BC state is excluded from save)

Pass --write-eval-alias to also copy the final to checkpoints/cond_c_sac/cond_c_sac_final.zip
so `python -m eval.rollout --condition c` picks v2 up without arg changes. Default off
to preserve the v1 checkpoint.

To evaluate v2 directly without overwriting v1 results, pass
  --sac-path checkpoints/cond_c_sac_v2/cond_c_sac_v2_final.zip
to eval/rollout.py, or use --eval-after which writes results/cond_c_v2_in_dist_eval.json.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import yaml
from stable_baselines3.common.callbacks import CheckpointCallback

from condition_c_v2.replay import (
    MixedReplayBuffer,
    build_demo_buffer,
    load_demo_buffer,
    save_demo_buffer,
)
from condition_c_v2.policies import LayerNormSACPolicy
from condition_c_v2.sac_bc import BCRegularizedSAC
from condition_c_v2.sac_init import init_sac_from_bc
from data.oracle import ReachOverOracle
from env.factory import make_reach_over_env
from env.wrappers.sb3_compat import SB3CompatWrapper


def load_config(path: str = "configs/sac_v2.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def clear_out_dir(path: str) -> None:
    """Wipe `path` if it exists, then recreate the directory empty."""
    if os.path.exists(path) or os.path.islink(path):
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    os.makedirs(path, exist_ok=True)


def make_training_env(cfg: dict, seed: int, include_proprio: bool = False,
                      include_objpose: bool = False):
    env_cfg = cfg["sac_v2"]["env"]
    reward_cfg = cfg["sac_v2"]["reward"]
    horizon = int(env_cfg.get("horizon", 300))
    return SB3CompatWrapper(
        make_reach_over_env(
            obs_mode="vision_lang",
            reward_mode="sac_v2",
            seed=seed,
            randomize_colors=bool(env_cfg.get("randomize_colors", True)),
            randomize_layout=bool(env_cfg.get("randomize_layout", True)),
            horizon=horizon,
            sac_reward=reward_cfg,
            include_proprio=include_proprio,
            include_objpose=include_objpose,
        )
    )


def pretrain_actor_bc(model, demo_buffer, *, steps: int, batch_size: int, log_every: int = 1000) -> None:
    """Supervised BC pretrain of the SAC actor on the oracle demo buffer.

    Minimizes MSE(tanh(actor_mu(obs)), demo_action) so the actor starts as the lifting
    oracle. Touches only the actor optimizer; the critic and replay buffers are untouched.
    """
    import torch as th
    from torch.nn import functional as F

    model.policy.set_training_mode(True)
    opt = model.actor.optimizer
    print(f"Actor BC pretrain: {steps} supervised steps on the oracle demo buffer", flush=True)
    for i in range(steps):
        batch = demo_buffer.sample(batch_size, env=model._vec_normalize_env)
        mean_actions, _log_std, _kwargs = model.actor.get_action_dist_params(batch.observations)
        pred = th.tanh(mean_actions)
        loss = F.mse_loss(pred, batch.actions)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % log_every == 0 or i == steps - 1:
            print(f"  actor BC pretrain {i + 1}/{steps}: mse={loss.item():.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-checkpoint", type=str, default="checkpoints/cond_b_bc.pt")
    parser.add_argument("--out-dir", type=str, default="checkpoints/cond_c_sac_v2")
    parser.add_argument("--config", type=str, default="configs/sac_v2.yaml")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--demo-cache",
        type=str,
        default=None,
        help="Override demo buffer cache path. If file exists it is loaded; otherwise built and saved.",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Delete out-dir contents before training",
    )
    parser.add_argument(
        "--eval-after",
        action="store_true",
        help="Run an in-distribution rollout eval for v2 checkpoint after training",
    )
    parser.add_argument(
        "--proprio",
        action="store_true",
        help="Append gripper proprioception (+3 dims) to the obs. The BC checkpoint must "
             "have been trained with --proprio so the actor/critic input dims match.",
    )
    parser.add_argument(
        "--objpose",
        action="store_true",
        help="Append gripper + near/far block xyz (+9 dims) to the obs. BC checkpoint must "
             "have been trained with --objpose so dims match. Takes precedence over --proprio.",
    )
    parser.add_argument(
        "--write-eval-alias",
        action="store_true",
        help="Copy final v2 checkpoint to checkpoints/cond_c_sac/cond_c_sac_final.zip so "
             "existing eval scripts pick it up. Off by default to preserve v1 checkpoints.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.bc_checkpoint):
        raise FileNotFoundError(f"BC checkpoint not found: {args.bc_checkpoint}")

    cfg = load_config(args.config)
    sac_cfg = cfg["sac_v2"]
    total_timesteps = args.total_timesteps or int(sac_cfg["total_timesteps"])

    if args.replace and os.path.exists(args.out_dir):
        print(f"Clearing existing checkpoints in {args.out_dir}")
        clear_out_dir(args.out_dir)
    else:
        os.makedirs(args.out_dir, exist_ok=True)

    print(
        f"SAC v2: {total_timesteps} steps, "
        f"horizon={sac_cfg['env'].get('horizon', 300)}, "
        f"bc_coef={sac_cfg['bc']['coef']} -> 0 over {sac_cfg['bc']['decay_steps']} updates, "
        f"actor_warmup={sac_cfg['bc']['actor_warmup_steps']}"
    )

    env = make_training_env(cfg, args.seed, include_proprio=args.proprio, include_objpose=args.objpose)

    # --- Build SAC first (it converts gym->gymnasium spaces; demo buffer needs the
    # converted spaces because SB3 2.8's ReplayBuffer rejects legacy gym.spaces.Box). ---
    model = BCRegularizedSAC(
        LayerNormSACPolicy,  # LayerNorm-regularized critic — see condition_c_v2/policies.py
        env,
        verbose=1,
        seed=args.seed,
        learning_rate=float(sac_cfg["learning_rate"]),
        buffer_size=int(sac_cfg["buffer_size"]),
        batch_size=int(sac_cfg["batch_size"]),
        gamma=float(sac_cfg["gamma"]),
        tau=float(sac_cfg["tau"]),
        learning_starts=int(sac_cfg["learning_starts"]),
        ent_coef=sac_cfg["ent_coef"],
        target_entropy=float(sac_cfg["target_entropy"]),
        gradient_steps=int(sac_cfg.get("gradient_steps", 1)),
        train_freq=int(sac_cfg.get("train_freq", 1)),
        policy_kwargs=dict(net_arch=dict(pi=[512, 256], qf=[512, 256])),
        demo_buffer=None,  # set below after we build it
        bc_coef=float(sac_cfg["bc"]["coef"]),
        bc_decay_steps=int(sac_cfg["bc"]["decay_steps"]),
        bc_batch_size=int(sac_cfg["bc"]["batch_size"]),
        actor_warmup_steps=int(sac_cfg["bc"]["actor_warmup_steps"]),
        bc_coef_floor=float(sac_cfg["bc"].get("coef_floor", 0.0)),
        bc_normalize_q=bool(sac_cfg["bc"].get("normalize_q", False)),
        bc_q_alpha=float(sac_cfg["bc"].get("q_alpha", 1.0)),
    )

    # --- Demo buffer (cache to disk so repeated runs skip the oracle pass) ---
    demo_cfg = sac_cfg["demo"]
    demo_path = (
        args.demo_cache
        or demo_cfg.get("cache_path")
        or os.path.join(args.out_dir, "demo_buffer.pkl")
    )

    if os.path.exists(demo_path):
        print(f"Loading cached demo buffer from {demo_path}")
        demo_buffer = load_demo_buffer(demo_path)
    else:
        print(
            f"Building demo buffer: {demo_cfg['n_episodes']} oracle rollouts "
            f"(only_successful={demo_cfg['only_successful']}, max_steps={sac_cfg['env'].get('horizon', 300)})"
        )
        oracle = ReachOverOracle(
            pos_gain=cfg["oracle"]["pos_gain"],
            gripper_open=cfg["oracle"]["gripper_open"],
            gripper_close=cfg["oracle"]["gripper_close"],
        )
        demo_buffer = build_demo_buffer(
            env,
            oracle,
            n_episodes=int(demo_cfg["n_episodes"]),
            max_steps=int(sac_cfg["env"].get("horizon", 300)),
            only_successful=bool(demo_cfg["only_successful"]),
            obs_space=model.observation_space,
            action_space=model.action_space,
            device="cpu",
        )
        save_demo_buffer(demo_buffer, demo_path)
        print(f"Saved demo buffer to {demo_path}")

    # Demo buffer storage is built/cached on CPU, but SB3's online buffer samples on
    # the model device. Align the demo buffer so MixedReplayBuffer's torch.cat(online,
    # demo) and the BC loss (vs the on-device actor output) don't hit a device mismatch
    # when training on GPU.
    demo_buffer.device = model.device

    model.demo_buffer = demo_buffer

    # --- BC -> SAC initialization (actor mu/log_std + optional critic warm-init) ---
    init_summary = init_sac_from_bc(
        model,
        args.bc_checkpoint,
        log_std_init=float(sac_cfg["init"]["log_std_init"]),
        init_critic=bool(sac_cfg["init"]["init_critic_from_bc"]),
    )
    print("BC init summary:")
    for k, v in init_summary.items():
        print(f"  {k}: {v}")

    # --- Actor-from-oracle BC pretrain ---
    # The actor inits from cond_b, which reaches but never lifts. Reward shaping + the
    # online BC regularizer got the policy to ground/approach the right block (alignment
    # ~0.7) but it never consolidated the grasp+lift (covariate shift: it matches the
    # oracle on demo states yet its own rollouts drift off-manifold). Pretrain the actor
    # with pure supervised regression to the oracle BEFORE RL starts, so it begins from a
    # lifting policy (and the gripper head is driven hard toward full close), instead of
    # spending early RL escaping cond_b's reach-and-hover basin.
    pretrain_steps = int(sac_cfg["bc"].get("pretrain_steps", 0))
    if pretrain_steps > 0:
        pretrain_actor_bc(
            model,
            demo_buffer,
            steps=pretrain_steps,
            batch_size=int(sac_cfg["bc"]["batch_size"]),
        )

    # --- Mixed replay buffer (50/50 demo + online) ---
    online = model.replay_buffer
    model.replay_buffer = MixedReplayBuffer(
        online_buffer=online,
        demo_buffer=demo_buffer,
        demo_fraction=float(demo_cfg["fraction"]),
    )

    # --- Train ---
    checkpoint_cb = CheckpointCallback(
        save_freq=int(sac_cfg["checkpoint_freq"]),
        save_path=args.out_dir,
        name_prefix="sac_v2_reach_over",
    )
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_cb)

    final_path = os.path.join(args.out_dir, "cond_c_sac_v2_final.zip")
    model.save(final_path)
    print(f"v2 training complete. Saved {final_path}")
    env.close()

    if args.write_eval_alias:
        alias_dir = "checkpoints/cond_c_sac"
        os.makedirs(alias_dir, exist_ok=True)
        alias_path = os.path.join(alias_dir, "cond_c_sac_final.zip")
        shutil.copy2(final_path, alias_path)
        print(f"Eval alias written: {alias_path}")

    if args.eval_after:
        run_v2_eval(
            sac_path=final_path,
            bc_dir=os.path.dirname(args.bc_checkpoint) or "checkpoints",
            eval_cfg=cfg,
            include_proprio=args.proprio,
            include_objpose=args.objpose,
        )


def run_v2_eval(sac_path: str, bc_dir: str, eval_cfg: dict, include_proprio: bool = False,
                include_objpose: bool = False) -> None:
    """Run a v2 in-distribution rollout eval; writes results/cond_c_v2_in_dist_eval.json.

    Wraps eval/rollout.eval_condition with a temp out_dir so v1's
    results/cond_c_in_dist_eval.json is preserved. Final v2 result lives at
    results/cond_c_v2_in_dist_eval.json.
    """
    from eval.rollout import compliance_threshold_m, eval_condition

    n_episodes = int(eval_cfg["eval"]["n_episodes"])
    max_steps = int(eval_cfg["oracle"]["max_steps"])
    threshold = compliance_threshold_m(eval_cfg)

    tmp_dir = Path("results/_v2_eval_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f"Post-train eval (v2 checkpoint): {n_episodes} episodes")
    eval_condition(
        "c",
        n_episodes,
        max_steps,
        threshold,
        bc_dir,
        sac_path,
        novel=False,
        out_dir=str(tmp_dir),
        include_proprio=include_proprio,
        include_objpose=include_objpose,
    )
    src = tmp_dir / "cond_c_in_dist_eval.json"
    dst = Path("results/cond_c_v2_in_dist_eval.json")
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        print(f"v2 eval results: {dst}")
    shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
