#!/usr/bin/env python3
"""CKA between policy vision/language hidden activations across SAC checkpoints."""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from stable_baselines3 import SAC

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clip_encoder import CLIPEncoder
from env_factory import make_reach_over_env
from env_utils import get_reach_over_env
from models.policy_mlp import PolicyMLP


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA between two feature matrices (n_samples x dim)."""
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    hsic = np.linalg.norm(x.T @ y, "fro") ** 2
    norm_x = np.linalg.norm(x.T @ x, "fro")
    norm_y = np.linalg.norm(y.T @ y, "fro")
    if norm_x == 0 or norm_y == 0:
        return 0.0
    return float(hsic / (norm_x * norm_y))


def collect_hidden_pairs(env, model: PolicyMLP, encoder: CLIPEncoder, n_steps: int, device):
    obs = env.reset()
    h_vis_list, h_lang_list = [], []
    instruction = get_reach_over_env(env).instruction

    for _ in range(n_steps):
        with torch.no_grad():
            x = torch.from_numpy(obs).float().to(device).unsqueeze(0)
            h_vis, h_lang = model.hidden_activations(x)
        h_vis_list.append(h_vis.cpu().numpy())
        h_lang_list.append(h_lang.cpu().numpy())

        with torch.no_grad():
            action = model(x).squeeze(0).cpu().numpy()
        obs, _r, done, _ = env.step(action)
        if done:
            break

    return np.concatenate(h_vis_list, axis=0), np.concatenate(h_lang_list, axis=0)


def bc_checkpoint_steps(path: str) -> int:
    match = re.search(r"(\d+)_steps", os.path.basename(path))
    return int(match.group(1)) if match else 0


def load_policy_from_sac(path: str, device) -> PolicyMLP:
    """Map SB3 SAC actor trunk to PolicyMLP for CKA hooks."""
    sac = SAC.load(path, device=device)
    policy = PolicyMLP(input_dim=1024).to(device)
    actor = sac.policy.mlp_extractor.policy_net
    policy.net[0].weight.data.copy_(actor[0].weight.data)
    policy.net[0].bias.data.copy_(actor[0].bias.data)
    policy.net[2].weight.data.copy_(actor[2].weight.data)
    policy.net[2].bias.data.copy_(actor[2].bias.data)
    policy.net[4].weight.data.copy_(sac.policy.action_net.weight.data)
    policy.net[4].bias.data.copy_(sac.policy.action_net.bias.data)
    policy.eval()
    return policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sac-dir", type=str, default="checkpoints/cond_c_sac")
    parser.add_argument("--bc-checkpoint", type=str, default="checkpoints/cond_b_bc.pt")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--n-rollout-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = CLIPEncoder(device=str(device))
    env = make_reach_over_env(obs_mode="vision_lang", reward_mode="none", seed=args.seed)

    checkpoint_paths = sorted(glob.glob(os.path.join(args.sac_dir, "sac_reach_over_*_steps.zip")))
    if not checkpoint_paths and os.path.exists(os.path.join(args.sac_dir, "cond_c_sac_final.zip")):
        checkpoint_paths = [os.path.join(args.sac_dir, "cond_c_sac_final.zip")]

    steps, cka_vals = [], []
    paths_to_eval = [(0, args.bc_checkpoint)] + [
        (bc_checkpoint_steps(p), p) for p in checkpoint_paths
    ]

    for step, ckpt in paths_to_eval:
        if not os.path.exists(ckpt):
            continue
        if ckpt.endswith(".zip"):
            model = load_policy_from_sac(ckpt, device)
        else:
            model, _ = PolicyMLP.load(ckpt, map_location=device)
            model.to(device).eval()

        h_vis, h_lang = collect_hidden_pairs(env, model, encoder, args.n_rollout_steps, device)
        score = linear_cka(h_vis, h_lang)
        steps.append(step)
        cka_vals.append(score)
        print(f"step={step} CKA={score:.4f} ({ckpt})")

    env.close()
    os.makedirs(args.out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, cka_vals, marker="o")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Linear CKA (h_vis, h_lang)")
    ax.set_title("Multimodal alignment during SAC fine-tuning")
    fig.tight_layout()
    plot_path = os.path.join(args.out_dir, "cka_trajectory.png")
    fig.savefig(plot_path, dpi=150)
    print(f"Saved {plot_path}")

    np.savez(
        os.path.join(args.out_dir, "cka_trajectory.npz"),
        steps=np.array(steps),
        cka=np.array(cka_vals),
    )


if __name__ == "__main__":
    main()
