#!/usr/bin/env python3
"""Behavior cloning for Condition A (vision) and Condition B (vision+language)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, random_split
from tqdm import trange

from env.clip_encoder import CLIPEncoder
from data.dataset import ExpertDemoDataset
from policy.mlp import PolicyMLP


def load_config(path: str = "configs/default.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def train_condition(
    condition: str,
    demo_dir: str,
    out_path: str,
    cfg: dict,
    device: torch.device,
    include_proprio: bool = False,
    include_objpose: bool = False,
):
    from env.proprio import OBJPOSE_DIM, PROPRIO_DIM

    extra = OBJPOSE_DIM if include_objpose else (PROPRIO_DIM if include_proprio else 0)
    input_dim = (512 if condition == "vision" else 1024) + extra
    encoder = CLIPEncoder(device=str(device))
    dataset = ExpertDemoDataset(
        demo_dir, encoder, condition=condition,
        include_proprio=include_proprio, include_objpose=include_objpose,
    )

    n_val = max(1, int(0.1 * len(dataset)))
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(0)
    )

    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_set, batch_size=cfg["batch_size"])

    model = PolicyMLP(input_dim=input_dim).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    best_val = float("inf")
    for epoch in trange(cfg["epochs"], desc=f"BC {condition}", unit="epoch"):
        model.train()
        train_loss = 0.0
        for obs, action in train_loader:
            obs, action = obs.to(device), action.to(device)
            pred = model(obs)
            loss = F.huber_loss(pred, action, delta=cfg.get("huber_delta", 1.0))
            optim.zero_grad()
            loss.backward()
            optim.step()
            train_loss += loss.item() * obs.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for obs, action in val_loader:
                obs, action = obs.to(device), action.to(device)
                pred = model(obs)
                val_loss += F.huber_loss(pred, action, delta=cfg.get("huber_delta", 1.0)).item() * obs.size(0)
        val_loss /= len(val_loader.dataset)

        print(f"[{condition}] epoch {epoch+1}/{cfg['epochs']} train={train_loss:.5f} val={val_loss:.5f}")
        if val_loss < best_val:
            best_val = val_loss
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            model.save(out_path, condition=condition, extra={"best_val_loss": best_val})

    print(f"Saved {condition} BC checkpoint to {out_path} (best val={best_val:.5f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=["vision", "vision_lang", "both"], default="both")
    parser.add_argument("--demo-dir", type=str, default="data/expert_demos")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--log-file",
        type=str,
        default="data/train_bc_log.txt",
        help="Append training log here (overwritten each run unless --append-log)",
    )
    parser.add_argument(
        "--append-log",
        action="store_true",
        help="Append to log-file instead of replacing it",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Delete existing BC checkpoints in out-dir before training",
    )
    parser.add_argument(
        "--proprio",
        action="store_true",
        help="Append table-relative gripper position (+3 dims) to the obs (needs eef_pos in demos)",
    )
    parser.add_argument(
        "--objpose",
        action="store_true",
        help="Append gripper + near/far block xyz (+9 dims); needs eef_pos/target_pos/distractor_pos in demos",
    )
    args = parser.parse_args()

    if args.replace and os.path.isdir(args.out_dir):
        for name in ("cond_a_bc.pt", "cond_b_bc.pt"):
            path = os.path.join(args.out_dir, name)
            if os.path.isfile(path):
                print(f"Removing old checkpoint {path}")
                os.remove(path)

    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_mode = "a" if args.append_log else "w"
    log_f = open(log_path, log_mode, encoding="utf-8")

    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()

        def flush(self):
            for s in self.streams:
                s.flush()

    sys.stdout = Tee(sys.__stdout__, log_f)
    if not args.append_log:
        print(f"# BC training log — overwrites {log_path}")

    cfg = load_config(args.config)["bc"]
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.condition in ("vision", "both"):
        train_condition(
            "vision",
            args.demo_dir,
            os.path.join(args.out_dir, "cond_a_bc.pt"),
            cfg,
            device,
            include_proprio=args.proprio,
            include_objpose=args.objpose,
        )
    if args.condition in ("vision_lang", "both"):
        train_condition(
            "vision_lang",
            args.demo_dir,
            os.path.join(args.out_dir, "cond_b_bc.pt"),
            cfg,
            device,
            include_proprio=args.proprio,
            include_objpose=args.objpose,
        )


if __name__ == "__main__":
    main()
