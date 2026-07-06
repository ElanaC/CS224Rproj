#!/usr/bin/env python3
"""Train Condition B: vision + language behavior cloning."""

from __future__ import annotations

import argparse
import os



from policy.train_bc import load_config, train_condition  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Condition B — vision+language BC")
    parser.add_argument("--demo-dir", type=str, default="data/expert_demos")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    import torch

    cfg = load_config(args.config)["bc"]
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_condition(
        "vision_lang",
        args.demo_dir,
        os.path.join(args.out_dir, "cond_b_bc.pt"),
        cfg,
        device,
    )


if __name__ == "__main__":
    main()
