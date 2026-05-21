"""PyTorch dataset over HDF5 expert demonstrations."""

from __future__ import annotations

import glob
import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from clip_encoder import CLIPEncoder


class ExpertDemoDataset(Dataset):
    def __init__(
        self,
        demo_dir: str,
        clip_encoder: CLIPEncoder,
        condition: str = "vision_lang",
        episode_indices: list[int] | None = None,
    ):
        self.demo_dir = demo_dir
        self.encoder = clip_encoder
        self.condition = condition
        paths = sorted(glob.glob(os.path.join(demo_dir, "episode_*.h5")))
        if episode_indices is not None:
            paths = [paths[i] for i in episode_indices if i < len(paths)]
        self.paths = paths
        self.samples: list[tuple[int, int]] = []
        self._index_episodes()

    def _index_episodes(self):
        for ep_idx, path in enumerate(self.paths):
            with h5py.File(path, "r") as f:
                n_steps = f["actions"].shape[0]
            for t in range(n_steps):
                self.samples.append((ep_idx, t))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        ep_idx, t = self.samples[idx]
        path = self.paths[ep_idx]
        with h5py.File(path, "r") as f:
            image = f["images"][t]
            action = f["actions"][t]
            instruction = f.attrs["instruction"]

        if self.condition == "vision":
            obs = self.encoder.encode_image(image)
        else:
            z_vis = self.encoder.encode_image(image)
            z_lang = self.encoder.encode_text(instruction)
            obs = np.concatenate([z_vis, z_lang])

        return torch.from_numpy(obs).float(), torch.from_numpy(action).float()
