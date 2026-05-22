"""PyTorch dataset over HDF5 expert demonstrations."""

from __future__ import annotations

import glob
import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from env.clip_encoder import CLIPEncoder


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
        # Prefer successful expert trajectories only
        successful = []
        for path in paths:
            with h5py.File(path, "r") as f:
                if int(f.attrs.get("success", 0)) == 1:
                    successful.append(path)
        self.paths = successful if successful else paths
        if not self.paths:
            raise FileNotFoundError(f"No demos found in {demo_dir}")
        self._obs_cache: list[np.ndarray] = []
        self._action_cache: list[np.ndarray] = []
        self._build_cache()

    def _build_cache(self):
        from tqdm import tqdm

        for path in tqdm(self.paths, desc=f"Encoding demos ({self.condition})"):
            with h5py.File(path, "r") as f:
                images = f["images"]
                actions = f["actions"][:]
                instruction = f.attrs["instruction"]
                z_lang = None
                if self.condition == "vision_lang":
                    z_lang = self.encoder.encode_text(instruction)
                for t in range(len(actions)):
                    if self.condition == "vision":
                        obs = self.encoder.encode_image(images[t])
                    else:
                        z_vis = self.encoder.encode_image(images[t])
                        obs = np.concatenate([z_vis, z_lang])
                    self._obs_cache.append(obs.astype(np.float32))
                    self._action_cache.append(actions[t].astype(np.float32))

    def __len__(self):
        return len(self._obs_cache)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self._obs_cache[idx]),
            torch.from_numpy(self._action_cache[idx]),
        )
