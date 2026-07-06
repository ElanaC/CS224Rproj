"""PyTorch dataset over HDF5 expert demonstrations."""

from __future__ import annotations

import glob
import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from env.clip_encoder import CLIPEncoder
from env.proprio import objpose_feature, proprio_from_eef


class ExpertDemoDataset(Dataset):
    def __init__(
        self,
        demo_dir: str,
        clip_encoder: CLIPEncoder,
        condition: str = "vision_lang",
        episode_indices: list[int] | None = None,
        include_proprio: bool = False,
        include_objpose: bool = False,
    ):
        self.demo_dir = demo_dir
        self.encoder = clip_encoder
        self.condition = condition
        self.include_objpose = bool(include_objpose)
        self.include_proprio = bool(include_proprio) and not self.include_objpose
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
                eef_pos = target_pos = distractor_pos = None
                if self.include_proprio or self.include_objpose:
                    if "eef_pos" not in f:
                        raise KeyError(
                            f"{path} has no 'eef_pos'; re-collect demos with the updated "
                            f"data/collect.py to use proprio/objpose."
                        )
                    eef_pos = f["eef_pos"][:]
                if self.include_objpose:
                    if "target_pos" not in f or "distractor_pos" not in f:
                        raise KeyError(
                            f"{path} has no 'target_pos'/'distractor_pos'; re-collect demos "
                            f"with the updated data/collect.py to use objpose."
                        )
                    target_pos = f["target_pos"][:]
                    distractor_pos = f["distractor_pos"][:]
                z_lang = None
                if self.condition == "vision_lang":
                    z_lang = self.encoder.encode_text(instruction)
                for t in range(len(actions)):
                    if self.condition == "vision":
                        obs = self.encoder.encode_image(images[t])
                    else:
                        z_vis = self.encoder.encode_image(images[t])
                        obs = np.concatenate([z_vis, z_lang])
                    if self.include_objpose:
                        obs = np.concatenate([obs, objpose_feature(eef_pos[t], target_pos[t], distractor_pos[t])])
                    elif self.include_proprio:
                        obs = np.concatenate([obs, proprio_from_eef(eef_pos[t])])
                    self._obs_cache.append(obs.astype(np.float32))
                    self._action_cache.append(actions[t].astype(np.float32))

    def __len__(self):
        return len(self._obs_cache)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self._obs_cache[idx]),
            torch.from_numpy(self._action_cache[idx]),
        )
