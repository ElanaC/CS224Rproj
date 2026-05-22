"""Frozen CLIP ViT-B/32 encoders for vision and language embeddings."""

from __future__ import annotations

import clip
import numpy as np
import torch
from PIL import Image


class CLIPEncoder:
    def __init__(self, device: str | None = None, model_name: str = "ViT-B/32"):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()
        self.embed_dim = 512

    @torch.no_grad()
    def encode_image(self, rgb_frame: np.ndarray) -> np.ndarray:
        """rgb_frame: HxWx3 uint8, robosuite images may need flipud before call."""
        pil_img = Image.fromarray(rgb_frame)
        img_tensor = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        z_vis = self.model.encode_image(img_tensor).cpu().numpy().flatten().astype(np.float32)
        norm = np.linalg.norm(z_vis)
        if norm > 0:
            z_vis /= norm
        return z_vis

    @torch.no_grad()
    def encode_text(self, instruction: str) -> np.ndarray:
        tokens = clip.tokenize([instruction]).to(self.device)
        z_lang = self.model.encode_text(tokens).cpu().numpy().flatten().astype(np.float32)
        norm = np.linalg.norm(z_lang)
        if norm > 0:
            z_lang /= norm
        return z_lang

    def encode_robosuite_obs(self, robosuite_obs: dict, instruction: str | None = None) -> np.ndarray:
        rgb = np.flipud(robosuite_obs["agentview_image"])
        z_vis = self.encode_image(rgb)
        if instruction is None:
            return z_vis
        z_lang = self.encode_text(instruction)
        return np.concatenate([z_vis, z_lang])
