import gym
import numpy as np
from gym import spaces

from env.clip_encoder import CLIPEncoder
from env.proprio import PROPRIO_DIM, proprio_from_eef
from env.utils import get_reach_over_env


class VisionOnlyWrapper(gym.Wrapper):
    """Condition A: 512-dim CLIP vision embedding only (+3 proprio if enabled)."""

    def __init__(self, env, clip_encoder: CLIPEncoder, include_proprio: bool = False):
        super().__init__(env)
        self.encoder = clip_encoder
        self.include_proprio = bool(include_proprio)
        dim = 512 + (PROPRIO_DIM if self.include_proprio else 0)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(dim,), dtype=np.float32
        )
        low, high = self.env.action_spec
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def seed(self, seed=None):
        return [seed] if seed is not None else []

    def _process(self, robosuite_obs):
        rgb = np.flipud(robosuite_obs["agentview_image"])
        emb = self.encoder.encode_image(rgb)
        if self.include_proprio:
            eef = get_reach_over_env(self.env).get_gripper_position()
            emb = np.concatenate([emb, proprio_from_eef(eef)]).astype(np.float32)
        return emb

    def reset(self, **kwargs):
        obs = self.env.reset()
        return self._process(obs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._process(obs), reward, done, info
