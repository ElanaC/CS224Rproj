import gym
import numpy as np
from gym import spaces

from env.clip_encoder import CLIPEncoder


class VisionOnlyWrapper(gym.Wrapper):
    """Condition A: 512-dim CLIP vision embedding only."""

    def __init__(self, env, clip_encoder: CLIPEncoder):
        super().__init__(env)
        self.encoder = clip_encoder
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(512,), dtype=np.float32
        )
        low, high = self.env.action_spec
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def seed(self, seed=None):
        return [seed] if seed is not None else []

    def _process(self, robosuite_obs):
        rgb = np.flipud(robosuite_obs["agentview_image"])
        return self.encoder.encode_image(rgb)

    def reset(self, **kwargs):
        obs = self.env.reset()
        return self._process(obs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._process(obs), reward, done, info
