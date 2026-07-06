import gym
import numpy as np
from gym import spaces

from env.clip_encoder import CLIPEncoder
from env.proprio import OBJPOSE_DIM, PROPRIO_DIM, objpose_feature, proprio_from_eef
from env.utils import get_reach_over_env


class VisionOnlyWrapper(gym.Wrapper):
    """Condition A: 512-dim CLIP vision only (+3 proprio or +9 object-pose if enabled)."""

    def __init__(self, env, clip_encoder: CLIPEncoder, include_proprio: bool = False,
                 include_objpose: bool = False):
        super().__init__(env)
        self.encoder = clip_encoder
        self.include_objpose = bool(include_objpose)
        self.include_proprio = bool(include_proprio) and not self.include_objpose
        extra = OBJPOSE_DIM if self.include_objpose else (PROPRIO_DIM if self.include_proprio else 0)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(512 + extra,), dtype=np.float32
        )
        low, high = self.env.action_spec
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def seed(self, seed=None):
        return [seed] if seed is not None else []

    def _process(self, robosuite_obs):
        rgb = np.flipud(robosuite_obs["agentview_image"])
        emb = self.encoder.encode_image(rgb)
        if self.include_objpose:
            raw = get_reach_over_env(self.env)
            objs = raw.get_object_positions()
            feat = objpose_feature(raw.get_gripper_position(), objs["target"], objs["distractor"])
            emb = np.concatenate([emb, feat]).astype(np.float32)
        elif self.include_proprio:
            eef = get_reach_over_env(self.env).get_gripper_position()
            emb = np.concatenate([emb, proprio_from_eef(eef)]).astype(np.float32)
        return emb

    def reset(self, **kwargs):
        obs = self.env.reset()
        return self._process(obs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._process(obs), reward, done, info
