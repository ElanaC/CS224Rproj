import gym
import numpy as np
from gym import spaces

from env.clip_encoder import CLIPEncoder
from env.proprio import OBJPOSE_DIM, PROPRIO_DIM, objpose_feature, proprio_from_eef
from env.utils import get_reach_over_env


class VisionLanguageWrapper(gym.Wrapper):
    """Condition B/C: 1024-dim CLIP vision + frozen language embedding.

    Optionally appends geometry: +3 gripper proprio (include_proprio) or +9 object-pose
    (include_objpose: gripper + near/far block xyz). include_objpose takes precedence.
    """

    def __init__(self, env, clip_encoder: CLIPEncoder, instruction: str | None = None,
                 include_proprio: bool = False, include_objpose: bool = False):
        super().__init__(env)
        self.encoder = clip_encoder
        self._instruction_override = instruction
        self.include_objpose = bool(include_objpose)
        self.include_proprio = bool(include_proprio) and not self.include_objpose
        extra = OBJPOSE_DIM if self.include_objpose else (PROPRIO_DIM if self.include_proprio else 0)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(1024 + extra,), dtype=np.float32
        )
        low, high = self.env.action_spec
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def seed(self, seed=None):
        return [seed] if seed is not None else []

    def _instruction(self):
        if self._instruction_override is not None:
            return self._instruction_override
        return get_reach_over_env(self.env).instruction

    def _process(self, robosuite_obs):
        emb = self.encoder.encode_robosuite_obs(robosuite_obs, self._instruction())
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
