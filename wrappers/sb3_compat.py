"""Wrap legacy gym envs for Stable-Baselines3 (reset/step API + unwrapped)."""

import gym

from env_utils import get_reach_over_env


class SB3CompatWrapper(gym.Wrapper):
    """Expose gymnasium-like API expected by SB3 2.x on our wrapper stack."""

    def seed(self, seed=None):
        """Gym API; robosuite stores RNG seed as an int attribute, not a method."""
        return [seed] if seed is not None else []

    def reset(self, **kwargs):
        # Legacy gym API: return observation only. SB3's shimmy (GymV21) calls
        # reset() without kwargs and assigns the return value directly to obs;
        # returning (obs, info) here would nest a tuple and break DummyVecEnv.
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return obs, reward, done, info

    @property
    def unwrapped(self):
        try:
            return get_reach_over_env(self.env)
        except TypeError:
            return self.env
