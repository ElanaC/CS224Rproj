import gym

from env.utils import get_reach_over_env


class SACRewardWrapper(gym.Wrapper):
    """
    Sparse RL reward for Condition C: +1 target lift, -1 distractor lift.
    """

    def __init__(self, env):
        super().__init__(env)

    def seed(self, seed=None):
        return [seed] if seed is not None else []

    def step(self, action):
        obs, _reward, done, info = self.env.step(action)
        raw = get_reach_over_env(self.env)

        custom_reward = 0.0
        target_picked = raw._check_success()
        distractor_picked = raw._check_distractor_success()

        if target_picked:
            custom_reward += 1.0
            done = True
        elif distractor_picked:
            custom_reward -= 1.0
            done = True

        info = dict(info)
        info["target_success"] = target_picked
        info["distractor_success"] = distractor_picked
        info["instruction_following"] = not distractor_picked

        return obs, custom_reward, done, info
