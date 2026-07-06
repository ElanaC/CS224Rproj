import gym

from env.utils import get_reach_over_env

# Defaults match configs/default.yaml sac.reward
DEFAULT_SUCCESS_BONUS = 1.0
DEFAULT_WRONG_OBJECT_PENALTY = -1.0
DEFAULT_DISTANCE_SCALE = 2.0
DEFAULT_CLOSER_TO_DISTRACTOR_PENALTY = 0.02


class SACRewardWrapper(gym.Wrapper):
    """
    Condition C RL reward: sparse success/wrong-object terms plus shaped distance.

    Per step (before terminal events):
      + distance_scale * (prev_target_dist - curr_target_dist)  # closer to target
      - closer_to_distractor_penalty if gripper nearer distractor than target

    Terminal:
      +success_bonus when target lifted; +wrong_object_penalty when distractor lifted.
    """

    def __init__(
        self,
        env,
        *,
        success_bonus: float = DEFAULT_SUCCESS_BONUS,
        wrong_object_penalty: float = DEFAULT_WRONG_OBJECT_PENALTY,
        distance_scale: float = DEFAULT_DISTANCE_SCALE,
        closer_to_distractor_penalty: float = DEFAULT_CLOSER_TO_DISTRACTOR_PENALTY,
    ):
        super().__init__(env)
        self.success_bonus = float(success_bonus)
        self.wrong_object_penalty = float(wrong_object_penalty)
        self.distance_scale = float(distance_scale)
        self.closer_to_distractor_penalty = float(closer_to_distractor_penalty)
        self._prev_target_dist: float | None = None

    def seed(self, seed=None):
        return [seed] if seed is not None else []

    def _raw_env(self):
        return get_reach_over_env(self.env)

    def _sync_target_distance(self) -> None:
        self._prev_target_dist = self._raw_env().get_gripper_object_distances()["target"]

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._sync_target_distance()
        return obs

    def _shaped_reward(self, dists: dict[str, float]) -> float:
        reward = 0.0
        curr_target = dists["target"]
        if self._prev_target_dist is not None and self.distance_scale != 0.0:
            reward += self.distance_scale * (self._prev_target_dist - curr_target)
        if (
            self.closer_to_distractor_penalty != 0.0
            and dists["distractor"] < dists["target"]
        ):
            reward -= self.closer_to_distractor_penalty
        self._prev_target_dist = curr_target
        return reward

    def step(self, action):
        obs, _reward, done, info = self.env.step(action)
        raw = self._raw_env()
        dists = raw.get_gripper_object_distances()

        custom_reward = self._shaped_reward(dists)
        target_picked = raw._check_success()
        distractor_picked = raw._check_distractor_success()

        if target_picked:
            custom_reward += self.success_bonus
            done = True
        elif distractor_picked:
            custom_reward += self.wrong_object_penalty
            done = True

        info = dict(info)
        info["target_success"] = target_picked
        info["distractor_success"] = distractor_picked
        info["task_alignment"] = not distractor_picked
        info["language_compliance"] = not distractor_picked
        info["gripper_target_dist_m"] = dists["target"]
        info["gripper_distractor_dist_m"] = dists["distractor"]
        info["shaped_reward"] = custom_reward

        return obs, custom_reward, done, info
