"""
Condition C v2 reward wrapper.

Diagnosis of v1 (env/wrappers/sac_reward.py):
  - Telescoping XY-only shaping gave no per-step gradient toward the lift event.
  - Per-step closer-to-distractor penalty (-0.02/step over 1000 horizon) dominated
    the +1 terminal reward and pushed the policy toward "stay equidistant."
  - No gripper-z descent / target-z lift shaping -> success was never observed in 500k steps.

v2 adds:
  - One-sided target-z lift shaping (lift_scale * max(0, dz_target)) gives a direct,
    non-telescoping gradient as soon as the cube starts rising.
  - Gripper-z descent shaping, gated on being near the target XY, rewards descending
    only when over the right block.
  - Larger terminal +5 / -5 keeps success as the primary signal.
  - Distractor proximity penalty is disabled by default (set to 0 in config).
  - Small per-step time penalty to encourage timely lifts.
"""

from __future__ import annotations

import gym
import numpy as np

from env.utils import get_reach_over_env


DEFAULTS = {
    "success_bonus": 5.0,
    "wrong_object_penalty": -5.0,
    "reach_scale": 1.0,
    "lift_scale": 10.0,
    "descent_scale": 2.0,
    "descent_gate_xy": 0.06,
    "closer_to_distractor_penalty": 0.0,
    "time_penalty": 0.001,
    # One-time grasp bonus: the first time the gripper closes within grasp_gate_3d
    # (metres, 3D) of the target, award grasp_bonus once. Bridges hover -> grasp ->
    # lift. One-shot (not per-step) so a policy can't farm it by sitting closed over
    # the cube; the existing lift/success terms reward the actual lift after.
    "grasp_bonus": 1.0,
    "grasp_gate_3d": 0.04,
    "grasp_gripper_thresh": 0.0,  # action[6] > this => gripper commanded closed
    "early_terminate": True,
    # Lift reward only fires once the target's center has risen at least this
    # many meters above the table surface. Prevents post-reset settling jitter
    # from accumulating free reward (cube rests with center ~0.015 m above the
    # table; any value > 0.015 + small_settle_margin is safe).
    "lift_z_min_above_table": 0.02,
}


class SACRewardV2Wrapper(gym.Wrapper):
    """Lift-aware shaped reward for Condition C v2.

    Per step (before terminal events):
      + reach_scale  * max(0, prev_xy - curr_xy)              # one-sided XY reach
      + descent_scale * max(0, prev_gz - curr_gz)             # only if xy < gate
                                                              #   (rewards descent over target)
      + lift_scale   * max(0, target_z - prev_target_z)       # one-sided cube lift
      - closer_to_distractor_penalty if gripper closer to distractor than target
      - time_penalty                                          # small per-step cost

    Terminal:
      + success_bonus when target lifted   (done=True if early_terminate)
      + wrong_object_penalty when distractor lifted (done=True if early_terminate)

    All shaping terms are one-sided so that oscillation cannot accumulate reward.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        success_bonus: float = DEFAULTS["success_bonus"],
        wrong_object_penalty: float = DEFAULTS["wrong_object_penalty"],
        reach_scale: float = DEFAULTS["reach_scale"],
        lift_scale: float = DEFAULTS["lift_scale"],
        descent_scale: float = DEFAULTS["descent_scale"],
        descent_gate_xy: float = DEFAULTS["descent_gate_xy"],
        closer_to_distractor_penalty: float = DEFAULTS["closer_to_distractor_penalty"],
        time_penalty: float = DEFAULTS["time_penalty"],
        grasp_bonus: float = DEFAULTS["grasp_bonus"],
        grasp_gate_3d: float = DEFAULTS["grasp_gate_3d"],
        grasp_gripper_thresh: float = DEFAULTS["grasp_gripper_thresh"],
        early_terminate: bool = DEFAULTS["early_terminate"],
        lift_z_min_above_table: float = DEFAULTS["lift_z_min_above_table"],
    ):
        super().__init__(env)
        self.success_bonus = float(success_bonus)
        self.wrong_object_penalty = float(wrong_object_penalty)
        self.reach_scale = float(reach_scale)
        self.lift_scale = float(lift_scale)
        self.descent_scale = float(descent_scale)
        self.descent_gate_xy = float(descent_gate_xy)
        self.closer_to_distractor_penalty = float(closer_to_distractor_penalty)
        self.time_penalty = float(time_penalty)
        self.grasp_bonus = float(grasp_bonus)
        self.grasp_gate_3d = float(grasp_gate_3d)
        self.grasp_gripper_thresh = float(grasp_gripper_thresh)
        self.early_terminate = bool(early_terminate)
        self.lift_z_min_above_table = float(lift_z_min_above_table)

        self._prev_target_xy: float | None = None
        self._prev_gripper_z: float | None = None
        self._prev_target_z: float | None = None
        self._table_z: float | None = None
        self._grasp_bonus_given: bool = False

    def seed(self, seed=None):
        return [seed] if seed is not None else []

    def _raw(self):
        return get_reach_over_env(self.env)

    @staticmethod
    def _measure(raw) -> tuple[float, float, float, float, float]:
        """Single MuJoCo touch per step: returns
        (target_xy_dist, distractor_xy_dist, gripper_z, target_z, gripper_target_3d)."""
        gripper = raw.get_gripper_position()
        objs = raw.get_object_positions()
        target = objs["target"]
        gripper_xy = gripper[:2]
        target_xy = float(np.linalg.norm(gripper_xy - target[:2]))
        distractor_xy = float(np.linalg.norm(gripper_xy - objs["distractor"][:2]))
        gripper_target_3d = float(np.linalg.norm(gripper - target))
        return target_xy, distractor_xy, float(gripper[2]), float(target[2]), gripper_target_3d

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        raw = self._raw()
        target_xy, _, gripper_z, target_z, _ = self._measure(raw)
        self._prev_target_xy = target_xy
        self._prev_gripper_z = gripper_z
        self._prev_target_z = target_z
        self._table_z = float(raw.model.mujoco_arena.table_offset[2])
        self._grasp_bonus_given = False
        return obs

    def _shaped(self, curr_target_xy: float, curr_gripper_z: float, curr_target_z: float,
                curr_distractor_xy: float) -> tuple[float, dict[str, float]]:
        comps = {"reach": 0.0, "descent": 0.0, "lift": 0.0, "dist_penalty": 0.0, "time": 0.0}

        if self._prev_target_xy is not None and self.reach_scale != 0.0:
            comps["reach"] = self.reach_scale * max(0.0, self._prev_target_xy - curr_target_xy)

        if (
            self.descent_scale != 0.0
            and self._prev_gripper_z is not None
            and curr_target_xy < self.descent_gate_xy
        ):
            comps["descent"] = self.descent_scale * max(0.0, self._prev_gripper_z - curr_gripper_z)

        if self._prev_target_z is not None and self.lift_scale != 0.0:
            above_table = (
                self._table_z is None
                or curr_target_z > self._table_z + self.lift_z_min_above_table
            )
            if above_table:
                comps["lift"] = self.lift_scale * max(0.0, curr_target_z - self._prev_target_z)

        if (
            self.closer_to_distractor_penalty != 0.0
            and curr_distractor_xy < curr_target_xy
        ):
            comps["dist_penalty"] = -self.closer_to_distractor_penalty

        if self.time_penalty != 0.0:
            comps["time"] = -self.time_penalty

        total = sum(comps.values())
        return total, comps

    def step(self, action):
        obs, _r, done, info = self.env.step(action)
        raw = self._raw()
        curr_target_xy, curr_distractor_xy, curr_gripper_z, curr_target_z, curr_grip_target_3d = self._measure(raw)

        shaped, comps = self._shaped(curr_target_xy, curr_gripper_z, curr_target_z, curr_distractor_xy)

        # One-time grasp bonus: reward the first close-gripper command issued while the
        # gripper is within grasp range (3D) of the target. Awarded once per episode so
        # it can't be farmed by holding closed; it just pays for completing the grasp,
        # which the lift/success terms then reward turning into a lift.
        gripper_cmd = float(np.asarray(action).reshape(-1)[6])
        comps["grasp"] = 0.0
        if (
            self.grasp_bonus != 0.0
            and not self._grasp_bonus_given
            and curr_grip_target_3d < self.grasp_gate_3d
            and gripper_cmd > self.grasp_gripper_thresh
        ):
            comps["grasp"] = self.grasp_bonus
            self._grasp_bonus_given = True

        reward = shaped + comps["grasp"]

        target_lifted = raw._check_success()
        distractor_lifted = raw._check_distractor_success()
        if target_lifted:
            reward += self.success_bonus
            comps["terminal"] = self.success_bonus
            if self.early_terminate:
                done = True
        elif distractor_lifted:
            reward += self.wrong_object_penalty
            comps["terminal"] = self.wrong_object_penalty
            if self.early_terminate:
                done = True
        else:
            comps["terminal"] = 0.0

        self._prev_target_xy = curr_target_xy
        self._prev_gripper_z = curr_gripper_z
        self._prev_target_z = curr_target_z

        info = dict(info)
        info["target_success"] = target_lifted
        info["distractor_success"] = distractor_lifted
        info["task_alignment"] = not distractor_lifted
        info["language_compliance"] = not distractor_lifted
        info["gripper_target_dist_m"] = curr_target_xy
        info["gripper_distractor_dist_m"] = curr_distractor_xy
        info["target_z_m"] = curr_target_z
        info["shaped_reward"] = reward
        info["reward_components"] = comps

        return obs, reward, done, info
