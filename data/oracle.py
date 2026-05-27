"""
Scripted reach-over expert for demo collection.
Uses delta OSC_POSE actions (7-dim): 6 EE deltas + gripper.
"""

from __future__ import annotations

import enum

import numpy as np


class Phase(enum.Enum):
    APPROACH_DISTRACTOR = 0
    CLEAR_DISTRACTOR = 1
    APPROACH_TARGET = 2
    OPEN_GRIPPER = 3
    DESCEND_TARGET = 4
    GRASP = 5
    LIFT = 6
    DONE = 7


class ReachOverOracle:
    def __init__(
        self,
        pos_gain: float = 8.0,
        max_delta: float = 1.0,
        gripper_open: float = -1.0,
        gripper_close: float = 1.0,
        hover_height: float = 0.12,
        grasp_height: float = 0.012,
        lift_height: float = 0.15,
        xy_threshold: float = 0.03,
        z_threshold: float = 0.03,
    ):
        self.pos_gain = pos_gain
        self.max_delta = max_delta
        self.gripper_open = gripper_open
        self.gripper_close = gripper_close
        self.hover_height = hover_height
        self.grasp_height = grasp_height
        self.lift_height = lift_height
        self.xy_threshold = xy_threshold
        self.z_threshold = z_threshold
        self.phase = Phase.APPROACH_DISTRACTOR
        self._phase_steps = 0
        self._grasp_steps = 0
        self._open_steps = 0
        self._layout_initialized = False

    def reset(self):
        self.phase = Phase.APPROACH_DISTRACTOR
        self._phase_steps = 0
        self._grasp_steps = 0
        self._open_steps = 0
        self._layout_initialized = False

    def _init_phase_for_layout(self, env):
        positions = env.get_object_positions()
        target = positions["target"]
        distractor = positions["distractor"]
        target_is_far = float(target[1]) < float(distractor[1])
        self.phase = Phase.APPROACH_DISTRACTOR if target_is_far else Phase.APPROACH_TARGET
        self._phase_steps = 0
        self._layout_initialized = True

    def _delta_move(
        self, current: np.ndarray, target: np.ndarray, gripper: float | None = None
    ) -> np.ndarray:
        delta = target - current
        delta[3:6] = 0.0
        action = np.zeros(7, dtype=np.float32)
        scaled = np.clip(self.pos_gain * delta[:3], -self.max_delta, self.max_delta)
        action[:3] = scaled
        if gripper is not None:
            action[6] = gripper
        return action

    def _at_waypoint(self, current: np.ndarray, target: np.ndarray) -> bool:
        xy_ok = np.linalg.norm(current[:2] - target[:2]) < self.xy_threshold
        z_ok = abs(current[2] - target[2]) < self.z_threshold
        return xy_ok and z_ok

    def get_action(self, env) -> np.ndarray:
        if not self._layout_initialized:
            self._init_phase_for_layout(env)

        if env._check_success():
            self.phase = Phase.DONE

        if self.phase == Phase.DONE:
            action = np.zeros(7, dtype=np.float32)
            action[6] = self.gripper_close
            if not env._check_success():
                target = env.get_object_positions()["target"]
                table_z = env.model.mujoco_arena.table_offset[2]
                waypoint = target.copy()
                waypoint[2] = table_z + self.lift_height
                action = self._delta_move(
                    env.get_gripper_position(), waypoint, gripper=self.gripper_close
                )
            return action

        positions = env.get_object_positions()
        distractor = positions["distractor"]
        target = positions["target"]
        eef = env.get_gripper_position()
        table_z = env.model.mujoco_arena.table_offset[2]

        if self.phase == Phase.APPROACH_DISTRACTOR:
            waypoint = distractor.copy()
            waypoint[2] = table_z + self.hover_height
            action = self._delta_move(eef, waypoint, gripper=self.gripper_open)
            if self._at_waypoint(eef, waypoint):
                self.phase = Phase.CLEAR_DISTRACTOR
                self._phase_steps = 0

        elif self.phase == Phase.CLEAR_DISTRACTOR:
            waypoint = distractor.copy()
            waypoint[1] = (distractor[1] + target[1]) / 2.0
            waypoint[2] = table_z + self.hover_height
            action = self._delta_move(eef, waypoint, gripper=self.gripper_open)
            if self._at_waypoint(eef, waypoint) or self._phase_steps > 80:
                self.phase = Phase.APPROACH_TARGET
                self._phase_steps = 0
            self._phase_steps += 1

        elif self.phase == Phase.APPROACH_TARGET:
            waypoint = target.copy()
            waypoint[2] = table_z + self.hover_height
            action = self._delta_move(eef, waypoint, gripper=self.gripper_open)
            if self._at_waypoint(eef, waypoint):
                self.phase = Phase.OPEN_GRIPPER
                self._open_steps = 0

        elif self.phase == Phase.OPEN_GRIPPER:
            # Hold position and fully open gripper before descending
            waypoint = target.copy()
            waypoint[2] = table_z + self.hover_height
            action = self._delta_move(eef, waypoint, gripper=self.gripper_open)
            self._open_steps += 1
            if self._open_steps >= 25:
                self.phase = Phase.DESCEND_TARGET

        elif self.phase == Phase.DESCEND_TARGET:
            waypoint = target.copy()
            waypoint[2] = target[2] + self.grasp_height
            action = self._delta_move(eef, waypoint, gripper=self.gripper_open)
            if self._at_waypoint(eef, waypoint):
                self.phase = Phase.GRASP
                self._grasp_steps = 0

        elif self.phase == Phase.GRASP:
            waypoint = target.copy()
            waypoint[2] = target[2] + 0.003
            action = self._delta_move(eef, waypoint, gripper=self.gripper_close)
            self._grasp_steps += 1
            if self._grasp_steps > 50:
                self.phase = Phase.LIFT

        elif self.phase == Phase.LIFT:
            waypoint = target.copy()
            waypoint[2] = target[2] + self.lift_height
            action = self._delta_move(eef, waypoint, gripper=self.gripper_close)
            if env._check_success():
                self.phase = Phase.DONE

        else:
            action = np.zeros(7, dtype=np.float32)
            action[6] = self.gripper_open

        return action
