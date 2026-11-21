from enum import IntEnum

import numpy as np

from .env import PickPlaceEnv


class _Phase(IntEnum):
    APPROACH = 0
    LOWER = 1
    GRASP = 2
    LIFT = 3
    CARRY = 4
    LOWER_TO_BOWL = 5
    RELEASE = 6


class PickPlaceTeacher:
    """Produce demonstration actions from simulator feedback."""

    _heights = (0.063, 0.014, 0.018, 0.081, 0.081, 0.054, 0.054)

    def __init__(self, env: PickPlaceEnv, *, avoid_obstacle: bool = True):
        self.env = env
        self.phase = _Phase.APPROACH
        _, cube, bowl = env._positions()
        self.pick = cube[:2].copy()
        self.bowl = bowl[:2].copy()
        self.carry_target = self.bowl.copy()
        self.close_step = 0
        self.heights = self._heights
        self.lift_margin = 0.016
        if env.obstacle is not None and avoid_obstacle:
            clearance = max(0.075, env.obstacle_top[2] + 0.024)
            self.heights = (0.079, *self._heights[1:3], clearance, clearance, *self._heights[5:])
            self.lift_margin = 0.009

    def action(self) -> np.ndarray:
        env = self.env
        pinch, cube, _ = env._positions()
        self._advance(pinch, cube)

        xy = self.pick if self.phase <= _Phase.LIFT else self.carry_target
        target = np.r_[xy, self.heights[self.phase]]
        # A proportional move lets the arm settle before the next phase.
        move = 0.52 * (target - pinch) / env.controller.position_scale
        gripper = 0.98 if self.phase in (_Phase.APPROACH, _Phase.LOWER, _Phase.RELEASE) else -0.98
        return np.r_[np.clip(move, -0.98, 0.98), gripper].astype(np.float32)

    def _advance(self, pinch: np.ndarray, cube: np.ndarray) -> None:
        env = self.env
        pick_error = np.linalg.norm(pinch[:2] - self.pick)
        bowl_error = np.linalg.norm(cube[:2] - self.bowl)
        match self.phase:
            case _Phase.APPROACH:
                if pick_error < 0.012 and abs(pinch[2] - self.heights[self.phase]) < 0.009:
                    self.phase = _Phase.LOWER
            case _Phase.LOWER:
                if pick_error < 0.009 and pinch[2] < 0.022:
                    self.phase = _Phase.GRASP
                    self.close_step = env.elapsed_steps
            case _Phase.GRASP:
                if (
                    env.grasp_count >= env.grasp_steps
                    and env.data.qpos[5] < 0.24
                    and env.elapsed_steps >= self.close_step + 6
                ):
                    self.phase = _Phase.LIFT
            case _Phase.LIFT:
                if env.lifted and cube[2] > self.heights[_Phase.LIFT] - self.lift_margin:
                    self.carry_target = self.bowl + pinch[:2] - cube[:2]
                    self.phase = _Phase.CARRY
            case _Phase.CARRY:
                if bowl_error < 0.014 and np.linalg.norm(env.data.qvel[6:8]) < 0.12:
                    self.phase = _Phase.LOWER_TO_BOWL
            case _Phase.LOWER_TO_BOWL:
                if bowl_error < 0.020 and pinch[2] < 0.061:
                    self.phase = _Phase.RELEASE
