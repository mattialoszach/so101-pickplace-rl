from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    gamma: float = 0.99
    reach_weight: float = 12.0
    transport_weight: float = 12.0
    grasp_bonus: float = 3.0
    lift_bonus: float = 7.0
    success_reward: float = 100.0
    step_penalty: float = 0.0
    obstacle_penalty: float = 0.0
    clean_placement_bonus: float = 0.0

    def potential(self, reach: np.ndarray, transport: np.ndarray, lifted: bool) -> float:
        if lifted:
            return -self.transport_weight * min(float(np.linalg.norm(transport)), 0.4)
        return -self.reach_weight * min(float(np.linalg.norm(reach)), 0.4)

    def components(
        self, before: float, after: float, *, grasp: bool, lift: bool, success: bool
    ) -> dict[str, float]:
        return {
            "shaping": self.gamma * (0.0 if success else after) - before,
            "grasp": self.grasp_bonus if grasp else 0.0,
            "lift": self.lift_bonus if lift else 0.0,
            "success": self.success_reward if success else 0.0,
            "step": -self.step_penalty,
        }
