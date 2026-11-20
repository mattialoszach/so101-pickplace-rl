import numpy as np
import pytest

from so101_rl.rewards import RewardConfig


def test_shaping_uses_zero_potential_only_for_success():
    reward = RewardConfig(gamma=0.99)
    ordinary = reward.components(-1.0, -0.5, grasp=False, lift=False, success=False)
    terminal = reward.components(-1.0, -0.5, grasp=False, lift=False, success=True)
    assert ordinary["shaping"] == pytest.approx(1 - 0.99 * 0.5)
    assert terminal["shaping"] == 1.0
    assert ordinary["success"] == 0.0
    assert terminal["success"] == 100.0


def test_potential_is_bounded_and_uses_lift_phase():
    reward = RewardConfig(reach_weight=10, transport_weight=20)
    reach = np.array([3, 4, 0])
    transport = np.array([0, 0, 0.1])
    assert reward.potential(reach, transport, lifted=False) == -4
    assert reward.potential(reach, transport, lifted=True) == -2
