import numpy as np
import pytest

from so101_rl.env import PickPlaceEnv
from so101_rl.hardware import HardwarePolicyAdapter


def test_calibrated_measurements_match_simulation_observation_and_targets():
    with PickPlaceEnv(randomization=0.01) as env:
        env.reset(seed=7)
        observation, *_ = env.step(np.array([0.2, 0.1, 0.5, -1.0]))
        _, cube, bowl_target = env._positions()
        joint_angles = env.data.qpos[:6].copy()
        camera_to_base = np.array([
            [0, -1, 0, 0.3],
            [-1, 0, 0, 0.1],
            [0, 0, -1, 0.5],
            [0, 0, 0, 1],
        ])
        cube_in_camera = (np.linalg.inv(camera_to_base) @ np.r_[cube, 1])[:3]
        adapter = HardwarePolicyAdapter(camera_to_base=camera_to_base, bowl_target=bowl_target)
        np.testing.assert_allclose(adapter.observation(joint_angles, cube_in_camera), observation)

        action = np.array([2.0, -0.4, 0.7, 0.25])
        env.step(action)
        np.testing.assert_allclose(adapter.joint_targets(joint_angles, action), env.data.ctrl)


def test_adapter_rejects_invalid_calibration_and_measurements():
    reflection = np.diag([-1, 1, 1, 1])
    with pytest.raises(ValueError, match="rigid camera-to-base transform"):
        HardwarePolicyAdapter(camera_to_base=reflection, bowl_target=[0.19, 0.085, 0.021])

    adapter = HardwarePolicyAdapter(camera_to_base=np.eye(4), bowl_target=[0.19, 0.085, 0.021])
    with pytest.raises(ValueError, match="cube_in_camera"):
        adapter.observation(np.zeros(6), [np.nan, 0, 0])
    with pytest.raises(ValueError, match="joint_angles"):
        adapter.joint_targets(np.zeros(5), np.zeros(4))
