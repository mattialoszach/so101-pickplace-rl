import mujoco
import numpy as np
from numpy.typing import ArrayLike

from .controller import CartesianController, make_model
from .observations import relative_observation


def _finite_array(value: ArrayLike, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have shape {shape} and contain only finite values")
    return array


class HardwarePolicyAdapter:
    """Translate calibrated SO-101 measurements and Cartesian policy actions."""

    def __init__(self, *, camera_to_base: ArrayLike, bowl_target: ArrayLike):
        """Use a rigid camera-to-base transform and bowl target in base-frame metres."""
        transform = _finite_array(camera_to_base, (4, 4), "camera_to_base")
        rotation = transform[:3, :3]
        if (
            not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1.0)
        ):
            raise ValueError("camera_to_base must be a rigid camera-to-base transform")
        self.camera_to_base = transform.copy()
        self.bowl_target = _finite_array(bowl_target, (3,), "bowl_target").copy()
        self.model = make_model()
        self.data = mujoco.MjData(self.model)
        self.controller = CartesianController(self.model)

    def _update_joints(self, joint_angles: ArrayLike) -> None:
        self.data.qpos[:6] = _finite_array(joint_angles, (6,), "joint_angles")
        mujoco.mj_kinematics(self.model, self.data)

    def observation(self, joint_angles: ArrayLike, cube_in_camera: ArrayLike) -> np.ndarray:
        """Build the actor input from model-order radians and camera-frame cube XYZ in metres."""
        self._update_joints(joint_angles)
        cube = _finite_array(cube_in_camera, (3,), "cube_in_camera")
        cube_in_base = self.camera_to_base[:3, :3] @ cube + self.camera_to_base[:3, 3]
        pinch = self.data.site("pinch").xpos
        return relative_observation(self.data.qpos[:6], pinch, cube_in_base, self.bowl_target)

    def joint_targets(self, joint_angles: ArrayLike, action: ArrayLike) -> np.ndarray:
        """Convert a policy action to six model-order servo targets in radians."""
        self._update_joints(joint_angles)
        command = _finite_array(action, (4,), "action")
        self.controller.apply(self.data, np.clip(command, -1, 1))
        return self.data.ctrl.copy()
