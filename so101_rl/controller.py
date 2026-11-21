from pathlib import Path

import mujoco
import numpy as np


def make_model(*, obstacle: bool = False) -> mujoco.MjModel:
    path = Path(__file__).resolve().parent / "assets" / "so101" / "pick_place.xml"
    spec = mujoco.MjSpec.from_file(str(path))
    spec.body("gripper").add_site(name="pinch", pos=(0.004, 0, -0.093), size=(0.002, 0, 0), group=3)
    if obstacle:
        post = spec.worldbody.add_body(name="transfer_post", mocap=True)
        post.add_geom(
            name="transfer_post", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=(0.014, 0.06, 0), rgba=(0.90, 0.73, 0.23, 1),
        )
    return spec.compile()


class CartesianController:
    """Damped least-squares IK for the five arm joints, with a downward-facing jaw."""

    position_scale = 0.018
    gripper_open = 0.65
    gripper_closed = -0.12
    workspace_low = np.array([0.15, -0.12, 0.012])
    workspace_high = np.array([0.27, 0.14, 0.16])

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.ik_data = mujoco.MjData(model)
        self.site = model.site("pinch").id
        self.jac_pos = np.empty((3, model.nv))
        self.jac_rot = np.empty_like(self.jac_pos)
        self.joint_limits = model.jnt_range[:5]

    def solve(self, data: mujoco.MjData, target: np.ndarray) -> np.ndarray:
        scratch = self.ik_data
        scratch.qpos[:] = data.qpos
        joints = scratch.qpos[:5]
        orientation_weight = 0.12  # Scale angular errors to the order of position errors.
        damping = np.eye(5) * 0.00008
        axes = np.eye(3)
        for _ in range(8):
            mujoco.mj_kinematics(self.model, scratch)
            mujoco.mj_comPos(self.model, scratch)
            rotation = scratch.site_xmat[self.site].reshape(3, 3)
            position_error = target - scratch.site_xpos[self.site]
            rotation_error = 0.5 * np.cross(rotation.T, axes).sum(axis=0)
            if np.linalg.norm(position_error) < 0.0002 and np.linalg.norm(rotation_error) < 0.002:
                break
            mujoco.mj_jacSite(self.model, scratch, self.jac_pos, self.jac_rot, self.site)
            jacobian = np.vstack((self.jac_pos[:, :5], orientation_weight * self.jac_rot[:, :5]))
            error = np.concatenate((position_error, orientation_weight * rotation_error))
            delta = np.linalg.solve(jacobian.T @ jacobian + damping, jacobian.T @ error)
            joints[:] = np.clip(joints + np.clip(delta, -0.16, 0.16), *self.joint_limits.T)
        return joints.copy()

    def apply(self, data: mujoco.MjData, action: np.ndarray) -> None:
        target = data.site_xpos[self.site] + self.position_scale * action[:3]
        target = np.clip(target, self.workspace_low, self.workspace_high)
        data.ctrl[:5] = self.solve(data, target)
        data.ctrl[5] = np.interp(action[3], [-1, 1], [self.gripper_closed, self.gripper_open])
