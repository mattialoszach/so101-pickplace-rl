from itertools import product

import gymnasium as gym
import mujoco
import numpy as np

from .controller import CartesianController, make_model
from .observations import relative_observation
from .rewards import RewardConfig


OBSERVATION_SHAPES = {"relative": (12,), "legacy": (42,), "clutter": (34,)}
MAX_RANDOMIZATION = 0.06


class PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}
    frame_skip = 8
    video_size = (640, 480)
    home = np.array([0, -0.6, 0.85, 1.32, 0.0487, CartesianController.gripper_open])
    stable_steps = 5
    grasp_steps = 2
    # The bowl rim and cube footprint fit inside this combined radius.
    start_clearance = 0.072
    workspace_margin = 0.005

    def __init__(
        self,
        *,
        render_mode: str | None = None,
        max_episode_steps: int = 200,
        randomization: float = 0.0,
        observation_mode: str = "relative",
        arm_kp: float | None = None,
        arm_kv: float | None = None,
        reward: RewardConfig | None = None,
    ):
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"Unsupported render mode {render_mode!r}")
        if max_episode_steps < 1:
            raise ValueError("Use at least one episode step")
        if not 0 <= randomization <= MAX_RANDOMIZATION:
            raise ValueError(f"Randomization must be between 0 and {MAX_RANDOMIZATION:g} m")
        if observation_mode not in OBSERVATION_SHAPES:
            raise ValueError(f"Unknown observation mode {observation_mode!r}")
        if arm_kp is not None and (not np.isfinite(arm_kp) or arm_kp <= 0):
            raise ValueError("arm_kp must be finite and positive")
        if arm_kv is not None and (not np.isfinite(arm_kv) or arm_kv < 0):
            raise ValueError("arm_kv must be finite and nonnegative")
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.randomization = randomization
        self.observation_mode = observation_mode
        self.reward = reward if reward is not None else RewardConfig()
        self.action_space = gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=OBSERVATION_SHAPES[observation_mode], dtype=np.float32,
        )

        self.model = make_model(obstacle=observation_mode == "clutter")
        gripper = self.model.actuator("gripper").id
        if arm_kp is not None:
            self.model.actuator_gainprm[:gripper, 0] = arm_kp
            self.model.actuator_biasprm[:gripper, 1] = -arm_kp
        if arm_kv is not None:
            self.model.actuator_biasprm[:gripper, 2] = -arm_kv
        self.model.actuator_forcerange[gripper] = (-0.75, 0.75)
        self.data = mujoco.MjData(self.model)
        self.controller = CartesianController(self.model)
        self.renderer = None
        self.scene_options = None
        self.cube = self.model.geom("cube").id
        self.floor = self.model.geom("bowl_floor").id
        self.jaws = {
            self.model.body("gripper").id,
            self.model.body("moving_jaw_so101_v1").id,
        }
        self.corners = np.array(list(product([-1, 1], repeat=3))) * self.model.geom_size[self.cube]
        self.bowl = self.model.body("bowl").id
        self.bowl_position = self.model.body_pos[self.bowl].copy()
        self.bowl_target_height = self.model.geom_size[self.cube, 2] + 0.008
        self.obstacle = self.model.geom("transfer_post").id if observation_mode == "clutter" else None
        if self.obstacle is not None:
            self.bowl_position[1] += 0.010
            self.obstacle_mocap = self.model.body_mocapid[self.model.body("transfer_post").id]

    @property
    def control_dt(self) -> float:
        return self.frame_skip * self.model.opt.timestep

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        mujoco.mj_resetData(self.model, self.data)
        self.model.body_pos[self.bowl] = self.bowl_position
        self.data.qpos[:6] = self.home
        if self.obstacle is not None:
            self._reset_clutter()
        elif self.randomization:
            self.data.qpos[6:8], self.model.body_pos[self.bowl, :2] = self._randomized_xy(self.start_clearance)
        self.data.ctrl[:] = self.data.qpos[:6]
        mujoco.mj_forward(self.model, self.data)
        self.elapsed_steps = self.grasp_count = self.stable_count = 0
        self.grasped = self.lifted = False
        self.obstacle_contact_steps = 0
        self.episode_components: dict[str, float] = {}
        return self._observation(), {}

    def _randomized_xy(self, minimum_separation: float) -> np.ndarray:
        nominal = np.stack((self.data.qpos[6:8], self.bowl_position[:2]))
        low = self.controller.workspace_low[:2] + self.workspace_margin
        high = self.controller.workspace_high[:2] - self.workspace_margin
        while True:
            xy = nominal + self.np_random.uniform(-self.randomization, self.randomization, nominal.shape)
            if np.any(xy < low) or np.any(xy > high):
                continue
            if np.linalg.norm(xy[0] - xy[1]) >= minimum_separation:
                return xy

    def _reset_clutter(self) -> None:
        self.data.qpos[7] -= 0.020
        pick, bowl = self._randomized_xy(minimum_separation=0.148)
        self.data.qpos[6:8] = pick
        self.model.body_pos[self.bowl, :2] = bowl
        yaw = self.np_random.uniform(-0.5, 0.5)
        self.data.qpos[9:13] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))

        span = bowl - pick
        across = np.array([-span[1], span[0]]) / np.linalg.norm(span)
        post = pick + self.np_random.uniform(0.49, 0.52) * span + self.np_random.uniform(-0.024, 0.024) * across
        height = self.np_random.uniform(0.049, 0.065)
        self.data.mocap_pos[self.obstacle_mocap] = (*post, height - self.model.geom_size[self.obstacle, 1])

        # Start on the cube side of the post, with y sampled as an offset from the cube.
        start = self.np_random.uniform([0.160, -0.048, 0.065], [0.191, -0.018, 0.082])
        start[1] = max(self.controller.workspace_low[1] + self.workspace_margin, pick[1] + start[1])
        mujoco.mj_kinematics(self.model, self.data)
        for _ in range(5):
            pinch = self.data.site("pinch").xpos
            # Walk the IK from home in reachable increments before starting physics.
            self.data.qpos[:5] = self.controller.solve(self.data, pinch + np.clip(start - pinch, -0.02, 0.02))
            mujoco.mj_kinematics(self.model, self.data)

    @property
    def obstacle_top(self) -> np.ndarray:
        top = self.data.mocap_pos[self.obstacle_mocap].copy()
        top[2] += self.model.geom_size[self.obstacle, 1]
        return top

    def _positions(self):
        pinch = self.data.site("pinch").xpos
        cube = self.data.geom_xpos[self.cube]
        target = self.data.xpos[self.bowl].copy()
        target[2] += self.bowl_target_height
        return pinch, cube, target

    def _observation(self) -> np.ndarray:
        pinch, cube, target = self._positions()
        if self.observation_mode != "legacy":
            relative = relative_observation(self.data.qpos[:6], pinch, cube, target)
            if self.obstacle is None:
                return relative
            quat = self.data.qpos[9:13]
            return np.concatenate((
                relative, self.data.qvel[:6], quat if quat[0] >= 0 else -quat, self.data.qvel[6:],
                self.obstacle_top - pinch,
                [self.grasp_count / self.grasp_steps, self.lifted, bool(self.obstacle_contact_steps)],
            ), dtype=np.float32)
        cube_quat = self.data.qpos[9:13]
        return np.concatenate((
            self.data.qpos[:6], self.data.qvel[:6], pinch, cube, cube_quat,
            self.data.qvel[6:], target, cube - pinch, target - cube,
            [self.grasped, self.lifted, self.grasp_count / self.grasp_steps,
             self.stable_count / self.stable_steps, self.elapsed_steps / self.max_episode_steps],
        )).astype(np.float32)

    def _potential(self) -> float:
        pinch, cube, target = self._positions()
        return self.reward.potential(cube - pinch, target - cube, self.lifted)

    def _cube_contacts(self) -> set[int]:
        touching = set()
        for contact in self.data.contact:
            if contact.dist > 0.001:
                continue
            first, second = contact.geom
            if first == self.cube:
                touching.add(int(second))
            elif second == self.cube:
                touching.add(int(first))
        return touching

    def _settled_in_bowl(self, contacts: set[int], gripping_bodies: set[int]) -> bool:
        if self.floor not in contacts or gripping_bodies or self.data.qpos[5] < 0.22:
            return False
        if np.linalg.norm(self.data.qvel[6:9]) > 0.025 or np.linalg.norm(self.data.qvel[9:12]) > 0.6:
            return False
        cube_rotation = self.data.geom_xmat[self.cube].reshape(3, 3)
        corners = self.corners @ cube_rotation.T + self.data.geom_xpos[self.cube]
        relative_corners = corners - self.data.xpos[self.bowl]
        return bool(
            np.all(np.linalg.norm(relative_corners[:, :2], axis=1) < 0.044)
            and relative_corners[:, 2].max() < 0.037
        )

    def step(self, action):
        before = self._potential()
        self.controller.apply(self.data, np.clip(action, -1, 1))
        obstacle_contact = False
        if self.obstacle is None:
            mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        else:
            for _ in range(self.frame_skip):
                mujoco.mj_step(self.model, self.data)
                if not obstacle_contact:
                    obstacle_contact = self._touching_obstacle()
        mujoco.mj_forward(self.model, self.data)
        if self.obstacle is not None:
            obstacle_contact |= self._touching_obstacle()
            self.obstacle_contact_steps += obstacle_contact
        self.elapsed_steps += 1

        contacts = self._cube_contacts()
        gripping_bodies = self.jaws.intersection(self.model.geom_bodyid[list(contacts)])
        paired_contact = gripping_bodies == self.jaws
        self.grasp_count = min(self.grasp_count + 1, self.grasp_steps) if paired_contact else 0
        new_grasp = not self.grasped and self.grasp_count == self.grasp_steps
        self.grasped |= new_grasp
        new_lift = not self.lifted and self.grasped and paired_contact and self.data.geom_xpos[self.cube, 2] > 0.045
        self.lifted |= new_lift

        settled = self._settled_in_bowl(contacts, gripping_bodies)
        self.stable_count = self.stable_count + 1 if settled else 0
        success = self.stable_count == self.stable_steps
        truncated = self.elapsed_steps >= self.max_episode_steps and not success
        components = self.reward.components(
            before, self._potential(), grasp=new_grasp, lift=new_lift, success=success
        )
        if self.obstacle is not None:
            components["obstacle"] = -self.reward.obstacle_penalty if obstacle_contact else 0.0
            clean_placement = success and not self.obstacle_contact_steps
            components["clean_placement"] = self.reward.clean_placement_bonus if clean_placement else 0.0
        for name, value in components.items():
            self.episode_components[name] = self.episode_components.get(name, 0.0) + value
        info = {
            "is_success": success, "grasped": self.grasped, "lifted": self.lifted,
            "reward_components": components,
        }
        if success or truncated:
            info["episode_reward_components"] = self.episode_components.copy()
            if self.obstacle is not None:
                info["obstacle_contact_steps"] = self.obstacle_contact_steps
        return self._observation(), sum(components.values()), success, truncated, info

    def _touching_obstacle(self) -> bool:
        contacts = self.data.contact
        return bool(np.any((contacts.geom == self.obstacle).any(axis=1) & (contacts.dist <= 0)))

    def render(self):
        if self.render_mode is None:
            return None
        if self.renderer is None:
            width, height = self.video_size
            self.renderer = mujoco.Renderer(self.model, width=width, height=height)
            self.scene_options = mujoco.MjvOption()
            self.scene_options.geomgroup[3:] = 0
            self.scene_options.sitegroup[:] = 0
        self.renderer.update_scene(self.data, camera="evaluation", scene_option=self.scene_options)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
