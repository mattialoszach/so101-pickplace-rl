import mujoco
import numpy as np
import pytest

from so101_rl.demonstrations import PickPlaceTeacher
from so101_rl.env import PickPlaceEnv
from so101_rl.rewards import RewardConfig


@pytest.mark.parametrize("arm_kp", [None, 100, 200, 400])
def test_arm_gain_changes_only_arm_position_feedback(arm_kp):
    with PickPlaceEnv(arm_kp=arm_kp) as env:
        position_gains = [arm_kp if arm_kp is not None else 998.22] * 5 + [998.22]
        np.testing.assert_allclose(env.model.actuator_gainprm[:, 0], position_gains)
        np.testing.assert_allclose(-env.model.actuator_biasprm[:, 1], position_gains)
        np.testing.assert_allclose(env.model.actuator_biasprm[:, 2], [-2.731] * 6)
        np.testing.assert_allclose(env.model.actuator_forcerange[:, 1], [2.94] * 5 + [0.75])


@pytest.mark.parametrize("arm_kv", [0, 2, 3.5])
def test_arm_velocity_gain_leaves_position_gain_and_gripper_unchanged(arm_kv):
    with PickPlaceEnv(arm_kp=100, arm_kv=arm_kv) as env:
        np.testing.assert_allclose(env.model.actuator_gainprm[:, 0], [100] * 5 + [998.22])
        np.testing.assert_allclose(env.model.actuator_biasprm[:, 1], [-100] * 5 + [-998.22])
        np.testing.assert_allclose(env.model.actuator_biasprm[:, 2], [-arm_kv] * 5 + [-2.731])
        np.testing.assert_allclose(env.model.actuator_forcerange[:, 1], [2.94] * 5 + [0.75])


@pytest.mark.parametrize("arm_kv", [-1, np.inf, np.nan])
def test_arm_velocity_gain_must_be_finite_and_nonnegative(arm_kv):
    with pytest.raises(ValueError, match="arm_kv"):
        PickPlaceEnv(arm_kv=arm_kv)


@pytest.mark.parametrize("arm_kp", [0, -100, np.inf, np.nan])
def test_arm_gain_must_be_finite_and_positive(arm_kp):
    with pytest.raises(ValueError, match="arm_kp"):
        PickPlaceEnv(arm_kp=arm_kp)


@pytest.mark.parametrize(("seed", "randomization"), [(0, 0.0), (1, 0.01)])
def test_scripted_pick_and_place(seed, randomization):
    env = PickPlaceEnv(randomization=randomization)
    observation, _ = env.reset(seed=seed)
    assert env.observation_space.contains(observation)
    pinch, cube, bowl = env._positions()
    assert observation.shape == (12,)
    np.testing.assert_allclose(observation[:6], env.home)
    np.testing.assert_allclose(observation[6:9], cube - pinch)
    np.testing.assert_allclose(observation[9:], bowl - cube)
    x, y = cube[:2]
    bx, by = bowl[:2]
    waypoints = [
        ([x, y, 0.062], 1, 15),
        ([x, y, 0.014], 1, 18),
        ([x, y, 0.019], -1, 26),
        ([x, y, 0.078], -1, 20),
        ([bx, by, 0.078], -1, 35),
        ([bx, by, 0.058], -1, 15),
        ([bx, by, 0.058], 1, 38),
    ]
    for target, gripper, duration in waypoints:
        for _ in range(duration):
            delta = (target - env.data.site("pinch").xpos) / env.controller.position_scale
            action = np.clip(np.r_[delta, gripper], -1, 1)
            observation, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(observation)
            assert reward == sum(info["reward_components"].values())
            if terminated or truncated:
                break
        if terminated or truncated:
            break

    assert terminated and not truncated and info["is_success"]
    assert info["episode_reward_components"]["grasp"] == env.reward.grasp_bonus
    assert info["episode_reward_components"]["lift"] == env.reward.lift_bonus
    assert info["episode_reward_components"]["success"] == env.reward.success_reward
    env.reset(seed=seed)
    assert not env.grasped and not env.lifted and not env.episode_components
    env.close()


@pytest.mark.parametrize("seed", [5000, 7100])
def test_teacher_completes_randomized_pick_and_place(seed):
    with PickPlaceEnv(randomization=0.015) as env:
        env.reset(seed=seed)
        teacher = PickPlaceTeacher(env)
        for _ in range(env.max_episode_steps):
            action = teacher.action()
            assert env.action_space.contains(action)
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        assert terminated
        assert info["is_success"] and info["lifted"] and info["grasped"]


def test_time_limit_does_not_count_as_success():
    env = PickPlaceEnv(max_episode_steps=1)
    env.reset()
    _, _, terminated, truncated, info = env.step(np.array([0, 0, 0, 1]))
    assert truncated and not terminated and not info["is_success"]
    assert env.render() is None
    assert env.renderer is None
    env.close()


@pytest.mark.parametrize("randomization", [0.015, 0.06])
def test_randomized_resets_are_valid_and_reproducible(randomization):
    with PickPlaceEnv(randomization=randomization) as env:
        nominal = np.stack((env.model.qpos0[6:8], env.bowl_position[:2]))
        seed = 92003
        first, _ = env.reset(seed=seed)
        for test_seed in range(92000, 92020):
            env.reset(seed=test_seed)
            _, cube, bowl = env._positions()
            xy = np.stack((cube[:2], bowl[:2]))
            assert np.all(np.abs(xy - nominal) <= randomization)
            assert np.all(xy >= env.controller.workspace_low[:2] + env.workspace_margin)
            assert np.all(xy <= env.controller.workspace_high[:2] - env.workspace_margin)
            assert np.linalg.norm(xy[0] - xy[1]) >= env.start_clearance
            if randomization == 0.015:
                offsets = np.random.default_rng(test_seed).uniform(-0.015, 0.015, (2, 2))
                np.testing.assert_array_equal(xy, nominal + offsets)
        repeated, _ = env.reset(seed=seed)
        np.testing.assert_array_equal(repeated, first)


@pytest.mark.parametrize("randomization", [0.0, 0.06])
def test_clutter_reset_randomizes_observed_scene_reproducibly(randomization):
    with PickPlaceEnv(observation_mode="clutter", randomization=randomization) as env:
        first, _ = env.reset(seed=123)
        pinch, cube, bowl = env._positions()
        assert env.observation_space.contains(first)
        assert np.linalg.norm(cube[:2] - bowl[:2]) >= 0.148
        assert 0.049 <= env.obstacle_top[2] <= 0.065
        np.testing.assert_allclose(first[28:31], env.obstacle_top - pinch, atol=1e-8)
        assert not env._touching_obstacle()
        second, _ = env.reset(seed=124)
        assert not np.array_equal(first[:6], second[:6])
        assert not np.array_equal(first[18:22], second[18:22])
        assert not np.array_equal(first[28:31], second[28:31])
        repeated, _ = env.reset(seed=123)
        np.testing.assert_array_equal(first, repeated)


def test_post_contact_is_penalized_and_remembered_until_reset():
    with PickPlaceEnv(observation_mode="clutter", max_episode_steps=1, reward=RewardConfig(obstacle_penalty=0.65)) as env:
        env.reset(seed=123)
        env.data.qpos[6:9] = env.obstacle_top + [0, 0, 0.008]
        mujoco.mj_forward(env.model, env.data)
        assert env._touching_obstacle()
        obs, _, _, truncated, info = env.step(np.array([0, 0, 0, 1]))
        assert truncated
        assert info["obstacle_contact_steps"] == 1
        assert info["episode_reward_components"]["obstacle"] == -0.65
        assert obs[-1] == 1
        reset, _ = env.reset(seed=123)
        assert reset[-1] == 0
