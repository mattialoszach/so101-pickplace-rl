import numpy as np
import pytest

from so101_rl.demonstrations import PickPlaceTeacher
from so101_rl.env import PickPlaceEnv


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
