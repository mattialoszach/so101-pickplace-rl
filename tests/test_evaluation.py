from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from stable_baselines3 import SAC

from so101_rl.checkpoints import load_checkpoint, make_env
from so101_rl.env import PickPlaceEnv
from so101_rl.rollouts import evaluate
from so101_rl.training import PeriodicEvaluation


class OpenGripperPolicy:
    def predict(self, observation, deterministic):
        assert deterministic
        return np.array([0, 0, 0, 1]), None


@pytest.mark.parametrize("mode", ["relative", "legacy", "clutter"])
def test_checkpoint_restores_observation_mode_without_run_config(tmp_path, mode):
    with PickPlaceEnv(observation_mode=mode, max_episode_steps=1) as env:
        checkpoint = tmp_path / "checkpoints" / "policy.zip"
        checkpoint.parent.mkdir()
        SAC("MlpPolicy", env, device="cpu", policy_kwargs={"net_arch": [8]}).save(checkpoint)

    model, config = load_checkpoint(checkpoint, algorithm="sac")
    with make_env(config) as restored:
        observation, _ = restored.reset()
        assert restored.observation_mode == mode
        assert restored.observation_space == model.observation_space
        action, _ = model.predict(observation, deterministic=True)
        assert restored.action_space.contains(action)


def test_checkpoint_run_config_restores_arm_gains(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "policy.zip"
    checkpoint.parent.mkdir()
    (tmp_path / "config.yaml").write_text("env: {arm_kp: 100, arm_kv: 2}\n")
    with PickPlaceEnv() as env:
        SAC("MlpPolicy", env, device="cpu", policy_kwargs={"net_arch": [8]}).save(checkpoint)

    _, config = load_checkpoint(checkpoint, algorithm="sac")
    with make_env(config) as env:
        np.testing.assert_allclose(env.model.actuator_gainprm[:5, 0], 100)
        np.testing.assert_allclose(env.model.actuator_biasprm[:5, 2], -2)


def test_evaluation_records_only_one_episode(monkeypatch, tmp_path):
    frames = []
    video_path = tmp_path / "evaluation_10000.mp4"

    @contextmanager
    def recorder(env, path):
        assert env.render_mode == "rgb_array"
        assert path == video_path

        def capture():
            frames.append(env.elapsed_steps)
            return True

        yield capture

    monkeypatch.setattr("so101_rl.rollouts.record_frames", recorder)
    env = PickPlaceEnv(render_mode="rgb_array", max_episode_steps=2)
    evaluate(OpenGripperPolicy(), env, episodes=3, seed=42)
    assert frames == [] and env.renderer is None
    metrics = evaluate(OpenGripperPolicy(), env, episodes=3, seed=42, video_path=video_path)
    assert metrics["success_rate"] == 0.0
    assert metrics["mean_episode_length"] == 2
    assert frames == [0, 1, 2]
    env.close()


def test_evaluation_waits_for_rollout_updates_and_runs_final_boundary_once(monkeypatch, tmp_path):
    env = PickPlaceEnv()
    callback = PeriodicEvaluation(
        env, tmp_path, every=10000, episodes=1, seed=42, final_step=20000, record_video=False
    )
    callback.model = SimpleNamespace(num_timesteps=0)
    callback.locals = {"infos": []}
    evaluated = []
    monkeypatch.setattr(callback, "_evaluate", lambda: evaluated.append(callback.model.num_timesteps))

    for step in (9999, 10000, 10240, 19999, 20000):
        callback.model.num_timesteps = callback.num_timesteps = step
        if step == 10000:
            callback._on_step()
        else:
            callback.on_rollout_start()

    assert evaluated == [10240]
    callback.on_training_end()
    assert evaluated == [10240, 20000]
    env.close()


def test_clutter_checkpoint_selection_prioritizes_contact_free_placement(monkeypatch, tmp_path):
    results = [(0.8, 0.6, 55), (1.0, 0.4, 30), (0.8, 0.6, 50)]
    scores = iter({
        "success_rate": success, "clean_success_rate": clean,
        "obstacle_contact_rate": 1 - clean, "mean_steps_to_clean_success": speed,
    } for success, clean, speed in results)
    monkeypatch.setattr("so101_rl.training.evaluate", lambda *args, **kwargs: next(scores))
    (tmp_path / "checkpoints").mkdir()
    with PickPlaceEnv(observation_mode="clutter") as env:
        callback = PeriodicEvaluation(env, tmp_path, every=1, episodes=2, seed=42, final_step=2, record_video=False)
        model = SimpleNamespace(logger=SimpleNamespace(record=lambda *args: None, dump=lambda _: None))
        model.save = lambda path: path.write_text(str(model.num_timesteps))
        callback.model = model
        best = tmp_path / "checkpoints" / "best_policy.zip"
        for step, expected in enumerate(("0", "0", "2")):
            model.num_timesteps = step
            callback._evaluate()
            assert best.read_text() == expected


def test_initial_checkpoint_survives_later_regression(monkeypatch, tmp_path):
    scores = iter([1.0, 1.0, 0.0])
    monkeypatch.setattr("so101_rl.training.evaluate", lambda *args, **kwargs: {"success_rate": next(scores)})
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    with PickPlaceEnv() as env:
        callback = PeriodicEvaluation(
            env, tmp_path, every=1, episodes=1, seed=42, final_step=2, record_video=False, evaluate_initial=True
        )
        model = SimpleNamespace(num_timesteps=0, logger=SimpleNamespace(record=lambda *args: None, dump=lambda _: None))
        model.save = lambda path: path.write_text(str(model.num_timesteps))
        callback.model = model
        callback._on_training_start()
        model.num_timesteps = 1
        callback._evaluate()
        model.num_timesteps = 2
        callback._on_training_end()
    assert (checkpoints / "policy_2.zip").read_text() == "2"
    assert (checkpoints / "best_policy.zip").read_text() == "0"
