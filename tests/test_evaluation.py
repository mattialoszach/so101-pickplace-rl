from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

from so101_rl.env import PickPlaceEnv
from so101_rl.rollouts import evaluate
from so101_rl.training import PeriodicEvaluation


class OpenGripperPolicy:
    def predict(self, observation, deterministic):
        assert deterministic
        return np.array([0, 0, 0, 1]), None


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


def test_evaluation_uses_training_steps_and_runs_final_boundary_once(monkeypatch, tmp_path):
    env = PickPlaceEnv()
    callback = PeriodicEvaluation(
        env, tmp_path, every=10000, episodes=1, seed=42, final_step=20000, record_video=False
    )
    callback.model = SimpleNamespace(num_timesteps=0)
    callback.locals = {"infos": []}
    evaluated = []
    monkeypatch.setattr(callback, "_evaluate", lambda: evaluated.append(callback.model.num_timesteps))

    for step in (9999, 10000, 10001, 19999, 20000):
        callback.model.num_timesteps = step
        callback.on_step()

    assert evaluated == [10000]
    callback.on_training_end()
    assert evaluated == [10000, 20000]
    env.close()
