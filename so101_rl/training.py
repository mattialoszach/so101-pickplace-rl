from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from .env import PickPlaceEnv
from .rollouts import evaluate


class PeriodicEvaluation(BaseCallback):
    def __init__(
        self,
        env: PickPlaceEnv,
        run_dir: Path,
        *,
        every: int,
        episodes: int,
        seed: int,
        final_step: int,
        record_video: bool,
    ):
        super().__init__()
        self.env = env
        self.run_dir = run_dir
        self.every = every
        self.episodes = episodes
        self.seed = seed
        self.final_step = final_step
        self.record_video = record_video

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode_reward_components" in info:
                for key in ("is_success", "grasped", "lifted"):
                    self.logger.record_mean(f"rollout/{key}_rate", float(info[key]))
                for name, value in info["episode_reward_components"].items():
                    self.logger.record_mean(f"rollout/reward_{name}", value)

        if self.num_timesteps % self.every == 0 and self.num_timesteps != self.final_step:
            self._evaluate()
        return True

    def _on_training_end(self) -> None:
        self._evaluate()

    def _evaluate(self) -> None:
        step = self.model.num_timesteps
        checkpoint = self.run_dir / "checkpoints" / f"policy_{step}.zip"
        self.model.save(checkpoint)
        video = self.run_dir / "videos" / f"evaluation_{step}.mp4" if self.record_video else None
        metrics = evaluate(self.model, self.env, episodes=self.episodes, seed=self.seed, video_path=video)
        print(f"Step {step:,} | evaluation success {metrics['success_rate']:.1%} | {checkpoint}", flush=True)
        for key, value in metrics.items():
            self.logger.record(f"eval/{key}", value)
        self.logger.dump(step)
