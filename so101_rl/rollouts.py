from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from stable_baselines3.common.base_class import BaseAlgorithm

from .env import PickPlaceEnv
from .video import record_frames


@dataclass
class Episode:
    steps: int
    success: bool
    grasped: bool
    lifted: bool
    rewards: dict[str, float]
    obstacle_contact_steps: int = 0


def rollout(
    policy: BaseAlgorithm,
    env: PickPlaceEnv,
    *,
    seed: int,
    deterministic: bool = True,
    on_frame: Callable[[], bool] | None = None,
) -> Episode | None:
    observation, _ = env.reset(seed=seed)
    if on_frame is not None and not on_frame():
        return None
    for step in range(1, env.max_episode_steps + 1):
        action, _ = policy.predict(observation, deterministic=deterministic)
        observation, _, terminated, truncated, info = env.step(action)
        if on_frame is not None and not on_frame():
            return None
        if terminated or truncated:
            return Episode(
                step, info["is_success"], info["grasped"], info["lifted"],
                info["episode_reward_components"], info.get("obstacle_contact_steps", 0),
            )
    raise RuntimeError("Evaluation environment did not end the episode")


def evaluate(
    policy: BaseAlgorithm,
    env: PickPlaceEnv,
    *,
    episodes: int,
    seed: int,
    deterministic: bool = True,
    video_path: Path | None = None,
    on_episode: Callable[[int, Episode], None] | None = None,
) -> dict[str, float]:
    if episodes < 1:
        raise ValueError("Evaluation requires at least one episode")
    results = []
    for index in range(episodes):
        episode_seed = seed + index
        if index == 0 and video_path is not None:
            with record_frames(env, video_path) as capture:
                episode = rollout(policy, env, seed=episode_seed, deterministic=deterministic, on_frame=capture)
        else:
            episode = rollout(policy, env, seed=episode_seed, deterministic=deterministic)
        assert episode is not None
        results.append(episode)
        if on_episode is not None:
            on_episode(episode_seed, episode)
    metrics = {
        "mean_reward": float(np.mean([sum(ep.rewards.values()) for ep in results])),
        "mean_episode_length": float(np.mean([ep.steps for ep in results])),
        "success_rate": float(np.mean([ep.success for ep in results])),
        "grasp_rate": float(np.mean([ep.grasped for ep in results])),
        "lift_rate": float(np.mean([ep.lifted for ep in results])),
    }
    successes = [ep.steps for ep in results if ep.success]
    if successes:
        metrics["mean_steps_to_success"] = float(np.mean(successes))
    if env.obstacle is not None:
        clean_placements = [ep.steps for ep in results if ep.success and not ep.obstacle_contact_steps]
        metrics["clean_success_rate"] = len(clean_placements) / episodes
        metrics["obstacle_contact_rate"] = float(np.mean([ep.obstacle_contact_steps > 0 for ep in results]))
        if clean_placements:
            metrics["mean_steps_to_clean_success"] = float(np.mean(clean_placements))
    for component in results[0].rewards:
        metrics[f"reward_{component}"] = float(np.mean([ep.rewards[component] for ep in results]))
    return metrics
