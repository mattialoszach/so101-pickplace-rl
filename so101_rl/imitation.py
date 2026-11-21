from contextlib import nullcontext
from dataclasses import dataclass
from math import isfinite

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .demonstrations import PickPlaceTeacher
from .env import PickPlaceEnv


_Dataset = tuple[torch.Tensor, torch.Tensor]


class RelativeFeatures(BaseFeaturesExtractor):
    """Scale metres and radians inside the saved policy."""

    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=observation_space.shape[0])
        self.register_buffer("center", torch.tensor([0., -.6, .85, 1.32, .0487, .35, 0., 0., 0., 0., 0., 0.]))
        self.register_buffer("scale", torch.tensor([2., 2., 2., 2., 2., 2., 20., 20., 20., 10., 10., 10.]))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return (observations - self.center) * self.scale


class ClutterFeatures(RelativeFeatures):
    def __init__(self, observation_space):
        super().__init__(observation_space)
        self.center = torch.cat((self.center, torch.zeros(22)))
        joint_velocity = [0.2] * 6
        cube_pose_and_velocity = [2.] * 4 + [4.] * 3 + [0.08] * 3
        obstacle_and_progress = [16.] * 3 + [1.] * 3
        extra_scale = torch.tensor(joint_velocity + cube_pose_and_velocity + obstacle_and_progress)
        self.scale = torch.cat((self.scale, extra_scale))


@dataclass(frozen=True)
class DemonstrationConfig:
    episodes: int = 200
    updates: int = 3600
    correction_episodes: int = 100
    correction_updates: int = 2000
    seed: int = 5000
    correction_seed: int = 7100
    actor_regularization: float = 1000.0
    successful_only: bool = False

    def __post_init__(self):
        for count in (self.episodes, self.updates, self.correction_episodes, self.correction_updates):
            if type(count) is not int or count < 1:
                raise ValueError("Demonstration episode and update counts must be positive integers")
        if not isfinite(self.actor_regularization) or self.actor_regularization < 0:
            raise ValueError("Demonstration actor regularization must be finite and nonnegative")


def _collect(
    model: SAC | PPO,
    env: PickPlaceEnv,
    *,
    episodes: int,
    seed: int,
    policy_probability: float,
    successful_only: bool,
    rng: np.random.Generator,
) -> _Dataset:
    observations, labels = [], []
    placements = 0
    replay = model.replay_buffer if isinstance(model, SAC) else None
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        teacher = PickPlaceTeacher(env)
        transitions = []
        ended = False
        while not ended:
            label = teacher.action()
            action = label
            if policy_probability and rng.random() < policy_probability:
                action, _ = model.predict(observation, deterministic=True)
            next_observation, reward, terminated, truncated, _ = env.step(action)
            ended = terminated or truncated
            transitions.append((observation, label, next_observation, action, reward, ended))
            observation = next_observation

        if terminated:
            placements += 1
        for obs, label, next_obs, executed, reward, done in transitions:
            if terminated or not successful_only:
                observations.append(obs)
                labels.append(label)
            if terminated and replay is not None:
                replay.add(obs[None], next_obs[None], executed[None], np.array([reward]), np.array([done]), [{}])

    source = "Teacher corrections" if policy_probability else "Teacher demonstrations"
    print(f"{source} | {placements}/{episodes} placements | {len(observations):,} labeled actions", flush=True)
    if not policy_probability and not placements:
        raise RuntimeError("The demonstration controller did not complete a placement")
    inputs = np.asarray(observations, dtype=np.float32).reshape(-1, *env.observation_space.shape)
    actions = np.asarray(labels, dtype=np.float32).reshape(-1, *env.action_space.shape)
    return torch.as_tensor(inputs, device=model.device), torch.as_tensor(actions, device=model.device)


def _imitation_loss(model: SAC | PPO, dataset: _Dataset, rng: np.random.Generator) -> torch.Tensor:
    observations, actions = dataset
    indices = rng.integers(len(observations), size=256)
    observations, actions = observations[indices], actions[indices]
    if isinstance(model, PPO):
        mean = model.policy.get_distribution(observations).distribution.mean
        return (mean - actions).square().mean()
    mean, _, _ = model.actor.get_action_dist_params(observations)
    motion_loss = (torch.tanh(mean[:, :3]) - actions[:, :3]).square().mean()
    gripper_loss = binary_cross_entropy_with_logits(mean[:, 3], (actions[:, 3] > 0).float())
    return motion_loss + 0.07 * gripper_loss


def warm_start(model: SAC | PPO, env: PickPlaceEnv, settings: DemonstrationConfig, seed: int) -> _Dataset:
    """Fit the actor to demonstrations then add corrections on learner-visited states."""
    rng = np.random.default_rng(seed)
    if isinstance(model, SAC):
        with torch.no_grad():
            model.actor.log_std.weight.zero_()
            model.actor.log_std.bias.fill_(-3.3)
        parameters = model.actor.parameters()
    else:
        parameters = model.policy.parameters()
    optimizer = torch.optim.Adam(parameters, lr=0.001)

    def fit(dataset: _Dataset, updates: int) -> None:
        model.policy.set_training_mode(True)
        for _ in range(updates):
            optimizer.zero_grad()
            loss = _imitation_loss(model, dataset, rng)
            loss.backward()
            optimizer.step()
        print(f"Imitation | {updates:,} updates | last batch loss {loss.item():.4f}", flush=True)

    demos = _collect(
        model, env, episodes=settings.episodes, seed=settings.seed, policy_probability=0.0,
        successful_only=settings.successful_only, rng=rng,
    )
    fit(demos, settings.updates)
    corrections = _collect(
        model, env, episodes=settings.correction_episodes, seed=settings.correction_seed,
        policy_probability=0.4, successful_only=settings.successful_only, rng=rng,
    )
    if not len(corrections[0]):
        return demos
    combined = (torch.cat((demos[0], corrections[0])), torch.cat((demos[1], corrections[1])))
    fit(combined, settings.correction_updates)
    optimizer.zero_grad(set_to_none=True)
    return combined


def regularize_actor(model: SAC, dataset: _Dataset, weight: float, seed: int):
    """Add the teacher loss to SAC's actor gradient before each optimizer step."""
    if not weight:
        return nullcontext()
    rng = np.random.default_rng(seed)
    parameters = tuple(model.actor.mu.parameters()) + tuple(model.actor.latent_pi.parameters())

    def add_imitation_gradient(optimizer, args, kwargs):
        with torch.enable_grad():
            loss = weight * _imitation_loss(model, dataset, rng)
            gradients = torch.autograd.grad(loss, parameters)
        for parameter, gradient in zip(parameters, gradients):
            parameter.grad.add_(gradient)

    return model.actor.optimizer.register_step_pre_hook(add_imitation_gradient)
