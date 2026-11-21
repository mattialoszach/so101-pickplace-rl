import argparse
from pathlib import Path

from stable_baselines3 import PPO, SAC
import torch
import yaml

from .env import OBSERVATION_SHAPES, PickPlaceEnv
from .rewards import RewardConfig


ALGORITHMS = {"sac": SAC, "ppo": PPO}


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def make_env(config: dict, render_mode: str | None = None) -> PickPlaceEnv:
    settings = config.get("env", {})
    reward = RewardConfig(gamma=config.get("model", {}).get("gamma", 0.99), **config.get("reward", {}))
    return PickPlaceEnv(render_mode=render_mode, reward=reward, **settings)


def add_checkpoint_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--algorithm", choices=ALGORITHMS, help="Algorithm for checkpoints moved outside their run")
    parser.add_argument("--seed", type=int, help="First evaluation seed (defaults to the run's evaluation seed)")


def load_checkpoint(path: Path, algorithm: str | None):
    run_config = path.parent.parent / "config.yaml"
    if run_config.is_file():
        config = yaml.safe_load(run_config.read_text())
    else:
        config = {}
    torch.set_num_threads(config.get("torch_threads", 1))
    model = ALGORITHMS[algorithm or config.get("algorithm", "sac")].load(path, device="cpu")
    shape = model.observation_space.shape
    for mode, expected in OBSERVATION_SHAPES.items():
        if shape == expected:
            config.setdefault("env", {})["observation_mode"] = mode
            break
    else:
        raise ValueError(f"Unsupported checkpoint observation shape {shape}")
    return model, config
