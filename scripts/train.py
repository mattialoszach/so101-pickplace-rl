import argparse
from contextlib import closing, nullcontext
from datetime import datetime
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
import torch
import yaml

from so101_rl.checkpoints import ALGORITHMS, make_env, positive_int
from so101_rl.imitation import ClutterFeatures, DemonstrationConfig, RelativeFeatures, regularize_actor, warm_start
from so101_rl.training import PeriodicEvaluation
from so101_rl.video import ffmpeg_executable


def main():
    parser = argparse.ArgumentParser(description="Train SO-101 pick-and-place with separate policy evaluation.")
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="sac")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--arm-kp", type=float, help="Override the simulated arm position gain without changing the gripper")
    parser.add_argument("--arm-kv", type=float, help="Override the simulated arm velocity gain without changing the gripper")
    parser.add_argument("--total-steps", type=positive_int)
    parser.add_argument("--eval-every", type=positive_int, help="Override the training steps between evaluations")
    parser.add_argument("--eval-episodes", type=positive_int, help="Number of episodes per periodic evaluation")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cpu", help="PyTorch device for training (default cpu)")
    parser.add_argument("--record-video", action="store_true", help="Record one episode per evaluation")
    args = parser.parse_args()
    if args.record_video:
        try:
            ffmpeg_executable()
        except RuntimeError as error:
            parser.error(str(error))

    config_path = args.config or Path(__file__).resolve().parents[1] / "configs" / f"{args.algorithm}.yaml"
    config = yaml.safe_load(config_path.read_text())
    for key in ("total_steps", "eval_every", "eval_episodes", "seed"):
        override = getattr(args, key)
        if override is not None:
            config[key] = override
    for key in ("arm_kp", "arm_kv"):
        override = getattr(args, key)
        if override is not None:
            config.setdefault("env", {})[key] = override
    config.update(algorithm=args.algorithm, device=args.device, record_video=args.record_video)
    total_steps = positive_int(config["total_steps"])
    eval_every = positive_int(config["eval_every"])
    eval_episodes = positive_int(config["eval_episodes"])
    model_kwargs = dict(config["model"])
    demo_settings = None
    observation_mode = config.get("env", {}).get("observation_mode", "relative")
    features = {"relative": RelativeFeatures, "clutter": ClutterFeatures}
    policy_kwargs = dict(model_kwargs.get("policy_kwargs", {}))
    if "demonstrations" in config:
        if observation_mode not in features:
            parser.error("Demonstrations require relative or clutter observations")
        if model_kwargs.get("use_sde"):
            parser.error("Demonstrations require the default Gaussian actor")
        try:
            demo_settings = DemonstrationConfig(**config["demonstrations"])
        except (TypeError, ValueError) as error:
            parser.error(str(error))
        if args.algorithm == "sac":
            model_kwargs.setdefault("learning_starts", 0)
    if demo_settings is not None or observation_mode == "clutter":
        policy_kwargs["features_extractor_class"] = features[observation_mode]
        model_kwargs["policy_kwargs"] = policy_kwargs
    # PPO finishes its last rollout before updating the policy and ending training.
    final_step = total_steps
    if args.algorithm == "ppo":
        rollout_size = model_kwargs.get("n_steps", 2048)
        final_step = ((total_steps + rollout_size - 1) // rollout_size) * rollout_size
    torch.set_num_threads(config.get("torch_threads", 1))
    config.setdefault("eval_seed", 1042)

    run_dir = args.run_dir or Path("runs") / f"{args.algorithm}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if any(run_dir.iterdir()):
        parser.error(f"Run directory must be empty to avoid overwriting artifacts: {run_dir}")
    (run_dir / "checkpoints").mkdir()
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config))
    print(f"Training headlessly. Run directory {run_dir}", flush=True)

    with (
        closing(Monitor(make_env(config), filename=str(run_dir / "training"))) as train_env,
        closing(make_env(config, "rgb_array" if args.record_video else None)) as eval_env,
    ):
        model = ALGORITHMS[args.algorithm](
            "MlpPolicy",
            train_env,
            seed=config["seed"],
            device=args.device,
            tensorboard_log=str(run_dir / "tensorboard"),
            **model_kwargs,
        )
        actor_regularization = nullcontext()
        if demo_settings is not None:
            with closing(make_env(config)) as demo_env:
                dataset = warm_start(model, demo_env, demo_settings, config["seed"])
            if isinstance(model, SAC):
                print(f"Replay buffer | {model.replay_buffer.size():,} transitions from successful episodes", flush=True)
                actor_regularization = regularize_actor(model, dataset, demo_settings.actor_regularization, config["seed"])

        callback = PeriodicEvaluation(
            eval_env,
            run_dir,
            every=eval_every,
            episodes=eval_episodes,
            seed=config["eval_seed"],
            final_step=final_step,
            record_video=args.record_video,
            evaluate_initial=demo_settings is not None,
        )
        with actor_regularization:
            model.learn(total_timesteps=total_steps, callback=callback)


if __name__ == "__main__":
    main()
