import argparse
from contextlib import closing
from pathlib import Path

from so101_rl.checkpoints import add_checkpoint_arguments, load_checkpoint, make_env, positive_int
from so101_rl.rollouts import evaluate
from so101_rl.video import ffmpeg_executable


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved SO-101 policy.")
    add_checkpoint_arguments(parser)
    parser.add_argument("--episodes", type=positive_int, default=100)
    parser.add_argument("--stochastic", action="store_true", help="Sample actions from the saved policy")
    parser.add_argument("--randomization", type=float, help="Override the cube and bowl XY offset range in metres")
    parser.add_argument("--record-video", type=Path, metavar="PATH", help="Record the first episode to PATH.mp4")
    args = parser.parse_args()
    if args.randomization is not None and not 0 <= args.randomization <= 0.015:
        parser.error("--randomization must be between 0 and 0.015 metres")
    if args.record_video is not None:
        if args.record_video.suffix.lower() != ".mp4":
            parser.error("--record-video requires a path ending in .mp4")
        try:
            ffmpeg_executable()
        except RuntimeError as error:
            parser.error(str(error))

    model, config = load_checkpoint(args.checkpoint, args.algorithm)
    if args.randomization is not None:
        config.setdefault("env", {})["randomization"] = args.randomization
    seed = args.seed if args.seed is not None else config.get("eval_seed", 1042)
    with closing(make_env(config, "rgb_array" if args.record_video else None)) as env:
        metrics = evaluate(
            model, env, episodes=args.episodes, seed=seed,
            deterministic=not args.stochastic, video_path=args.record_video,
        )
    print(f"{'Stochastic' if args.stochastic else 'Deterministic'} evaluation over {args.episodes} episodes")
    print(f"Placement success {metrics['success_rate']:.1%} | Grasp {metrics['grasp_rate']:.1%} | Lift {metrics['lift_rate']:.1%}")
    print(f"Mean return {metrics['mean_reward']:.2f} | Mean episode length {metrics['mean_episode_length']:.1f}")
    if "mean_steps_to_success" in metrics:
        print(f"Mean steps to success {metrics['mean_steps_to_success']:.1f}")
    else:
        print("Mean steps to success unavailable (zero successful episodes)")
    if args.record_video:
        print(f"Saved {args.record_video}")


if __name__ == "__main__":
    main()
