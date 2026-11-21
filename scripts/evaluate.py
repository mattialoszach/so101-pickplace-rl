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
    parser.add_argument("--record-video", type=Path, metavar="PATH", help="Record the first episode to PATH.mp4")
    args = parser.parse_args()
    if args.record_video is not None:
        if args.record_video.suffix.lower() != ".mp4":
            parser.error("--record-video requires a path ending in .mp4")
        try:
            ffmpeg_executable()
        except RuntimeError as error:
            parser.error(str(error))

    model, config = load_checkpoint(args.checkpoint, args.algorithm)
    seed = args.seed if args.seed is not None else config.get("eval_seed", 1042)
    render_mode = "rgb_array" if args.record_video else None
    with closing(make_env(config, render_mode, randomization=args.randomization)) as env:
        metrics = evaluate(
            model, env, episodes=args.episodes, seed=seed,
            deterministic=not args.stochastic, video_path=args.record_video,
        )
    print(f"{'Stochastic' if args.stochastic else 'Deterministic'} evaluation over {args.episodes} episodes")
    print(f"Placement success {metrics['success_rate']:.1%} | Grasp {metrics['grasp_rate']:.1%} | Lift {metrics['lift_rate']:.1%}")
    if "clean_success_rate" in metrics:
        print(
            f"Contact-free placements {metrics['clean_success_rate']:.1%} | Post contact {metrics['obstacle_contact_rate']:.1%}"
        )
        if "mean_steps_to_clean_success" in metrics:
            print(f"Mean steps to contact-free placement {metrics['mean_steps_to_clean_success']:.1f}")
    print(f"Mean return {metrics['mean_reward']:.2f} | Mean episode length {metrics['mean_episode_length']:.1f}")
    if "mean_steps_to_success" in metrics:
        print(f"Mean steps to success {metrics['mean_steps_to_success']:.1f}")
    else:
        print("Mean steps to success unavailable (zero successful episodes)")
    if args.record_video:
        print(f"Saved {args.record_video}")


if __name__ == "__main__":
    main()
