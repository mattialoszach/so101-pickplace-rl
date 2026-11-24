import argparse
from contextlib import ExitStack
import csv
from pathlib import Path

from so101_rl.checkpoints import load_checkpoint, make_env, positive_int, randomization_range
from so101_rl.demonstrations import PickPlaceTeacher
from so101_rl.rollouts import Episode, evaluate


class ScriptedPolicy:
    def __init__(self, env, *, avoid_obstacle=True):
        self.env = env
        self.avoid_obstacle = avoid_obstacle

    def predict(self, observation, deterministic):
        if self.env.elapsed_steps == 0:
            self.teacher = PickPlaceTeacher(self.env, avoid_obstacle=self.avoid_obstacle)
        return self.teacher.action(), None


def main():
    parser = argparse.ArgumentParser(description="Compare scripted, imitation, and RL policies on matched resets.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--compare-run-dir", type=Path, action="append", default=[], help="Include another training run",
    )
    parser.add_argument("--episodes", type=positive_int, default=300)
    parser.add_argument("--seed", type=int, default=98000)
    parser.add_argument("--arm-kp", type=float, help="Use this arm position gain for every controller in the benchmark")
    parser.add_argument("--arm-kv", type=float, help="Use this arm velocity gain for every controller in the benchmark")
    parser.add_argument(
        "--randomization", type=randomization_range, nargs="+",
        help="XY offset ranges in metres (defaults to the run range for clutter, or the workspace sweep)",
    )
    parser.add_argument("--output", type=Path, required=True, help="Write the results to a new CSV file")
    parser.add_argument("--episode-output", type=Path, help="Write a second CSV with each seed and outcome")
    args = parser.parse_args()
    if args.episode_output is not None and args.episode_output.resolve() == args.output.resolve():
        parser.error("The summary and episode CSV paths must be different")

    policies = []
    for run in (args.run_dir, *args.compare_run_dir):
        checkpoints = run / "checkpoints"
        imitation, run_config = load_checkpoint(checkpoints / "policy_0.zip", None)
        trained, _ = load_checkpoint(checkpoints / "best_policy.zip", None)
        if run == args.run_dir:
            config = run_config
        if run_config["env"]["observation_mode"] != config["env"]["observation_mode"]:
            parser.error("All runs must use the same observation mode")
        algorithm = run_config.get("algorithm", "sac").upper()
        prefix = f"{run.name} | " if args.compare_run_dir else ""
        selected_name = f"Imitation + {algorithm}" if trained.num_timesteps else "Selected (imitation)"
        policies.extend(((prefix + "Imitation", imitation), (prefix + selected_name, trained)))

    for key in ("arm_kp", "arm_kv"):
        override = getattr(args, key)
        if override is not None:
            config["env"][key] = override
    clutter = config["env"]["observation_mode"] == "clutter"
    default_ranges = [config["env"].get("randomization", 0.0)] if clutter else [0.015, 0.030, 0.045, 0.060]
    columns = ["randomization_mm", "controller", "first_seed", "episodes", "grasps", "lifts", "placements"]
    if clutter:
        columns.extend(["contact_free_placements", "post_contacts", "mean_steps_to_contact_free_placement"])
    columns.extend(["arm_kp", "arm_kv", "online_steps"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as files:
        detail_writer = None
        if args.episode_output is not None:
            args.episode_output.parent.mkdir(parents=True, exist_ok=True)
            detail_writer = csv.writer(files.enter_context(args.episode_output.open("x", newline="")))
            detail_writer.writerow(["randomization_mm", "controller", "seed", "steps", "placed", "post_contact_steps"])
        output = files.enter_context(args.output.open("x", newline=""))
        writer = csv.writer(output)
        writer.writerow(columns)
        for randomization in sorted(set(args.randomization or default_ranges)):
            spread = round(randomization * 1000, 6)
            with make_env(config, randomization=randomization) as env:
                arm_kp = env.model.actuator_gainprm[0, 0]
                arm_kv = -env.model.actuator_biasprm[0, 2]
                print(f"Shared evaluation dynamics | arm kp={arm_kp:g} | arm kv={arm_kv:g}", flush=True)
                scripted = [("Scripted", ScriptedPolicy(env))]
                if clutter:
                    scripted = [
                        ("Scripted (original)", ScriptedPolicy(env, avoid_obstacle=False)),
                        ("Scripted (post-aware)", ScriptedPolicy(env)),
                    ]
                for name, policy in (*scripted, *policies):
                    def write_episode(seed: int, episode: Episode) -> None:
                        detail_writer.writerow([
                            spread, name, seed, episode.steps, int(episode.success), episode.obstacle_contact_steps,
                        ])

                    metrics = evaluate(
                        policy, env, episodes=args.episodes, seed=args.seed,
                        on_episode=write_episode if detail_writer is not None else None,
                    )
                    grasps, lifts, placements = (
                        round(metrics[key] * args.episodes) for key in ("grasp_rate", "lift_rate", "success_rate")
                    )
                    row = [spread, name, args.seed, args.episodes, grasps, lifts, placements]
                    summary = f"({metrics['success_rate']:.1%}) | grasps {grasps} | lifts {lifts}"
                    if clutter:
                        clean = round(metrics["clean_success_rate"] * args.episodes)
                        contacts = round(metrics["obstacle_contact_rate"] * args.episodes)
                        speed = metrics.get("mean_steps_to_clean_success")
                        row.extend((clean, contacts, round(speed, 2) if speed is not None else None))
                        summary += f" | contact-free {clean} | post contacts {contacts}"
                        if speed is not None:
                            summary += f" | {speed:.1f} steps to contact-free placement"
                    row.extend((arm_kp, arm_kv, getattr(policy, "num_timesteps", None)))
                    writer.writerow(row)
                    output.flush()
                    print(
                        f"±{spread:g} mm | {name} | placements {placements}/{args.episodes} {summary}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
