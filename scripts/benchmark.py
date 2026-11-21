import argparse
import csv
from pathlib import Path

from so101_rl.checkpoints import load_checkpoint, make_env, positive_int, randomization_range
from so101_rl.demonstrations import PickPlaceTeacher
from so101_rl.rollouts import evaluate


class ScriptedPolicy:
    def __init__(self, env):
        self.env = env

    def predict(self, observation, deterministic):
        if self.env.elapsed_steps == 0:
            self.teacher = PickPlaceTeacher(self.env)
        return self.teacher.action(), None


def main():
    parser = argparse.ArgumentParser(description="Compare the scripted, imitation, and SAC policies on matched resets.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=positive_int, default=300)
    parser.add_argument("--seed", type=int, default=98000)
    parser.add_argument(
        "--randomization", type=randomization_range, nargs="+", default=[0.015, 0.030, 0.045, 0.060],
        help="XY offset ranges to benchmark in metres",
    )
    parser.add_argument("--output", type=Path, required=True, help="Write the results to a new CSV file")
    args = parser.parse_args()

    checkpoints = args.run_dir / "checkpoints"
    imitation, config = load_checkpoint(checkpoints / "policy_0.zip", None)
    trained, _ = load_checkpoint(checkpoints / "best_policy.zip", None)
    selected_name = "Imitation + SAC" if trained.num_timesteps else "Selected (imitation)"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["randomization_mm", "controller", "first_seed", "episodes", "grasps", "lifts", "placements"])
        for randomization in sorted(set(args.randomization)):
            spread = round(randomization * 1000, 6)
            with make_env(config, randomization=randomization) as env:
                policies = (("Scripted", ScriptedPolicy(env)), ("Imitation", imitation), (selected_name, trained))
                for name, policy in policies:
                    metrics = evaluate(policy, env, episodes=args.episodes, seed=args.seed)
                    grasps, lifts, placements = (
                        round(metrics[key] * args.episodes) for key in ("grasp_rate", "lift_rate", "success_rate")
                    )
                    writer.writerow([spread, name, args.seed, args.episodes, grasps, lifts, placements])
                    output.flush()
                    print(
                        f"±{spread:g} mm | {name} | placements {placements}/{args.episodes} "
                        f"({metrics['success_rate']:.1%}) | grasps {grasps} | lifts {lifts}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
