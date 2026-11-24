import argparse
import csv
import sys

import mujoco
import numpy as np

from so101_rl.env import PickPlaceEnv


def step_metrics(env: PickPlaceEnv) -> tuple[float, float, float, float]:
    magnitude = np.deg2rad(5)
    errors_40ms = []
    errors_400ms = []
    overshoots = []
    for joint in range(5):
        for direction in (-1, 1):
            env.reset(seed=0)
            mujoco.mj_step(env.model, env.data, nstep=200)
            settled = env.data.qpos[joint]
            env.data.ctrl[joint] += direction * magnitude
            travel = []
            for _ in range(10 * env.frame_skip):
                mujoco.mj_step(env.model, env.data)
                travel.append(direction * (env.data.qpos[joint] - settled))
            errors_40ms.append(magnitude - travel[env.frame_skip - 1])
            errors_400ms.append(magnitude - travel[-1])
            overshoots.append(max(0.0, max(travel) - magnitude))
    return (
        float(np.rad2deg(np.sqrt(np.mean(np.square(errors_40ms))))),
        float(np.rad2deg(np.sqrt(np.mean(np.square(errors_400ms))))),
        float(np.rad2deg(np.mean(overshoots))),
        float(np.rad2deg(max(overshoots))),
    )


def main():
    parser = argparse.ArgumentParser(description="Compare unloaded ±5° joint step responses at home in MuJoCo.")
    parser.add_argument("--arm-kp", type=float, default=100)
    parser.add_argument("--arm-kv", type=float, nargs="+", default=[1.5, 2, 2.731, 3.5, 5])
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["arm_kp", "arm_kv", "rmse_40ms_deg", "rmse_400ms_deg", "mean_overshoot_deg", "max_overshoot_deg"])
    for arm_kv in args.arm_kv:
        with PickPlaceEnv(arm_kp=args.arm_kp, arm_kv=arm_kv) as env:
            metrics = step_metrics(env)
        writer.writerow([f"{args.arm_kp:g}", f"{arm_kv:g}", *(f"{value:.3f}" for value in metrics)])


if __name__ == "__main__":
    main()
