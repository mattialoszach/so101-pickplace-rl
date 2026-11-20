import argparse
from contextlib import closing
import math
import time

import mujoco.viewer

from so101_rl.checkpoints import add_checkpoint_arguments, load_checkpoint, make_env
from so101_rl.rollouts import rollout


def main():
    parser = argparse.ArgumentParser(description="Watch a saved SO-101 policy in MuJoCo's interactive viewer.")
    add_checkpoint_arguments(parser)
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed (default 1.0)")
    parser.add_argument("--stochastic", action="store_true", help="Sample actions from the saved policy")
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be positive and finite")
    model, config = load_checkpoint(args.checkpoint, args.algorithm)
    seed = args.seed if args.seed is not None else config.get("eval_seed", 1042)

    with closing(make_env(config)) as env:
        env.reset(seed=seed)
        try:
            viewer = mujoco.viewer.launch_passive(env.model, env.data)
        except RuntimeError as error:
            parser.error(str(error))
        with viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = env.model.stat.center
                viewer.cam.distance = 0.65
                viewer.opt.geomgroup[3:] = 0
                viewer.opt.sitegroup[:] = 0
            delay = env.control_dt / args.speed
            next_frame = time.monotonic()

            def sync() -> bool:
                nonlocal next_frame
                if not viewer.is_running():
                    return False
                viewer.sync()
                next_frame += delay
                time.sleep(max(0, next_frame - time.monotonic()))
                return viewer.is_running()

            while viewer.is_running():
                result = rollout(model, env, seed=seed, deterministic=not args.stochastic, on_frame=sync)
                if result is None:
                    break
                outcome = "placed" if result.success else "timed out"
                print(f"Episode {outcome} after {result.steps} steps", flush=True)
                seed += 1


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
