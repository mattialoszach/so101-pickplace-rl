import argparse
from contextlib import closing
import math
from threading import Event
import time

import glfw
import mujoco.viewer

from so101_rl.checkpoints import add_checkpoint_arguments, load_checkpoint, make_env
from so101_rl.rollouts import rollout


def main():
    parser = argparse.ArgumentParser(description="Watch a saved SO-101 policy in MuJoCo's interactive viewer.")
    add_checkpoint_arguments(parser)
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed (default 1.0)")
    parser.add_argument("--stochastic", action="store_true", help="Sample actions from the saved policy")
    parser.add_argument("--next-on-enter", action="store_true", help="Press Enter in the viewer for the next reset")
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be positive and finite")
    model, config = load_checkpoint(args.checkpoint, args.algorithm)
    seed = args.seed if args.seed is not None else config.get("eval_seed", 1042)
    advance = Event()

    def on_key(key: int) -> None:
        if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            advance.set()

    with closing(make_env(config, randomization=args.randomization)) as env:
        env.reset(seed=seed)
        try:
            viewer = mujoco.viewer.launch_passive(
                env.model, env.data, key_callback=on_key if args.next_on_enter else None
            )
        except RuntimeError as error:
            parser.error(str(error))
        with viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = env.model.stat.center
                viewer.cam.distance = 0.65
                viewer.opt.geomgroup[3:] = 0
                viewer.opt.sitegroup[:] = 0
            delay = env.control_dt / args.speed
            episode = 1
            set_texts = getattr(viewer, "set_texts", None)

            def show_status(text: str) -> None:
                if args.next_on_enter and set_texts is not None:
                    overlay = f"Episode {episode}  |  Seed {seed}\n{text}"
                    set_texts((None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, overlay, None))

            def sync() -> bool:
                nonlocal next_frame
                if not viewer.is_running():
                    return False
                viewer.sync()
                next_frame += delay
                advance.wait(max(0, next_frame - time.monotonic()))
                return viewer.is_running() and not advance.is_set()

            while viewer.is_running():
                advance.clear()
                next_frame = time.monotonic()
                show_status("Playing  |  Enter for a new start")
                result = rollout(model, env, seed=seed, deterministic=not args.stochastic, on_frame=sync)
                if not viewer.is_running():
                    break
                if result is not None:
                    outcome = "Placed" if result.success else "Timed out"
                    if env.obstacle is not None:
                        contact = "post contact" if result.obstacle_contact_steps else "contact-free"
                        outcome = f"{outcome} ({contact})"
                    print(f"Seed {seed} | {outcome} after {result.steps} steps", flush=True)
                    if args.next_on_enter:
                        show_status(f"{outcome} in {result.steps} steps  |  Enter for a new start")
                        print("Press Enter in the MuJoCo window for the next start.", flush=True)
                        while viewer.is_running() and not advance.is_set():
                            viewer.sync()
                            advance.wait(0.05)
                seed += 1
                episode += 1


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
