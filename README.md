# SO-101 Pick-and-Place

I wanted to see whether a learned controller could improve on a pick-and-place script. The task is to pick up a cube with an SO-101 arm and drop it into a bowl in MuJoCo. For the obstacle version, I put a post between the cube and the bowl and randomized the scene on every reset.

| Seed 190000 | Seed 190001 | Seed 190002 |
| :---: | :---: | :---: |
| <img src="docs/media/bc-ppo-kp100-190000.gif" width="260" alt="SO-101 carries the cube past a post and releases it into the bowl"> | <img src="docs/media/bc-ppo-kp100-190001.gif" width="260" alt="SO-101 picks and places the cube from a different starting position"> | <img src="docs/media/bc-ppo-kp100-190002.gif" width="260" alt="SO-101 places the cube in a third randomized scene"> |

Three consecutive held-out rollouts from the **BC + PPO** checkpoint trained at `kp=100`, played at two-thirds speed. Each completed without touching the post.

## Results

I tested each controller at `kp=100`, `kv=2.731` on the same 1,000 held-out resets (seeds 190000–190999). The cube and bowl can shift by up to 60 mm along either horizontal axis. The cube's orientation, the arm's starting pose, and the post's position and height also vary. A placement counts once the released cube settles in the bowl. It counts as contact-free if neither the arm nor the cube touched the post at any point.

| Controller | Selected PPO step | Placements | Contact-free placements | Episodes with post contact |
| --- | ---: | ---: | ---: | ---: |
| Direct waypoint script | — | 85.2% | 59.9% | 36.9% |
| Post-aware script | — | 77.7% | 66.4% | 28.2% |
| BC before PPO (seed 42) | 0 | 85.4% | 62.9% | 31.2% |
| **BC + PPO (seed 42)** | **376,832** | **98.9%** | **88.8%** | **10.4%** |
| BC before PPO (seed 173) | 0 | 49.1% | 35.9% | 29.3% |
| BC + PPO (seed 173) | 393,216 | 95.3% | 86.4% | 11.7% |

The best validation policy (seed 42) took 2.12 seconds on average for a contact-free placement. Without retraining, it placed 97.2% of cubes at both `kp=80` and `kp=120` (85.6% and 87.4% contact-free, respectively).

`kp=100` makes the simulated arm less stiff, but whether it better matches a physical SO-101 is unverified. These gains are not servo firmware settings, and the clutter policy uses simulator observations that the hardware adapter does not yet provide.

[Benchmark, damping sweep, and reproduction commands](docs/experiments.md#full-kp100-obstacle-benchmark)

## How I trained it

1. **Behavioral cloning (BC).** I trained the policy to copy a scripted controller that uses simulator state and raises its carry path based on the post's height. The script placed the cube in 330 of 420 demonstration attempts.
2. **DAgger-style corrections.** For one more batch of 200 episodes, each step had a 40% chance of using the learner's action. The script labeled every state the mixed policy reached. I added labels from successful episodes to the demonstration data and trained on the combined set. The BC checkpoints in the table come from the end of this stage.
3. **RL fine-tuning.** Each seed trained for 393,216 online PPO steps, with a bonus for contact-free placements and penalties for time and post contact. I chose checkpoints on 200 separate validation seeds, prioritizing contact-free placement rate.

## Action and observation spaces

**Action space.** The policy outputs four continuous `float32` values in `[-1, 1]`: `[dx, dy, dz, gripper]`. The first three request a world-frame displacement of the gripper's pinch point, up to 18 mm per axis per step before workspace clipping. The fourth sets a gripper angle, interpolating from closed (`-1`, −0.12 rad) to open (`+1`, 0.65 rad). The policy does not command torques or wrist orientation.

**Observation space.** The [environment](so101_rl/env.py) returns a flat `float32` vector of simulator state, not camera images. The Gymnasium `Box` declares no finite bounds. The obstacle policy uses `clutter` (34 values); the default `relative` mode uses just the first 12:

| Indices (zero-based) | Values |
| --- | --- |
| 0–5 | Six joint angles in radians, including the gripper |
| 6–8 | Cube center minus pinch point (world-frame XYZ, metres) |
| 9–11 | Bowl target minus cube center (world-frame XYZ, metres) |
| 12–17 | Six joint angular velocities (rad/s) |
| 18–21 | Cube orientation quaternion `(w, x, y, z)`, with nonnegative `w` |
| 22–27 | Cube linear velocity (m/s), then angular velocity (rad/s) |
| 28–30 | Post top center minus pinch point (world-frame XYZ, metres) |
| 31–33 | Normalized consecutive steps with both jaws touching the cube, whether the cube has been lifted, and whether the post has been touched at any point in the episode |

### Control stack

1. **Choose an action.** The original and post-aware [scripts](so101_rl/demonstrations.py) use phases such as approach, grasp, lift, carry, and release, with proportional moves toward waypoints. The post-aware variant raises the carry height based on the post's height. Policies trained with BC and RL output the same four commands.
2. **Compute joint targets (IK).** The [Cartesian controller](so101_rl/controller.py) clips the requested pinch position to the workspace, then uses damped least-squares inverse kinematics to calculate five arm joint targets while aiming the gripper down. The gripper angle is set separately.
3. **Track joint targets (PD).** MuJoCo's [position actuators](so101_rl/assets/so101/so101.xml) use proportional position feedback and velocity damping. The five arm joints use `kp=100`, `kv=2.731` in this benchmark, and the gripper is configured separately. The script or policy and IK update the targets at 25 Hz; the actuators track each set of targets over eight 5 ms physics steps (200 Hz).

There is no separate trajectory planner: the scripts follow waypoints step by step, and the learned policies choose only the next action. Neither computes a time-parameterized path or checks candidate paths for collisions.

## Run it locally

Use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

### Download the trained policy

The [seed-42 `kp=100` release on Hugging Face](https://huggingface.co/0xMattia/so101-bc-ppo/tree/kp100) includes the exact checkpoint used for the benchmark. Download [`config.yaml`](https://huggingface.co/0xMattia/so101-bc-ppo/resolve/kp100/config.yaml) to `runs/clutter_kp100/seed42/` and [`best_policy.zip`](https://huggingface.co/0xMattia/so101-bc-ppo/resolve/kp100/checkpoints/best_policy.zip) to its `checkpoints/` subdirectory. Keep both files together in that layout so evaluation and replay use the correct gains. Then run `uv sync --locked` and use the viewer command below; no training is required.

### Train and evaluate

To reproduce training instead, start with an empty run directory and run these commands from the repository root:

```bash
uv sync --locked
uv run python scripts/train.py --algorithm ppo \
  --config configs/ppo_clutter_kp100.yaml --run-dir runs/clutter_kp100/seed42
uv run python scripts/evaluate.py \
  --checkpoint runs/clutter_kp100/seed42/checkpoints/best_policy.zip \
  --episodes 1000 --seed 190000
```

Start training with an empty run directory. Training writes the config, checkpoints, and TensorBoard logs there. The evaluator reads `config.yaml` to recover the scene settings.

### Watch in MuJoCo

Run this on macOS; on Linux or Windows, use `python` in place of `mjpython`. The viewer plays the first episode and holds the final frame. Press **Enter in the MuJoCo window** to load the next randomized scene. The seed increments on each press, so the sequence is reproducible.

```bash
uv run mjpython scripts/visualize.py \
  --checkpoint runs/clutter_kp100/seed42/checkpoints/best_policy.zip \
  --seed 190000 --speed 0.67 --next-on-enter
```

## References

- Behavioral cloning background. Pomerleau (1988), [*ALVINN: An Autonomous Land Vehicle in a Neural Network*](https://proceedings.neurips.cc/paper_files/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html).
- DAgger. Ross, Gordon, and Bagnell (2011), [*A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*](https://proceedings.mlr.press/v15/ross11a.html).
- PPO. Schulman et al. (2017), [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347).
- Stable-Baselines3. Raffin et al. (2021), [*Stable-Baselines3: Reliable Reinforcement Learning Implementations*](https://www.jmlr.org/papers/v22/20-1364.html).
- MuJoCo. Todorov, Erez, and Tassa (2012), [*MuJoCo: A Physics Engine for Model-Based Control*](https://doi.org/10.1109/IROS.2012.6386109).

The SO-101 model and meshes come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101). The upstream [Apache 2.0 license](so101_rl/assets/so101/LICENSE) applies to those assets.
