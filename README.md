# SO-101 Pick-and-Place RL

Train a simulated SO-101 arm to grasp a cube, lift it, and release it into a bowl. SAC is the default algorithm. PPO is available with `--algorithm ppo`. The policy uses six joint positions and two relative XYZ vectors to control Cartesian gripper motion.

## Train headlessly

```bash
uv sync
uv run python scripts/train.py --run-dir runs/sac_trial
```

The training environment never creates a renderer. Every 10,000 training transitions, the script saves a checkpoint and runs five deterministic episodes in a separate evaluation environment. It saves and evaluates the final policy after the last optimizer update, including when training ends between scheduled evaluations.

```text
runs/sac_trial/
  checkpoints/policy_10000.zip
  checkpoints/policy_20000.zip
  checkpoints/policy_200000.zip
  tensorboard/
  config.yaml
```

`--total-steps`, `--eval-every`, and `--eval-episodes` override the YAML configuration. Runs use one simulation environment for training and default to CPU for MuJoCo and PyTorch. To try PyTorch on Apple Silicon's GPU, pass `--device mps`.

```bash
uv run tensorboard --logdir runs/sac_trial/tensorboard
```

TensorBoard shows episode returns, evaluation success, episode length, steps to success, reward components, and algorithm losses. Reward totals are raw environment returns.

## Train with demonstrations

The demonstration-assisted SAC configuration learns from full pick-and-place trajectories before optimizing rewards. Its scripted teacher uses simulator feedback to decide when the gripper is ready to lift, carry, and release. A second batch of episodes lets the learned actor take some steps while the teacher labels the states it reaches. This gives the actor examples of the corrections it needs during its own rollouts. [Dataset aggregation paper](https://proceedings.mlr.press/v15/ross11a.html)

```bash
uv run python scripts/train.py \
  --config configs/sac_demonstrations.yaml --run-dir runs/sac_demonstrations
```

Successful demonstration and correction episodes seed SAC's replay buffer. During the online updates, a supervised loss on the teacher labels keeps the actor close to the demonstrated motions as the critic learns. The simulation, placement reward, and relative observation interface are shared with the baseline. Observation scaling is part of the saved policy. Evaluation runs the actor on its own from the normal reset, with independent XY offsets of up to 15 mm for the cube and bowl.

Step zero in TensorBoard represents the actor after imitation and before online SAC. The training script saves every evaluated checkpoint and also saves the highest validation placement rate as `checkpoints/best_policy.zip`. If placement rates tie, the earlier checkpoint is kept. Evaluate the selected policy on a fresh range of reset seeds to measure deterministic placement performance.

```bash
uv run python scripts/evaluate.py \
  --checkpoint runs/sac_demonstrations/checkpoints/best_policy.zip \
  --randomization 0.015 --episodes 1000 --seed 81000
```

## Record and compare policies

Enable MP4 recording when you want a visual record of the run. Rendering and encoding add time to evaluation, so recording defaults to off.

```bash
uv run --extra video python scripts/train.py --record-video --run-dir runs/sac_video
```

Each evaluation records its first episode at 25 fps using the same camera and reset seed. The other evaluation episodes run without rendering. Videos land in `runs/sac_video/videos/` as `evaluation_10000.mp4`, `evaluation_20000.mp4`, and so on. Compare the first, a middle, and the final numbered file to see how reaching, grasping, and release develop.

You can export the same comparison later from a headless run. For example, this renders one episode each from the early, midpoint, and final checkpoints of the default 200,000-step run.

```bash
for step in 10000 100000 200000; do
  uv run --extra video python scripts/evaluate.py \
    --checkpoint "runs/sac_trial/checkpoints/policy_${step}.zip" \
    --episodes 1 --record-video "runs/sac_trial/videos/evaluation_${step}.mp4"
done
```

On macOS, the recorder uses MuJoCo's offscreen renderer. On a Linux machine without a display, an EGL or OSMesa backend can be selected with `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa` when the corresponding drivers are available. [MuJoCo rendering documentation](https://mujoco.readthedocs.io/en/stable/programming/index.html#using-opengl)

## Watch a checkpoint interactively

On macOS, use `mjpython` to run the MuJoCo viewer. On other platforms, use `python` in the same command. [MuJoCo viewer documentation](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer)

```bash
uv run mjpython scripts/visualize.py --checkpoint runs/sac_trial/checkpoints/policy_10000.zip
```

The viewer repeats episodes until you close it. Orbit, pan, and zoom with the mouse, or pass `--speed 0.5` for slower playback. Both the viewer and evaluator load the environment configuration and seed from the checkpoint's run directory. Pass `--seed` to change the starting seed.

Use `--next-on-enter` to hold each episode's final frame. Press Enter in the viewer to reset the scene with the next seed. The demonstration-assisted run samples fresh cube and bowl positions on every reset.

```bash
uv run mjpython scripts/visualize.py \
  --checkpoint runs/sac_demonstrations/checkpoints/best_policy.zip \
  --next-on-enter --seed 81000 --speed 0.5
```

For aggregate results, run the evaluator without recording. It uses 100 deterministic episodes by default and reports placement, grasp, and lift rates and mean steps among successful placements. Pass `--stochastic` to sample actions. The default scene has fixed starting positions. Set `env.randomization` in the training config to sample small position offsets and evaluate across different starts.

```bash
uv run python scripts/evaluate.py --checkpoint runs/sac_trial/checkpoints/policy_200000.zip
```

## Environment and reward

`SO101PickPlace-v0` uses actions `[dx, dy, dz, gripper]` in `[-1, 1]`. A damped least-squares controller keeps the gripper pointing down. Episodes end when the released cube rests inside the bowl for five consecutive control steps or reach the 200-step time limit.

The default 12-value observation packs shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, and jaw position in radians, followed by `cube - pinch` and `bowl_target - cube` in world-frame metres. On hardware these inputs can come from calibrated encoders, forward kinematics, and a camera pose estimate. MuJoCo supplies the positions during headless training and uses its contact and motion state to score grasp, lift, and placement. Existing 42-input checkpoints automatically use their original observation format in the evaluator and viewer.

The shaped reward adds `gamma * potential(next_state) - potential(state)`, where the bounded potential uses reach distance before the first lift and cube-to-bowl distance after it. This rewards progress through a difference in potential instead of repeatedly paying for proximity. Successful terminal states use zero potential. Time-limit truncations retain the next-state potential for bootstrapping. Configurable grasp and lift bonuses pay once per episode and intentionally change the objective. A settled placement pays +100 by default.

The robot meshes and dynamics come from The Robot Studio SO101 model in MuJoCo Menagerie, distributed under Apache 2.0. [Pinned model source](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101) · [License](so101_rl/assets/so101/LICENSE)

## Connect calibrated measurements

`HardwarePolicyAdapter` uses the same observation packing, pinch-point kinematics, and Cartesian controller as the simulator. Supply fresh encoder angles in model order and radians, plus the tracked cube **center** in camera-frame metres. Calibrate the camera-to-base rigid transform and the bowl target in the robot base frame. The bowl target is the intended resting position of the cube center above the bowl floor. The robot base frame and joint zeros, signs, and order must match the simulation model.

```python
from so101_rl.hardware import HardwarePolicyAdapter

# Supply these values from your calibration and sensor drivers.
adapter = HardwarePolicyAdapter(camera_to_base=camera_to_base, bowl_target=bowl_target)
observation = adapter.observation(joint_angles, cube_in_camera)
action, _ = policy.predict(observation, deterministic=True)
targets = adapter.joint_targets(joint_angles, action)
```

Use a policy trained with the 12-value observation. The calling application supplies camera tracking and encoder reads, converts the returned joint targets to servo units, and schedules the control loop. Run policy inference on fresh, time-aligned measurements and skip command generation when tracking is lost.

## Tests

```bash
uv run pytest
```
