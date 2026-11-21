# SO-101 Pick-and-Place

This project trains an SO-101 arm in MuJoCo to pick up a cube and place it in a bowl. The main experiment uses a scripted controller to teach the motion, then fine-tunes the learned policy with Soft Actor-Critic (SAC). The best learned checkpoint placed the cube in 990 of 1,000 deterministic evaluations with randomized starting positions.

## Run the experiment

Use Python 3.11 or newer and `uv`. From the repository root, run the demonstration-assisted configuration.

```bash
uv sync
uv run python scripts/train.py \
  --config configs/sac_demonstrations.yaml --run-dir runs/sac_demonstrations
```

Use an empty run directory for each experiment. The run saves its config, TensorBoard logs, and checkpoints under that directory. The script evaluates the imitation checkpoint at step 0, then evaluates every 2,500 online steps through step 15,000. It keeps the checkpoint with the highest validation placement rate as `checkpoints/best_policy.zip`, using the earlier checkpoint when rates tie.

```bash
uv run tensorboard --logdir runs/sac_demonstrations/tensorboard
```

In TensorBoard, `eval/success_rate` measures complete placements. The grasp and lift rates show how far the policy gets when placement fails. The `rollout/` curves come from episodes collected during training.

## Results

These runs used the same 1,000 evaluation seeds, from 81000 through 81999. Each reset independently shifts the cube and bowl by up to 15 mm in either direction on each horizontal axis. All episodes start with the arm at home and the cube on the table.

| Controller | Placements | Success rate |
| --- | ---: | ---: |
| Scripted controller | 992 / 1,000 | 99.2% |
| Learned policy after imitation | 985 / 1,000 | 98.5% |
| Best learned SAC checkpoint at 2,500 online steps | 990 / 1,000 | 99.0% |

The script and the best learned policy both grasped and lifted the cube in every test episode. The learned policy completed successful episodes in an average of 44 control steps, or about 1.76 seconds of simulation time.

```bash
uv run python scripts/evaluate.py \
  --checkpoint runs/sac_demonstrations/checkpoints/best_policy.zip \
  --randomization 0.015 --episodes 1000 --seed 81000
```

The first SAC experiment trained from scratch for 200,000 steps on a fixed scene. It learned some grasps and lifts, and recorded zero placements in 1,000 training episodes. The [SAC baseline](configs/sac.yaml) and [PPO configuration](configs/ppo.yaml) are available as separate experiments. To run PPO, pass `--algorithm ppo`.

### Wider starting positions

The policies below were tested on 300 matched resets per range, starting at seed 98000. Offsets are drawn for both objects and both horizontal axes. Both centers must lie at least 5 mm inside the controller workspace and at least 72 mm apart. The sampler redraws positions when either condition fails.

| Training range and controller | ±15 mm | ±30 mm | ±45 mm | ±60 mm |
| --- | ---: | ---: | ---: | ---: |
| Scripted controller | 297 | 298 | 300 | 294 |
| ±15 mm, imitation | 297 | 289 | 240 | 180 |
| ±15 mm, imitation + SAC | 296 | 292 | 228 | 175 |
| ±45 mm, imitation | 296 | 296 | 297 | 283 |
| ±45 mm, imitation + SAC | 297 | 298 | 294 | 279 |

The wider demonstrations accounted for most of the gain. Validation selected the 15,000-step SAC checkpoint, which completed fewer placements than imitation at ±45 and ±60 mm in the sweep above. On another 1,000 matched starts at ±45 mm (seeds 105000–105999), SAC placed 994 cubes and imitation placed 979. In a second training run with the same initialization and a smaller imitation penalty, validation selected step zero.

```bash
uv run python scripts/train.py \
  --config configs/sac_wide.yaml --run-dir runs/sac_wide_strong
uv run python scripts/benchmark.py \
  --run-dir runs/sac_demonstrations --output runs/workspace_benchmark/narrow.csv
uv run python scripts/benchmark.py \
  --run-dir runs/sac_wide_strong --output runs/workspace_benchmark/wide.csv
```

The benchmark writes grasp, lift, and placement counts to a new CSV. Set `--randomization` to a list of offset ranges in metres and use a new output path for each benchmark.

## How training works

The [scripted controller](so101_rl/demonstrations.py) moves through approach, grasp, lift, carry, and release phases. It uses exact simulator positions, jaw contacts, and cube velocity to decide when to advance.

The policy first learns to copy the script. In a second batch of episodes, the policy takes some actions and the teacher labels what to do from the states it reaches. Successful episodes seed the replay buffer before online SAC starts. An imitation loss stays active during SAC fine-tuning to retain the motions learned from the teacher. [Dataset aggregation paper](https://proceedings.mlr.press/v15/ross11a.html)

| Stage | Simulator steps in the reference run |
| --- | ---: |
| Scripted demonstrations | 9,651 |
| Practice with teacher corrections | 4,936 |
| Online SAC | 15,000 |
| Full run | 29,587 |

The best checkpoint was reached after 17,087 simulator steps across those stages. The imitation stage also made 5,600 optimizer updates on batches sampled from its collected data. Those updates reuse recorded steps. Evaluation rollouts are counted separately.

### Observations, actions, and reward

The policy gets 12 values. Six are joint angles in radians. The other six are the XYZ offsets from the pinch point to the cube center and from the cube center to the bowl target, in metres. Each action asks for a Cartesian displacement and a gripper position. The inverse kinematics controller turns that into joint targets while keeping the gripper pointed down.

A control step lasts 40 ms. Placement counts once the released cube rests inside the bowl for five consecutive steps. An episode times out after 200 steps. Grasping and lifting earn one-time bonuses of +3 and +7, and placement earns +100. The potential-based shaping term uses distance to the cube before the first lift and distance from the cube to the bowl after it.

## Watch an evaluation

On macOS, run the interactive viewer with `mjpython`. On Linux or Windows, use `python` in its place. The example plays at half speed and holds the final frame. Press **Enter** in the window for the next randomized start. The viewer displays the seed and outcome.

```bash
uv run mjpython scripts/visualize.py \
  --checkpoint runs/sac_demonstrations/checkpoints/best_policy.zip \
  --next-on-enter --seed 81000 --speed 0.5
```

Pass `--randomization 0.06` to try the widest benchmark range in the viewer or evaluator.

To save a video from a checkpoint, run one evaluation with the optional video dependencies. Recordings play at the simulator's control rate of 25 frames per second.

```bash
uv run --extra video python scripts/evaluate.py \
  --checkpoint runs/sac_demonstrations/checkpoints/best_policy.zip \
  --episodes 1 --seed 81000 \
  --record-video runs/sac_demonstrations/videos/evaluation_81000.mp4
```

## Hardware interface

The results above are from MuJoCo. The hardware adapter builds the 12-value observation from calibrated joint encoders, forward kinematics, and the tracked cube center in camera-frame metres. Calibration supplies the camera-to-base transform and the expected resting position of the cube center in the bowl. After inference, the adapter converts the action into joint targets in model-order radians. The calling application supplies sensor reads, timing, and servo commands. [Hardware adapter](so101_rl/hardware.py)

## Development

```bash
uv run pytest
```

The robot model and meshes come from the Robot Studio SO-101 entry in MuJoCo Menagerie. [Pinned model source](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101) · [Apache 2.0 model license](so101_rl/assets/so101/LICENSE)
