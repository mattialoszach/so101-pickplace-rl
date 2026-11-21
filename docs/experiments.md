# Experiment notes

## Reproduce the obstacle benchmark

Run these commands from the repository root after `uv sync --locked`. The [README](../README.md#run-it-locally) shows how to train the reference PPO run. Train SAC and the second PPO seed, then compare both scripts and the before-and-after checkpoints for all three runs.

```bash
uv run python scripts/train.py --algorithm sac \
  --config configs/sac_clutter.yaml --run-dir runs/sac_clutter_clean
uv run python scripts/train.py --algorithm ppo --seed 173 \
  --config configs/ppo_clutter.yaml --run-dir runs/ppo_clutter_seed173
uv run python scripts/benchmark.py --run-dir runs/ppo_clutter_clean \
  --compare-run-dir runs/sac_clutter_clean \
  --compare-run-dir runs/ppo_clutter_seed173 \
  --episodes 1000 --seed 150000 \
  --output runs/clutter_benchmark/holdout.csv \
  --episode-output runs/clutter_benchmark/holdout_episodes.csv
```

Use new output paths if the CSVs already exist. `policy_0.zip` is saved after cloning and corrections, before any online updates. Validation uses seeds 42000–42199 and ranks checkpoints by contact-free placement rate, then overall placement rate, then fewer mean steps to a contact-free placement.

For the seed-42 PPO run, demonstrations supplied 16,213 labeled actions for 9,000 supervised updates. The correction batch added 8,917 labels from 171 successful episodes, followed by another 4,000 updates on the combined set. Collecting both batches took 42,630 simulator steps, including timed-out episodes. The selected checkpoint came after 393,216 additional simulator steps of online training.

The scene sampler keeps the cube and bowl centers at least 148 mm apart. It varies cube yaw by up to 29° and the height of the 28 mm wide post from 49 to 65 mm. An obstacle episode has up to 140 control steps (5.6 seconds of simulation).

To record an MP4 at 25 frames per second, use the optional video dependency. The README GIFs use held-out seeds 150058, 150240, and 150887 and include a short hold on the last frame.

```bash
uv run --extra video python scripts/evaluate.py \
  --checkpoint runs/ppo_clutter_clean/checkpoints/best_policy.zip \
  --episodes 1 --seed 150058 --record-video runs/replays/150058.mp4
```

`eval/success_rate` in TensorBoard tracks complete placements. `eval/clean_success_rate` tracks placements without post contact.

```bash
uv run tensorboard --logdir runs/ppo_clutter_clean/tensorboard
uv run pytest
```

## Earlier experiments

### Fixed scene and narrow starts

The first fixed-scene SAC run used 200,000 online steps. It recorded some grasps and lifts and zero placements in 1,000 training episodes. The [SAC](../configs/sac.yaml) and [PPO](../configs/ppo.yaml) configs can be run from scratch.

For the demonstration-assisted SAC experiment with no post, the cube and bowl each shifted by up to 15 mm along either horizontal axis. The arm started at home. On 1,000 matched deterministic resets (seeds 81000–81999), the script placed 992 cubes, BC placed 985, and the best SAC checkpoint placed 990. The best learned checkpoint was selected at 2,500 online steps and completed successful episodes in an average of 44 control steps (1.76 seconds). The full training run used 9,651 simulator steps for scripted demonstrations, 4,936 for practice with corrections, and 15,000 for online SAC.

```bash
uv run python scripts/train.py --config configs/sac_demonstrations.yaml \
  --run-dir runs/sac_demonstrations
uv run python scripts/evaluate.py \
  --checkpoint runs/sac_demonstrations/checkpoints/best_policy.zip \
  --episodes 1000 --seed 81000
```

### Wider starts

Each cell is the number of placements on 300 matched resets starting at seed 98000. The column is the test range for offsets applied to both objects along both horizontal axes. The sampler keeps both centers at least 5 mm inside the controller workspace and at least 72 mm apart.

| Training range and controller | ±15 mm | ±30 mm | ±45 mm | ±60 mm |
| --- | ---: | ---: | ---: | ---: |
| Scripted controller | 297 | 298 | 300 | 294 |
| ±15 mm, BC | 297 | 289 | 240 | 180 |
| ±15 mm, BC + SAC | 296 | 292 | 228 | 175 |
| ±45 mm, BC | 296 | 296 | 297 | 283 |
| ±45 mm, BC + SAC | 297 | 298 | 294 | 279 |

On a second set of 1,000 matched starts at ±45 mm (seeds 105000–105999), the wide SAC checkpoint placed 994 cubes and its BC checkpoint placed 979. The selected SAC checkpoint was at 15,000 online steps. In a second training run with a smaller imitation penalty, validation selected the BC checkpoint.

```bash
uv run python scripts/train.py --config configs/sac_wide.yaml \
  --run-dir runs/sac_wide_strong
uv run python scripts/benchmark.py \
  --run-dir runs/sac_demonstrations --output runs/workspace_benchmark/narrow.csv
uv run python scripts/benchmark.py \
  --run-dir runs/sac_wide_strong --output runs/workspace_benchmark/wide.csv
```
