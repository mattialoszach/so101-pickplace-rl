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

To record an MP4 at 25 frames per second, use the optional video dependency. The archived GIFs for this reference run use held-out seeds 150058, 150240, and 150887 and include a short hold on the last frame.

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

## Arm position gain pilot

I regenerated demonstrations and ran BC + PPO at each gain with training seed 42 and a budget of 65,536 online steps. Only the five arm position gains changed; damping, torque limits, and the gripper were unchanged. The same 200 validation seeds selected the checkpoint for each gain. I evaluated the selected checkpoints on 500 matched resets (seeds 170000–170499).

| Arm `kp` | Pilot checkpoint steps | Pilot placements | Pilot contact-free placements | Original PPO placements without retraining |
| --- | ---: | ---: | ---: | ---: |
| 998.22 (default) | 49,152 | 77.8% | 54.6% | 94.6% |
| 100 | 16,384 | 84.0% | 60.6% | 19.0% |
| 200 | 65,536 | 86.0% | 68.0% | 55.2% |
| 400 | 49,152 | 78.8% | 59.6% | 87.8% |

`kp=200` led this single-seed training pilot. The original policy in the last column received 393,216 online steps at the default gain; replaying it at lower gains tests sensitivity to the change, not hardware fidelity. None of the gains in this pilot were calibrated on a physical arm.

```bash
uv run python scripts/train.py --algorithm ppo --config configs/ppo_clutter.yaml \
  --arm-kp 200 --total-steps 65536 --run-dir runs/ppo_clutter_kp_pilot/200
uv run python scripts/evaluate.py \
  --checkpoint runs/ppo_clutter_kp_pilot/200/checkpoints/best_policy.zip \
  --episodes 500 --seed 170000
```

Use a new directory for each gain. Omit `--arm-kp` to train the default-gain control with the same budget.

## Full `kp=100` obstacle benchmark

The [training config](../configs/ppo_clutter_kp100.yaml) sets the position and velocity gains of the five arm joints to `kp=100`, `kv=2.731`. The gripper, torque limits, IK, action scale, 25 Hz control rate, and 140-step horizon are unchanged. Each run collects new demonstrations and corrections at these gains before fine-tuning with PPO for 393,216 online steps. The teacher completed 330 of 420 attempts; 150 of 200 correction episodes succeeded for seed 42 and 159 for seed 173. Validation on seeds 42000–42199 selected checkpoints at 376,832 (seed 42) and 393,216 (seed 173) by contact-free placement first.

The damping sweep tested unloaded ±5° commands on each arm joint from a settled home pose. At `kv=2.731` the worst overshoot across the ten tests was 0.043°; lowering it to `2` improved the first-tick RMSE from 2.028° to 1.784° but raised peak overshoot to 0.308°. Raising it to `3.5` removed measured overshoot at the cost of a slower first tick (2.241° RMSE). On the same 200 validation scenes the post-aware script's contact-free rates at `kv=2`, `2.731`, and `3.5` were 66.5%, 68.5%, and 68.0%. This is why the benchmark retains `2.731`; the test does not measure physical hardware or loaded tracking.

```bash
uv run python scripts/benchmark_servo.py --arm-kp 100
for seed in 42 173; do
  uv run python scripts/train.py --algorithm ppo --config configs/ppo_clutter_kp100.yaml \
    --seed "$seed" --run-dir "runs/clutter_kp100/seed${seed}"
done
for kp in 80 100 120; do
  uv run python scripts/benchmark.py --run-dir runs/clutter_kp100/seed42 \
    --compare-run-dir runs/clutter_kp100/seed173 --compare-run-dir runs/ppo_clutter_clean \
    --arm-kp "$kp" --episodes 1000 --seed 190000 \
    --output "runs/clutter_kp100/holdout-${kp}.csv" \
    --episode-output "runs/clutter_kp100/holdout-${kp}-episodes.csv"
done
```

Each evaluation uses 1,000 fresh matched scenes (seeds 190000–190999) at the original ±60 mm workspace spread. Every policy, including the old policy trained at `kp=998.22`, runs at the gain specified by `--arm-kp`; the other run's configuration does not replace the shared evaluation dynamics. The `80` and `120` evaluations measure sensitivity without retraining or reselecting checkpoints.

| Controller evaluated at `kp=100` | Placements | Contact-free placements | Episodes with post contact |
| --- | ---: | ---: | ---: |
| Original script | 85.2% | 59.9% | 36.9% |
| Post-aware script | 77.7% | 66.4% | 28.2% |
| BC (seed 42) | 85.4% | 62.9% | 31.2% |
| **BC + PPO (seed 42)** | **98.9%** | **88.8%** | **10.4%** |
| BC (seed 173) | 49.1% | 35.9% | 29.3% |
| BC + PPO (seed 173) | 95.3% | 86.4% | 11.7% |
| Original PPO, trained at `kp=998.22` and replayed at `100` | 15.8% | 13.4% | 3.4% |

| Evaluation `kp` | Seed 42 placements / contact-free | Seed 173 placements / contact-free |
| ---: | ---: | ---: |
| 80 | 97.2% / 85.6% | 89.8% / 83.1% |
| 100 | 98.9% / 88.8% | 95.3% / 86.4% |
| 120 | 97.2% / 87.4% | 93.8% / 82.5% |

At its native gain of `998.22`, the original PPO policy placed 96.6% with 78.6% contact-free on the same scenes. The seed-42 `kp=100` policy took 53.10 control steps (2.12 s) on average to make a contact-free placement, compared with 47.12 steps (1.88 s) for the original at its native gain. These timings count only contact-free successes.

[Full benchmark summary](results/clutter-kp100-holdout.csv) · [Unloaded servo sweep](results/clutter-kp100-servo.csv)

To reproduce the reference policy at its native gain on those same scenes:

```bash
uv run python scripts/benchmark.py --run-dir runs/ppo_clutter_clean \
  --arm-kp 998.22 --episodes 1000 --seed 190000 \
  --output runs/clutter_kp100/default-gain-holdout.csv
```

This is a simulation benchmark. `kp=100` is a MuJoCo gain, not a hardware firmware setting. The clutter policy also uses simulator state that the 12-element hardware observation adapter does not provide.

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
