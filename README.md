# SO-101 Pick-and-Place

I wanted to see whether a learned controller could improve on a pick-and-place script. The task is to pick up a cube with an SO-101 arm and drop it into a bowl in MuJoCo. For the obstacle version, I put a post between the cube and the bowl and randomized the scene on every reset.

| Seed 150058 | Seed 150240 | Seed 150887 |
| :---: | :---: | :---: |
| <img src="docs/media/bc-ppo-150058.gif" width="260" alt="SO-101 picks up the cube, lifts it past the post and releases it into the bowl"> | <img src="docs/media/bc-ppo-150240.gif" width="260" alt="SO-101 clears an offset post and places the cube in the bowl"> | <img src="docs/media/bc-ppo-150887.gif" width="260" alt="SO-101 carries the cube around a taller post and places it in the bowl"> |

Three successful held-out rollouts from the best **BC + PPO** checkpoint, played at two-thirds speed. Each completed without touching the post.

## Results

I tested every controller on the same 1,000 held-out resets (seeds 150000–150999). The cube and bowl can shift by up to 60 mm along either horizontal axis. The cube's orientation, the arm's starting pose, and the post's position and height also vary. A placement counts once the released cube settles in the bowl. It counts as contact-free if neither the arm nor the cube touched the post at any point.

| Controller | Online RL steps | Placements | Contact-free placements | Episodes with post contact |
| --- | ---: | ---: | ---: | ---: |
| Original script | — | 75.7% | 35.4% | 62.9% |
| Post-aware script | — | 75.0% | 37.2% | 58.2% |
| BC before PPO (seed 42) | 0 | 76.4% | 45.0% | 48.2% |
| **BC + PPO (seed 42)** | **393,216** | **96.2%** | **78.7%** | **19.9%** |
| BC before PPO (seed 173) | 0 | 79.8% | 38.4% | 53.2% |
| BC + PPO (seed 173) | 393,216 | 94.3% | 66.8% | 29.8% |
| BC before SAC (seed 42) | 0 | 72.9% | 40.2% | 50.2% |
| BC + SAC (seed 42) | 90,000 | 79.5% | 42.1% | 51.8% |

The seed-42 PPO policy placed the cube without contact on 349 starts where its BC checkpoint failed to do so. BC did so on 12 starts where PPO failed. SAC improved placement overall, and post contact went up slightly. The two algorithms used different online step budgets.

Earlier, SAC from scratch managed some grasps and lifts and made zero placements in 1,000 training episodes. After adding demonstrations and SAC fine-tuning, the best policy placed 990 of 1,000 cubes on the simpler, obstacle-free task. Wider demonstrations helped when I spread the starting positions out. [Earlier experiments and reproduction commands](docs/experiments.md)

[Benchmark summary](docs/results/clutter-holdout.csv) · [Per-episode results](docs/results/clutter-episodes.csv)

## How I trained it

1. **Behavioral cloning (BC).** I trained the policy to copy a scripted controller that uses simulator state and raises its carry path based on the post's height. The obstacle runs used 324 successful demonstrations out of 420 attempts.
2. **DAgger-style corrections.** For one more batch of 200 episodes, each step had a 40% chance of using the learner's action. The script labeled every state the mixed policy reached. I added labels from successful episodes to the demonstration data and trained on the combined set. The BC checkpoints in the table come from the end of this stage.
3. **RL fine-tuning.** PPO learned from fresh rollouts using a reward for placing the cube, with a bonus for contact-free placements and penalties for time and post contact. SAC used the same reward, started with replay data from successful demonstrations and corrections, and kept an imitation loss during fine-tuning. I chose checkpoints on 200 separate validation seeds, prioritizing contact-free placement rate.

The obstacle policy takes 34 values from MuJoCo, including relative positions, velocities, cube orientation, and contact state. It outputs a Cartesian displacement and a gripper command. The results here are simulation-only. The [hardware adapter](so101_rl/hardware.py) supports the earlier 12-value observation.

## Run it locally

Use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). To replay the trained policy, download `config.yaml` and `checkpoints/best_policy.zip` into `runs/ppo_clutter_clean/` with those paths intact, then run the setup and evaluation commands below. [Trained checkpoint on Hugging Face](https://huggingface.co/0xMattia/so101-bc-ppo)

To train your own copy and evaluate it on the held-out seeds, run all three commands from the repository root.

```bash
uv sync --locked
uv run python scripts/train.py --algorithm ppo \
  --config configs/ppo_clutter.yaml --run-dir runs/ppo_clutter_clean
uv run python scripts/evaluate.py \
  --checkpoint runs/ppo_clutter_clean/checkpoints/best_policy.zip \
  --episodes 1000 --seed 150000
```

Start training with an empty run directory. Training writes the config, checkpoints, and TensorBoard logs there. The evaluator reads `config.yaml` to recover the scene settings.

To watch the first GIF's episode in the viewer, run the following on macOS. On Linux or Windows, use `python` in place of `mjpython`. Press **Enter** for the next seed.

```bash
uv run mjpython scripts/visualize.py \
  --checkpoint runs/ppo_clutter_clean/checkpoints/best_policy.zip \
  --seed 150058 --speed 0.67 --next-on-enter
```

[Compare all versions, record MP4s, or inspect the training logs](docs/experiments.md#reproduce-the-obstacle-benchmark)

## References

- Behavioral cloning background. Pomerleau (1988), [*ALVINN: An Autonomous Land Vehicle in a Neural Network*](https://proceedings.neurips.cc/paper_files/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html).
- DAgger. Ross, Gordon, and Bagnell (2011), [*A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*](https://proceedings.mlr.press/v15/ross11a.html).
- PPO. Schulman et al. (2017), [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347).
- SAC. Haarnoja et al. (2018), [*Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*](https://proceedings.mlr.press/v80/haarnoja18b.html).
- Stable-Baselines3. Raffin et al. (2021), [*Stable-Baselines3: Reliable Reinforcement Learning Implementations*](https://www.jmlr.org/papers/v22/20-1364.html).
- MuJoCo. Todorov, Erez, and Tassa (2012), [*MuJoCo: A Physics Engine for Model-Based Control*](https://doi.org/10.1109/IROS.2012.6386109).

The SO-101 model and meshes come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101). The upstream [Apache 2.0 license](so101_rl/assets/so101/LICENSE) applies to those assets.
