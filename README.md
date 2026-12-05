# Mario CNN: learning Super Mario Bros from pixels

Can a convolutional neural network finish World 1-1 of Super Mario Bros from screen pixels alone, trained on an 8 GB laptop?

- **Reinforcement learning (PPO) from pixels alone:** no. 0 of 100 episodes reach the flag after 1M decisions.
- **A CNN student that imitates a teacher, corrected with DAgger:** yes. It finishes **80.0 ± 2.6 %** of episodes and decides in **0.37 ms** on a CPU.

Demo videos and trained models are in the [v1.0 release](https://github.com/IlyasUyidir/mario-rl/releases/tag/v1.0).

## Results

100 episodes per model, same evaluation script for every row. "±" is the spread across training seeds.

| Model | Input | Seeds | Finish rate | Mean max x | Latency |
|---|---|---|---|---|---|
| Random / scripted | – | – | 0 % | 570 / 695 | – |
| PPO, pixels, 1M | 4 gray frames | 1 | 0.0 % | 739 | 0.50 ms |
| PPO, tile map, 1M | tile map from game memory | 3 | 2.7 ± 2.5 % | 1455 | 0.12 ms |
| PPO, tile map + speed, 1M | tile map + position and speed | 3 | 14.0 ± 13.9 % | 1747 | 0.12 ms |
| PPO, tile map + speed, 3M (teacher) | tile map + position and speed | 1 | 90.0 % | 3012 | 0.11 ms |
| CNN student, imitation | 4 gray frames | 3 | 38.7 ± 13.2 % | 2282 | 0.37 ms |
| **CNN student + DAgger** | **4 gray frames** | **3** | **80.0 ± 2.6 %** | **2906** | **0.37 ms** |

The flag is at x = 3161. More figures (learning curves, DAgger rounds, confusion matrices, Grad-CAM) are in [`docs/figures`](docs/figures).

![Finish rate per model](docs/figures/fig_finish_rate.png)

## How it works

1. **Same algorithm, three inputs.** PPO is trained on pixels, on a tile map read from the game's memory, and on that map plus Mario's exact position and speed. Only the input changes.
2. **A teacher that cheats.** The best of these (map + speed, 3M decisions) reaches 90 %. It reads the game's memory, so the CNN cannot use it directly.
3. **A student that only sees pixels.** A CNN learns to copy the teacher's button probabilities from 100,000 recorded frames.
4. **DAgger.** The student plays, the teacher labels the states the student actually reaches, and the student is retrained. Three rounds take it from 38.7 % to 80.0 %.

## Quickstart

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# download the trained models from the release
gh release download v1.0 --pattern '*.pt' --pattern '*.zip' --dir models

# watch the student play (writes an .mp4)
python -m evaluation.play_video models/dagger_v1_r3.pt sample student.mp4
```

## Reproduce

Run from the repository root.

```bash
python -m checks.smoke_test                         # environment works
python -m checks.baselines                          # random and scripted agents
python -m train.train_ppo 2 3000000 kin             # PPO: seed, decisions, input (pix | grid | kin)
python -m train.collect 100000 models/kin_seed2_3000k data/kin3m_100k.npz
python -m train.train_student data/kin3m_100k.npz student_v1 15 1.0 0
python -m train.dagger data/kin3m_100k.npz models/kin_seed2_3000k models/student_v1.pt dagger_v1 3 40000 8 0
python -m evaluation.eval_final 100                 # every model, one protocol
python -m analysis.make_figures                     # figures in docs/figures
```

Videos: `python -m evaluation.play_video <model .pt or .zip> <sample | greedy> <out.mp4>`.

## Repository layout

```
mario_env.py         pixel environment: 84x84 gray, 4 stacked frames, reward
mario_grid_env.py    tile-map input read from the game's memory
mario_kin_env.py     tile map + Mario's position and speed
student.py           the CNN student
train/               PPO, data collection, student training, DAgger
evaluation/          final evaluation, HUD test, videos
analysis/            figures, Grad-CAM, learning curves
checks/              environment checks and baselines
results/             evaluation CSVs and logs
runs/                PPO training logs
docs/figures/        figures
```

## Limitations

- One level (1-1) in a deterministic emulator.
- The teacher reads the game's memory. The student plays from pixels only, but could not have learned without it.
- With 100 episodes, a finish rate has about ±4 points of noise.
- The pixel PPO baseline and the teacher are single runs; the pixel PPO settings were not tuned.

Deep Learning course project (5IIR-DDSI), adapted from subject 21 (controlling a game character with a CNN).
