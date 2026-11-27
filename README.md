<h2 align="center">Controllable Crowd Generation<br>through World-Model Planning</h2>

<p align="center">
  <a href="https://jungyu0413.github.io/"><strong>JunGyu Lee</strong></a><sup>1</sup>
  &nbsp;·&nbsp;
  <a href="https://jsshin.com/"><strong>Jisu Shin</strong></a><sup>2</sup>
  &nbsp;·&nbsp;
  <a href="https://www.seunghyunshin.com/"><strong>Seunghyun Shin</strong></a><sup>2</sup>
  &nbsp;·&nbsp;
  <a href="https://scholar.google.com/citations?user=Ei00xroAAAAJ&hl=ko"><strong>Hae-Gon Jeon</strong></a><sup>1,*</sup>
  <br>
  <sup>1</sup>Yonsei University &nbsp;&nbsp; <sup>2</sup>GIST &nbsp;&nbsp; <sup>*</sup>Corresponding author
  <br>
  arXiv preprint · 2026
</p>

<p align="center">
  <a href="https://jungyu0413.github.io/Ctrl-CWM/"><strong><code>Project Page</code></strong></a>
  <a href="https://arxiv.org/abs/2610.09438"><strong><code>arXiv</code></strong></a>
  <a href="https://jungyu0413.github.io/Ctrl-CWM/#video"><strong><code>Video</code></strong></a>
  <a href="#-citation"><strong><code>Citation</code></strong></a>
</p>

<div align="center">
  <br><img src="assets/ctrlcwm-teaser.png" width="100%">
  <br><em>Human dynamics learned from real-world pedestrian video (left) are used for continuous crowd generation (center) and run-time crowd control (right), including how pedestrians respond to a moving robot. Characters are rendered in CARLA on the generated trajectories.</em>
</div>

<br>

## 📝 Abstract

When a robot approaches or an obstacle blocks the way, pedestrians may change their paths in real time. Therefore,
crowd simulators should reproduce realistic human motion and allow pedestrian paths to be changed during simulation.
However, existing methods offer limited flexibility for run-time crowd control. In this paper, we propose
**Ctrl-CWM**, a multi-agent Controllable Crowd World Model that integrates continuous crowd trajectory generation
with run-time control. Our key idea is to combine world-model planning with a motion representation learned by
predicting pedestrian trajectories annotated in real-world videos. We simulate crowd movements under candidate
actions, evaluate each pedestrian's motion with a learned critic, and select actions to guide pedestrians away from
obstacles or toward target locations. Users can update these control objectives during simulation without
retraining. We assess the crowd generation in various pedestrian entry patterns and the run-time control through
avoidance and attraction tasks. Ctrl-CWM outperforms baseline simulators on most generation metrics and achieves
higher control compliance. Furthermore, in robot navigation simulations with three fixed navigation methods,
Ctrl-CWM consistently produces the socially acceptable pedestrian responses according to the robot's motions.

<br>

## 🧭 Method

<div align="center">
  <img src="assets/ctrlcwm-overview.png" width="100%">
  <br><em>Trajectory prediction pretrains the crowd representation module ϕ<sub>rep</sub>, which is then frozen. The actor ϕ<sub>actor</sub> generates imagined crowd trajectories through repeated explicit state updates, the critic ϕ<sub>critic</sub> learns to rank candidate rollouts using trajectory-derived supervision, and the planner combines critic scores with user-defined spatial costs (J<sub>k</sub> = q<sub>k</sub> − λ<sub>user</sub> c<sub>k</sub>) for run-time control.</em>
</div>

<br>

| Paper | Code |
|:--|:--|
| Crowd state, transition (Sec. 3.1, Eq. 1–2) | [`ctrl_cwm/simulation/simulator.py`](ctrl_cwm/simulation/simulator.py) `CtrlCWMSimulator` |
| Crowd representation module ϕ<sub>rep</sub>: scene U-Net + interaction encoder with FiLM (Sec. 3.2) | [`ctrl_cwm/models/encoders.py`](ctrl_cwm/models/encoders.py) |
| Endpoint, waypoint and one-step heads | [`ctrl_cwm/models/heads.py`](ctrl_cwm/models/heads.py) |
| Prediction objective (Eq. 3) | [`ctrl_cwm/training/stage1.py`](ctrl_cwm/training/stage1.py) `prediction_loss` |
| Actor ϕ<sub>actor</sub> | [`ctrl_cwm/models/actor.py`](ctrl_cwm/models/actor.py) |
| Imitation, kinematic, adversarial objectives (Eq. 4) | [`ctrl_cwm/training/losses.py`](ctrl_cwm/training/losses.py), [`stage2.py`](ctrl_cwm/training/stage2.py) `BehaviorLearner.actor_step` |
| Critic ϕ<sub>critic</sub>, candidate costs, listwise objective (Eq. 5–6) | [`ctrl_cwm/models/critic.py`](ctrl_cwm/models/critic.py), `BehaviorLearner.candidate_costs`, `critic_step` |
| CEM planning with user costs (Sec. 3.4, Eq. 7) | [`ctrl_cwm/planning/cem.py`](ctrl_cwm/planning/cem.py) `CEMPlanner`, `UserCost` |
| Local goal updates every L steps (App. A) | `CtrlCWMSimulator._goals` |
| Control compliance (App. B) | [`tools/score_control.py`](tools/score_control.py) |

<br>

## 📊 Results

**Crowd generation.** Averages over five ETH–UCY folds, SDD, and GCS, with identical replayed arrivals across
methods (Table 1). **Bold**: best, <u>underline</u>: second best. Lower is better except Div.

| Method | Dens. | Freq. | Cov. | Pop. | Kinem. | DTW | Div. | Col. (%) |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| *Random-surface arrivals* | | | | | | | | |
| ORCA | 1.044 | <u>0.099</u> | <u>0.099</u> | 2.659 | 1.015 | 2.857 | 0.196 | **0.009** |
| TRACE | **0.423** | 0.116 | 0.116 | **1.149** | <u>0.585</u> | <u>2.041</u> | 0.275 | <u>1.305</u> |
| CrowdES | 0.746 | 0.128 | 0.128 | 1.871 | 0.605 | 2.204 | **0.294** | 3.448 |
| **Ctrl-CWM (ours)** | <u>0.477</u> | **0.095** | **0.095** | <u>1.244</u> | **0.545** | **1.713** | <u>0.285</u> | 1.739 |
| *Diffusion arrivals* | | | | | | | | |
| ORCA | 1.029 | 0.106 | 0.106 | 2.595 | 1.198 | 3.228 | 0.180 | **0.065** |
| TRACE | 0.532 | 0.131 | 0.131 | 1.327 | **0.359** | <u>1.878</u> | <u>0.300</u> | 2.179 |
| CrowdES | <u>0.147</u> | <u>0.052</u> | <u>0.051</u> | **0.315** | <u>0.525</u> | 2.126 | 0.297 | 1.930 |
| **Ctrl-CWM (ours)** | **0.110** | **0.045** | **0.045** | <u>0.359</u> | 0.651 | **1.762** | **0.309** | <u>1.426</u> |

**Run-time avoidance control.** Compliance is the relative reduction of pedestrian steps inside the zone compared
with the uncontrolled run (higher is better, Table 2). Ctrl-CWM receives the objective online; the baselines get it
from initialization. Runtime per simulated second under avoidance control: ORCA 71 ms, TRACE 1,213 ms,
CrowdES 87 ms, Ctrl-CWM 104 ms (32 ms actor-only).

| Method | ETH | HOTEL | UNIV | ZARA1 | ZARA2 | SDD | GCS | AVG |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| *Disc zone* | | | | | | | | |
| ORCA + obstacle | **1.000** | −1.154 | 0.530 | 0.428 | **1.000** | 0.344 | <u>0.999</u> | 0.450 |
| TRACE + guidance | 0.999 | <u>0.898</u> | <u>0.864</u> | <u>0.798</u> | 0.965 | <u>0.988</u> | 0.996 | <u>0.930</u> |
| CrowdES + map | 0.599 | 0.546 | 0.727 | 0.469 | 0.598 | 0.317 | 0.436 | 0.527 |
| **Ctrl-CWM (ours)** | **1.000** | **0.998** | **0.986** | **0.994** | **1.000** | **0.993** | **1.000** | **0.996** |
| *Rectangle zone* | | | | | | | | |
| ORCA + obstacle | **1.000** | −1.484 | 0.526 | −0.049 | **1.000** | −1.827 | 0.595 | −0.034 |
| TRACE + guidance | **1.000** | <u>0.896</u> | <u>0.857</u> | <u>0.812</u> | 0.931 | <u>0.976</u> | <u>0.988</u> | <u>0.923</u> |
| CrowdES + map | 0.883 | 0.808 | 0.779 | 0.790 | 0.824 | 0.114 | 0.301 | 0.643 |
| **Ctrl-CWM (ours)** | 1.000 | **0.996** | **0.939** | **0.996** | <u>0.999</u> | **0.996** | **1.000** | **0.989** |
| *Multiple zones* | | | | | | | | |
| ORCA + obstacle | 0.973 | <u>0.999</u> | 0.601 | −1.952 | −0.304 | −0.473 | 0.768 | 0.087 |
| TRACE + guidance | **1.000** | 0.932 | <u>0.937</u> | <u>0.867</u> | <u>0.827</u> | **0.986** | <u>0.983</u> | <u>0.933</u> |
| CrowdES + map | 0.479 | 0.542 | 0.549 | 0.781 | 0.751 | 0.525 | 0.424 | 0.579 |
| **Ctrl-CWM (ours)** | **1.000** | **1.000** | **0.996** | **0.989** | **0.994** | <u>0.983</u> | **1.000** | **0.995** |

**Robot-reactive crowd control in Habitat 3.0.** Social-HM3D validation (1,087 episodes, 100 scenes) with three
fixed navigation methods and identical pedestrian waypoints (Table 4). The GCS-trained model is applied to the unseen
indoor scenes without retraining. All values except Steps are percentages; Zone is the fraction of replanned
pedestrian steps ending inside the robot-centered zone. Attraction draws pedestrians into the robot's path, while
avoidance makes them yield and improves success, path efficiency and personal-space compliance.

| Navigation | Crowd | SR ↑ | SPL ↑ | PSC ↑ | H-coll. ↓ | Zone | Steps |
|:--|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| A* | Benchmark humanoids | 45.6 | 44.8 | 90.4 | 54.2 | – | 73.6 |
| A* | Ctrl-CWM, attraction | 36.8 | 36.1 | 87.3 | 62.9 | 24.7 | 65.6 |
| A* | Ctrl-CWM, no objective | 47.0 | 46.1 | 89.5 | 52.7 | 8.9 | 72.1 |
| A* | **Ctrl-CWM, avoidance** | 60.7 | 59.6 | 91.9 | 39.5 | 0.4 | 80.5 |
| ORCA | Benchmark humanoids | 35.7 | 31.1 | 92.9 | 37.2 | – | 226.1 |
| ORCA | Ctrl-CWM, attraction | 9.8 | 9.2 | 83.3 | 59.4 | 36.3 | 267.0 |
| ORCA | Ctrl-CWM, no objective | 24.6 | 22.3 | 93.9 | 23.1 | 6.4 | 325.3 |
| ORCA | **Ctrl-CWM, avoidance** | 48.9 | 43.7 | 97.2 | 12.7 | 0.3 | 303.8 |
| Falcon | Benchmark humanoids | 54.4 | 49.8 | 89.7 | 42.5 | – | 107.5 |
| Falcon | Ctrl-CWM, attraction | 45.2 | 42.0 | 84.6 | 54.4 | 26.4 | 90.2 |
| Falcon | Ctrl-CWM, no objective | 59.9 | 55.1 | 88.2 | 38.0 | 8.8 | 105.7 |
| Falcon | **Ctrl-CWM, avoidance** | 75.5 | 69.0 | 91.9 | 20.8 | 0.3 | 122.0 |

**User study.** In a blinded study with 100 participants, Ctrl-CWM was selected over CrowdES in 85.8% of
objective-following comparisons, and labels for Ctrl-CWM clips in Habitat agreed with the intended behavior in
85.4% (avoidance), 78.8% (attraction) and 81.8% (no objective) of cases (Table 5).

<br>

## 🛠️ Setup

**Environment.** Python ≥ 3.9 and PyTorch ≥ 2.0.

```bash
git clone https://github.com/jungyu0413/Ctrl-CWM.git && cd Ctrl-CWM
pip install -r requirements.txt
```

**CrowdES.** Generation, scoring and stage-2 training use the
[CrowdES](https://github.com/InhwanBae/Crowd-Behavior-Generation) simulator and evaluation protocol.
Clone it, download its preprocessed datasets and checkpoints, and point `CROWDES_ROOT` at it:

```bash
git clone https://github.com/InhwanBae/Crowd-Behavior-Generation
export CROWDES_ROOT=$PWD/Crowd-Behavior-Generation
```

**Dataset.** ETH-UCY trajectories (standard leave-one-out split) go in `data/datasets/<fold>/`. The ETH-UCY scene
maps (walkable area, segmentation, homography) are included in `data/maps/eth-ucy/`. SDD and GCS are built with

```bash
python scripts/prepare_data.py sdd
python scripts/prepare_data.py gcs
python tools/build_gcs_fixed.py      # GCS generation uses the dataset name gcs_fixed
```

<br>

## 🔥 Training

**Stage 1. World model from prediction:**

```bash
python scripts/train_prediction.py --config configs/prediction.yaml --dataset zara1 --width 0.25
```

**Stage 2. Actor and critic on the frozen world model:**

```bash
python scripts/train_generation.py --config configs/behavior.yaml --dataset zara1 \
    --world-model weights/zara1_prediction.pth
```

Hyperparameters are in [`configs/`](configs).

<br>

## 🚀 Generation and Control

```bash
# crowd generation
python scripts/generate.py --config configs/generation.yaml --dataset zara1 --checkpoint weights/zara1_ctrlcwm.pth

# run-time avoidance control and its compliance
python scripts/generate.py --config configs/avoid.yaml --dataset zara1 --checkpoint weights/zara1_ctrlcwm.pth \
    --avoid 83,123,25 --tag avoid
python tools/score_control.py --gen-dir output/generated/zara1 --scene crowds_zara01 \
    --cmd-tag avoid --free-tag ctrlcwm --region 83,123,25 --to-grid 576,720,192
```

`--planner none` gives actor-only generation, `--planner user` ranks candidates by the user cost only,
`--attract cx,cy` replaces avoidance with attraction, and `--emitter surface` uses random-surface arrivals.

**Prediction.**

```bash
python scripts/evaluate_prediction.py --dataset zara1 --checkpoint weights/zara1_prediction.pth --rot 0 15 -15 30 -30 --flip
python scripts/evaluate_prediction_sdd.py --checkpoint weights/sdd_prediction.pth --ref sdd_test.pkl --rot 0 15 -15 30 -30 --flip
```

**Pretrained weights** will be released on the [release page](https://github.com/jungyu0413/Ctrl-CWM/releases); place them under `weights/` (see [weights/README.md](weights/README.md)).

<br>

## 🗂️ Code Structure

<details>
<summary>Click to expand</summary>

```
Ctrl-CWM/
├── ctrl_cwm/
│   ├── data/          # maps, grids, stage-1 prediction windows, stage-2 simulation windows
│   ├── models/        # feature extractor, heads, actor, critic, world model
│   ├── training/      # stage 1 (prediction), stage 2 (behavior), losses
│   ├── planning/      # CEM planner and user costs
│   ├── simulation/    # Ctrl-CWM simulator, CrowdES interface
│   └── evaluation/    # prediction metrics
├── scripts/           # prepare_data → train_prediction → train_generation → generate, evaluate_prediction
├── configs/           # prediction, behavior, generation, avoid
├── tools/             # GCS split, CrowdES baseline, rollout and control scoring
├── data/              # ETH-UCY scene maps
├── weights/           # checkpoints (weights/README.md)
├── assets/            # README figures
└── docs/              # project page
```

</details>

<br>

## 📖 Citation

If you find this code useful, please cite our paper:

```bibtex
@article{lee2026ctrlcwm,
  title   = {Controllable Crowd Generation through World-Model Planning},
  author  = {Lee, JunGyu and Shin, Jisu and Shin, Seunghyun and Jeon, Hae-Gon},
  journal = {arXiv preprint arXiv:2610.09438},
  year    = {2026}
}
```

<br>

## 📄 License

This code is released under the [MIT](LICENSE) license, matching
[CrowdES](https://github.com/InhwanBae/Crowd-Behavior-Generation), on which our generation and evaluation build.

## 🙏 Acknowledgements

Our generation and evaluation build on [CrowdES](https://github.com/InhwanBae/Crowd-Behavior-Generation). Scenes on
the project page use Google Photorealistic 3D Tiles, Project PLATEAU (MLIT Japan), Korea Heritage Service models,
OpenStreetMap, and CC0 props by Quaternius, Kenney and iPoly3D. We thank the authors for releasing their code and data.
