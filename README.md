# RADA-ATS: Reliability-Aware Data Association and Adaptive Track Survival for the Autoware LiDAR tracker

This repository holds the tracker code and the evaluation pipeline behind the paper *"Enhancing LiDAR-Based Multi-Object Tracking in Autoware Using Reliability-Aware Data Association and Adaptive Track Survival for Dense Mixed-Traffic Environments"* (manuscript under review).

RADA-ATS is a training-free extension of the Autoware Universe multi-object tracker (`autoware_multi_object_tracker`). The detector, motion models and gating stay unchanged. Three things are added:

| Module | What it does |
|---|---|
| **RADA**: Reliability-Aware Data Association | The assignment score of every gated track–detection pair becomes S = 0.60·S_dist + 0.20·S_rel + 0.20·S_exist. S_dist is Autoware's distance score, S_rel = N_m / (N_m + N_mm + 1) is the track's measurement reliability and S_exist is Autoware's existence probability. The global assignment (muSSP) is unchanged. |
| **ATS**: Adaptive Track Survival | The fixed 1 s timeout for unmatched tracks is replaced by T_surv = 1 + 2R seconds, so reliable tracks bridge longer occlusions. |
| **Measurement-gated output** | A confirmed track is published only if it was measured within τ seconds (τ = 0 s in the paper). Coasting tracks are kept internally and re-matched with their old ID. |

With the default parameters the package reproduces the published RADA-ATS. With `rada.w_dist=1, w_rel=0, w_exist=0, ats.mode=fixed, ats.fixed_time=1.0` and the gate off, it reproduces upstream Autoware exactly.

## Results on the TIER IV T4 sample (scenes 6, 7 and 10)

All configurations receive identical, frozen CenterPoint detections. The values are measurement-gated output with identity variant 3 m / 2 s.

| Tracker | HOTA | AssA | IDF1 | IDSW |
|---|---|---|---|---|
| Autoware baseline (fixed 1 s) | 57.27 | 55.80 | 61.36 | 391 |
| RADA-ATS | **58.64** | **58.75** | **64.33** | **325** |

The tracker overhead is 0.04 ms per frame. See the paper for all controls (fixed timeouts of 1.5 to 3.0 s, ablations, bootstrap intervals and the four ground-truth identity variants).

## Repository layout

```
autoware_multi_object_tracker/   modified Autoware package (ROS 2 Humble, Autoware Universe 2512383a)
patches/                         diff between the tracker used for the paper and this evaluation build
scripts/                         dataset preparation, lockstep replay, evaluation, checks
third_party/trackeval/           TrackEval (HOTA, CLEAR, Identity), unmodified, MIT
analysis/                        notebook used for the paper's tables and figures + helpers
tests/                           synthetic test of the evaluation code (no dataset needed)
tools/                           diff against upstream Autoware, small calculators
docs/                            dataset download and full reproduction guide
```

## Quick start

```bash
# 1. Build the tracker in its own workspace (does not touch your Autoware install)
mkdir -p ~/T4_RADA_Evaluation/mot_ws/src
cp -r autoware_multi_object_tracker ~/T4_RADA_Evaluation/mot_ws/src/
source ~/autoware/install/setup.bash          # your Autoware Universe workspace
cd ~/T4_RADA_Evaluation/mot_ws && colcon build --packages-select autoware_multi_object_tracker \
    --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash

# 2. Check the evaluation code (no data needed)
python3 tests/test_gt_eval.py
```

Then follow [docs/T4_DATASET.md](docs/T4_DATASET.md) to download and prepare the T4 sample and [docs/REPRODUCE.md](docs/REPRODUCE.md) to run every configuration and the ground-truth evaluation.

## Tracker parameters added

| Parameter | Default | Meaning |
|---|---|---|
| `rada.w_dist`, `rada.w_rel`, `rada.w_exist` | 0.60, 0.20, 0.20 | Weights of the association score (gated pairs only) |
| `ats.mode` | `linear` | `linear`: T = t_min + (t_max − t_min)·R; `fixed`: T = fixed_time |
| `ats.t_min`, `ats.t_max`, `ats.fixed_time` | 1.0, 3.0, 1.0 | Survival times in seconds |
| `eval.publish_max_coast` | −1 (off) | Measurement gate τ in seconds; −1 keeps Autoware's output |
| `eval.direct_input` | false | Process each input message exactly once (lockstep evaluation) |
| `eval.log_dir` | "" | Write per-frame logs (processed frames, deletions, published tracks, timing) |

Normal Autoware use is unchanged unless the `eval.*` parameters are set.

## Data

- **T4 sample dataset**: public, from TIER IV. It is **not** included here; see [docs/T4_DATASET.md](docs/T4_DATASET.md). The sample's own instance tokens do not follow one object over time, so `scripts/t4_relink_gt.py` rebuilds consistent identities from the boxes alone. Boxes are never changed.
- **Campus sequences S1–S3** (16-beam RoboSense LiDAR, recorded in real time on our campus shuttle): not public. The scripts accept them (`--scene S1`), but no recording, detection bag or derived file is part of this repository.

## Environment variables

| Variable | Default | Used for |
|---|---|---|
| `T4_ROOT` | `~/datasets/T4/lidar_detection_sample_dataset` | T4 sample dataset folder |
| `RADA_EVAL_ROOT` | `~/T4_RADA_Evaluation` | detection bags, tracker runs, results |
| `RADA_MOT_WS` | `$RADA_EVAL_ROOT/mot_ws` | workspace holding this tracker build |
| `RADA_WORK` | `.` | analysis notebook input tree |

## Licence

Apache License 2.0 (see `LICENSE` and `NOTICE`). The tracker is a modified copy of an Apache-2.0 Autoware package, and TrackEval keeps its MIT licence.

## Citation

The citation will be added once the paper is published.
