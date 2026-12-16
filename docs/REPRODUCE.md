# Reproducing the T4 evaluation

Tested on Ubuntu 22.04, ROS 2 Humble and Autoware Universe at commit `2512383a` (25 July 2024), with the TIER IV pretrained CenterPoint (TensorRT FP16), CycloneDDS as the ROS 2 middleware, and an RTX 3070 8 GB GPU.

```
$RADA_EVAL_ROOT/                       (default ~/T4_RADA_Evaluation)
  mot_ws/                              colcon workspace with this tracker build
  <scene>/detections/detbag_<scene>_*  frozen CenterPoint detections (one bag per scene)
  <scene>/tracking/<config>/run_*/     tracker runs (tracks.csv, ego_pose.csv, tracker_logs/, run_meta.json)
  results/gt_eval_<timestamp>/         TrackEval output
```

## Step 0: environment

```bash
export T4_ROOT=~/datasets/T4/lidar_detection_sample_dataset
export RADA_EVAL_ROOT=~/T4_RADA_Evaluation
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp     # avoids dropped LiDAR frames during replay
pip install -r requirements.txt
```

Build the tracker in its own workspace, as shown in the README. Your Autoware installation is not modified.

## Step 1: freeze the detections (once per scene)

Detection is run **once** per scene. Every tracker configuration then reads the same detection bag, so the trackers are the only thing that differs between runs.

1. Start Autoware's LiDAR CenterPoint node with the TIER IV pretrained model, using your normal Autoware perception launch with the T4 sensor configuration.
2. Record the detections together with the transforms:
   ```bash
   mkdir -p $RADA_EVAL_ROOT/scene_10/detections
   ros2 bag record -o $RADA_EVAL_ROOT/scene_10/detections/detbag_scene_10_$(date +%Y%m%d) \
       /perception/object_recognition/detection/objects /tf /tf_static
   ```
3. Play the scene's input bag with `ros2 bag play $T4_ROOT/scene_10/input_bag --clock`. Stop the recorder after playback ends.
4. Check that every LiDAR frame has exactly one detection message (1,037 per T4 scene). `scripts/record_detections_v2.py` also records the same topic to JSON for inspection.

## Step 2: run the tracker configurations

`run_tracker_config.py` starts the tracker in direct-input mode, feeds the detection bag in lockstep through `t4_feed_and_record.py`, and applies a verification gate. The gate checks that every frame was processed exactly once and in order, and that there is one output per input.

```bash
source $RADA_EVAL_ROOT/mot_ws/install/setup.bash
for s in scene_6 scene_7 scene_10; do
  for c in baseline rada ats rada_ats fixed_1.5 fixed_2.0 fixed_2.5 fixed_3.0 rada_rel rada_exist; do
    python3 scripts/run_tracker_config.py --scene $s --config $c
  done
done
```

Presets (`--config custom --w ... --ats ...` for anything else):

| Preset | Weights (dist / rel / exist) | Survival |
|---|---|---|
| `baseline` | 1 / 0 / 0 | fixed 1.0 s (upstream Autoware) |
| `rada` | 0.60 / 0.20 / 0.20 | fixed 1.0 s |
| `ats` | 1 / 0 / 0 | linear 1 + 2R s |
| `rada_ats` | 0.60 / 0.20 / 0.20 | linear 1 + 2R s (published method) |
| `fixed_1.5` … `fixed_3.0` | 1 / 0 / 0 | fixed 1.5 / 2.0 / 2.5 / 3.0 s |
| `rada_rel`, `rada_exist` | 0.60 / 0.20 / 0 and 0.60 / 0 / 0.20 | fixed 1.0 s (ablations) |

Every run logs, for each published track, how long ago it was last measured. The measurement gate can therefore be applied offline. To confirm once that the offline gate equals an online gated run:

```bash
python3 scripts/run_tracker_config.py --scene scene_10 --config rada_ats --publish-gate 0
python3 scripts/compare_gate_online.py --gate 0 --configs rada_ats --scenes scene_10
```

Runs are deterministic. `compare_runs.py <runA> <runB>` checks that two runs of one configuration match exactly.

## Step 3: ground-truth evaluation

```bash
for g in g2_gap1s g3_gap2s g3_gap3s g4_gap3s; do
  python3 scripts/t4_gt_eval.py --gt-name gt_lidar_frame_relinked_$g.json \
      --coast-gates none 0 0.15 0.25 0.35 0.5 0.75 1
done
```

The protocol (written to `eval_protocol.json` in every result folder) is as follows:

- Evaluation uses the 200 annotated keyframes per scene, within ±76.8 m of the sensor.
- Matching is class-aware. A match needs a centre distance of at most 2 m, with similarity 1 − d/4 m.
- Ground-truth boxes with no LiDAR points are removed.
- Trailers count as trucks and motorcycles as bicycles.
- The metrics are HOTA/DetA/AssA, CLEAR (MOTA, FP, FN, IDSW, Frag) and IDF1, computed by the bundled TrackEval.

## Step 4: tables and figures

`analysis/paper_analysis.ipynb` holds the analysis used for the paper's tables and figures. It includes the 20 s block bootstrap, lifetimes, runtime and the bird's-eye-view figures. It reads the run tree above. The point-cloud backgrounds come from `scripts/export_bev_background.py`, the CenterPoint timing from `scripts/export_debug_timing.py`, and the "(a)/(b)" panel labels were applied with `analysis/relabel_panels.py`. Cells for the campus sequences need the private S1–S3 data and will not run without it.

## Helpers

- `tools/ats_effective_survival.py` prints the effective survival time of a track with N_m matches and no misses (for example 1.2 s for N_m = 1 and 2.6 s for N_m = 100).
- `scripts/check_sbag.py` runs read-only checks on a campus bag and its detection bag. It is only useful with the private recordings.
- `tools/make_upstream_diff.sh` diffs this package against upstream Autoware `2512383a`.
