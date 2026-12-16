# Getting the TIER IV T4 LiDAR detection sample

The ground-truth evaluation uses the public LiDAR detection sample in TIER IV's T4 format, which is distributed with Autoware's `lidar_centerpoint` documentation. It has three annotated scenes (6, 7 and 10). Each scene lasts 103.6 s, with 1,037 concatenated LiDAR frames at 10 Hz and 3D box annotations at 2 Hz on 200 keyframes. **This repository does not include the dataset.** Download it from the official source and follow its terms of use.

## 1. Download

```bash
mkdir -p ~/datasets/T4 && cd ~/datasets/T4
wget https://autoware-files.s3.us-west-2.amazonaws.com/dataset/lidar_detection_sample_dataset.tar.gz
tar -xvf lidar_detection_sample_dataset.tar.gz
export T4_ROOT=~/datasets/T4/lidar_detection_sample_dataset
```

Check the layout. The scripts expect one folder per scene:

```
$T4_ROOT/
  scene_6/   annotation/  data/LIDAR_CONCAT/  input_bag/  ...
  scene_7/   ...
  scene_10/  ...
```

If the archive unpacks with a different top-level folder name, point `T4_ROOT` at the folder that contains `scene_6`, `scene_7` and `scene_10`.

## 2. Ground truth in the LiDAR frame

The T4 annotations are stored in the global frame. This converts them into the `LIDAR_CONCAT` (base_link) frame of each keyframe and writes `<scene>/gt_lidar_frame.json`:

```bash
for s in scene_6 scene_7 scene_10; do python3 scripts/t4_export_gt.py --scene $s; done
```

## 3. Consistent identities

The sample's `instance_token` values do not follow one physical object across keyframes: 31.6 %, 72.8 % and 50.0 % of consecutive links in scenes 6, 7 and 10 imply speeds above 20 m/s. The boxes themselves are accurate. `t4_relink_gt.py` rebuilds identities from the boxes alone (same class, constant-velocity gating, Hungarian assignment per keyframe). It writes four variants next to the original file:

```bash
python3 scripts/t4_relink_gt.py --dataset-root $T4_ROOT
# -> <scene>/gt_lidar_frame_relinked_{g2_gap1s,g3_gap2s,g3_gap3s,g4_gap3s}.json
```

The tag gives the linking gate and the longest annotation gap an identity may bridge (2 m / 1 s, 3 m / 2 s, 3 m / 3 s, 4 m / 3 s). The paper reports every variant, and uses 3 m / 2 s where it shows only one. Positions, sizes, rotations and classes are never changed, and the original TIER IV token is kept as `orig_instance_token`.

## What must not be committed

The dataset, the detection bags, the tracker runs and every derived file (`gt_lidar_frame*.json`, `*.npz`, `results/`) stay outside the repository. `.gitignore` already excludes them.
