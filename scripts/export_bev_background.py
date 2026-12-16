#!/usr/bin/env python3
# =============================================================================
# File        : export_bev_background.py
# Project     : T4_RADA_Evaluation
# Location    : scripts/export_bev_background.py
# Author      : Shyam Rithin S
# Created     : 2026-12-14
# -----------------------------------------------------------------------------
# Description :
#   Exports small, downsampled LiDAR backgrounds for the bird's-eye-view
#   ("map style") figures. Read-only on the datasets.
#
#   T4 scenes: every --step-th LIDAR_CONCAT keyframe is loaded, moved into
#   base_link with calibrated_sensor, cropped and voxel-downsampled. Points stay
#   in base_link per frame, together with the frame timestamp and the dataset's
#   own ego pose; the figure script places them in the map frame with the
#   tracker's ego_pose.csv (the same frame as the tracks) and cross-checks the
#   two poses.
#   S bags: the sensor is stationary (identity transforms), so --n-clouds clouds
#   spread over the bag are accumulated and voxel-downsampled.
#
#   Output: ~/T4_RADA_Evaluation/figures_input/bev_<scene>.npz
#
# Usage :
#   python3 export_bev_background.py --t4 scene_6 scene_7 scene_10
#   python3 export_bev_background.py --sbag S1 <bag dir> --sbag S2 <bag dir> --sbag S3 <bag dir>
# =============================================================================

import argparse
import json
import os
import sys

import numpy as np

T4_ROOT = os.environ.get("T4_ROOT", os.path.expanduser("~/datasets/T4/lidar_detection_sample_dataset"))
OUT = os.path.expanduser("~/T4_RADA_Evaluation/figures_input")


def quat_wxyz_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def voxel_down(pts, inten, voxel):
    key = np.floor(pts[:, :3] / voxel).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return pts[idx], inten[idx]


def load_pcd_bin(path):
    raw = np.fromfile(path, dtype=np.float32)
    # T4 / nuScenes-style binaries: 5 floats (x, y, z, intensity, ring/time) or 4
    for k in (5, 4, 6):
        if raw.size % k == 0:
            p = raw.reshape(-1, k)
            if np.all(np.isfinite(p[:, :3])) and np.abs(p[:, :3]).max() < 1000:
                return p[:, :3], p[:, 3], k
    raise RuntimeError(f"cannot work out the point layout of {path} ({raw.size} floats)")


def export_t4(scene, step, voxel, rng):
    D = f"{T4_ROOT}/{scene}"
    ann = f"{D}/annotation"
    sd = json.load(open(f"{ann}/sample_data.json"))
    cs = {c["token"]: c for c in json.load(open(f"{ann}/calibrated_sensor.json"))}
    ep = {e["token"]: e for e in json.load(open(f"{ann}/ego_pose.json"))}
    lid = sorted([s for s in sd if "LIDAR_CONCAT" in s["filename"]], key=lambda s: s["timestamp"])
    pick = lid[::step]
    frames_pts, frames_int, stamps, ego = [], [], [], []
    k_seen = set()
    for s in pick:
        p, inten, k = load_pcd_bin(f"{D}/{s['filename']}")
        k_seen.add(k)
        c = cs[s["calibrated_sensor_token"]]
        R = quat_wxyz_to_R(c["rotation"])
        p = p @ R.T + np.asarray(c["translation"])
        m = (np.abs(p[:, 0]) <= rng) & (np.abs(p[:, 1]) <= rng) & (p[:, 2] > -3.0) & (p[:, 2] < 4.0)
        p, inten = voxel_down(p[m], inten[m], voxel)
        frames_pts.append(p.astype(np.float32))
        frames_int.append(np.clip(inten, 0, 255).astype(np.uint8))
        stamps.append(s["timestamp"])
        e = ep[s["ego_pose_token"]]
        ego.append(list(e["translation"]) + list(e["rotation"]))
    n = np.array([len(x) for x in frames_pts])
    out = f"{OUT}/bev_{scene}.npz"
    np.savez_compressed(out, points=np.concatenate(frames_pts), intensity=np.concatenate(frames_int),
                        counts=n, stamps_us=np.array(stamps, dtype=np.int64),
                        ego_pose_dataset=np.array(ego), frame="base_link",
                        calibrated_sensor=json.dumps(cs[pick[0]["calibrated_sensor_token"]]))
    print(f"{scene}: {len(pick)} of {len(lid)} keyframes, floats/point {sorted(k_seen)}, "
          f"{n.sum()} points after {voxel} m voxels -> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


def export_sbag(name, bag, n_clouds, voxel, rng):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="sqlite3"),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    r.set_filter(rosbag2_py.StorageFilter(topics=["/rslidar_points"]))
    msgs = []
    while r.has_next():
        msgs.append(r.read_next()[1])
    pick = np.linspace(0, len(msgs) - 1, n_clouds).round().astype(int)
    P, I = [], []
    for i in pick:
        m = deserialize_message(msgs[i], PointCloud2)
        a = point_cloud2.read_points(m, field_names=("x", "y", "z", "intensity"), skip_nans=True)
        a = np.stack([a["x"], a["y"], a["z"], a["intensity"]], axis=1).astype(np.float32)
        P.append(a[:, :3]); I.append(a[:, 3])
    p, inten = np.concatenate(P), np.concatenate(I)
    msk = (np.abs(p[:, 0]) <= rng) & (np.abs(p[:, 1]) <= rng)
    p, inten = voxel_down(p[msk], inten[msk], voxel)
    out = f"{OUT}/bev_{name}.npz"
    np.savez_compressed(out, points=p.astype(np.float32), intensity=np.clip(inten, 0, 255).astype(np.uint8),
                        frame="rslidar = base_link = map (identity)", clouds_used=pick)
    print(f"{name}: {n_clouds} of {len(msgs)} clouds, {len(p)} points after {voxel} m voxels -> "
          f"{out} ({os.path.getsize(out) / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t4", nargs="*", default=[])
    ap.add_argument("--sbag", nargs=2, action="append", default=[], metavar=("NAME", "BAG"))
    ap.add_argument("--step", type=int, default=4, help="T4: every n-th keyframe (default 4 = 50 of 200)")
    ap.add_argument("--n-clouds", type=int, default=30, help="S bags: clouds to accumulate")
    ap.add_argument("--voxel", type=float, default=0.2)
    ap.add_argument("--range", type=float, default=80.0)
    a = ap.parse_args()
    if not a.t4 and not a.sbag:
        sys.exit("nothing to do: give --t4 and/or --sbag")
    os.makedirs(OUT, exist_ok=True)
    for s in a.t4:
        export_t4(s, a.step, a.voxel, a.range)
    for name, bag in a.sbag:
        export_sbag(name, os.path.expanduser(bag), a.n_clouds, a.voxel, a.range)


if __name__ == "__main__":
    main()
