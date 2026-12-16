#!/usr/bin/env python3
# =============================================================================
# File        : t4_export_gt.py
# Project     : RADA-ATS evaluation on the TIER IV T4 sample dataset
# Description :
#   Converts the 3D box annotations of one T4 scene (nuScenes-style JSON in
#   <scene>/annotation/) from the global frame into the LIDAR_CONCAT
#   (base_link) frame of each annotated keyframe, and writes
#   <scene>/gt_lidar_frame.json, the ground-truth file read by
#   t4_relink_gt.py and t4_gt_eval.py.
#
#   p_lidar = R_global_lidar^T (p_global - t_global_lidar), with
#   T_global_lidar = T_global_ego(ego_pose) * T_ego_lidar(calibrated_sensor).
#   Quaternions are w, x, y, z. Box size is kept as width, length, height.
#
# Usage       :
#   python3 t4_export_gt.py --dataset-root $T4_ROOT --scene scene_6
# =============================================================================
import argparse
import json
import os

import numpy as np


def q2r(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def r2q(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [float(w), float(x), float(y), float(z)]


def export(scene_dir, scene, channel="LIDAR_CONCAT"):
    A = lambda n: json.load(open(os.path.join(scene_dir, "annotation", n + ".json")))
    sensors = {s["token"]: s["channel"] for s in A("sensor")}
    calib = {c["token"]: c for c in A("calibrated_sensor")}
    poses = {p["token"]: p for p in A("ego_pose")}
    cats = {c["token"]: c["name"] for c in A("category")}
    inst = {i["token"]: i["category_token"] for i in A("instance")}
    lidar = {}
    for sd in A("sample_data"):
        if sensors.get(calib.get(sd["calibrated_sensor_token"], {}).get("sensor_token")) == channel and sd.get("is_key_frame", True):
            lidar.setdefault(sd["sample_token"], sd)
    out, miss_l, miss_p, miss_c = [], 0, 0, 0
    for a in A("sample_annotation"):
        sd = lidar.get(a["sample_token"])
        if sd is None:
            miss_l += 1; continue
        pose, cs = poses.get(sd["ego_pose_token"]), calib.get(sd["calibrated_sensor_token"])
        if pose is None or cs is None:
            miss_p += 1; continue
        cname = cats.get(inst.get(a["instance_token"]))
        if cname is None:
            miss_c += 1; continue
        Rge, tge = q2r(pose["rotation"]), np.array(pose["translation"])
        Rel, tel = q2r(cs["rotation"]), np.array(cs["translation"])
        Rgl, tgl = Rge @ Rel, Rge @ tel + tge
        p = Rgl.T @ (np.array(a["translation"]) - tgl)
        out.append({"filename": sd["filename"], "sample_token": a["sample_token"], "timestamp": sd["timestamp"],
                    "instance_token": a["instance_token"], "class": cname,
                    "translation_lidar": [float(v) for v in p], "size_wlh": a["size"],
                    "rotation_lidar_wxyz": r2q(Rgl.T @ q2r(a["rotation"])),
                    "num_lidar_pts": a.get("num_lidar_pts", -1)})
    return {"dataset": "Tier IV T4 sample dataset", "scene": scene, "coordinate_frame": f"{channel} (base_link)",
            "quaternion_order": "wxyz", "box_size_order": "width_length_height",
            "source_annotation_frame": "global/odometry",
            "conversion": "p_lidar = R_global_lidar.T @ (p_global - t_global_lidar)",
            "lidar_frame_count": len(lidar), "converted_annotation_count": len(out),
            "missing_lidar_record_count": miss_l, "missing_pose_or_calibration_count": miss_p,
            "missing_category_count": miss_c, "annotations": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", default=os.environ.get("T4_ROOT", os.path.expanduser("~/datasets/T4/lidar_detection_sample_dataset")))
    ap.add_argument("--scene", required=True)
    args = ap.parse_args()
    d = os.path.join(args.dataset_root, args.scene)
    gt = export(d, args.scene)
    json.dump(gt, open(os.path.join(d, "gt_lidar_frame.json"), "w"), indent=1)
    print(f"{args.scene}: {gt['converted_annotation_count']} boxes in {gt['lidar_frame_count']} keyframes -> "
          f"{os.path.join(d, 'gt_lidar_frame.json')}")


if __name__ == "__main__":
    main()
