#!/usr/bin/env python3
# =============================================================================
# File        : t4_relink_gt.py
# Project     : T4_RADA_Evaluation
# Location    : scripts/t4_relink_gt.py
# Author      : Shyam Rithin S
# Created     : 2026-12-14
# -----------------------------------------------------------------------------
# Description :
#   Derives consistent ground-truth object identities for the T4 LiDAR
#   detection sample dataset and writes them into copies of the GT files.
#
#   Why: the instance_token values in the T4 sample's sample_annotation.json
#   do not follow one physical object across keyframes (31.6 %, 72.8 % and
#   50.0 % of consecutive links in scenes 6, 7 and 10 imply speeds above
#   20 m/s, up to ~300 m/s). The boxes themselves are accurate; only the
#   identity links are unusable for tracking evaluation.
#
#   Method (deterministic, offline, uses only the GT boxes):
#     - keyframes are processed in sample order, boxes in the global frame
#     - a box can only continue an identity of the same class
#     - identities with >= 2 boxes predict their position with constant
#       velocity; a box is accepted within GATE * (keyframes since last box)
#     - identities with 1 box accept a box within class max speed * dt
#       (car/truck/bus 15 m/s, bicycle 8 m/s, pedestrian 3 m/s)
#     - one-to-one assignment per keyframe by the Hungarian method
#     - an identity may skip up to MAX_GAP keyframes (unannotated frames)
#   Box positions, sizes, rotations and classes are NOT changed.
#
#   Output: <dataset>/<scene>/gt_lidar_frame_relinked_<tag>.json
#     identical to gt_lidar_frame.json except instance_token (derived id) and
#     a new field orig_instance_token (TIER IV token). Originals untouched.
#   Default grid (tag: gate m, max gap keyframes):
#     g2_gap1s: 2.0, 2 | g3_gap2s: 3.0, 4 | g3_gap3s: 3.0, 6 | g4_gap3s: 4.0, 6
#
# Usage :
#   python3 t4_relink_gt.py                 # all scenes, whole grid
#   python3 t4_relink_gt.py --scenes scene_6 --grid g3_gap2s
# =============================================================================

import argparse
import collections
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

GRID = {"g2_gap1s": (2.0, 2), "g3_gap2s": (3.0, 4), "g3_gap3s": (3.0, 6), "g4_gap3s": (4.0, 6)}
VMAX = {"car": 15.0, "truck": 15.0, "bus": 15.0, "bicycle": 8.0, "pedestrian": 3.0}


def load_scene(scene_dir):
    d = os.path.join(scene_dir, "annotation")
    samples = json.load(open(os.path.join(d, "sample.json")))
    anns = json.load(open(os.path.join(d, "sample_annotation.json")))
    cats = {c["token"]: c["name"] for c in json.load(open(os.path.join(d, "category.json")))}
    inst_cls = {i["token"]: cats[i["category_token"]]
                for i in json.load(open(os.path.join(d, "instance.json")))}
    by_tok = {s["token"]: s for s in samples}
    first = [s for s in samples if not s["prev"]]
    if len(first) != 1:
        raise RuntimeError("expected exactly one first sample")
    order, cur, k = {}, first[0]["token"], 0
    while cur:
        order[cur] = k
        k += 1
        cur = by_tok[cur]["next"]
    ts = {s["token"]: s["timestamp"] for s in samples}
    return anns, order, ts, inst_cls


def derive_ids(anns, order, ts, inst_cls, gate, max_gap):
    frames = collections.defaultdict(list)
    for a in anns:
        frames[order[a["sample_token"]]].append(a)
    tracks, assign, nid = [], {}, 0
    for k in range(max(order.values()) + 1):
        A = frames.get(k, [])
        if not A:
            continue
        tk = ts[A[0]["sample_token"]]
        live = [t for t in tracks if k - t["k"] <= max_gap + 1]
        C = np.full((len(live), len(A)), 1e9)
        for i, t in enumerate(live):
            dt = (tk - t["t"]) / 1e6
            for j, a in enumerate(A):
                if inst_cls[a["instance_token"]] != t["cls"]:
                    continue
                p = np.array(a["translation"][:2])
                if t["n"] >= 2:
                    d, g = np.linalg.norm(p - (t["pos"] + t["vel"] * dt)), gate * (k - t["k"])
                else:
                    d, g = np.linalg.norm(p - t["pos"]), VMAX[t["cls"]] * dt
                if d <= g:
                    C[i, j] = d
        used = set()
        if live:
            r, c = linear_sum_assignment(C)
            for i, j in zip(r, c):
                if C[i, j] >= 1e9:
                    continue
                t, a = live[i], A[j]
                p = np.array(a["translation"][:2])
                dt = (tk - t["t"]) / 1e6
                t["vel"], t["pos"], t["t"], t["k"] = (p - t["pos"]) / dt, p, tk, k
                t["n"] += 1
                assign[a["token"]] = t["id"]
                used.add(j)
        for j, a in enumerate(A):
            if j not in used:
                tracks.append({"id": nid, "cls": inst_cls[a["instance_token"]], "k": k, "t": tk,
                               "pos": np.array(a["translation"][:2]), "vel": np.zeros(2), "n": 1})
                assign[a["token"]] = nid
                nid += 1
    return assign


def plausibility(anns, ts, id_of):
    by = collections.defaultdict(list)
    for a in anns:
        by[id_of(a)].append((ts[a["sample_token"]], a["translation"][0], a["translation"][1]))
    sp, lens = [], []
    for L in by.values():
        L.sort()
        lens.append(len(L))
        for p, q in zip(L, L[1:]):
            sp.append(math.hypot(q[1] - p[1], q[2] - p[2]) / ((q[0] - p[0]) / 1e6))
    sp = np.array(sp) if sp else np.zeros(1)
    return {"identities": len(by), "median_boxes_per_identity": float(np.median(lens)),
            "max_speed_mps": float(sp.max()), "share_links_over_20mps": float(np.mean(sp > 20))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default=os.environ.get("T4_ROOT", os.path.expanduser("~/datasets/T4/lidar_detection_sample_dataset")))
    ap.add_argument("--scenes", nargs="+", default=["scene_6", "scene_7", "scene_10"])
    ap.add_argument("--grid", nargs="+", default=list(GRID), choices=list(GRID))
    a = ap.parse_args()

    for scene in a.scenes:
        sdir = os.path.join(a.dataset_root, scene)
        anns, order, ts, inst_cls = load_scene(sdir)
        gt = json.load(open(os.path.join(sdir, "gt_lidar_frame.json")))
        key2ann = {(x["sample_token"], x["instance_token"]): x["token"] for x in anns}
        if len(key2ann) != len(anns):
            sys.exit(f"{scene}: (sample, instance) is not unique, cannot map GT entries")
        if len(gt["annotations"]) != len(anns):
            sys.exit(f"{scene}: GT file has {len(gt['annotations'])} boxes, annotations {len(anns)}")
        print(f"===== {scene} ({len(anns)} boxes) =====")
        orig = plausibility(anns, ts, lambda x: x["instance_token"])
        print(f"  original TIER IV ids : {orig['identities']:4d} ids | max speed "
              f"{orig['max_speed_mps']:6.1f} m/s | links > 20 m/s {100*orig['share_links_over_20mps']:5.1f}%")
        for tag in a.grid:
            gate, gap = GRID[tag]
            asg = derive_ids(anns, order, ts, inst_cls, gate, gap)
            pl = plausibility(anns, ts, lambda x: asg[x["token"]])
            out = json.loads(json.dumps(gt))
            for box in out["annotations"]:
                ann_tok = key2ann[(box["sample_token"], box["instance_token"])]
                box["orig_instance_token"] = box["instance_token"]
                box["instance_token"] = f"{tag}_{asg[ann_tok]:05d}"
            out["identity_relinking"] = {"tag": tag, "gate_m": gate, "max_gap_keyframes": gap,
                                         "class_max_speed_mps": VMAX,
                                         "reason": "T4 sample instance_token not consistent over time",
                                         "original_identity_check": orig, "derived_identity_check": pl}
            path = os.path.join(sdir, f"gt_lidar_frame_relinked_{tag}.json")
            with open(path, "w") as f:
                json.dump(out, f, indent=1)
            print(f"  {tag:9s} (gate {gate} m, gap {gap*0.5:.0f} s): {pl['identities']:4d} ids | "
                  f"median {pl['median_boxes_per_identity']:4.0f} boxes | max speed "
                  f"{pl['max_speed_mps']:5.1f} m/s | links > 20 m/s "
                  f"{100*pl['share_links_over_20mps']:4.1f}% -> {os.path.basename(path)}")


if __name__ == "__main__":
    main()
