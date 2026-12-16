#!/usr/bin/env python3
# =============================================================================
# File        : t4_gt_eval.py
# Project     : T4_RADA_Evaluation
# Location    : scripts/t4_gt_eval.py
# Author      : Shyam Rithin S
# Created     : 2026-12-14
# -----------------------------------------------------------------------------
# Description :
#   Ground-truth evaluation of tracker runs on the T4 scenes with the standard
#   TrackEval implementations (HOTA, CLEAR-MOT, Identity; Luiten et al.,
#   github.com/JonathonLuiten/TrackEval, commit 12c8791, MIT licence, bundled
#   in ../third_party/trackeval).
#
#   Protocol (stated in the paper):
#     - Evaluated at the 200 annotated keyframes (2 Hz) of each scene; the
#       tracker itself runs on all 1,037 frames (10 Hz).
#     - Tracks are moved from map to base_link with the ego pose recorded at
#       the same stamp (ego_pose.csv). GT is already in base_link.
#     - Region: |x| <= RANGE and |y| <= RANGE in base_link (default 76.8 m, the
#       CenterPoint input range) for both GT and tracks. GT boxes with zero
#       LiDAR points are removed.
#     - Class-aware matching: a track can match a GT object only if their
#       classes agree. Track class = highest-probability class in that frame.
#       Class map: CAR->car, TRUCK/TRAILER->truck, BUS->bus,
#       BICYCLE/MOTORCYCLE->bicycle, PEDESTRIAN->pedestrian, UNKNOWN dropped.
#     - Similarity = max(0, 1 - d / (2 * DIST)), d = 2D centre distance.
#       CLEAR/Identity count a match when similarity >= 0.5, i.e. d <= DIST
#       (default 2.0 m, as in the nuScenes tracking benchmark). HOTA averages
#       over its 19 similarity thresholds (distances 0.2 m to 3.8 m).
#     - "ALL" combines the three scenes as one benchmark (TrackEval
#       combine_sequences). Per-class results are also written.
#
#   Input  : ~/T4_RADA_Evaluation/<scene>/tracking/<config>/run_*/ (latest run
#            whose run_meta.json has gate_passed = true)
#   Output : ~/T4_RADA_Evaluation/results/gt_eval_<timestamp>/
#              metrics_overall.csv, metrics_per_class.csv, eval_protocol.json
#
# Usage :
#   python3 t4_gt_eval.py                       # all scenes, all configs
#   python3 t4_gt_eval.py --configs baseline rada_ats --range 50
#   python3 t4_gt_eval.py --eval-root /path/T4_RADA_Evaluation --gt-root /path/T4_dataset
#   python3 t4_gt_eval.py --gt-name gt_lidar_frame_relinked_g3_gap2s.json
#
#   v2: --coast-gates applies a publish gate offline: at each keyframe a track is
#   kept only if it was measured within the last T seconds (from the run's
#   tracker_logs/published_log.csv). "none" = the run's output as published.
#   Results appear as config@cgT. Because the gate changes only what is
#   published, this equals running the tracker with --publish-gate T; check it
#   once with an online run (config name <config>_pgT).
#   Every gated or ungated load also checks that tracks.csv and published_log.csv
#   agree on which tracks were published at each keyframe.
#
#   python3 t4_gt_eval.py --gt-name gt_lidar_frame_relinked_g3_gap2s.json \
#       --configs baseline ats --coast-gates none 0 0.3 0.5
#
#   IMPORTANT: the T4 sample's own instance_token values are not consistent over
#   time, so identity metrics (HOTA, AssA, IDF1, IDSW, Frag, MOTA) are only
#   meaningful with the relinked GT files made by t4_relink_gt.py.
# =============================================================================

import argparse
import csv
import glob
import json
import math
import os
import sys
from datetime import datetime

import numpy as np

# TrackEval (2022) uses aliases removed in NumPy 1.24; restore them before import.
for _name, _type in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _name):
        setattr(np, _name, _type)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "third_party"))
from trackeval.metrics import CLEAR, HOTA, Identity  # noqa: E402

EVAL_ROOT = os.environ.get("RADA_EVAL_ROOT", os.path.expanduser("~/T4_RADA_Evaluation"))
GT_ROOT = os.environ.get("T4_ROOT", os.path.expanduser("~/datasets/T4/lidar_detection_sample_dataset"))
GT_NAME = "gt_lidar_frame.json"
SCENES = ["scene_6", "scene_7", "scene_10"]
CLASSES = ["car", "truck", "bus", "bicycle", "pedestrian"]
TRACK_CLASS_MAP = {"CAR": "car", "TRUCK": "truck", "TRAILER": "truck", "BUS": "bus",
                   "BICYCLE": "bicycle", "MOTORCYCLE": "bicycle", "PEDESTRIAN": "pedestrian"}
MATCH_TOL_NS = 1_000_000  # GT stamp (us) vs frame stamp (ns): nearest within 1 ms

HOTA_FIELDS = ["HOTA", "DetA", "AssA", "DetRe", "DetPr", "AssRe", "AssPr", "LocA"]
CLEAR_FIELDS = ["MOTA", "MOTP", "CLR_TP", "CLR_FN", "CLR_FP", "IDSW", "Frag", "MT", "PT", "ML"]
ID_FIELDS = ["IDF1", "IDR", "IDP"]


# --------------------------------------------------------------------------- inputs
def latest_passed_run(scene, config):
    runs = sorted(glob.glob(f"{EVAL_ROOT}/{scene}/tracking/{config}/run_*/run_meta.json"))
    for m in reversed(runs):
        if json.load(open(m)).get("gate_passed"):
            return os.path.dirname(m)
    return None


def load_gt(scene):
    gt = json.load(open(f"{GT_ROOT}/{scene}/{GT_NAME}"))
    frames = {}
    for a in gt["annotations"]:
        ts = int(a["timestamp"]) * 1000
        frames.setdefault(ts, []).append(a)
    return frames


def load_ego(run_dir):
    ego = {}
    with open(os.path.join(run_dir, "ego_pose.csv")) as f:
        for r in csv.DictReader(f):
            if r["ok"] != "1":
                continue
            ego[int(r["stamp_ns"])] = (float(r["x"]), float(r["y"]), float(r["z"]),
                                       float(r["qw"]), float(r["qx"]), float(r["qy"]),
                                       float(r["qz"]))
    return ego


def load_tracks(run_dir, wanted_stamps, coast_gate=None):
    """Tracks at the wanted stamps. coast_gate (s): keep only tracks measured within
    that many seconds, using tracker_logs/published_log.csv (v2 runs)."""
    rows = {}
    with open(os.path.join(run_dir, "tracks.csv")) as f:
        for r in csv.DictReader(f):
            s = int(r["stamp_ns"])
            if s in wanted_stamps:
                rows.setdefault(s, []).append(r)
    plog = os.path.join(run_dir, "tracker_logs", "published_log.csv")
    if not os.path.exists(plog):
        if coast_gate is not None:
            raise RuntimeError(f"{run_dir}: no published_log.csv (run made with the v1 build); "
                               "re-run it with the v2 build to use --coast-gates")
        return rows
    elapsed, published = {}, set()
    with open(plog) as f:
        for r in csv.DictReader(f):
            s = int(r["stamp_ns"])
            if s in wanted_stamps:
                elapsed[(s, r["uuid"])] = float(r["elapsed_since_measurement"])
                if r["published"] == "1":
                    published.add((s, r["uuid"]))
    # integrity: the tracks the feeder recorded are exactly the ones the node published
    recorded = {(s, r["track_id"]) for s, rs in rows.items() for r in rs}
    if recorded != published:
        raise RuntimeError(f"{run_dir}: tracks.csv and published_log.csv disagree "
                           f"({len(recorded - published)} only in tracks.csv, "
                           f"{len(published - recorded)} only in published_log.csv)")
    if coast_gate is None:
        return rows
    return {s: [r for r in rs if elapsed[(s, r["track_id"])] <= coast_gate + 1e-6]
            for s, rs in rows.items()}


def quat_to_rot(qw, qx, qy, qz):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def map_to_base_link(p_map, ego):
    """ego = map<-base_link transform (t, q). Returns p in base_link."""
    t = np.array(ego[:3])
    R = quat_to_rot(*ego[3:])
    return R.T @ (np.asarray(p_map) - t)


# --------------------------------------------------------------------------- data
def build_sequence(scene, run_dir, rng, dist, cls_filter=None, coast_gate=None):
    """Return a TrackEval data dict for one scene (optionally one class)."""
    gt_frames = load_gt(scene)
    ego = load_ego(run_dir)
    ego_stamps = sorted(ego)
    keyframes = sorted(gt_frames)

    # match every GT keyframe to a processed frame stamp
    frame_of = {}
    for ts in keyframes:
        i = np.searchsorted(ego_stamps, ts)
        cands = ego_stamps[max(0, i - 1):i + 1]
        best = min(cands, key=lambda s: abs(s - ts)) if cands else None
        if best is None or abs(best - ts) > MATCH_TOL_NS:
            raise RuntimeError(f"{scene}: GT keyframe {ts} has no tracker frame within 1 ms")
        frame_of[ts] = best
    tracks = load_tracks(run_dir, set(frame_of.values()), coast_gate)

    gt_id_map, trk_id_map = {}, {}
    gt_ids, trk_ids, sims = [], [], []
    n_gt_dets = n_trk_dets = 0
    for ts in keyframes:
        # GT in base_link
        g_pos, g_cls, g_id = [], [], []
        for a in gt_frames[ts]:
            c = a["class"].lower()
            x, y = a["translation_lidar"][0], a["translation_lidar"][1]
            if c not in CLASSES or a.get("num_lidar_pts", 1) == 0:
                continue
            if abs(x) > rng or abs(y) > rng:
                continue
            if cls_filter and c != cls_filter:
                continue
            g_pos.append((x, y)); g_cls.append(c)
            g_id.append(gt_id_map.setdefault(a["instance_token"], len(gt_id_map)))
        # tracks moved to base_link
        fs = frame_of[ts]
        t_pos, t_cls, t_id = [], [], []
        for r in tracks.get(fs, []):
            c = TRACK_CLASS_MAP.get(r["class_top"])
            if c is None:
                continue
            if cls_filter and c != cls_filter:
                continue
            p = map_to_base_link((float(r["x"]), float(r["y"]), float(r["z"])), ego[fs])
            if abs(p[0]) > rng or abs(p[1]) > rng:
                continue
            t_pos.append((p[0], p[1])); t_cls.append(c)
            t_id.append(trk_id_map.setdefault(r["track_id"], len(trk_id_map)))
        # similarity, class-aware
        S = np.zeros((len(g_pos), len(t_pos)))
        for i, (gp, gc) in enumerate(zip(g_pos, g_cls)):
            for j, (tp, tc) in enumerate(zip(t_pos, t_cls)):
                if gc == tc:
                    d = math.hypot(gp[0] - tp[0], gp[1] - tp[1])
                    S[i, j] = max(0.0, 1.0 - d / (2.0 * dist))
        gt_ids.append(np.array(g_id, dtype=int))
        trk_ids.append(np.array(t_id, dtype=int))
        sims.append(S)
        n_gt_dets += len(g_id)
        n_trk_dets += len(t_id)

    return {"num_timesteps": len(keyframes), "num_gt_ids": len(gt_id_map),
            "num_tracker_ids": len(trk_id_map), "num_gt_dets": n_gt_dets,
            "num_tracker_dets": n_trk_dets, "gt_ids": gt_ids, "tracker_ids": trk_ids,
            "similarity_scores": sims, "seq": scene}


def summarise(hota, clear, ident):
    out = {}
    for k in HOTA_FIELDS:
        out[k] = float(np.mean(hota[k]))
    for k in CLEAR_FIELDS:
        out[k] = float(clear[k])
    for k in ID_FIELDS:
        out[k] = float(ident[k])
    return out


def evaluate(seqs):
    """seqs: {name: data}. Returns {name: summary} plus 'ALL'."""
    m_h, m_c, m_i = HOTA(), CLEAR({"PRINT_CONFIG": False}), Identity({"PRINT_CONFIG": False})
    res_h, res_c, res_i, out = {}, {}, {}, {}
    for name, data in seqs.items():
        res_h[name] = m_h.eval_sequence(data)
        res_c[name] = m_c.eval_sequence(data)
        res_i[name] = m_i.eval_sequence(data)
        out[name] = summarise(res_h[name], res_c[name], res_i[name])
        out[name]["GT_IDs"] = data["num_gt_ids"]
        out[name]["Trk_IDs"] = data["num_tracker_ids"]
    if len(seqs) > 1:
        out["ALL"] = summarise(m_h.combine_sequences(res_h), m_c.combine_sequences(res_c),
                               m_i.combine_sequences(res_i))
        out["ALL"]["GT_IDs"] = sum(d["num_gt_ids"] for d in seqs.values())
        out["ALL"]["Trk_IDs"] = sum(d["num_tracker_ids"] for d in seqs.values())
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    ap.add_argument("--configs", nargs="+", default=None)
    ap.add_argument("--range", type=float, default=76.8)
    ap.add_argument("--dist", type=float, default=2.0)
    ap.add_argument("--no-per-class", action="store_true")
    ap.add_argument("--eval-root", default=EVAL_ROOT, help="T4_RADA_Evaluation folder")
    ap.add_argument("--gt-root", default=GT_ROOT, help="T4 dataset folder with scene_*/gt_lidar_frame.json")
    ap.add_argument("--gt-name", default=GT_NAME,
                    help="GT file in each scene folder, e.g. gt_lidar_frame_relinked_g3_gap2s.json")
    ap.add_argument("--coast-gates", nargs="+", default=["none"],
                    help='offline publish gates in seconds, or "none" (default: none)')
    a = ap.parse_args()
    gates = [None if g.lower() == "none" else float(g) for g in a.coast_gates]
    globals()["GT_NAME"] = a.gt_name
    gt_tag = a.gt_name.replace("gt_lidar_frame", "").replace(".json", "").strip("_") or "original"
    globals()["EVAL_ROOT"] = os.path.expanduser(a.eval_root)
    globals()["GT_ROOT"] = os.path.expanduser(a.gt_root)

    configs = a.configs or sorted({os.path.basename(p) for p in
                                   glob.glob(f"{EVAL_ROOT}/scene_*/tracking/*")})
    gate_tag = "" if gates == [None] else "_cg"
    out_dir = os.path.join(EVAL_ROOT, "results",
                           f"gt_eval_{gt_tag}{gate_tag}_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir)
    print(f"GT file: {a.gt_name}")
    cols = ["config", "scene", "GT_IDs", "Trk_IDs"] + HOTA_FIELDS + CLEAR_FIELDS + ID_FIELDS
    f_all = open(os.path.join(out_dir, "metrics_overall.csv"), "w", newline="")
    w_all = csv.writer(f_all); w_all.writerow(cols)
    f_cls = open(os.path.join(out_dir, "metrics_per_class.csv"), "w", newline="")
    w_cls = csv.writer(f_cls); w_cls.writerow(["class"] + cols)
    runs_used = {}

    print(f"{'config':18s} {'scene':9s} {'HOTA':>6s} {'DetA':>6s} {'AssA':>6s} {'MOTA':>7s} "
          f"{'IDF1':>6s} {'IDSW':>5s} {'Frag':>5s} {'FP':>6s} {'FN':>6s} {'MT':>4s} {'ML':>4s}")
    for cfg in configs:
        runs = {s: latest_passed_run(s, cfg) for s in a.scenes}
        missing = [s for s, r in runs.items() if r is None]
        if missing:
            print(f"{cfg:12s} skipped: no passed run for {missing}")
            continue
        runs_used[cfg] = runs
        for g in gates:
            label = cfg if g is None else f"{cfg}@cg{g:g}"
            seqs = {s: build_sequence(s, runs[s], a.range, a.dist, coast_gate=g)
                    for s in a.scenes}
            res = evaluate(seqs)
            for name in list(a.scenes) + (["ALL"] if len(a.scenes) > 1 else []):
                r = res[name]
                w_all.writerow([label, name] + [r[c] for c in cols[2:]])
                print(f"{label:18s} {name:9s} {100*r['HOTA']:6.2f} {100*r['DetA']:6.2f} "
                      f"{100*r['AssA']:6.2f} {100*r['MOTA']:7.2f} {100*r['IDF1']:6.2f} "
                      f"{int(r['IDSW']):5d} {int(r['Frag']):5d} {int(r['CLR_FP']):6d} "
                      f"{int(r['CLR_FN']):6d} {int(r['MT']):4d} {int(r['ML']):4d}")
            if not a.no_per_class:
                for c in CLASSES:
                    cseqs = {s: build_sequence(s, runs[s], a.range, a.dist, cls_filter=c,
                                               coast_gate=g)
                             for s in a.scenes}
                    cres = evaluate(cseqs)
                    for name in list(a.scenes) + (["ALL"] if len(a.scenes) > 1 else []):
                        r = cres[name]
                        w_cls.writerow([c, label, name] + [r[k] for k in cols[2:]])
    f_all.close(); f_cls.close()
    with open(os.path.join(out_dir, "eval_protocol.json"), "w") as f:
        json.dump({"gt_file": a.gt_name, "coast_gates": a.coast_gates, "range_m": a.range, "match_distance_m": a.dist,
                   "similarity": "max(0, 1 - d / (2 * match_distance))",
                   "keyframes": "GT annotation timestamps, matched to frames within 1 ms",
                   "classes": CLASSES, "track_class_map": TRACK_CLASS_MAP,
                   "gt_filter": "num_lidar_pts > 0, |x|,|y| <= range (base_link)",
                   "trackeval_commit": "12c8791b303e0a0b50f753af204249e622d0281a",
                   "runs_used": runs_used}, f, indent=2)
    print(f"\nresults written to {out_dir}")


if __name__ == "__main__":
    main()
