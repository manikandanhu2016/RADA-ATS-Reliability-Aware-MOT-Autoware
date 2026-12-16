#!/usr/bin/env python3
# =============================================================================
# File        : run_tracker_config.py
# Project     : T4_RADA_Evaluation
# Location    : scripts/run_tracker_config.py
# Author      : Shyam Rithin S
# Created     : 2026-12-14
# -----------------------------------------------------------------------------
# Description :
#   Runs ONE tracker configuration on ONE scene's frozen detection bag and
#   checks the result. Steps:
#     1. finds the scene's official detection bag (exactly one detbag_<scene>_*)
#     2. writes a parameter file for the chosen configuration
#     3. starts the T4-RADA evaluation build of autoware_multi_object_tracker
#        (direct input mode, sim time, logs into the run folder)
#     4. feeds every detection frame in lockstep (t4_feed_and_record.py)
#     5. stops the tracker and runs the verification gate:
#          - every detection frame processed exactly once, status ok
#          - one tracker output per detection frame, no timeouts
#          - processed stamps identical to the bag's detection stamps
#     6. writes run_meta.json (configuration, counts, gate result)
#
#   Configurations (named presets; --custom for anything else):
#     baseline      Autoware default: distance-only association, fixed 1.0 s
#     rada          RADA 0.60/0.20/0.20, fixed 1.0 s
#     ats           distance-only association, linear ATS 1 s + 2 s * R
#     rada_ats      RADA 0.60/0.20/0.20 + linear ATS (published RADA-ATS)
#     fixed_1.5 ... fixed_3.0   distance-only, fixed survival (control sweep)
#     rada_rel      RADA without existence term (0.60/0.20/0.00), fixed 1.0 s
#     rada_exist    RADA without reliability term (0.60/0.00/0.20), fixed 1.0 s
#     rada_rel_ats  RADA without existence term + linear ATS (candidate RADA-ATS+)
#
#   --publish-gate T  (v2) publish a confident track only if it was measured within
#                     the last T seconds; tracker state is unchanged. The run folder
#                     name gets the suffix _pgT. Default: no gate (Autoware behaviour).
#   Every run (v2 build) also writes tracker_logs/published_log.csv, so any gate can
#   be applied offline by t4_gt_eval.py --coast-gates without re-running.
#
# Usage :
#   python3 run_tracker_config.py --scene scene_10 --config baseline
#   python3 run_tracker_config.py --scene scene_10 --config custom \
#       --w 0.7 0.15 0.15 --ats linear --t-min 1.0 --t-max 3.0 --name w070
# =============================================================================

import argparse
import csv
import glob
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime

import rclpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t4_feed_and_record import OUT_TOPIC, run_feed  # noqa: E402

EVAL_ROOT = os.environ.get("RADA_EVAL_ROOT", os.path.expanduser("~/T4_RADA_Evaluation"))
PKG = "autoware_multi_object_tracker"

PRESETS = {
    # name:        (w_dist, w_rel, w_exist, ats_mode, t_min, t_max, fixed_time)
    "baseline":    (1.00, 0.00, 0.00, "fixed", 1.0, 3.0, 1.0),
    "rada":        (0.60, 0.20, 0.20, "fixed", 1.0, 3.0, 1.0),
    "ats":         (1.00, 0.00, 0.00, "linear", 1.0, 3.0, 1.0),
    "rada_ats":    (0.60, 0.20, 0.20, "linear", 1.0, 3.0, 1.0),
    "fixed_1.5":   (1.00, 0.00, 0.00, "fixed", 1.0, 3.0, 1.5),
    "fixed_2.0":   (1.00, 0.00, 0.00, "fixed", 1.0, 3.0, 2.0),
    "fixed_2.5":   (1.00, 0.00, 0.00, "fixed", 1.0, 3.0, 2.5),
    "fixed_3.0":   (1.00, 0.00, 0.00, "fixed", 1.0, 3.0, 3.0),
    "rada_rel":    (0.60, 0.20, 0.00, "fixed", 1.0, 3.0, 1.0),
    "rada_exist":  (0.60, 0.00, 0.20, "fixed", 1.0, 3.0, 1.0),
    "rada_rel_ats": (0.60, 0.20, 0.00, "linear", 1.0, 3.0, 1.0),
}


def find_one(pattern, what):
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        sys.exit(f"ERROR: expected exactly one {what} for pattern {pattern}, found {hits}")
    return hits[0]


def write_params(path, cfg, log_dir, publish_gate):
    w_dist, w_rel, w_exist, mode, t_min, t_max, fixed = cfg
    with open(path, "w") as f:
        f.write("/**:\n  ros__parameters:\n")
        f.write("    use_sim_time: true\n")
        f.write('    selected_input_channels: ["detected_objects"]\n')
        f.write("    eval.direct_input: true\n")
        f.write(f'    eval.log_dir: "{log_dir}"\n')
        f.write(f"    rada.w_dist: {float(w_dist):.6f}\n")
        f.write(f"    rada.w_rel: {float(w_rel):.6f}\n")
        f.write(f"    rada.w_exist: {float(w_exist):.6f}\n")
        f.write(f'    ats.mode: "{mode}"\n')
        f.write(f"    ats.t_min: {float(t_min):.6f}\n")
        f.write(f"    ats.t_max: {float(t_max):.6f}\n")
        f.write(f"    ats.fixed_time: {float(fixed):.6f}\n")
        f.write(f"    eval.publish_max_coast: {float(publish_gate):.6f}\n")


def gate(run_dir, stats):
    """Verification gate. Returns (passed, list of messages)."""
    msgs, ok = [], True
    det = stats["detection_stamps"]
    with open(os.path.join(run_dir, "tracker_logs", "processed_frames.csv")) as f:
        rows = list(csv.DictReader(f))
    proc = [int(r["stamp_ns"]) for r in rows]
    n_bad = sum(1 for r in rows if r["status"] != "ok")
    checks = [
        ("detection frames in bag", len(det), None),
        ("frames processed by tracker", len(proc), len(det)),
        ("unique processed stamps", len(set(proc)), len(det)),
        ("processed stamps == bag stamps", int(sorted(proc) == sorted(det)), 1),
        ("processed in time order", int(proc == sorted(proc)), 1),
        ("frames with status != ok", n_bad, 0),
        ("tracker outputs received", stats["n_outputs"], len(det)),
        ("feeder timeouts", stats["n_timeouts"], 0),
    ]
    for name, val, want in checks:
        good = want is None or val == want
        ok &= good
        msgs.append(f"  {'PASS' if good else 'FAIL'}  {name}: {val}"
                    + ("" if want is None else f" (expected {want})"))
    return ok, msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=["scene_6", "scene_7", "scene_10", "S1", "S2", "S3"])
    ap.add_argument("--config", required=True, choices=list(PRESETS) + ["custom"])
    ap.add_argument("--name", help="run name for --config custom")
    ap.add_argument("--w", nargs=3, type=float, metavar=("W_DIST", "W_REL", "W_EXIST"))
    ap.add_argument("--ats", choices=["linear", "fixed"])
    ap.add_argument("--t-min", type=float, default=1.0)
    ap.add_argument("--t-max", type=float, default=3.0)
    ap.add_argument("--fixed-time", type=float, default=1.0)
    ap.add_argument("--bag", help="override detection bag folder")
    ap.add_argument("--publish-gate", type=float, default=-1.0,
                    help="publish only tracks measured within this many seconds (-1: off)")
    a = ap.parse_args()

    if a.config == "custom":
        if not (a.name and a.w and a.ats):
            sys.exit("ERROR: --config custom needs --name, --w and --ats")
        cfg, cfg_name = (*a.w, a.ats, a.t_min, a.t_max, a.fixed_time), a.name
    else:
        cfg, cfg_name = PRESETS[a.config], a.config
    if a.publish_gate >= 0:
        cfg_name = f"{cfg_name}_pg{a.publish_gate:g}"

    bag = a.bag or find_one(
        f"{EVAL_ROOT}/{a.scene}/detections/detbag_{a.scene}_*", "detection bag")
    run_dir = os.path.join(EVAL_ROOT, a.scene, "tracking", cfg_name,
                           "run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir)
    log_dir = os.path.join(run_dir, "tracker_logs")
    params = os.path.join(run_dir, "eval_params.yaml")
    write_params(params, cfg, log_dir, a.publish_gate)

    share = subprocess.check_output(["ros2", "pkg", "prefix", PKG], text=True).strip()
    share = os.path.join(share, "share", PKG, "config")
    print(f"[runner] scene {a.scene} | config {cfg_name} | params {cfg} "
          f"| publish gate {a.publish_gate if a.publish_gate >= 0 else 'off'}")
    print(f"[runner] tracker package from: {share}")
    print(f"[runner] detection bag: {bag}")
    print(f"[runner] run folder: {run_dir}")
    mot_ws = os.path.realpath(os.environ.get("RADA_MOT_WS", os.path.join(EVAL_ROOT, "mot_ws")))
    if not os.path.realpath(share).startswith(mot_ws):
        sys.exit("ERROR: the evaluation build is not the active tracker package. "
                 f"Source {mot_ws}/install/setup.bash (or set RADA_MOT_WS to your workspace)")

    cmd = ["ros2", "run", PKG, "multi_object_tracker_node", "--ros-args",
           "--params-file", os.path.join(share, "multi_object_tracker_node.param.yaml"),
           "--params-file", os.path.join(share, "data_association_matrix.param.yaml"),
           "--params-file", os.path.join(share, "input_channels.param.yaml"),
           "--params-file", params,
           "-r", f"output:={OUT_TOPIC}"]
    tracker_log = open(os.path.join(run_dir, "tracker_stdout.log"), "w")
    proc = subprocess.Popen(cmd, stdout=tracker_log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    print(f"[runner] tracker started (pid {proc.pid})")

    rclpy.init()
    t0 = time.time()
    stats = None
    try:
        stats = run_feed(bag, run_dir)
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        try:
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=15)
        except Exception:
            os.killpg(proc.pid, signal.SIGKILL)
        tracker_log.close()
    if proc.returncode not in (0, -2, 130, None):
        print(f"[runner] note: tracker exit code {proc.returncode} (see tracker_stdout.log)")

    passed, msgs = gate(run_dir, stats)
    meta = {
        "scene": a.scene, "config": cfg_name,
        "w_dist": cfg[0], "w_rel": cfg[1], "w_exist": cfg[2],
        "ats_mode": cfg[3], "t_min": cfg[4], "t_max": cfg[5], "fixed_time": cfg[6],
        "publish_gate": a.publish_gate,
        "detection_bag": bag, "tracker_package": share,
        "n_detection_frames": stats["n_detection_frames"], "n_outputs": stats["n_outputs"],
        "n_timeouts": stats["n_timeouts"], "n_tracks_total": stats["n_tracks_total"],
        "wall_time_s": round(time.time() - t0, 1), "gate_passed": passed,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(run_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n========== VERIFICATION GATE ==========")
    print("\n".join(msgs))
    print(f"  tracks published (unique ids): {stats['n_tracks_total']}")
    print(f"  RESULT: {'PASSED' if passed else 'FAILED'}")
    print(f"  run folder: {run_dir}")
    print("=======================================")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
