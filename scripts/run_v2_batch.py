#!/usr/bin/env python3
# =============================================================================
# File        : run_v2_batch.py
# Project     : T4_RADA_Evaluation
# Location    : scripts/run_v2_batch.py
# Author      : Shyam Rithin S
# Created     : 2026-12-14
# -----------------------------------------------------------------------------
# Description :
#   Re-runs the tracker configurations on all three T4 scenes with the v2
#   build (publish-gate logging), in the foreground, one run after another.
#   For every configuration that already has a v1 run, the new run is compared
#   with it (compare_runs.py): with the gate off, the v2 build must reproduce
#   the v1 output exactly. New configurations (rada_rel_ats) have no v1 run.
#
#   Order: the configurations needed for the main comparison come first, so a
#   partial batch is already useful.
#
#   Output : ~/T4_RADA_Evaluation/logs/v2_batch_<timestamp>.txt (summary)
#
# Usage :
#   python3 run_v2_batch.py                      # all configs, all scenes
#   python3 run_v2_batch.py --configs baseline ats --scenes scene_6
# =============================================================================

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from datetime import datetime

EVAL_ROOT = os.environ.get("RADA_EVAL_ROOT", os.path.expanduser("~/T4_RADA_Evaluation"))
HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["baseline", "rada_rel", "ats", "rada_rel_ats", "rada_ats", "fixed_1.5",
         "fixed_2.0", "fixed_3.0", "rada", "fixed_2.5", "rada_exist"]
SCENES = ["scene_6", "scene_10", "scene_7"]


def passed_runs(scene, cfg):
    out = []
    for m in sorted(glob.glob(f"{EVAL_ROOT}/{scene}/tracking/{cfg}/run_*/run_meta.json")):
        if json.load(open(m)).get("gate_passed"):
            out.append(os.path.dirname(m))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=ORDER)
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    a = ap.parse_args()

    os.makedirs(f"{EVAL_ROOT}/logs", exist_ok=True)
    log_path = f"{EVAL_ROOT}/logs/v2_batch_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".txt"
    jobs = [(c, s) for c in a.configs for s in a.scenes]
    # v1 references are fixed BEFORE anything runs
    ref = {(c, s): (passed_runs(s, c) or [None])[-1] for c, s in jobs}
    summary = []
    t_start = time.time()
    for i, (cfg, scene) in enumerate(jobs, 1):
        print(f"\n######## [{i}/{len(jobs)}] {cfg} on {scene} ########", flush=True)
        t0 = time.time()
        rc = subprocess.call([sys.executable, os.path.join(HERE, "run_tracker_config.py"),
                              "--scene", scene, "--config", cfg])
        new = passed_runs(scene, cfg)
        new_run = new[-1] if new and new[-1] != ref[(cfg, scene)] else None
        gate = "PASSED" if (rc == 0 and new_run) else "FAILED"
        repro = "no v1 run"
        if gate == "PASSED" and ref[(cfg, scene)]:
            rc2 = subprocess.call([sys.executable, os.path.join(HERE, "compare_runs.py"),
                                   ref[(cfg, scene)], new_run])
            repro = "IDENTICAL to v1" if rc2 == 0 else "DIFFERS from v1"
        if gate == "PASSED" and not os.path.exists(
                os.path.join(new_run, "tracker_logs", "published_log.csv")):
            gate, repro = "FAILED", "no published_log.csv: v1 build still active?"
        dt = time.time() - t0
        line = f"{cfg:13s} {scene:9s} gate {gate:6s} | {repro:16s} | {dt:6.0f} s"
        summary.append(line)
        elapsed = time.time() - t_start
        left = elapsed / i * (len(jobs) - i)
        print(f"[batch] {line} | about {left / 60:.0f} min left", flush=True)
        with open(log_path, "w") as f:
            f.write("\n".join(summary) + "\n")

    print("\n================ V2 BATCH SUMMARY ================")
    print("\n".join(summary))
    n_fail = sum("FAILED" in l for l in summary)
    n_diff = sum("DIFFERS" in l for l in summary)
    print(f"runs: {len(summary)} | gate failures: {n_fail} | differ from v1: {n_diff}")
    print(f"summary saved: {log_path}")
    print("==================================================")
    sys.exit(0 if n_fail == 0 and n_diff == 0 else 1)


if __name__ == "__main__":
    main()
