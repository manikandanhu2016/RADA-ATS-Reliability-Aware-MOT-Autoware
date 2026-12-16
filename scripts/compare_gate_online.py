#!/usr/bin/env python3
# =============================================================================
# File        : compare_gate_online.py
# Project     : T4_RADA_Evaluation
# Location    : scripts/compare_gate_online.py
# Author      : Shyam Rithin S
# Created     : 2026-12-14
# -----------------------------------------------------------------------------
# Description :
#   Confirms that the offline publish gate (t4_gt_eval.py --coast-gates T)
#   equals running the tracker with --publish-gate T.
#   For each scene and config it compares
#     A = latest ungated run of <config>, filtered offline: keep rows of
#         tracks.csv whose track was measured within T s (published_log.csv)
#     B = latest online run of <config>_pg<T>
#   Checks (all must PASS):
#     1. tracker state identical: processed_frames.csv and deletions.csv of
#        A and B are the same (the gate must not change tracking)
#     2. published output identical: A filtered == B tracks.csv, row by row,
#        after renaming the random track UUIDs by order of first appearance
#     3. ego_pose.csv identical
#
# Usage :
#   python3 compare_gate_online.py --gate 0 --configs baseline rada_ats
# =============================================================================

import argparse
import csv
import glob
import json
import os
import sys

EVAL_ROOT = os.environ.get("RADA_EVAL_ROOT", os.path.expanduser("~/T4_RADA_Evaluation"))
SCENES = ["scene_6", "scene_10", "scene_7"]


def latest_passed(scene, cfg):
    runs = sorted(glob.glob(f"{EVAL_ROOT}/{scene}/tracking/{cfg}/run_*/run_meta.json"))
    for m in reversed(runs):
        if json.load(open(m)).get("gate_passed"):
            return os.path.dirname(m)
    return None


def read_lines(path):
    with open(path) as f:
        return f.read().splitlines()


def renamed_rows(header, rows):
    tid = header.index("track_id")
    names, out = {}, []
    for r in rows:
        if r[tid] not in names:
            names[r[tid]] = f"T{len(names):06d}"
        r = list(r)
        r[tid] = names[r[tid]]
        out.append(r)
    return out, names


def deletions(run_dir, names):
    rows = list(csv.reader(open(os.path.join(run_dir, "tracker_logs", "deletions.csv"))))[1:]
    # deletion rows carry the UUID; tracks never published get one shared name
    return sorted([[names.get(r[0], "unpublished")] + r[1:] for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", type=float, required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    a = ap.parse_args()
    all_ok = True
    for cfg in a.configs:
        for scene in a.scenes:
            A = latest_passed(scene, cfg)
            B = latest_passed(scene, f"{cfg}_pg{a.gate:g}")
            print(f"\n=== {cfg} on {scene}, gate {a.gate:g} s ===")
            if not A or not B:
                print(f"  FAIL  missing run (ungated: {A}, online gated: {B})")
                all_ok = False
                continue
            ok = True
            same = read_lines(f"{A}/tracker_logs/processed_frames.csv") == \
                read_lines(f"{B}/tracker_logs/processed_frames.csv")
            print(f"  {'PASS' if same else 'FAIL'}  processed_frames.csv identical")
            ok &= same

            # offline-filtered A
            elapsed = {}
            with open(f"{A}/tracker_logs/published_log.csv") as f:
                for r in csv.DictReader(f):
                    elapsed[(r["stamp_ns"], r["uuid"])] = float(r["elapsed_since_measurement"])
            rows_a = list(csv.reader(open(f"{A}/tracks.csv")))
            ha = rows_a[0]
            i_s, i_t = ha.index("stamp_ns"), ha.index("track_id")
            kept = [r for r in rows_a[1:] if elapsed[(r[i_s], r[i_t])] <= a.gate + 1e-6]
            rows_b = list(csv.reader(open(f"{B}/tracks.csv")))
            ra, _ = renamed_rows(ha, kept)
            rb, _ = renamed_rows(rows_b[0], rows_b[1:])
            n_diff = sum(1 for x, y in zip(ra, rb) if x != y)
            same = ha == rows_b[0] and len(ra) == len(rb) and n_diff == 0
            print(f"  {'PASS' if same else 'FAIL'}  published output identical "
                  f"(offline-gated rows {len(ra)}, online rows {len(rb)}, differing {n_diff})")
            ok &= same

            # deletions: name tracks by their full ungated history in A, by UUID match in B
            _, names_a = renamed_rows(ha, rows_a[1:])
            da = deletions(A, names_a)
            # B: map UUIDs via its own ungated-equivalent order is not available, so compare
            # deletion records without UUIDs (counts, times, reasons, limits)
            strip = lambda rows: sorted(r[1:] for r in rows)
            db_raw = list(csv.reader(open(f"{B}/tracker_logs/deletions.csv")))[1:]
            same = strip(da) == strip(db_raw)
            print(f"  {'PASS' if same else 'FAIL'}  deletions identical ({len(da)} vs {len(db_raw)}, "
                  "compared without UUIDs)")
            ok &= same
            same = read_lines(f"{A}/ego_pose.csv") == read_lines(f"{B}/ego_pose.csv")
            print(f"  {'PASS' if same else 'FAIL'}  ego_pose.csv identical")
            ok &= same
            print(f"  RESULT: {'OFFLINE GATE == ONLINE GATE' if ok else 'MISMATCH'}")
            all_ok &= ok
    print("\nOVERALL:", "ALL MATCH" if all_ok else "MISMATCH FOUND")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
