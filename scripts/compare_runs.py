#!/usr/bin/env python3
# =============================================================================
# File        : compare_runs.py
# Project     : T4_RADA_Evaluation
# Location    : scripts/compare_runs.py
# Author      : Shyam Rithin S
# Created     : 2026-12-14
# -----------------------------------------------------------------------------
# Description :
#   Determinism check: compares two tracker runs of the same configuration on
#   the same detection bag. Track UUIDs are random on every run, so tracks are
#   renamed by order of first appearance before comparing. Every other value
#   (positions, velocities, sizes, classes, timestamps, per-frame association
#   counts, deletions) must match exactly.
#
# Usage :
#   python3 compare_runs.py <run_dir_A> <run_dir_B>
# =============================================================================

import csv
import os
import sys


def load_tracks(run_dir):
    with open(os.path.join(run_dir, "tracks.csv")) as f:
        rows = list(csv.reader(f))
    header, rows = rows[0], rows[1:]
    tid_col = header.index("track_id")
    rename, out = {}, []
    for r in rows:
        tid = r[tid_col]
        if tid not in rename:
            rename[tid] = f"T{len(rename):06d}"
        r = list(r)
        r[tid_col] = rename[tid]
        out.append(r)
    return header, out, rename


def load_deletions(run_dir, rename):
    with open(os.path.join(run_dir, "tracker_logs", "deletions.csv")) as f:
        rows = list(csv.reader(f))
    out = []
    for r in rows[1:]:
        r = list(r)
        # unconfirmed tracks never appear in tracks.csv; mark them as such
        r[0] = rename.get(r[0], "unpublished")
        out.append(r)
    return sorted(out)


def read_lines(path):
    with open(path) as f:
        return f.read().splitlines()


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: compare_runs.py <run_dir_A> <run_dir_B>")
    a, b = sys.argv[1], sys.argv[2]
    ok = True

    pa = read_lines(os.path.join(a, "tracker_logs", "processed_frames.csv"))
    pb = read_lines(os.path.join(b, "tracker_logs", "processed_frames.csv"))
    same = pa == pb
    ok &= same
    print(f"{'PASS' if same else 'FAIL'}  processed_frames.csv identical ({len(pa) - 1} frames)")

    ha, ta, ra = load_tracks(a)
    hb, tb, rb = load_tracks(b)
    same_len = len(ta) == len(tb)
    n_diff = sum(1 for x, y in zip(ta, tb) if x != y)
    same = same_len and n_diff == 0 and ha == hb
    ok &= same
    print(f"{'PASS' if same else 'FAIL'}  tracks.csv identical after renaming ids "
          f"(rows {len(ta)} vs {len(tb)}, differing rows {n_diff}, tracks {len(ra)} vs {len(rb)})")

    da, db = load_deletions(a, ra), load_deletions(b, rb)
    same = da == db
    ok &= same
    print(f"{'PASS' if same else 'FAIL'}  deletions identical ({len(da)} vs {len(db)})")

    ea = read_lines(os.path.join(a, "ego_pose.csv"))
    eb = read_lines(os.path.join(b, "ego_pose.csv"))
    same = ea == eb
    ok &= same
    print(f"{'PASS' if same else 'FAIL'}  ego_pose.csv identical")

    print("RESULT:", "DETERMINISTIC" if ok else "NOT DETERMINISTIC")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
