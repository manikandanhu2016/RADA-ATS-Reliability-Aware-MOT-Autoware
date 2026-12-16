#!/usr/bin/env python3
# =============================================================================
# File        : check_sbag.py
# Project     : T4_RADA_Evaluation
# Location    : scripts/check_sbag.py
# Author      : Shyam Rithin S
# Created     : 2026-12-14
# -----------------------------------------------------------------------------
# Description :
#   Read-only checks for the paper's own RoboSense bags (S1-S3).
#   Before recording (input bag only):
#     - number of /rslidar_points clouds, header frame_id(s), point fields,
#       points per cloud
#     - header stamps: unique? strictly increasing? frame interval min/median/max,
#       first/last stamp as dates (the RoboSense clock is not synchronised)
#   After recording (with --detbag):
#     - every detection stamp is a cloud stamp, no duplicates
#     - missing clouds (no detection message) are listed by index. Allowed only
#       within the first STARTUP_FRAMES clouds: CenterPoint's first TensorRT
#       inference is slower than one frame interval, and its input keeps only
#       the newest cloud, so a start-up frame can be skipped. Any missing cloud
#       later in the bag fails the check.
#     - /tf_static present (the identity map->base_link->rslidar transforms)
#
# Usage :
#   python3 check_sbag.py --input-bag <S bag dir>
#   python3 check_sbag.py --input-bag <S bag dir> --detbag <detbag dir>
# =============================================================================

import argparse
import statistics
import sys
from datetime import datetime, timezone

import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import PointCloud2
from tf2_msgs.msg import TFMessage
from autoware_perception_msgs.msg import DetectedObjects

CLOUD = "/rslidar_points"
DET = "/perception/object_recognition/detection/objects"
STARTUP_FRAMES = 3


def open_bag(path):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id="sqlite3"),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    return r


def ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def as_date(t):
    return datetime.fromtimestamp(t / 1e9, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-bag", required=True)
    ap.add_argument("--detbag")
    a = ap.parse_args()
    ok = True

    r = open_bag(a.input_bag)
    r.set_filter(rosbag2_py.StorageFilter(topics=[CLOUD]))
    stamps, frames, npts, fields = [], set(), [], None
    while r.has_next():
        _, data, _ = r.read_next()
        m = deserialize_message(data, PointCloud2)
        stamps.append(ns(m.header.stamp))
        frames.add(m.header.frame_id)
        npts.append(m.width * m.height)
        if fields is None:
            fields = [f.name for f in m.fields]
    dts = [(b - a_) / 1e9 for a_, b in zip(stamps, stamps[1:])]
    inc = all(d > 0 for d in dts)
    print(f"=== input bag: {a.input_bag}")
    print(f"  clouds                : {len(stamps)}")
    print(f"  frame_id              : {sorted(frames)}")
    print(f"  fields                : {fields}")
    print(f"  points per cloud      : min {min(npts)}  median {int(statistics.median(npts))}  max {max(npts)}")
    print(f"  unique stamps         : {len(set(stamps))}")
    print(f"  strictly increasing   : {inc}")
    print(f"  frame interval (s)    : min {min(dts):.4f}  median {statistics.median(dts):.4f}  max {max(dts):.4f}")
    print(f"  intervals > 0.2 s     : {sum(d > 0.2 for d in dts)}")
    print(f"  first / last stamp    : {as_date(stamps[0])}  /  {as_date(stamps[-1])}")
    print(f"  span (s)              : {(stamps[-1] - stamps[0]) / 1e9:.3f}")
    if len(set(stamps)) != len(stamps) or not inc:
        print("  FAIL  stamps are not unique and increasing: the lockstep pipeline needs them to be")
        ok = False

    if a.detbag:
        r = open_bag(a.detbag)
        dstamps, n_static, n_tf, n_obj = [], 0, 0, 0
        while r.has_next():
            topic, data, _ = r.read_next()
            if topic == DET:
                m = deserialize_message(data, DetectedObjects)
                dstamps.append(ns(m.header.stamp))
                n_obj += len(m.objects)
            elif topic == "/tf_static":
                n_static += len(deserialize_message(data, TFMessage).transforms)
            elif topic == "/tf":
                n_tf += 1
        print(f"=== detection bag: {a.detbag}")
        dset, cset = set(dstamps), set(stamps)
        missing = [i for i, s in enumerate(stamps) if s not in dset]
        late = [i for i in missing if i >= STARTUP_FRAMES]
        print(f"  info  clouds {len(stamps)}, detection frames {len(dstamps)}, "
              f"missing cloud indices {missing}")
        checks = [
            ("no duplicate detection stamps", len(set(dstamps)), len(dstamps)),
            ("every detection stamp is a cloud stamp", len(dset - cset), 0),
            (f"missing clouds after the first {STARTUP_FRAMES} (start-up)", len(late), 0),
            ("static transforms recorded (map->base_link, base_link->rslidar)", n_static, 2),
        ]
        for name, val, want in checks:
            good = val == want
            ok &= good
            print(f"  {'PASS' if good else 'FAIL'}  {name}: {val} (expected {want})")
        print(f"  info  /tf messages: {n_tf} (expected 0: transforms are static)")
        print(f"  info  total detections: {n_obj}")
    print("RESULT:", "OK" if ok else "PROBLEM")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
