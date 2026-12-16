#!/usr/bin/env python3
# =============================================================================
# File        : export_debug_timing.py
# Project     : T4_RADA_Evaluation
# Location    : scripts/export_debug_timing.py
# Author      : Shyam Rithin S
# Created     : 2026-12-14
# -----------------------------------------------------------------------------
# Description :
#   Converts a bag of CenterPoint debug timing topics (recorded with
#   ros2 bag record -e ...) into one CSV: topic, receive time, value.
#   Works for any message with a numeric 'data' field (Float64Stamped and
#   similar), so the exact topic names do not need to be known in advance.
#   Prints per-topic count, mean, median, p95 and max.
#
# Usage :
#   python3 export_debug_timing.py <bag dir> <out.csv>
# =============================================================================

import csv
import statistics
import sys

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: export_debug_timing.py <bag dir> <out.csv>")
    bag, out = sys.argv[1], sys.argv[2]
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="sqlite3"),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    print("topics in bag:")
    for k, v in sorted(types.items()):
        print(f"  {k}  [{v}]")
    vals = {}
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["topic", "recv_ns", "value"])
        while r.has_next():
            topic, data, t = r.read_next()
            try:
                m = deserialize_message(data, get_message(types[topic]))
                v = float(m.data)
            except Exception:
                continue
            w.writerow([topic, t, v])
            vals.setdefault(topic, []).append(v)
    print(f"\nwritten {out}")
    print(f"{'topic':70s} {'n':>6s} {'mean':>8s} {'median':>8s} {'p95':>8s} {'max':>8s}")
    for k, v in sorted(vals.items()):
        s = sorted(v)
        p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
        print(f"{k:70s} {len(v):6d} {statistics.mean(v):8.2f} {statistics.median(v):8.2f} "
              f"{p95:8.2f} {max(v):8.2f}")


if __name__ == "__main__":
    main()
