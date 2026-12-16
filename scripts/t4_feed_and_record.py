#!/usr/bin/env python3
# =============================================================================
# File        : t4_feed_and_record.py
# Project     : T4_RADA_Evaluation
# Location    : scripts/t4_feed_and_record.py
# Author      : Shyam Rithin S
# Created     : 2026-12-14
# -----------------------------------------------------------------------------
# Description :
#   Lockstep feeder + recorder for the Autoware multi-object tracker
#   (T4-RADA evaluation build, eval.direct_input = true).
#
#   For every detection frame in a recorded detection bag, in time order:
#     1. publish /clock = the frame's header stamp
#     2. publish all /tf messages up to stamp + TF_LOOKAHEAD_S
#     3. publish the DetectedObjects frame
#     4. wait for the tracker's TrackedObjects output with the same stamp
#   Only then is the next frame sent. Every frame is therefore processed exactly
#   once, in order, independent of playback speed or machine load.
#
#   Outputs (in --out):
#     tracks.csv         one row per published track per frame. The first 16
#                        columns are identical to the paper's logger
#                        (tracked_objects_logger_baseline.py); extra columns
#                        follow: stamp_ns, class_top, existence probability
#                        unchanged.
#     track_summary.csv  identical definition to the paper's logger:
#                        lifetime = last_seen - first_seen of each track_id
#     ego_pose.csv       map -> base_link pose at each detection stamp (from
#                        the bag's TF), used to move tracks into base_link
#     feeder_log.csv     per frame: stamp, detections, tracks out, wait, status
#
#   Can be run on its own (tracker already running) or imported by
#   run_tracker_config.py.
# =============================================================================

import argparse
import csv
import math
import os
import sys
import time

import rclpy
import rosbag2_py
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rclpy.time import Time

from autoware_perception_msgs.msg import DetectedObjects, TrackedObjects
from rosgraph_msgs.msg import Clock
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer

DET_TOPIC = "/perception/object_recognition/detection/objects"
OUT_TOPIC = "/t4eval/tracked_objects"
TF_LOOKAHEAD_S = 0.5      # TF is sent this far ahead so lookups can interpolate
SETTLE_AFTER_TF_S = 0.01  # small pause so TF arrives before the detection
LABEL_MAP = {0: "UNKNOWN", 1: "CAR", 2: "TRUCK", 3: "BUS", 4: "TRAILER",
             5: "MOTORCYCLE", 6: "BICYCLE", 7: "PEDESTRIAN"}

PAPER_COLUMNS = ["frame_index", "timestamp", "track_id", "class", "existence_probability",
                 "is_stationary", "x", "y", "z", "vx", "vy", "speed", "yaw",
                 "length", "width", "height"]
EXTRA_COLUMNS = ["stamp_ns", "class_top"]


def stamp_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def read_detection_bag(bag_dir):
    """Return (detections sorted by stamp, tf messages sorted, static tf messages)."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag_dir, storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    dets, tfs, statics = [], [], []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == DET_TOPIC:
            m = deserialize_message(data, DetectedObjects)
            dets.append((stamp_ns(m.header.stamp), m))
        elif topic == "/tf":
            m = deserialize_message(data, TFMessage)
            if m.transforms:
                tfs.append((max(stamp_ns(t.header.stamp) for t in m.transforms), m))
        elif topic == "/tf_static":
            statics.append(deserialize_message(data, TFMessage))
    dets.sort(key=lambda x: x[0])
    tfs.sort(key=lambda x: x[0])
    return dets, tfs, statics


def build_offline_tf(tfs, statics):
    buf = Buffer(cache_time=Duration(seconds=3600))
    for m in statics:
        for t in m.transforms:
            buf.set_transform_static(t, "bag")
    for _, m in tfs:
        for t in m.transforms:
            buf.set_transform(t, "bag")
    return buf


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class FeederNode(Node):

    def __init__(self):
        super().__init__("t4_lockstep_feeder")
        rel = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST,
                         depth=100, durability=DurabilityPolicy.VOLATILE)
        tf_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                            history=HistoryPolicy.KEEP_LAST, depth=1000,
                            durability=DurabilityPolicy.VOLATILE)
        static_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                                history=HistoryPolicy.KEEP_LAST, depth=10,
                                durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_tf = self.create_publisher(TFMessage, "/tf", tf_qos)
        self.pub_static = self.create_publisher(TFMessage, "/tf_static", static_qos)
        self.pub_det = self.create_publisher(DetectedObjects, DET_TOPIC, rel)
        self.sub_out = self.create_subscription(TrackedObjects, OUT_TOPIC, self.on_output, rel)
        self.outputs = {}  # stamp_ns -> TrackedObjects

    def on_output(self, msg):
        self.outputs[stamp_ns(msg.header.stamp)] = msg

    def publish_clock(self, ns):
        c = Clock()
        c.clock.sec = ns // 1_000_000_000
        c.clock.nanosec = ns % 1_000_000_000
        self.pub_clock.publish(c)


def run_feed(bag_dir, out_dir, timeout_s=10.0, connect_timeout_s=60.0, log=print):
    """Feed one detection bag through the running tracker. Returns a stats dict."""
    os.makedirs(out_dir, exist_ok=True)
    log(f"[feeder] reading {bag_dir}")
    dets, tfs, statics = read_detection_bag(bag_dir)
    stamps = [s for s, _ in dets]
    if len(stamps) != len(set(stamps)):
        raise RuntimeError("detection bag has duplicate stamps")
    log(f"[feeder] {len(dets)} detection frames, {len(tfs)} tf, {len(statics)} tf_static")
    offline_tf = build_offline_tf(tfs, statics)

    node = FeederNode()
    # wait for the tracker to be connected in both directions
    t0 = time.time()
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
        if node.count_subscribers(DET_TOPIC) >= 1 and node.count_publishers(OUT_TOPIC) >= 1:
            break
        if time.time() - t0 > connect_timeout_s:
            node.destroy_node()
            raise RuntimeError("tracker not connected (no subscriber/publisher found)")
    t_settle = time.time()
    while time.time() - t_settle < 2.0:  # let reliable endpoints finish matching
        rclpy.spin_once(node, timeout_sec=0.05)
    log("[feeder] tracker connected")

    if dets:
        node.publish_clock(dets[0][0])
    for m in statics:
        node.pub_static.publish(m)
    t_settle = time.time()
    while time.time() - t_settle < 0.5:
        rclpy.spin_once(node, timeout_sec=0.05)

    f_tracks = open(os.path.join(out_dir, "tracks.csv"), "w", newline="")
    w_tracks = csv.writer(f_tracks)
    w_tracks.writerow(PAPER_COLUMNS + EXTRA_COLUMNS)
    f_ego = open(os.path.join(out_dir, "ego_pose.csv"), "w", newline="")
    w_ego = csv.writer(f_ego)
    w_ego.writerow(["stamp_ns", "x", "y", "z", "yaw", "qw", "qx", "qy", "qz", "ok"])
    f_log = open(os.path.join(out_dir, "feeder_log.csv"), "w", newline="")
    w_log = csv.writer(f_log)
    w_log.writerow(["frame", "stamp_ns", "n_detections", "n_tracks_out", "wait_ms", "status"])

    first_seen, last_seen = {}, {}
    tf_idx, n_timeout, n_out = 0, 0, 0
    lookahead_ns = int(TF_LOOKAHEAD_S * 1e9)
    t_start = time.time()

    for k, (ns, det) in enumerate(dets, start=1):
        node.publish_clock(ns)
        while tf_idx < len(tfs) and tfs[tf_idx][0] <= ns + lookahead_ns:
            node.pub_tf.publish(tfs[tf_idx][1])
            tf_idx += 1
        t_pause = time.time()
        while time.time() - t_pause < SETTLE_AFTER_TF_S:
            rclpy.spin_once(node, timeout_sec=0.002)

        node.pub_det.publish(det)
        t_wait = time.time()
        while ns not in node.outputs:
            rclpy.spin_once(node, timeout_sec=0.01)
            if time.time() - t_wait > timeout_s:
                break
        wait_ms = (time.time() - t_wait) * 1000.0

        # ego pose at this stamp (offline, from the bag's TF)
        try:
            tr = offline_tf.lookup_transform("map", "base_link", Time(nanoseconds=ns))
            q = tr.transform.rotation
            p = tr.transform.translation
            w_ego.writerow([ns, p.x, p.y, p.z, yaw_of(q), q.w, q.x, q.y, q.z, 1])
        except Exception:
            w_ego.writerow([ns, "", "", "", "", "", "", "", "", 0])

        out = node.outputs.pop(ns, None)
        if out is None:
            n_timeout += 1
            w_log.writerow([k, ns, len(det.objects), "", f"{wait_ms:.1f}", "timeout"])
            log(f"[feeder] WARNING frame {k} stamp {ns}: no tracker output")
            continue

        n_out += 1
        ts = out.header.stamp.sec + out.header.stamp.nanosec * 1e-9  # paper's formula
        for obj in out.objects:
            tid = "".join(format(x, "02x") for x in obj.object_id.uuid)
            if tid not in first_seen:
                first_seen[tid] = ts
            last_seen[tid] = ts
            cls_first = LABEL_MAP.get(obj.classification[0].label, "UNKNOWN") \
                if obj.classification else "UNKNOWN"
            cls_top = LABEL_MAP.get(max(obj.classification, key=lambda c: c.probability).label,
                                    "UNKNOWN") if obj.classification else "UNKNOWN"
            kin = obj.kinematics
            pos = kin.pose_with_covariance.pose.position
            vx = kin.twist_with_covariance.twist.linear.x
            vy = kin.twist_with_covariance.twist.linear.y
            w_tracks.writerow([
                k, ts, tid, cls_first, obj.existence_probability, kin.is_stationary,
                pos.x, pos.y, pos.z, vx, vy, math.sqrt(vx * vx + vy * vy),
                yaw_of(kin.pose_with_covariance.pose.orientation),
                obj.shape.dimensions.x, obj.shape.dimensions.y, obj.shape.dimensions.z,
                ns, cls_top])
        w_log.writerow([k, ns, len(det.objects), len(out.objects), f"{wait_ms:.1f}", "ok"])
        if k % 100 == 0 or k == len(dets):
            el = time.time() - t_start
            log(f"[feeder] frame {k}/{len(dets)}  tracks {len(out.objects):3d}  "
                f"elapsed {el:6.1f} s  timeouts {n_timeout}")

    f_tracks.close()
    f_ego.close()
    f_log.close()
    with open(os.path.join(out_dir, "track_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "first_seen", "last_seen", "lifetime_seconds"])
        for tid in first_seen:
            w.writerow([tid, first_seen[tid], last_seen[tid], last_seen[tid] - first_seen[tid]])
    node.destroy_node()
    return {"n_detection_frames": len(dets), "n_outputs": n_out, "n_timeouts": n_timeout,
            "n_tracks_total": len(first_seen), "detection_stamps": stamps,
            "wall_time_s": time.time() - t_start}


def main():
    ap = argparse.ArgumentParser(description="Lockstep feeder/recorder (tracker must be running).")
    ap.add_argument("--bag", required=True, help="detection bag folder")
    ap.add_argument("--out", required=True, help="output folder (must not exist)")
    ap.add_argument("--timeout", type=float, default=10.0)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"ERROR: {a.out} exists, refusing to overwrite")
    rclpy.init()
    try:
        st = run_feed(a.bag, a.out, a.timeout)
        print({k: v for k, v in st.items() if k != "detection_stamps"})
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
