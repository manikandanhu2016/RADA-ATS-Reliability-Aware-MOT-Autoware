#!/usr/bin/env python3
# =============================================================================
# File        : record_detections_v2.py
# Project     : T4_RADA_Evaluation
# Location    : scripts/record_detections_v2.py
# Author      : Shyam Rithin S
# Created     : 2026-12-14
# -----------------------------------------------------------------------------
# Description :
#   Records Autoware CenterPoint detections
#   (/perception/object_recognition/detection/objects,
#   autoware_perception_msgs/msg/DetectedObjects) to a JSON file for one T4
#   scene. Replaces record_detections.py, which used a hard-coded output path
#   and overwrote its result on every run.
#
#   Changes from v1:
#     - Scene is given on the command line (--scene scene_6 | scene_7 | scene_10).
#     - Output file name includes the scene, a tag and a timestamp, and the
#       script refuses to overwrite an existing file.
#     - Partial results are written every N frames (atomic rename), so a crash
#       does not lose the whole run.
#     - Stores the full orientation quaternion and all classification
#       candidates, in addition to the v1 fields (v1 fields are unchanged, so
#       existing analysis code keeps working).
#     - Reliable subscription with a deeper queue (publisher is reliable, depth 1).
#     - Prints a run summary (frame count, detection count, first/last stamp).
#
#   Output JSON format: a list of frames, each
#     {timestamp_ns, frame_id, num_detections, detections: [ ... ]}
#
# Usage :
#   python3 scripts/record_detections_v2.py --scene scene_10 --tag cyclone
#   Stop with Ctrl+C AFTER the bag playback has finished.
# =============================================================================

import argparse
import json
import math
import os
import sys
from datetime import datetime

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from autoware_perception_msgs.msg import DetectedObjects

CLASS_NAMES = {
    0: "UNKNOWN",
    1: "CAR",
    2: "TRUCK",
    3: "BUS",
    4: "TRAILER",
    5: "MOTORCYCLE",
    6: "BICYCLE",
    7: "PEDESTRIAN",
}

VALID_SCENES = ("scene_6", "scene_7", "scene_10", "S1", "S2", "S3")  # S1-S3: paper's own RoboSense bags
EVAL_ROOT = os.environ.get("RADA_EVAL_ROOT", os.path.expanduser("~/T4_RADA_Evaluation"))
TOPIC = "/perception/object_recognition/detection/objects"


class DetectionRecorderV2(Node):

    def __init__(self, output_file, autosave_every, log_every):
        super().__init__("t4_detection_recorder")

        self.output_file = output_file
        self.partial_file = output_file + ".partial"
        self.autosave_every = autosave_every
        self.log_every = log_every
        self.records = []
        self.total_detections = 0

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=50,
        )
        self.subscription = self.create_subscription(
            DetectedObjects, TOPIC, self.callback, qos
        )

        self.get_logger().info(f"Recorder started. Subscribed to {TOPIC}")
        self.get_logger().info(f"Output file: {self.output_file}")

    def callback(self, msg):
        timestamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec

        detections = []
        for obj in msg.objects:
            if not obj.classification:
                continue

            # Highest-probability class (Autoware usually provides one entry)
            cls = max(obj.classification, key=lambda c: c.probability)

            p = obj.kinematics.pose_with_covariance.pose
            q = p.orientation
            yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z),
            )

            detections.append({
                # --- v1 fields (unchanged) ---
                "class_id": int(cls.label),
                "class_name": CLASS_NAMES.get(cls.label, "UNKNOWN"),
                "class_probability": float(cls.probability),
                "existence_probability": float(obj.existence_probability),
                "x": float(p.position.x),
                "y": float(p.position.y),
                "z": float(p.position.z),
                "yaw": float(yaw),
                "dim_x": float(obj.shape.dimensions.x),
                "dim_y": float(obj.shape.dimensions.y),
                "dim_z": float(obj.shape.dimensions.z),
                # --- v2 additions ---
                "quat_wxyz": [float(q.w), float(q.x), float(q.y), float(q.z)],
                "shape_type": int(obj.shape.type),
                "orientation_availability": int(obj.kinematics.orientation_availability),
                "has_position_covariance": bool(obj.kinematics.has_position_covariance),
                "has_twist": bool(obj.kinematics.has_twist),
                "all_classes": [
                    {"label": int(c.label), "probability": float(c.probability)}
                    for c in obj.classification
                ],
            })

        self.records.append({
            "timestamp_ns": timestamp_ns,
            "frame_id": msg.header.frame_id,
            "num_detections": len(detections),
            "detections": detections,
        })
        self.total_detections += len(detections)

        n = len(self.records)
        if n % self.log_every == 0 or n == 1:
            self.get_logger().info(
                f"Frame {n}: {len(detections)} detections "
                f"(total {self.total_detections})"
            )

        if self.autosave_every > 0 and n % self.autosave_every == 0:
            self._write(self.partial_file)

    def _write(self, path):
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.records, f, indent=1)
        os.replace(tmp, path)

    def save(self):
        if not self.records:
            self.get_logger().warn("No frames received; nothing saved.")
            return
        self._write(self.output_file)
        if os.path.exists(self.partial_file):
            os.remove(self.partial_file)

        stamps = [r["timestamp_ns"] for r in self.records]
        print("\n========== RECORDER SUMMARY ==========")
        print(f"Output file      : {self.output_file}")
        print(f"Frames recorded  : {len(self.records)}")
        print(f"Unique stamps    : {len(set(stamps))}")
        print(f"Total detections : {self.total_detections}")
        print(f"First stamp (ns) : {min(stamps)}")
        print(f"Last stamp (ns)  : {max(stamps)}")
        print(f"Span (s)         : {(max(stamps) - min(stamps)) / 1e9:.3f}")
        print("======================================\n")


def parse_args():
    ap = argparse.ArgumentParser(description="Record CenterPoint detections for one T4 scene.")
    ap.add_argument("--scene", required=True, choices=VALID_SCENES)
    ap.add_argument("--tag", default="run", help="short label for this run, e.g. cyclone")
    ap.add_argument("--autosave-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    # ROS arguments (if any) are passed through to rclpy
    return ap.parse_known_args()


def main():
    args, ros_args = parse_args()

    out_dir = os.path.join(EVAL_ROOT, args.scene, "detections")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(
        out_dir, f"centerpoint_{args.scene}_{args.tag}_{stamp}.json"
    )
    if os.path.exists(output_file):
        print(f"ERROR: {output_file} already exists. Refusing to overwrite.")
        sys.exit(1)

    rclpy.init(args=[sys.argv[0]] + ros_args)
    node = DetectionRecorderV2(output_file, args.autosave_every, args.log_every)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
