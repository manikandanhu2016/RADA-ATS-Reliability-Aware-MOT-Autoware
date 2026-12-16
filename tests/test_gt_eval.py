# Synthetic end-to-end test of t4_gt_eval.py (no dataset needed): python3 tests/test_gt_eval.py
import json, os, sys, csv, math, tempfile, shutil, importlib
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
ev = importlib.import_module("t4_gt_eval")

def rotz(yaw):
    return np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])

def make(root, case):
    gt_root = os.path.join(root, "gt"); ev.GT_ROOT = gt_root
    os.makedirs(f"{gt_root}/scene_10")
    run = os.path.join(root, "run"); os.makedirs(run)
    base = 1_697_190_326_000_000_000
    frames = [base + k * 100_000_000 + 123 for k in range(100)]      # 10 Hz, ns
    keys = frames[::5]                                                  # 2 Hz keyframes
    objs = {"A": ("car", (10, 5)), "B": ("pedestrian", (-8, 3)), "C": ("truck", (30, -12)),
            "D": ("bicycle", (90, 0))}                                  # D out of range
    anns = []
    for k, ts in enumerate(keys):
        for tok, (c, (x, y)) in objs.items():
            anns.append({"timestamp": (ts // 1000), "instance_token": tok, "class": c,
                         "translation_lidar": [x + 0.5 * k, y, 0.0], "num_lidar_pts": 10})
    json.dump({"annotations": anns}, open(f"{gt_root}/scene_10/gt_lidar_frame.json", "w"))
    cls_up = {"car": "CAR", "pedestrian": "PEDESTRIAN", "truck": "TRUCK", "bicycle": "BICYCLE"}
    with open(f"{run}/ego_pose.csv", "w", newline="") as fe, open(f"{run}/tracks.csv", "w", newline="") as ft:
        we, wt = csv.writer(fe), csv.writer(ft)
        we.writerow(["stamp_ns", "x", "y", "z", "yaw", "qw", "qx", "qy", "qz", "ok"])
        wt.writerow(["frame_index", "timestamp", "track_id", "class", "existence_probability",
                     "is_stationary", "x", "y", "z", "vx", "vy", "speed", "yaw", "length",
                     "width", "height", "stamp_ns", "class_top"])
        for i, ns in enumerate(frames):
            yaw = 0.3 + 0.01 * i; t = np.array([100.0 + i, 50.0 - 0.5 * i, 2.0])
            q = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
            we.writerow([ns, *t, yaw, *q, 1])
            if ns not in keys: continue
            k = keys.index(ns)
            for tok, (c, (x, y)) in objs.items():
                p_bl = np.array([x + 0.5 * k, y, 0.0])
                if case == "offset": p_bl[0] += 1.0             # 1 m error
                p_map = rotz(yaw) @ p_bl + t
                tid = tok
                if case == "idsw" and tok == "A" and k >= 10: tid = "A2"
                cls = cls_up[c]
                if case == "wrongclass" and tok == "B": cls = "CAR"
                wt.writerow([i + 1, ns / 1e9, tid, cls, 0.9, False, *p_map, 0, 0, 0, yaw, 4, 2, 1.5, ns, cls])
            if case == "fp":
                p_map = rotz(yaw) @ np.array([0, -20, 0]) + t
                wt.writerow([i + 1, ns / 1e9, "FP1", "CAR", 0.9, False, *p_map, 0, 0, 0, 0, 4, 2, 1.5, ns, "CAR"])
    return run

for case in ["perfect", "idsw", "fp", "wrongclass", "offset"]:
    root = tempfile.mkdtemp()
    run = make(root, case)
    seq = ev.build_sequence("scene_10", run, 76.8, 2.0)
    r = ev.evaluate({"scene_10": seq})["scene_10"]
    print(f"{case:10s} GT_IDs={r['GT_IDs']} Trk={r['Trk_IDs']} HOTA={r['HOTA']:.4f} DetA={r['DetA']:.4f} "
          f"AssA={r['AssA']:.4f} MOTA={r['MOTA']:.4f} IDF1={r['IDF1']:.4f} IDSW={int(r['IDSW'])} "
          f"FP={int(r['CLR_FP'])} FN={int(r['CLR_FN'])} TP={int(r['CLR_TP'])} LocA={r['LocA']:.3f}")
    shutil.rmtree(root)

# combine check: two identical scenes must give the same ratios as one, counts doubled
root = tempfile.mkdtemp(); run = make(root, "idsw")
s = ev.build_sequence("scene_10", run, 76.8, 2.0)
one = ev.evaluate({"a": s})["a"]; two = ev.evaluate({"a": s, "b": s})["ALL"]
print("combine: HOTA", round(one["HOTA"], 6), round(two["HOTA"], 6), "| IDSW", int(one["IDSW"]), int(two["IDSW"]),
      "| TP", int(one["CLR_TP"]), int(two["CLR_TP"]), "| IDF1", round(one["IDF1"], 6), round(two["IDF1"], 6))
shutil.rmtree(root)
