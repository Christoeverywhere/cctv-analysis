"""
sweep_parameters.py - Parameter sweep and ablation on representative frames
Evaluates HelmetDetection.onnx at conf 0.10, 0.20, 0.30, 0.40 on frames 0, 50, 100, 300, 600.
Generates side-by-side visual montages highlighting small/distant riders and false positives.
"""

import cv2
import json
from pathlib import Path
import time
import numpy as np
from ultralytics import YOLO

OUT_DIR = Path("outputs/helmet_onnx_improved")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MONTAGE_DIR = OUT_DIR / "side_by_side"
MONTAGE_DIR.mkdir(parents=True, exist_ok=True)

# 1. Grab representative frames from data/test.mp4
frame_indices = [0, 50, 100, 300, 600]
cap = cv2.VideoCapture("data/test.mp4")
test_frames = {}
for idx in frame_indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, frame = cap.read()
    if ret:
        test_frames[idx] = frame
cap.release()

model = YOLO("models/helmet_onnx_candidate/HelmetDetection.onnx", task="detect")
conf_thresholds = [0.10, 0.20, 0.30, 0.40]

results_grid = {}

print("=" * 70)
print("RUNNING PARAMETER SWEEP ON REPRESENTATIVE FRAMES [0, 50, 100, 300, 600]")
print("=" * 70)

for conf in conf_thresholds:
    results_grid[conf] = {
        "latencies_ms": [],
        "counts": {"Rider": 0, "Helmet": 0, "Plate": 0, "NoHelmet": 0},
        "frames_detail": {}
    }
    for f_idx, frame in test_frames.items():
        t0 = time.perf_counter()
        res = model(frame, imgsz=768, conf=conf, verbose=False)[0]
        dt = (time.perf_counter() - t0) * 1000.0
        results_grid[conf]["latencies_ms"].append(dt)

        dets = []
        for b in res.boxes:
            cid = int(b.cls[0])
            cname = model.names[cid]
            cconf = float(b.conf[0])
            xyxy = [round(c, 1) for c in b.xyxy[0].tolist()]
            dets.append({"class": cname, "conf": round(cconf, 3), "bbox": xyxy})
            results_grid[conf]["counts"][cname] = results_grid[conf]["counts"].get(cname, 0) + 1

        results_grid[conf]["frames_detail"][f_idx] = dets

# Print summary table
print("\n--- PARAMETER SWEEP SUMMARY (5 Representative Frames) ---")
print(f"{'Conf Thresh':<12} | {'Latency (ms)':<14} | {'FPS':<8} | {'Rider':<8} | {'Helmet':<8} | {'Plate':<8} | {'NoHelmet':<8}")
print("-" * 75)

for conf in conf_thresholds:
    avg_lat = float(np.mean(results_grid[conf]["latencies_ms"]))
    fps = 1000.0 / avg_lat if avg_lat > 0 else 0.0
    c = results_grid[conf]["counts"]
    print(f"{conf:<12.2f} | {avg_lat:<14.1f} | {fps:<8.1f} | {c.get('Rider', 0):<8} | {c.get('Helmet', 0):<8} | {c.get('Plate', 0):<8} | {c.get('NoHelmet', 0):<8}")

# Save detailed JSON summary
summary_path = OUT_DIR / "sweep_results.json"
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(results_grid, f, indent=2)
print(f"\nDetailed sweep data saved to: {summary_path}")

# 2. Build Side-by-Side Visual Montages for key frames
print("\nGenerating side-by-side visual comparison montages...")

# Color map for classes
CLASS_COLORS = {
    "Rider": (0, 255, 0),       # Green
    "Helmet": (0, 215, 255),    # Yellow
    "Plate": (255, 200, 0),     # Cyan
    "NoHelmet": (0, 0, 255)     # Red
}

for f_idx in [0, 50, 600]:
    frame_orig = test_frames[f_idx]
    h, w = frame_orig.shape[:2]

    # Create 3 panels: Conf 0.10 (High Recall), Conf 0.25 (Baseline), Conf 0.40 (High Precision)
    panels = []
    panel_confs = [0.10, 0.25, 0.40]

    for conf in panel_confs:
        panel = frame_orig.copy()
        res = model(panel, imgsz=768, conf=conf, verbose=False)[0]

        riders_cnt = 0
        helmets_cnt = 0
        plates_cnt = 0

        for b in res.boxes:
            cid = int(b.cls[0])
            cname = model.names[cid]
            cconf = float(b.conf[0])
            bx1, by1, bx2, by2 = [int(round(c)) for c in b.xyxy[0].tolist()]
            color = CLASS_COLORS.get(cname, (200, 200, 200))

            if cname == "Rider":
                riders_cnt += 1
            elif cname == "Helmet":
                helmets_cnt += 1
            elif cname == "Plate":
                plates_cnt += 1

            cv2.rectangle(panel, (bx1, by1), (bx2, by2), color, 2)
            cv2.putText(panel, f"{cname} {cconf:.2f}", (bx1, max(12, by1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

        # Header banner
        header = np.zeros((30, w, 3), dtype=np.uint8)
        header[:] = (20, 25, 40)
        label_text = f"Frame {f_idx} | Conf {conf:.2f} | Riders:{riders_cnt} Helmets:{helmets_cnt} Plates:{plates_cnt}"
        cv2.putText(header, label_text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        panel = np.vstack([header, panel])
        panels.append(panel)

    # Stitch panels horizontally
    montage = np.hstack(panels)
    montage_file = MONTAGE_DIR / f"frame_{f_idx}_conf_comparison.jpg"
    cv2.imwrite(str(montage_file), montage)
    print(f"Saved side-by-side comparison for Frame {f_idx}: {montage_file}")

print("Sweep and visual montage generation complete!")
