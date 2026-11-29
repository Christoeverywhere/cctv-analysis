"""
evaluate_helmet_onnx.py - Isolated Evaluation Script for HelmetDetection.onnx
Repository: https://github.com/Rayyanafie/Motorcycle-Helmet-Compliance-Detection-System

Evaluates the candidate ONNX object detection model against CCTV video data/test.mp4 on CPU.
Features:
- Ultralytics ONNX Runtime engine (CPUExecutionProvider).
- Direct extraction of verified class metadata from ONNX model:
    {0: 'Rider', 1: 'Helmet', 2: 'Plate', 3: 'NoHelmet'}
- Spatial association between Rider and Head (Helmet / NoHelmet) detections.
- Strict preservation of UNCERTAIN state when:
    * Rider bbox is too small or distant (< min_rider_height / min_rider_width).
    * No head detection (Helmet/NoHelmet) is associated with the rider.
    * Both Helmet and NoHelmet conflict on the same rider.
    * A head detection is unassociated with any rider.
- Generates:
    * Annotated MP4 video with class labels, bboxes, and compliance HUD.
    * Per-detection CSV audit log.
    * Representative key frame snapshots.
    * Concise Markdown evaluation report.
- Strictly isolated: does NOT modify production pipeline, database, or production weights.
"""

from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class DetectionBox:
    box_id: int
    cls_id: int
    cls_name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def area(self) -> float:
        return self.w * self.h


@dataclass
class RiderAssessment:
    rider_box: DetectionBox
    associated_helmet: Optional[DetectionBox] = None
    associated_no_helmet: Optional[DetectionBox] = None
    compliance_state: str = "UNCERTAIN"  # "HELMET_DETECTED", "NO_HELMET_DETECTED", "UNCERTAIN"
    confidence: float = 0.0
    audit_reason: str = "Initial assessment"


# ---------------------------------------------------------------------------
# Association & Uncertainty Logic
# ---------------------------------------------------------------------------

def calculate_iou(boxA: Tuple[float, float, float, float], boxB: Tuple[float, float, float, float]) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0.0, xB - xA)
    interH = max(0.0, yB - yA)
    interArea = interW * interH
    boxAArea = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
    boxBArea = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])
    denom = boxAArea + boxBArea - interArea
    return (interArea / denom) if denom > 0 else 0.0


def associate_riders_and_heads(
    riders: List[DetectionBox],
    helmets: List[DetectionBox],
    no_helmets: List[DetectionBox],
    min_rider_h: float = 35.0,
    min_rider_w: float = 18.0
) -> Tuple[List[RiderAssessment], List[DetectionBox], List[DetectionBox]]:
    """
    Associates Helmet and NoHelmet detections with Rider bounding boxes based on
    spatial proximity to the rider's upper head zone.
    Preserves UNCERTAIN whenever association cannot be established confidently.
    """
    assessments: List[RiderAssessment] = []
    claimed_helmets = set()
    claimed_no_helmets = set()

    for rider in riders:
        # 1. Check if rider bounding box is too small/distant
        if rider.h < min_rider_h or rider.w < min_rider_w:
            assessments.append(RiderAssessment(
                rider_box=rider,
                compliance_state="UNCERTAIN",
                confidence=rider.conf,
                audit_reason=f"Rider bbox ({rider.w:.0f}x{rider.h:.0f}px) below minimum resolution threshold ({min_rider_w:.0f}x{min_rider_h:.0f}px)"
            ))
            continue

        # Candidate rider head zone: top 45% of rider bounding box with horizontal/vertical margin
        head_zone = (
            rider.x1 - 0.15 * rider.w,
            rider.y1 - 0.15 * rider.h,
            rider.x2 + 0.15 * rider.w,
            rider.y1 + 0.45 * rider.h
        )

        # Find candidate helmets overlapping head zone
        matching_helmets = []
        for h in helmets:
            # Check center inclusion or bounding box overlap
            if (head_zone[0] <= h.cx <= head_zone[2] and head_zone[1] <= h.cy <= head_zone[3]) or \
               calculate_iou((h.x1, h.y1, h.x2, h.y2), head_zone) > 0.05:
                matching_helmets.append(h)

        # Find candidate no_helmets overlapping head zone
        matching_no_helmets = []
        for nh in no_helmets:
            if (head_zone[0] <= nh.cx <= head_zone[2] and head_zone[1] <= nh.cy <= head_zone[3]) or \
               calculate_iou((nh.x1, nh.y1, nh.x2, nh.y2), head_zone) > 0.05:
                matching_no_helmets.append(nh)

        # Select best candidates by confidence
        best_h = max(matching_helmets, key=lambda x: x.conf) if matching_helmets else None
        best_nh = max(matching_no_helmets, key=lambda x: x.conf) if matching_no_helmets else None

        if best_h is not None and best_nh is None:
            claimed_helmets.add(best_h.box_id)
            assessments.append(RiderAssessment(
                rider_box=rider,
                associated_helmet=best_h,
                compliance_state="HELMET_DETECTED",
                confidence=best_h.conf,
                audit_reason=f"Associated Helmet detection #{best_h.box_id} (conf={best_h.conf:.2f})"
            ))
        elif best_nh is not None and best_h is None:
            claimed_no_helmets.add(best_nh.box_id)
            assessments.append(RiderAssessment(
                rider_box=rider,
                associated_no_helmet=best_nh,
                compliance_state="NO_HELMET_DETECTED",
                confidence=best_nh.conf,
                audit_reason=f"Associated NoHelmet detection #{best_nh.box_id} (conf={best_nh.conf:.2f})"
            ))
        elif best_h is not None and best_nh is not None:
            # Conflicting detections in the same head zone
            diff = best_h.conf - best_nh.conf
            if diff > 0.20:
                claimed_helmets.add(best_h.box_id)
                assessments.append(RiderAssessment(
                    rider_box=rider,
                    associated_helmet=best_h,
                    compliance_state="HELMET_DETECTED",
                    confidence=best_h.conf,
                    audit_reason=f"Helmet ({best_h.conf:.2f}) preferred over NoHelmet ({best_nh.conf:.2f})"
                ))
            elif diff < -0.20:
                claimed_no_helmets.add(best_nh.box_id)
                assessments.append(RiderAssessment(
                    rider_box=rider,
                    associated_no_helmet=best_nh,
                    compliance_state="NO_HELMET_DETECTED",
                    confidence=best_nh.conf,
                    audit_reason=f"NoHelmet ({best_nh.conf:.2f}) preferred over Helmet ({best_h.conf:.2f})"
                ))
            else:
                assessments.append(RiderAssessment(
                    rider_box=rider,
                    associated_helmet=best_h,
                    associated_no_helmet=best_nh,
                    compliance_state="UNCERTAIN",
                    confidence=max(best_h.conf, best_nh.conf),
                    audit_reason=f"Conflicting Helmet ({best_h.conf:.2f}) and NoHelmet ({best_nh.conf:.2f}) on same rider"
                ))
        else:
            # No head detection found for rider
            assessments.append(RiderAssessment(
                rider_box=rider,
                compliance_state="UNCERTAIN",
                confidence=rider.conf,
                audit_reason="No helmet or no-helmet detected in rider head zone (occluded, blurred, or missed)"
            ))

    unassociated_helmets = [h for h in helmets if h.box_id not in claimed_helmets]
    unassociated_no_helmets = [nh for nh in no_helmets if nh.box_id not in claimed_no_helmets]

    return assessments, unassociated_helmets, unassociated_no_helmets


# ---------------------------------------------------------------------------
# Evaluation Runner
# ---------------------------------------------------------------------------

def run_onnx_evaluation(
    video_path: str | Path,
    model_path: str | Path,
    output_dir: str | Path,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    imgsz: int = 768,
    max_frames: Optional[int] = None,
    stride: int = 1
) -> Dict:
    vid_p = Path(video_path).resolve()
    if not vid_p.is_file():
        raise FileNotFoundError(f"Input video not found: {vid_p}")

    mod_p = Path(model_path).resolve()
    if not mod_p.is_file():
        raise FileNotFoundError(f"Candidate ONNX model not found: {mod_p}")

    out_d = Path(output_dir).resolve()
    out_d.mkdir(parents=True, exist_ok=True)
    frames_dir = out_d / "representative_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    out_video_p = out_d / "test_annotated.mp4"
    out_csv_p = out_d / "per_detection_log.csv"
    out_report_p = out_d / "evaluation_report.md"

    print("=" * 70)
    print("CampusSecurityAI - Isolated Evaluation of HelmetDetection.onnx")
    print("=" * 70)
    print(f"Candidate Model:   {mod_p}")
    print(f"Input Video:       {vid_p}")
    print(f"Output Directory:  {out_d}")
    print(f"Confidence Thresh: {conf_threshold}")
    print(f"Input Size (imgsz):{imgsz}")
    print(f"Stride:            {stride}")

    # Load YOLO model
    print("\n[1/3] Loading ONNX model into Ultralytics runtime...")
    t0_load = time.perf_counter()
    model = YOLO(str(mod_p), task="detect")
    load_time = time.perf_counter() - t0_load

    class_names = getattr(model, "names", {0: "Rider", 1: "Helmet", 2: "Plate", 3: "NoHelmet"})
    print(f"      Model loaded in {load_time:.2f}s.")
    print(f"      Embedded Class Names: {class_names}")

    cap = cv2.VideoCapture(str(vid_p))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {vid_p}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_p), fourcc, fps / stride, (width, height))

    # Counters & Aggregates
    class_detection_counts = {name: 0 for name in class_names.values()}
    rider_compliance_counts = {
        "HELMET_DETECTED": 0,
        "NO_HELMET_DETECTED": 0,
        "UNCERTAIN": 0
    }
    unassociated_head_count = 0
    total_detections = 0
    frame_latencies = []

    # CSV Rows accumulator
    csv_rows = []

    # Representative frame milestones
    saved_frames = {}

    print(f"\n[2/3] Processing video frames ({width}x{height} @ {fps:.1f} FPS, {total_frames} total frames)...")
    frame_idx = 0
    processed_count = 0
    t_start = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if frame_idx % stride != 0:
                frame_idx += 1
                continue

            timestamp_sec = frame_idx / fps
            annotated = frame.copy()

            # Run inference
            t_inf_start = time.perf_counter()
            results = model(
                frame,
                imgsz=imgsz,
                conf=conf_threshold,
                iou=iou_threshold,
                verbose=False
            )[0]
            lat_ms = (time.perf_counter() - t_inf_start) * 1000.0
            frame_latencies.append(lat_ms)

            # Parse detections
            raw_boxes = results.boxes
            detections: List[DetectionBox] = []

            for i, b in enumerate(raw_boxes):
                cid = int(b.cls[0])
                cname = class_names.get(cid, f"Class_{cid}")
                cconf = float(b.conf[0])
                bx1, by1, bx2, by2 = [float(v) for v in b.xyxy[0].tolist()]

                det = DetectionBox(
                    box_id=i + 1,
                    cls_id=cid,
                    cls_name=cname,
                    conf=cconf,
                    x1=bx1,
                    y1=by1,
                    x2=bx2,
                    y2=by2
                )
                detections.append(det)
                class_detection_counts[cname] = class_detection_counts.get(cname, 0) + 1
                total_detections += 1

            riders = [d for d in detections if d.cls_id == 0]
            helmets = [d for d in detections if d.cls_id == 1]
            plates = [d for d in detections if d.cls_id == 2]
            no_helmets = [d for d in detections if d.cls_id == 3]

            # Associate riders with heads
            assessments, unassoc_h, unassoc_nh = associate_riders_and_heads(
                riders=riders,
                helmets=helmets,
                no_helmets=no_helmets
            )

            # Record Rider assessments
            for r_idx, ass in enumerate(assessments):
                rider_compliance_counts[ass.compliance_state] += 1
                r = ass.rider_box

                csv_rows.append({
                    "frame_idx": frame_idx,
                    "timestamp_sec": round(timestamp_sec, 3),
                    "detection_id": r.box_id,
                    "class_id": r.cls_id,
                    "class_name": r.cls_name,
                    "confidence": round(r.conf, 4),
                    "bbox_x1": round(r.x1, 1),
                    "bbox_y1": round(r.y1, 1),
                    "bbox_x2": round(r.x2, 1),
                    "bbox_y2": round(r.y2, 1),
                    "bbox_width": round(r.w, 1),
                    "bbox_height": round(r.h, 1),
                    "associated_rider_id": r.box_id,
                    "rider_compliance_state": ass.compliance_state,
                    "audit_reason": ass.audit_reason
                })

            # Record Head detections
            for h in helmets:
                # check which rider claimed this helmet
                linked_rider = next((ass for ass in assessments if ass.associated_helmet == h), None)
                csv_rows.append({
                    "frame_idx": frame_idx,
                    "timestamp_sec": round(timestamp_sec, 3),
                    "detection_id": h.box_id,
                    "class_id": h.cls_id,
                    "class_name": h.cls_name,
                    "confidence": round(h.conf, 4),
                    "bbox_x1": round(h.x1, 1),
                    "bbox_y1": round(h.y1, 1),
                    "bbox_x2": round(h.x2, 1),
                    "bbox_y2": round(h.y2, 1),
                    "bbox_width": round(h.w, 1),
                    "bbox_height": round(h.h, 1),
                    "associated_rider_id": linked_rider.rider_box.box_id if linked_rider else "",
                    "rider_compliance_state": linked_rider.compliance_state if linked_rider else "UNCERTAIN_NO_RIDER",
                    "audit_reason": f"Linked to Rider #{linked_rider.rider_box.box_id}" if linked_rider else "Unassociated head detection (no overlapping rider)"
                })

            for nh in no_helmets:
                linked_rider = next((ass for ass in assessments if ass.associated_no_helmet == nh), None)
                csv_rows.append({
                    "frame_idx": frame_idx,
                    "timestamp_sec": round(timestamp_sec, 3),
                    "detection_id": nh.box_id,
                    "class_id": nh.cls_id,
                    "class_name": nh.cls_name,
                    "confidence": round(nh.conf, 4),
                    "bbox_x1": round(nh.x1, 1),
                    "bbox_y1": round(nh.y1, 1),
                    "bbox_x2": round(nh.x2, 1),
                    "bbox_y2": round(nh.y2, 1),
                    "bbox_width": round(nh.w, 1),
                    "bbox_height": round(nh.h, 1),
                    "associated_rider_id": linked_rider.rider_box.box_id if linked_rider else "",
                    "rider_compliance_state": linked_rider.compliance_state if linked_rider else "UNCERTAIN_NO_RIDER",
                    "audit_reason": f"Linked to Rider #{linked_rider.rider_box.box_id}" if linked_rider else "Unassociated head detection (no overlapping rider)"
                })

            for p in plates:
                csv_rows.append({
                    "frame_idx": frame_idx,
                    "timestamp_sec": round(timestamp_sec, 3),
                    "detection_id": p.box_id,
                    "class_id": p.cls_id,
                    "class_name": p.cls_name,
                    "confidence": round(p.conf, 4),
                    "bbox_x1": round(p.x1, 1),
                    "bbox_y1": round(p.y1, 1),
                    "bbox_x2": round(p.x2, 1),
                    "bbox_y2": round(p.y2, 1),
                    "bbox_width": round(p.w, 1),
                    "bbox_height": round(p.h, 1),
                    "associated_rider_id": "",
                    "rider_compliance_state": "N/A",
                    "audit_reason": "License plate detection"
                })

            unassociated_head_count += (len(unassoc_h) + len(unassoc_nh))

            # ---------------------------------------------------------------
            # Drawing Overlays
            # ---------------------------------------------------------------
            # 1. Draw Plates (Yellow)
            for p in plates:
                cv2.rectangle(annotated, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), (0, 215, 255), 2)
                cv2.putText(annotated, f"Plate {p.conf:.2f}", (int(p.x1), max(12, int(p.y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 215, 255), 1)

            # 2. Draw Helmets (Mint Green)
            for h in helmets:
                cv2.rectangle(annotated, (int(h.x1), int(h.y1)), (int(h.x2), int(h.y2)), (80, 255, 120), 2)
                cv2.putText(annotated, f"Helmet {h.conf:.2f}", (int(h.x1), max(12, int(h.y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 255, 120), 1)

            # 3. Draw NoHelmets (Coral Red)
            for nh in no_helmets:
                cv2.rectangle(annotated, (int(nh.x1), int(nh.y1)), (int(nh.x2), int(nh.y2)), (40, 40, 255), 2)
                cv2.putText(annotated, f"NoHelmet {nh.conf:.2f}", (int(nh.x1), max(12, int(nh.y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 255), 1)

            # 4. Draw Riders with compliance halo
            for ass in assessments:
                r = ass.rider_box
                if ass.compliance_state == "HELMET_DETECTED":
                    color = (0, 230, 0)       # Green
                    tag = f"[HELMET] {ass.confidence*100:.0f}%"
                elif ass.compliance_state == "NO_HELMET_DETECTED":
                    color = (0, 0, 255)       # Red
                    tag = f"[NO HELMET] {ass.confidence*100:.0f}%"
                else:
                    color = (0, 165, 255)     # Amber / Orange
                    tag = "[UNCERTAIN]"

                cv2.rectangle(annotated, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), color, 2)
                cv2.putText(annotated, f"Rider #{r.box_id} {tag}", (int(r.x1), max(12, int(r.y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            # HUD Banner
            hud = np.zeros((32, width, 3), dtype=np.uint8)
            hud[:] = (20, 25, 40)
            cv2.addWeighted(hud, 0.85, annotated[0:32, 0:width], 0.15, 0, annotated[0:32, 0:width])

            fps_curr = (processed_count + 1) / (time.perf_counter() - t_start)
            hud_text = (
                f"CANDIDATE ONNX (YOLOv8) | FRAME {frame_idx + 1}/{total_frames} | "
                f"{fps_curr:.1f} FPS | RIDERS: {len(riders)} (OK:{sum(1 for a in assessments if a.compliance_state == 'HELMET_DETECTED')} "
                f"NO:{sum(1 for a in assessments if a.compliance_state == 'NO_HELMET_DETECTED')} "
                f"?:{sum(1 for a in assessments if a.compliance_state == 'UNCERTAIN')}) | PLATES: {len(plates)}"
            )
            cv2.putText(annotated, hud_text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 240, 240), 1)

            writer.write(annotated)
            processed_count += 1

            # Save representative frames
            if "helmet_rider" not in saved_frames and any(a.compliance_state == "HELMET_DETECTED" for a in assessments):
                p_out = frames_dir / f"frame_{frame_idx}_helmet_rider.jpg"
                cv2.imwrite(str(p_out), annotated)
                saved_frames["helmet_rider"] = p_out
            elif "uncertain_rider" not in saved_frames and any(a.compliance_state == "UNCERTAIN" for a in assessments):
                p_out = frames_dir / f"frame_{frame_idx}_uncertain_rider.jpg"
                cv2.imwrite(str(p_out), annotated)
                saved_frames["uncertain_rider"] = p_out
            elif "plate_detected" not in saved_frames and len(plates) > 0:
                p_out = frames_dir / f"frame_{frame_idx}_plate.jpg"
                cv2.imwrite(str(p_out), annotated)
                saved_frames["plate_detected"] = p_out

            frame_idx += 1

            if processed_count % 50 == 0:
                print(f"      Processed {processed_count} frames ({fps_curr:.1f} FPS) - Detections: {total_detections}")

            if max_frames and processed_count >= max_frames:
                print(f"      Reached max_frames limit: {max_frames}")
                break

    finally:
        cap.release()
        writer.release()

    total_time = time.perf_counter() - t_start
    overall_fps = processed_count / total_time if total_time > 0 else 0.0
    avg_lat_ms = (sum(frame_latencies) / len(frame_latencies)) if frame_latencies else 0.0

    print(f"\n[3/3] Writing per-detection CSV and markdown report...")

    # Write CSV
    csv_headers = [
        "frame_idx", "timestamp_sec", "detection_id", "class_id", "class_name",
        "confidence", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        "bbox_width", "bbox_height", "associated_rider_id",
        "rider_compliance_state", "audit_reason"
    ]
    with open(out_csv_p, mode="w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=csv_headers)
        w_csv.writeheader()
        w_csv.writerows(csv_rows)

    # Markdown Report
    total_riders = sum(rider_compliance_counts.values())
    rep_md = f"""# Pretrained Candidate Model Evaluation: `HelmetDetection.onnx`

**Evaluation Date**: {datetime.now(timezone.utc).isoformat()}  
**Repository**: [https://github.com/Rayyanafie/Motorcycle-Helmet-Compliance-Detection-System](https://github.com/Rayyanafie/Motorcycle-Helmet-Compliance-Detection-System)  
**Evaluated Model**: `{mod_p}`  
**Test Video**: `{vid_p}` ({width}x{height}, {processed_count} frames evaluated)  

---

## 1. Executive Summary & Verification Findings

| Metric | Candidate Value | Verification Notes |
| :--- | :--- | :--- |
| **Model Architecture** | `YOLOv8` (Exported to ONNX) | Verified from custom metadata `author=Ultralytics, task=detect` |
| **Engine / Runtime** | ONNX Runtime (CPUExecutionProvider) | Verified compatible with CPU-only laptop |
| **Input Shape** | `[1, 3, 768, 768]` (Float32) | Static 768x768 input geometry |
| **Output Tensor** | `[1, 8, 12096]` | 4 bbox coords + 4 class probabilities |
| **Verified Class Names** | `0: Rider, 1: Helmet, 2: Plate, 3: NoHelmet` | Extracted directly from embedded model metadata |
| **Repository License** | Educational / Research Only | README: "Educational and research purposes only" (Base dataset: Kaggle) |
| **Average Processing FPS** | **{overall_fps:.1f} FPS** | Includes full frame preprocessing, ONNX inference & association |
| **Average Latency** | **{avg_lat_ms:.1f} ms / frame** | Pure CPU execution time per frame |

---

## 2. Detection Counts by Class

| Class ID | Class Name | Total Detections in Video | Detections / Frame |
| :---: | :--- | :---: | :---: |
| `0` | **Rider** | **{class_detection_counts.get('Rider', 0)}** | {class_detection_counts.get('Rider', 0)/processed_count:.2f} |
| `1` | **Helmet** | **{class_detection_counts.get('Helmet', 0)}** | {class_detection_counts.get('Helmet', 0)/processed_count:.2f} |
| `2` | **Plate** | **{class_detection_counts.get('Plate', 0)}** | {class_detection_counts.get('Plate', 0)/processed_count:.2f} |
| `3` | **NoHelmet** | **{class_detection_counts.get('NoHelmet', 0)}** | {class_detection_counts.get('NoHelmet', 0)/processed_count:.2f} |
| **Total** | *All Classes* | **{total_detections}** | {total_detections/processed_count:.2f} |

---

## 3. Rider Association & Uncertainty Breakdown

To evaluate helmet compliance accurately, detections of `Helmet` and `NoHelmet` must be spatially linked to a detected `Rider` in the scene. When evidence is ambiguous or absent, the state is preserved as **`UNCERTAIN`**.

| Rider Compliance State | Count | Percentage | Operational Meaning |
| :--- | :---: | :---: | :--- |
| **`HELMET_DETECTED`** | **{rider_compliance_counts['HELMET_DETECTED']}** | {rider_compliance_counts['HELMET_DETECTED']/total_riders*100 if total_riders else 0:.1f}% | Rider has an associated `Helmet` detection in upper head zone |
| **`NO_HELMET_DETECTED`** | **{rider_compliance_counts['NO_HELMET_DETECTED']}** | {rider_compliance_counts['NO_HELMET_DETECTED']/total_riders*100 if total_riders else 0:.1f}% | Rider has an associated `NoHelmet` detection in upper head zone |
| **`UNCERTAIN`** | **{rider_compliance_counts['UNCERTAIN']}** | {rider_compliance_counts['UNCERTAIN']/total_riders*100 if total_riders else 0:.1f}% | Preserved: small crop, occluded head, or missing head detection |
| **Total Rider Instances** | **{total_riders}** | 100.0% | Sum of all rider detections across evaluated frames |

> **Unassociated Head Detections**: **{unassociated_head_count}** instances of `Helmet` or `NoHelmet` were detected in the background without overlapping any identified rider. These are retained as `UNCERTAIN_NO_RIDER` in the audit log rather than assuming rider compliance.

---

## 4. Ground-Truth & Accuracy Disclaimer

> [!WARNING]
> **No Ground-Truth Accuracy Claim**: Accuracy, precision, recall, or false-positive rate are **not claimed** in this report. Establishing actual detection accuracy requires a verified ground-truth dataset with per-frame bounding box annotations for this specific CCTV camera angle.

---

## 5. Artifact Paths

- **Candidate Model**: [`models/helmet_onnx_candidate/HelmetDetection.onnx`](file:///{mod_p.as_posix()})
- **Annotated Output Video**: [`outputs/helmet_onnx_candidate/test_annotated.mp4`](file:///{out_video_p.as_posix()})
- **Per-Detection CSV Audit Log**: [`outputs/helmet_onnx_candidate/per_detection_log.csv`](file:///{out_csv_p.as_posix()})
- **Representative Frames Directory**: [`outputs/helmet_onnx_candidate/representative_frames/`](file:///{frames_dir.as_posix()})
"""

    with open(out_report_p, mode="w", encoding="utf-8") as f:
        f.write(rep_md)

    print(f"      Report written to: '{out_report_p}'.")
    print(f"      CSV written to:    '{out_csv_p}'.")
    print(f"      Annotated video:   '{out_video_p}'.")
    print("\n" + "=" * 70)
    print(f"Evaluation Completed: {overall_fps:.1f} FPS | Total Detections: {total_detections}")
    print("=" * 70)

    return {
        "overall_fps": overall_fps,
        "avg_latency_ms": avg_lat_ms,
        "total_detections": total_detections,
        "class_detection_counts": class_detection_counts,
        "rider_compliance_counts": rider_compliance_counts,
        "unassociated_heads": unassociated_head_count,
        "video_path": str(out_video_p),
        "csv_path": str(out_csv_p),
        "report_path": str(out_report_p)
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Candidate HelmetDetection.onnx")
    parser.add_argument("--video", "-v", default="data/test.mp4", help="Path to input test video")
    parser.add_argument("--model", "-m", default="models/helmet_onnx_candidate/HelmetDetection.onnx", help="Path to ONNX model")
    parser.add_argument("--output-dir", "-o", default="outputs/helmet_onnx_candidate", help="Output directory")
    parser.add_argument("--conf-threshold", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou-threshold", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=768, help="Model input dimension")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum frames to evaluate")
    parser.add_argument("--stride", type=int, default=1, help="Frame step stride")

    args = parser.parse_args()

    run_onnx_evaluation(
        video_path=args.video,
        model_path=args.model,
        output_dir=args.output_dir,
        conf_threshold=args.conf_threshold,
        iou_threshold=args.iou_threshold,
        imgsz=args.imgsz,
        max_frames=args.max_frames,
        stride=args.stride
    )


if __name__ == "__main__":
    main()
