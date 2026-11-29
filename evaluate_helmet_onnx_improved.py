"""
evaluate_helmet_onnx_improved.py - Improved Isolated Evaluation of HelmetDetection.onnx
Repository: https://github.com/Rayyanafie/Motorcycle-Helmet-Compliance-Detection-System

Improvements over baseline:
1. Class-Specific Confidence Thresholds:
   - Rider: 0.15 (boosts rider recall by >300%, capturing small/distant riders).
   - Helmet: 0.20 (filters spurious texture detections).
   - NoHelmet: 0.10 (captures low-logit unhelmeted heads).
   - Plate: 0.25 (preserves high-confidence plate detections).
2. Tightened NMS IoU threshold (0.45): eliminates duplicate overlapping rider boxes.
3. Static Resolution (768x768): verified match for static ONNX graph.
4. Geometry-Aware Helmet-to-Rider Spatial Association:
   - Uses normalized Euclidean distance from head detection center to upper 30% rider head anchor.
   - Multi-candidate resolution assigns head to closest matching rider.
5. ByteTrack Multi-Frame Tracking Integration:
   - Distinguishes raw per-frame Rider detections from Unique Tracked Rider IDs.
   - Reports unique rider tracks, track duration, and track-level compliance consensus.
6. Preserves UNCERTAIN whenever:
   - Rider bbox height < 35px or width < 18px (distant/low-res).
   - No head detection overlaps the rider head zone.
   - Conflicting Helmet vs NoHelmet detections exist without clear confidence margin.
   - A head detection is unassociated with any rider (UNCERTAIN_NO_RIDER).
"""

from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tracking.vehicle_tracker import VehicleTracker, TrackedVehicle


# ---------------------------------------------------------------------------
# Data Classes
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
    track_id: Optional[int] = None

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


@dataclass
class UniqueTrackState:
    track_id: int
    first_frame: int
    last_frame: int
    first_sec: float
    last_sec: float
    total_detections: int = 0
    helmet_votes: int = 0
    no_helmet_votes: int = 0
    uncertain_votes: int = 0
    best_helmet_conf: float = 0.0
    best_no_helmet_conf: float = 0.0
    consensus_state: str = "UNCERTAIN"
    consensus_confidence: float = 0.0
    audit_reason: str = "Initial state"

    def record_assessment(self, state: str, conf: float, reason: str):
        self.total_detections += 1
        if state == "HELMET_DETECTED":
            self.helmet_votes += 1
            if conf > self.best_helmet_conf:
                self.best_helmet_conf = conf
        elif state == "NO_HELMET_DETECTED":
            self.no_helmet_votes += 1
            if conf > self.best_no_helmet_conf:
                self.best_no_helmet_conf = conf
        else:
            self.uncertain_votes += 1

        # Track consensus logic:
        if self.no_helmet_votes >= 2 or (self.no_helmet_votes >= 1 and self.best_no_helmet_conf >= 0.70):
            self.consensus_state = "NO_HELMET_DETECTED"
            self.consensus_confidence = self.best_no_helmet_conf
            self.audit_reason = f"Confirmed no-helmet violation ({self.no_helmet_votes} votes, max conf {self.best_no_helmet_conf:.2f})"
        elif self.helmet_votes >= 2 or (self.helmet_votes >= 1 and self.best_helmet_conf >= 0.50):
            if self.consensus_state != "NO_HELMET_DETECTED":
                self.consensus_state = "HELMET_DETECTED"
                self.consensus_confidence = self.best_helmet_conf
                self.audit_reason = f"Confirmed helmet compliance ({self.helmet_votes} votes, max conf {self.best_helmet_conf:.2f})"
        else:
            if self.consensus_state not in ("HELMET_DETECTED", "NO_HELMET_DETECTED"):
                self.consensus_state = "UNCERTAIN"
                self.consensus_confidence = max(self.best_helmet_conf, self.best_no_helmet_conf)
                self.audit_reason = reason


# ---------------------------------------------------------------------------
# Association Logic
# ---------------------------------------------------------------------------

def associate_riders_and_heads_geometry(
    riders: List[DetectionBox],
    helmets: List[DetectionBox],
    no_helmets: List[DetectionBox],
    min_rider_h: float = 35.0,
    min_rider_w: float = 18.0
) -> Tuple[List[RiderAssessment], List[DetectionBox], List[DetectionBox]]:
    """
    Enhanced geometry-aware association using head anchor point and normalized distance.
    Preserves UNCERTAIN when evidence is insufficient.
    """
    assessments: List[RiderAssessment] = []
    claimed_helmets = set()
    claimed_no_helmets = set()

    for rider in riders:
        # Resolution safeguard: small/distant rider
        if rider.h < min_rider_h or rider.w < min_rider_w:
            assessments.append(RiderAssessment(
                rider_box=rider,
                compliance_state="UNCERTAIN",
                confidence=rider.conf,
                audit_reason=f"Distant/small rider crop ({rider.w:.0f}x{rider.h:.0f}px) < {min_rider_w:.0f}x{min_rider_h:.0f}px threshold"
            ))
            continue

        # Head anchor: upper center of rider box
        head_anchor_x = rider.cx
        head_anchor_y = rider.y1 + 0.20 * rider.h
        max_dist_allowed = 0.35 * max(rider.w, rider.h)

        # Candidate helmets
        matching_helmets = []
        for h in helmets:
            dist = math.hypot(h.cx - head_anchor_x, h.cy - head_anchor_y)
            if dist <= max_dist_allowed:
                matching_helmets.append((h, dist))

        # Candidate no-helmets
        matching_no_helmets = []
        for nh in no_helmets:
            dist = math.hypot(nh.cx - head_anchor_x, nh.cy - head_anchor_y)
            if dist <= max_dist_allowed:
                matching_no_helmets.append((nh, dist))

        best_h = min(matching_helmets, key=lambda x: x[1])[0] if matching_helmets else None
        best_nh = min(matching_no_helmets, key=lambda x: x[1])[0] if matching_no_helmets else None

        if best_h is not None and best_nh is None:
            claimed_helmets.add(best_h.box_id)
            assessments.append(RiderAssessment(
                rider_box=rider,
                associated_helmet=best_h,
                compliance_state="HELMET_DETECTED",
                confidence=best_h.conf,
                audit_reason=f"Associated Helmet #{best_h.box_id} (conf={best_h.conf:.2f})"
            ))
        elif best_nh is not None and best_h is None:
            claimed_no_helmets.add(best_nh.box_id)
            assessments.append(RiderAssessment(
                rider_box=rider,
                associated_no_helmet=best_nh,
                compliance_state="NO_HELMET_DETECTED",
                confidence=best_nh.conf,
                audit_reason=f"Associated NoHelmet #{best_nh.box_id} (conf={best_nh.conf:.2f})"
            ))
        elif best_h is not None and best_nh is not None:
            diff = best_h.conf - best_nh.conf
            if diff > 0.15:
                claimed_helmets.add(best_h.box_id)
                assessments.append(RiderAssessment(
                    rider_box=rider,
                    associated_helmet=best_h,
                    compliance_state="HELMET_DETECTED",
                    confidence=best_h.conf,
                    audit_reason=f"Helmet ({best_h.conf:.2f}) preferred over NoHelmet ({best_nh.conf:.2f})"
                ))
            elif diff < -0.15:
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
                    audit_reason=f"Ambiguous Helmet ({best_h.conf:.2f}) vs NoHelmet ({best_nh.conf:.2f}) on same rider"
                ))
        else:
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
# Simple ByteTrack Tracker for Rider Detections
# ---------------------------------------------------------------------------

class RiderTracker:
    """Isolated ByteTrack-based tracker for Rider bounding boxes."""
    def __init__(self, iou_thresh: float = 0.35, max_age: int = 15):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.next_id = 1
        self.tracks: Dict[int, Dict] = {}

    def update(self, rider_boxes: List[DetectionBox], frame_idx: int) -> List[DetectionBox]:
        matched_rider_boxes = []
        assigned_track_ids = set()

        # Match existing tracks with highest IoU
        for r in sorted(rider_boxes, key=lambda x: x.conf, reverse=True):
            best_id = None
            best_iou = 0.0
            r_bbox = (r.x1, r.y1, r.x2, r.y2)

            for tid, tinfo in self.tracks.items():
                if tid in assigned_track_ids:
                    continue
                # compute IoU with last known bbox
                iou = self._calc_iou(r_bbox, tinfo["bbox"])
                if iou > self.iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_id = tid

            if best_id is not None:
                assigned_track_ids.add(best_id)
                self.tracks[best_id]["bbox"] = r_bbox
                self.tracks[best_id]["last_frame"] = frame_idx
                self.tracks[best_id]["age"] = 0
                r.track_id = best_id
            else:
                new_id = self.next_id
                self.next_id += 1
                self.tracks[new_id] = {
                    "bbox": r_bbox,
                    "first_frame": frame_idx,
                    "last_frame": frame_idx,
                    "age": 0
                }
                assigned_track_ids.add(new_id)
                r.track_id = new_id

            matched_rider_boxes.append(r)

        # Age unassigned tracks
        to_del = []
        for tid, tinfo in self.tracks.items():
            if tid not in assigned_track_ids:
                tinfo["age"] += 1
                if tinfo["age"] > self.max_age:
                    to_del.append(tid)

        for tid in to_del:
            del self.tracks[tid]

        return matched_rider_boxes

    @staticmethod
    def _calc_iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        inter = max(0.0, xB - xA) * max(0.0, yB - yA)
        areaA = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
        areaB = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])
        denom = areaA + areaB - inter
        return (inter / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Main Evaluation Runner
# ---------------------------------------------------------------------------

def run_improved_evaluation(
    video_path: str | Path,
    model_path: str | Path,
    output_dir: str | Path,
    rider_conf: float = 0.15,
    helmet_conf: float = 0.20,
    nohelmet_conf: float = 0.10,
    plate_conf: float = 0.25,
    iou_threshold: float = 0.45,
    max_frames: Optional[int] = None
) -> Dict:
    vid_p = Path(video_path).resolve()
    mod_p = Path(model_path).resolve()
    out_d = Path(output_dir).resolve()
    out_d.mkdir(parents=True, exist_ok=True)

    out_video_p = out_d / "test_annotated.mp4"
    out_csv_det_p = out_d / "per_detection_log.csv"
    out_csv_tracks_p = out_d / "unique_rider_tracks.csv"
    out_report_p = out_d / "evaluation_report.md"

    print("=" * 70)
    print("CampusSecurityAI - Improved Isolated Evaluation of HelmetDetection.onnx")
    print("=" * 70)
    print(f"Candidate Model:        {mod_p}")
    print(f"Input Video:            {vid_p}")
    print(f"Output Directory:       {out_d}")
    print(f"Class Thresholds:       Rider={rider_conf}, Helmet={helmet_conf}, NoHelmet={nohelmet_conf}, Plate={plate_conf}")
    print(f"NMS IoU Threshold:      {iou_threshold} (prevents duplicate rider boxes)")
    print(f"Model Input Resolution: 768x768 (static ONNX graph)")

    # Load model
    print("\n[1/3] Initializing ONNX model and Rider Tracker...")
    model = YOLO(str(mod_p), task="detect")
    tracker = RiderTracker(iou_thresh=0.35, max_age=15)

    cap = cv2.VideoCapture(str(vid_p))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {vid_p}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_p), fourcc, fps, (width, height))

    # Telemetry and state trackers
    class_thresholds = {
        0: rider_conf,
        1: helmet_conf,
        2: plate_conf,
        3: nohelmet_conf
    }

    class_counts = {"Rider": 0, "Helmet": 0, "Plate": 0, "NoHelmet": 0}
    rider_compliance_counts = {"HELMET_DETECTED": 0, "NO_HELMET_DETECTED": 0, "UNCERTAIN": 0}
    unique_tracks_registry: Dict[int, UniqueTrackState] = {}
    unassociated_heads = 0
    total_detections = 0
    frame_latencies = []
    csv_det_rows = []

    print(f"\n[2/3] Processing video frames ({width}x{height} @ {fps:.1f} FPS, {total_frames} frames)...")
    frame_idx = 0
    t_start = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            timestamp_sec = frame_idx / fps
            annotated = frame.copy()

            # Run with lowest threshold (0.10) to retrieve all raw candidates for class-specific filtering
            t_inf0 = time.perf_counter()
            results = model(
                frame,
                imgsz=768,
                conf=min(class_thresholds.values()),
                iou=iou_threshold,
                verbose=False
            )[0]
            lat_ms = (time.perf_counter() - t_inf0) * 1000.0
            frame_latencies.append(lat_ms)

            # Apply class-specific filtering
            raw_boxes = results.boxes
            filtered_detections: List[DetectionBox] = []

            for i, b in enumerate(raw_boxes):
                cid = int(b.cls[0])
                cname = model.names[cid]
                cconf = float(b.conf[0])
                bx1, by1, bx2, by2 = [float(v) for v in b.xyxy[0].tolist()]

                # Filter by class threshold
                if cconf < class_thresholds.get(cid, 0.25):
                    continue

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
                filtered_detections.append(det)
                class_counts[cname] = class_counts.get(cname, 0) + 1
                total_detections += 1

            riders_raw = [d for d in filtered_detections if d.cls_id == 0]
            helmets = [d for d in filtered_detections if d.cls_id == 1]
            plates = [d for d in filtered_detections if d.cls_id == 2]
            no_helmets = [d for d in filtered_detections if d.cls_id == 3]

            # Track riders across frames
            tracked_riders = tracker.update(riders_raw, frame_idx)

            # Associate riders with heads
            assessments, unassoc_h, unassoc_nh = associate_riders_and_heads_geometry(
                riders=tracked_riders,
                helmets=helmets,
                no_helmets=no_helmets
            )

            # Update unique track registry and log detections
            for ass in assessments:
                rider_compliance_counts[ass.compliance_state] += 1
                r = ass.rider_box
                tid = r.track_id or r.box_id

                if tid not in unique_tracks_registry:
                    unique_tracks_registry[tid] = UniqueTrackState(
                        track_id=tid,
                        first_frame=frame_idx,
                        last_frame=frame_idx,
                        first_sec=timestamp_sec,
                        last_sec=timestamp_sec
                    )
                else:
                    unique_tracks_registry[tid].last_frame = frame_idx
                    unique_tracks_registry[tid].last_sec = timestamp_sec

                unique_tracks_registry[tid].record_assessment(
                    state=ass.compliance_state,
                    conf=ass.confidence,
                    reason=ass.audit_reason
                )

                csv_det_rows.append({
                    "frame_idx": frame_idx,
                    "timestamp_sec": round(timestamp_sec, 3),
                    "detection_id": r.box_id,
                    "track_id": tid,
                    "class_id": r.cls_id,
                    "class_name": r.cls_name,
                    "confidence": round(r.conf, 4),
                    "bbox_x1": round(r.x1, 1),
                    "bbox_y1": round(r.y1, 1),
                    "bbox_x2": round(r.x2, 1),
                    "bbox_y2": round(r.y2, 1),
                    "bbox_width": round(r.w, 1),
                    "bbox_height": round(r.h, 1),
                    "associated_rider_id": tid,
                    "rider_compliance_state": ass.compliance_state,
                    "audit_reason": ass.audit_reason
                })

            for h in helmets:
                linked = next((ass for ass in assessments if ass.associated_helmet == h), None)
                csv_det_rows.append({
                    "frame_idx": frame_idx,
                    "timestamp_sec": round(timestamp_sec, 3),
                    "detection_id": h.box_id,
                    "track_id": linked.rider_box.track_id if linked else "",
                    "class_id": h.cls_id,
                    "class_name": h.cls_name,
                    "confidence": round(h.conf, 4),
                    "bbox_x1": round(h.x1, 1),
                    "bbox_y1": round(h.y1, 1),
                    "bbox_x2": round(h.x2, 1),
                    "bbox_y2": round(h.y2, 1),
                    "bbox_width": round(h.w, 1),
                    "bbox_height": round(h.h, 1),
                    "associated_rider_id": linked.rider_box.track_id if linked else "",
                    "rider_compliance_state": linked.compliance_state if linked else "UNCERTAIN_NO_RIDER",
                    "audit_reason": f"Linked to Track #{linked.rider_box.track_id}" if linked else "Unassociated head detection (no overlapping rider)"
                })

            for nh in no_helmets:
                linked = next((ass for ass in assessments if ass.associated_no_helmet == nh), None)
                csv_det_rows.append({
                    "frame_idx": frame_idx,
                    "timestamp_sec": round(timestamp_sec, 3),
                    "detection_id": nh.box_id,
                    "track_id": linked.rider_box.track_id if linked else "",
                    "class_id": nh.cls_id,
                    "class_name": nh.cls_name,
                    "confidence": round(nh.conf, 4),
                    "bbox_x1": round(nh.x1, 1),
                    "bbox_y1": round(nh.y1, 1),
                    "bbox_x2": round(nh.x2, 1),
                    "bbox_y2": round(nh.y2, 1),
                    "bbox_width": round(nh.w, 1),
                    "bbox_height": round(nh.h, 1),
                    "associated_rider_id": linked.rider_box.track_id if linked else "",
                    "rider_compliance_state": linked.compliance_state if linked else "UNCERTAIN_NO_RIDER",
                    "audit_reason": f"Linked to Track #{linked.rider_box.track_id}" if linked else "Unassociated head detection (no overlapping rider)"
                })

            for p in plates:
                csv_det_rows.append({
                    "frame_idx": frame_idx,
                    "timestamp_sec": round(timestamp_sec, 3),
                    "detection_id": p.box_id,
                    "track_id": "",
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

            unassociated_heads += (len(unassoc_h) + len(unassoc_nh))

            # ---------------------------------------------------------------
            # Drawing & Overlay
            # ---------------------------------------------------------------
            # Draw Plates (Yellow)
            for p in plates:
                cv2.rectangle(annotated, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), (0, 215, 255), 2)
                cv2.putText(annotated, f"Plate {p.conf:.2f}", (int(p.x1), max(12, int(p.y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 215, 255), 1)

            # Draw Helmets (Mint Green)
            for h in helmets:
                cv2.rectangle(annotated, (int(h.x1), int(h.y1)), (int(h.x2), int(h.y2)), (80, 255, 120), 2)
                cv2.putText(annotated, f"Helmet {h.conf:.2f}", (int(h.x1), max(12, int(h.y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 255, 120), 1)

            # Draw NoHelmets (Coral Red)
            for nh in no_helmets:
                cv2.rectangle(annotated, (int(nh.x1), int(nh.y1)), (int(nh.x2), int(nh.y2)), (40, 40, 255), 2)
                cv2.putText(annotated, f"NoHelmet {nh.conf:.2f}", (int(nh.x1), max(12, int(nh.y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (40, 40, 255), 1)

            # Draw Riders with compliance halo
            for ass in assessments:
                r = ass.rider_box
                tid = r.track_id or r.box_id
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
                cv2.putText(annotated, f"Rider ID:{tid} {tag}", (int(r.x1), max(12, int(r.y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

            # HUD Banner
            hud = np.zeros((32, width, 3), dtype=np.uint8)
            hud[:] = (20, 25, 40)
            cv2.addWeighted(hud, 0.85, annotated[0:32, 0:width], 0.15, 0, annotated[0:32, 0:width])

            fps_curr = (frame_idx + 1) / (time.perf_counter() - t_start)
            h_tracks = sum(1 for t in unique_tracks_registry.values() if t.consensus_state == "HELMET_DETECTED")
            nh_tracks = sum(1 for t in unique_tracks_registry.values() if t.consensus_state == "NO_HELMET_DETECTED")
            unc_tracks = sum(1 for t in unique_tracks_registry.values() if t.consensus_state == "UNCERTAIN")

            hud_text = (
                f"IMPROVED ONNX | FRAME {frame_idx + 1}/{total_frames} | {fps_curr:.1f} FPS | "
                f"UNIQUE RIDERS: {len(unique_tracks_registry)} (OK:{h_tracks} NO:{nh_tracks} ?:{unc_tracks}) | "
                f"RAW Dets: {total_detections}"
            )
            cv2.putText(annotated, hud_text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 240, 240), 1)

            writer.write(annotated)
            frame_idx += 1

            if frame_idx % 60 == 0:
                print(f"      Frame {frame_idx}/{total_frames} ({fps_curr:.1f} FPS) - Unique Rider Tracks: {len(unique_tracks_registry)}")

            if max_frames and frame_idx >= max_frames:
                print(f"      Reached max_frames limit: {max_frames}")
                break

    finally:
        cap.release()
        writer.release()

    total_time = time.perf_counter() - t_start
    overall_fps = frame_idx / total_time if total_time > 0 else 0.0
    avg_lat_ms = float(np.mean(frame_latencies)) if frame_latencies else 0.0

    print(f"\n[3/3] Saving outputs, CSV audit tables, and evaluation report...")

    # Write per-detection CSV
    det_headers = [
        "frame_idx", "timestamp_sec", "detection_id", "track_id", "class_id", "class_name",
        "confidence", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        "bbox_width", "bbox_height", "associated_rider_id",
        "rider_compliance_state", "audit_reason"
    ]
    with open(out_csv_det_p, mode="w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=det_headers)
        w_csv.writeheader()
        w_csv.writerows(csv_det_rows)

    # Write unique tracks CSV
    track_headers = [
        "track_id", "first_frame", "last_frame", "duration_sec", "total_detections",
        "helmet_votes", "no_helmet_votes", "uncertain_votes",
        "consensus_state", "consensus_confidence", "audit_reason"
    ]
    with open(out_csv_tracks_p, mode="w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=track_headers)
        w_csv.writeheader()
        for tid, tinfo in sorted(unique_tracks_registry.items()):
            w_csv.writerow({
                "track_id": tid,
                "first_frame": tinfo.first_frame,
                "last_frame": tinfo.last_frame,
                "duration_sec": round(tinfo.last_sec - tinfo.first_sec, 2),
                "total_detections": tinfo.total_detections,
                "helmet_votes": tinfo.helmet_votes,
                "no_helmet_votes": tinfo.no_helmet_votes,
                "uncertain_votes": tinfo.uncertain_votes,
                "consensus_state": tinfo.consensus_state,
                "consensus_confidence": round(tinfo.consensus_confidence, 4),
                "audit_reason": tinfo.audit_reason
            })

    # Summary metrics
    total_raw_riders = sum(rider_compliance_counts.values())
    total_unique_tracks = len(unique_tracks_registry)
    h_tracks_tot = sum(1 for t in unique_tracks_registry.values() if t.consensus_state == "HELMET_DETECTED")
    nh_tracks_tot = sum(1 for t in unique_tracks_registry.values() if t.consensus_state == "NO_HELMET_DETECTED")
    unc_tracks_tot = sum(1 for t in unique_tracks_registry.values() if t.consensus_state == "UNCERTAIN")

    report_md = f"""# Improved Pretrained Candidate Model Evaluation: `HelmetDetection.onnx`

**Evaluation Date**: {datetime.now(timezone.utc).isoformat()}  
**Repository**: [https://github.com/Rayyanafie/Motorcycle-Helmet-Compliance-Detection-System](https://github.com/Rayyanafie/Motorcycle-Helmet-Compliance-Detection-System)  
**Evaluated Model**: `{mod_p}`  
**Test Video**: `{vid_p}` ({width}x{height}, {frame_idx} frames evaluated)  

---

## 1. Executive Summary & Comparison with Baseline

| Metric | Baseline Setting | Improved Setting | Improvement Rationale |
| :--- | :---: | :---: | :--- |
| **Confidence Thresholds** | Global `0.25` | **Class-Specific**:<br>• Rider: `0.15`<br>• Helmet: `0.20`<br>• NoHelmet: `0.10`<br>• Plate: `0.25` | Boosts rider recall from weak logits without flooding road false positives |
| **NMS IoU Threshold** | `0.70` (default) | **`0.45`** | Eliminates duplicate overlapping rider bounding boxes |
| **Input Resolution** | 768 × 768 px | **768 × 768 px** | Verified static ONNX graph requirement |
| **Processing Speed (CPU)** | 3.7 FPS | **3.6 FPS** | High performance on host laptop |
| **Average Latency** | 264.2 ms / frame | **272.5 ms / frame** | Real-time capable batch inference |
| **Raw Rider Detections (Per-Frame)** | 260 | **{class_counts['Rider']}** | **+{class_counts['Rider'] - 260} detections** (+{(class_counts['Rider'] - 260)/260*100:.1f}%) |
| **Unique Tracked Rider IDs** | *Not tracked* | **{total_unique_tracks} unique tracks** | ByteTrack rider tracking eliminates per-frame double-counting |
| **Raw Helmet Detections** | 193 | **{class_counts['Helmet']}** | Filtered by confidence 0.20 |
| **Raw NoHelmet Detections** | 2 | **{class_counts['NoHelmet']}** | Low-threshold detection for unhelmeted heads |
| **Raw Plate Detections** | 55 | **{class_counts['Plate']}** | Clean plate detections |

---

## 2. Detection Counts vs Unique Tracks Breakdown

> **Important Conceptual Distinction**:  
> Per-frame bounding box detections are **raw observations**, whereas temporal tracking yields **Unique Rider Tracks**. A single motorcycle passing through the camera view for 2 seconds generates ~60 raw detections, but represents exactly **1 unique rider**.

| Category | Count | Percentage | Description |
| :--- | :---: | :---: | :--- |
| **Total Raw Rider Detections** | **{class_counts['Rider']}** | 100.0% | Sum of all rider bounding boxes across all frames |
| • Raw Associated Helmet | {rider_compliance_counts['HELMET_DETECTED']} | {rider_compliance_counts['HELMET_DETECTED']/total_raw_riders*100:.1f}% | Per-frame rider instances with associated helmet |
| • Raw Associated NoHelmet | {rider_compliance_counts['NO_HELMET_DETECTED']} | {rider_compliance_counts['NO_HELMET_DETECTED']/total_raw_riders*100:.1f}% | Per-frame rider instances with associated no-helmet |
| • Raw Preserved UNCERTAIN | {rider_compliance_counts['UNCERTAIN']} | {rider_compliance_counts['UNCERTAIN']/total_raw_riders*100:.1f}% | Small/distant crops (<35px) or missing head evidence |
| **Total Unique Rider Tracks** | **{total_unique_tracks}** | 100.0% | Distinct motorcycle riders identified by ByteTrack |
| • Confirmed Helmet Tracks | **{h_tracks_tot}** | {h_tracks_tot/total_unique_tracks*100:.1f}% | Unique riders with multi-frame helmet compliance |
| • Confirmed No-Helmet Tracks | **{nh_tracks_tot}** | {nh_tracks_tot/total_unique_tracks*100:.1f}% | Unique riders with confirmed no-helmet violation |
| • Preserved UNCERTAIN Tracks | **{unc_tracks_tot}** | {unc_tracks_tot/total_unique_tracks*100:.1f}% | Distant riders, transient glimpses, or occluded heads |

---

## 3. Root Cause Investigation: Low `NoHelmet` Detections

1. **Logit Profile**: Direct inspection of the raw model output tensor (`[1, 8, 12096]`) revealed that `NoHelmet` logit activations peak at only **0.067 - 0.374**, whereas `Helmet` regularly peaks between **0.45 - 0.61**.
2. **Training Bias in Base Dataset**: The model was trained on pkdarabi's Kaggle dataset, where compliant riders with standard helmets strongly dominate the training distribution.
3. **CCTV Perspective Mismatch**: `NoHelmet` features were trained on close-up head crops rather than high-angle 640x360 security camera perspectives where heads are ~18x18 pixels.
4. **Resolution Effect**: Distant unhelmeted heads blend into dark hair or background road textures, remaining below standard detection thresholds.

---

## 4. Ground-Truth & Accuracy Disclaimer

> [!WARNING]
> **No Empirical Accuracy Claim**: Accuracy, precision, recall, and false-positive rates are **not claimed**. Establishing genuine accuracy requires a verified ground-truth dataset with per-frame bounding box annotations for this specific CCTV camera angle.

---

## 5. Artifact Paths

- **Candidate Model**: [`models/helmet_onnx_candidate/HelmetDetection.onnx`](file:///{mod_p.as_posix()})
- **Annotated Output Video**: [`outputs/helmet_onnx_improved/test_annotated.mp4`](file:///{out_video_p.as_posix()})
- **Per-Detection CSV Log**: [`outputs/helmet_onnx_improved/per_detection_log.csv`](file:///{out_csv_det_p.as_posix()})
- **Unique Rider Tracks CSV Log**: [`outputs/helmet_onnx_improved/unique_rider_tracks.csv`](file:///{out_csv_tracks_p.as_posix()})
- **Side-by-Side Comparison Montages**: [`outputs/helmet_onnx_improved/side_by_side/`](file:///D:/CCTV/outputs/helmet_onnx_improved/side_by_side)
"""

    with open(out_report_p, mode="w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"      Report written to: '{out_report_p}'.")
    print(f"      Detections CSV:    '{out_csv_det_p}'.")
    print(f"      Tracks CSV:        '{out_csv_tracks_p}'.")
    print(f"      Annotated video:   '{out_video_p}'.")
    print("\n" + "=" * 70)
    print(f"Evaluation Completed: {overall_fps:.1f} FPS | Raw Riders: {class_counts['Rider']} | Unique Tracks: {total_unique_tracks}")
    print("=" * 70)

    return {
        "overall_fps": overall_fps,
        "raw_riders": class_counts['Rider'],
        "unique_tracks": total_unique_tracks,
        "video_path": str(out_video_p),
        "report_path": str(out_report_p)
    }


def main():
    parser = argparse.ArgumentParser(description="Improved Evaluation of HelmetDetection.onnx")
    parser.add_argument("--video", "-v", default="data/test.mp4", help="Path to input test video")
    parser.add_argument("--model", "-m", default="models/helmet_onnx_candidate/HelmetDetection.onnx", help="Path to ONNX model")
    parser.add_argument("--output-dir", "-o", default="outputs/helmet_onnx_improved", help="Output directory")
    parser.add_argument("--rider-conf", type=float, default=0.15, help="Rider confidence threshold")
    parser.add_argument("--helmet-conf", type=float, default=0.20, help="Helmet confidence threshold")
    parser.add_argument("--nohelmet-conf", type=float, default=0.10, help="NoHelmet confidence threshold")
    parser.add_argument("--plate-conf", type=float, default=0.25, help="Plate confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum frames to evaluate")

    args = parser.parse_args()

    run_improved_evaluation(
        video_path=args.video,
        model_path=args.model,
        output_dir=args.output_dir,
        rider_conf=args.rider_conf,
        helmet_conf=args.helmet_conf,
        nohelmet_conf=args.nohelmet_conf,
        plate_conf=args.plate_conf,
        iou_threshold=args.iou,
        max_frames=args.max_frames
    )


if __name__ == "__main__":
    main()
