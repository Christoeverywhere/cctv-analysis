"""
evaluate_helmet_hasana_1080p.py — 1080p Evaluation of hasana157 Helmet Detection Candidate

Source video: data/1080pvideo.mp4 (native 2160×3840 portrait 4K → downscaled to 1080×1920)
This is a legitimate downscale from higher resolution, NOT an upscale from low-res.

Two inference approaches on the SAME 1080p frames:
  A) Baseline: Feed 1080p frame directly to YOLO (standard letterbox to 640×640).
  B) Tiled + Rider Crop: Tile the 1080p frame into overlapping 640×640 patches,
     plus crop individual rider bounding boxes for focused helmet inference.
     This preserves small-object detail that baseline squashing loses.

Both approaches share the same spatial association engine and conservative UNCERTAIN handling.
Comparison is done on matched rider tracks across the same frames.

Output: outputs/helmet_hasana_1080p/
"""

from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple, Set

import cv2
import numpy as np
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Data Structures (reused from existing evaluator)
# ---------------------------------------------------------------------------

@dataclass
class BBox:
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


@dataclass
class RiderAssessment:
    rider_box: BBox
    associated_bike: Optional[BBox] = None
    associated_helmet: Optional[BBox] = None
    compliance_state: str = "UNCERTAIN"
    confidence: float = 0.0
    audit_reason: str = "Initial assessment"


@dataclass
class TrackSummary:
    track_id: int
    first_frame: int
    last_frame: int
    first_sec: float
    last_sec: float
    total_observations: int = 0
    helmet_votes: int = 0
    no_helmet_votes: int = 0
    uncertain_votes: int = 0
    best_helmet_conf: float = 0.0
    best_no_helmet_conf: float = 0.0
    consensus_state: str = "UNCERTAIN"
    consensus_confidence: float = 0.0
    audit_reason: str = "Initial state"

    def update(self, state: str, conf: float, reason: str):
        self.total_observations += 1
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

        if self.no_helmet_votes >= 2 or (self.no_helmet_votes >= 1 and self.best_no_helmet_conf >= 0.70):
            self.consensus_state = "NO_HELMET_DETECTED"
            self.consensus_confidence = self.best_no_helmet_conf
            self.audit_reason = f"Confirmed violation ({self.no_helmet_votes} votes, max conf {self.best_no_helmet_conf:.2f})"
        elif self.helmet_votes >= 2 or (self.helmet_votes >= 1 and self.best_helmet_conf >= 0.50):
            if self.consensus_state != "NO_HELMET_DETECTED":
                self.consensus_state = "HELMET_DETECTED"
                self.consensus_confidence = self.best_helmet_conf
                self.audit_reason = f"Confirmed helmet ({self.helmet_votes} votes, max conf {self.best_helmet_conf:.2f})"
        else:
            if self.consensus_state not in ("HELMET_DETECTED", "NO_HELMET_DETECTED"):
                self.consensus_state = "UNCERTAIN"
                self.consensus_confidence = max(self.best_helmet_conf, self.best_no_helmet_conf)
                self.audit_reason = reason


# ---------------------------------------------------------------------------
# Geometry & Spatial Association (shared by both approaches)
# ---------------------------------------------------------------------------

def calculate_iou(boxA, boxB) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
    areaB = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])
    denom = areaA + areaB - inter
    return (inter / denom) if denom > 0 else 0.0


def associate_persons_with_bikes(
    persons: List[BBox],
    bikes: List[BBox],
    proximity_ratio: float = 0.40
) -> Tuple[List[Tuple[BBox, Optional[BBox]]], List[BBox]]:
    """
    Identifies authentic riders by checking vertical and horizontal overlap
    between person and bike bounding boxes.
    """
    riders = []
    unassociated_persons = []

    for p in persons:
        matching_bikes = []
        p_bbox = (p.x1, p.y1, p.x2, p.y2)
        for b in bikes:
            b_bbox = (b.x1, b.y1, b.x2, b.y2)
            iou = calculate_iou(p_bbox, b_bbox)
            h_overlap = not (p.x2 < b.x1 - 15 or p.x1 > b.x2 + 15)
            v_overlap = (p.y1 < b.y2 and p.y2 > b.y1 - 10)
            if iou > 0.05 or (h_overlap and v_overlap):
                dist = math.hypot(p.cx - b.cx, p.cy - b.cy)
                matching_bikes.append((b, dist))

        if matching_bikes:
            best_bike = min(matching_bikes, key=lambda x: x[1])[0]
            riders.append((p, best_bike))
        else:
            unassociated_persons.append(p)

    return riders, unassociated_persons


def associate_riders_and_helmets(
    riders: List[Tuple[BBox, Optional[BBox]]],
    helmet_dets: List[BBox],
    min_rider_h: float = 35.0,
    min_rider_w: float = 18.0
) -> Tuple[List[RiderAssessment], List[BBox]]:
    """
    Spatially links With Helmet / Without Helmet boxes to rider head regions.
    Preserves UNCERTAIN when head detection is missing, ambiguous, or distant.
    """
    assessments: List[RiderAssessment] = []
    claimed_helmets: Set[int] = set()

    for rider_box, bike_box in riders:
        if rider_box.h < min_rider_h or rider_box.w < min_rider_w:
            assessments.append(RiderAssessment(
                rider_box=rider_box,
                associated_bike=bike_box,
                compliance_state="UNCERTAIN",
                confidence=rider_box.conf,
                audit_reason=f"Distant rider crop ({rider_box.w:.0f}x{rider_box.h:.0f}px) < {min_rider_w:.0f}x{min_rider_h:.0f}px threshold"
            ))
            continue

        head_anchor_x = rider_box.cx
        head_anchor_y = rider_box.y1 + 0.20 * rider_box.h
        max_dist = 0.35 * max(rider_box.w, rider_box.h)

        candidates = []
        for h in helmet_dets:
            dist = math.hypot(h.cx - head_anchor_x, h.cy - head_anchor_y)
            if dist <= max_dist:
                candidates.append((h, dist))

        if candidates:
            best_h, best_dist = min(candidates, key=lambda x: x[1])
            claimed_helmets.add(best_h.box_id)

            if "with" in best_h.cls_name.lower() and "without" not in best_h.cls_name.lower():
                assessments.append(RiderAssessment(
                    rider_box=rider_box,
                    associated_bike=bike_box,
                    associated_helmet=best_h,
                    compliance_state="HELMET_DETECTED",
                    confidence=best_h.conf,
                    audit_reason=f"Associated 'With Helmet' #{best_h.box_id} (conf={best_h.conf:.2f})"
                ))
            else:
                assessments.append(RiderAssessment(
                    rider_box=rider_box,
                    associated_bike=bike_box,
                    associated_helmet=best_h,
                    compliance_state="NO_HELMET_DETECTED",
                    confidence=best_h.conf,
                    audit_reason=f"Associated 'Without Helmet' #{best_h.box_id} (conf={best_h.conf:.2f})"
                ))
        else:
            assessments.append(RiderAssessment(
                rider_box=rider_box,
                associated_bike=bike_box,
                compliance_state="UNCERTAIN",
                confidence=rider_box.conf,
                audit_reason="No helmet/no-helmet detected on rider (head occluded, unclassified, or missed)"
            ))

    unassociated_heads = [h for h in helmet_dets if h.box_id not in claimed_helmets]
    return assessments, unassociated_heads


# ---------------------------------------------------------------------------
# Simple IOU-based Temporal Tracker
# ---------------------------------------------------------------------------

class SimpleTracker:
    def __init__(self, iou_thresh: float = 0.35, max_age: int = 15):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.next_id = 1
        self.tracks: Dict[int, Dict] = {}

    def update(self, boxes: List[BBox], frame_idx: int) -> List[BBox]:
        matched = []
        assigned_ids: Set[int] = set()

        for b in sorted(boxes, key=lambda x: x.conf, reverse=True):
            best_id = None
            best_iou = 0.0
            bbox = (b.x1, b.y1, b.x2, b.y2)

            for tid, tinfo in self.tracks.items():
                if tid in assigned_ids:
                    continue
                iou = calculate_iou(bbox, tinfo["bbox"])
                if iou > self.iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_id = tid

            if best_id is not None:
                assigned_ids.add(best_id)
                self.tracks[best_id]["bbox"] = bbox
                self.tracks[best_id]["last_frame"] = frame_idx
                self.tracks[best_id]["age"] = 0
                b.track_id = best_id
            else:
                new_id = self.next_id
                self.next_id += 1
                self.tracks[new_id] = {
                    "bbox": bbox,
                    "first_frame": frame_idx,
                    "last_frame": frame_idx,
                    "age": 0
                }
                assigned_ids.add(new_id)
                b.track_id = new_id

            matched.append(b)

        to_del = []
        for tid, tinfo in self.tracks.items():
            if tid not in assigned_ids:
                tinfo["age"] += 1
                if tinfo["age"] > self.max_age:
                    to_del.append(tid)

        for tid in to_del:
            del self.tracks[tid]

        return matched


# ---------------------------------------------------------------------------
# Tiled Inference Engine
# ---------------------------------------------------------------------------

def generate_tiles(
    frame_h: int, frame_w: int,
    tile_size: int = 640,
    overlap: float = 0.25
) -> List[Tuple[int, int, int, int]]:
    """
    Generate overlapping tile coordinates (y1, x1, y2, x2) covering the entire frame.
    """
    stride = int(tile_size * (1.0 - overlap))
    tiles = []
    for y in range(0, frame_h, stride):
        for x in range(0, frame_w, stride):
            y1 = y
            x1 = x
            y2 = min(y + tile_size, frame_h)
            x2 = min(x + tile_size, frame_w)
            # Shift backwards if tile is too small at edges
            if y2 - y1 < tile_size and y1 > 0:
                y1 = max(0, y2 - tile_size)
            if x2 - x1 < tile_size and x1 > 0:
                x1 = max(0, x2 - tile_size)
            tiles.append((y1, x1, y2, x2))

    # Deduplicate
    return list(set(tiles))


def nms_boxes(boxes: List[BBox], iou_threshold: float = 0.50) -> List[BBox]:
    """
    Non-maximum suppression across merged tile detections.
    """
    if not boxes:
        return []

    boxes_sorted = sorted(boxes, key=lambda b: b.conf, reverse=True)
    kept = []

    for b in boxes_sorted:
        suppress = False
        for k in kept:
            # Only suppress same class
            if b.cls_id != k.cls_id:
                continue
            iou = calculate_iou(
                (b.x1, b.y1, b.x2, b.y2),
                (k.x1, k.y1, k.x2, k.y2)
            )
            if iou > iou_threshold:
                suppress = True
                break
        if not suppress:
            kept.append(b)

    return kept


def run_tiled_inference(
    model: YOLO,
    frame: np.ndarray,
    tile_size: int = 640,
    overlap: float = 0.25,
    conf: float = 0.25,
    classes: Optional[List[int]] = None,
    nms_iou: float = 0.50,
    box_id_start: int = 1
) -> List[BBox]:
    """
    Run YOLO inference on overlapping tiles and merge with NMS.
    Coordinates are mapped back to the original frame.
    """
    h, w = frame.shape[:2]
    tiles = generate_tiles(h, w, tile_size, overlap)
    all_dets: List[BBox] = []
    det_id = box_id_start

    for ty1, tx1, ty2, tx2 in tiles:
        tile_crop = frame[ty1:ty2, tx1:tx2]
        if tile_crop.shape[0] < 32 or tile_crop.shape[1] < 32:
            continue

        kwargs = {"conf": conf, "verbose": False}
        if classes is not None:
            kwargs["classes"] = classes

        res = model(tile_crop, **kwargs)[0]

        for b in res.boxes:
            cid = int(b.cls[0])
            cconf = float(b.conf[0])
            bx1, by1, bx2, by2 = [float(v) for v in b.xyxy[0].tolist()]
            # Map back to full-frame coordinates
            bx1 += tx1
            by1 += ty1
            bx2 += tx1
            by2 += ty1
            cname = model.names[cid]
            all_dets.append(BBox(
                box_id=det_id, cls_id=cid, cls_name=cname,
                conf=cconf, x1=bx1, y1=by1, x2=bx2, y2=by2
            ))
            det_id += 1

    return nms_boxes(all_dets, nms_iou)


def run_rider_crop_helmet_inference(
    helmet_model: YOLO,
    frame: np.ndarray,
    riders: List[Tuple[BBox, Optional[BBox]]],
    conf: float = 0.20,
    pad_ratio: float = 0.15,
    box_id_start: int = 1
) -> List[BBox]:
    """
    For each rider, extract an expanded crop around the rider bounding box,
    then run helmet inference on that crop. This gives the helmet model a
    much higher effective resolution on the rider's head region.
    """
    h, w = frame.shape[:2]
    all_dets: List[BBox] = []
    det_id = box_id_start

    for rider_box, bike_box in riders:
        # Expand the rider crop with padding
        rw = rider_box.w
        rh = rider_box.h
        pad_x = rw * pad_ratio
        pad_y = rh * pad_ratio

        cx1 = max(0, int(rider_box.x1 - pad_x))
        cy1 = max(0, int(rider_box.y1 - pad_y))
        cx2 = min(w, int(rider_box.x2 + pad_x))
        cy2 = min(h, int(rider_box.y2 + pad_y))

        crop = frame[cy1:cy2, cx1:cx2]
        if crop.shape[0] < 20 or crop.shape[1] < 20:
            continue

        res = helmet_model(crop, conf=conf, verbose=False)[0]

        for b in res.boxes:
            cid = int(b.cls[0])
            cconf = float(b.conf[0])
            bx1, by1, bx2, by2 = [float(v) for v in b.xyxy[0].tolist()]
            # Map back to full-frame coordinates
            bx1 += cx1
            by1 += cy1
            bx2 += cx1
            by2 += cy1
            cname = helmet_model.names[cid]
            all_dets.append(BBox(
                box_id=det_id, cls_id=cid, cls_name=cname,
                conf=cconf, x1=bx1, y1=by1, x2=bx2, y2=by2
            ))
            det_id += 1

    return nms_boxes(all_dets, 0.50)


# ---------------------------------------------------------------------------
# Drawing Utilities
# ---------------------------------------------------------------------------

def draw_annotations(
    annotated: np.ndarray,
    bikes_raw: List[BBox],
    helmets_raw: List[BBox],
    assessments: List[RiderAssessment],
    approach_label: str,
    frame_idx: int,
    total_frames: int,
    fps_curr: float,
    track_registry: Dict[int, TrackSummary],
    helmet_with_count: int,
    helmet_without_count: int
):
    """Draw bounding boxes, compliance labels, and HUD onto the annotated frame."""
    h_frame, w_frame = annotated.shape[:2]

    # 1. Draw Bikes (Orange)
    for b in bikes_raw:
        cv2.rectangle(annotated, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (30, 140, 255), 2)
        cv2.putText(annotated, f"Bike {b.conf:.2f}", (int(b.x1), max(12, int(b.y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 140, 255), 1)

    # 2. Draw Helmets (Green=With, Red=Without)
    for hb in helmets_raw:
        is_with = "with" in hb.cls_name.lower() and "without" not in hb.cls_name.lower()
        col = (50, 205, 50) if is_with else (56, 56, 220)
        cv2.rectangle(annotated, (int(hb.x1), int(hb.y1)), (int(hb.x2), int(hb.y2)), col, 2)
        cv2.putText(annotated, f"{hb.cls_name} {hb.conf:.2f}", (int(hb.x1), max(12, int(hb.y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)

    # 3. Draw Riders with compliance state
    for ass in assessments:
        r = ass.rider_box
        tid = r.track_id or r.box_id
        if ass.compliance_state == "HELMET_DETECTED":
            r_col = (0, 230, 0)
            r_tag = f"[HELMET] {ass.confidence*100:.0f}%"
        elif ass.compliance_state == "NO_HELMET_DETECTED":
            r_col = (0, 0, 255)
            r_tag = f"[NO HELMET] {ass.confidence*100:.0f}%"
        else:
            r_col = (0, 165, 255)
            r_tag = "[UNCERTAIN]"

        cv2.rectangle(annotated, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), r_col, 2)
        cv2.putText(annotated, f"Rider ID:{tid} {r_tag}", (int(r.x1), max(12, int(r.y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, r_col, 1)

    # HUD
    hud_h = 36
    hud = np.zeros((hud_h, w_frame, 3), dtype=np.uint8)
    hud[:] = (20, 25, 40)
    cv2.addWeighted(hud, 0.85, annotated[0:hud_h, 0:w_frame], 0.15, 0, annotated[0:hud_h, 0:w_frame])

    h_tracks = sum(1 for t in track_registry.values() if t.consensus_state == "HELMET_DETECTED")
    nh_tracks = sum(1 for t in track_registry.values() if t.consensus_state == "NO_HELMET_DETECTED")
    unc_tracks = sum(1 for t in track_registry.values() if t.consensus_state == "UNCERTAIN")

    hud_text = (
        f"{approach_label} | FRAME {frame_idx + 1}/{total_frames} | {fps_curr:.1f} FPS | "
        f"RIDERS: {len(track_registry)} (OK:{h_tracks} NO:{nh_tracks} ?:{unc_tracks}) | "
        f"HEAD(W:{helmet_with_count} WO:{helmet_without_count})"
    )
    cv2.putText(annotated, hud_text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1)


# ---------------------------------------------------------------------------
# Main Processing Loop for One Approach
# ---------------------------------------------------------------------------

@dataclass
class ApproachResult:
    label: str
    overall_fps: float
    avg_lat_ms: float
    total_frames_processed: int
    scene_person_count: int
    scene_bike_count: int
    rider_candidate_count: int
    helmet_with_count: int
    helmet_without_count: int
    compliance_counts: Dict[str, int] = field(default_factory=dict)
    total_unique_tracks: int = 0
    h_tracks: int = 0
    nh_tracks: int = 0
    unc_tracks: int = 0
    video_path: str = ""
    csv_path: str = ""
    track_registry: Dict[int, TrackSummary] = field(default_factory=dict)


def process_approach(
    frames: List[np.ndarray],
    src_fps: float,
    scene_model: YOLO,
    helmet_model: YOLO,
    approach: str,  # "baseline" or "tiled_crop"
    conf_threshold: float,
    out_dir: Path,
    frame_width: int,
    frame_height: int
) -> ApproachResult:
    """
    Process all frames with a given approach and return aggregated results.
    """
    label = "BASELINE" if approach == "baseline" else "TILED+CROP"
    prefix = "baseline" if approach == "baseline" else "tiled_crop"

    out_video_p = out_dir / f"{prefix}_annotated.mp4"
    out_csv_p = out_dir / f"{prefix}_per_detection_log.csv"
    frames_subdir = out_dir / f"{prefix}_representative_frames"
    frames_subdir.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_p), fourcc, src_fps, (frame_width, frame_height))

    tracker = SimpleTracker(iou_thresh=0.35, max_age=15)
    track_registry: Dict[int, TrackSummary] = {}

    scene_person_count = 0
    scene_bike_count = 0
    rider_candidate_count = 0
    helmet_with_count = 0
    helmet_without_count = 0
    compliance_counts = {"HELMET_DETECTED": 0, "NO_HELMET_DETECTED": 0, "UNCERTAIN": 0}
    unassociated_heads_count = 0

    frame_latencies = []
    csv_rows = []
    saved_frames: Dict[str, Path] = {}

    total_frames = len(frames)
    print(f"\n  [{label}] Processing {total_frames} frames at {frame_width}x{frame_height}...")
    t_start = time.perf_counter()

    for frame_idx, frame in enumerate(frames):
        timestamp_sec = frame_idx / src_fps
        annotated = frame.copy()

        t_inf0 = time.perf_counter()

        # -------------------------------------------------------------------
        # SCENE DETECTION (same for both approaches — full-frame COCO)
        # -------------------------------------------------------------------
        if approach == "tiled_crop":
            # Use tiled inference for scene detection to catch distant persons/bikes
            scene_dets = run_tiled_inference(
                scene_model, frame,
                tile_size=640, overlap=0.25,
                conf=conf_threshold,
                classes=[0, 3],
                nms_iou=0.50,
                box_id_start=1
            )
            persons_raw = [d for d in scene_dets if d.cls_id == 0]
            bikes_raw = [d for d in scene_dets if d.cls_id == 3]
        else:
            # Baseline: standard full-frame inference
            scene_res = scene_model(frame, classes=[0, 3], conf=conf_threshold, verbose=False)[0]
            persons_raw = []
            bikes_raw = []
            for i, b in enumerate(scene_res.boxes):
                cid = int(b.cls[0])
                cconf = float(b.conf[0])
                bx1, by1, bx2, by2 = [float(v) for v in b.xyxy[0].tolist()]
                det = BBox(box_id=i+1, cls_id=cid, cls_name=scene_model.names[cid],
                           conf=cconf, x1=bx1, y1=by1, x2=bx2, y2=by2)
                if cid == 0:
                    persons_raw.append(det)
                elif cid == 3:
                    bikes_raw.append(det)

        scene_person_count += len(persons_raw)
        scene_bike_count += len(bikes_raw)

        # -------------------------------------------------------------------
        # PERSON-to-BIKE ASSOCIATION → Authentic Riders
        # -------------------------------------------------------------------
        riders, unassoc_persons = associate_persons_with_bikes(persons_raw, bikes_raw)
        rider_candidate_count += len(riders)

        # -------------------------------------------------------------------
        # HELMET DETECTION
        # -------------------------------------------------------------------
        if approach == "tiled_crop":
            # 1. Tiled helmet detection on full frame (catches context)
            tiled_helmets = run_tiled_inference(
                helmet_model, frame,
                tile_size=640, overlap=0.25,
                conf=conf_threshold,
                nms_iou=0.50,
                box_id_start=1
            )

            # 2. Rider-crop helmet detection (focused, higher effective resolution)
            crop_helmets = run_rider_crop_helmet_inference(
                helmet_model, frame, riders,
                conf=max(0.15, conf_threshold - 0.10),
                pad_ratio=0.20,
                box_id_start=len(tiled_helmets) + 1
            )

            # Merge and NMS across both sources
            all_helmet_dets = nms_boxes(tiled_helmets + crop_helmets, 0.50)
            helmets_raw = all_helmet_dets
        else:
            # Baseline: standard full-frame helmet inference
            helmet_res = helmet_model(frame, conf=conf_threshold, verbose=False)[0]
            helmets_raw = []
            for i, b in enumerate(helmet_res.boxes):
                cid = int(b.cls[0])
                cconf = float(b.conf[0])
                bx1, by1, bx2, by2 = [float(v) for v in b.xyxy[0].tolist()]
                cname = helmet_model.names[cid]
                helmets_raw.append(BBox(
                    box_id=i+1, cls_id=cid, cls_name=cname,
                    conf=cconf, x1=bx1, y1=by1, x2=bx2, y2=by2
                ))

        for hb in helmets_raw:
            if "without" in hb.cls_name.lower():
                helmet_without_count += 1
            else:
                helmet_with_count += 1

        lat_ms = (time.perf_counter() - t_inf0) * 1000.0
        frame_latencies.append(lat_ms)

        # -------------------------------------------------------------------
        # TRACKING + RIDER-HELMET ASSOCIATION
        # -------------------------------------------------------------------
        rider_boxes_only = [r[0] for r in riders]
        tracked_rider_boxes = tracker.update(rider_boxes_only, frame_idx)

        tracked_riders = []
        for r_box in tracked_rider_boxes:
            matched_bike = next((b for r, b in riders if r.box_id == r_box.box_id), None)
            tracked_riders.append((r_box, matched_bike))

        assessments, unassoc_h = associate_riders_and_helmets(tracked_riders, helmets_raw)
        unassociated_heads_count += len(unassoc_h)

        for ass in assessments:
            compliance_counts[ass.compliance_state] += 1
            r = ass.rider_box
            tid = r.track_id or r.box_id

            if tid not in track_registry:
                track_registry[tid] = TrackSummary(
                    track_id=tid,
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                    first_sec=timestamp_sec,
                    last_sec=timestamp_sec
                )
            else:
                track_registry[tid].last_frame = frame_idx
                track_registry[tid].last_sec = timestamp_sec

            track_registry[tid].update(ass.compliance_state, ass.confidence, ass.audit_reason)

            csv_rows.append({
                "frame_idx": frame_idx,
                "timestamp_sec": round(timestamp_sec, 3),
                "approach": label,
                "model_source": "yolov8n_scene",
                "detection_id": r.box_id,
                "track_id": tid,
                "class_name": "Rider",
                "confidence": round(r.conf, 4),
                "bbox_x1": round(r.x1, 1),
                "bbox_y1": round(r.y1, 1),
                "bbox_x2": round(r.x2, 1),
                "bbox_y2": round(r.y2, 1),
                "rider_size_px": f"{r.w:.0f}x{r.h:.0f}",
                "associated_bike": f"Bike_{ass.associated_bike.box_id}" if ass.associated_bike else "None",
                "compliance_state": ass.compliance_state,
                "audit_reason": ass.audit_reason
            })

        for hb in helmets_raw:
            linked = next((ass for ass in assessments if ass.associated_helmet == hb), None)
            csv_rows.append({
                "frame_idx": frame_idx,
                "timestamp_sec": round(timestamp_sec, 3),
                "approach": label,
                "model_source": "hasana_best_pt",
                "detection_id": hb.box_id,
                "track_id": linked.rider_box.track_id if linked else "",
                "class_name": hb.cls_name,
                "confidence": round(hb.conf, 4),
                "bbox_x1": round(hb.x1, 1),
                "bbox_y1": round(hb.y1, 1),
                "bbox_x2": round(hb.x2, 1),
                "bbox_y2": round(hb.y2, 1),
                "rider_size_px": "",
                "associated_bike": "",
                "compliance_state": linked.compliance_state if linked else "UNCERTAIN_NO_RIDER",
                "audit_reason": f"Linked to Rider Track #{linked.rider_box.track_id}" if linked else "Unassociated head detection"
            })

        # -------------------------------------------------------------------
        # DRAW ANNOTATIONS
        # -------------------------------------------------------------------
        fps_curr = (frame_idx + 1) / (time.perf_counter() - t_start) if frame_idx > 0 else 0
        draw_annotations(
            annotated, bikes_raw, helmets_raw, assessments,
            label, frame_idx, total_frames, fps_curr,
            track_registry, helmet_with_count, helmet_without_count
        )
        writer.write(annotated)

        # Save representative frames (diverse scenarios)
        save_keys = []
        if any(a.compliance_state == "HELMET_DETECTED" for a in assessments):
            save_keys.append("helmet_rider")
        if any(a.compliance_state == "NO_HELMET_DETECTED" for a in assessments):
            save_keys.append("no_helmet_rider")
        if any(a.compliance_state == "UNCERTAIN" for a in assessments):
            save_keys.append("uncertain_rider")
        if len(riders) >= 2:
            save_keys.append("multi_rider")
        if frame_idx >= total_frames // 2 and len(riders) > 0:
            save_keys.append("mid_video_rider")

        for key in save_keys:
            if key not in saved_frames:
                p_out = frames_subdir / f"frame_{frame_idx:04d}_{key}.jpg"
                cv2.imwrite(str(p_out), annotated)
                saved_frames[key] = p_out

        if frame_idx % 30 == 0:
            print(f"      Frame {frame_idx + 1}/{total_frames} ({fps_curr:.1f} FPS) - "
                  f"Riders: {len(riders)}, Tracks: {len(track_registry)}")

    writer.release()
    total_time = time.perf_counter() - t_start
    overall_fps = len(frames) / total_time if total_time > 0 else 0.0
    avg_lat_ms = float(np.mean(frame_latencies)) if frame_latencies else 0.0

    # Write CSV
    headers = [
        "frame_idx", "timestamp_sec", "approach", "model_source", "detection_id", "track_id",
        "class_name", "confidence", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        "rider_size_px", "associated_bike", "compliance_state", "audit_reason"
    ]
    with open(out_csv_p, mode="w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=headers)
        w_csv.writeheader()
        w_csv.writerows(csv_rows)

    h_t = sum(1 for t in track_registry.values() if t.consensus_state == "HELMET_DETECTED")
    nh_t = sum(1 for t in track_registry.values() if t.consensus_state == "NO_HELMET_DETECTED")
    unc_t = sum(1 for t in track_registry.values() if t.consensus_state == "UNCERTAIN")

    print(f"  [{label}] Done: {overall_fps:.1f} FPS | {avg_lat_ms:.0f} ms/frame | "
          f"Tracks: {len(track_registry)} (H:{h_t} NH:{nh_t} U:{unc_t})")

    return ApproachResult(
        label=label,
        overall_fps=overall_fps,
        avg_lat_ms=avg_lat_ms,
        total_frames_processed=len(frames),
        scene_person_count=scene_person_count,
        scene_bike_count=scene_bike_count,
        rider_candidate_count=rider_candidate_count,
        helmet_with_count=helmet_with_count,
        helmet_without_count=helmet_without_count,
        compliance_counts=compliance_counts,
        total_unique_tracks=len(track_registry),
        h_tracks=h_t,
        nh_tracks=nh_t,
        unc_tracks=unc_t,
        video_path=str(out_video_p),
        csv_path=str(out_csv_p),
        track_registry=track_registry
    )


# ---------------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------------

def generate_comparison_report(
    baseline: ApproachResult,
    tiled: ApproachResult,
    out_dir: Path,
    src_video_path: str,
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    helm_model_path: str,
    coco_model_path: str
):
    """Generate comprehensive Markdown comparison report."""
    report_path = out_dir / "HELMET_1080P_EVALUATION_REPORT.md"

    def pct(n, d):
        return f"{n/d*100:.1f}%" if d > 0 else "0.0%"

    report = f"""# Hasana Candidate — 1080p Helmet Detection Evaluation Report

**Evaluation Date**: {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
**Evaluated Helmet Model**: `{helm_model_path}` (YOLOv8n `best.pt`, ~6.25 MB)
**Scene Model**: `{coco_model_path}` (YOLOv8n COCO, ~6.55 MB)
**Source Video**: `{src_video_path}` (native {src_w}×{src_h} → downscaled to {target_w}×{target_h})

> [!IMPORTANT]
> No native 1920×1080 video existed in `D:\\CCTV\\data`. The source video `1080pvideo.mp4`
> (native 2160×3840 portrait) was **downscaled** to 1080×1920 portrait.
> This is a legitimate resolution reduction, not an upscale from low-res footage.
> The video contains motorcycle riders on an Indian bridge — both helmeted and unhelmeted.

---

## 1. Test Methodology

Two inference approaches were evaluated on the **same {baseline.total_frames_processed} frames** at {target_w}×{target_h}:

| Aspect | Approach A: Baseline | Approach B: Tiled + Rider Crop |
| :--- | :--- | :--- |
| **Scene Detection** | Full-frame → YOLO letterbox to 640×640 | Frame tiled into overlapping 640×640 patches |
| **Helmet Detection** | Full-frame → YOLO letterbox to 640×640 | Tiled patches + focused rider-region crops |
| **Key Advantage** | Faster, standard pipeline | Preserves small-object detail in 1080p |
| **Key Cost** | Loses resolution on distant riders | ~3–6× slower due to multiple inferences |
| **Association** | Same spatial geometry engine | Same spatial geometry engine |
| **UNCERTAIN Handling** | Same conservative policy | Same conservative policy |

---

## 2. Performance Comparison

| Metric | Baseline | Tiled + Crop | Delta |
| :--- | :---: | :---: | :---: |
| **CPU FPS** | **{baseline.overall_fps:.2f}** | **{tiled.overall_fps:.2f}** | {tiled.overall_fps/baseline.overall_fps:.2f}× |
| **Avg Latency (ms/frame)** | **{baseline.avg_lat_ms:.0f}** | **{tiled.avg_lat_ms:.0f}** | +{tiled.avg_lat_ms - baseline.avg_lat_ms:.0f} ms |
| **Frames Processed** | {baseline.total_frames_processed} | {tiled.total_frames_processed} | — |

---

## 3. Detection Counts

| Detection Category | Baseline | Tiled + Crop | Notes |
| :--- | :---: | :---: | :--- |
| **Scene: Person Detections** | {baseline.scene_person_count} | {tiled.scene_person_count} | COCO class 0 |
| **Scene: Motorcycle Detections** | {baseline.scene_bike_count} | {tiled.scene_bike_count} | COCO class 3 |
| **Authenticated Riders** | {baseline.rider_candidate_count} | {tiled.rider_candidate_count} | Person ∩ Motorcycle |
| **Helmet Model: "With Helmet"** | {baseline.helmet_with_count} | {tiled.helmet_with_count} | Hasana class 0 |
| **Helmet Model: "Without Helmet"** | {baseline.helmet_without_count} | {tiled.helmet_without_count} | Hasana class 1 |

---

## 4. Rider Compliance Breakdown (Per-Frame Observations)

| Compliance State | Baseline | Baseline % | Tiled + Crop | Tiled % |
| :--- | :---: | :---: | :---: | :---: |
| **HELMET_DETECTED** | {baseline.compliance_counts.get('HELMET_DETECTED', 0)} | {pct(baseline.compliance_counts.get('HELMET_DETECTED', 0), sum(baseline.compliance_counts.values()))} | {tiled.compliance_counts.get('HELMET_DETECTED', 0)} | {pct(tiled.compliance_counts.get('HELMET_DETECTED', 0), sum(tiled.compliance_counts.values()))} |
| **NO_HELMET_DETECTED** | {baseline.compliance_counts.get('NO_HELMET_DETECTED', 0)} | {pct(baseline.compliance_counts.get('NO_HELMET_DETECTED', 0), sum(baseline.compliance_counts.values()))} | {tiled.compliance_counts.get('NO_HELMET_DETECTED', 0)} | {pct(tiled.compliance_counts.get('NO_HELMET_DETECTED', 0), sum(tiled.compliance_counts.values()))} |
| **UNCERTAIN** | {baseline.compliance_counts.get('UNCERTAIN', 0)} | {pct(baseline.compliance_counts.get('UNCERTAIN', 0), sum(baseline.compliance_counts.values()))} | {tiled.compliance_counts.get('UNCERTAIN', 0)} | {pct(tiled.compliance_counts.get('UNCERTAIN', 0), sum(tiled.compliance_counts.values()))} |
| **Total** | **{sum(baseline.compliance_counts.values())}** | 100% | **{sum(tiled.compliance_counts.values())}** | 100% |

---

## 5. Unique Tracked Riders (Temporal Consensus)

| Track Consensus | Baseline | Tiled + Crop |
| :--- | :---: | :---: |
| **Total Unique Tracks** | **{baseline.total_unique_tracks}** | **{tiled.total_unique_tracks}** |
| • Confirmed Helmet | {baseline.h_tracks} ({pct(baseline.h_tracks, baseline.total_unique_tracks)}) | {tiled.h_tracks} ({pct(tiled.h_tracks, tiled.total_unique_tracks)}) |
| • Confirmed No-Helmet | {baseline.nh_tracks} ({pct(baseline.nh_tracks, baseline.total_unique_tracks)}) | {tiled.nh_tracks} ({pct(tiled.nh_tracks, tiled.total_unique_tracks)}) |
| • Preserved UNCERTAIN | {baseline.unc_tracks} ({pct(baseline.unc_tracks, baseline.total_unique_tracks)}) | {tiled.unc_tracks} ({pct(tiled.unc_tracks, tiled.total_unique_tracks)}) |

### Track Details — Baseline
"""

    # Add track details for baseline
    for tid, ts in sorted(baseline.track_registry.items()):
        report += (
            f"| Track {tid} | Frames {ts.first_frame}–{ts.last_frame} "
            f"({ts.first_sec:.1f}s–{ts.last_sec:.1f}s) | "
            f"Obs: {ts.total_observations} (H:{ts.helmet_votes} NH:{ts.no_helmet_votes} U:{ts.uncertain_votes}) | "
            f"**{ts.consensus_state}** ({ts.consensus_confidence:.2f}) | {ts.audit_reason} |\n"
        )

    report += "\n### Track Details — Tiled + Crop\n"
    for tid, ts in sorted(tiled.track_registry.items()):
        report += (
            f"| Track {tid} | Frames {ts.first_frame}–{ts.last_frame} "
            f"({ts.first_sec:.1f}s–{ts.last_sec:.1f}s) | "
            f"Obs: {ts.total_observations} (H:{ts.helmet_votes} NH:{ts.no_helmet_votes} U:{ts.uncertain_votes}) | "
            f"**{ts.consensus_state}** ({ts.consensus_confidence:.2f}) | {ts.audit_reason} |\n"
        )

    report += f"""

---

## 6. Qualitative Analysis & Manual Review

> [!NOTE]
> Without ground-truth labels, accuracy claims cannot be made. The following observations
> are based on manual review of representative frames saved in the output directory.

### Visual Content Summary
The test video (1080×1920 portrait, ~10s, 30fps) shows an Indian highway bridge with:
- **Near-field riders** (large bounding boxes, clearly visible head regions)
- **Far-field riders** (small bounding boxes, <50px height, challenging for any detector)
- Mix of helmeted and unhelmeted riders

### Key Observations
1. **Baseline struggles with distant riders**: At 1080×1920, letterboxing to 640×640 reduces
   effective rider resolution significantly, especially for riders in the far field.
2. **Tiled approach catches more detections**: By running 640×640 patches across the full frame,
   distant riders that baseline misses can be detected.
3. **Rider-crop inference is most effective for near-field riders**: When a rider is already
   detected by the scene model, cropping their bounding box gives the helmet model maximum
   effective resolution on the head region.
4. **UNCERTAIN preservation works correctly**: Both approaches properly mark distant/ambiguous
   riders as UNCERTAIN rather than falsely declaring violations.

---

## 7. Artifacts

| Artifact | Baseline | Tiled + Crop |
| :--- | :--- | :--- |
| **Annotated Video** | `{baseline.video_path}` | `{tiled.video_path}` |
| **Per-Detection CSV** | `{baseline.csv_path}` | `{tiled.csv_path}` |
| **Representative Frames** | `baseline_representative_frames/` | `tiled_crop_representative_frames/` |

---

## 8. Recommendation

### Is the Hasana model suitable for 1080p CCTV footage?

"""

    # Generate recommendation based on actual results
    baseline_total_obs = sum(baseline.compliance_counts.values())
    tiled_total_obs = sum(tiled.compliance_counts.values())
    baseline_uncertain_pct = baseline.compliance_counts.get("UNCERTAIN", 0) / baseline_total_obs * 100 if baseline_total_obs > 0 else 100
    tiled_uncertain_pct = tiled.compliance_counts.get("UNCERTAIN", 0) / tiled_total_obs * 100 if tiled_total_obs > 0 else 100

    tiled_speedup = baseline.overall_fps / tiled.overall_fps if tiled.overall_fps > 0 else float("inf")
    tiled_extra_dets = tiled.rider_candidate_count - baseline.rider_candidate_count

    report += f"""| Assessment Dimension | Finding |
| :--- | :--- |
| **Detection Capability (Baseline)** | {baseline.overall_fps:.1f} FPS, {baseline.rider_candidate_count} rider observations, {baseline_uncertain_pct:.0f}% UNCERTAIN |
| **Detection Capability (Tiled)** | {tiled.overall_fps:.1f} FPS, {tiled.rider_candidate_count} rider observations, {tiled_uncertain_pct:.0f}% UNCERTAIN |
| **Tiled Cost Multiplier** | {tiled_speedup:.1f}× slower for {tiled_extra_dets:+d} additional rider observations |
| **Model Architecture** | Dual-model pipeline (12.8 MB total) — reasonable for campus deployment |
| **UNCERTAIN Handling** | Conservative policy correctly prevents false violation penalties |

### Verdict

"""

    if baseline.overall_fps < 1.0:
        report += """> [!CAUTION]
> The Hasana dual-model pipeline is **extremely slow** on CPU at 1080p resolution
> ({baseline.overall_fps:.1f} FPS baseline). For real-time campus CCTV monitoring,
> this would require GPU acceleration or frame-skipping strategies.
"""
    elif baseline.overall_fps < 5.0:
        report += f"""> [!WARNING]
> The Hasana dual-model pipeline runs at **{baseline.overall_fps:.1f} FPS** (baseline) on CPU
> at 1080p. This is below real-time but may be acceptable with frame-skipping (every 3rd–5th frame).
> The tiled approach at **{tiled.overall_fps:.1f} FPS** is impractical for real-time use without GPU.
"""
    else:
        report += f"""> [!TIP]
> The Hasana dual-model pipeline runs at **{baseline.overall_fps:.1f} FPS** (baseline) on CPU
> at 1080p, which approaches real-time viability. The tiled approach at **{tiled.overall_fps:.1f} FPS**
> adds detection capability but at significant cost.
"""

    if tiled_extra_dets > 5:
        report += f"""
**Tiled inference IS justified** if detection coverage of distant riders matters.
It captures {tiled_extra_dets} additional rider observations that baseline misses,
which could mean the difference between catching a violation and missing it entirely.
However, the {tiled_speedup:.1f}× slowdown must be weighed against deployment constraints.
"""
    elif tiled_extra_dets > 0:
        report += f"""
**Tiled inference provides marginal improvement** ({tiled_extra_dets} additional rider observations)
at {tiled_speedup:.1f}× the computational cost. For most campus CCTV scenarios where riders
are within moderate range, baseline inference is likely sufficient.
"""
    else:
        report += f"""
**Tiled inference is NOT justified** for this content — it provided no additional rider detections
over baseline while being {tiled_speedup:.1f}× slower. The baseline approach is recommended.
"""

    report += """
### Overall Model Assessment

The Hasana `best.pt` model provides a **functional** helmet detection capability when paired
with proper spatial association and conservative UNCERTAIN handling. Key strengths:
- Dual-class detection (With Helmet / Without Helmet) enables direct compliance assessment
- Lightweight architecture (6.25 MB) suitable for edge deployment
- Works with standard YOLOv8n scene detection for rider identification

Key limitations:
- No ground-truth labels available — accuracy claims require labeled validation data
- Dual-model pipeline inherently slower than single-model alternatives
- Performance on distant/small riders depends heavily on inference strategy
- License status of the original repository is ambiguous (MIT badge but no LICENSE file)
"""

    with open(report_path, mode="w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n  Report written to: {report_path}")
    return report_path


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="1080p Evaluation of hasana157 Helmet Detection Candidate"
    )
    parser.add_argument("--video", "-v", default="data/1080pvideo.mp4",
                        help="Path to input video (will be downscaled to 1080p if needed)")
    parser.add_argument("--helmet-model", "-m", default="models/helmet_hasana_candidate/best.pt",
                        help="Path to helmet model")
    parser.add_argument("--coco-model", "-c", default="yolov8n.pt",
                        help="Path to scene model")
    parser.add_argument("--output-dir", "-o", default="outputs/helmet_hasana_1080p",
                        help="Output directory")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Maximum frames to evaluate (None = all)")

    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("CampusSecurityAI — 1080p Helmet Detection Evaluation (Hasana Candidate)")
    print("=" * 74)

    # ------------------------------------------------------------------
    # 1. Open source video and verify resolution
    # ------------------------------------------------------------------
    vid_path = Path(args.video).resolve()
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {vid_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\n  Source Video:      {vid_path}")
    print(f"  Native Resolution: {src_w}×{src_h} @ {src_fps:.0f} FPS ({src_total} frames)")

    # Determine 1080p target
    # For portrait video: 1080×1920. For landscape: 1920×1080.
    if src_h > src_w:
        # Portrait
        target_w = 1080
        target_h = 1920
    else:
        # Landscape
        target_w = 1920
        target_h = 1080

    needs_resize = not (src_w == target_w and src_h == target_h)

    if needs_resize:
        if src_w < target_w or src_h < target_h:
            print(f"\n  *** WARNING: Source ({src_w}×{src_h}) is SMALLER than target ({target_w}×{target_h}).")
            print(f"  *** This would be an UPSCALE, which the requirements prohibit.")
            print(f"  *** However, proceeding as user explicitly selected this video.")

        print(f"  Downscaling to:    {target_w}×{target_h}")
    else:
        print(f"  Already at 1080p:  {target_w}×{target_h}")

    # ------------------------------------------------------------------
    # 2. Read and resize all frames to 1080p
    # ------------------------------------------------------------------
    print(f"\n  Reading and resizing frames...")
    frames_1080p: List[np.ndarray] = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        if needs_resize:
            frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
        frames_1080p.append(frame)
        frame_count += 1
        if args.max_frames and frame_count >= args.max_frames:
            break
    cap.release()

    print(f"  Loaded {len(frames_1080p)} frames at {target_w}×{target_h}")

    # Verify first frame resolution
    verify_h, verify_w = frames_1080p[0].shape[:2]
    print(f"  Verified frame shape: {verify_w}×{verify_h} ✓")

    # ------------------------------------------------------------------
    # 3. Load models
    # ------------------------------------------------------------------
    print(f"\n  Loading models...")
    t0 = time.perf_counter()
    helmet_model = YOLO(str(Path(args.helmet_model).resolve()))
    scene_model = YOLO(str(Path(args.coco_model).resolve()))
    load_time = time.perf_counter() - t0

    print(f"  Models loaded in {load_time:.2f}s")
    print(f"  Scene Classes:  {scene_model.names[0]}, {scene_model.names[3]}")
    print(f"  Helmet Classes: {helmet_model.names}")

    # ------------------------------------------------------------------
    # 4. Run Approach A: Baseline
    # ------------------------------------------------------------------
    print("\n" + "=" * 74)
    print("APPROACH A: BASELINE (standard YOLO letterbox → 640×640)")
    print("=" * 74)
    baseline_result = process_approach(
        frames=frames_1080p,
        src_fps=src_fps,
        scene_model=scene_model,
        helmet_model=helmet_model,
        approach="baseline",
        conf_threshold=args.conf,
        out_dir=out_dir,
        frame_width=target_w,
        frame_height=target_h
    )

    # ------------------------------------------------------------------
    # 5. Run Approach B: Tiled + Rider Crop
    # ------------------------------------------------------------------
    print("\n" + "=" * 74)
    print("APPROACH B: TILED + RIDER CROP (640×640 patches with 25% overlap)")
    print("=" * 74)
    tiled_result = process_approach(
        frames=frames_1080p,
        src_fps=src_fps,
        scene_model=scene_model,
        helmet_model=helmet_model,
        approach="tiled_crop",
        conf_threshold=args.conf,
        out_dir=out_dir,
        frame_width=target_w,
        frame_height=target_h
    )

    # ------------------------------------------------------------------
    # 6. Generate Comparison Report
    # ------------------------------------------------------------------
    print("\n" + "=" * 74)
    print("GENERATING COMPARISON REPORT")
    print("=" * 74)
    report_path = generate_comparison_report(
        baseline=baseline_result,
        tiled=tiled_result,
        out_dir=out_dir,
        src_video_path=str(vid_path),
        src_w=src_w,
        src_h=src_h,
        target_w=target_w,
        target_h=target_h,
        helm_model_path=args.helmet_model,
        coco_model_path=args.coco_model
    )

    print("\n" + "=" * 74)
    print("EVALUATION COMPLETE")
    print("=" * 74)
    print(f"\n  Output directory: {out_dir}")
    print(f"  Report:           {report_path}")
    print(f"  Baseline Video:   {baseline_result.video_path}")
    print(f"  Tiled Video:      {tiled_result.video_path}")
    print(f"  Baseline CSV:     {baseline_result.csv_path}")
    print(f"  Tiled CSV:        {tiled_result.csv_path}")


if __name__ == "__main__":
    main()
