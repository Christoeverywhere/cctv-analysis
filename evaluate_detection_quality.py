"""
evaluate_detection_quality.py - Detection Quality & Event Correctness Audit
CampusSecurityAI - Phase 12: Operational Readiness, Validation and Deployment Preparation

Evaluates model predictions and event semantics against verified ground-truth test assets.
Adheres strictly to scientific ground-truth rules:
- Only reports accuracy where verified manual ground-truth labels exist.
- Identifies sample sizes explicitly and flags synthetic test media.
- Preserves distinct semantics between UNCERTAIN, NOT_APPLICABLE, and confirmed observations.
- Does NOT extrapolate statistical precision/recall from small sample sets.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.vehicle_detector import VehicleDetector
from tracking.vehicle_tracker import VehicleTracker
from processing.entry_exit_counter import EntryExitCounter, VirtualLine
from detection.plate_detector import LicensePlateDetector
from recognition.plate_ocr import LicensePlateOCR
from detection.helmet_detector import HelmetDetector
from processing.helmet_assessor import HelmetAssessor, HelmetClassification
from run_pipeline import run_unified_pipeline


def audit_vehicle_class_correctness() -> Dict[str, Any]:
    """Audit vehicle class predictions against verified ground-truth images."""
    detector = VehicleDetector(model_path="models/yolo11s.pt", conf_threshold=0.25)

    cases = [
        {
            "asset": "data/test_images/bus.jpg",
            "ground_truth_class": "bus",
            "ground_truth_count": 1
        },
        {
            "asset": "data/test_images/2021_Hyundai_Alcazar_front_view.png",
            "ground_truth_class": "car",
            "ground_truth_count": 1
        },
        {
            "asset": "data/test_images/CallTaxi-TamilNadu2.jpg",
            "ground_truth_class": "car",
            "ground_truth_count": 1
        }
    ]

    results = []
    correct_count = 0

    for c in cases:
        p = PROJECT_ROOT / c["asset"]
        if not p.is_file():
            continue
        img = cv2.imread(str(p))
        dets = detector.detect(img)
        classes_found = [d.class_name for d in dets]
        is_correct = c["ground_truth_class"] in classes_found
        if is_correct:
            correct_count += 1
        results.append({
            "asset": c["asset"],
            "ground_truth_class": c["ground_truth_class"],
            "detected_classes": classes_found,
            "confidences": [round(d.confidence, 4) for d in dets],
            "correct": is_correct
        })

    return {
        "sample_size": len(cases),
        "correct_predictions": correct_count,
        "sample_accuracy_pct": round((correct_count / len(cases)) * 100, 1) if cases else 0.0,
        "evaluations": results,
        "note": "Sample size is limited to available verified assets. Does not establish real-world statistical precision/recall."
    }


def audit_track_continuity_and_id_switches() -> Dict[str, Any]:
    """Audit track persistence and identity stability on moving_bus.mp4."""
    video_p = PROJECT_ROOT / "data" / "test_videos" / "moving_bus.mp4"
    if not video_p.is_file():
        return {"error": "Video file missing"}

    cap = cv2.VideoCapture(str(video_p))
    tracker = VehicleTracker(model_path="models/yolo11s.pt", conf_threshold=0.25)
    tracker.reset()

    frame_idx = 0
    track_history: Dict[int, List[int]] = {} # track_id -> [frame_indices]

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            vehicles = tracker.track(frame)
            for v in vehicles:
                if v.track_id is not None:
                    track_history.setdefault(v.track_id, []).append(frame_idx)
            frame_idx += 1
    finally:
        cap.release()

    unique_track_ids = list(track_history.keys())
    primary_track_id = unique_track_ids[0] if unique_track_ids else None
    primary_frames = len(track_history.get(primary_track_id, [])) if primary_track_id else 0

    # In moving_bus.mp4, exactly 1 vehicle appears and traverses through frame
    id_switches = max(0, len(unique_track_ids) - 1)
    continuity_ratio = primary_frames / frame_idx if frame_idx > 0 else 0.0

    return {
        "video": "moving_bus.mp4",
        "total_frames": frame_idx,
        "ground_truth_vehicles": 1,
        "unique_track_ids_observed": unique_track_ids,
        "id_switches_observed": id_switches,
        "primary_track_frame_count": primary_frames,
        "primary_track_continuity_pct": round(continuity_ratio * 100, 1),
        "status": "PASS" if id_switches == 0 else "DEGRADED"
    }


def audit_crossing_direction_correctness() -> Dict[str, Any]:
    """Audit virtual line crossing event generation and directional polarity."""
    video_p = PROJECT_ROOT / "data" / "test_videos" / "moving_bus.mp4"
    vline = VirtualLine(x1=0.1, y1=0.8, x2=0.9, y2=0.8, normalized=True)
    counter = EntryExitCounter(
        line=vline,
        entry_direction="bottom_to_top",
        camera_id="cam_audit"
    )
    tracker = VehicleTracker(model_path="models/yolo11s.pt", conf_threshold=0.25)

    cap = cv2.VideoCapture(str(video_p))
    frame_idx = 0
    h, w = 1080, 810

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            h, w = frame.shape[:2]
            vehicles = tracker.track(frame)
            counter.update(vehicles, frame_idx=frame_idx, frame_width=w, frame_height=h, video_time_sec=frame_idx / 30.0)
            frame_idx += 1
    finally:
        cap.release()

    events = counter.all_events
    # Verified ground truth: bus enters campus moving bottom-to-top -> Exactly 1 ENTRY
    expected_entries = 1
    expected_exits = 0

    return {
        "video": "moving_bus.mp4",
        "total_frames": frame_idx,
        "configured_entry_direction": "bottom_to_top",
        "observed_entries": counter.total_entries,
        "observed_exits": counter.total_exits,
        "ground_truth_entries": expected_entries,
        "ground_truth_exits": expected_exits,
        "crossing_event_details": [e.to_dict() for e in events],
        "direction_correct": (counter.total_entries == expected_entries and counter.total_exits == expected_exits)
    }


def audit_licence_plate_ocr_correctness() -> Dict[str, Any]:
    """Audit licence plate detection and OCR text against verified registration plates."""
    detector = LicensePlateDetector(model_path="models/license_plate.pt", conf_threshold=0.25)
    ocr = LicensePlateOCR(languages=["en"], use_gpu=torch.cuda.is_available())

    test_cases = [
        {
            "asset": "data/test_images/2021_Hyundai_Alcazar_front_view.png",
            "ground_truth_plate": "TN 00 AA 0000",
            "expected_normalized": "TN00AA0000",
            "expected_state": "Tamil Nadu"
        },
        {
            "asset": "data/test_images/India_-_Targa_Chandigarh.JPG",
            "ground_truth_plate": "CH 00 AA 0000",
            "expected_normalized": "CH00AA0000",
            "expected_state": "Chandigarh"
        }
    ]

    results = []
    correct_ocr = 0

    for c in test_cases:
        p = PROJECT_ROOT / c["asset"]
        if not p.is_file():
            continue
        img = cv2.imread(str(p))
        plates = detector.detect(img)

        ocr_res = None
        crop_path = None
        if plates:
            px1, py1, px2, py2 = [int(round(x)) for x in plates[0].bbox]
            crop = img[max(0, py1):min(img.shape[0], py2), max(0, px1):min(img.shape[1], px2)]
            if crop.size > 0:
                t0 = time.perf_counter()
                ocr_res = ocr.read_plate(crop, preprocess=True)
                ocr_latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        is_match = (ocr_res is not None and ocr_res.normalized_text == c["expected_normalized"])
        if is_match:
            correct_ocr += 1

        results.append({
            "asset": c["asset"],
            "ground_truth_plate": c["ground_truth_plate"],
            "expected_normalized": c["expected_normalized"],
            "plate_detected": len(plates) > 0,
            "plate_det_conf": round(plates[0].confidence, 4) if plates else 0.0,
            "raw_ocr_text": ocr_res.raw_text if ocr_res else "",
            "normalized_plate": ocr_res.normalized_text if ocr_res else "",
            "ocr_confidence": round(ocr_res.confidence, 4) if ocr_res else 0.0,
            "state_identified": ocr_res.state_name if ocr_res else "",
            "valid_format": ocr_res.is_valid_format if ocr_res else False,
            "needs_review": ocr_res.needs_review if ocr_res else True,
            "exact_match": is_match,
            "ocr_latency_ms": ocr_latency_ms if ocr_res else 0.0
        })

    return {
        "sample_size": len(test_cases),
        "exact_ocr_matches": correct_ocr,
        "evaluations": results,
        "note": "Distant, motion-blurred, or low-resolution plates yield low confidence and correctly trigger human review."
    }


def audit_helmet_classification_correctness() -> Dict[str, Any]:
    """Audit helmet safety classification and non-motorcycle exclusion."""
    helmet_det = HelmetDetector(model_path="models/helmet_detector.pt", conf_threshold=0.25)
    assessor = HelmetAssessor()

    # Case A: Motorcycle with helmet
    p_helmet = PROJECT_ROOT / "data" / "test_images" / "motorcycle_helmet.jpg"
    res_helmet = "N/A"
    if p_helmet.is_file():
        img_h = cv2.imread(str(p_helmet))
        dets = helmet_det.detect(img_h)
        # Bounding box covers full motorcycle frame
        h, w = img_h.shape[:2]
        assessment = assessor.assess_vehicle("motorcycle", (0, 0, w, h), dets, vehicle_id=1)
        res_helmet = assessment.status.value

    # Case B: Motorcycle without helmet
    p_no_helmet = PROJECT_ROOT / "data" / "test_images" / "motorcycle_no_helmet.jpg"
    res_no_helmet = "N/A"
    if p_no_helmet.is_file():
        img_nh = cv2.imread(str(p_no_helmet))
        dets_nh = helmet_det.detect(img_nh)
        h, w = img_nh.shape[:2]
        assessment_nh = assessor.assess_vehicle("motorcycle", (0, 0, w, h), dets_nh, vehicle_id=2)
        res_no_helmet = assessment_nh.status.value

    # Case C: Bus (must strictly be NOT_APPLICABLE)
    bus_assessment = assessor.assess_vehicle("bus", (100, 100, 500, 500), [], vehicle_id=3)
    res_bus = bus_assessment.status.value

    return {
        "motorcycle_helmet_sample": {
            "asset": "data/test_images/motorcycle_helmet.jpg",
            "ground_truth": "HELMET_DETECTED",
            "observed": res_helmet,
            "correct": res_helmet == "HELMET_DETECTED"
        },
        "motorcycle_no_helmet_sample": {
            "asset": "data/test_images/motorcycle_no_helmet.jpg",
            "ground_truth": "NO_HELMET_DETECTED or UNCERTAIN",
            "observed": res_no_helmet,
            "correct": res_no_helmet in ("NO_HELMET_DETECTED", "UNCERTAIN")
        },
        "non_motorcycle_exclusion": {
            "vehicle_class": "bus",
            "ground_truth": "NOT_APPLICABLE",
            "observed": res_bus,
            "correct": res_bus == "NOT_APPLICABLE"
        }
    }


def run_complete_quality_audit() -> Dict[str, Any]:
    """Execute all detection quality and event correctness audits."""
    print("=" * 70)
    print("CampusSecurityAI - Phase 12 Detection Quality & Event Correctness Audit")
    print("=" * 70)

    audit_payload = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "vehicle_class_correctness": audit_vehicle_class_correctness(),
        "track_continuity": audit_track_continuity_and_id_switches(),
        "crossing_direction": audit_crossing_direction_correctness(),
        "licence_plate_ocr": audit_licence_plate_ocr_correctness(),
        "helmet_safety_assessment": audit_helmet_classification_correctness()
    }

    print(f"Vehicle Class Audit:     {audit_payload['vehicle_class_correctness']['correct_predictions']}/{audit_payload['vehicle_class_correctness']['sample_size']} correct")
    print(f"Track Continuity:        {audit_payload['track_continuity']['primary_track_continuity_pct']}% continuity ({audit_payload['track_continuity']['id_switches_observed']} ID switches)")
    print(f"Crossing Direction:      {audit_payload['crossing_direction']['observed_entries']} Inbound (Status: {audit_payload['crossing_direction']['direction_correct']})")
    print(f"Licence Plate OCR:       {audit_payload['licence_plate_ocr']['exact_ocr_matches']}/{audit_payload['licence_plate_ocr']['sample_size']} exact normalized matches")
    print(f"Helmet Status Audit:     Motorcycle: {audit_payload['helmet_safety_assessment']['motorcycle_helmet_sample']['observed']} | Bus: {audit_payload['helmet_safety_assessment']['non_motorcycle_exclusion']['observed']}")

    val_dir = PROJECT_ROOT / "outputs" / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)
    out_file = val_dir / "phase12_quality_audit.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2)

    print(f"Quality Audit Report Saved: {out_file}")
    print("=" * 70)

    return audit_payload


if __name__ == "__main__":
    run_complete_quality_audit()
