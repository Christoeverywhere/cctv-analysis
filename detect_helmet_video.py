"""
detect_helmet_video.py - Unified Vehicle Tracking & Helmet Safety Classification Video Pipeline
CampusSecurityAI Phase 6.
Combines YOLO11 vehicle tracking (ByteTrack), YOLOv8 helmet detection, and
conservative rider safety assessment into an end-to-end video processing pipeline.
"""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

# Reuse existing Phase 3 tracking architecture
from tracking.vehicle_tracker import VehicleTracker, TrackedVehicle
# Phase 6 Helmet Detector & Assessor
from detection.helmet_detector import HelmetDetector, HelmetDetection
from processing.helmet_assessor import (
    HelmetAssessor,
    HelmetClassification,
    VehicleHelmetAssessment
)


@dataclass
class TrackHelmetState:
    """Maintains helmet classification history and consensus for an individual vehicle track."""
    track_id: int
    vehicle_class: str
    first_frame: int
    last_frame: int
    first_timestamp: float
    last_timestamp: float
    best_conf: float = 0.0
    latest_bbox: Optional[Tuple[float, float, float, float]] = None
    latest_status: HelmetClassification = HelmetClassification.UNCERTAIN
    final_status: HelmetClassification = HelmetClassification.UNCERTAIN
    status_history: List[HelmetClassification] = field(default_factory=list)
    evidence_crop_path: Optional[str] = None
    reason: str = ""
    # Count of frames where this track received a motorcycle-applicable assessment.
    # Once > 0 the track is permanently treated as a motorcycle track and any
    # subsequent NOT_APPLICABLE updates (caused by per-frame YOLO class flicker)
    # are ignored rather than permanently poisoning the final status.
    applicable_frames_seen: int = 0

    def update(
        self,
        assessment: VehicleHelmetAssessment,
        frame_idx: int,
        timestamp_sec: float,
        frame: Optional[np.ndarray] = None,
        evidence_dir: Optional[Path] = None
    ) -> None:
        """Update track helmet safety status based on current frame assessment."""
        self.last_frame = frame_idx
        self.last_timestamp = timestamp_sec
        self.latest_bbox = assessment.vehicle_bbox
        self.latest_status = assessment.status
        self.status_history.append(assessment.status)

        # NOT_APPLICABLE handling:
        # Only accept NOT_APPLICABLE if this track has NEVER been assessed as a
        # motorcycle-applicable vehicle. ByteTrack assigns persistent IDs but YOLO's
        # per-frame class label can flicker (e.g. motorcycle -> car for 1-2 frames).
        # Once a track has been established as motorcycle-applicable, class-flicker
        # NOT_APPLICABLE updates are silently discarded to prevent permanent status
        # corruption. This is the root cause of the 'car' reason on motorcycle rows.
        if assessment.status == HelmetClassification.NOT_APPLICABLE:
            if self.applicable_frames_seen == 0:
                # Genuinely a non-motorcycle track — accept the status
                self.final_status = HelmetClassification.NOT_APPLICABLE
                self.reason = assessment.reason
            # else: class flicker — silently discard, preserve existing motorcycle status
            return

        # Track has received at least one motorcycle-applicable assessment
        self.applicable_frames_seen += 1

        # Prioritize safety violations (NO_HELMET_DETECTED), then confirmed
        # HELMET_DETECTED, then UNCERTAIN
        if assessment.status == HelmetClassification.NO_HELMET_DETECTED:
            if self.final_status != HelmetClassification.NO_HELMET_DETECTED or assessment.confidence > self.best_conf:
                self.final_status = HelmetClassification.NO_HELMET_DETECTED
                self.best_conf = assessment.confidence
                self.reason = assessment.reason
                self._save_evidence_crop(frame, assessment.evidence_bbox or assessment.vehicle_bbox, evidence_dir, "no_helmet")
        elif assessment.status == HelmetClassification.HELMET_DETECTED:
            if self.final_status != HelmetClassification.NO_HELMET_DETECTED:
                if self.final_status != HelmetClassification.HELMET_DETECTED or assessment.confidence > self.best_conf:
                    self.final_status = HelmetClassification.HELMET_DETECTED
                    self.best_conf = assessment.confidence
                    self.reason = assessment.reason
                    self._save_evidence_crop(frame, assessment.evidence_bbox or assessment.vehicle_bbox, evidence_dir, "helmet")
        elif self.final_status == HelmetClassification.UNCERTAIN:
            if assessment.confidence > self.best_conf:
                self.best_conf = assessment.confidence
            self.reason = assessment.reason
            # Save a diagnostic crop on the FIRST UNCERTAIN frame so operators
            # can inspect the rider zone even when no helmet was detected.
            if self.evidence_crop_path is None and frame is not None:
                self._save_evidence_crop(frame, assessment.vehicle_bbox, evidence_dir, "uncertain_diag")

    def _save_evidence_crop(
        self,
        frame: Optional[np.ndarray],
        crop_box: Optional[Tuple[float, float, float, float]],
        evidence_dir: Optional[Path],
        label: str
    ) -> None:
        """Save evidence snapshot of rider head/helmet."""
        if frame is None or crop_box is None or evidence_dir is None:
            return
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(round(c)) for c in crop_box]
        x1_pad = max(0, x1 - 10)
        y1_pad = max(0, y1 - 10)
        x2_pad = min(w, x2 + 10)
        y2_pad = min(h, y2 + 10)

        if x2_pad > x1_pad and y2_pad > y1_pad:
            crop = frame[y1_pad:y2_pad, x1_pad:x2_pad]
            if crop.size > 0:
                crop_path = evidence_dir / f"track_{self.track_id}_{label}.jpg"
                cv2.imwrite(str(crop_path), crop)
                self.evidence_crop_path = str(crop_path)


def process_video_helmets(
    input_video: str,
    output_video: str = "outputs/helmet_detection/helmet_tracking_output.mp4",
    output_csv: str = "outputs/helmet_detection/helmet_audit_log.csv",
    evidence_dir: str = "outputs/helmet_detection/evidence",
    vehicle_model_path: str = "models/yolo11s.pt",
    helmet_model_path: str = "models/helmet_detector.pt",
    conf_vehicle: float = 0.25,
    conf_helmet: float = 0.25,
    device: Optional[str] = None,
    max_frames: Optional[int] = None,
    db_path: Optional[str] = None,
    run_id: Optional[str] = None,
    camera_id: str = "cam_gate_main",
    two_stage: bool = False,
    batched_crops: bool = False,
    crop_imgsz: int = 320,
) -> bool:

    """
    Run video tracking with synchronized helmet detection and conservative classification.

    Args:
        input_video: Path to input video file.
        output_video: Path to annotated video output.
        output_csv: Path to audit log CSV output.
        evidence_dir: Directory to save evidence crops.
        vehicle_model_path: Path to vehicle detector weights.
        helmet_model_path: Path to helmet detector weights.
        conf_vehicle: Vehicle detection confidence threshold.
        conf_helmet: Helmet detection confidence threshold.
        device: '0' for GPU, 'cpu' for CPU, None for auto-detect.
        max_frames: Optional max frames limit.
        two_stage: If True, run helmet detection on per-motorcycle rider-zone crops
                   extracted from the original-resolution frame instead of the
                   downscaled full frame. Experimental — does not change default.
        batched_crops: If True, collect all motorcycle crops per frame and run ONE
                       batched model.predict() call instead of N separate calls.
                       Faster than two_stage on multi-motorcycle frames. Experimental.
        crop_imgsz: Inference resolution for the helmet model in two-stage/batched mode.

    Returns:
        True if video processing and artifact generation succeeded.
    """
    print("=" * 70)
    print("CampusSecurityAI - Tracked Vehicle Helmet Safety Pipeline")
    print("=" * 70)

    in_file = Path(input_video)
    if not in_file.is_file():
        print(f"[-] ERROR: Input video not found at '{in_file.resolve()}'.")
        return False

    out_video_path = Path(output_video)
    out_csv_path = Path(output_csv)
    out_evidence_dir = Path(evidence_dir)

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    out_evidence_dir.mkdir(parents=True, exist_ok=True)

    # 1. Initialize models
    print("\n[1/4] Initializing AI Models...")
    if batched_crops:
        mode_label = f"Batched Crops (imgsz={crop_imgsz})"
    elif two_stage:
        mode_label = f"Two-Stage Crop (imgsz={crop_imgsz})"
    else:
        mode_label = "Full-Frame"
    try:
        tracker = VehicleTracker(
            model_path=vehicle_model_path,
            conf_threshold=conf_vehicle,
            device=device
        )
        print(f"      Vehicle Tracker: {tracker.device_name}")

        helmet_detector = HelmetDetector(
            model_path=helmet_model_path,
            conf_threshold=conf_helmet,
            device=device
        )
        print(f"      Helmet Detector: {helmet_detector.device_name} [{mode_label}]")

        helmet_assessor = HelmetAssessor()
    except Exception as e:
        print(f"[-] ERROR initializing models: {e}")
        return False

    # 2. Open video stream
    print("\n[2/4] Opening video stream...")
    cap = cv2.VideoCapture(str(in_file))
    if not cap.isOpened():
        print(f"[-] Failed to open video stream: {in_file}")
        return False

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if max_frames and max_frames < total_frames:
        target_frames = max_frames
    else:
        target_frames = total_frames

    print(f"      Resolution: {width}x{height} | FPS: {fps:.2f} | Frames to process: {target_frames}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))

    # Internal tracking state
    track_states: Dict[int, TrackHelmetState] = {}
    frame_idx = 0
    start_time = time.perf_counter()

    # Detection mode stats counters
    _total_crop_detections: int = 0
    _invalid_crops: int = 0
    _model_calls: int = 0  # helmet model forward-pass count

    print("\n[3/4] Processing frames...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if max_frames and frame_idx > max_frames:
            break

        timestamp_sec = frame_idx / fps

        # A. Track vehicles
        tracked_vehicles: List[TrackedVehicle] = tracker.track(frame)

        # C. Filter motorcycles for spatial helmet association
        motorcycles = [v for v in tracked_vehicles if helmet_assessor.is_applicable(v.class_name)]
        mc_boxes = [m.bbox for m in motorcycles]

        # B. Run helmet detection — full-frame, two-stage, or batched
        if batched_crops:
            # Batched: collect all motorcycle crops, ONE model.predict() call per frame
            associated_lists, n_invalid = helmet_detector.detect_batch_crops(
                frame,
                mc_boxes,
                crop_imgsz=crop_imgsz,
                frame_index=frame_idx,
            )
            _invalid_crops += n_invalid
            _total_crop_detections += sum(len(a) for a in associated_lists)
            _model_calls += 1  # one batched call regardless of motorcycle count
            helmet_detections = [d for sublist in associated_lists for d in sublist]
        elif two_stage:
            # Two-stage: N separate model calls, one per motorcycle
            associated_lists = []
            all_crop_dets: List[HelmetDetection] = []
            for mc in motorcycles:
                crop_dets, valid = helmet_detector.detect_on_crop(
                    frame,
                    mc.bbox,
                    crop_imgsz=crop_imgsz,
                    frame_index=frame_idx,
                )
                if not valid:
                    _invalid_crops += 1
                _total_crop_detections += len(crop_dets)
                _model_calls += 1
                associated_lists.append(crop_dets)
                all_crop_dets.extend(crop_dets)
            helmet_detections = all_crop_dets
        else:
            # Full-frame: single call on the downscaled full frame
            helmet_detections = helmet_detector.detect(frame, frame_index=frame_idx)
            associated_lists = helmet_assessor.associate_helmets_to_motorcycles(mc_boxes, helmet_detections)
            _model_calls += 1

        # Build frame assessments
        frame_assessments: List[VehicleHelmetAssessment] = []

        # Assess motorcycles
        for mc, h_list in zip(motorcycles, associated_lists):
            asm = helmet_assessor.assess_vehicle(
                vehicle_class=mc.class_name,
                vehicle_bbox=mc.bbox,
                associated_helmets=h_list,
                vehicle_id=mc.track_id
            )
            frame_assessments.append(asm)

            # Update persistent track state
            if mc.track_id is not None:
                if mc.track_id not in track_states:
                    track_states[mc.track_id] = TrackHelmetState(
                        track_id=mc.track_id,
                        vehicle_class=mc.class_name,
                        first_frame=frame_idx,
                        last_frame=frame_idx,
                        first_timestamp=timestamp_sec,
                        last_timestamp=timestamp_sec
                    )
                track_states[mc.track_id].update(asm, frame_idx, timestamp_sec, frame, out_evidence_dir)

        # Assess non-motorcycles (NOT_APPLICABLE)
        non_mc = [v for v in tracked_vehicles if not helmet_assessor.is_applicable(v.class_name)]
        for v in non_mc:
            asm = helmet_assessor.assess_vehicle(
                vehicle_class=v.class_name,
                vehicle_bbox=v.bbox,
                associated_helmets=[],
                vehicle_id=v.track_id
            )
            frame_assessments.append(asm)

            if v.track_id is not None:
                if v.track_id not in track_states:
                    track_states[v.track_id] = TrackHelmetState(
                        track_id=v.track_id,
                        vehicle_class=v.class_name,
                        first_frame=frame_idx,
                        last_frame=frame_idx,
                        first_timestamp=timestamp_sec,
                        last_timestamp=timestamp_sec
                    )
                track_states[v.track_id].update(asm, frame_idx, timestamp_sec)

        # D. Annotate frame
        # Draw vehicle tracking boxes first
        annotated = tracker.annotate_frame(frame, tracked_vehicles)
        # Overlay helmet detections
        annotated = helmet_detector.annotate_frame(annotated, helmet_detections)
        # Overlay conservative assessment banners
        annotated = helmet_assessor.annotate_assessment(annotated, frame_assessments)

        # Add top dashboard banner
        mc_count = len(motorcycles)
        helmet_count = sum(1 for a in frame_assessments if a.status == HelmetClassification.HELMET_DETECTED)
        no_helmet_count = sum(1 for a in frame_assessments if a.status == HelmetClassification.NO_HELMET_DETECTED)
        uncertain_count = sum(1 for a in frame_assessments if a.status == HelmetClassification.UNCERTAIN)

        hud_text = (
            f"Frame {frame_idx}/{target_frames} | Motorcyclists: {mc_count} | "
            f"Helmets: {helmet_count} | Violations (No Helmet): {no_helmet_count} | Uncertain: {uncertain_count}"
        )
        cv2.rectangle(annotated, (0, 0), (width, 36), (20, 20, 20), -1)
        cv2.putText(annotated, hud_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        writer.write(annotated)

        if frame_idx % 25 == 0 or frame_idx == target_frames:
            elapsed = time.perf_counter() - start_time
            fps_live = frame_idx / elapsed if elapsed > 0 else 0.0
            print(f"      Frame {frame_idx}/{target_frames} ({fps_live:.1f} FPS) - Active Tracks: {len(tracked_vehicles)}")

    cap.release()
    writer.release()
    total_elapsed = time.perf_counter() - start_time
    avg_fps = frame_idx / total_elapsed if total_elapsed > 0 else 0.0

    print(f"\n      Processing completed: {frame_idx} frames in {total_elapsed:.2f}s ({avg_fps:.1f} FPS)")
    if two_stage or batched_crops:
        mode_str = 'batched' if batched_crops else 'two-stage'
        print(f"      {mode_str} stats: {_total_crop_detections} crop detections, "
              f"{_invalid_crops} invalid crops, {_model_calls} model calls")

    # 4. Write CSV audit log
    print(f"\n[4/4] Writing helmet safety audit log to '{out_csv_path}'...")
    fieldnames = [
        "track_id",
        "vehicle_class",
        "first_frame",
        "last_frame",
        "duration_frames",
        "first_timestamp_sec",
        "last_timestamp_sec",
        "final_status",
        "best_confidence",
        "reason",
        "evidence_crop_path"
    ]

    with open(out_csv_path, mode="w", newline="", encoding="utf-8") as f:
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
        csv_writer.writeheader()
        for t_id in sorted(track_states.keys()):
            st = track_states[t_id]
            csv_writer.writerow({
                "track_id": st.track_id,
                "vehicle_class": st.vehicle_class,
                "first_frame": st.first_frame,
                "last_frame": st.last_frame,
                "duration_frames": st.last_frame - st.first_frame + 1,
                "first_timestamp_sec": round(st.first_timestamp, 2),
                "last_timestamp_sec": round(st.last_timestamp, 2),
                "final_status": st.final_status.value,
                "best_confidence": round(st.best_conf, 4),
                "reason": st.reason,
                "evidence_crop_path": st.evidence_crop_path or "N/A"
            })

    print(f"      Logged {len(track_states)} tracked vehicle records.")

    # Optional SQLite persistence (Phase 7)
    db_events_inserted = 0
    if db_path:
        from database import DatabaseManager, EventRepository, SecurityEventRecord
        from datetime import datetime, timezone
        db_mgr = DatabaseManager(db_path)
        repo = EventRepository(db_mgr)
        active_run_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

        for t_id in sorted(track_states.keys()):
            st = track_states[t_id]
            evt_id = EventRepository.generate_event_id(
                processing_run_id=active_run_id,
                camera_id=camera_id,
                event_type="HELMET_ASSESSMENT",
                track_id=st.track_id,
                frame_index=st.first_frame,
                qualifier=st.final_status.value
            )
            needs_rev = (st.final_status == HelmetClassification.NO_HELMET_DETECTED) or (st.final_status == HelmetClassification.UNCERTAIN)
            rec = SecurityEventRecord(
                event_id=evt_id,
                event_type="HELMET_ASSESSMENT",
                timestamp=datetime.now(timezone.utc).isoformat(),
                camera_id=camera_id,
                processing_run_id=active_run_id,
                track_id=st.track_id,
                vehicle_class=st.vehicle_class,
                helmet_status=st.final_status.value,
                helmet_confidence=st.best_conf if st.best_conf > 0 else None,
                frame_index=st.first_frame,
                video_time_sec=st.first_timestamp,
                bbox=st.latest_bbox,
                evidence_path=st.evidence_crop_path,
                needs_review=needs_rev,
                review_status="PENDING" if needs_rev else "CONFIRMED",
                reviewer_notes=st.reason
            )
            inserted, _ = repo.insert_event(rec)
            if inserted:
                db_events_inserted += 1

        print(f"[INFO] Persisted {db_events_inserted} helmet assessment events to SQLite database: {db_path}")

    # Verification
    if out_video_path.exists() and out_video_path.stat().st_size > 0:
        print(f"[+] Output video verified: {out_video_path} ({out_video_path.stat().st_size / (1024*1024):.2f} MB)")
    else:
        print(f"[-] Missing or empty video output at {out_video_path}")
        return False

    if out_csv_path.exists():
        print(f"[+] Output CSV verified:   {out_csv_path} ({out_csv_path.stat().st_size} bytes)")
    else:
        print(f"[-] Missing CSV output at {out_csv_path}")
        return False

    print("\n" + "=" * 70)
    print("Pipeline status: SUCCESS")
    print("=" * 70)
    return True


def main():
    parser = argparse.ArgumentParser(description="CampusSecurityAI - Video Helmet Safety Pipeline")
    parser.add_argument("--input", "-i", default="data/test_videos/sample_feed.mp4", help="Input video file")
    parser.add_argument("--output", "-o", default="outputs/helmet_detection/helmet_tracking_output.mp4", help="Output annotated video")
    parser.add_argument("--csv", "-c", default="outputs/helmet_detection/helmet_audit_log.csv", help="Output audit log CSV")
    parser.add_argument("--evidence-dir", default="outputs/helmet_detection/evidence", help="Evidence crops directory")
    parser.add_argument("--vehicle-model", default="models/yolo11s.pt", help="Vehicle YOLO model weights")
    parser.add_argument("--helmet-model", default="models/helmet_detector.pt", help="Helmet YOLO model weights")
    parser.add_argument("--conf-vehicle", type=float, default=0.25, help="Vehicle detection confidence threshold")
    parser.add_argument("--conf-helmet", type=float, default=0.25, help="Helmet detection confidence threshold")
    parser.add_argument("--device", default=None, help="Device ('0', 'cpu', None for auto)")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames to process")
    parser.add_argument("--db", default=None, help="Path to SQLite database to persist helmet assessment events (Phase 7)")
    parser.add_argument("--run-id", default=None, help="Processing run identifier for SQLite event deduplication")
    parser.add_argument("--camera-id", default="cam_gate_main", help="Camera identifier for audit logs")
    parser.add_argument("--two-stage", action="store_true",
                        help="Experimental: run helmet detection on per-motorcycle rider-zone crops "
                             "extracted from the original-resolution frame (not the downscaled full frame).")
    parser.add_argument("--batched", action="store_true",
                        help="Experimental: like --two-stage but sends ALL motorcycle crops in ONE "
                             "batched model.predict() call per frame instead of N separate calls.")
    parser.add_argument("--crop-imgsz", type=int, default=320,
                        help="Helmet model inference resolution in two-stage/batched mode (default: 320).")

    args = parser.parse_args()

    success = process_video_helmets(
        input_video=args.input,
        output_video=args.output,
        output_csv=args.csv,
        evidence_dir=args.evidence_dir,
        vehicle_model_path=args.vehicle_model,
        helmet_model_path=args.helmet_model,
        conf_vehicle=args.conf_vehicle,
        conf_helmet=args.conf_helmet,
        device=args.device,
        max_frames=args.max_frames,
        db_path=args.db,
        run_id=args.run_id,
        camera_id=args.camera_id,
        two_stage=args.two_stage,
        batched_crops=args.batched,
        crop_imgsz=args.crop_imgsz,
    )
    sys.exit(0 if success else 1)



if __name__ == "__main__":
    main()
