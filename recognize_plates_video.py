"""
recognize_plates_video.py - Vehicle Tracking and Licence Plate Recognition Pipeline
CampusSecurityAI Phase 5.
Combines YOLO11 vehicle tracking (ByteTrack), YOLO licence plate detection,
and EasyOCR character recognition into a unified video processing pipeline.
"""

import argparse
import csv
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

# Re-use existing Phase 2 & Phase 3 tracking architecture
from tracking.vehicle_tracker import VehicleTracker, TrackedVehicle
# Phase 5 Plate Detector and OCR
from detection.plate_detector import LicensePlateDetector, PlateDetection
from recognition.plate_ocr import LicensePlateOCR, OCRResult


@dataclass
class TrackPlateState:
    """Maintains plate recognition history and consensus for an individual vehicle track."""
    track_id: int
    class_name: str
    first_frame: int
    last_frame: int
    first_timestamp: float
    last_timestamp: float
    best_det_conf: float = 0.0
    latest_plate_bbox: Optional[Tuple[float, float, float, float]] = None
    ocr_readings: List[OCRResult] = field(default_factory=list)
    best_ocr_result: Optional[OCRResult] = None
    evidence_crop_path: Optional[str] = None
    last_ocr_frame: int = -100

    def add_reading(
        self,
        plate_det: PlateDetection,
        ocr_res: OCRResult,
        frame_idx: int,
        timestamp_sec: float,
        crop_img: Optional[np.ndarray] = None,
        crops_dir: Optional[Path] = None
    ) -> None:
        """Register a new plate observation and update consensus."""
        self.last_frame = frame_idx
        self.last_timestamp = timestamp_sec
        self.latest_plate_bbox = plate_det.bbox

        if plate_det.confidence > self.best_det_conf:
            self.best_det_conf = plate_det.confidence

        self.last_ocr_frame = frame_idx

        # Only store non-empty OCR readings
        if ocr_res.raw_text.strip():
            self.ocr_readings.append(ocr_res)

            # Update best candidate
            if self.best_ocr_result is None:
                self.best_ocr_result = ocr_res
            else:
                # Prioritize valid Indian registration format, then higher confidence
                curr_is_valid = self.best_ocr_result.is_valid_format
                new_is_valid = ocr_res.is_valid_format

                if new_is_valid and not curr_is_valid:
                    self.best_ocr_result = ocr_res
                elif new_is_valid == curr_is_valid and ocr_res.confidence > self.best_ocr_result.confidence:
                    self.best_ocr_result = ocr_res

            # Save highest-quality evidence crop
            if crop_img is not None and crops_dir is not None:
                if self.evidence_crop_path is None or (ocr_res.confidence >= self.best_ocr_result.confidence):
                    crop_filename = crops_dir / f"track_{self.track_id}_plate.jpg"
                    cv2.imwrite(str(crop_filename), crop_img)
                    self.evidence_crop_path = str(crop_filename)


def associate_plates_to_vehicles(
    plates: List[PlateDetection],
    vehicles: List[TrackedVehicle]
) -> List[Tuple[PlateDetection, Optional[TrackedVehicle]]]:
    """
    Associate plate detections with tracked vehicles using spatial containment and overlap.

    Args:
        plates: List of detected licence plate bounding boxes.
        vehicles: List of active tracked vehicles in the frame.

    Returns:
        List of (PlateDetection, Optional[TrackedVehicle]) associations.
    """
    associations: List[Tuple[PlateDetection, Optional[TrackedVehicle]]] = []

    for plate in plates:
        px1, py1, px2, py2 = plate.bbox
        plate_cx = (px1 + px2) / 2.0
        plate_cy = (py1 + py2) / 2.0
        plate_area = max(1.0, (px2 - px1) * (py2 - py1))

        best_match: Optional[TrackedVehicle] = None
        best_score: float = 0.0

        for veh in vehicles:
            if veh.track_id is None:
                continue

            vx1, vy1, vx2, vy2 = veh.bbox

            # Check if plate center is inside vehicle bounding box
            center_inside = (vx1 <= plate_cx <= vx2) and (vy1 <= plate_cy <= vy2)

            # Calculate intersection area
            ix1 = max(px1, vx1)
            iy1 = max(py1, vy1)
            ix2 = min(px2, vx2)
            iy2 = min(py2, vy2)

            inter_w = max(0.0, ix2 - ix1)
            inter_h = max(0.0, iy2 - iy1)
            inter_area = inter_w * inter_h
            overlap_ratio = inter_area / plate_area

            # Score is high if center is inside or overlap is substantial
            score = (1.0 if center_inside else 0.0) + overlap_ratio

            if score > 0.5 and score > best_score:
                best_score = score
                best_match = veh

        associations.append((plate, best_match))

    return associations


def process_video_plates(
    video_path: str,
    output_video_path: str = "outputs/plates_annotated.mp4",
    output_csv_path: str = "outputs/plate_recognitions.csv",
    crops_dir: str = "outputs/plate_crops",
    vehicle_model_path: str = "models/yolo11s.pt",
    plate_model_path: str = "models/license_plate.pt",
    device: Optional[str] = None,
    ocr_interval_frames: int = 5,
    plate_conf: float = 0.25,
    vehicle_conf: float = 0.25,
    db_path: Optional[str] = None,
    run_id: Optional[str] = None,
    camera_id: str = "cam_gate_main"
) -> bool:

    """
    Process video with vehicle tracking, plate detection, OCR recognition, and CSV logging.
    """
    video_file = Path(video_path)
    if not video_file.is_file():
        print(f"[-] Video file not found: {video_file.resolve()}")
        return False

    out_video_file = Path(output_video_path)
    out_csv_file = Path(output_csv_path)
    crops_path = Path(crops_dir)

    out_video_file.parent.mkdir(parents=True, exist_ok=True)
    out_csv_file.parent.mkdir(parents=True, exist_ok=True)
    crops_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("CampusSecurityAI - Tracked Vehicle Licence Plate Recognition Pipeline")
    print("=" * 70)
    print(f"Input Video:        {video_file.resolve()}")
    print(f"Output Video:       {out_video_file.resolve()}")
    print(f"Output CSV:         {out_csv_file.resolve()}")
    print(f"Evidence Directory: {crops_path.resolve()}")

    # 1. Initialize models
    print("\n[1/4] Initializing AI Models...")
    try:
        tracker = VehicleTracker(
            model_path=vehicle_model_path,
            conf_threshold=vehicle_conf,
            device=device
        )
        print(f"      Vehicle Tracker: {tracker.device_name}")

        plate_detector = LicensePlateDetector(
            model_path=plate_model_path,
            conf_threshold=plate_conf,
            device=device
        )
        print(f"      Plate Detector:  {plate_detector.device_name}")

        use_gpu = (device != "cpu") if device is not None else None
        ocr_engine = LicensePlateOCR(use_gpu=use_gpu)
        print(f"      OCR Engine:      {ocr_engine.device_name}")
    except Exception as e:
        print(f"[-] Model initialization failed: {e}")
        return False

    # 2. Open Video Stream
    print("\n[2/4] Opening video stream...")
    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        print(f"[-] Failed to open video: {video_file}")
        return False

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"      Resolution: {width}x{height} | FPS: {fps:.2f} | Frames: {total_frames}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(str(out_video_file), fourcc, fps, (width, height))
    if not out_writer.isOpened():
        print(f"[-] Failed to create video writer at {out_video_file}")
        cap.release()
        return False

    # Tracking state map: track_id -> TrackPlateState
    track_registry: Dict[int, TrackPlateState] = {}

    frame_idx = 0
    t_start = time.perf_counter()

    print("\n[3/4] Processing frames...")
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        frame_idx += 1
        timestamp_sec = frame_idx / fps

        # 1. Track vehicles
        tracked_vehicles = tracker.track(frame, persist=True)

        # 2. Detect licence plates in frame
        plate_detections = plate_detector.detect(frame)

        # 3. Associate plates to tracked vehicles
        associations = associate_plates_to_vehicles(plate_detections, tracked_vehicles)

        # 4. Crop and OCR where appropriate
        annotated = frame.copy()

        # Update and OCR associated vehicles
        for plate_det, matched_veh in associations:
            if matched_veh is not None and matched_veh.track_id is not None:
                tid = matched_veh.track_id

                if tid not in track_registry:
                    track_registry[tid] = TrackPlateState(
                        track_id=tid,
                        class_name=matched_veh.class_name,
                        first_frame=frame_idx,
                        last_frame=frame_idx,
                        first_timestamp=timestamp_sec,
                        last_timestamp=timestamp_sec,
                        best_det_conf=plate_det.confidence
                    )

                state = track_registry[tid]

                # Run OCR only if interval elapsed to avoid redundant per-frame inference
                should_run_ocr = (frame_idx - state.last_ocr_frame >= ocr_interval_frames)

                if should_run_ocr:
                    px1, py1, px2, py2 = [int(round(c)) for c in plate_det.bbox]
                    crop_x1 = max(0, px1 - 4)
                    crop_y1 = max(0, py1 - 4)
                    crop_x2 = min(width, px2 + 4)
                    crop_y2 = min(height, py2 + 4)

                    if crop_x2 > crop_x1 and crop_y2 > crop_y1:
                        crop_img = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                        ocr_result = ocr_engine.read_plate(crop_img, preprocess=True)
                        state.add_reading(
                            plate_det=plate_det,
                            ocr_res=ocr_result,
                            frame_idx=frame_idx,
                            timestamp_sec=timestamp_sec,
                            crop_img=crop_img,
                            crops_dir=crops_path
                        )
                else:
                    state.last_frame = frame_idx
                    state.last_timestamp = timestamp_sec
                    state.latest_plate_bbox = plate_det.bbox

            # Draw plate bounding box (Gold/Amber)
            px1, py1, px2, py2 = [int(round(c)) for c in plate_det.bbox]
            cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 215, 255), 2)

        # Draw vehicle bounding boxes and current plate candidate
        for veh in tracked_vehicles:
            vx1, vy1, vx2, vy2 = [int(round(c)) for c in veh.bbox]
            color = (255, 128, 0)  # Default blue/orange

            cv2.rectangle(annotated, (vx1, vy1), (vx2, vy2), color, 2)

            # Label text
            tid_str = f"ID:{veh.track_id}" if veh.track_id is not None else "NEW"
            veh_label = f"{tid_str} {veh.class_name}"

            # Plate candidate label if available
            plate_str = "PLATE: UNKNOWN"
            review_tag = ""
            if veh.track_id is not None and veh.track_id in track_registry:
                st = track_registry[veh.track_id]
                if st.best_ocr_result and st.best_ocr_result.normalized_text:
                    plate_str = f"PLATE: {st.best_ocr_result.normalized_text}"
                    if st.best_ocr_result.needs_review:
                        review_tag = " [REVIEW]"
                elif st.ocr_readings:
                    plate_str = "PLATE: UNREADABLE"

            # Draw header tag
            tag_text = f"{veh_label} | {plate_str}{review_tag}"
            (tw, th), b = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tag_y1 = max(0, vy1 - th - b - 6)
            cv2.rectangle(annotated, (vx1, tag_y1), (vx1 + tw + 8, vy1), (20, 20, 20), -1)
            cv2.putText(
                annotated,
                tag_text,
                (vx1 + 4, vy1 - b - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        # Write frame to output video
        out_writer.write(annotated)

        if frame_idx % 25 == 0 or frame_idx == total_frames:
            elapsed = time.perf_counter() - t_start
            cur_fps = frame_idx / elapsed if elapsed > 0 else 0
            print(f"      Frame {frame_idx}/{total_frames} ({cur_fps:.1f} FPS) - Active Tracks: {len(track_registry)}")

    cap.release()
    out_writer.release()
    total_time = time.perf_counter() - t_start
    avg_fps = frame_idx / total_time if total_time > 0 else 0
    print(f"\n      Processing completed: {frame_idx} frames in {total_time:.2f}s ({avg_fps:.1f} FPS)")

    # 4. Generate CSV Audit Log
    print(f"\n[4/4] Writing recognition audit log to '{out_csv_file}'...")
    csv_fields = [
        "record_id",
        "first_frame",
        "last_frame",
        "first_timestamp_sec",
        "last_timestamp_sec",
        "tracking_id",
        "vehicle_class",
        "plate_det_confidence",
        "raw_ocr_text",
        "normalized_plate",
        "ocr_confidence",
        "is_valid_format",
        "needs_review",
        "state_code",
        "state_name",
        "evidence_image"
    ]

    with open(out_csv_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()

        record_id = 1
        for tid, st in sorted(track_registry.items()):
            best_res = st.best_ocr_result

            row = {
                "record_id": record_id,
                "first_frame": st.first_frame,
                "last_frame": st.last_frame,
                "first_timestamp_sec": round(st.first_timestamp, 2),
                "last_timestamp_sec": round(st.last_timestamp, 2),
                "tracking_id": st.track_id,
                "vehicle_class": st.class_name,
                "plate_det_confidence": round(st.best_det_conf, 4),
                "raw_ocr_text": best_res.raw_text if best_res else "",
                "normalized_plate": best_res.normalized_text if best_res else "",
                "ocr_confidence": round(best_res.confidence, 4) if best_res else 0.0,
                "is_valid_format": best_res.is_valid_format if best_res else False,
                "needs_review": best_res.needs_review if best_res else True,
                "state_code": best_res.state_code if best_res else "",
                "state_name": best_res.state_name if best_res else "",
                "evidence_image": st.evidence_crop_path or ""
            }
            writer.writerow(row)
            record_id += 1

    print(f"      Logged {len(track_registry)} tracked vehicle records.")

    # Optional SQLite persistence (Phase 7)
    db_events_inserted = 0
    if db_path:
        from database import DatabaseManager, EventRepository, SecurityEventRecord
        from datetime import datetime, timezone
        db_mgr = DatabaseManager(db_path)
        repo = EventRepository(db_mgr)
        active_run_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

        for tid, st in sorted(track_registry.items()):
            best_res = st.best_ocr_result
            evt_id = EventRepository.generate_event_id(
                processing_run_id=active_run_id,
                camera_id=camera_id,
                event_type="PLATE_RECOGNITION",
                track_id=st.track_id,
                frame_index=st.first_frame,
                qualifier=best_res.normalized_text if best_res else "no_plate"
            )
            rec = SecurityEventRecord(
                event_id=evt_id,
                event_type="PLATE_RECOGNITION",
                timestamp=datetime.now(timezone.utc).isoformat(),
                camera_id=camera_id,
                processing_run_id=active_run_id,
                track_id=st.track_id,
                vehicle_class=st.class_name,
                raw_ocr_text=best_res.raw_text if best_res else None,
                normalized_plate=best_res.normalized_text if best_res else None,
                plate_confidence=st.best_det_conf if st.best_det_conf > 0 else None,
                ocr_confidence=best_res.confidence if best_res else None,
                is_valid_format=best_res.is_valid_format if best_res else None,
                state_code=best_res.state_code if best_res else None,
                state_name=best_res.state_name if best_res else None,
                frame_index=st.first_frame,
                video_time_sec=st.first_timestamp,
                bbox=st.latest_plate_bbox,
                evidence_path=st.evidence_crop_path,
                needs_review=best_res.needs_review if best_res else True,
                review_status="PENDING" if (best_res and best_res.needs_review) else "CONFIRMED"
            )
            inserted, _ = repo.insert_event(rec)
            if inserted:
                db_events_inserted += 1

        print(f"[INFO] Persisted {db_events_inserted} plate recognition events to SQLite database: {db_path}")

    # Verification of outputs
    print("\nVerifying video pipeline artifacts...")
    v_ok = out_video_file.is_file() and out_video_file.stat().st_size > 0
    c_ok = out_csv_file.is_file() and out_csv_file.stat().st_size > 0

    if v_ok:
        print(f"[+] Output video verified: {out_video_file} ({out_video_file.stat().st_size / (1024*1024):.2f} MB)")
    else:
        print(f"[-] Output video missing or empty: {out_video_file}")

    if c_ok:
        print(f"[+] Output CSV verified:   {out_csv_file} ({out_csv_file.stat().st_size} bytes)")
    else:
        print(f"[-] Output CSV missing or empty: {out_csv_file}")

    success = v_ok and c_ok
    print("\n" + "=" * 70)
    print(f"Pipeline status: {'SUCCESS' if success else 'FAILED'}")
    print("=" * 70)
    return success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CampusSecurityAI Phase 5 Plate Recognition Video Pipeline")
    parser.add_argument("--video", default="data/test_videos/sample_feed.mp4", help="Path to input video")
    parser.add_argument("--output", default="outputs/plates_annotated.mp4", help="Path to output annotated video")
    parser.add_argument("--csv", default="outputs/plate_recognitions.csv", help="Path to output CSV log")
    parser.add_argument("--crops-dir", default="outputs/plate_crops", help="Path to evidence crop directory")
    parser.add_argument("--device", default=None, help="Device ('0', 'cpu', or None for auto)")
    parser.add_argument("--interval", type=int, default=5, help="OCR frame interval per track")
    parser.add_argument("--plate-conf", type=float, default=0.25, help="Plate detector confidence threshold")
    parser.add_argument("--vehicle-conf", type=float, default=0.25, help="Vehicle detector confidence threshold")
    parser.add_argument("--db", default=None, help="Path to SQLite database to persist plate recognition events (Phase 7)")
    parser.add_argument("--run-id", default=None, help="Processing run identifier for SQLite event deduplication")
    parser.add_argument("--camera-id", default="cam_gate_main", help="Camera identifier for audit logs")

    args = parser.parse_args()

    ok = process_video_plates(
        video_path=args.video,
        output_video_path=args.output,
        output_csv_path=args.csv,
        crops_dir=args.crops_dir,
        device=args.device,
        ocr_interval_frames=args.interval,
        plate_conf=args.plate_conf,
        vehicle_conf=args.vehicle_conf,
        db_path=args.db,
        run_id=args.run_id,
        camera_id=args.camera_id
    )

    sys.exit(0 if ok else 1)

