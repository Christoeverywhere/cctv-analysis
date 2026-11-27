"""
live_pipeline.py - Unified Live RTSP Processing Coordinator for CampusSecurityAI
Phase 11: Connects decoupled RTSP capture worker to the multi-model inference pipeline,
managing state resets across stream reconnections and persisting security events.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Phase 3-7 Core Subsystems
from tracking.vehicle_tracker import VehicleTracker, TrackedVehicle
from processing.entry_exit_counter import EntryExitCounter, VirtualLine, CrossingEvent
from detection.plate_detector import LicensePlateDetector, PlateDetection
from recognition.plate_ocr import LicensePlateOCR, OCRResult
from detection.helmet_detector import HelmetDetector, HelmetDetection
from processing.helmet_assessor import (
    HelmetAssessor,
    HelmetClassification,
    VehicleHelmetAssessment
)
from database import (
    DatabaseManager,
    EventRepository,
    EventType,
    ReviewStatus,
    SecurityEventRecord
)

# Phase 9 Shared Unified State & Association
from run_pipeline import TrackUnifiedState, associate_plates_to_vehicles

# Phase 11 RTSP Modules
from rtsp.capture_worker import (
    CapturedFrame,
    ConnectionState,
    RTSPCaptureWorker,
    RTSPStreamConfig,
    sanitize_rtsp_url,
)
from rtsp.status_monitor import (
    CameraStatus,
    get_default_status_path,
    save_camera_status,
)


def run_live_rtsp_pipeline(
    camera_config: RTSPStreamConfig,
    cap_factory: Optional[Callable[[str], Any]] = None,
    output_csv: Optional[Union[str, Path]] = None,
    evidence_dir: Optional[Union[str, Path]] = None,
    db_path: Optional[Union[str, Path]] = None,
    run_id: Optional[str] = None,
    line_coords: Tuple[float, float, float, float] = (0.1, 0.5, 0.9, 0.5),
    entry_direction: str = "A_to_B",
    hysteresis_px: float = 10.0,
    vehicle_model_path: str = "models/yolo11s.pt",
    plate_model_path: str = "models/license_plate.pt",
    helmet_model_path: str = "models/helmet_detector.pt",
    conf_vehicle: float = 0.25,
    conf_plate: float = 0.25,
    conf_helmet: float = 0.25,
    ocr_interval_frames: int = 5,
    max_frames: Optional[int] = None,
    max_duration_sec: Optional[float] = None,
    device: Optional[str] = None,
    skip_counting: bool = False,
    skip_plate: bool = False,
    skip_helmet: bool = False,
    status_interval_sec: float = 1.0,
    stop_event: Optional[threading.Event] = None
) -> Dict[str, Any]:
    """
    Executes the live RTSP CCTV security processing pipeline.
    Decouples frame capture into a background worker thread, controls inference latency,
    safely resets tracking state across reconnections, and persists events to SQLite.
    """
    active_run_id = run_id or f"rtsp_{camera_config.camera_id}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    camera_id = camera_config.camera_id
    sanitized_url = sanitize_rtsp_url(camera_config.rtsp_url)

    # Resolve output directories
    evidence_p = Path(evidence_dir or f"outputs/{active_run_id}_evidence").resolve()
    evidence_p.mkdir(parents=True, exist_ok=True)
    status_file_p = camera_config.status_file or get_default_status_path(camera_id)

    print("\n" + "=" * 70)
    print("CampusSecurityAI - Live Secure RTSP Stream Pipeline")
    print("=" * 70)
    print(f"Camera ID:        {camera_id}")
    print(f"RTSP Stream URL:  {sanitized_url}")
    print(f"Queue Size:       {camera_config.queue_size} frames (Policy: {camera_config.drop_policy})")
    print(f"Processing Run:   {active_run_id}")
    print(f"Evidence Dir:     {evidence_p}")
    print(f"Status File:      {status_file_p}")
    if db_path:
        print(f"SQLite Database:  {Path(db_path).resolve()}")

    # 1. Initialize AI Models & Subsystems (Once per session)
    print(f"\n[1/3] Initializing Neural Models & State Machines...")

    # Vehicle Tracker
    tracker = VehicleTracker(
        model_path=vehicle_model_path,
        conf_threshold=conf_vehicle,
        device=device
    )
    tracker.reset()
    print(f"      Vehicle Tracker:  {tracker.device_name}")

    # Virtual Line Counter
    counter: Optional[EntryExitCounter] = None
    if not skip_counting:
        vline = VirtualLine(
            x1=line_coords[0],
            y1=line_coords[1],
            x2=line_coords[2],
            y2=line_coords[3],
            normalized=True
        )
        counter = EntryExitCounter(
            line=vline,
            entry_direction=entry_direction,
            hysteresis_px=hysteresis_px,
            ref_point="bottom_center",
            allow_reentry=True,
            camera_id=camera_id
        )
        counter.reset()
        print(f"      Line Counter:     Active (Direction: {entry_direction})")
    else:
        print(f"      Line Counter:     Disabled")

    # Licence Plate Detector & EasyOCR
    plate_detector: Optional[LicensePlateDetector] = None
    ocr_engine: Optional[LicensePlateOCR] = None
    if not skip_plate:
        plate_detector = LicensePlateDetector(
            model_path=plate_model_path,
            conf_threshold=conf_plate,
            device=device
        )
        use_gpu_ocr = (device != "cpu") if device is not None else None
        ocr_engine = LicensePlateOCR(languages=["en"], use_gpu=use_gpu_ocr)
        print(f"      Plate Detector:   {plate_detector.device_name}")
        print(f"      EasyOCR Engine:   {ocr_engine.device_name}")
    else:
        print(f"      Plate Pipeline:   Disabled")

    # Motorcycle Helmet Assessor
    helmet_detector: Optional[HelmetDetector] = None
    helmet_assessor: Optional[HelmetAssessor] = None
    if not skip_helmet:
        helmet_detector = HelmetDetector(
            model_path=helmet_model_path,
            conf_threshold=conf_helmet,
            device=device
        )
        helmet_assessor = HelmetAssessor()
        print(f"      Helmet Detector:  {helmet_detector.device_name}")
    else:
        print(f"      Helmet Pipeline:  Disabled")

    # SQLite Database Repository
    repo: Optional[EventRepository] = None
    if db_path:
        try:
            db_mgr = DatabaseManager(Path(db_path))
            repo = EventRepository(db_mgr)
            print(f"      Database Repo:    Connected ({db_path})")
        except Exception as e:
            print(f"[WARN] Database initialization failed ({e}); proceeding in memory-only mode.", file=sys.stderr)
            repo = None

    # 2. Start Background Capture Worker
    print(f"\n[2/3] Spawning Background RTSP Capture Worker...")
    capture_worker = RTSPCaptureWorker(camera_config, cap_factory=cap_factory)
    capture_worker.start()

    # Pipeline Processing State
    track_registry: Dict[int, TrackUnifiedState] = {}
    all_crossings: List[CrossingEvent] = []
    frames_processed = 0
    db_events_inserted = 0

    # Generational tracking state for reconnection handling
    current_reconnect_generation = 0
    t_pipeline_start = time.perf_counter()
    last_status_write = 0.0

    # Ensure stop_event is available
    internal_stop = stop_event or threading.Event()

    print(f"\n[3/3] Inference Processing Active (Press Ctrl+C to Stop)...")

    try:
        while not internal_stop.is_set():
            # Check maximum duration if configured
            elapsed_total = time.perf_counter() - t_pipeline_start
            if max_duration_sec is not None and elapsed_total >= max_duration_sec:
                print(f"\n[INFO] Reached max_duration_sec ({max_duration_sec}s). Stopping.")
                break

            # Check maximum frames if configured
            if max_frames is not None and frames_processed >= max_frames:
                print(f"\n[INFO] Reached max_frames ({max_frames}). Stopping.")
                break

            # Poll next frame from bounded queue
            packet = capture_worker.get_frame(timeout=0.2)

            now_perf = time.perf_counter()

            # Periodic status file update
            if now_perf - last_status_write >= status_interval_sec:
                worker_telemetry = capture_worker.get_telemetry()
                processed_fps = frames_processed / elapsed_total if elapsed_total > 0 else 0.0

                detection_health = (
                    "ACTIVE" if frames_processed > 0 and worker_telemetry["connection_state"] == "CONNECTED"
                    else "IDLE" if worker_telemetry["connection_state"] == "CONNECTED"
                    else "OFFLINE"
                )

                status_obj = CameraStatus(
                    camera_id=camera_id,
                    sanitized_url=sanitized_url,
                    connection_state=worker_telemetry["connection_state"],
                    detection_health=detection_health,
                    last_frame_timestamp=worker_telemetry["last_frame_timestamp"],
                    capture_fps=worker_telemetry["capture_fps"],
                    processed_fps=round(processed_fps, 2),
                    queue_depth=worker_telemetry["queue_depth"],
                    queue_capacity=camera_config.queue_size,
                    drop_policy=camera_config.drop_policy,
                    frames_captured=worker_telemetry["frames_captured"],
                    frames_processed=frames_processed,
                    frames_dropped=worker_telemetry["frames_dropped"],
                    frames_failed=worker_telemetry["frames_failed"],
                    reconnect_count=worker_telemetry["reconnect_count"],
                    reconnect_generation=worker_telemetry["reconnect_generation"],
                    last_error=worker_telemetry["last_error"],
                    updated_at=datetime.now(timezone.utc).isoformat()
                )
                try:
                    save_camera_status(status_obj, status_file_p)
                except Exception as e:
                    print(f"[WARN] Failed to write status file: {e}", file=sys.stderr)
                last_status_write = now_perf

            # Queue empty: inspect worker health
            if packet is None:
                worker_state = capture_worker.state
                if worker_state == ConnectionState.DISCONNECTED and capture_worker.frame_queue.empty():
                    print(f"\n[INFO] Camera worker disconnected permanently. Terminating pipeline.")
                    break
                continue

            # Frame Received: Inspect Reconnect Generation
            if current_reconnect_generation == 0:
                # First frame received
                current_reconnect_generation = packet.reconnect_generation
            elif packet.reconnect_generation != current_reconnect_generation:
                # Reconnection occurred! Reset active tracking & counter trajectories
                print(
                    f"\n[CAMERA RECONNECTED] Stream resumed after disconnect "
                    f"(Gen {current_reconnect_generation} -> {packet.reconnect_generation}). "
                    f"Resetting active trajectories to prevent phantom line-crossings."
                )
                tracker.reset()
                if counter is not None:
                    counter.reset_active_trajectories()
                current_reconnect_generation = packet.reconnect_generation

            frame = packet.frame
            height, width = frame.shape[:2]
            frame_idx = packet.frame_id
            timestamp_sec = packet.monotonic_time - t_pipeline_start
            timestamp_iso = datetime.fromtimestamp(packet.capture_time, tz=timezone.utc).isoformat()

            # --- A. Vehicle Tracking ---
            tracked_vehicles = tracker.track(frame)

            for veh in tracked_vehicles:
                if veh.track_id is not None:
                    tid = veh.track_id
                    if tid not in track_registry:
                        track_registry[tid] = TrackUnifiedState(
                            track_id=tid,
                            vehicle_class=veh.class_name,
                            first_frame=frame_idx,
                            last_frame=frame_idx,
                            first_timestamp_sec=timestamp_sec,
                            last_timestamp_sec=timestamp_sec,
                            latest_bbox=veh.bbox
                        )
                        if veh.class_name != "motorcycle":
                            track_registry[tid].helmet_status = HelmetClassification.NOT_APPLICABLE
                    else:
                        track_registry[tid].update_telemetry(veh.bbox, frame_idx, timestamp_sec)

            # --- B. Virtual Line Entry/Exit Counting ---
            if counter is not None:
                new_crossings = counter.update(
                    tracked_vehicles=tracked_vehicles,
                    frame_idx=frame_idx,
                    frame_width=width,
                    frame_height=height,
                    video_time_sec=timestamp_sec
                )
                for c_evt in new_crossings:
                    all_crossings.append(c_evt)
                    crossing_evidence_path = None

                    if c_evt.tracking_id in track_registry:
                        track_registry[c_evt.tracking_id].record_crossing(c_evt)

                        # Save crossing snapshot
                        crossings_dir = evidence_p / "crossings"
                        crossings_dir.mkdir(parents=True, exist_ok=True)
                        snap_file = crossings_dir / f"track_{c_evt.tracking_id}_{c_evt.direction.lower()}.jpg"
                        try:
                            cv2.imwrite(str(snap_file), frame)
                            track_registry[c_evt.tracking_id].crossing_evidence_path = str(snap_file)
                            crossing_evidence_path = str(snap_file)
                        except Exception as e:
                            print(f"[WARN] Failed to write crossing evidence: {e}", file=sys.stderr)

                    # Persist ENTRY_EXIT Event Immediately to SQLite
                    if repo is not None:
                        evt_id = EventRepository.generate_event_id(
                            processing_run_id=active_run_id,
                            camera_id=camera_id,
                            event_type=EventType.ENTRY_EXIT.value,
                            track_id=c_evt.tracking_id,
                            frame_index=c_evt.frame_index,
                            qualifier=c_evt.direction
                        )
                        rec = SecurityEventRecord(
                            event_id=evt_id,
                            event_type=EventType.ENTRY_EXIT.value,
                            timestamp=timestamp_iso,
                            camera_id=camera_id,
                            processing_run_id=active_run_id,
                            track_id=c_evt.tracking_id,
                            vehicle_class=c_evt.vehicle_class,
                            direction=c_evt.direction,
                            plate_confidence=c_evt.confidence,
                            frame_index=c_evt.frame_index,
                            video_time_sec=c_evt.video_time_sec,
                            bbox=c_evt.bbox,
                            evidence_path=crossing_evidence_path,
                            needs_review=False,
                            review_status=ReviewStatus.CONFIRMED.value
                        )
                        try:
                            inserted, _ = repo.insert_event(rec)
                            if inserted:
                                db_events_inserted += 1
                        except Exception as e:
                            print(f"[WARN] Database persistence failed for crossing event: {e}", file=sys.stderr)

            # --- C. Licence Plate Detection & OCR ---
            if plate_detector is not None and ocr_engine is not None:
                plate_detections = plate_detector.detect(frame)
                associations = associate_plates_to_vehicles(plate_detections, tracked_vehicles)

                for plate_det, matched_veh in associations:
                    if matched_veh is not None and matched_veh.track_id is not None:
                        tid = matched_veh.track_id
                        state = track_registry[tid]

                        # Check OCR sampling interval per track
                        if (frame_idx - state.last_ocr_frame >= ocr_interval_frames):
                            px1, py1, px2, py2 = [int(round(c)) for c in plate_det.bbox]
                            crop_x1 = max(0, px1 - 4)
                            crop_y1 = max(0, py1 - 4)
                            crop_x2 = min(width, px2 + 4)
                            crop_y2 = min(height, py2 + 4)

                            if crop_x2 > crop_x1 and crop_y2 > crop_y1:
                                crop_img = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                                ocr_res = ocr_engine.read_plate(crop_img, preprocess=True)
                                state.add_plate_reading(
                                    plate_det=plate_det,
                                    ocr_res=ocr_res,
                                    frame_idx=frame_idx,
                                    crop_img=crop_img,
                                    evidence_dir=evidence_p
                                )

                                # Persist or Update PLATE_RECOGNITION event
                                if repo is not None and ocr_res.raw_text.strip():
                                    evt_id = EventRepository.generate_event_id(
                                        processing_run_id=active_run_id,
                                        camera_id=camera_id,
                                        event_type=EventType.PLATE_RECOGNITION.value,
                                        track_id=tid,
                                        frame_index=state.first_frame,
                                        qualifier=ocr_res.normalized_text or "plate"
                                    )
                                    needs_rev = ocr_res.needs_review
                                    rec = SecurityEventRecord(
                                        event_id=evt_id,
                                        event_type=EventType.PLATE_RECOGNITION.value,
                                        timestamp=timestamp_iso,
                                        camera_id=camera_id,
                                        processing_run_id=active_run_id,
                                        track_id=tid,
                                        vehicle_class=state.vehicle_class,
                                        raw_ocr_text=ocr_res.raw_text,
                                        normalized_plate=ocr_res.normalized_text,
                                        plate_confidence=plate_det.confidence,
                                        ocr_confidence=ocr_res.confidence,
                                        is_valid_format=ocr_res.is_valid_format,
                                        state_code=ocr_res.state_code,
                                        state_name=ocr_res.state_name,
                                        frame_index=frame_idx,
                                        video_time_sec=timestamp_sec,
                                        bbox=state.latest_bbox,
                                        evidence_path=state.plate_evidence_path,
                                        needs_review=needs_rev,
                                        review_status=ReviewStatus.PENDING.value if needs_rev else ReviewStatus.CONFIRMED.value
                                    )
                                    try:
                                        inserted, _ = repo.insert_event(rec)
                                        if inserted:
                                            db_events_inserted += 1
                                    except Exception as e:
                                        print(f"[WARN] Database persistence failed for plate event: {e}", file=sys.stderr)
                        else:
                            state.last_frame = frame_idx
                            state.latest_plate_bbox = plate_det.bbox

            # --- D. Helmet Safety Assessment ---
            if helmet_detector is not None and helmet_assessor is not None:
                motorcycles = [v for v in tracked_vehicles if v.class_name == "motorcycle"]
                if motorcycles:
                    helmet_detections = helmet_detector.detect(frame)
                    mc_bboxes = [m.bbox for m in motorcycles]
                    assigned_helmets = helmet_assessor.associate_helmets_to_motorcycles(mc_bboxes, helmet_detections)

                    for mc, h_list in zip(motorcycles, assigned_helmets):
                        if mc.track_id is not None and mc.track_id in track_registry:
                            assessment = helmet_assessor.assess_vehicle(
                                vehicle_class=mc.class_name,
                                vehicle_bbox=mc.bbox,
                                associated_helmets=h_list,
                                vehicle_id=mc.track_id
                            )
                            track_registry[mc.track_id].update_helmet_assessment(
                                assessment=assessment,
                                frame=frame,
                                evidence_dir=evidence_p
                            )

                            # Persist HELMET_ASSESSMENT event
                            if repo is not None and assessment.status != HelmetClassification.NOT_APPLICABLE:
                                evt_id = EventRepository.generate_event_id(
                                    processing_run_id=active_run_id,
                                    camera_id=camera_id,
                                    event_type=EventType.HELMET_ASSESSMENT.value,
                                    track_id=mc.track_id,
                                    frame_index=track_registry[mc.track_id].first_frame,
                                    qualifier=assessment.status.value
                                )
                                needs_rev = (assessment.status in [
                                    HelmetClassification.NO_HELMET_DETECTED,
                                    HelmetClassification.UNCERTAIN
                                ])
                                rec = SecurityEventRecord(
                                    event_id=evt_id,
                                    event_type=EventType.HELMET_ASSESSMENT.value,
                                    timestamp=timestamp_iso,
                                    camera_id=camera_id,
                                    processing_run_id=active_run_id,
                                    track_id=mc.track_id,
                                    vehicle_class=mc.class_name,
                                    helmet_status=assessment.status.value,
                                    helmet_confidence=assessment.confidence if assessment.confidence > 0 else None,
                                    frame_index=frame_idx,
                                    video_time_sec=timestamp_sec,
                                    bbox=mc.bbox,
                                    evidence_path=track_registry[mc.track_id].helmet_evidence_path,
                                    needs_review=needs_rev,
                                    review_status=ReviewStatus.PENDING.value if needs_rev else ReviewStatus.CONFIRMED.value,
                                    reviewer_notes=assessment.reason
                                )
                                try:
                                    inserted, _ = repo.insert_event(rec)
                                    if inserted:
                                        db_events_inserted += 1
                                except Exception as e:
                                    print(f"[WARN] Database persistence failed for helmet event: {e}", file=sys.stderr)

            frames_processed += 1

            if frames_processed % 20 == 0:
                elapsed = time.perf_counter() - t_pipeline_start
                curr_fps = frames_processed / elapsed if elapsed > 0 else 0.0
                telemetry = capture_worker.get_telemetry()
                print(
                    f"      Processed {frames_processed} frames ({curr_fps:.1f} FPS) | "
                    f"Queue: {telemetry['queue_depth']}/{camera_config.queue_size} | "
                    f"Dropped: {telemetry['frames_dropped']} | Reconnects: {telemetry['reconnect_count']}"
                )

    finally:
        # Stop capture worker cleanly
        print(f"\n[SHUTDOWN] Releasing capture resources and worker threads...")
        capture_worker.stop()

        total_elapsed = time.perf_counter() - t_pipeline_start
        final_processed_fps = frames_processed / total_elapsed if total_elapsed > 0 else 0.0
        worker_telemetry = capture_worker.get_telemetry()

        # Update status file to STOPPED
        final_status = CameraStatus(
            camera_id=camera_id,
            sanitized_url=sanitized_url,
            connection_state="STOPPED",
            detection_health="OFFLINE",
            last_frame_timestamp=worker_telemetry["last_frame_timestamp"],
            capture_fps=0.0,
            processed_fps=round(final_processed_fps, 2),
            queue_depth=0,
            queue_capacity=camera_config.queue_size,
            drop_policy=camera_config.drop_policy,
            frames_captured=worker_telemetry["frames_captured"],
            frames_processed=frames_processed,
            frames_dropped=worker_telemetry["frames_dropped"],
            frames_failed=worker_telemetry["frames_failed"],
            reconnect_count=worker_telemetry["reconnect_count"],
            reconnect_generation=worker_telemetry["reconnect_generation"],
            last_error=worker_telemetry["last_error"],
            updated_at=datetime.now(timezone.utc).isoformat()
        )
        try:
            save_camera_status(final_status, status_file_p)
        except Exception:
            pass

    print("\n" + "=" * 70)
    print("Live RTSP Session Completed")
    print(f"Camera ID:        {camera_id}")
    print(f"Frames Captured:  {worker_telemetry['frames_captured']}")
    print(f"Frames Dropped:   {worker_telemetry['frames_dropped']} ({camera_config.drop_policy})")
    print(f"Frames Processed: {frames_processed} ({final_processed_fps:.1f} FPS)")
    print(f"Reconnections:    {worker_telemetry['reconnect_count']}")
    print(f"Active Tracks:    {len(track_registry)}")
    print(f"Crossings:        {len(all_crossings)}")
    print(f"DB Events Added:  {db_events_inserted}")
    print("=" * 70)

    return {
        "camera_id": camera_id,
        "sanitized_url": sanitized_url,
        "frames_captured": worker_telemetry["frames_captured"],
        "frames_dropped": worker_telemetry["frames_dropped"],
        "frames_failed": worker_telemetry["frames_failed"],
        "frames_processed": frames_processed,
        "processed_fps": round(final_processed_fps, 2),
        "reconnect_count": worker_telemetry["reconnect_count"],
        "total_tracks": len(track_registry),
        "total_crossings": len(all_crossings),
        "entries": counter.total_entries if counter else 0,
        "exits": counter.total_exits if counter else 0,
        "db_events_inserted": db_events_inserted,
        "evidence_dir": str(evidence_p),
        "run_id": active_run_id,
        "elapsed_seconds": round(total_elapsed, 2)
    }
