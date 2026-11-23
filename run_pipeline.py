"""
run_pipeline.py - Unified Prerecorded Video Security Pipeline for CampusSecurityAI
Phase 9: Integrates YOLO11 vehicle tracking (ByteTrack), virtual-line entry/exit counting,
pretrained licence plate detection & EasyOCR, motorcycle helmet safety assessment,
and SQLite event persistence into a single end-to-end processing pipeline.
"""

import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Phase 3 Tracker
from tracking.vehicle_tracker import VehicleTracker, TrackedVehicle
# Phase 4 Virtual Line Counter
from processing.entry_exit_counter import EntryExitCounter, VirtualLine, CrossingEvent
# Phase 5 Plate Detector & OCR
from detection.plate_detector import LicensePlateDetector, PlateDetection
from recognition.plate_ocr import LicensePlateOCR, OCRResult
from recognition.plate_consensus import (
    MultiFramePlateConsensus,
    PlateCandidateObservation,
    ConsensusPlateResult,
    compute_crop_sharpness,
    is_valid_plate_candidate,
)
# Phase 6 Helmet Detector & Assessor
from detection.helmet_detector import (
    HelmetDetector,
    HelmetDetection,
    merge_and_deduplicate_detections,
    deduplicate_detections,
)
from processing.helmet_assessor import (
    HelmetAssessor,
    HelmetClassification,
    VehicleHelmetAssessment,
    OccupantRole,
    OccupantHelmetObservation
)
# Phase 7 Database Repository
from database import (
    DatabaseManager,
    EventRepository,
    EventType,
    ReviewStatus,
    SecurityEventRecord
)


@dataclass
class TrackUnifiedState:
    """Maintains unified lifecycle, telemetry, OCR, and safety state for a single vehicle track."""
    track_id: int
    vehicle_class: str
    first_frame: int
    last_frame: int
    first_timestamp_sec: float
    last_timestamp_sec: float
    latest_bbox: Tuple[float, float, float, float]

    # Virtual Line Crossing
    crossing_direction: Optional[str] = None
    crossing_frame: Optional[int] = None
    crossing_timestamp_sec: Optional[float] = None
    crossing_confidence: Optional[float] = None
    crossing_evidence_path: Optional[str] = None

    # Licence Plate & OCR
    best_plate_det_conf: float = 0.0
    latest_plate_bbox: Optional[Tuple[float, float, float, float]] = None
    ocr_readings: List[OCRResult] = field(default_factory=list)
    best_ocr_result: Optional[OCRResult] = None
    plate_evidence_path: Optional[str] = None
    last_ocr_frame: int = -100

    # Multi-Frame Consensus (Phase 3)
    consensus_aggregator: MultiFramePlateConsensus = field(default_factory=MultiFramePlateConsensus)
    consensus_result: Optional[ConsensusPlateResult] = None
    best_crop_composite: float = 0.0

    # Helmet Safety
    helmet_status: HelmetClassification = HelmetClassification.NOT_APPLICABLE
    best_helmet_conf: float = 0.0
    helmet_reason: str = ""
    helmet_evidence_path: Optional[str] = None
    applicable_frames_seen: int = 0

    # Phase 4 Occupant-Level Helmet Compliance
    occupant_count: int = 0
    driver_status: HelmetClassification = HelmetClassification.NOT_APPLICABLE
    driver_confidence: float = 0.0
    pillion_status: HelmetClassification = HelmetClassification.NOT_APPLICABLE
    pillion_confidence: float = 0.0
    occupant_history: List[OccupantHelmetObservation] = field(default_factory=list)
    occupants_json: Optional[str] = None

    def update_telemetry(
        self,
        bbox: Tuple[float, float, float, float],
        frame_idx: int,
        timestamp_sec: float
    ) -> None:
        """Update recent spatial bounding box and timestamp."""
        self.latest_bbox = bbox
        self.last_frame = frame_idx
        self.last_timestamp_sec = timestamp_sec

    def record_crossing(self, event: CrossingEvent) -> None:
        """Record virtual line crossing event."""
        self.crossing_direction = event.direction
        self.crossing_frame = event.frame_index
        self.crossing_timestamp_sec = event.video_time_sec
        self.crossing_confidence = event.confidence

    def add_plate_reading(
        self,
        plate_det: PlateDetection,
        ocr_res: OCRResult,
        frame_idx: int,
        crop_img: Optional[np.ndarray],
        evidence_dir: Optional[Path],
        timestamp_sec: float = 0.0,
        ocr_engine: Optional[LicensePlateOCR] = None
    ) -> None:
        """Update licence plate detection, multi-frame observations, and consensus."""
        self.last_ocr_frame = frame_idx
        self.latest_plate_bbox = plate_det.bbox

        if plate_det.confidence > self.best_plate_det_conf:
            self.best_plate_det_conf = plate_det.confidence

        sharpness = compute_crop_sharpness(crop_img)
        ch, cw = crop_img.shape[:2] if crop_img is not None else (0, 0)
        ar = cw / ch if ch > 0 else 0.0

        obs = PlateCandidateObservation(
            frame_index=frame_idx,
            timestamp_sec=timestamp_sec,
            raw_text=ocr_res.raw_text,
            normalized_text=ocr_res.normalized_text,
            detector_confidence=plate_det.confidence,
            ocr_confidence=ocr_res.confidence,
            is_valid_format=ocr_res.is_valid_format,
            state_code=ocr_res.state_code,
            state_name=ocr_res.state_name,
            crop_width=cw,
            crop_height=ch,
            aspect_ratio=ar,
            crop_sharpness=sharpness,
            raw_tokens=ocr_res.raw_tokens
        )

        if ocr_res.raw_text.strip():
            self.ocr_readings.append(ocr_res)
            self.consensus_aggregator.add_observation(obs)
            self.consensus_result = self.consensus_aggregator.compute_consensus(ocr_engine)
            self.best_ocr_result = self.consensus_result.to_ocr_result()

            # Save highest quality crop based on composite quality score
            if crop_img is not None and evidence_dir is not None:
                composite = obs.composite_score
                if self.plate_evidence_path is None or composite >= self.best_crop_composite:
                    self.best_crop_composite = composite
                    plates_dir = evidence_dir / "plates"
                    plates_dir.mkdir(parents=True, exist_ok=True)
                    crop_file = plates_dir / f"track_{self.track_id}_plate.jpg"
                    cv2.imwrite(str(crop_file), crop_img)
                    self.plate_evidence_path = str(crop_file)
        else:
            # When OCR couldn't read text from the crop, preserve the crop evidence if none exists
            if crop_img is not None and evidence_dir is not None and self.plate_evidence_path is None:
                plates_dir = evidence_dir / "plates"
                plates_dir.mkdir(parents=True, exist_ok=True)
                crop_file = plates_dir / f"track_{self.track_id}_plate.jpg"
                cv2.imwrite(str(crop_file), crop_img)
                self.plate_evidence_path = str(crop_file)

    def update_helmet_assessment(
        self,
        assessment: VehicleHelmetAssessment,
        frame: Optional[np.ndarray] = None,
        evidence_dir: Optional[Path] = None
    ) -> None:
        """Update motorcycle rider helmet safety classification with conservative transitions."""
        # 1. NOT_APPLICABLE handling & flicker protection:
        # If this track is established as a motorcycle (by initial class, previous motorcycle assessment,
        # or non-NOT_APPLICABLE state), silently discard transient class-flicker NOT_APPLICABLE updates.
        if assessment.status == HelmetClassification.NOT_APPLICABLE:
            if self.vehicle_class == "motorcycle" or self.applicable_frames_seen > 0 or self.helmet_status != HelmetClassification.NOT_APPLICABLE:
                return
            self.helmet_status = HelmetClassification.NOT_APPLICABLE
            self.helmet_reason = assessment.reason
            return

        self.applicable_frames_seen += 1

        # 2. Strongest violation evidence: NO_HELMET_DETECTED
        if assessment.status == HelmetClassification.NO_HELMET_DETECTED:
            if self.helmet_status != HelmetClassification.NO_HELMET_DETECTED or assessment.confidence > self.best_helmet_conf:
                self.helmet_status = HelmetClassification.NO_HELMET_DETECTED
                self.best_helmet_conf = assessment.confidence
                self.helmet_reason = assessment.reason
                self._save_helmet_crop(frame, assessment.evidence_bbox or assessment.vehicle_bbox, evidence_dir, "violation")

        # 3. Verified compliance evidence: HELMET_DETECTED
        elif assessment.status == HelmetClassification.HELMET_DETECTED:
            # Only record if we don't already have confirmed NO_HELMET_DETECTED violation evidence
            if self.helmet_status != HelmetClassification.NO_HELMET_DETECTED:
                if self.helmet_status != HelmetClassification.HELMET_DETECTED or assessment.confidence > self.best_helmet_conf:
                    self.helmet_status = HelmetClassification.HELMET_DETECTED
                    self.best_helmet_conf = assessment.confidence
                    self.helmet_reason = assessment.reason
                    self._save_helmet_crop(frame, assessment.evidence_bbox or assessment.vehicle_bbox, evidence_dir, "helmet")

        # 4. Conservative missing/ambiguous evidence: UNCERTAIN
        elif assessment.status == HelmetClassification.UNCERTAIN:
            # UNCERTAIN transitions from NOT_APPLICABLE or updates UNCERTAIN;
            # later weak/missing evidence must NEVER overwrite stronger valid evidence (HELMET_DETECTED / NO_HELMET_DETECTED).
            if self.helmet_status in (HelmetClassification.NOT_APPLICABLE, HelmetClassification.UNCERTAIN):
                self.helmet_status = HelmetClassification.UNCERTAIN
                if assessment.confidence > self.best_helmet_conf or not self.helmet_reason:
                    self.best_helmet_conf = assessment.confidence
                    self.helmet_reason = assessment.reason

        # 5. Occupant-Level Assessment Tracking (Phase 4)
        if assessment.occupant_observations:
            self.occupant_count = max(self.occupant_count, len(assessment.occupant_observations))
            for obs in assessment.occupant_observations:
                self.occupant_history.append(obs)
                if obs.role == OccupantRole.DRIVER:
                    if obs.helmet_status == HelmetClassification.NO_HELMET_DETECTED:
                        self.driver_status = HelmetClassification.NO_HELMET_DETECTED
                        self.driver_confidence = max(self.driver_confidence, obs.confidence)
                    elif obs.helmet_status == HelmetClassification.HELMET_DETECTED:
                        if self.driver_status != HelmetClassification.NO_HELMET_DETECTED:
                            self.driver_status = HelmetClassification.HELMET_DETECTED
                            self.driver_confidence = max(self.driver_confidence, obs.confidence)
                    elif self.driver_status in (HelmetClassification.NOT_APPLICABLE, HelmetClassification.UNCERTAIN):
                        self.driver_status = HelmetClassification.UNCERTAIN
                        self.driver_confidence = max(self.driver_confidence, obs.confidence)

                elif obs.role == OccupantRole.PILLION:
                    if obs.helmet_status == HelmetClassification.NO_HELMET_DETECTED:
                        self.pillion_status = HelmetClassification.NO_HELMET_DETECTED
                        self.pillion_confidence = max(self.pillion_confidence, obs.confidence)
                    elif obs.helmet_status == HelmetClassification.HELMET_DETECTED:
                        if self.pillion_status != HelmetClassification.NO_HELMET_DETECTED:
                            self.pillion_status = HelmetClassification.HELMET_DETECTED
                            self.pillion_confidence = max(self.pillion_confidence, obs.confidence)
                    elif self.pillion_status in (HelmetClassification.NOT_APPLICABLE, HelmetClassification.UNCERTAIN):
                        self.pillion_status = HelmetClassification.UNCERTAIN
                        self.pillion_confidence = max(self.pillion_confidence, obs.confidence)

            # Build occupants_json from latest observations
            latest_occupants = [o.to_dict() for o in assessment.occupant_observations]
            self.occupants_json = json.dumps(latest_occupants)
        elif self.vehicle_class == "motorcycle" and self.driver_status == HelmetClassification.NOT_APPLICABLE:
            self.driver_status = HelmetClassification.UNCERTAIN

    def _save_helmet_crop(
        self,
        frame: Optional[np.ndarray],
        crop_box: Optional[Tuple[float, float, float, float]],
        evidence_dir: Optional[Path],
        label: str
    ) -> None:
        """Save evidence crop of rider head/helmet."""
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
            helmets_dir = evidence_dir / "helmets"
            helmets_dir.mkdir(parents=True, exist_ok=True)
            crop_path = helmets_dir / f"track_{self.track_id}_{label}.jpg"
            cv2.imwrite(str(crop_path), crop)
            self.helmet_evidence_path = str(crop_path)


def associate_plates_to_vehicles(
    plates: List[PlateDetection],
    vehicles: List[TrackedVehicle]
) -> List[Tuple[PlateDetection, Optional[TrackedVehicle]]]:
    """Associate detected plates with active tracked vehicles based on spatial containment/overlap."""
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
            center_inside = (vx1 <= plate_cx <= vx2) and (vy1 <= plate_cy <= vy2)
            ix1 = max(px1, vx1)
            iy1 = max(py1, vy1)
            ix2 = min(px2, vx2)
            iy2 = min(py2, vy2)
            inter_w = max(0.0, ix2 - ix1)
            inter_h = max(0.0, iy2 - iy1)
            overlap_ratio = (inter_w * inter_h) / plate_area
            score = (1.0 if center_inside else 0.0) + overlap_ratio
            if score > 0.5 and score > best_score:
                best_score = score
                best_match = veh

        associations.append((plate, best_match))
    return associations


def run_unified_pipeline(
    input_video: Union[str, Path],
    output_video: Optional[Union[str, Path]] = None,
    output_csv: Optional[Union[str, Path]] = None,
    evidence_dir: Optional[Union[str, Path]] = None,
    db_path: Optional[Union[str, Path]] = None,
    run_id: Optional[str] = None,
    camera_id: str = "cam_gate_main",
    line_coords: Tuple[float, float, float, float] = (0.08, 0.52, 0.72, 0.52),
    entry_direction: str = "B_to_A",
    hysteresis_px: float = 10.0,
    vehicle_model_path: str = "models/yolo11s.pt",
    plate_model_path: str = "models/license_plate.pt",
    helmet_model_path: str = "models/helmet_detector.pt",
    conf_vehicle: float = 0.25,
    conf_plate: float = 0.25,
    conf_helmet: float = 0.25,
    ocr_interval_frames: int = 5,
    max_frames: Optional[int] = None,
    device: Optional[str] = None,
    helmet_mode: str = "two_stage",
    crop_imgsz: int = 320,
    pad_horiz: float = 0.25,
    pad_above: float = 0.70,
    pad_below: float = 0.65,
    skip_counting: bool = False,
    skip_plate: bool = False,
    skip_helmet: bool = False,
) -> Dict[str, Any]:
    """
    Executes the unified end-to-end video processing pipeline.
    Coordinates vehicle tracking, entry/exit counting, licence plate OCR,
    motorcycle helmet safety assessment, and SQLite event persistence.
    """
    input_p = Path(input_video).resolve()
    if not input_p.is_file():
        raise FileNotFoundError(f"Input video file not found at '{input_p}'.")

    # Generate or resolve run_id
    active_run_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    # Output paths
    stem = input_p.stem
    out_video_p = Path(output_video or f"outputs/{stem}_pipeline_annotated.mp4").resolve()
    out_csv_p = Path(output_csv or f"outputs/{stem}_pipeline_events.csv").resolve()
    evidence_p = Path(evidence_dir or f"outputs/{active_run_id}_evidence").resolve()

    if out_video_p.is_dir():
        raise RuntimeError(f"Output video path cannot be an existing directory: '{out_video_p}'.")

    out_video_p.parent.mkdir(parents=True, exist_ok=True)
    out_csv_p.parent.mkdir(parents=True, exist_ok=True)
    evidence_p.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("CampusSecurityAI - Unified End-to-End Security Video Pipeline")
    print("=" * 70)
    print(f"Input Video:      {input_p}")
    print(f"Output Video:     {out_video_p}")
    print(f"Output CSV:       {out_csv_p}")
    print(f"Evidence Dir:     {evidence_p}")
    print(f"Processing Run:   {active_run_id}")
    print(f"Camera ID:        {camera_id}")
    if db_path:
        print(f"SQLite Database:  {Path(db_path).resolve()}")

    # Open video capture
    cap = cv2.VideoCapture(str(input_p))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video file '{input_p}'.")

    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = orig_fps if (orig_fps > 0 and orig_fps < 240) else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0 or total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video metadata: dimensions {width}x{height}, total frames {total_frames}.")

    print(f"\n[1/4] Initializing AI Models & Subsystems...")
    print(f"      Video Properties: {width}x{height} | {fps:.2f} FPS | {total_frames} frames")

    # 1. Vehicle Tracker
    tracker = VehicleTracker(
        model_path=vehicle_model_path,
        conf_threshold=conf_vehicle,
        device=device
    )
    tracker.reset()
    print(f"      Vehicle Tracker:  {tracker.device_name}")

    # 2. Virtual Line Counter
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

    # 3. Plate Detector & OCR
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

    # 4. Helmet Detector & Assessor
    helmet_detector: Optional[HelmetDetector] = None
    helmet_assessor: Optional[HelmetAssessor] = None
    if not skip_helmet:
        helmet_detector = HelmetDetector(
            model_path=helmet_model_path,
            conf_threshold=conf_helmet,
            device=device
        )
        helmet_assessor = HelmetAssessor()
        print(f"      Helmet Detector:  {helmet_detector.device_name} (Mode: {helmet_mode})")
    else:
        print(f"      Helmet Pipeline:  Disabled")

    # Initialize VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_p), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open VideoWriter for destination: {out_video_p}")

    # Processing state
    track_registry: Dict[int, TrackUnifiedState] = {}
    all_crossings: List[CrossingEvent] = []

    frame_idx = 0
    t_start = time.perf_counter()
    start_time_iso = datetime.now(timezone.utc)

    print(f"\n[2/4] Processing frames...")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            timestamp_sec = frame_idx / fps
            annotated = frame.copy()

            # --- A. Vehicle Tracking ---
            tracked_vehicles = tracker.track(frame)

            # Update lifecycle in registry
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
                        # Set initial helmet status if not motorcycle
                        if veh.class_name != "motorcycle":
                            track_registry[tid].helmet_status = HelmetClassification.NOT_APPLICABLE
                        else:
                            track_registry[tid].applicable_frames_seen = 1
                    else:
                        track_registry[tid].update_telemetry(veh.bbox, frame_idx, timestamp_sec)
                        if veh.class_name == "motorcycle":
                            track_registry[tid].vehicle_class = "motorcycle"
                            track_registry[tid].applicable_frames_seen += 1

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
                    if c_evt.tracking_id in track_registry:
                        track_registry[c_evt.tracking_id].record_crossing(c_evt)

                        # Save crossing snapshot
                        crossings_dir = evidence_p / "crossings"
                        crossings_dir.mkdir(parents=True, exist_ok=True)
                        snap_file = crossings_dir / f"track_{c_evt.tracking_id}_{c_evt.direction.lower()}.jpg"
                        cv2.imwrite(str(snap_file), frame)
                        track_registry[c_evt.tracking_id].crossing_evidence_path = str(snap_file)

                # Annotate virtual line
                annotated = counter.draw_overlay(annotated, tracked_vehicles, recent_events=new_crossings, show_hud=False)

            # --- C. Licence Plate Detection & OCR ---
            if plate_detector is not None and ocr_engine is not None:
                plate_detections = plate_detector.detect(frame)
                associations = associate_plates_to_vehicles(plate_detections, tracked_vehicles)

                for plate_det, matched_veh in associations:
                    if matched_veh is not None and matched_veh.track_id is not None:
                        tid = matched_veh.track_id
                        state = track_registry[tid]

                        # Phase 3 False-Positive Filtering: aspect ratio & vehicle bumper region priors
                        is_valid_cand, reason = is_valid_plate_candidate(
                            plate_bbox=plate_det.bbox,
                            vehicle_bbox=matched_veh.bbox,
                            vehicle_class=matched_veh.class_name
                        )
                        if not is_valid_cand:
                            continue

                        # Check OCR sampling interval
                        if (frame_idx - state.last_ocr_frame >= ocr_interval_frames):
                            px1, py1, px2, py2 = [int(round(c)) for c in plate_det.bbox]
                            pw = px2 - px1
                            ph = py2 - py1

                            # Dynamic proportional padding: ~20% horizontal and ~25% vertical padding
                            # Clamped to image boundaries; safe bounds prevent capturing adjacent vehicles
                            if pw >= 5 and ph >= 5:
                                pad_x = max(2, min(int(round(pw * 0.20)), 50))
                                pad_y = max(2, min(int(round(ph * 0.25)), 40))
                                crop_x1 = max(0, px1 - pad_x)
                                crop_y1 = max(0, py1 - pad_y)
                                crop_x2 = min(width, px2 + pad_x)
                                crop_y2 = min(height, py2 + pad_y)
                            else:
                                crop_x1, crop_y1, crop_x2, crop_y2 = 0, 0, 0, 0

                            if crop_x2 > crop_x1 and crop_y2 > crop_y1:
                                crop_img = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                                crop_sharp = compute_crop_sharpness(crop_img)

                                # Check redundant crop filter to avoid repeated OCR on nearly identical frames
                                if not state.consensus_aggregator.should_skip_redundant_crop(pw, ph, crop_sharp):
                                    ocr_res = ocr_engine.read_plate(crop_img, preprocess=True)
                                    state.add_plate_reading(
                                        plate_det=plate_det,
                                        ocr_res=ocr_res,
                                        frame_idx=frame_idx,
                                        crop_img=crop_img,
                                        evidence_dir=evidence_p,
                                        timestamp_sec=timestamp_sec,
                                        ocr_engine=ocr_engine
                                    )
                                else:
                                    state.last_ocr_frame = frame_idx
                        else:
                            state.last_frame = frame_idx
                            state.latest_plate_bbox = plate_det.bbox

                    # Draw detected plate bbox (Gold)
                    px1, py1, px2, py2 = [int(round(c)) for c in plate_det.bbox]
                    cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 215, 255), 2)

            # --- D. Helmet Safety Assessment ---
            if helmet_detector is not None and helmet_assessor is not None:
                motorcycles = [v for v in tracked_vehicles if v.class_name == "motorcycle"]
                if motorcycles:
                    mc_bboxes = [m.bbox for m in motorcycles]
                    all_vis_helmets: List[HelmetDetection] = []

                    if helmet_mode in ("two_stage", "crop"):
                        crop_assigned, _ = helmet_detector.detect_batch_crops(
                            frame=frame,
                            vehicle_bboxes=mc_bboxes,
                            pad_horiz_ratio=pad_horiz,
                            pad_above_ratio=pad_above,
                            pad_below_ratio=pad_below,
                            crop_imgsz=crop_imgsz,
                            frame_index=frame_idx,
                        )
                        flat_crops = deduplicate_detections(
                            [d for sub in crop_assigned for d in sub],
                            iou_threshold=0.40
                        )
                        assigned_helmets = helmet_assessor.associate_helmets_to_motorcycles(mc_bboxes, flat_crops)
                        all_vis_helmets = [d for sub in assigned_helmets for d in sub]

                    elif helmet_mode == "full_frame":
                        full_frame_dets = helmet_detector.detect(frame, frame_index=frame_idx)
                        assigned_helmets = helmet_assessor.associate_helmets_to_motorcycles(mc_bboxes, full_frame_dets)
                        all_vis_helmets = full_frame_dets

                    elif helmet_mode == "hybrid":
                        crop_assigned, _ = helmet_detector.detect_batch_crops(
                            frame=frame,
                            vehicle_bboxes=mc_bboxes,
                            pad_horiz_ratio=pad_horiz,
                            pad_above_ratio=pad_above,
                            pad_below_ratio=pad_below,
                            crop_imgsz=crop_imgsz,
                            frame_index=frame_idx,
                        )
                        flat_crops = deduplicate_detections(
                            [d for sub in crop_assigned for d in sub],
                            iou_threshold=0.40
                        )
                        full_frame_dets = helmet_detector.detect(frame, frame_index=frame_idx)
                        merged_dets = merge_and_deduplicate_detections(flat_crops, full_frame_dets, iou_threshold=0.40)
                        assigned_helmets = helmet_assessor.associate_helmets_to_motorcycles(mc_bboxes, merged_dets)
                        all_vis_helmets = [d for sub in assigned_helmets for d in sub]

                    else:
                        raise ValueError(f"Unknown helmet_mode: '{helmet_mode}'. Expected 'two_stage', 'crop', 'full_frame', or 'hybrid'.")

                    for mc, h_list in zip(motorcycles, assigned_helmets):
                        if mc.track_id is not None:
                            assessment = helmet_assessor.assess_vehicle_occupants(
                                vehicle_class=mc.class_name,
                                vehicle_bbox=mc.bbox,
                                associated_helmets=h_list,
                                vehicle_id=mc.track_id
                            )
                            if mc.track_id in track_registry:
                                track_registry[mc.track_id].update_helmet_assessment(
                                    assessment=assessment,
                                    frame=frame,
                                    evidence_dir=evidence_p
                                )

                    # Draw helmet bboxes
                    for h_det in all_vis_helmets:
                        hx1, hy1, hx2, hy2 = [int(round(c)) for c in h_det.bbox]
                        h_color = (0, 220, 0) if h_det.class_name == "With Helmet" else (0, 30, 230)
                        cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), h_color, 2)
                        cv2.putText(
                            annotated,
                            h_det.class_name,
                            (hx1, max(12, hy1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            h_color,
                            1
                        )

            # --- E. Draw Vehicle Overlays & Telemetry ---
            for veh in tracked_vehicles:
                vx1, vy1, vx2, vy2 = [int(round(c)) for c in veh.bbox]
                veh_color = (255, 128, 0)

                # Determine status tags
                tid = veh.track_id
                plate_tag = ""
                helmet_tag = ""

                if tid is not None and tid in track_registry:
                    st = track_registry[tid]
                    if st.best_ocr_result and st.best_ocr_result.normalized_text:
                        plate_tag = f"| PL:{st.best_ocr_result.normalized_text}"
                    if st.vehicle_class == "motorcycle":
                        if st.helmet_status == HelmetClassification.HELMET_DETECTED:
                            helmet_tag = "| [HELMET:OK]"
                            veh_color = (0, 200, 0)
                        elif st.helmet_status == HelmetClassification.NO_HELMET_DETECTED:
                            helmet_tag = "| [NO HELMET!]"
                            veh_color = (0, 30, 230)
                        elif st.helmet_status == HelmetClassification.UNCERTAIN:
                            helmet_tag = "| [HELMET:?]"
                            veh_color = (0, 165, 255)
                        if st.occupant_count > 1:
                            d_short = "OK" if st.driver_status == HelmetClassification.HELMET_DETECTED else ("NO" if st.driver_status == HelmetClassification.NO_HELMET_DETECTED else "?")
                            p_short = "OK" if st.pillion_status == HelmetClassification.HELMET_DETECTED else ("NO" if st.pillion_status == HelmetClassification.NO_HELMET_DETECTED else "?")
                            helmet_tag += f" (D:{d_short} P:{p_short})"

                cv2.rectangle(annotated, (vx1, vy1), (vx2, vy2), veh_color, 2)
                tag_str = f"ID:{tid} {veh.class_name} {plate_tag} {helmet_tag}".strip()
                (tw, th), _ = cv2.getTextSize(tag_str, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                tag_y1 = max(0, vy1 - th - 6)
                cv2.rectangle(annotated, (vx1, tag_y1), (vx1 + tw + 6, vy1), (20, 20, 20), -1)
                cv2.putText(annotated, tag_str, (vx1 + 3, vy1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

            # Top Status Banner
            banner_bg = np.zeros((36, width, 3), dtype=np.uint8)
            banner_bg[:] = (20, 27, 45)  # Midnight Navy
            cv2.addWeighted(banner_bg, 0.85, annotated[0:36, 0:width], 0.15, 0, annotated[0:36, 0:width])

            entries_cnt = counter.total_entries if counter else 0
            exits_cnt = counter.total_exits if counter else 0
            stat_text = f"CAM: {camera_id} | FRAME: {frame_idx + 1}/{total_frames} | IN: {entries_cnt} | OUT: {exits_cnt} | TRACKS: {len(tracked_vehicles)}"
            cv2.putText(annotated, stat_text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)

            # Write annotated frame
            writer.write(annotated)
            frame_idx += 1

            if frame_idx % 20 == 0 or frame_idx == total_frames:
                fps_curr = frame_idx / (time.perf_counter() - t_start)
                print(f"      Frame {frame_idx}/{total_frames} ({fps_curr:.1f} FPS) - Active Tracks: {len(tracked_vehicles)}")

            if max_frames and frame_idx >= max_frames:
                print(f"      Reached max_frames limit: {max_frames}")
                break

    finally:
        cap.release()
        writer.release()

    total_elapsed = time.perf_counter() - t_start
    avg_fps = frame_idx / total_elapsed if total_elapsed > 0 else 0.0

    print(f"\n[3/4] Generating CSV Audit Log at '{out_csv_p}'...")

    # Write unified CSV report
    csv_fields = [
        "record_id",
        "tracking_id",
        "vehicle_class",
        "first_frame",
        "last_frame",
        "first_timestamp_sec",
        "last_timestamp_sec",
        "crossing_direction",
        "crossing_frame",
        "crossing_timestamp_sec",
        "plate_det_confidence",
        "raw_ocr_text",
        "normalized_plate",
        "ocr_confidence",
        "is_valid_format",
        "state_code",
        "state_name",
        "plate_evidence_path",
        "helmet_status",
        "helmet_confidence",
        "helmet_evidence_path",
        "occupant_count",
        "driver_status",
        "driver_confidence",
        "pillion_status",
        "pillion_confidence",
        "camera_id",
        "run_id"
    ]

    with open(out_csv_p, mode="w", newline="", encoding="utf-8") as f:
        writer_csv = csv.DictWriter(f, fieldnames=csv_fields)
        writer_csv.writeheader()

        rec_id = 1
        for tid, st in sorted(track_registry.items()):
            best_ocr = st.best_ocr_result
            row = {
                "record_id": rec_id,
                "tracking_id": st.track_id,
                "vehicle_class": st.vehicle_class,
                "first_frame": st.first_frame,
                "last_frame": st.last_frame,
                "first_timestamp_sec": round(st.first_timestamp_sec, 2),
                "last_timestamp_sec": round(st.last_timestamp_sec, 2),
                "crossing_direction": st.crossing_direction or "NONE",
                "crossing_frame": st.crossing_frame if st.crossing_frame is not None else "",
                "crossing_timestamp_sec": round(st.crossing_timestamp_sec, 2) if st.crossing_timestamp_sec is not None else "",
                "plate_det_confidence": round(st.best_plate_det_conf, 4) if st.best_plate_det_conf > 0 else "",
                "raw_ocr_text": best_ocr.raw_text if best_ocr else "",
                "normalized_plate": best_ocr.normalized_text if best_ocr else "",
                "ocr_confidence": round(best_ocr.confidence, 4) if best_ocr else "",
                "is_valid_format": best_ocr.is_valid_format if best_ocr else "",
                "state_code": best_ocr.state_code if best_ocr else "",
                "state_name": best_ocr.state_name if best_ocr else "",
                "plate_evidence_path": st.plate_evidence_path or "",
                "helmet_status": st.helmet_status.value,
                "helmet_confidence": round(st.best_helmet_conf, 4) if st.best_helmet_conf > 0 else "",
                "helmet_evidence_path": st.helmet_evidence_path or "",
                "occupant_count": st.occupant_count,
                "driver_status": st.driver_status.value if isinstance(st.driver_status, HelmetClassification) else (st.driver_status or ""),
                "driver_confidence": round(st.driver_confidence, 4) if st.driver_confidence > 0 else "",
                "pillion_status": st.pillion_status.value if isinstance(st.pillion_status, HelmetClassification) else (st.pillion_status or ""),
                "pillion_confidence": round(st.pillion_confidence, 4) if st.pillion_confidence > 0 else "",
                "camera_id": camera_id,
                "run_id": active_run_id
            }
            writer_csv.writerow(row)
            rec_id += 1

    print(f"      Logged {len(track_registry)} tracked vehicle records to CSV.")

    # --- F. SQLite Database Persistence (Phase 7) ---
    db_events_inserted = 0
    if db_path:
        print(f"\n[4/4] Persisting observations to SQLite Database at '{db_path}'...")
        db_mgr = DatabaseManager(Path(db_path))
        repo = EventRepository(db_mgr)

        # 1. Persist ENTRY_EXIT events
        for c_evt in all_crossings:
            evt_id = EventRepository.generate_event_id(
                processing_run_id=active_run_id,
                camera_id=camera_id,
                event_type=EventType.ENTRY_EXIT.value,
                track_id=c_evt.tracking_id,
                frame_index=c_evt.frame_index,
                qualifier=c_evt.direction
            )
            # Find associated crossing evidence if saved
            st = track_registry.get(c_evt.tracking_id)
            c_snap = st.crossing_evidence_path if st else None

            rec = SecurityEventRecord(
                event_id=evt_id,
                event_type=EventType.ENTRY_EXIT.value,
                timestamp=c_evt.timestamp,
                camera_id=camera_id,
                processing_run_id=active_run_id,
                track_id=c_evt.tracking_id,
                vehicle_class=c_evt.vehicle_class,
                direction=c_evt.direction,
                plate_confidence=c_evt.confidence,
                frame_index=c_evt.frame_index,
                video_time_sec=c_evt.video_time_sec,
                bbox=c_evt.bbox,
                evidence_path=c_snap,
                needs_review=False,
                review_status=ReviewStatus.CONFIRMED.value
            )
            inserted, _ = repo.insert_event(rec)
            if inserted:
                db_events_inserted += 1

        # 2. Persist PLATE_RECOGNITION events (1 consolidated event per track with valid plate observation)
        for tid, st in track_registry.items():
            if st.best_ocr_result and st.best_ocr_result.raw_text.strip():
                best_ocr = st.best_ocr_result
                evt_id = EventRepository.generate_event_id(
                    processing_run_id=active_run_id,
                    camera_id=camera_id,
                    event_type=EventType.PLATE_RECOGNITION.value,
                    track_id=tid,
                    frame_index=st.first_frame,
                    qualifier=best_ocr.normalized_text if best_ocr.normalized_text else "unreadable"
                )
                needs_rev = best_ocr.needs_review
                rec = SecurityEventRecord(
                    event_id=evt_id,
                    event_type=EventType.PLATE_RECOGNITION.value,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    camera_id=camera_id,
                    processing_run_id=active_run_id,
                    track_id=tid,
                    vehicle_class=st.vehicle_class,
                    raw_ocr_text=best_ocr.raw_text,
                    normalized_plate=best_ocr.normalized_text,
                    plate_confidence=st.best_plate_det_conf if st.best_plate_det_conf > 0 else None,
                    ocr_confidence=best_ocr.confidence,
                    is_valid_format=best_ocr.is_valid_format,
                    state_code=best_ocr.state_code,
                    state_name=best_ocr.state_name,
                    frame_index=st.first_frame,
                    video_time_sec=st.first_timestamp_sec,
                    bbox=st.latest_bbox,
                    evidence_path=st.plate_evidence_path,
                    needs_review=needs_rev,
                    review_status=ReviewStatus.PENDING.value if needs_rev else ReviewStatus.CONFIRMED.value
                )
                inserted, _ = repo.insert_event(rec)
                if inserted:
                    db_events_inserted += 1

        # 3. Persist HELMET_ASSESSMENT events
        for tid, st in track_registry.items():
            if st.vehicle_class == "motorcycle" or st.helmet_status != HelmetClassification.NOT_APPLICABLE:
                evt_id = EventRepository.generate_event_id(
                    processing_run_id=active_run_id,
                    camera_id=camera_id,
                    event_type=EventType.HELMET_ASSESSMENT.value,
                    track_id=tid,
                    frame_index=st.first_frame,
                    qualifier=st.helmet_status.value
                )
                needs_rev = (st.helmet_status in [HelmetClassification.NO_HELMET_DETECTED, HelmetClassification.UNCERTAIN])
                rec = SecurityEventRecord(
                    event_id=evt_id,
                    event_type=EventType.HELMET_ASSESSMENT.value,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    camera_id=camera_id,
                    processing_run_id=active_run_id,
                    track_id=tid,
                    vehicle_class=st.vehicle_class,
                    helmet_status=st.helmet_status.value,
                    helmet_confidence=st.best_helmet_conf if st.best_helmet_conf > 0 else None,
                    occupant_count=st.occupant_count if st.occupant_count > 0 else None,
                    driver_status=st.driver_status.value if isinstance(st.driver_status, HelmetClassification) else st.driver_status,
                    driver_confidence=st.driver_confidence if st.driver_confidence > 0 else None,
                    pillion_status=st.pillion_status.value if isinstance(st.pillion_status, HelmetClassification) else st.pillion_status,
                    pillion_confidence=st.pillion_confidence if st.pillion_confidence > 0 else None,
                    occupants_json=st.occupants_json,
                    frame_index=st.first_frame,
                    video_time_sec=st.first_timestamp_sec,
                    bbox=st.latest_bbox,
                    evidence_path=st.helmet_evidence_path,
                    needs_review=needs_rev,
                    review_status=ReviewStatus.PENDING.value if needs_rev else ReviewStatus.CONFIRMED.value,
                    reviewer_notes=st.helmet_reason
                )
                inserted, _ = repo.insert_event(rec)
                if inserted:
                    db_events_inserted += 1

        print(f"      Persisted {db_events_inserted} total security events to database.")

    # Verify output video file
    out_video_size = out_video_p.stat().st_size if out_video_p.is_file() else 0
    out_csv_size = out_csv_p.stat().st_size if out_csv_p.is_file() else 0

    print("\n" + "=" * 70)
    print("Pipeline Execution Completed Successfully")
    print(f"Frames Processed: {frame_idx}/{total_frames} ({avg_fps:.1f} FPS)")
    print(f"Tracked Vehicles: {len(track_registry)}")
    print(f"Crossing Events:  {len(all_crossings)}")
    print(f"Output Video:     {out_video_p} ({out_video_size / (1024*1024):.2f} MB)")
    print(f"Output CSV:       {out_csv_p} ({out_csv_size} bytes)")
    print("=" * 70)

    return {
        "frames_processed": frame_idx,
        "total_frames": total_frames,
        "elapsed_seconds": round(total_elapsed, 3),
        "average_fps": round(avg_fps, 2),
        "total_tracks": len(track_registry),
        "total_crossings": len(all_crossings),
        "entries": counter.total_entries if counter else 0,
        "exits": counter.total_exits if counter else 0,
        "db_events_inserted": db_events_inserted,
        "output_video_path": str(out_video_p),
        "output_video_size_bytes": out_video_size,
        "output_csv_path": str(out_csv_p),
        "output_csv_size_bytes": out_csv_size,
        "evidence_dir": str(evidence_p),
        "run_id": active_run_id,
        "device": tracker.device_name
    }


CAMERA_LINE_PRESETS: Dict[str, Tuple[str, str]] = {
    # Default entrance gate cameras (calibrated vehicle driveway line; excludes pedestrian walkway)
    "cam_gate_main": ("0.08,0.52,0.72,0.52", "B_to_A"),
    # Elevated traffic camera view (foreground line intersecting traffic flow)
    "traffic_test": ("0.05,0.75,0.95,0.75", "A_to_B"),
}


def main():
    parser = argparse.ArgumentParser(description="CampusSecurityAI - Unified End-to-End Security Pipeline")
    parser.add_argument("--input", "-i", required=True, help="Path to input video file")
    parser.add_argument("--output-video", "-o", default=None, help="Path for output annotated video (MP4)")
    parser.add_argument("--output-csv", "-c", default=None, help="Path for output structured CSV audit log")
    parser.add_argument("--evidence-dir", default=None, help="Directory to save evidence crops")
    parser.add_argument("--db", default=None, help="Path to SQLite database file for event persistence")
    parser.add_argument("--run-id", default=None, help="Processing run identifier for idempotency & deduplication")
    parser.add_argument("--camera-id", default="cam_gate_main", help="Camera node identifier (default: cam_gate_main)")
    parser.add_argument("--line", default=None, help="Virtual counting line coordinates x1,y1,x2,y2 or preset name (default: camera preset or 0.08,0.52,0.72,0.52)")
    parser.add_argument("--direction", default=None, help="Crossing direction mapping ('B_to_A', 'A_to_B', 'gate_to_campus', etc.)")
    parser.add_argument("--hysteresis", type=float, default=10.0, help="Pixel distance hysteresis for line crossing")
    parser.add_argument("--ocr-interval", type=int, default=5, help="Frame interval for sampling OCR inference per track")
    parser.add_argument("--vehicle-model", default="models/yolo11s.pt", help="Path to YOLO vehicle detector weights")
    parser.add_argument("--plate-model", default="models/license_plate.pt", help="Path to YOLO licence plate weights")
    parser.add_argument("--helmet-model", default="models/helmet_detector.pt", help="Path to YOLO helmet detector weights")
    parser.add_argument("--conf-vehicle", type=float, default=0.25, help="Vehicle detection confidence threshold")
    parser.add_argument("--conf-plate", type=float, default=0.25, help="Plate detection confidence threshold")
    parser.add_argument("--conf-helmet", type=float, default=0.25, help="Helmet detection confidence threshold")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum number of frames to process")
    parser.add_argument("--device", default=None, help="Device ('cuda', '0', 'cpu', or auto-select)")
    parser.add_argument("--helmet-mode", choices=["two_stage", "crop", "full_frame", "hybrid"], default="two_stage", help="Helmet inference mode: two_stage (crop-based), full_frame, or hybrid")
    parser.add_argument("--crop-imgsz", type=int, default=320, help="Inference resolution for motorcycle rider-zone crops")
    parser.add_argument("--pad-horiz", type=float, default=0.25, help="Horizontal padding ratio for motorcycle rider-zone crops")
    parser.add_argument("--pad-above", type=float, default=0.70, help="Above padding ratio for motorcycle rider-zone crops")
    parser.add_argument("--pad-below", type=float, default=0.65, help="Below padding ratio for motorcycle rider-zone crops")
    parser.add_argument("--skip-counting", action="store_true", help="Disable virtual line entry/exit counting")
    parser.add_argument("--skip-plate", action="store_true", help="Disable licence plate detection & OCR")
    parser.add_argument("--skip-helmet", action="store_true", help="Disable motorcycle helmet safety assessment")

    args = parser.parse_args()

    # Resolve virtual line from explicit CLI argument, camera preset, or default
    line_arg = args.line
    direction_arg = args.direction

    if line_arg is None:
        if args.camera_id in CAMERA_LINE_PRESETS:
            preset_line, preset_dir = CAMERA_LINE_PRESETS[args.camera_id]
            line_str = preset_line
            if direction_arg is None or direction_arg == "A_to_B":
                direction_arg = preset_dir
        else:
            line_str = "0.08,0.52,0.72,0.52"
            if direction_arg is None:
                direction_arg = "B_to_A"
    elif line_arg in CAMERA_LINE_PRESETS:
        line_str, preset_dir = CAMERA_LINE_PRESETS[line_arg]
        if direction_arg is None or direction_arg == "A_to_B":
            direction_arg = preset_dir
    else:
        line_str = line_arg
        if direction_arg is None:
            direction_arg = "B_to_A"

    line_vals = [float(x.strip()) for x in line_str.split(",")]
    if len(line_vals) != 4:
        parser.error(f"--line must be four comma-separated floats (x1,y1,x2,y2) or valid preset name, got '{line_str}'.")

    try:
        metrics = run_unified_pipeline(
            input_video=args.input,
            output_video=args.output_video,
            output_csv=args.output_csv,
            evidence_dir=args.evidence_dir,
            db_path=args.db,
            run_id=args.run_id,
            camera_id=args.camera_id,
            line_coords=(line_vals[0], line_vals[1], line_vals[2], line_vals[3]),
            entry_direction=direction_arg,
            hysteresis_px=args.hysteresis,
            vehicle_model_path=args.vehicle_model,
            plate_model_path=args.plate_model,
            helmet_model_path=args.helmet_model,
            conf_vehicle=args.conf_vehicle,
            conf_plate=args.conf_plate,
            conf_helmet=args.conf_helmet,
            ocr_interval_frames=args.ocr_interval,
            max_frames=args.max_frames,
            device=args.device,
            helmet_mode=args.helmet_mode,
            crop_imgsz=args.crop_imgsz,
            pad_horiz=args.pad_horiz,
            pad_above=args.pad_above,
            pad_below=args.pad_below,
            skip_counting=args.skip_counting,
            skip_plate=args.skip_plate,
            skip_helmet=args.skip_helmet
        )
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] Pipeline execution failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
