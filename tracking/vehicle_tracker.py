"""
vehicle_tracker.py - Persistent Multi-Object Vehicle Tracker for CampusSecurityAI
Integrates YOLO11 with ByteTrack for persistent identity assignment across video frames.
Supports automatic GPU acceleration with graceful CPU fallback and per-video state resets.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import cv2
import numpy as np
import torch
from ultralytics import YOLO


class TrackLifecycleState(str, Enum):
    """Lifecycle state machine states for tracked vehicles across frames."""
    ACTIVE = "ACTIVE"                       # Actively detected in the current frame
    TEMPORARILY_LOST = "TEMPORARILY_LOST"   # Missing in current frame, but within recovery window
    REACQUIRED = "REACQUIRED"               # Successfully recovered after temporary loss
    RETIRED = "RETIRED"                     # Concluded track, departed or timed out; cannot be resurrected


@dataclass
class TrackMetadata:
    """Historical and state tracking metadata maintained per persistent vehicle track."""
    track_id: int
    class_id: int
    class_name: str
    state: TrackLifecycleState = TrackLifecycleState.ACTIVE
    first_frame: int = 0
    last_frame: int = 0
    lost_frames: int = 0
    reacquired_count: int = 0
    last_bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    velocity: Tuple[float, float] = (0.0, 0.0)  # (vx, vy) pixels per frame
    history_centers: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class TrackedVehicle:
    """Represents a detected vehicle with an assigned persistent tracking ID and lifecycle state."""
    track_id: Optional[int]                  # Persistent track ID assigned by ByteTrack (None if unassigned)
    bbox: Tuple[float, float, float, float]  # [x1, y1, x2, y2] bounding box
    class_id: int                            # COCO class ID (2: car, 3: motorcycle, 5: bus, 7: truck)
    class_name: str                          # Human-readable vehicle label
    confidence: float                        # Detection confidence in [0.0, 1.0]
    state: TrackLifecycleState = TrackLifecycleState.ACTIVE
    lost_frames: int = 0

    def to_dict(self) -> Dict:
        return {
            "track_id": self.track_id,
            "bbox": [round(c, 2) for c in self.bbox],
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "state": self.state.value if isinstance(self.state, TrackLifecycleState) else str(self.state),
            "lost_frames": self.lost_frames,
        }


class VehicleTracker:
    """
    Persistent vehicle tracking system utilizing ByteTrack and YOLO11.
    Maintains vehicle identities across consecutive video frames and supports state resets.
    """

    # Campus vehicle classes (COCO indices)
    DEFAULT_VEHICLE_CLASSES: Dict[int, str] = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck"
    }

    # BGR Color palette per vehicle class
    CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
        "car": (255, 128, 0),        # Vibrant Blue/Orange
        "motorcycle": (0, 165, 255), # Bright Orange
        "bus": (255, 0, 128),        # Deep Violet/Pink
        "truck": (0, 215, 255),      # Gold/Yellow
        "default": (0, 255, 0)       # Green
    }

    def __init__(
        self,
        model_path: Union[str, Path] = "models/yolo11s.pt",
        tracker_config: str = "bytetrack.yaml",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: Optional[Union[str, int]] = None,
        target_classes: Optional[Dict[int, str]] = None,
        max_lost_frames: int = 30,
        reacquire_max_distance_px: float = 120.0,
        reacquire_min_iou: float = 0.15,
        edge_margin_px: float = 25.0,
        enable_reacquisition: bool = True
    ):
        """
        Initialize the vehicle tracker with lifecycle state machine.

        Args:
            model_path: Path to pretrained YOLO weights (.pt).
            tracker_config: Tracker configuration file ('bytetrack.yaml').
            conf_threshold: Minimum detection confidence threshold (0.0 to 1.0).
            iou_threshold: NMS IoU threshold.
            imgsz: Input frame resolution for inference.
            device: Compute device ('0', 'cpu', None for auto-detect).
            target_classes: Mapping of class IDs to human-readable names.
            max_lost_frames: Maximum frames a track may remain lost before being permanently retired.
            reacquire_max_distance_px: Maximum center distance allowed for stitching temporarily lost tracks.
            reacquire_min_iou: Minimum IoU overlap required for spatial track reacquisition.
            edge_margin_px: Boundary margin in pixels where lost tracks are retired immediately.
            enable_reacquisition: If True, matches new tracks to temporarily lost tracks of identical class.
        """
        self.model_path = Path(model_path)
        self.tracker_config = tracker_config
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.target_classes = target_classes or self.DEFAULT_VEHICLE_CLASSES

        # Phase 6 Configurable Lifecycle Parameters
        self.max_lost_frames: int = int(max_lost_frames)
        self.reacquire_max_distance_px: float = float(reacquire_max_distance_px)
        self.reacquire_min_iou: float = float(reacquire_min_iou)
        self.edge_margin_px: float = float(edge_margin_px)
        self.enable_reacquisition: bool = bool(enable_reacquisition)

        # Resolve compute device
        self.device = self._resolve_device(device)

        # Load YOLO model
        self.model = self._load_model()

        # Internal state & lifecycle tracking
        self.frame_count: int = 0
        self.active_track_ids: Set[int] = set()
        self.all_seen_track_ids: Set[int] = set()
        self.retired_track_ids: Set[int] = set()
        self.tracks_metadata: Dict[int, TrackMetadata] = {}
        self.raw_to_canonical_id: Dict[int, int] = {}
        self.lifecycle_events: List[Dict[str, Any]] = []
        self.id_switches_prevented: int = 0

    def _resolve_device(self, device: Optional[Union[str, int]]) -> str:
        """Determines whether CUDA GPU or CPU should be used."""
        if device is not None:
            return str(device)
        if torch.cuda.is_available():
            return "0"
        return "cpu"

    @property
    def device_name(self) -> str:
        """Returns readable name of current inference device."""
        if self.device != "cpu" and torch.cuda.is_available():
            try:
                device_idx = int(self.device) if self.device.isdigit() else 0
                return f"GPU ({torch.cuda.get_device_name(device_idx)})"
            except Exception:
                return f"CUDA Device {self.device}"
        return "CPU (Host)"

    def _load_model(self) -> YOLO:
        """Loads YOLO weights with graceful error handling."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{self.model_path.resolve()}'. "
                f"Please ensure pretrained weights exist in models/."
            )
        try:
            return YOLO(str(self.model_path))
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model from '{self.model_path}': {e}") from e

    def reset(self) -> None:
        """
        Resets all tracking states, Kalman filter histories, and seen track IDs.
        Must be called when switching to a new video file or camera stream.
        """
        self.frame_count = 0
        self.active_track_ids.clear()
        self.all_seen_track_ids.clear()

        # Reset Ultralytics ByteTracker internal state if initialized
        if hasattr(self.model, "predictor") and self.model.predictor is not None:
            if hasattr(self.model.predictor, "trackers"):
                for trk in self.model.predictor.trackers:
                    if hasattr(trk, "reset"):
                        trk.reset()
                    if hasattr(trk, "reset_id"):
                        trk.reset_id()

    def track(
        self,
        frame_input: Union[str, Path, np.ndarray],
        persist: bool = True
    ) -> List[TrackedVehicle]:
        """
        Process a single video frame, perform vehicle detection, and update ByteTrack associations.

        Args:
            frame_input: Image file path or OpenCV BGR numpy array.
            persist: Keep track state across consecutive calls (True for video tracking).

        Returns:
            List of TrackedVehicle objects for the current frame.
        """
        # Validate frame input
        if frame_input is None:
            raise ValueError("Input frame cannot be None.")

        if isinstance(frame_input, (str, Path)):
            path = Path(frame_input)
            if not path.is_file():
                raise FileNotFoundError(f"Input image file does not exist: {path.resolve()}")
            img_to_track = str(path)
        elif isinstance(frame_input, np.ndarray):
            if frame_input.size == 0 or frame_input.ndim != 3:
                raise ValueError(
                    f"Invalid frame array with shape {getattr(frame_input, 'shape', None)}"
                )
            img_to_track = frame_input
        else:
            raise TypeError(f"Unsupported input type for tracking: {type(frame_input)}")

        self.frame_count += 1

        # Run ByteTrack tracking inference
        try:
            results = self.model.track(
                source=img_to_track,
                persist=persist,
                tracker=self.tracker_config,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                classes=list(self.target_classes.keys()),
                device=self.device,
                verbose=False
            )
        except Exception as e:
            raise RuntimeError(f"Error during ByteTrack execution: {e}") from e

        tracked_vehicles: List[TrackedVehicle] = []
        current_frame_ids: set = set()

        if not results:
            self.active_track_ids = set()
            return tracked_vehicles

        first_res = results[0]
        if first_res.boxes is None or len(first_res.boxes) == 0:
            self.active_track_ids = set()
            return tracked_vehicles

        boxes = first_res.boxes.cpu()
        xyxy = boxes.xyxy.numpy()
        confs = boxes.conf.numpy()
        classes = boxes.cls.numpy().astype(int)

        # Track IDs tensor may be None if tracker has not yet associated tracks
        track_ids = None
        if boxes.id is not None:
            track_ids = boxes.id.numpy().astype(int)

        for i, (bbox, conf, cls_id) in enumerate(zip(xyxy, confs, classes)):
            if cls_id in self.target_classes:
                class_label = self.target_classes[cls_id]
                tid = int(track_ids[i]) if (track_ids is not None and i < len(track_ids)) else None

                if tid is not None:
                    current_frame_ids.add(tid)
                    self.all_seen_track_ids.add(tid)

                tracked_vehicles.append(
                    TrackedVehicle(
                        track_id=tid,
                        bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                        class_id=int(cls_id),
                        class_name=class_label,
                        confidence=float(conf)
                    )
                )

        self.active_track_ids = current_frame_ids
        return tracked_vehicles

    def annotate_frame(
        self,
        frame: np.ndarray,
        tracked_vehicles: List[TrackedVehicle],
        line_thickness: int = 2,
        font_scale: float = 0.55
    ) -> np.ndarray:
        """
        Draw bounding boxes and persistent tracking tags on a frame copy.

        Args:
            frame: OpenCV BGR image array.
            tracked_vehicles: List of TrackedVehicle objects.
            line_thickness: Width of bounding box borders.
            font_scale: Font scale for label text.

        Returns:
            Annotated BGR numpy image array.
        """
        annotated = frame.copy()

        for veh in tracked_vehicles:
            x1, y1, x2, y2 = [int(round(c)) for c in veh.bbox]
            color = self.CLASS_COLORS.get(veh.class_name, self.CLASS_COLORS["default"])

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_thickness)

            # Format label with tracking ID
            if veh.track_id is not None:
                label = f"#{veh.track_id} {veh.class_name} {veh.confidence:.2f}"
            else:
                label = f"{veh.class_name} {veh.confidence:.2f}"

            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )

            # Draw background tag
            label_y1 = max(0, y1 - text_h - baseline - 4)
            label_y2 = y1
            cv2.rectangle(
                annotated,
                (x1, label_y1),
                (x1 + text_w + 6, label_y2),
                color,
                -1
            )

            # Draw label text
            text_pos = (x1 + 3, y1 - baseline - 2 if y1 - baseline - 2 > 0 else y1 + text_h + 2)
            cv2.putText(
                annotated,
                label,
                text_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        return annotated
