"""
vehicle_detector.py - Modular Pretrained Vehicle Detector for CampusSecurityAI
Detects standard COCO vehicle classes (car, motorcycle, bus, truck) using YOLO11.
Supports automatic GPU selection with seamless CPU fallback.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union, Dict
import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO


@dataclass
class Detection:
    """Represents a single detected vehicle instance."""
    bbox: Tuple[float, float, float, float]  # [x1, y1, x2, y2]
    class_id: int                            # COCO class index
    class_name: str                          # Human-readable label ('car', 'bus', etc.)
    confidence: float                        # Confidence score in [0.0, 1.0]

    def to_dict(self) -> Dict:
        return {
            "bbox": [round(c, 2) for c in self.bbox],
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4)
        }


class VehicleDetector:
    """
    Reusable vehicle detector using Ultralytics YOLO models.
    Filters specifically for vehicles relevant to campus security.
    """

    # Target COCO classes for campus vehicle monitoring
    DEFAULT_VEHICLE_CLASSES: Dict[int, str] = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck"
    }

    # Distinct color palette (BGR) for clear visualization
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
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: Optional[Union[str, int]] = None,
        target_classes: Optional[Dict[int, str]] = None
    ):
        """
        Initialize the vehicle detector.

        Args:
            model_path: Path to YOLO weights (.pt). Defaults to 'models/yolo11s.pt'.
            conf_threshold: Minimum detection confidence threshold (0.0 to 1.0).
            iou_threshold: NMS IoU threshold.
            imgsz: Input image inference size.
            device: Computing device ('0', 'cpu', None for auto-detect).
            target_classes: Mapping of class_id -> name. Defaults to car, motorcycle, bus, truck.
        """
        self.model_path = Path(model_path)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.target_classes = target_classes or self.DEFAULT_VEHICLE_CLASSES

        # Resolve compute device
        self.device = self._resolve_device(device)

        # Load YOLO model
        self.model = self._load_model()

    def _resolve_device(self, device: Optional[Union[str, int]]) -> str:
        """Determines whether CUDA GPU or CPU should be utilized."""
        if device is not None:
            return str(device)

        if torch.cuda.is_available():
            return "0"  # GPU device 0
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
        """Loads YOLO weights, handling missing files gracefully."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{self.model_path.resolve()}'. "
                f"Please ensure pretrained weights are downloaded."
            )
        try:
            model = YOLO(str(self.model_path))
            return model
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model from '{self.model_path}': {e}") from e

    def detect(self, image_input: Union[str, Path, np.ndarray]) -> List[Detection]:
        """
        Run vehicle detection on an image path or loaded BGR numpy frame.

        Args:
            image_input: File path (str/Path) or OpenCV BGR numpy array.

        Returns:
            List of Detection objects matching target vehicle classes.
        """
        # Validate input
        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.is_file():
                raise FileNotFoundError(f"Input image file does not exist: {path.resolve()}")
            img_to_run = str(path)
        elif isinstance(image_input, np.ndarray):
            if image_input.size == 0 or image_input.ndim != 3:
                raise ValueError(f"Invalid image array with shape {getattr(image_input, 'shape', None)}")
            img_to_run = image_input
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        # Run inference
        try:
            results = self.model.predict(
                source=img_to_run,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                classes=list(self.target_classes.keys()),
                device=self.device,
                verbose=False
            )
        except Exception as e:
            raise RuntimeError(f"Error during YOLO model inference: {e}") from e

        # Parse detections
        detections: List[Detection] = []
        if not results:
            return detections

        first_res = results[0]
        if first_res.boxes is None or len(first_res.boxes) == 0:
            return detections

        boxes_cpu = first_res.boxes.cpu()
        xyxy_coords = boxes_cpu.xyxy.numpy()
        confidences = boxes_cpu.conf.numpy()
        class_ids = boxes_cpu.cls.numpy().astype(int)

        for bbox, conf, cls_id in zip(xyxy_coords, confidences, class_ids):
            if cls_id in self.target_classes:
                class_label = self.target_classes[cls_id]
                det = Detection(
                    bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                    class_id=int(cls_id),
                    class_name=class_label,
                    confidence=float(conf)
                )
                detections.append(det)

        return detections

    def annotate_frame(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        line_thickness: int = 2,
        font_scale: float = 0.5
    ) -> np.ndarray:
        """
        Draw clean bounding boxes, labels, and confidence tags on a copy of the frame.

        Args:
            frame: OpenCV BGR image array.
            detections: List of Detection instances.
            line_thickness: Width of bounding box lines.
            font_scale: Font scale for label text.

        Returns:
            Annotated BGR numpy image.
        """
        annotated = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = [int(round(c)) for c in det.bbox]
            color = self.CLASS_COLORS.get(det.class_name, self.CLASS_COLORS["default"])

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_thickness)

            # Prepare text label
            label = f"{det.class_name} {det.confidence:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )

            # Draw background label box
            label_y1 = max(0, y1 - text_h - baseline - 4)
            label_y2 = y1
            cv2.rectangle(
                annotated,
                (x1, label_y1),
                (x1 + text_w + 6, label_y2),
                color,
                -1
            )

            # Draw label text (white or contrasting dark)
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
