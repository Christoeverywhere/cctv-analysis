"""
plate_detector.py - Modular Pretrained Licence Plate Detector for CampusSecurityAI
Locates vehicle licence plates using a dedicated pretrained YOLO model.
Supports GPU acceleration (CUDA) and CPU fallback.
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
class PlateDetection:
    """Represents a single detected licence plate instance."""
    bbox: Tuple[float, float, float, float]  # [x1, y1, x2, y2]
    confidence: float                        # Plate detector confidence score [0.0, 1.0]
    class_id: int = 0                        # Model class id (typically 0 for licence plate)
    class_name: str = "license_plate"        # Label name

    def to_dict(self) -> Dict:
        """Convert detection instance to a serializable dictionary."""
        return {
            "bbox": [round(c, 2) for c in self.bbox],
            "confidence": round(self.confidence, 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
        }

    @property
    def width(self) -> float:
        """Width of detected bounding box."""
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        """Height of detected bounding box."""
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        """Area of detected bounding box in pixels."""
        return self.width * self.height


class LicensePlateDetector:
    """
    Modular licence-plate detector using a dedicated pretrained YOLO model.
    Detects plate regions, clips boxes to image boundaries, and provides
    safe cropping utilities.
    """

    DEFAULT_COLOR: Tuple[int, int, int] = (0, 215, 255)  # Bright Amber/Gold for plate bounding boxes

    def __init__(
        self,
        model_path: Union[str, Path] = "models/license_plate.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: Optional[Union[str, int]] = None
    ):
        """
        Initialize the licence plate detector.

        Args:
            model_path: Path to pretrained plate detector weights (.pt).
            conf_threshold: Minimum detection confidence threshold (0.0 to 1.0).
            iou_threshold: NMS IoU threshold.
            imgsz: Input image inference size.
            device: Compute device ('0', 'cpu', None for auto-detect).
        """
        self.model_path = Path(model_path)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)

        # Resolve compute device
        self.device = self._resolve_device(device)

        # Load YOLO model
        self.model = self._load_model()

    def _resolve_device(self, device: Optional[Union[str, int]]) -> str:
        """Determines whether CUDA GPU or CPU should be used."""
        if device is not None:
            return str(device)
        if torch.cuda.is_available():
            return "0"  # GPU device 0
        return "cpu"

    @property
    def device_name(self) -> str:
        """Returns human-readable name of current inference device."""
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
                f"Licence plate model weights not found at '{self.model_path.resolve()}'. "
                f"Please ensure pretrained weights are placed at models/license_plate.pt."
            )
        try:
            return YOLO(str(self.model_path))
        except Exception as e:
            raise RuntimeError(f"Failed to load licence plate YOLO model from '{self.model_path}': {e}") from e

    def detect(self, image_input: Union[str, Path, np.ndarray]) -> List[PlateDetection]:
        """
        Run plate detection on an image path or loaded BGR numpy frame.

        Args:
            image_input: File path (str/Path) or OpenCV BGR numpy array.

        Returns:
            List of PlateDetection objects with clipped bounding boxes.
        """
        # Validate input
        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.is_file():
                raise FileNotFoundError(f"Input image file does not exist: {path.resolve()}")
            img_to_run = str(path)
            # Determine image dimensions for clipping
            sample_read = cv2.imread(str(path))
            if sample_read is None:
                raise ValueError(f"Failed to decode image from path: {path.resolve()}")
            img_h, img_w = sample_read.shape[:2]
        elif isinstance(image_input, np.ndarray):
            if image_input.size == 0 or image_input.ndim != 3:
                raise ValueError(f"Invalid image array with shape {getattr(image_input, 'shape', None)}")
            img_to_run = image_input
            img_h, img_w = image_input.shape[:2]
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        # Run inference
        try:
            results = self.model.predict(
                source=img_to_run,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False
            )
        except Exception as e:
            raise RuntimeError(f"Error during licence plate YOLO model inference: {e}") from e

        detections: List[PlateDetection] = []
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
            # Clip bounding box coordinates to image dimensions
            x1 = max(0.0, min(float(bbox[0]), float(img_w)))
            y1 = max(0.0, min(float(bbox[1]), float(img_h)))
            x2 = max(0.0, min(float(bbox[2]), float(img_w)))
            y2 = max(0.0, min(float(bbox[3]), float(img_h)))

            # Discard degraded zero-dimension boxes
            if x2 <= x1 or y2 <= y1:
                continue

            class_name = self.model.names.get(int(cls_id), "license_plate")

            det = PlateDetection(
                bbox=(x1, y1, x2, y2),
                confidence=float(conf),
                class_id=int(cls_id),
                class_name=class_name
            )
            detections.append(det)

        return detections

    def crop_plates(
        self,
        frame: np.ndarray,
        detections: List[PlateDetection],
        padding_px: int = 0
    ) -> List[Tuple[PlateDetection, np.ndarray]]:
        """
        Crop all detected plate regions from a frame with optional padding.

        Args:
            frame: OpenCV BGR image array.
            detections: List of PlateDetection objects.
            padding_px: Pixels to expand each side of the crop (clamped to frame boundaries).

        Returns:
            List of (PlateDetection, crop_image) tuples.
        """
        if frame is None or frame.size == 0 or frame.ndim != 3:
            raise ValueError(f"Invalid frame array for cropping: {getattr(frame, 'shape', None)}")

        h, w = frame.shape[:2]
        crops: List[Tuple[PlateDetection, np.ndarray]] = []

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            crop_x1 = max(0, int(round(x1)) - padding_px)
            crop_y1 = max(0, int(round(y1)) - padding_px)
            crop_x2 = min(w, int(round(x2)) + padding_px)
            crop_y2 = min(h, int(round(y2)) + padding_px)

            if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
                continue

            crop = frame[crop_y1:crop_y2, crop_x1:crop_x2].copy()
            crops.append((det, crop))

        return crops

    def annotate_frame(
        self,
        frame: np.ndarray,
        detections: List[PlateDetection],
        line_thickness: int = 2,
        font_scale: float = 0.5,
        color: Optional[Tuple[int, int, int]] = None
    ) -> np.ndarray:
        """
        Draw clean plate bounding boxes, labels, and detection confidence on a copy of the frame.

        Args:
            frame: OpenCV BGR image array.
            detections: List of PlateDetection instances.
            line_thickness: Bounding box line thickness.
            font_scale: Font scale for label text.
            color: Optional custom BGR color tuple.

        Returns:
            Annotated BGR numpy image.
        """
        annotated = frame.copy()
        box_color = color or self.DEFAULT_COLOR

        for det in detections:
            x1, y1, x2, y2 = [int(round(c)) for c in det.bbox]

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, line_thickness)

            # Clearly distinguish plate-detection confidence from OCR confidence
            label = f"Plate Det: {det.confidence:.2f}"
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
                box_color,
                -1
            )

            # Draw text label in dark text for readability on amber/gold background
            text_pos = (x1 + 3, y1 - baseline - 2 if y1 - baseline - 2 > 0 else y1 + text_h + 2)
            cv2.putText(
                annotated,
                label,
                text_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                1,
                cv2.LINE_AA
            )

        return annotated
