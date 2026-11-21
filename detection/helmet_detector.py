"""
helmet_detector.py - Modular Pretrained Helmet Detector for CampusSecurityAI
Phase 6: Detects safety helmets and uncovered heads for motorcycle riders
using a pretrained YOLOv8 model.
Supports GPU acceleration (CUDA) and CPU fallback.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import torch
from ultralytics import YOLO


@dataclass
class HelmetDetection:
    """Represents a single detected helmet or head instance."""
    bbox: Tuple[float, float, float, float]  # [x1, y1, x2, y2]
    confidence: float                        # Model confidence score [0.0, 1.0]
    class_id: int                            # 0: With Helmet, 1: Without Helmet
    class_name: str                          # Human-readable class name
    frame_index: Optional[int] = None        # Video frame index if available

    def to_dict(self) -> Dict:
        """Convert detection instance to a serializable dictionary."""
        data = {
            "bbox": [round(c, 2) for c in self.bbox],
            "confidence": round(self.confidence, 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
        }
        if self.frame_index is not None:
            data["frame_index"] = self.frame_index
        return data

    @property
    def width(self) -> float:
        """Width of detected bounding box in pixels."""
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        """Height of detected bounding box in pixels."""
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        """Area of detected bounding box in square pixels."""
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        """Center coordinate (cx, cy) of the bounding box."""
        return (
            (self.bbox[0] + self.bbox[2]) / 2.0,
            (self.bbox[1] + self.bbox[3]) / 2.0
        )

    @property
    def is_helmet(self) -> bool:
        """True if detection represents a helmet, False if without helmet."""
        return self.class_id == 0 or "with helmet" in self.class_name.lower()


class HelmetDetector:
    """
    Modular helmet and uncovered head detector using pretrained YOLOv8.
    Distinguishes 'With Helmet' and 'Without Helmet' conditions.
    Clips bounding boxes to frame boundaries and handles invalid inputs gracefully.
    """

    # Verified class mappings from pretrained model weights
    DEFAULT_CLASSES: Dict[int, str] = {
        0: "With Helmet",
        1: "Without Helmet"
    }

    # BGR Color scheme: Green for With Helmet, Vibrant Red for Without Helmet
    CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
        "With Helmet": (0, 200, 0),        # Vibrant Green
        "Without Helmet": (0, 30, 230),     # Bright Red / Crimson
        "default": (0, 215, 255)            # Amber/Gold
    }

    def __init__(
        self,
        model_path: Union[str, Path] = "models/helmet_detector.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: Optional[int] = None,
        device: Optional[Union[str, int]] = None
    ):
        """
        Initialize the helmet detector.

        Args:
            model_path: Path to pretrained helmet detector weights (.pt).
            conf_threshold: Minimum detection confidence threshold (0.0 to 1.0).
            iou_threshold: NMS IoU threshold.
            imgsz: Input image inference size (None to use model's native trained size, e.g. 224).
            device: Compute device ('0', 'cpu', None for auto-detect).
        """
        self.model_path = Path(model_path)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz) if imgsz is not None else None

        # Resolve compute device
        self.device = self._resolve_device(device)

        # Load YOLO model
        self.model = self._load_model()

        # Cache verified classes from model
        self.class_names: Dict[int, str] = dict(getattr(self.model, "names", self.DEFAULT_CLASSES))


    def _resolve_device(self, device: Optional[Union[str, int]]) -> str:
        """Determines whether CUDA GPU or CPU should be used."""
        if device is not None:
            return str(device)
        if torch.cuda.is_available():
            return "0"  # Default to GPU 0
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
                f"Helmet model weights not found at '{self.model_path.resolve()}'. "
                f"Please ensure pretrained weights are placed at models/helmet_detector.pt."
            )
        try:
            return YOLO(str(self.model_path))
        except Exception as e:
            raise RuntimeError(f"Failed to load helmet YOLO model from '{self.model_path}': {e}") from e

    def detect(
        self,
        image_input: Union[str, Path, np.ndarray],
        frame_index: Optional[int] = None
    ) -> List[HelmetDetection]:
        """
        Run helmet/head detection on an image path or loaded BGR numpy frame.

        Args:
            image_input: File path (str/Path) or OpenCV BGR numpy array.
            frame_index: Optional frame index for video sequences.

        Returns:
            List of HelmetDetection objects with clipped bounding boxes.
        """
        # Validate input
        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.is_file():
                raise FileNotFoundError(f"Input image file does not exist: {path.resolve()}")
            img_to_run = str(path)
            sample_read = cv2.imread(str(path))
            if sample_read is None:
                raise ValueError(f"Failed to decode image from path: {path.resolve()}")
            img_h, img_w = sample_read.shape[:2]
        elif isinstance(image_input, np.ndarray):
            if image_input.size == 0 or image_input.ndim != 3:
                raise ValueError(
                    f"Invalid image array with shape {getattr(image_input, 'shape', None)}. "
                    f"Expected 3-channel BGR image."
                )
            img_to_run = image_input
            img_h, img_w = image_input.shape[:2]
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        # Run inference
        try:
            predict_kwargs = {
                "source": img_to_run,
                "conf": self.conf_threshold,
                "iou": self.iou_threshold,
                "device": self.device,
                "verbose": False
            }
            if self.imgsz is not None:
                predict_kwargs["imgsz"] = self.imgsz
            results = self.model.predict(**predict_kwargs)
        except Exception as e:
            raise RuntimeError(f"Error during helmet YOLO model inference: {e}") from e


        detections: List[HelmetDetection] = []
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
            # Clip bounding box coordinates strictly to image dimensions
            clipped_x1 = max(0.0, min(float(bbox[0]), float(img_w)))
            clipped_y1 = max(0.0, min(float(bbox[1]), float(img_h)))
            clipped_x2 = max(0.0, min(float(bbox[2]), float(img_w)))
            clipped_y2 = max(0.0, min(float(bbox[3]), float(img_h)))

            # Exclude degenerate boxes
            if (clipped_x2 - clipped_x1) < 1.0 or (clipped_y2 - clipped_y1) < 1.0:
                continue

            cls_name = self.class_names.get(int(cls_id), f"class_{cls_id}")

            det = HelmetDetection(
                bbox=(clipped_x1, clipped_y1, clipped_x2, clipped_y2),
                confidence=float(conf),
                class_id=int(cls_id),
                class_name=cls_name,
                frame_index=frame_index
            )
            detections.append(det)

        return detections

    def detect_on_crop(
        self,
        frame: np.ndarray,
        vehicle_bbox: Tuple[float, float, float, float],
        pad_horiz_ratio: float = 0.25,
        pad_above_ratio: float = 0.70,
        pad_below_ratio: float = 0.65,
        crop_imgsz: int = 320,
        frame_index: Optional[int] = None,
    ) -> Tuple[List["HelmetDetection"], bool]:
        """
        Two-stage helmet detection: crop the rider-zone from the full-resolution frame,
        run the helmet model on the crop, and translate detections back to full-frame
        pixel coordinates.

        The rider zone extends *above* the vehicle bounding box (where the head is),
        horizontally outward (for leaning riders), and slightly below the top edge
        (for the torso / backpack region). This is the same geometry used by
        HelmetAssessor.is_in_rider_zone() so associations remain consistent.

        Args:
            frame:            Full-resolution BGR image (e.g. 3840×2160).
            vehicle_bbox:     (x1, y1, x2, y2) vehicle bounding box in full-frame pixels.
            pad_horiz_ratio:  Horizontal padding beyond vehicle width on each side.
            pad_above_ratio:  How far above the vehicle top edge to extend (fraction of veh height).
            pad_below_ratio:  How far below the vehicle top edge to include (fraction of veh height).
            crop_imgsz:       Inference image size for the helmet model on this crop.
            frame_index:      Optional frame index for HelmetDetection metadata.

        Returns:
            (detections, valid) where detections are in full-frame pixel coordinates
            and valid is False if the crop was degenerate (no useful area to run on).
        """
        if frame is None or frame.size == 0 or frame.ndim != 3:
            return [], False

        img_h, img_w = frame.shape[:2]
        vx1, vy1, vx2, vy2 = vehicle_bbox
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)

        # Rider-zone crop boundaries (same geometry as HelmetAssessor.is_in_rider_zone)
        crop_x1 = int(max(0.0, vx1 - pad_horiz_ratio * vw))
        crop_y1 = int(max(0.0, vy1 - pad_above_ratio * vh))
        crop_x2 = int(min(float(img_w), vx2 + pad_horiz_ratio * vw))
        crop_y2 = int(min(float(img_h), vy1 + pad_below_ratio * vh))

        if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
            return [], False

        crop_w = crop_x2 - crop_x1
        crop_h = crop_y2 - crop_y1

        # Reject degenerate crops that are too small for reliable inference
        if crop_w < 20 or crop_h < 20:
            return [], False

        crop_img = frame[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        if crop_img.size == 0:
            return [], False

        # Run inference on the crop at the specified resolution
        try:
            predict_kwargs = {
                "source": crop_img,
                "conf": self.conf_threshold,
                "iou": self.iou_threshold,
                "device": self.device,
                "imgsz": crop_imgsz,
                "verbose": False,
            }
            results = self.model.predict(**predict_kwargs)
        except Exception:
            return [], False

        if not results:
            return [], True

        first_res = results[0]
        if first_res.boxes is None or len(first_res.boxes) == 0:
            return [], True

        boxes_cpu = first_res.boxes.cpu()
        xyxy_coords = boxes_cpu.xyxy.numpy()
        confidences = boxes_cpu.conf.numpy()
        class_ids = boxes_cpu.cls.numpy().astype(int)

        detections: List[HelmetDetection] = []
        for bbox, conf, cls_id in zip(xyxy_coords, confidences, class_ids):
            # Translate crop-relative coordinates to full-frame coordinates
            fx1 = float(bbox[0]) + crop_x1
            fy1 = float(bbox[1]) + crop_y1
            fx2 = float(bbox[2]) + crop_x1
            fy2 = float(bbox[3]) + crop_y1

            # Clip to full frame boundaries
            fx1 = max(0.0, min(fx1, float(img_w)))
            fy1 = max(0.0, min(fy1, float(img_h)))
            fx2 = max(0.0, min(fx2, float(img_w)))
            fy2 = max(0.0, min(fy2, float(img_h)))

            if (fx2 - fx1) < 1.0 or (fy2 - fy1) < 1.0:
                continue

            cls_name = self.class_names.get(int(cls_id), f"class_{cls_id}")
            detections.append(
                HelmetDetection(
                    bbox=(fx1, fy1, fx2, fy2),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=cls_name,
                    frame_index=frame_index,
                )
            )

        return detections, True

    def detect_batch_crops(
        self,
        frame: np.ndarray,
        vehicle_bboxes: List[Tuple[float, float, float, float]],
        pad_horiz_ratio: float = 0.25,
        pad_above_ratio: float = 0.70,
        pad_below_ratio: float = 0.65,
        crop_imgsz: int = 320,
        frame_index: Optional[int] = None,
    ) -> Tuple[List[List["HelmetDetection"]], int]:
        """
        Batched two-stage helmet detection: extract rider-zone crops for ALL motorcycles
        in a single frame, then run ONE batched model.predict() call across all crops.

        This reduces per-frame YOLO overhead from N calls (one per motorcycle) to 1 call
        with a batch of N crops. Useful when many motorcycles appear in the same frame.

        Args:
            frame:            Full-resolution BGR image.
            vehicle_bboxes:   List of (x1,y1,x2,y2) motorcycle bounding boxes.
            pad_horiz_ratio:  Horizontal padding fraction of vehicle width.
            pad_above_ratio:  Extension above vehicle top (fraction of vehicle height).
            pad_below_ratio:  Extension below vehicle top (fraction of vehicle height).
            crop_imgsz:       Inference resolution for the batched call.
            frame_index:      Optional frame index written to HelmetDetection metadata.

        Returns:
            (assigned, invalid_count) where:
              - assigned is a list-of-lists, index-aligned with vehicle_bboxes; each
                sub-list contains HelmetDetection objects in full-frame pixel coordinates.
              - invalid_count is the number of degenerate/skipped crops.
        """
        if frame is None or frame.size == 0 or frame.ndim != 3:
            return [[] for _ in vehicle_bboxes], len(vehicle_bboxes)

        if not vehicle_bboxes:
            return [], 0

        img_h, img_w = frame.shape[:2]

        # --- Phase 1: Extract all crops and record offsets ---
        crops: List[Optional[np.ndarray]] = []
        offsets: List[Optional[Tuple[int, int]]] = []  # (crop_x1, crop_y1) per bbox
        invalid_count = 0

        for vx1, vy1, vx2, vy2 in vehicle_bboxes:
            vw = max(1.0, vx2 - vx1)
            vh = max(1.0, vy2 - vy1)

            cx1 = int(max(0.0, vx1 - pad_horiz_ratio * vw))
            cy1 = int(max(0.0, vy1 - pad_above_ratio * vh))
            cx2 = int(min(float(img_w), vx2 + pad_horiz_ratio * vw))
            cy2 = int(min(float(img_h), vy1 + pad_below_ratio * vh))

            if cx2 <= cx1 or cy2 <= cy1 or (cx2 - cx1) < 20 or (cy2 - cy1) < 20:
                crops.append(None)
                offsets.append(None)
                invalid_count += 1
                continue

            crop_img = frame[cy1:cy2, cx1:cx2].copy()
            if crop_img.size == 0:
                crops.append(None)
                offsets.append(None)
                invalid_count += 1
                continue

            crops.append(crop_img)
            offsets.append((cx1, cy1))

        # Gather valid crops for the batched call
        valid_indices = [i for i, c in enumerate(crops) if c is not None]
        valid_crops = [crops[i] for i in valid_indices]

        assigned: List[List[HelmetDetection]] = [[] for _ in vehicle_bboxes]

        if not valid_crops:
            return assigned, invalid_count

        # --- Phase 2: Single batched YOLO inference call ---
        try:
            results = self.model.predict(
                source=valid_crops,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                device=self.device,
                imgsz=crop_imgsz,
                verbose=False,
            )
        except Exception:
            return assigned, invalid_count + len(valid_crops)

        # --- Phase 3: Translate each result back to full-frame coords ---
        for result, orig_idx in zip(results, valid_indices):
            ox1, oy1 = offsets[orig_idx]

            if result.boxes is None or len(result.boxes) == 0:
                continue

            boxes_cpu = result.boxes.cpu()
            xyxy_coords = boxes_cpu.xyxy.numpy()
            confidences = boxes_cpu.conf.numpy()
            class_ids = boxes_cpu.cls.numpy().astype(int)

            for bbox, conf, cls_id in zip(xyxy_coords, confidences, class_ids):
                fx1 = max(0.0, min(float(bbox[0]) + ox1, float(img_w)))
                fy1 = max(0.0, min(float(bbox[1]) + oy1, float(img_h)))
                fx2 = max(0.0, min(float(bbox[2]) + ox1, float(img_w)))
                fy2 = max(0.0, min(float(bbox[3]) + oy1, float(img_h)))

                if (fx2 - fx1) < 1.0 or (fy2 - fy1) < 1.0:
                    continue

                cls_name = self.class_names.get(int(cls_id), f"class_{cls_id}")
                assigned[orig_idx].append(
                    HelmetDetection(
                        bbox=(fx1, fy1, fx2, fy2),
                        confidence=float(conf),
                        class_id=int(cls_id),
                        class_name=cls_name,
                        frame_index=frame_index,
                    )
                )

        return assigned, invalid_count


    def crop_detection(
        self,
        frame: np.ndarray,
        detection: HelmetDetection,
        padding: int = 4
    ) -> Optional[np.ndarray]:
        """
        Safely crop the detected helmet or head region from a frame.

        Args:
            frame: OpenCV BGR image array.
            detection: Target HelmetDetection instance.
            padding: Pixel padding around the bounding box.

        Returns:
            Cropped BGR image numpy array or None if crop is degenerate.
        """
        if frame is None or frame.size == 0 or frame.ndim != 3:
            return None

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = detection.bbox

        x1_pad = max(0, int(round(x1)) - padding)
        y1_pad = max(0, int(round(y1)) - padding)
        x2_pad = min(w, int(round(x2)) + padding)
        y2_pad = min(h, int(round(y2)) + padding)

        if x2_pad <= x1_pad or y2_pad <= y1_pad:
            return None

        crop = frame[y1_pad:y2_pad, x1_pad:x2_pad].copy()
        return crop if crop.size > 0 else None

    def annotate_frame(
        self,
        frame: np.ndarray,
        detections: List[HelmetDetection],
        line_thickness: int = 2,
        font_scale: float = 0.5
    ) -> np.ndarray:
        """
        Draw clean bounding boxes, labels, and confidence tags on a copy of the frame.

        Args:
            frame: OpenCV BGR image array.
            detections: List of HelmetDetection instances.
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

            # Label text
            label = f"{det.class_name} {det.confidence:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )

            # Label background banner
            label_y1 = max(0, y1 - text_h - baseline - 4)
            label_y2 = y1
            cv2.rectangle(
                annotated,
                (x1, label_y1),
                (x1 + text_w + 6, label_y2),
                color,
                -1
            )

            # Label text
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

    def merge_and_deduplicate(
        self,
        crop_detections: List[HelmetDetection],
        full_frame_detections: List[HelmetDetection],
        iou_threshold: float = 0.40,
    ) -> List[HelmetDetection]:
        """Convenience instance method delegating to merge_and_deduplicate_detections."""
        return merge_and_deduplicate_detections(
            crop_detections=crop_detections,
            full_frame_detections=full_frame_detections,
            iou_threshold=iou_threshold
        )


def compute_box_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """
    Compute Intersection over Union (IoU) between two bounding boxes [x1, y1, x2, y2].
    Returns float in [0.0, 1.0].
    """
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
    denom = area_a + area_b - inter_area

    if denom <= 0.0:
        return 0.0

    return inter_area / denom


def deduplicate_detections(
    detections: List[HelmetDetection],
    iou_threshold: float = 0.40,
) -> List[HelmetDetection]:
    """
    Remove duplicate/redundant helmet detections within the same set,
    keeping higher-confidence detections first.
    """
    if len(detections) <= 1:
        return list(detections)

    sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[HelmetDetection] = []

    for det in sorted_dets:
        duplicate = False
        for k in kept:
            if compute_box_iou(det.bbox, k.bbox) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(det)

    return kept


def merge_and_deduplicate_detections(
    crop_detections: List[HelmetDetection],
    full_frame_detections: List[HelmetDetection],
    iou_threshold: float = 0.40,
) -> List[HelmetDetection]:
    """
    Merge detections from crop-based and full-frame passes, deduplicating
    overlapping bounding boxes and preferring the crop-based detection.

    Args:
        crop_detections: Detections obtained from motorcycle/rider crops.
        full_frame_detections: Detections obtained from full-frame inference.
        iou_threshold: IoU overlap threshold above which detections are duplicates.

    Returns:
        List of merged HelmetDetection instances with crop detections prioritized.
    """
    if not full_frame_detections:
        return deduplicate_detections(crop_detections, iou_threshold)
    if not crop_detections:
        return deduplicate_detections(full_frame_detections, iou_threshold)

    # First deduplicate within crop detections themselves
    clean_crop = deduplicate_detections(crop_detections, iou_threshold)
    merged: List[HelmetDetection] = list(clean_crop)

    # For each full-frame detection, include only if it does NOT match any crop detection
    for ff_det in full_frame_detections:
        is_dup = False
        for c_det in clean_crop:
            if compute_box_iou(ff_det.bbox, c_det.bbox) >= iou_threshold:
                is_dup = True
                break
        if not is_dup:
            merged.append(ff_det)

    return merged

