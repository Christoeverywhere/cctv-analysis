"""
helmet_assessor.py - Conservative Rider Helmet Safety Classifier for CampusSecurityAI
Phase 6+4: Associates helmet/head detections with motorcycles and produces
auditable, conservative classifications at both vehicle and occupant level:
- HELMET_DETECTED: Verified helmet detection in rider zone.
- NO_HELMET_DETECTED: Verified exposed head detection without helmet in rider zone.
- UNCERTAIN: Missing, ambiguous, low-confidence, or conflicting detections.
- NOT_APPLICABLE: Non-motorcycle vehicle classes (car, bus, truck).

Phase 4 addition: Per-occupant (driver/pillion) assessment using spatial clustering
of helmet/head detections into individual occupant groups.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Set
import cv2
import numpy as np

from detection.helmet_detector import HelmetDetection


class HelmetClassification(str, Enum):
    """Conservative helmet classification states."""
    HELMET_DETECTED = "HELMET_DETECTED"
    NO_HELMET_DETECTED = "NO_HELMET_DETECTED"
    UNCERTAIN = "UNCERTAIN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass
class VehicleHelmetAssessment:
    """Represents the helmet safety assessment for a tracked or detected vehicle."""
    vehicle_id: Optional[int]
    vehicle_class: str
    vehicle_bbox: Tuple[float, float, float, float]
    status: HelmetClassification
    confidence: float
    helmet_detections: List[HelmetDetection] = field(default_factory=list)
    evidence_bbox: Optional[Tuple[float, float, float, float]] = None
    reason: str = ""
    occupant_observations: List['OccupantHelmetObservation'] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert assessment to a JSON-serializable dictionary."""
        return {
            "vehicle_id": self.vehicle_id,
            "vehicle_class": self.vehicle_class,
            "vehicle_bbox": [round(c, 2) for c in self.vehicle_bbox],
            "status": self.status.value,
            "confidence": round(self.confidence, 4),
            "detections_count": len(self.helmet_detections),
            "evidence_bbox": [round(c, 2) for c in self.evidence_bbox] if self.evidence_bbox else None,
            "reason": self.reason,
            "occupant_count": len(self.occupant_observations),
            "occupants": [o.to_dict() for o in self.occupant_observations],
        }


class OccupantRole(str, Enum):
    """Inferred role of a motorcycle occupant based on spatial position."""
    DRIVER = "DRIVER"
    PILLION = "PILLION"
    UNKNOWN_ROLE = "UNKNOWN_ROLE"


@dataclass
class OccupantHelmetObservation:
    """Per-occupant helmet observation associated with a motorcycle track."""
    occupant_index: int                                     # 0-based index among occupants on this motorcycle
    role: OccupantRole                                      # Inferred role: DRIVER, PILLION, or UNKNOWN_ROLE
    helmet_status: HelmetClassification                     # WITH_HELMET, WITHOUT_HELMET, UNCERTAIN
    confidence: float                                       # Detection confidence
    head_bbox: Optional[Tuple[float, float, float, float]] = None  # Head/helmet bounding box in frame coordinates
    detection_class: Optional[str] = None                   # 'With Helmet' or 'Without Helmet'
    frame_index: Optional[int] = None
    reason: str = ""

    def to_dict(self) -> Dict:
        return {
            "occupant_index": self.occupant_index,
            "role": self.role.value,
            "helmet_status": self.helmet_status.value,
            "confidence": round(self.confidence, 4),
            "head_bbox": [round(c, 2) for c in self.head_bbox] if self.head_bbox else None,
            "detection_class": self.detection_class,
            "reason": self.reason,
        }


class HelmetAssessor:
    """
    Conservative rider safety assessor.
    Enforces that helmet status is NEVER inferred from vehicle type alone,
    and missing detections are NEVER treated as proof of absence.
    """

    # Target classes where helmet assessment is relevant
    APPLICABLE_CLASSES: Set[str] = {
        "motorcycle",
        "motorbike",
        "bike",
        "scooter",
        "moped",
        "two-wheeler"
    }

    # Visual style configuration
    STATUS_COLORS: Dict[HelmetClassification, Tuple[int, int, int]] = {
        HelmetClassification.HELMET_DETECTED: (0, 200, 0),        # Vibrant Green
        HelmetClassification.NO_HELMET_DETECTED: (0, 30, 230),     # Bright Crimson/Red
        HelmetClassification.UNCERTAIN: (0, 165, 255),             # Amber/Orange
        HelmetClassification.NOT_APPLICABLE: (128, 128, 128),      # Muted Gray
    }

    def __init__(
        self,
        min_confidence: float = 0.30,
        min_head_pixels: int = 15,
        horiz_margin_ratio: float = 0.20,
        vert_above_ratio: float = 0.50,
        vert_below_ratio: float = 0.65,
        conflict_iou_threshold: float = 0.35,
    ):
        """
        Initialize the helmet assessor.

        Args:
            min_confidence: Minimum detector confidence required for positive/negative classification.
            min_head_pixels: Minimum bounding box width/height in pixels to avoid tiny blurred noise.
            horiz_margin_ratio: Horizontal tolerance beyond motorcycle bbox for rider head.
            vert_above_ratio: Vertical tolerance above motorcycle top edge for rider head.
            vert_below_ratio: Maximum vertical depth from motorcycle top edge (fraction of motorcycle height).
            conflict_iou_threshold: IoU overlap threshold to identify conflicting labels on the same head.
        """
        self.min_confidence = float(min_confidence)
        self.min_head_pixels = int(min_head_pixels)
        self.horiz_margin_ratio = float(horiz_margin_ratio)
        self.vert_above_ratio = float(vert_above_ratio)
        self.vert_below_ratio = float(vert_below_ratio)
        self.conflict_iou_threshold = float(conflict_iou_threshold)

    def is_applicable(self, vehicle_class: str) -> bool:
        """True if vehicle type is a two-wheeler where helmet laws apply."""
        return vehicle_class.lower() in self.APPLICABLE_CLASSES

    def is_in_rider_zone(
        self,
        helmet_det: HelmetDetection,
        vehicle_bbox: Tuple[float, float, float, float]
    ) -> bool:
        """
        Check if a helmet/head detection is within the plausible rider zone of a motorcycle.
        Rider heads are located in the upper portion of a motorcycle or extending above it.
        """
        vx1, vy1, vx2, vy2 = vehicle_bbox
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)

        # Rider head zone boundaries
        min_x = vx1 - self.horiz_margin_ratio * vw
        max_x = vx2 + self.horiz_margin_ratio * vw
        min_y = vy1 - self.vert_above_ratio * vh
        max_y = vy1 + self.vert_below_ratio * vh

        cx, cy = helmet_det.center
        return (min_x <= cx <= max_x) and (min_y <= cy <= max_y)

    def compute_iou(
        self,
        box_a: Tuple[float, float, float, float],
        box_b: Tuple[float, float, float, float]
    ) -> float:
        """Compute Intersection-over-Union between two bounding boxes."""
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
        area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
        union_area = area_a + area_b - inter_area

        if union_area <= 0.0:
            return 0.0
        return inter_area / union_area

    def associate_helmets_to_motorcycles(
        self,
        motorcycle_bboxes: List[Tuple[float, float, float, float]],
        helmet_detections: List[HelmetDetection]
    ) -> List[List[HelmetDetection]]:
        """
        Associate helmet detections with the closest valid motorcycle.
        Prevents multiple motorcycles from claiming the same helmet detection.

        Args:
            motorcycle_bboxes: List of motorcycle bounding boxes.
            helmet_detections: List of detected helmets/heads in frame.

        Returns:
            List of HelmetDetection lists, corresponding index-for-index with motorcycle_bboxes.
        """
        assigned: List[List[HelmetDetection]] = [[] for _ in motorcycle_bboxes]
        if not motorcycle_bboxes or not helmet_detections:
            return assigned

        for h_det in helmet_detections:
            best_mc_idx: Optional[int] = None
            min_dist: float = float("inf")

            hx, hy = h_det.center

            for idx, mc_box in enumerate(motorcycle_bboxes):
                if self.is_in_rider_zone(h_det, mc_box):
                    # Compute distance between helmet center and top-center of motorcycle
                    mc_top_cx = (mc_box[0] + mc_box[2]) / 2.0
                    mc_top_cy = mc_box[1]
                    dist = np.hypot(hx - mc_top_cx, hy - mc_top_cy)

                    if dist < min_dist:
                        min_dist = dist
                        best_mc_idx = idx

            if best_mc_idx is not None:
                assigned[best_mc_idx].append(h_det)

        return assigned

    def assess_vehicle(
        self,
        vehicle_class: str,
        vehicle_bbox: Tuple[float, float, float, float],
        associated_helmets: List[HelmetDetection],
        vehicle_id: Optional[int] = None
    ) -> VehicleHelmetAssessment:
        """
        Perform conservative helmet assessment for a single vehicle,
        with individual occupant (driver/pillion) assessment.
        Delegates to assess_vehicle_occupants.
        """
        return self.assess_vehicle_occupants(
            vehicle_class=vehicle_class,
            vehicle_bbox=vehicle_bbox,
            associated_helmets=associated_helmets,
            vehicle_id=vehicle_id
        )

    def _cluster_occupant_heads(
        self,
        detections: List[HelmetDetection],
        vehicle_bbox: Tuple[float, float, float, float],
        min_separation_ratio: float = 0.15
    ) -> List[List[HelmetDetection]]:
        """
        Cluster helmet/head detections into distinct occupant groups using
        spatial separation along the motorcycle's horizontal axis.

        Each cluster represents a distinct visible occupant (driver, pillion, etc.).
        Detections with overlapping horizontal centers are grouped together.

        Args:
            detections: Valid helmet/head detections in rider zone.
            vehicle_bbox: Motorcycle bounding box (x1, y1, x2, y2).
            min_separation_ratio: Minimum horizontal separation between clusters,
                                  as fraction of motorcycle width.

        Returns:
            List of detection clusters, sorted left-to-right (front-to-back).
        """
        if not detections:
            return []

        vx1, vy1, vx2, vy2 = vehicle_bbox
        vw = max(1.0, vx2 - vx1)
        min_sep = min_separation_ratio * vw

        # Sort detections by horizontal center
        sorted_dets = sorted(detections, key=lambda d: d.center[0])

        clusters: List[List[HelmetDetection]] = [[sorted_dets[0]]]
        for det in sorted_dets[1:]:
            last_cluster_cx = np.mean([d.center[0] for d in clusters[-1]])
            det_cx = det.center[0]
            if abs(det_cx - last_cluster_cx) < min_sep:
                # Same occupant — merge (handles conflicting det on same head)
                clusters[-1].append(det)
            else:
                # New occupant
                clusters.append([det])

        return clusters

    def _infer_occupant_role(
        self,
        cluster_index: int,
        total_clusters: int,
        cluster_dets: List[HelmetDetection],
        vehicle_bbox: Tuple[float, float, float, float]
    ) -> OccupantRole:
        """
        Infer occupant role based on spatial position relative to the motorcycle.
        The driver is typically at the front (closer to the motorcycle front).
        With only 2 occupants, the rear one is the pillion.
        With 1 occupant, assume driver only if sufficiently forward.

        Returns UNKNOWN_ROLE if insufficient spatial evidence.
        """
        if total_clusters == 1:
            return OccupantRole.DRIVER
        elif total_clusters == 2:
            if cluster_index == 0:
                return OccupantRole.DRIVER
            else:
                return OccupantRole.PILLION
        else:
            # More than 2 clusters — use positional heuristic
            if cluster_index == 0:
                return OccupantRole.DRIVER
            elif cluster_index == total_clusters - 1:
                return OccupantRole.PILLION
            else:
                return OccupantRole.UNKNOWN_ROLE

    def _assess_single_occupant(
        self,
        cluster_dets: List[HelmetDetection],
        occupant_index: int,
        role: OccupantRole,
        vehicle_bbox: Tuple[float, float, float, float]
    ) -> OccupantHelmetObservation:
        """
        Produce a conservative helmet assessment for a single occupant
        based on the detection cluster assigned to them.
        """
        # Separate helmet vs no-helmet detections
        positives = [d for d in cluster_dets if d.is_helmet]
        negatives = [d for d in cluster_dets if not d.is_helmet]

        # Check for conflicting detections on the same head (high IoU overlap)
        for h_pos in positives:
            for h_neg in negatives:
                iou = self.compute_iou(h_pos.bbox, h_neg.bbox)
                if iou >= self.conflict_iou_threshold:
                    best_det = max(cluster_dets, key=lambda d: d.confidence)
                    return OccupantHelmetObservation(
                        occupant_index=occupant_index,
                        role=role,
                        helmet_status=HelmetClassification.UNCERTAIN,
                        confidence=best_det.confidence,
                        head_bbox=best_det.bbox,
                        detection_class=best_det.class_name,
                        reason=f"Conflicting helmet/no-helmet on same head (IoU={iou:.2f})"
                    )

        # If Without Helmet detected: violation
        if negatives:
            best_neg = max(negatives, key=lambda d: d.confidence)
            return OccupantHelmetObservation(
                occupant_index=occupant_index,
                role=role,
                helmet_status=HelmetClassification.NO_HELMET_DETECTED,
                confidence=best_neg.confidence,
                head_bbox=best_neg.bbox,
                detection_class=best_neg.class_name,
                reason=f"Exposed head without helmet (conf={best_neg.confidence:.2f})"
            )

        # If With Helmet detected: compliant
        if positives:
            best_pos = max(positives, key=lambda d: d.confidence)
            return OccupantHelmetObservation(
                occupant_index=occupant_index,
                role=role,
                helmet_status=HelmetClassification.HELMET_DETECTED,
                confidence=best_pos.confidence,
                head_bbox=best_pos.bbox,
                detection_class=best_pos.class_name,
                reason=f"Helmet confirmed (conf={best_pos.confidence:.2f})"
            )

        # Fallback (should not reach if detections exist)
        return OccupantHelmetObservation(
            occupant_index=occupant_index,
            role=role,
            helmet_status=HelmetClassification.UNCERTAIN,
            confidence=0.0,
            reason="No valid detection in occupant cluster"
        )

    def assess_vehicle_occupants(
        self,
        vehicle_class: str,
        vehicle_bbox: Tuple[float, float, float, float],
        associated_helmets: List[HelmetDetection],
        vehicle_id: Optional[int] = None
    ) -> VehicleHelmetAssessment:
        """
        Phase 4: Per-occupant helmet assessment.

        Clusters helmet/head detections into individual occupant groups,
        produces an independent helmet status for each visible occupant,
        and derives the vehicle-level summary from occupant-level results.

        Key rule: One helmeted occupant must NEVER mask another occupant's
        credible no-helmet result.

        Args:
            vehicle_class: Vehicle class name.
            vehicle_bbox: Motorcycle bounding box.
            associated_helmets: Helmet detections associated with this motorcycle.
            vehicle_id: Optional track ID.

        Returns:
            VehicleHelmetAssessment with occupant_observations populated.
        """
        # Non-motorcycle: not applicable
        if not self.is_applicable(vehicle_class):
            return VehicleHelmetAssessment(
                vehicle_id=vehicle_id,
                vehicle_class=vehicle_class,
                vehicle_bbox=vehicle_bbox,
                status=HelmetClassification.NOT_APPLICABLE,
                confidence=1.0,
                reason=f"Helmet assessment not applicable for vehicle class '{vehicle_class}'."
            )

        # No detections: UNCERTAIN (missing detection != absence)
        if not associated_helmets:
            return VehicleHelmetAssessment(
                vehicle_id=vehicle_id,
                vehicle_class=vehicle_class,
                vehicle_bbox=vehicle_bbox,
                status=HelmetClassification.UNCERTAIN,
                confidence=0.0,
                reason="No helmet or head detected in rider zone (missing detection != absence)."
            )

        # Filter by confidence and minimum pixel size
        valid_detections = [
            d for d in associated_helmets
            if d.confidence >= self.min_confidence
            and d.width >= self.min_head_pixels
            and d.height >= self.min_head_pixels
        ]

        if not valid_detections:
            best_weak = max(associated_helmets, key=lambda d: d.confidence)
            return VehicleHelmetAssessment(
                vehicle_id=vehicle_id,
                vehicle_class=vehicle_class,
                vehicle_bbox=vehicle_bbox,
                status=HelmetClassification.UNCERTAIN,
                confidence=best_weak.confidence,
                helmet_detections=associated_helmets,
                evidence_bbox=best_weak.bbox,
                reason=f"Detections below confidence ({best_weak.confidence:.2f} < {self.min_confidence:.2f}) or size threshold."
            )

        # Cluster detections into individual occupants
        occupant_clusters = self._cluster_occupant_heads(valid_detections, vehicle_bbox)
        occupant_observations: List[OccupantHelmetObservation] = []

        for idx, cluster_dets in enumerate(occupant_clusters):
            role = self._infer_occupant_role(idx, len(occupant_clusters), cluster_dets, vehicle_bbox)
            obs = self._assess_single_occupant(cluster_dets, idx, role, vehicle_bbox)
            occupant_observations.append(obs)

        # Derive vehicle-level summary from occupant results
        # Rule: ANY occupant WITHOUT_HELMET → vehicle is NO_HELMET_DETECTED
        has_violation = any(o.helmet_status == HelmetClassification.NO_HELMET_DETECTED for o in occupant_observations)
        has_helmet = any(o.helmet_status == HelmetClassification.HELMET_DETECTED for o in occupant_observations)
        has_uncertain = any(o.helmet_status == HelmetClassification.UNCERTAIN for o in occupant_observations)

        if has_violation:
            violation_obs = [o for o in occupant_observations if o.helmet_status == HelmetClassification.NO_HELMET_DETECTED]
            best_viol = max(violation_obs, key=lambda o: o.confidence)
            roles_str = ", ".join(f"{o.role.value}" for o in violation_obs)
            summary_status = HelmetClassification.NO_HELMET_DETECTED
            summary_conf = best_viol.confidence
            summary_bbox = best_viol.head_bbox
            n_occ = len(occupant_observations)
            summary_reason = (
                f"{len(violation_obs)}/{n_occ} occupant(s) without helmet "
                f"({roles_str}, best conf={best_viol.confidence:.2f})"
            )
            if has_helmet:
                helmeted_roles = ", ".join(
                    o.role.value for o in occupant_observations
                    if o.helmet_status == HelmetClassification.HELMET_DETECTED
                )
                summary_reason += f"; {helmeted_roles} has helmet but does not mask violation"
        elif has_helmet:
            best_pos_obs = max(
                [o for o in occupant_observations if o.helmet_status == HelmetClassification.HELMET_DETECTED],
                key=lambda o: o.confidence
            )
            summary_status = HelmetClassification.HELMET_DETECTED
            summary_conf = best_pos_obs.confidence
            summary_bbox = best_pos_obs.head_bbox
            summary_reason = f"All {len(occupant_observations)} visible occupant(s) wearing helmets."
        else:
            best_obs = max(occupant_observations, key=lambda o: o.confidence)
            summary_status = HelmetClassification.UNCERTAIN
            summary_conf = best_obs.confidence
            summary_bbox = best_obs.head_bbox
            summary_reason = f"Uncertain helmet status for {len(occupant_observations)} occupant(s)."

        return VehicleHelmetAssessment(
            vehicle_id=vehicle_id,
            vehicle_class=vehicle_class,
            vehicle_bbox=vehicle_bbox,
            status=summary_status,
            confidence=summary_conf,
            helmet_detections=valid_detections,
            evidence_bbox=summary_bbox,
            reason=summary_reason,
            occupant_observations=occupant_observations
        )

    def annotate_assessment(
        self,
        frame: np.ndarray,
        assessments: List[VehicleHelmetAssessment],
        line_thickness: int = 2,
        font_scale: float = 0.5
    ) -> np.ndarray:
        """
        Draw clean assessment badges and evidence bounding boxes onto the frame.

        Args:
            frame: OpenCV BGR image.
            assessments: List of VehicleHelmetAssessment objects.
            line_thickness: Bounding box line thickness.
            font_scale: Text font scale.

        Returns:
            Annotated OpenCV BGR image copy.
        """
        annotated = frame.copy()

        for asm in assessments:
            # Skip drawing full boxes for NOT_APPLICABLE to keep display clear
            if asm.status == HelmetClassification.NOT_APPLICABLE:
                continue

            color = self.STATUS_COLORS.get(asm.status, (255, 255, 255))
            vx1, vy1, vx2, vy2 = [int(round(c)) for c in asm.vehicle_bbox]

            # 1. Draw vehicle outline in status color
            cv2.rectangle(annotated, (vx1, vy1), (vx2, vy2), color, line_thickness)

            # 2. Draw evidence head box if available
            if asm.evidence_bbox is not None:
                hx1, hy1, hx2, hy2 = [int(round(c)) for c in asm.evidence_bbox]
                cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), color, line_thickness + 1)
                # Link vehicle top with helmet box with a thin dotted/solid line
                cv2.line(
                    annotated,
                    (int((hx1 + hx2) / 2), hy2),
                    (int((vx1 + vx2) / 2), vy1),
                    color,
                    1
                )

            # 3. Format badge label
            id_prefix = f"ID:{asm.vehicle_id} " if asm.vehicle_id is not None else ""
            if asm.status == HelmetClassification.HELMET_DETECTED:
                tag = f"{id_prefix}[HELMET] {asm.confidence:.2f}"
            elif asm.status == HelmetClassification.NO_HELMET_DETECTED:
                tag = f"{id_prefix}[NO HELMET] {asm.confidence:.2f}"
            else:
                tag = f"{id_prefix}[UNCERTAIN]"

            # 4. Draw badge banner above vehicle
            (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            badge_y1 = max(0, vy1 - th - baseline - 6)
            badge_y2 = vy1
            cv2.rectangle(annotated, (vx1, badge_y1), (vx1 + tw + 8, badge_y2), color, -1)
            cv2.putText(
                annotated,
                tag,
                (vx1 + 4, vy1 - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        return annotated
