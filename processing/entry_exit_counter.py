"""
entry_exit_counter.py - Configurable Virtual Line Vehicle Entry/Exit Counter
Calculates signed spatial transitions across a user-defined virtual boundary,
prevents duplicate counts via hysteresis and per-track state machines,
and records structured crossing events.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union
import cv2
import math
import numpy as np

from tracking.vehicle_tracker import TrackedVehicle


@dataclass
class CrossingEvent:
    """Represents a validated vehicle line crossing event."""
    timestamp: str                          # ISO 8601 or formatted video time
    video_time_sec: float                   # Video timestamp in seconds
    frame_index: int                        # Video frame index where crossing occurred
    tracking_id: int                        # ByteTrack persistent ID
    vehicle_class: str                      # Vehicle class label ('car', 'bus', etc.)
    direction: str                          # 'ENTRY' or 'EXIT'
    confidence: float                       # Detection confidence
    bbox: Tuple[float, float, float, float] # Bounding box [x1, y1, x2, y2]
    camera_id: str                          # Source camera identifier

    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "video_time_sec": round(self.video_time_sec, 2),
            "frame_index": self.frame_index,
            "tracking_id": self.tracking_id,
            "vehicle_class": self.vehicle_class,
            "direction": self.direction,
            "confidence": round(self.confidence, 4),
            "bbox": [round(c, 1) for c in self.bbox],
            "camera_id": self.camera_id
        }

    def to_csv_row(self) -> List[str]:
        return [
            self.timestamp,
            f"{self.video_time_sec:.2f}",
            str(self.frame_index),
            str(self.tracking_id),
            self.vehicle_class,
            self.direction,
            f"{self.confidence:.4f}",
            f"{self.bbox[0]:.1f}",
            f"{self.bbox[1]:.1f}",
            f"{self.bbox[2]:.1f}",
            f"{self.bbox[3]:.1f}",
            self.camera_id
        ]


@dataclass
class VirtualLine:
    """
    Virtual boundary line defined by two endpoints.
    Coordinates can be normalized [0.0, 1.0] or absolute pixels.
    """
    x1: float
    y1: float
    x2: float
    y2: float
    normalized: bool = True

    def __post_init__(self):
        # Validate coordinates
        if self.normalized:
            if not (0.0 <= self.x1 <= 1.0 and 0.0 <= self.y1 <= 1.0 and
                    0.0 <= self.x2 <= 1.0 and 0.0 <= self.y2 <= 1.0):
                raise ValueError(
                    f"Normalized line coordinates must be in [0.0, 1.0], got "
                    f"({self.x1}, {self.y1}) to ({self.x2}, {self.y2})"
                )
        if math.isclose(self.x1, self.x2, abs_tol=1e-5) and math.isclose(self.y1, self.y2, abs_tol=1e-5):
            raise ValueError(f"Line endpoints cannot be identical: ({self.x1}, {self.y1})")

    def to_absolute(self, width: int, height: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Returns absolute pixel coordinates ((x1, y1), (x2, y2)) for given frame dimensions."""
        if self.normalized:
            return (
                (self.x1 * width, self.y1 * height),
                (self.x2 * width, self.y2 * height)
            )
        return ((self.x1, self.y1), (self.x2, self.y2))


@dataclass
class _TrackHistory:
    """Maintains state history and crossing status for an active track."""
    track_id: int
    vehicle_class: str
    last_position: Tuple[float, float]
    last_signed_dist: float
    last_side: int  # +1 (Side A), -1 (Side B), 0 (Neutral zone)
    established_side: int  # The side where the track solidly originated
    has_crossed: bool = False
    last_crossing_dir: Optional[str] = None
    last_crossing_frame: Optional[int] = None
    crossing_history: List[str] = field(default_factory=list)
    destination_cleared: bool = False  # Track moved deeply into destination side


class EntryExitCounter:
    """
    Stateful Entry/Exit vehicle counter using a virtual boundary line.
    Calculates signed perpendicular distance, applies hysteresis to prevent jitter,
    and supports directional classification (ENTRY vs EXIT).
    """

    SUPPORTED_REF_POINTS = ("bottom_center", "center", "top_center")

    # Standard motor vehicle classes (COCO vehicle categories)
    DEFAULT_MOTOR_CLASSES = ("car", "motorcycle", "bus", "truck")

    def __init__(
        self,
        line: Union[VirtualLine, Tuple[float, float, float, float], List[float]],
        entry_direction: str = "A_to_B",
        hysteresis_px: float = 10.0,
        ref_point: str = "bottom_center",
        allow_reentry: bool = True,
        lateral_margin: float = 0.20,
        camera_id: str = "cam_main",
        allowed_classes: Optional[Union[List[str], Tuple[str, ...], Set[str]]] = None
    ):
        """
        Initialize the EntryExitCounter.

        Args:
            line: VirtualLine instance or (x1, y1, x2, y2) normalized tuple/list.
            entry_direction: 'A_to_B' (Side A -> Side B is ENTRY), 'B_to_A' (Side B -> Side A is ENTRY),
                             or directional aliases ('top_to_bottom', 'bottom_to_top', 'gate_to_campus', 'campus_to_gate').
            hysteresis_px: Minimum pixel distance beyond the line to confirm side transition and reject noise.
            ref_point: Reference point on bbox ('bottom_center', 'center', 'top_center').
            allow_reentry: If True, tracks that established presence on the destination side
                           can later cross back and trigger an opposing event.
            lateral_margin: Fraction of line length to allow as lateral tolerance beyond endpoints.
            camera_id: Camera / stream identifier string.
            allowed_classes: Set or list of vehicle class labels to count (default: car, motorcycle, bus, truck).
                             Non-motor detections (pedestrians, bicycles) are ignored.
        """
        if isinstance(line, VirtualLine):
            self.line = line
        elif isinstance(line, (tuple, list)) and len(line) == 4:
            # Detect whether input is normalized or absolute
            is_norm = all(0.0 <= float(c) <= 1.0 for c in line)
            self.line = VirtualLine(float(line[0]), float(line[1]), float(line[2]), float(line[3]), normalized=is_norm)
        else:
            raise ValueError(f"Invalid line configuration: {line}. Expected 4 coordinates (x1, y1, x2, y2).")

        if ref_point not in self.SUPPORTED_REF_POINTS:
            raise ValueError(f"Unsupported ref_point '{ref_point}'. Must be one of {self.SUPPORTED_REF_POINTS}")
        self.ref_point = ref_point

        self.hysteresis_px = max(1.0, float(hysteresis_px))
        self.allow_reentry = bool(allow_reentry)
        self.lateral_margin = max(0.0, float(lateral_margin))
        self.camera_id = camera_id

        # Anti-oscillation: clearance distance required before a return crossing can be established
        self.reentry_clearance_px = max(25.0, 2.5 * self.hysteresis_px)

        # Vehicle class filtering: only tracked motor vehicles count
        classes_raw = allowed_classes if allowed_classes is not None else self.DEFAULT_MOTOR_CLASSES
        self.allowed_classes = {c.strip().lower() for c in classes_raw}

        # Normalize entry direction
        self.entry_direction = self._resolve_entry_direction(entry_direction)

        # Counting state
        self.total_entries: int = 0
        self.total_exits: int = 0
        self.all_events: List[CrossingEvent] = []

        # Per-track state machine
        self._tracks: Dict[int, _TrackHistory] = {}

    def _resolve_entry_direction(self, direction_str: str) -> str:
        """Normalizes user-supplied direction keyword to 'A_to_B' or 'B_to_A'."""
        d = direction_str.strip().lower()
        if d in ("a_to_b", "a2b", "pos_to_neg", "+to-"):
            return "A_to_B"
        if d in ("b_to_a", "b2a", "neg_to_pos", "-to+"):
            return "B_to_A"

        # Directional heuristics based on line orientation
        dx = self.line.x2 - self.line.x1
        dy = self.line.y2 - self.line.y1

        # Near-horizontal line (dx dominates)
        if abs(dx) >= abs(dy):
            # If line runs Left to Right (dx > 0): Side A is Bottom (y > line_y), Side B is Top (y < line_y)
            # Gate is at top (Side B), Campus interior is at bottom (Side A)
            if d in ("top_to_bottom", "inbound", "down", "downward", "gate_to_campus", "entry_inbound"):
                return "B_to_A" if dx > 0 else "A_to_B"
            elif d in ("bottom_to_top", "outbound", "up", "upward", "campus_to_gate", "exit_outbound"):
                return "A_to_B" if dx > 0 else "B_to_A"

        # Near-vertical line (dy dominates)
        if abs(dy) > abs(dx):
            # If line runs Top to Bottom (dy > 0): Side A is Left (cross > 0), Side B is Right (cross < 0)
            if d in ("left_to_right", "inbound", "right"):
                return "A_to_B" if dy > 0 else "B_to_A"
            elif d in ("right_to_left", "outbound", "left"):
                return "B_to_A" if dy > 0 else "A_to_B"

        # Default fallback
        print(f"[WARN] Unknown entry_direction '{direction_str}'. Defaulting to 'A_to_B'.")
        return "A_to_B"

    def reset(self) -> None:
        """Resets all cumulative counters, events, and track state histories."""
        self.total_entries = 0
        self.total_exits = 0
        self.all_events.clear()
        self._tracks.clear()

    def reset_active_trajectories(self) -> None:
        """
        Clears active per-track trajectories and side-state histories without resetting
        cumulative total_entries, total_exits, or all_events.
        Essential after camera disconnections to prevent phantom line-crossing calculations.
        """
        self._tracks.clear()

    def get_reference_point(self, bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
        """Calculates reference coordinate (px, py) from a bounding box."""
        x1, y1, x2, y2 = bbox
        if self.ref_point == "bottom_center":
            return ((x1 + x2) / 2.0, y2)
        elif self.ref_point == "center":
            return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        elif self.ref_point == "top_center":
            return ((x1 + x2) / 2.0, y1)
        return ((x1 + x2) / 2.0, y2)

    def calculate_signed_distance_and_proj(
        self,
        pt: Tuple[float, float],
        abs_p1: Tuple[float, float],
        abs_p2: Tuple[float, float]
    ) -> Tuple[float, float]:
        """
        Calculates perpendicular signed distance and projection factor t along line segment.

        Returns:
            (signed_distance_px, t_projection)
            signed_dist > 0 -> Side A, signed_dist < 0 -> Side B
            t in [0.0, 1.0] -> projection lies within segment p1-p2
        """
        x, y = pt
        x1, y1 = abs_p1
        x2, y2 = abs_p2

        dx = x2 - x1
        dy = y2 - y1
        line_len = math.hypot(dx, dy)
        if line_len < 1e-6:
            return 0.0, 0.0

        # Cross product for signed perpendicular distance
        cross = dx * (y - y1) - dy * (x - x1)
        signed_dist = cross / line_len

        # Projection factor t of pt onto line p1-p2
        dot = (x - x1) * dx + (y - y1) * dy
        t_proj = dot / (line_len * line_len)

        return signed_dist, t_proj

    def _determine_side(self, signed_dist: float) -> int:
        """Determines side (+1: Side A, -1: Side B, 0: Neutral hysteresis band)."""
        if signed_dist > self.hysteresis_px:
            return 1
        elif signed_dist < -self.hysteresis_px:
            return -1
        return 0

    def update(
        self,
        tracked_vehicles: List[TrackedVehicle],
        frame_idx: int,
        frame_width: int,
        frame_height: int,
        video_time_sec: float = 0.0,
        timestamp: Optional[str] = None
    ) -> List[CrossingEvent]:
        """
        Processes a list of tracked vehicles for the current frame, checks virtual line transitions,
        and generates confirmed CrossingEvents.

        Args:
            tracked_vehicles: Active TrackedVehicle instances from VehicleTracker.
            frame_idx: Current frame number.
            frame_width: Video frame width in pixels.
            frame_height: Video frame height in pixels.
            video_time_sec: Current video timestamp in seconds.
            timestamp: Formatted timestamp string (defaults to ISO 8601).

        Returns:
            List of confirmed CrossingEvent instances that occurred on this frame.
        """
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        abs_p1, abs_p2 = self.line.to_absolute(frame_width, frame_height)
        new_events: List[CrossingEvent] = []

        active_ids = set()

        for veh in tracked_vehicles:
            tid = veh.track_id
            if tid is None:
                continue  # Skip unconfirmed detections lacking persistent track ID

            # Enforce motor-vehicle filtering: reject pedestrians, bicycles, and non-motor classes
            cls_name = getattr(veh, "class_name", "")
            if cls_name:
                if cls_name.strip().lower() not in self.allowed_classes:
                    continue
            else:
                cls_id = getattr(veh, "class_id", None)
                if cls_id is not None and cls_id not in (2, 3, 5, 7):
                    continue

            active_ids.add(tid)
            ref_pt = self.get_reference_point(veh.bbox)
            signed_dist, t_proj = self.calculate_signed_distance_and_proj(ref_pt, abs_p1, abs_p2)
            current_side = self._determine_side(signed_dist)

            # Check lateral bounds: allow crossing only within line segment (plus configurable margin)
            within_lateral = (-self.lateral_margin <= t_proj <= (1.0 + self.lateral_margin))

            # Initialize track if seeing for the first time
            if tid not in self._tracks:
                self._tracks[tid] = _TrackHistory(
                    track_id=tid,
                    vehicle_class=cls_name or str(getattr(veh, "class_id", "vehicle")),
                    last_position=ref_pt,
                    last_signed_dist=signed_dist,
                    last_side=current_side,
                    established_side=current_side,
                    destination_cleared=False
                )
                continue

            track_hist = self._tracks[tid]

            # If track had an unestablished side (started in neutral band), establish it once it clears hysteresis
            if track_hist.established_side == 0 and current_side != 0:
                track_hist.established_side = current_side
                track_hist.last_side = current_side
                track_hist.last_signed_dist = signed_dist
                track_hist.last_position = ref_pt
                continue

            # Update destination clearance for crossed tracks that travel deeply into destination side
            if track_hist.has_crossed and current_side == track_hist.established_side:
                if abs(signed_dist) >= self.reentry_clearance_px:
                    track_hist.destination_cleared = True

            # Check for legitimate crossing
            # Condition: started solidly in established_side, and now solidly in opposite side, within lateral bounds
            if current_side != 0 and track_hist.established_side != 0 and current_side != track_hist.established_side:
                if within_lateral:
                    # Direction transition: established_side -> current_side
                    # If established_side == +1 and current_side == -1: A -> B
                    # If established_side == -1 and current_side == +1: B -> A
                    transition = "A_to_B" if (track_hist.established_side == 1 and current_side == -1) else "B_to_A"

                    # Classify ENTRY vs EXIT based on configured entry_direction
                    if transition == self.entry_direction:
                        direction_label = "ENTRY"
                    else:
                        direction_label = "EXIT"

                    # Check policy: Can this track cross?
                    should_count = False
                    if not track_hist.has_crossed:
                        should_count = True
                    elif self.allow_reentry and track_hist.has_crossed:
                        # Allow legitimate return crossing only if moving opposite to last crossing
                        # AND track has traveled deeply into the destination side (anti-oscillation)
                        if track_hist.destination_cleared and track_hist.last_crossing_dir != direction_label:
                            should_count = True

                    if should_count:
                        # Update cumulative counts
                        if direction_label == "ENTRY":
                            self.total_entries += 1
                        else:
                            self.total_exits += 1

                        event = CrossingEvent(
                            timestamp=timestamp,
                            video_time_sec=video_time_sec,
                            frame_index=frame_idx,
                            tracking_id=tid,
                            vehicle_class=cls_name or track_hist.vehicle_class,
                            direction=direction_label,
                            confidence=veh.confidence,
                            bbox=veh.bbox,
                            camera_id=self.camera_id
                        )

                        new_events.append(event)
                        self.all_events.append(event)

                        # Update track crossing state
                        track_hist.has_crossed = True
                        track_hist.last_crossing_dir = direction_label
                        track_hist.last_crossing_frame = frame_idx
                        track_hist.crossing_history.append(direction_label)

                        # Flip established side to new side
                        track_hist.established_side = current_side
                        # Mark destination cleared immediately only if the crossing displacement cleared the buffer
                        track_hist.destination_cleared = (abs(signed_dist) >= self.reentry_clearance_px)

            # Update position tracking
            if current_side != 0:
                track_hist.last_side = current_side
            track_hist.last_signed_dist = signed_dist
            track_hist.last_position = ref_pt

        return new_events

    def draw_overlay(
        self,
        frame: np.ndarray,
        tracked_vehicles: List[TrackedVehicle],
        recent_events: Optional[List[CrossingEvent]] = None,
        line_color: Tuple[int, int, int] = (0, 255, 255),
        line_thickness: int = 3,
        show_hud: bool = True
    ) -> np.ndarray:
        """
        Renders the virtual counting line, endpoint badges, directional entry arrows,
        and telemetry HUD on a copy of the video frame.

        Args:
            frame: OpenCV BGR image array.
            tracked_vehicles: Current frame TrackedVehicle list.
            recent_events: Optional list of recent CrossingEvents to visually highlight.
            line_color: BGR line color (default bright yellow).
            line_thickness: Virtual line thickness in pixels.
            show_hud: Whether to render top telemetry count banner.

        Returns:
            Annotated OpenCV BGR image array.
        """
        annotated = frame.copy()
        h, w, _ = frame.shape
        (ax, ay), (bx, by) = self.line.to_absolute(w, h)
        p1 = (int(round(ax)), int(round(ay)))
        p2 = (int(round(bx)), int(round(by)))

        # 1. Draw glowing virtual line
        # Shadow/glow
        cv2.line(annotated, p1, p2, (40, 40, 40), line_thickness + 4, cv2.LINE_AA)
        # Main line
        cv2.line(annotated, p1, p2, line_color, line_thickness, cv2.LINE_AA)

        # 2. Draw endpoint circles and labels
        cv2.circle(annotated, p1, 7, (0, 165, 255), -1, cv2.LINE_AA)
        cv2.circle(annotated, p2, 7, (0, 165, 255), -1, cv2.LINE_AA)
        cv2.putText(annotated, "A", (p1[0] - 18, p1[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(annotated, "B", (p2[0] + 8, p2[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)

        # 3. Draw Entry direction indicator arrow at midpoint of line
        mx = int((ax + bx) / 2.0)
        my = int((ay + by) / 2.0)
        dx = bx - ax
        dy = by - ay
        line_len = math.hypot(dx, dy)

        if line_len > 1e-4:
            # Perpendicular normal vector pointing from Side B to Side A (cross > 0 direction)
            # Normal: (-dy / L, dx / L)
            nx = -dy / line_len
            ny = dx / line_len

            # If entry_direction is 'A_to_B', arrow should point towards Side B (-normal)
            # If entry_direction is 'B_to_A', arrow should point towards Side A (+normal)
            arrow_factor = -1.0 if self.entry_direction == "A_to_B" else 1.0
            arrow_len = 35.0
            tip_x = int(mx + nx * arrow_len * arrow_factor)
            tip_y = int(my + ny * arrow_len * arrow_factor)

            cv2.arrowedLine(annotated, (mx, my), (tip_x, tip_y), (0, 255, 0), 2, tipLength=0.35)
            cv2.putText(
                annotated,
                f"ENTRY ({self.entry_direction})",
                (tip_x + 5, tip_y + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

        # 4. Highlight recently crossed vehicles
        recently_crossed_ids = {}
        if recent_events:
            for ev in recent_events:
                recently_crossed_ids[ev.tracking_id] = ev.direction

        for veh in tracked_vehicles:
            tid = veh.track_id
            if tid in recently_crossed_ids:
                direction = recently_crossed_ids[tid]
                color = (0, 255, 0) if direction == "ENTRY" else (0, 140, 255)
                x1, y1, x2, y2 = [int(round(c)) for c in veh.bbox]
                # Pulsing thick crossing box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 4)
                # Prominent crossing badge
                badge = f"*** {direction} CONFIRMED ***"
                cv2.putText(annotated, badge, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        # 5. Top Telemetry HUD Banner
        if show_hud:
            banner_h = 38
            cv2.rectangle(annotated, (0, 0), (w, banner_h), (25, 25, 25), -1)
            cv2.line(annotated, (0, banner_h), (w, banner_h), (60, 60, 60), 1)

            hud_text = (
                f"CampusSecurityAI | LINE COUNTER | "
                f"ENTRIES: {self.total_entries} | "
                f"EXITS: {self.total_exits} | "
                f"NET INSIDE: {self.total_entries - self.total_exits} | "
                f"ACTIVE: {len(tracked_vehicles)}"
            )
            cv2.putText(annotated, hud_text, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 220), 2, cv2.LINE_AA)

        return annotated
