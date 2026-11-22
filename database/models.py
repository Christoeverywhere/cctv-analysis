"""
models.py - Structured Data Models for CampusSecurityAI SQLite Storage
Phase 7: Defines event types, review states, and structured records.
"""

from dataclasses import dataclass, field
from enum import Enum
import json
from typing import Any, Dict, List, Optional, Tuple


class EventType(str, Enum):
    """Supported security event categories."""
    ENTRY_EXIT = "ENTRY_EXIT"
    PLATE_RECOGNITION = "PLATE_RECOGNITION"
    HELMET_ASSESSMENT = "HELMET_ASSESSMENT"


class ReviewStatus(str, Enum):
    """Human audit and review verification states."""
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    REJECTED = "REJECTED"


@dataclass
class SecurityEventRecord:
    """Represents a unified security event stored in SQLite."""
    event_id: str
    event_type: str
    timestamp: str                                    # UTC ISO 8601 (e.g. '2026-10-09T06:30:00Z')
    camera_id: str
    processing_run_id: str
    id: Optional[int] = None
    track_id: Optional[int] = None
    vehicle_class: Optional[str] = None
    direction: Optional[str] = None                   # 'ENTRY', 'EXIT', or None
    raw_ocr_text: Optional[str] = None
    normalized_plate: Optional[str] = None
    plate_confidence: Optional[float] = None
    ocr_confidence: Optional[float] = None
    is_valid_format: Optional[bool] = None
    state_code: Optional[str] = None
    state_name: Optional[str] = None
    helmet_status: Optional[str] = None
    helmet_confidence: Optional[float] = None
    occupant_count: Optional[int] = None
    driver_status: Optional[str] = None
    driver_confidence: Optional[float] = None
    pillion_status: Optional[str] = None
    pillion_confidence: Optional[float] = None
    occupants_json: Optional[str] = None
    frame_index: Optional[int] = None
    video_time_sec: Optional[float] = None
    bbox: Optional[Tuple[float, float, float, float]] = None
    evidence_path: Optional[str] = None
    needs_review: bool = False
    review_status: str = ReviewStatus.PENDING.value
    reviewer_notes: Optional[str] = None
    reviewed_at: Optional[str] = None
    reviewer_id: Optional[str] = None
    created_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to a JSON-serializable dictionary."""
        return {
            "id": self.id,
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "camera_id": self.camera_id,
            "processing_run_id": self.processing_run_id,
            "track_id": self.track_id,
            "vehicle_class": self.vehicle_class,
            "direction": self.direction,
            "raw_ocr_text": self.raw_ocr_text,
            "normalized_plate": self.normalized_plate,
            "plate_confidence": round(self.plate_confidence, 4) if self.plate_confidence is not None else None,
            "ocr_confidence": round(self.ocr_confidence, 4) if self.ocr_confidence is not None else None,
            "is_valid_format": self.is_valid_format,
            "state_code": self.state_code,
            "state_name": self.state_name,
            "helmet_status": self.helmet_status,
            "helmet_confidence": round(self.helmet_confidence, 4) if self.helmet_confidence is not None else None,
            "occupant_count": self.occupant_count,
            "driver_status": self.driver_status,
            "driver_confidence": round(self.driver_confidence, 4) if self.driver_confidence is not None else None,
            "pillion_status": self.pillion_status,
            "pillion_confidence": round(self.pillion_confidence, 4) if self.pillion_confidence is not None else None,
            "occupants_json": self.occupants_json,
            "frame_index": self.frame_index,
            "video_time_sec": round(self.video_time_sec, 2) if self.video_time_sec is not None else None,
            "bbox": [round(c, 1) for c in self.bbox] if self.bbox is not None else None,
            "evidence_path": self.evidence_path,
            "needs_review": self.needs_review,
            "review_status": self.review_status,
            "reviewer_notes": self.reviewer_notes,
            "reviewed_at": self.reviewed_at,
            "reviewer_id": self.reviewer_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_row(cls, row: Any) -> "SecurityEventRecord":
        """Reconstruct record from a sqlite3.Row instance."""
        bbox_val = None
        keys = row.keys() if hasattr(row, "keys") else []
        if "bbox_json" in keys and row["bbox_json"]:
            try:
                coords = json.loads(row["bbox_json"])
                if isinstance(coords, list) and len(coords) == 4:
                    bbox_val = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
            except Exception:
                bbox_val = None

        return cls(
            id=row["id"],
            event_id=row["event_id"],
            event_type=row["event_type"],
            timestamp=row["timestamp"],
            camera_id=row["camera_id"],
            processing_run_id=row["processing_run_id"],
            track_id=row["track_id"],
            vehicle_class=row["vehicle_class"],
            direction=row["direction"],
            raw_ocr_text=row["raw_ocr_text"],
            normalized_plate=row["normalized_plate"],
            plate_confidence=row["plate_confidence"],
            ocr_confidence=row["ocr_confidence"],
            is_valid_format=bool(row["is_valid_format"]) if row["is_valid_format"] is not None else None,
            state_code=row["state_code"],
            state_name=row["state_name"],
            helmet_status=row["helmet_status"],
            helmet_confidence=row["helmet_confidence"],
            occupant_count=row["occupant_count"] if "occupant_count" in keys else None,
            driver_status=row["driver_status"] if "driver_status" in keys else None,
            driver_confidence=row["driver_confidence"] if "driver_confidence" in keys else None,
            pillion_status=row["pillion_status"] if "pillion_status" in keys else None,
            pillion_confidence=row["pillion_confidence"] if "pillion_confidence" in keys else None,
            occupants_json=row["occupants_json"] if "occupants_json" in keys else None,
            frame_index=row["frame_index"],
            video_time_sec=row["video_time_sec"],
            bbox=bbox_val,
            evidence_path=row["evidence_path"],
            needs_review=bool(row["needs_review"]),
            review_status=row["review_status"],
            reviewer_notes=row["reviewer_notes"],
            reviewed_at=row["reviewed_at"],
            reviewer_id=row["reviewer_id"],
            created_at=row["created_at"],
        )


@dataclass
class ReviewHistoryRecord:
    """Represents an audit entry in the review history log."""
    event_id: str
    previous_status: str
    new_status: str
    reviewer_id: str
    notes: Optional[str] = None
    created_at: Optional[str] = None
    id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "event_id": self.event_id,
            "previous_status": self.previous_status,
            "new_status": self.new_status,
            "reviewer_id": self.reviewer_id,
            "notes": self.notes,
            "created_at": self.created_at,
        }
