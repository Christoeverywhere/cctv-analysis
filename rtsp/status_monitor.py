"""
status_monitor.py - Camera Lifecycle & Telemetry Status Monitor for CampusSecurityAI
Phase 11: Persists and inspects per-camera health, connection state, queue metrics,
and FPS telemetry to allow dashboard observability without auto-triggering video inference.
"""

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Union


@dataclass
class CameraStatus:
    """Telemetry and health payload for an individual camera stream."""
    camera_id: str
    sanitized_url: str
    connection_state: str                   # 'CONNECTED', 'RECONNECTING', 'DISCONNECTED', 'STOPPED', 'OFFLINE'
    detection_health: str                   # 'ACTIVE', 'IDLE', 'DEGRADED', 'OFFLINE'
    last_frame_timestamp: Optional[str]     # ISO 8601 UTC string
    capture_fps: float = 0.0
    processed_fps: float = 0.0
    queue_depth: int = 0
    queue_capacity: int = 10
    drop_policy: str = "drop_oldest"
    frames_captured: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    frames_failed: int = 0
    reconnect_count: int = 0
    reconnect_generation: int = 0
    last_error: Optional[str] = None
    updated_at: str = ""

    def __post_init__(self):
        if not self.updated_at:
            self.updated_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CameraStatus":
        valid_keys = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


def get_default_status_path(camera_id: str, base_dir: Union[str, Path] = "outputs") -> Path:
    """Return default filesystem path for a camera's JSON status file."""
    p = Path(base_dir).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p / f"camera_status_{camera_id}.json"


def save_camera_status(
    status: Union[CameraStatus, Dict[str, Any]],
    target_path: Union[str, Path]
) -> None:
    """
    Safely write camera status to JSON file.
    Uses atomic file replacement to prevent readers encountering partial writes.
    """
    p = Path(target_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(status, CameraStatus):
        payload = status.to_dict()
    else:
        payload = dict(status)
        if "updated_at" not in payload:
            payload["updated_at"] = datetime.now(timezone.utc).isoformat()

    # Write atomically via tempfile in same directory
    tmp_fd, tmp_name = tempfile.mkstemp(prefix="stat_", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        # Atomic replace on Windows
        os.replace(tmp_name, str(p))
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except Exception:
                pass
        raise


def load_camera_status(status_path: Union[str, Path]) -> Optional[CameraStatus]:
    """
    Load camera status from JSON file.
    Returns None if file does not exist, is empty, or contains invalid JSON.
    """
    p = Path(status_path).resolve()
    if not p.is_file():
        return None

    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return CameraStatus.from_dict(data)
    except Exception:
        return None


def list_all_camera_statuses(status_dir: Union[str, Path] = "outputs") -> List[CameraStatus]:
    """
    Scan status directory for all camera status JSON files.
    Marks cameras whose updated_at timestamp is older than 15s as OFFLINE.
    """
    dir_p = Path(status_dir).resolve()
    if not dir_p.is_dir():
        return []

    statuses: List[CameraStatus] = []
    now = datetime.now(timezone.utc)

    for f in dir_p.glob("camera_status_*.json"):
        st = load_camera_status(f)
        if st is not None:
            # Check staleness
            try:
                up_dt = datetime.fromisoformat(st.updated_at.replace("Z", "+00:00"))
                age_sec = (now - up_dt).total_seconds()
                if age_sec > 15.0 and st.connection_state not in ("STOPPED", "OFFLINE"):
                    st.connection_state = "OFFLINE"
                    st.detection_health = "OFFLINE"
            except Exception:
                pass
            statuses.append(st)

    statuses.sort(key=lambda s: s.camera_id)
    return statuses
