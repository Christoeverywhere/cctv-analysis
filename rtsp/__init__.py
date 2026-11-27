"""
CampusSecurityAI - RTSP Integration Package
Phase 11: Decoupled, resilient, and secure RTSP camera ingestion.
"""

from rtsp.capture_worker import (
    CapturedFrame,
    ConnectionState,
    RTSPCaptureWorker,
    RTSPStreamConfig,
    sanitize_rtsp_url,
)
from rtsp.status_monitor import (
    CameraStatus,
    load_camera_status,
    save_camera_status,
)

__all__ = [
    "CapturedFrame",
    "ConnectionState",
    "RTSPCaptureWorker",
    "RTSPStreamConfig",
    "sanitize_rtsp_url",
    "CameraStatus",
    "load_camera_status",
    "save_camera_status",
]
