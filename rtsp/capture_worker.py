"""
capture_worker.py - Decoupled RTSP Video Ingestion Worker for CampusSecurityAI
Phase 11: Decouples live RTSP network capture from neural inference using a bounded,
thread-safe frame queue with configurable drop policies and resilient reconnection backoff.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple, Union
import cv2
import numpy as np


class ConnectionState(str, Enum):
    """Lifecycle states for RTSP camera connection."""
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    STALLED = "STALLED"
    RECONNECTING = "RECONNECTING"
    STOPPED = "STOPPED"


def sanitize_rtsp_url(url: Optional[str]) -> str:
    """
    Sanitize an RTSP or HTTP URL by stripping embedded user credentials and query tokens.
    Guarantees secrets are never emitted to logs, telemetry, databases, or terminal output.

    Examples:
        'rtsp://admin:pass123@192.168.1.100:554/cam1' -> 'rtsp://***:***@192.168.1.100:554/cam1'
        'rtsp://user@192.168.1.100:554/cam1'          -> 'rtsp://***@192.168.1.100:554/cam1'
        'rtsp://cam.local/stream?token=abc123xyz'    -> 'rtsp://cam.local/stream?token=***'
    """
    if not url or not str(url).strip():
        return ""

    raw = str(url).strip()

    # Redact user:password or user-only credentials in authority section
    def _redact_auth(match):
        userinfo = match.group(1)
        if ":" in userinfo:
            return "://***:***@"
        return "://***@"

    cleaned = re.sub(r"://([^/\s]+)@", _redact_auth, raw)

    # Redact credential-bearing query parameters (token, key, password, pass, auth, etc.)
    cleaned = re.sub(
        r"([?&](?:token|key|password|pass|auth|pwd|secret)=)[^&]+",
        r"\1***",
        cleaned,
        flags=re.IGNORECASE
    )

    return cleaned


@dataclass
class CapturedFrame:
    """Thread-safe frame packet passed across the bounded queue."""
    frame_id: int
    frame: np.ndarray
    capture_time: float                     # UTC epoch timestamp (time.time())
    monotonic_time: float                   # High-precision reference (time.perf_counter())
    camera_id: str
    reconnect_generation: int               # Incremented on each camera reconnect


@dataclass
class RTSPStreamConfig:
    """Configuration options for a live camera RTSP stream."""
    camera_id: str = "cam_01"
    rtsp_url: str = ""
    queue_size: int = 10                    # Bounded queue capacity
    drop_policy: str = "drop_oldest"        # 'drop_oldest' (favors real-time latency) or 'drop_newest'
    initial_reconnect_delay: float = 1.0    # Initial backoff in seconds
    max_reconnect_delay: float = 30.0       # Maximum exponential backoff cap in seconds
    max_reconnect_attempts: Optional[int] = None # None for indefinite retries
    read_timeout_sec: float = 5.0           # Watchdog timeout for stalled frame reads
    ffmpeg_transport: str = "tcp"           # RTSP transport protocol: 'tcp' or 'udp'
    max_consecutive_read_failures: int = 5  # Failure threshold before triggering reconnect
    status_file: Optional[Path] = None

    def __post_init__(self):
        if self.queue_size <= 0:
            raise ValueError(f"Queue size must be positive, got {self.queue_size}.")
        if self.drop_policy not in ("drop_oldest", "drop_newest"):
            raise ValueError(
                f"Unsupported drop policy '{self.drop_policy}'. Must be 'drop_oldest' or 'drop_newest'."
            )
        if self.initial_reconnect_delay <= 0 or self.max_reconnect_delay <= 0:
            raise ValueError("Reconnect delay parameters must be greater than zero.")
        if self.initial_reconnect_delay > self.max_reconnect_delay:
            raise ValueError("initial_reconnect_delay cannot exceed max_reconnect_delay.")
        if self.read_timeout_sec <= 0:
            raise ValueError("read_timeout_sec must be positive.")


class RTSPCaptureWorker:
    """
    Decoupled background worker thread for camera capture.
    Maintains a bounded thread-safe frame queue, enforces frame-drop policies,
    and implements an exponential backoff reconnection state machine with timeout watchdogs.
    """

    def __init__(
        self,
        config: RTSPStreamConfig,
        cap_factory: Optional[Callable[[str], Any]] = None
    ):
        """
        Initialize the capture worker.

        Args:
            config: RTSPStreamConfig specification.
            cap_factory: Optional factory callable returning a cv2.VideoCapture-like object
                         (useful for unit testing without live network cameras).
        """
        self.config = config
        self.cap_factory = cap_factory
        self.sanitized_url = sanitize_rtsp_url(config.rtsp_url)

        # Thread-safe bounded queue
        self.frame_queue: queue.Queue[CapturedFrame] = queue.Queue(maxsize=config.queue_size)

        # Lifecycle synchronization
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Connection and telemetry state
        self._state = ConnectionState.DISCONNECTED
        self._frames_captured: int = 0
        self._frames_dropped: int = 0
        self._frames_failed: int = 0
        self._reconnect_count: int = 0
        self._reconnect_generation: int = 0
        self._last_frame_time: Optional[float] = None
        self._disconnect_start: Optional[float] = None
        self._disconnect_duration_sec: float = 0.0
        self._last_error: Optional[str] = None

        # Rolling FPS calculation
        self._fps_window_start: float = time.perf_counter()
        self._fps_window_count: int = 0
        self._current_capture_fps: float = 0.0

        # Native capture handle
        self._cap: Any = None

    @property
    def state(self) -> ConnectionState:
        with self._lock:
            return self._state

    @property
    def frames_captured(self) -> int:
        with self._lock:
            return self._frames_captured

    @property
    def frames_dropped(self) -> int:
        with self._lock:
            return self._frames_dropped

    @property
    def frames_failed(self) -> int:
        with self._lock:
            return self._frames_failed

    @property
    def reconnect_count(self) -> int:
        with self._lock:
            return self._reconnect_count

    @property
    def reconnect_generation(self) -> int:
        with self._lock:
            return self._reconnect_generation

    def start(self) -> None:
        """Start the background capture worker thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._state = ConnectionState.CONNECTING
            self._thread = threading.Thread(
                target=self._worker_loop,
                name=f"CaptureWorker-{self.config.camera_id}",
                daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """
        Signal worker to stop, release capture handles, and join the background thread.
        Guarantees prompt termination even during backoff sleep.
        """
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

        # Force clean handle release
        self._release_capture()
        with self._lock:
            self._state = ConnectionState.STOPPED

    def is_running(self) -> bool:
        """Return True if background capture thread is actively executing."""
        return self._thread is not None and self._thread.is_alive()

    def get_frame(self, timeout: float = 0.5) -> Optional[CapturedFrame]:
        """
        Retrieve the next available frame packet from the bounded queue.

        Args:
            timeout: Maximum seconds to block waiting for a frame.

        Returns:
            CapturedFrame packet or None if queue is empty.
        """
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_telemetry(self) -> Dict[str, Any]:
        """Return a thread-safe snapshot of capture telemetry."""
        with self._lock:
            queue_depth = self.frame_queue.qsize()
            last_ts_iso = (
                datetime.fromtimestamp(self._last_frame_time, tz=timezone.utc).isoformat()
                if self._last_frame_time is not None else None
            )
            return {
                "camera_id": self.config.camera_id,
                "sanitized_url": self.sanitized_url,
                "connection_state": self._state.value,
                "queue_depth": queue_depth,
                "queue_capacity": self.config.queue_size,
                "drop_policy": self.config.drop_policy,
                "frames_captured": self._frames_captured,
                "frames_dropped": self._frames_dropped,
                "frames_failed": self._frames_failed,
                "reconnect_count": self._reconnect_count,
                "reconnect_generation": self._reconnect_generation,
                "capture_fps": round(self._current_capture_fps, 2),
                "last_frame_timestamp": last_ts_iso,
                "disconnect_duration_sec": round(self._disconnect_duration_sec, 2),
                "last_error": self._last_error
            }

    def _open_capture(self) -> Any:
        """
        Open the camera capture backend.
        Configures low-latency RTSP demuxing options and network socket timeouts.
        """
        if self.cap_factory is not None:
            return self.cap_factory(self.config.rtsp_url)

        # Configure OpenCV FFmpeg environment for low-latency RTSP and socket timeout
        # stimeout parameter is in microseconds (e.g. 5,000,000 us = 5s)
        timeout_us = int(self.config.read_timeout_sec * 1_000_000)
        options = (
            f"rtsp_transport;{self.config.ffmpeg_transport}|"
            f"stimeout;{timeout_us}|"
            f"max_delay;500000"
        )
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = options

        cap = cv2.VideoCapture(self.config.rtsp_url, cv2.CAP_FFMPEG)

        # Attempt to set hardware/buffer properties if supported
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        return cap

    def _release_capture(self) -> None:
        """Safely release native VideoCapture handle."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _enqueue_frame(self, packet: CapturedFrame) -> None:
        """
        Enqueue frame into bounded queue adhering to configured frame-drop policy.
        Thread-safe and guaranteed non-blocking.
        """
        try:
            self.frame_queue.put_nowait(packet)
        except queue.Full:
            with self._lock:
                if self.config.drop_policy == "drop_oldest":
                    # Evict oldest stale frame to preserve low-latency real-time view
                    try:
                        stale = self.frame_queue.get_nowait()
                        del stale
                        self._frames_dropped += 1
                    except queue.Empty:
                        pass

                    try:
                        self.frame_queue.put_nowait(packet)
                    except queue.Full:
                        self._frames_dropped += 1
                else:
                    # 'drop_newest': discard incoming packet, retain buffered frames
                    self._frames_dropped += 1

    def _worker_loop(self) -> None:
        """Main background loop handling connection, frame capture, watchdog, and backoff."""
        consecutive_read_failures = 0
        retry_attempt = 0

        while not self._stop_event.is_set():
            # 1. Connection / Reconnection State
            with self._lock:
                current_state = self._state

            if current_state in (ConnectionState.CONNECTING, ConnectionState.RECONNECTING):
                # Release existing stale handle before reconnecting
                self._release_capture()

                if current_state == ConnectionState.RECONNECTING:
                    # Exponential backoff calculation
                    delay = min(
                        self.config.max_reconnect_delay,
                        self.config.initial_reconnect_delay * (2 ** retry_attempt)
                    )
                    # Safe sleep: wake immediately if stop requested
                    if self._stop_event.wait(delay):
                        break

                try:
                    cap = self._open_capture()
                    if cap is not None and cap.isOpened():
                        self._cap = cap
                        with self._lock:
                            self._state = ConnectionState.CONNECTED
                            self._reconnect_generation += 1
                            if current_state == ConnectionState.RECONNECTING:
                                self._reconnect_count += 1
                                if self._disconnect_start is not None:
                                    self._disconnect_duration_sec = time.perf_counter() - self._disconnect_start
                            self._disconnect_start = None
                            self._last_frame_time = time.time()
                            self._last_error = None
                        retry_attempt = 0
                        consecutive_read_failures = 0
                    else:
                        raise RuntimeError(f"VideoCapture failed to open camera feed.")
                except Exception as e:
                    sanitized_err = sanitize_rtsp_url(str(e))
                    retry_attempt += 1
                    with self._lock:
                        self._last_error = sanitized_err
                        self._frames_failed += 1
                        if self._disconnect_start is None:
                            self._disconnect_start = time.perf_counter()

                        # Check if max reconnect attempts configured
                        if (
                            self.config.max_reconnect_attempts is not None
                            and retry_attempt >= self.config.max_reconnect_attempts
                        ):
                            self._state = ConnectionState.DISCONNECTED
                            break
                        else:
                            self._state = ConnectionState.RECONNECTING
                    continue

            # 2. Connected: Read Next Frame
            if self._cap is None:
                continue

            try:
                ret, frame = self._cap.read()
            except Exception as e:
                ret = False
                frame = None
                with self._lock:
                    self._last_error = sanitize_rtsp_url(str(e))

            now_perf = time.perf_counter()
            now_wall = time.time()

            if not ret or frame is None:
                consecutive_read_failures += 1
                with self._lock:
                    self._frames_failed += 1

                # Watchdog evaluation: failed frame burst or timeout elapsed
                elapsed_since_frame = (
                    (now_wall - self._last_frame_time) if self._last_frame_time is not None else 999.0
                )

                if (
                    consecutive_read_failures >= self.config.max_consecutive_read_failures
                    or elapsed_since_frame >= self.config.read_timeout_sec
                ):
                    with self._lock:
                        self._state = ConnectionState.RECONNECTING
                        self._disconnect_start = now_perf
                        self._last_error = (
                            f"Capture stalled: {consecutive_read_failures} failed reads "
                            f"(no frame for {elapsed_since_frame:.1f}s)."
                        )
                    self._release_capture()
                else:
                    # Brief sleep to prevent busy spin on failed read
                    time.sleep(0.01)
                continue

            # Read Success
            consecutive_read_failures = 0
            with self._lock:
                self._last_frame_time = now_wall
                self._frames_captured += 1
                frame_id = self._frames_captured
                generation = self._reconnect_generation

                # Rolling capture FPS computation
                self._fps_window_count += 1
                fps_elapsed = now_perf - self._fps_window_start
                if fps_elapsed >= 1.0:
                    self._current_capture_fps = self._fps_window_count / fps_elapsed
                    self._fps_window_start = now_perf
                    self._fps_window_count = 0

            packet = CapturedFrame(
                frame_id=frame_id,
                frame=frame,
                capture_time=now_wall,
                monotonic_time=now_perf,
                camera_id=self.config.camera_id,
                reconnect_generation=generation
            )

            self._enqueue_frame(packet)

        # Worker shutdown
        self._release_capture()
        with self._lock:
            if self._state != ConnectionState.DISCONNECTED:
                self._state = ConnectionState.STOPPED
