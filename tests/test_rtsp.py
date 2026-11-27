"""
test_rtsp.py - Automated Unit, Mock & Integration Test Suite for Live RTSP Integration
Phase 11: Validates decoupled background capture, bounded frame queue, drop policies,
reconnection state machine, credential sanitization, and state resets without physical camera hardware.
NOTE: These tests utilize simulated capture streams and mocks; they do NOT claim physical CCTV validation.
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import queue
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import unittest
import cv2
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rtsp.capture_worker import (
    CapturedFrame,
    ConnectionState,
    RTSPCaptureWorker,
    RTSPStreamConfig,
    sanitize_rtsp_url,
)
from rtsp.status_monitor import (
    CameraStatus,
    get_default_status_path,
    list_all_camera_statuses,
    load_camera_status,
    save_camera_status,
)
from rtsp.live_pipeline import run_live_rtsp_pipeline
from run_rtsp import resolve_rtsp_url, validate_configuration, parse_arguments
from database import DatabaseManager, EventRepository, SecurityEventRecord, EventType
from processing.entry_exit_counter import EntryExitCounter, VirtualLine


class MockVideoCapture:
    """Simulated VideoCapture backend for deterministic network & camera testing."""

    def __init__(
        self,
        frames: Optional[List[np.ndarray]] = None,
        fail_open: bool = False,
        fail_after_n_frames: Optional[int] = None,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0
    ):
        self.fail_open = fail_open
        self.fail_after_n_frames = fail_after_n_frames
        self.frames_read = 0
        self.released = False
        self.width = width
        self.height = height
        self.fps = fps
        if frames is not None:
            self.frames = frames
        else:
            self.frames = [
                np.full((height, width, 3), (i * 10) % 255, dtype=np.uint8)
                for i in range(25)
            ]

    def isOpened(self) -> bool:
        return (not self.fail_open) and (not self.released)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.isOpened():
            return False, None
        if self.fail_after_n_frames is not None and self.frames_read >= self.fail_after_n_frames:
            return False, None
        frame = self.frames[self.frames_read % len(self.frames)].copy()
        self.frames_read += 1
        return True, frame

    def release(self) -> None:
        self.released = True

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if prop == cv2.CAP_PROP_FPS:
            return float(self.fps)
        return 0.0

    def set(self, prop: int, val: Any) -> bool:
        return True


# ==============================================================================
# TEST CASES 1 - 14
# ==============================================================================

def test_01_invalid_rtsp_config():
    """[SIMULATED] Verify parameter validation rejects malformed configs and URLs."""
    print("\n[TEST 1] Invalid RTSP configuration validation...")

    # Invalid queue size
    try:
        RTSPStreamConfig(camera_id="cam_01", rtsp_url="rtsp://localhost/live", queue_size=0)
        assert False, "Should raise ValueError for queue_size <= 0"
    except ValueError:
        pass

    # Invalid drop policy
    try:
        RTSPStreamConfig(camera_id="cam_01", rtsp_url="rtsp://localhost/live", drop_policy="drop_random")
        assert False, "Should raise ValueError for invalid drop_policy"
    except ValueError:
        pass

    # Invalid reconnect delays
    try:
        RTSPStreamConfig(camera_id="cam_01", initial_reconnect_delay=10.0, max_reconnect_delay=2.0)
        assert False, "Should raise ValueError when initial_delay > max_delay"
    except ValueError:
        pass

    # Invalid read timeout
    try:
        RTSPStreamConfig(camera_id="cam_01", read_timeout_sec=-1.0)
        assert False, "Should raise ValueError for negative timeout"
    except ValueError:
        pass

    print("  [PASS] Invalid stream parameters properly rejected with ValueError.")


def test_02_failed_initial_connection():
    """[SIMULATED] Verify clean transition to DISCONNECTED when initial camera connection fails."""
    print("\n[TEST 2] Failed initial connection handling...")

    config = RTSPStreamConfig(
        camera_id="cam_fail_test",
        rtsp_url="rtsp://admin:supersecret@192.168.99.99:554/invalid",
        initial_reconnect_delay=0.05,
        max_reconnect_delay=0.1,
        max_reconnect_attempts=2
    )

    worker = RTSPCaptureWorker(
        config=config,
        cap_factory=lambda url: MockVideoCapture(fail_open=True)
    )

    worker.start()
    # Wait for worker to exhaust attempts (approx 0.2s)
    time.sleep(0.4)

    assert worker.state == ConnectionState.DISCONNECTED, f"Expected DISCONNECTED, got {worker.state}"
    assert worker.frames_captured == 0
    assert worker.frames_failed >= 2

    # Verify credentials never leaked in last_error
    last_err = worker.get_telemetry()["last_error"]
    assert "supersecret" not in (last_err or ""), "Plaintext password detected in error string!"
    assert "***:***" in (last_err or "") or "failed" in (last_err or "").lower()

    worker.stop()
    print("  [PASS] Failed initial connection gracefully transitioned without leaking credentials.")


def test_03_reconnection_after_simulated_disconnect():
    """[SIMULATED] Verify reconnection state machine recovers after stream drop."""
    print("\n[TEST 3] Reconnection after simulated stream disconnect...")

    call_count = 0

    def mock_factory(url: str):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # First attempt: succeed, but drop after 3 frames
            return MockVideoCapture(fail_after_n_frames=3)
        else:
            # Second attempt: succeed and continue yielding frames
            return MockVideoCapture()

    config = RTSPStreamConfig(
        camera_id="cam_reconnect_test",
        rtsp_url="rtsp://localhost/test",
        initial_reconnect_delay=0.05,
        max_reconnect_delay=0.1,
        read_timeout_sec=0.2,
        max_consecutive_read_failures=2
    )

    worker = RTSPCaptureWorker(config=config, cap_factory=mock_factory)
    worker.start()

    # Read frames until after disconnect and reconnect occurs
    frames_received = []
    t_start = time.perf_counter()
    while time.perf_counter() - t_start < 2.0:
        pkt = worker.get_frame(timeout=0.1)
        if pkt is not None:
            frames_received.append(pkt)
            if worker.reconnect_generation >= 2 and len(frames_received) >= 6:
                break

    worker.stop()

    assert worker.reconnect_count >= 1, f"Expected reconnect_count >= 1, got {worker.reconnect_count}"
    assert worker.reconnect_generation >= 2, f"Expected generation >= 2, got {worker.reconnect_generation}"
    assert len(frames_received) >= 4, "Should receive frames across both stream lifecycles"

    # Confirm generation stamped on frames
    generations = [p.reconnect_generation for p in frames_received]
    assert 1 in generations and 2 in generations, "Frames should exhibit both pre- and post-reconnect generations"

    print(f"  [PASS] Stream recovered automatically (Reconnected {worker.reconnect_count} times, Gen {worker.reconnect_generation}).")


def test_04_bounded_queue_behavior():
    """[SIMULATED] Verify frame queue adheres strictly to bounded capacity."""
    print("\n[TEST 4] Bounded queue capacity behavior...")

    config = RTSPStreamConfig(
        camera_id="cam_bounded_test",
        rtsp_url="rtsp://localhost/test",
        queue_size=4,
        drop_policy="drop_oldest"
    )

    # Fast frame producer
    worker = RTSPCaptureWorker(
        config=config,
        cap_factory=lambda url: MockVideoCapture()
    )

    worker.start()
    # Let producer run for 100ms without consuming any frames
    time.sleep(0.15)

    q_depth = worker.frame_queue.qsize()
    captured = worker.frames_captured

    worker.stop()

    assert q_depth <= 4, f"Queue depth {q_depth} exceeded configured maximum of 4!"
    assert captured > 4, f"Worker should have captured more than 4 frames (got {captured})."

    print(f"  [PASS] Frame queue bounded to max 4 frames (Produced: {captured}, Queue: {q_depth}).")


def test_05_frame_dropping_under_simulated_processing_overload():
    """[SIMULATED] Verify frame-drop policies (drop_oldest vs drop_newest) under slow inference."""
    print("\n[TEST 5] Frame dropping under simulated processing overload...")

    # Case A: drop_oldest (preserves low latency)
    cfg_oldest = RTSPStreamConfig(
        camera_id="cam_drop_oldest",
        rtsp_url="rtsp://localhost/test",
        queue_size=3,
        drop_policy="drop_oldest"
    )

    # Create frames with explicit markers in corner pixel
    stamped_frames = []
    for i in range(1, 11):
        f = np.zeros((100, 100, 3), dtype=np.uint8)
        f[0, 0, 0] = i  # Stamped ID 1..10
        stamped_frames.append(f)

    worker_old = RTSPCaptureWorker(
        config=cfg_oldest,
        cap_factory=lambda url: MockVideoCapture(frames=stamped_frames, fail_after_n_frames=10)
    )

    worker_old.start()
    # Let producer fill and overflow the queue
    time.sleep(0.15)
    worker_old.stop()

    dropped = worker_old.frames_dropped
    assert dropped == 7, f"Expected exactly 7 frames dropped for queue_size=3 from 10 frames, got {dropped}"

    # Drain queue: should contain the newest stamped frames [8, 9, 10]
    drained_ids = []
    while not worker_old.frame_queue.empty():
        pkt = worker_old.frame_queue.get_nowait()
        drained_ids.append(pkt.frame[0, 0, 0])

    assert drained_ids == [8, 9, 10], f"Expected freshest frames [8, 9, 10], got {drained_ids}"

    # Case B: drop_newest (retains oldest buffered frames [1, 2, 3])
    cfg_newest = RTSPStreamConfig(
        camera_id="cam_drop_newest",
        rtsp_url="rtsp://localhost/test",
        queue_size=3,
        drop_policy="drop_newest"
    )
    worker_new = RTSPCaptureWorker(
        config=cfg_newest,
        cap_factory=lambda url: MockVideoCapture(frames=stamped_frames, fail_after_n_frames=10)
    )
    worker_new.start()
    time.sleep(0.15)
    worker_new.stop()

    assert worker_new.frames_dropped == 7, f"Expected 7 dropped in drop_newest, got {worker_new.frames_dropped}"
    drained_newest = []
    while not worker_new.frame_queue.empty():
        pkt = worker_new.frame_queue.get_nowait()
        drained_newest.append(pkt.frame[0, 0, 0])

    assert drained_newest == [1, 2, 3], f"Expected oldest frames [1, 2, 3], got {drained_newest}"

    print(f"  [PASS] Frame dropping verified: drop_oldest kept {drained_ids}, drop_newest kept {drained_newest}.")


def test_06_shutdown_while_waiting_to_reconnect():
    """[SIMULATED] Verify worker terminates promptly during exponential backoff sleep."""
    print("\n[TEST 6] Shutdown responsiveness during backoff wait...")

    # Large backoff delay (10 seconds)
    config = RTSPStreamConfig(
        camera_id="cam_backoff_sleep",
        rtsp_url="rtsp://localhost/test",
        initial_reconnect_delay=10.0,
        max_reconnect_delay=30.0
    )

    worker = RTSPCaptureWorker(
        config=config,
        cap_factory=lambda url: MockVideoCapture(fail_open=True)
    )

    worker.start()
    time.sleep(0.05) # Allow worker to enter backoff sleep

    t0 = time.perf_counter()
    worker.stop(timeout=1.5)
    t_stop = time.perf_counter() - t0

    assert not worker.is_running(), "Worker thread should be stopped"
    assert t_stop < 1.5, f"Worker took {t_stop:.2f}s to stop, expected < 1.5s (backoff sleep not interrupted)."

    print(f"  [PASS] Worker stopped in {t_stop:.3f}s during 10.0s backoff sleep without hanging.")


def test_07_capture_resource_cleanup():
    """[SIMULATED] Verify native VideoCapture handle is released cleanly on shutdown."""
    print("\n[TEST 7] Native capture handle resource cleanup...")

    mock_cap = MockVideoCapture()
    config = RTSPStreamConfig(camera_id="cam_cleanup_test", rtsp_url="rtsp://localhost/test")

    worker = RTSPCaptureWorker(config=config, cap_factory=lambda url: mock_cap)
    worker.start()
    time.sleep(0.05)

    assert not mock_cap.released, "Handle should be active while worker is running"

    worker.stop()
    assert mock_cap.released, "Native capture handle was not released after worker stop!"

    print("  [PASS] VideoCapture handle successfully released on worker termination.")


def test_08_sanitization_of_credentials_from_logs_and_errors():
    """[SIMULATED] Verify complete redaction of passwords, tokens, and credentials."""
    print("\n[TEST 8] Credential sanitization across URLs, telemetry, and error messages...")

    # Test URL formats
    url_pass = "rtsp://admin:super_secret_password_123!@192.168.1.100:554/live/ch0"
    san_pass = sanitize_rtsp_url(url_pass)
    assert "super_secret_password_123!" not in san_pass
    assert san_pass == "rtsp://***:***@192.168.1.100:554/live/ch0"

    url_token = "rtsp://cam.secure.campus.edu/stream?token=abc123456789xyz&auth=secretkey"
    san_token = sanitize_rtsp_url(url_token)
    assert "abc123456789xyz" not in san_token
    assert "secretkey" not in san_token

    url_clean = "rtsp://192.168.1.50:554/stream"
    assert sanitize_rtsp_url(url_clean) == url_clean

    # Telemetry exposure test
    config = RTSPStreamConfig(
        camera_id="cam_secret_test",
        rtsp_url="rtsp://operator:mypassword@cctv.local:554/feed"
    )
    worker = RTSPCaptureWorker(config=config, cap_factory=lambda url: MockVideoCapture())
    telemetry = worker.get_telemetry()

    assert "mypassword" not in telemetry["sanitized_url"]
    assert "operator:mypassword" not in worker.sanitized_url

    print("  [PASS] Passwords and tokens sanitized across all URL formats and telemetry payloads.")


def test_09_per_camera_state_isolation():
    """[SIMULATED] Verify complete state isolation between multiple concurrent camera instances."""
    print("\n[TEST 9] Per-camera queue, telemetry, and state isolation...")

    cfg1 = RTSPStreamConfig(camera_id="cam_gate_north", queue_size=5)
    cfg2 = RTSPStreamConfig(camera_id="cam_gate_south", queue_size=10)

    # Camera 1 runs normally; Camera 2 fails
    w1 = RTSPCaptureWorker(cfg1, cap_factory=lambda url: MockVideoCapture())
    w2 = RTSPCaptureWorker(cfg2, cap_factory=lambda url: MockVideoCapture(fail_open=True))

    w1.start()
    w2.start()
    time.sleep(0.15)

    t1 = w1.get_telemetry()
    t2 = w2.get_telemetry()

    w1.stop()
    w2.stop()

    assert t1["camera_id"] == "cam_gate_north"
    assert t2["camera_id"] == "cam_gate_south"
    assert t1["frames_captured"] > 0
    assert t2["frames_captured"] == 0
    assert t1["connection_state"] == ConnectionState.CONNECTED.value
    assert t2["connection_state"] in (ConnectionState.RECONNECTING.value, ConnectionState.DISCONNECTED.value)
    assert t1["queue_capacity"] == 5
    assert t2["queue_capacity"] == 10

    print("  [PASS] Independent camera worker states operate in strict isolation without bleed.")


def test_10_database_persistence_and_deduplication():
    """[SIMULATED] Verify live event persistence and idempotent deduplication in SQLite."""
    print("\n[TEST 10] SQLite event persistence and deduplication...")

    tmp_dir = Path(tempfile.mkdtemp(prefix="test_rtsp_db_"))
    db_file = tmp_dir / "rtsp_events.db"

    try:
        mgr = DatabaseManager(db_path=db_file)
        repo = EventRepository(mgr)

        run_id = "test_rtsp_run_01"
        camera_id = "cam_rtsp_test"

        rec1 = SecurityEventRecord(
            event_id="evt_rtsp_cross_001",
            event_type=EventType.ENTRY_EXIT.value,
            timestamp=datetime.now(timezone.utc).isoformat(),
            camera_id=camera_id,
            processing_run_id=run_id,
            track_id=1,
            vehicle_class="car",
            direction="ENTRY",
            plate_confidence=0.88,
            frame_index=15
        )

        inserted1, evt_id1 = repo.insert_event(rec1)
        assert inserted1 is True, "First insertion must succeed"
        assert evt_id1 == "evt_rtsp_cross_001"

        # Duplicate insertion attempt with same event_id
        inserted2, evt_id2 = repo.insert_event(rec1)
        assert inserted2 is False, "Duplicate insertion must be safely rejected"
        assert evt_id2 == "evt_rtsp_cross_001"

        # Query back
        events = repo.list_events(camera_id=camera_id)
        assert len(events) == 1
        assert events[0].event_id == "evt_rtsp_cross_001"
        assert events[0].camera_id == camera_id

        print("  [PASS] SQLite event persisted with correct provenance; duplicates rejected idempotently.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_11_recovery_without_fabricated_crossing_events():
    """[SIMULATED] Verify resetting active trajectories on reconnect avoids phantom line-crossings."""
    print("\n[TEST 11] Phantom crossing avoidance across camera reconnection...")

    # Virtual horizontal line at y=0.5
    vline = VirtualLine(x1=0.1, y1=0.5, x2=0.9, y2=0.5, normalized=True)
    counter = EntryExitCounter(
        line=vline,
        entry_direction="bottom_to_top", # Side A (bottom) -> Side B (top)
        camera_id="cam_test"
    )

    from tracking.vehicle_tracker import TrackedVehicle

    # Step 1: Vehicle on Side A (y=0.7)
    v_pre = [TrackedVehicle(track_id=1, bbox=(0.4, 0.65, 0.6, 0.75), class_id=2, class_name="car", confidence=0.9)]
    c_pre = counter.update(v_pre, frame_idx=1, frame_width=1000, frame_height=1000, video_time_sec=0.1)
    assert len(c_pre) == 0, "Initial position should not trigger crossing"

    # Step 2: Camera disconnects!
    # If trajectories were NOT reset, the next frame with a vehicle at y=0.3 would cause a huge spatial jump
    # crossing the line and fabricating an ENTRY event!
    # WITH reset_active_trajectories():
    counter.reset_active_trajectories()

    # Step 3: Stream resumes after reconnect. Vehicle detected on Side B (y=0.3)
    v_post = [TrackedVehicle(track_id=1, bbox=(0.4, 0.25, 0.6, 0.35), class_id=2, class_name="car", confidence=0.9)]
    c_post = counter.update(v_post, frame_idx=100, frame_width=1000, frame_height=1000, video_time_sec=10.0)

    assert len(c_post) == 0, "No crossing should be fabricated across the disconnect gap!"
    assert counter.total_entries == 0
    assert counter.total_exits == 0

    print("  [PASS] Active trajectory reset prevented phantom line-crossing after camera reconnect.")


def test_12_dashboard_behavior_when_camera_is_offline():
    """[SIMULATED] Verify dashboard utilities handle missing or stale camera status files."""
    print("\n[TEST 12] Dashboard behavior when camera is offline or status missing...")

    tmp_dir = Path(tempfile.mkdtemp(prefix="test_status_dir_"))

    try:
        # 1. Non-existent file
        status_none = load_camera_status(tmp_dir / "camera_status_nonexistent.json")
        assert status_none is None, "Missing file should return None safely"

        # 2. Save active camera status
        stat_active = CameraStatus(
            camera_id="cam_active_test",
            sanitized_url="rtsp://192.168.1.10:554/live",
            connection_state="CONNECTED",
            detection_health="ACTIVE",
            last_frame_timestamp=datetime.now(timezone.utc).isoformat(),
            capture_fps=29.8,
            processed_fps=18.5,
            queue_depth=2,
            queue_capacity=10
        )
        save_camera_status(stat_active, tmp_dir / "camera_status_cam_active_test.json")

        # 3. Save stale camera status (older than 15s)
        stat_stale = CameraStatus(
            camera_id="cam_stale_test",
            sanitized_url="rtsp://192.168.1.20:554/live",
            connection_state="CONNECTED",
            detection_health="ACTIVE",
            last_frame_timestamp="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z" # Very stale!
        )
        save_camera_status(stat_stale, tmp_dir / "camera_status_cam_stale_test.json")

        # List all camera statuses
        all_stats = list_all_camera_statuses(tmp_dir)
        assert len(all_stats) == 2

        active_found = next(s for s in all_stats if s.camera_id == "cam_active_test")
        stale_found = next(s for s in all_stats if s.camera_id == "cam_stale_test")

        assert active_found.connection_state == "CONNECTED"
        assert stale_found.connection_state == "OFFLINE", "Stale status file must be marked OFFLINE"

        print("  [PASS] Stale and missing camera telemetry safely evaluated to OFFLINE without crashes.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_13_worker_failure_propagation():
    """[SIMULATED] Verify worker catches unhandled exceptions in capture backend without crash."""
    print("\n[TEST 13] Unhandled capture backend exception propagation...")

    def broken_factory(url: str):
        raise ConnectionResetError("Simulated catastrophic native socket reset")

    config = RTSPStreamConfig(
        camera_id="cam_crash_test",
        rtsp_url="rtsp://broken.local/stream",
        initial_reconnect_delay=0.05,
        max_reconnect_delay=0.1,
        max_reconnect_attempts=2
    )

    worker = RTSPCaptureWorker(config=config, cap_factory=broken_factory)
    worker.start()
    time.sleep(0.3)

    assert worker.state == ConnectionState.DISCONNECTED
    assert "Simulated catastrophic native socket reset" in (worker.get_telemetry()["last_error"] or "")
    worker.stop()

    print("  [PASS] Native capture backend exceptions isolated into worker telemetry without process crash.")


def test_14_graceful_shutdown_of_all_worker_threads():
    """[SIMULATED] Verify complete thread lifecycle termination and zero leaked threads."""
    print("\n[TEST 14] Graceful shutdown of worker threads...")

    active_threads_initial = threading.active_count()

    config = RTSPStreamConfig(camera_id="cam_shutdown_test", rtsp_url="rtsp://localhost/test")
    worker = RTSPCaptureWorker(config=config, cap_factory=lambda url: MockVideoCapture())

    worker.start()
    assert worker.is_running()
    assert threading.active_count() == active_threads_initial + 1

    # Retrieve frame
    frame = worker.get_frame(timeout=0.2)
    assert frame is not None

    worker.stop(timeout=2.0)
    assert not worker.is_running()
    assert worker.state == ConnectionState.STOPPED
    assert threading.active_count() == active_threads_initial

    print("  [PASS] Capture worker thread joined cleanly; zero orphaned background threads remaining.")


# ==============================================================================
# MAIN TEST RUNNER
# ==============================================================================

def run_all_rtsp_tests() -> Tuple[int, int]:
    """Execute all Phase 11 RTSP integration tests and report summary."""
    print("=" * 70)
    print("Running Automated Tests for Phase 11 (Secure RTSP CCTV Integration)")
    print("=" * 70)

    test_functions = [
        test_01_invalid_rtsp_config,
        test_02_failed_initial_connection,
        test_03_reconnection_after_simulated_disconnect,
        test_04_bounded_queue_behavior,
        test_05_frame_dropping_under_simulated_processing_overload,
        test_06_shutdown_while_waiting_to_reconnect,
        test_07_capture_resource_cleanup,
        test_08_sanitization_of_credentials_from_logs_and_errors,
        test_09_per_camera_state_isolation,
        test_10_database_persistence_and_deduplication,
        test_11_recovery_without_fabricated_crossing_events,
        test_12_dashboard_behavior_when_camera_is_offline,
        test_13_worker_failure_propagation,
        test_14_graceful_shutdown_of_all_worker_threads,
    ]

    passed = 0
    failed = 0

    for test_fn in test_functions:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"  [FAIL] {test_fn.__name__} raised exception: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 70)
    print(f"Phase 11 Test Suite Summary: {passed}/{len(test_functions)} passed, {failed} failed.")
    print("=" * 70)

    return passed, failed


if __name__ == "__main__":
    p, f = run_all_rtsp_tests()
    sys.exit(0 if f == 0 else 1)
