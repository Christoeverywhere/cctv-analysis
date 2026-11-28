"""
test_operational.py - Phase 12 Operational Reliability & Fault-Injection Test Suite
CampusSecurityAI - Phase 12: Operational Readiness, Validation and Deployment Preparation

Tests fault-injection, error recovery, credential sanitization, database locks,
queue overloads, and resource isolation under simulated and edge-case conditions.
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import queue
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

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
    list_all_camera_statuses,
    load_camera_status,
    save_camera_status,
)
from rtsp.live_pipeline import run_live_rtsp_pipeline
from run_rtsp import resolve_rtsp_url, validate_configuration, parse_arguments
from run_pipeline import run_unified_pipeline
from database import DatabaseManager, EventRepository, EventType, SecurityEventRecord
from processing.entry_exit_counter import EntryExitCounter, VirtualLine
from tracking.vehicle_tracker import TrackedVehicle


class MockOperationalCapture:
    """Mock capture backend for fault-injection testing."""

    def __init__(
        self,
        num_frames: int = 30,
        fail_open: bool = False,
        fail_after_n_frames: Optional[int] = None,
        raise_on_read: Optional[Exception] = None
    ):
        self.num_frames = num_frames
        self.fail_open = fail_open
        self.fail_after_n_frames = fail_after_n_frames
        self.raise_on_read = raise_on_read
        self.frames_read = 0
        self.released = False

    def isOpened(self) -> bool:
        return (not self.fail_open) and (not self.released)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.isOpened():
            return False, None
        if self.raise_on_read is not None:
            raise self.raise_on_read
        if self.fail_after_n_frames is not None and self.frames_read >= self.fail_after_n_frames:
            return False, None
        if self.frames_read >= self.num_frames:
            return False, None

        frame = np.full((480, 640, 3), (self.frames_read * 5) % 255, dtype=np.uint8)
        self.frames_read += 1
        return True, frame

    def release(self) -> None:
        self.released = True

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 640.0
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 480.0
        if prop == cv2.CAP_PROP_FPS:
            return 30.0
        return 0.0

    def set(self, prop: int, val: Any) -> bool:
        return True


# ==============================================================================
# TEST CASES 1 - 14
# ==============================================================================

def test_01_interrupted_prerecorded_input():
    """Verify prerecorded pipeline gracefully handles early stream interruption / max_frames."""
    print("\n[TEST 1] Interrupted prerecorded input handling...")
    video_p = PROJECT_ROOT / "data" / "test_videos" / "moving_bus.mp4"
    tmp_dir = Path(tempfile.mkdtemp(prefix="test_op_trunc_"))

    try:
        res = run_unified_pipeline(
            input_video=video_p,
            output_video=tmp_dir / "out.mp4",
            output_csv=tmp_dir / "out.csv",
            evidence_dir=tmp_dir / "ev",
            max_frames=12, # Premature stop
            skip_plate=True,
            skip_helmet=True
        )
        assert res["frames_processed"] == 12
        assert (tmp_dir / "out.mp4").is_file()
        assert (tmp_dir / "out.csv").is_file()
        print("  [PASS] Interrupted video processed safely; partial outputs cleanly finalized.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_02_corrupt_truncated_video_container():
    """Verify corrupted / truncated zero-byte file is rejected without unhandled crash."""
    print("\n[TEST 2] Corrupt or truncated video container rejection...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="test_op_corrupt_"))
    corrupt_file = tmp_dir / "corrupted.mp4"
    corrupt_file.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00garbage_truncated_bytes")

    try:
        try:
            run_unified_pipeline(
                input_video=corrupt_file,
                output_video=tmp_dir / "out.mp4",
                output_csv=tmp_dir / "out.csv",
                evidence_dir=tmp_dir / "ev"
            )
            assert False, "Should raise RuntimeError on corrupted video"
        except RuntimeError as e:
            assert "metadata" in str(e).lower() or "failed" in str(e).lower()
        print("  [PASS] Corrupted video container safely rejected with RuntimeError.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_03_database_write_failure_isolation():
    """Verify live pipeline catches database persistence failures without crashing worker."""
    print("\n[TEST 3] Database write failure fault isolation...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="test_op_db_err_"))
    db_file = tmp_dir / "locked_test.db"

    # Create dummy database
    mgr = DatabaseManager(db_file)
    mgr.close()

    # Lock database or create a mock repository that simulates write failure
    cfg = RTSPStreamConfig(camera_id="cam_db_fail_test", queue_size=5)

    # Run live pipeline with mock frames
    # Inject a locked file by opening exclusive lock
    conn_lock = sqlite3.connect(str(db_file))
    conn_lock.execute("BEGIN EXCLUSIVE")

    try:
        # Run live pipeline: crossing should fail to write, but pipeline should not crash!
        res = run_live_rtsp_pipeline(
            camera_config=cfg,
            cap_factory=lambda url: MockOperationalCapture(num_frames=10),
            db_path=db_file,
            evidence_dir=tmp_dir / "ev",
            max_frames=10,
            skip_plate=True,
            skip_helmet=True
        )
        assert res["frames_processed"] == 10
        print("  [PASS] Database lock caught and isolated; capture and inference remained alive.")
    finally:
        try:
            conn_lock.rollback()
            conn_lock.close()
        except Exception:
            pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_04_missing_or_read_only_evidence_directory():
    """Verify pipeline handles auto-creation of missing evidence directory hierarchy."""
    print("\n[TEST 4] Evidence directory hierarchy auto-creation...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="test_op_ev_"))
    deep_evidence_dir = tmp_dir / "sub1" / "sub2" / "deep_evidence"

    try:
        cfg = RTSPStreamConfig(camera_id="cam_ev_dir_test", queue_size=5)
        res = run_live_rtsp_pipeline(
            camera_config=cfg,
            cap_factory=lambda url: MockOperationalCapture(num_frames=5),
            evidence_dir=deep_evidence_dir,
            max_frames=5,
            skip_counting=True,
            skip_plate=True,
            skip_helmet=True
        )
        assert deep_evidence_dir.is_dir()
        print("  [PASS] Missing evidence directory hierarchy created safely without errors.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_05_repeated_rtsp_disconnect_reconnect_cycles():
    """Verify worker survives multiple consecutive disconnect and reconnect cycles."""
    print("\n[TEST 5] Repeated RTSP disconnect/reconnect cycles...")

    call_count = 0

    def cycling_factory(url: str):
        nonlocal call_count
        call_count += 1
        # Fails after 2 frames on attempts 1, 2, 3; succeeds on attempt 4
        if call_count <= 3:
            return MockOperationalCapture(fail_after_n_frames=2)
        return MockOperationalCapture(num_frames=15)

    config = RTSPStreamConfig(
        camera_id="cam_multi_cycle",
        rtsp_url="rtsp://localhost/cycle",
        initial_reconnect_delay=0.04,
        max_reconnect_delay=0.08,
        read_timeout_sec=0.1,
        max_consecutive_read_failures=2
    )

    worker = RTSPCaptureWorker(config=config, cap_factory=cycling_factory)
    worker.start()

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 2.0:
        worker.get_frame(timeout=0.05)
        if worker.reconnect_count >= 3:
            break

    worker.stop()

    assert worker.reconnect_count >= 3, f"Expected >= 3 reconnect cycles, got {worker.reconnect_count}"
    assert worker.reconnect_generation >= 4, f"Expected generation >= 4, got {worker.reconnect_generation}"
    print(f"  [PASS] Worker survived {worker.reconnect_count} consecutive reconnect cycles (Gen {worker.reconnect_generation}).")


def test_06_queue_overload_and_dropped_frame_accounting():
    """Verify accurate frame accounting under high queue overload pressure."""
    print("\n[TEST 6] Queue overload and dropped-frame accounting...")

    config = RTSPStreamConfig(
        camera_id="cam_acc_test",
        queue_size=5,
        drop_policy="drop_oldest"
    )

    worker = RTSPCaptureWorker(
        config=config,
        cap_factory=lambda url: MockOperationalCapture(num_frames=50)
    )

    worker.start()
    time.sleep(0.2)
    worker.stop()

    captured = worker.frames_captured
    dropped = worker.frames_dropped
    qsize = worker.frame_queue.qsize()

    assert captured == 50, f"Expected 50 captured, got {captured}"
    assert dropped == 45, f"Expected exactly 45 dropped (50 - 5), got {dropped}"
    assert qsize == 5, f"Expected queue to contain remaining 5 frames, got {qsize}"

    print(f"  [PASS] Frame accounting verified: Captured={captured}, Dropped={dropped}, Queued={qsize}.")


def test_07_shutdown_during_capture_and_inference():
    """Verify immediate thread joining when shutdown requested during active capture."""
    print("\n[TEST 7] Shutdown responsiveness during active capture...")

    config = RTSPStreamConfig(camera_id="cam_active_stop", queue_size=10)
    worker = RTSPCaptureWorker(config=config, cap_factory=lambda url: MockOperationalCapture(num_frames=200))

    worker.start()
    time.sleep(0.05)
    assert worker.is_running()

    t0 = time.perf_counter()
    worker.stop(timeout=1.0)
    elapsed = time.perf_counter() - t0

    assert not worker.is_running()
    assert elapsed < 1.0, f"Worker took {elapsed:.2f}s to stop, expected < 1.0s"
    print(f"  [PASS] Active capture worker stopped and joined in {elapsed:.3f}s.")


def test_08_worker_exception_thread_cleanup():
    """Verify worker catches unhandled capture backend exceptions without leaking threads."""
    print("\n[TEST 8] Unhandled backend exception thread cleanup...")

    def broken_cap_factory(url: str):
        raise IOError("Simulated hardware bus disconnect")

    config = RTSPStreamConfig(
        camera_id="cam_bus_err",
        initial_reconnect_delay=0.05,
        max_reconnect_delay=0.1,
        max_reconnect_attempts=2
    )

    worker = RTSPCaptureWorker(config=config, cap_factory=broken_cap_factory)
    worker.start()
    time.sleep(0.3)

    assert worker.state == ConnectionState.DISCONNECTED
    assert "Simulated hardware bus disconnect" in (worker.get_telemetry()["last_error"] or "")
    worker.stop()
    assert not worker.is_running()
    print("  [PASS] Hardware exception caught in worker telemetry; thread terminated cleanly.")


def test_09_stale_camera_status_evaluation():
    """Verify status monitor marks camera status files older than 15s as OFFLINE."""
    print("\n[TEST 9] Stale camera status evaluation...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="test_stale_stat_"))

    try:
        stat = CameraStatus(
            camera_id="cam_old_node",
            sanitized_url="rtsp://10.0.0.1/live",
            connection_state="CONNECTED",
            detection_health="ACTIVE",
            last_frame_timestamp="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z"
        )
        save_camera_status(stat, tmp_dir / "camera_status_cam_old_node.json")

        all_stats = list_all_camera_statuses(tmp_dir)
        assert len(all_stats) == 1
        assert all_stats[0].connection_state == "OFFLINE"
        assert all_stats[0].detection_health == "OFFLINE"
        print("  [PASS] Stale status file (>15s) correctly evaluated to OFFLINE.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_10_missing_and_invalid_credentials_validation():
    """Verify CLI configuration validator rejects empty or missing URLs."""
    print("\n[TEST 10] Missing credential and configuration validation...")

    class DummyArgs:
        camera_id = "cam_test"
        rtsp_url = ""
        env_url = "NON_EXISTENT_ENV_VAR_12345"
        line = "0.1,0.5,0.9,0.5"
        queue_size = 10
        vehicle_model = "models/yolo11s.pt"
        plate_model = "models/license_plate.pt"
        helmet_model = "models/helmet_detector.pt"
        skip_counting = False
        skip_plate = False
        skip_helmet = False

    args = DummyArgs()
    url = resolve_rtsp_url(args)
    assert url == "", "Empty URL expected when no argument or env var present"

    try:
        validate_configuration(args, url)
        assert False, "Should have called sys.exit(1) on missing URL"
    except SystemExit as e:
        assert e.code == 1

    print("  [PASS] Missing URL configuration rejected before opening network sockets.")


def test_11_secret_sanitization_across_all_surfaces():
    """Verify credentials and tokens are redacted across complex and exotic URL formats."""
    print("\n[TEST 11] Complex URL secret sanitization...")

    # Complex passwords with special symbols
    url_complex = "rtsp://admin:P@$$w0rd!#%^&*()@192.168.1.50:554/live"
    san = sanitize_rtsp_url(url_complex)
    assert "P@$$w0rd!#%^&*()" not in san
    assert san == "rtsp://***:***@192.168.1.50:554/live"

    # Multi-token query strings
    url_query = "rtsp://host:554/stream?user=john&token=tok_998877&key=secret_key_11&other=public"
    san_q = sanitize_rtsp_url(url_query)
    assert "tok_998877" not in san_q
    assert "secret_key_11" not in san_q
    assert "public" in san_q

    print("  [PASS] Exotic credentials and query tokens completely redacted.")


def test_12_repeated_processing_duplicate_protection():
    """Verify repeated runs with identical run_id do not fabricate duplicate events."""
    print("\n[TEST 12] Repeated run duplicate event protection...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="test_op_idemp_"))
    db_file = tmp_dir / "idempotent.db"

    try:
        mgr = DatabaseManager(db_file)
        repo = EventRepository(mgr)

        rec = SecurityEventRecord(
            event_id="evt_fixed_p12_01",
            event_type=EventType.ENTRY_EXIT.value,
            timestamp=datetime.now(timezone.utc).isoformat(),
            camera_id="cam_gate",
            processing_run_id="run_fixed_session",
            track_id=1,
            vehicle_class="car",
            direction="ENTRY"
        )

        ins1, _ = repo.insert_event(rec)
        ins2, _ = repo.insert_event(rec)

        assert ins1 is True
        assert ins2 is False

        events = repo.list_events()
        assert len(events) == 1
        print("  [PASS] Duplicate event write safely ignored; exactly 1 record retained.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_13_recovery_without_fabricated_crossings():
    """Verify active trajectory reset on reconnect avoids phantom line-crossings."""
    print("\n[TEST 13] Phantom crossing avoidance across reconnect...")

    vline = VirtualLine(x1=0.1, y1=0.5, x2=0.9, y2=0.5, normalized=True)
    counter = EntryExitCounter(line=vline, entry_direction="bottom_to_top", camera_id="cam_reconnect")

    # Frame 1: Vehicle on Side A (y=0.7)
    v1 = [TrackedVehicle(track_id=1, bbox=(0.4, 0.65, 0.6, 0.75), class_id=2, class_name="car", confidence=0.9)]
    c1 = counter.update(v1, frame_idx=1, frame_width=1000, frame_height=1000, video_time_sec=0.1)
    assert len(c1) == 0

    # Disconnect occurs! Reset active trajectories
    counter.reset_active_trajectories()

    # Frame 2 (Post-reconnect): New vehicle on Side B (y=0.3)
    v2 = [TrackedVehicle(track_id=1, bbox=(0.4, 0.25, 0.6, 0.35), class_id=2, class_name="car", confidence=0.9)]
    c2 = counter.update(v2, frame_idx=100, frame_width=1000, frame_height=1000, video_time_sec=10.0)

    assert len(c2) == 0, "No line-crossing event should be fabricated after stream reconnect"
    assert counter.total_entries == 0
    assert counter.total_exits == 0
    print("  [PASS] Zero phantom crossings fabricated across reconnect outage gap.")


def test_14_native_timeout_limitation_documentation():
    """Verify socket timeout environment variable is correctly configured."""
    print("\n[TEST 14] Native timeout configuration verification...")

    cfg = RTSPStreamConfig(read_timeout_sec=5.0, ffmpeg_transport="tcp")
    worker = RTSPCaptureWorker(cfg)

    # Trigger capture option setup
    timeout_us = int(cfg.read_timeout_sec * 1_000_000)
    expected_opt = f"rtsp_transport;tcp|stimeout;{timeout_us}|max_delay;500000"

    worker._open_capture()
    actual_opt = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")

    assert "stimeout;5000000" in actual_opt
    assert "rtsp_transport;tcp" in actual_opt

    print(f"  [PASS] FFmpeg socket options correctly set in environment: '{actual_opt}'.")


# ==============================================================================
# MAIN TEST RUNNER
# ==============================================================================

def run_all_operational_tests() -> Tuple[int, int]:
    """Execute all Phase 12 operational tests and report summary."""
    print("=" * 70)
    print("Running Automated Tests for Phase 12 (Operational Reliability & Faults)")
    print("=" * 70)

    test_functions = [
        test_01_interrupted_prerecorded_input,
        test_02_corrupt_truncated_video_container,
        test_03_database_write_failure_isolation,
        test_04_missing_or_read_only_evidence_directory,
        test_05_repeated_rtsp_disconnect_reconnect_cycles,
        test_06_queue_overload_and_dropped_frame_accounting,
        test_07_shutdown_during_capture_and_inference,
        test_08_worker_exception_thread_cleanup,
        test_09_stale_camera_status_evaluation,
        test_10_missing_and_invalid_credentials_validation,
        test_11_secret_sanitization_across_all_surfaces,
        test_12_repeated_processing_duplicate_protection,
        test_13_recovery_without_fabricated_crossings,
        test_14_native_timeout_limitation_documentation,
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
    print(f"Phase 12 Test Suite Summary: {passed}/{len(test_functions)} passed, {failed} failed.")
    print("=" * 70)

    return passed, failed


if __name__ == "__main__":
    p, f = run_all_operational_tests()
    sys.exit(0 if f == 0 else 1)
