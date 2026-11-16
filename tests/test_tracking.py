"""
test_tracking.py - Automated Unit & Integration Tests for ByteTrack Vehicle Tracking
Tests:
- Empty detection frames
- Valid detection results
- Track ID assignment & types
- Consecutive frame tracking continuity
- Resetting tracking state between video sequences
- Graceful handling of invalid inputs (None, empty array, non-existent paths)
- Video feed tracking evaluation on sample_feed.mp4
"""

from pathlib import Path
import sys

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from tracking.vehicle_tracker import VehicleTracker, TrackedVehicle


MODEL_PATH = Path("models/yolo11s.pt")
SAMPLE_IMG_PATH = Path("data/test_images/bus.jpg")
SAMPLE_VID_PATH = Path("data/test_videos/sample_feed.mp4")


def test_empty_detection_frames(tracker: VehicleTracker):
    """Verify that frames with no vehicles return empty lists without error."""
    print("\n[TEST] 1. Empty detection frame (blank image)...")
    tracker.reset()
    black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = tracker.track(black_frame, persist=True)

    assert isinstance(results, list), "Expected results to be a list"
    assert len(results) == 0, f"Expected 0 detections on blank frame, got {len(results)}"
    assert len(tracker.active_track_ids) == 0, "active_track_ids should be empty"
    print("  [PASS] Empty frame returned 0 detections cleanly.")


def test_valid_detection_results(tracker: VehicleTracker):
    """Verify that a valid frame yields structured TrackedVehicle objects."""
    print("\n[TEST] 2. Valid detection results on sample image...")
    tracker.reset()
    assert SAMPLE_IMG_PATH.is_file(), f"Missing sample image at {SAMPLE_IMG_PATH}"
    img = cv2.imread(str(SAMPLE_IMG_PATH))
    assert img is not None, "Failed to decode sample image"

    results = tracker.track(img, persist=True)
    assert len(results) > 0, "Expected at least 1 vehicle detection on sample image"

    for det in results:
        assert isinstance(det, TrackedVehicle), "Detection should be a TrackedVehicle instance"
        assert len(det.bbox) == 4, f"Invalid bbox format: {det.bbox}"
        assert det.class_id in tracker.target_classes, f"Class ID {det.class_id} not in target classes"
        assert det.class_name in tracker.target_classes.values(), f"Invalid class name: {det.class_name}"
        assert 0.0 <= det.confidence <= 1.0, f"Confidence {det.confidence} out of range [0, 1]"

    print(f"  [PASS] Successfully detected {len(results)} vehicle(s) with valid schema.")


def test_track_id_availability(tracker: VehicleTracker):
    """Verify that ByteTrack assigns an integer track ID to persistent detections."""
    print("\n[TEST] 3. Track ID availability...")
    img = cv2.imread(str(SAMPLE_IMG_PATH))
    # Run consecutive calls to ensure track association is established
    results = tracker.track(img, persist=True)

    has_track_id = any(det.track_id is not None for det in results)
    assert has_track_id, "Expected ByteTrack to assign at least one track ID"

    for det in results:
        if det.track_id is not None:
            assert isinstance(det.track_id, int), f"Track ID must be int, got {type(det.track_id)}"
            assert det.track_id > 0, f"Track ID must be positive, got {det.track_id}"
            print(f"  Found Track ID: #{det.track_id} for class '{det.class_name}' (conf: {det.confidence:.2f})")

    print("  [PASS] Track ID assignment verified.")


def test_consecutive_frames_continuity(tracker: VehicleTracker):
    """Verify ID stability across consecutive identical/slightly jittered frames."""
    print("\n[TEST] 4. Consecutive frames tracking continuity...")
    img = cv2.imread(str(SAMPLE_IMG_PATH))
    tracker.reset()

    first_results = tracker.track(img, persist=True)
    assert len(first_results) > 0, "Need at least 1 detection to test continuity"
    initial_id = first_results[0].track_id

    consecutive_matches = 0
    test_steps = 10
    for step in range(1, test_steps + 1):
        # Slightly jitter image to simulate small temporal motion
        shift_x = step % 3
        shifted = np.roll(img, shift_x, axis=1)
        step_results = tracker.track(shifted, persist=True)

        if len(step_results) > 0 and step_results[0].track_id == initial_id:
            consecutive_matches += 1

    continuity_rate = consecutive_matches / test_steps
    print(f"  Continuity over {test_steps} consecutive steps: {consecutive_matches}/{test_steps} ({continuity_rate * 100:.1f}%)")
    assert continuity_rate >= 0.8, f"Continuity rate ({continuity_rate:.2f}) fell below 80% threshold"
    print(f"  [PASS] Track ID #{initial_id} maintained across consecutive frames.")


def test_reset_state_between_videos(tracker: VehicleTracker):
    """Verify that tracker.reset() clears active and seen track ID history."""
    print("\n[TEST] 5. Resetting state between video sequences...")
    img = cv2.imread(str(SAMPLE_IMG_PATH))
    tracker.track(img, persist=True)

    assert tracker.frame_count > 0, "frame_count should be > 0"
    assert len(tracker.all_seen_track_ids) > 0, "Seen track IDs should not be empty"

    tracker.reset()

    assert tracker.frame_count == 0, f"Expected frame_count == 0, got {tracker.frame_count}"
    assert len(tracker.active_track_ids) == 0, "active_track_ids must be empty after reset"
    assert len(tracker.all_seen_track_ids) == 0, "all_seen_track_ids must be empty after reset"
    print("  [PASS] Tracker state successfully reset.")


def test_invalid_input_handling(tracker: VehicleTracker):
    """Verify graceful error handling for malformed or missing inputs."""
    print("\n[TEST] 6. Graceful handling of invalid inputs...")

    # None input
    try:
        tracker.track(None)
        assert False, "Should have raised ValueError on None"
    except ValueError:
        pass

    # Empty numpy array
    try:
        tracker.track(np.zeros((0,), dtype=np.uint8))
        assert False, "Should have raised ValueError on empty array"
    except ValueError:
        pass

    # 2D array instead of 3D image
    try:
        tracker.track(np.zeros((100, 100), dtype=np.uint8))
        assert False, "Should have raised ValueError on 2D array"
    except ValueError:
        pass

    # Non-existent file path
    try:
        tracker.track("data/non_existent_image_123.jpg")
        assert False, "Should have raised FileNotFoundError on missing file"
    except FileNotFoundError:
        pass

    print("  [PASS] All invalid input conditions handled gracefully.")


def test_sample_video_tracking(tracker: VehicleTracker):
    """Evaluate real ByteTrack tracking on sample_feed.mp4."""
    print("\n[TEST] 7. Video feed tracking evaluation on sample_feed.mp4...")
    if not SAMPLE_VID_PATH.is_file():
        print(f"  [SKIP] Video file {SAMPLE_VID_PATH} not found.")
        return

    cap = cv2.VideoCapture(str(SAMPLE_VID_PATH))
    assert cap.isOpened(), f"Could not open {SAMPLE_VID_PATH}"

    tracker.reset()
    frame_idx = 0
    frame_track_ids = []

    while frame_idx < 30:  # Evaluate first 30 frames
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frame_idx += 1
        results = tracker.track(frame, persist=True)
        current_ids = [d.track_id for d in results if d.track_id is not None]
        frame_track_ids.append(current_ids)

    cap.release()

    total_evaluated = len(frame_track_ids)
    assert total_evaluated > 0, "No frames could be evaluated"

    # Check track ID consistency across frames
    primary_id_appearances = 0
    common_id = None
    if frame_track_ids[0]:
        common_id = frame_track_ids[0][0]
        for ids in frame_track_ids:
            if common_id in ids:
                primary_id_appearances += 1

    appearance_rate = primary_id_appearances / total_evaluated if total_evaluated > 0 else 0
    print(f"  Processed {total_evaluated} frames from sample_feed.mp4.")
    print(f"  Primary Track ID #{common_id} appeared in {primary_id_appearances}/{total_evaluated} frames ({appearance_rate * 100:.1f}%).")
    print(f"  Unique track IDs observed across 30 frames: {tracker.all_seen_track_ids}")

    assert appearance_rate >= 0.8, f"Tracking consistency ({appearance_rate:.2f}) below expected 80%"
    print(f"  [PASS] Tracking verified on video feed with {appearance_rate * 100:.1f}% ID continuity.")


def run_all_tests():
    print("=" * 65)
    print(" CampusSecurityAI - ByteTrack Vehicle Tracking Test Suite")
    print("=" * 65)

    assert MODEL_PATH.is_file(), f"Missing model weights at {MODEL_PATH}"
    tracker = VehicleTracker(model_path=str(MODEL_PATH), conf_threshold=0.25)
    print(f"Inference Device: {tracker.device_name} (device='{tracker.device}')")

    test_empty_detection_frames(tracker)
    test_valid_detection_results(tracker)
    test_track_id_availability(tracker)
    test_consecutive_frames_continuity(tracker)
    test_reset_state_between_videos(tracker)
    test_invalid_input_handling(tracker)
    test_sample_video_tracking(tracker)

    print("\n" + "=" * 65)
    print(">> All Tracking Test Cases PASSED.")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(run_all_tests())
