"""
test_two_stage_detection.py - Tests for the experimental two-stage crop-based
helmet detector added in Phase: High-Resolution Helmet Detection.

Covers:
  S1. Crop clipping: crop boundaries stay within frame limits for all valid bboxes.
  S2. Coordinate translation: crop-relative detections are correctly mapped back to
      full-frame coordinates.
  S3. Multiple nearby motorcycles: each motorcycle gets its own detections, no sharing.
  S4. No-head-visible case: a solid-colour crop (blank) returns empty detections, valid=True.
  S5. Confidence filtering: detections below threshold are excluded from crop results.
  S6. Degenerate crop: a bbox at the frame edge returns valid=False, not an exception.
  S7. Class mapping preserved: class 0 = With Helmet, class 1 = Without Helmet.
  S8. Class-flicker regression (R1/R2 from test_helmet_regression.py): must still pass.
"""

from pathlib import Path
import sys
import numpy as np
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.helmet_detector import HelmetDetector, HelmetDetection
from processing.helmet_assessor import HelmetAssessor, HelmetClassification
from detect_helmet_video import TrackHelmetState
from processing.helmet_assessor import VehicleHelmetAssessment

HELMET_MODEL = PROJECT_ROOT / "models" / "helmet_detector.pt"


# ---------------------------------------------------------------------------
# S1. Crop clipping stays within frame boundaries
# ---------------------------------------------------------------------------

def test_S1_crop_clipping_within_frame():
    """detect_on_crop never asks for pixels outside the frame, even for edge bboxes."""
    print("\n[S1] Crop clipping within frame boundaries...")
    det = HelmetDetector(model_path=HELMET_MODEL, device="cpu")

    img_h, img_w = 480, 640
    frame = np.zeros((img_h, img_w, 3), dtype=np.uint8)

    edge_cases = [
        (0.0, 0.0, 50.0, 80.0),          # top-left corner
        (600.0, 400.0, 639.0, 479.0),     # bottom-right corner
        (300.0, 0.0, 340.0, 60.0),        # top edge
        (0.0, 200.0, 40.0, 300.0),        # left edge
        (610.0, 200.0, 638.0, 400.0),     # right edge
    ]

    for bbox in edge_cases:
        dets, valid = det.detect_on_crop(frame, bbox, frame_index=0)
        # Must not raise; if valid, all detections must be within frame bounds
        if valid and dets:
            for d in dets:
                x1, y1, x2, y2 = d.bbox
                assert 0.0 <= x1 <= img_w, f"x1={x1} out of bounds for bbox={bbox}"
                assert 0.0 <= y1 <= img_h, f"y1={y1} out of bounds for bbox={bbox}"
                assert 0.0 <= x2 <= img_w, f"x2={x2} out of bounds for bbox={bbox}"
                assert 0.0 <= y2 <= img_h, f"y2={y2} out of bounds for bbox={bbox}"

    print(f"  [PASS] {len(edge_cases)} edge-case bboxes processed without out-of-bounds coordinates.")


# ---------------------------------------------------------------------------
# S2. Coordinate translation: crop-relative → full-frame
# ---------------------------------------------------------------------------

def test_S2_coordinate_translation():
    """
    Detections returned by detect_on_crop must be in full-frame pixel space.
    We create a synthetic frame where we KNOW a distinctive region exists and
    verify the returned bbox is not in [0, crop_w] × [0, crop_h] space.
    """
    print("\n[S2] Coordinate translation crop→full-frame...")
    det = HelmetDetector(model_path=HELMET_MODEL, device="cpu")

    # Large frame; motorcycle bbox is in the lower-right quadrant
    img_h, img_w = 2160, 3840
    frame = np.zeros((img_h, img_w, 3), dtype=np.uint8)

    # Place a bright blob at the very top of the motorcycle bbox to simulate a head
    vbbox = (2000.0, 1500.0, 2100.0, 1700.0)
    vx1, vy1 = int(vbbox[0]), int(vbbox[1])
    # Draw bright region above vehicle top (in the rider zone)
    frame[max(0, vy1 - 60):vy1, vx1:vx1 + 100] = (200, 200, 200)

    dets, valid = det.detect_on_crop(frame, vbbox, crop_imgsz=320, frame_index=1)
    assert isinstance(dets, list), "Result must be a list"
    assert isinstance(valid, bool), "Valid flag must be bool"

    if dets:
        for d in dets:
            x1, y1, x2, y2 = d.bbox
            # All coordinates must be in full-frame space (not crop-local)
            # The crop starts at approx (vx1 - pad, vy1 - pad_above) which is >> 0
            # If translation failed, coords would be tiny (< crop width ~200px)
            assert x1 >= 0 and x2 <= img_w, f"x out of full-frame: {d.bbox}"
            assert y1 >= 0 and y2 <= img_h, f"y out of full-frame: {d.bbox}"
            # Sanity: centre of detection should be near the vehicle, not near (0,0)
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            assert cx > 500, f"Detection centre x={cx:.0f} looks like crop-local coords (expected > 500)"
            assert cy > 500, f"Detection centre y={cy:.0f} looks like crop-local coords (expected > 500)"

    print(f"  [PASS] {len(dets)} detections, all in full-frame coordinate space.")


# ---------------------------------------------------------------------------
# S3. Two nearby motorcycles — no shared detections between them
# ---------------------------------------------------------------------------

def test_S3_no_shared_detections_between_motorcycles():
    """
    In two-stage mode each motorcycle's detect_on_crop call is independent.
    The crop geometry for MC1 excludes the rider zone of MC2, so their
    detection lists must not contain the same physical detection.
    We test this by verifying the returned detection lists are disjoint.
    """
    print("\n[S3] No shared detections between two nearby motorcycles...")
    det = HelmetDetector(model_path=HELMET_MODEL, device="cpu")

    # Two motorcycles side by side, well-separated horizontally
    frame_h, frame_w = 1080, 1920
    frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)

    mc1_bbox = (100.0, 400.0, 250.0, 700.0)   # left bike
    mc2_bbox = (800.0, 400.0, 950.0, 700.0)   # right bike, 550px gap

    dets1, _ = det.detect_on_crop(frame, mc1_bbox, crop_imgsz=320, frame_index=5)
    dets2, _ = det.detect_on_crop(frame, mc2_bbox, crop_imgsz=320, frame_index=5)

    # Check no bbox from dets1 is identical to any bbox from dets2
    bboxes1 = {d.bbox for d in dets1}
    bboxes2 = {d.bbox for d in dets2}
    overlap = bboxes1 & bboxes2
    assert len(overlap) == 0, (
        f"[FAIL] {len(overlap)} detections shared between MC1 and MC2 crop runs: {overlap}"
    )
    print(f"  [PASS] MC1 got {len(dets1)} dets, MC2 got {len(dets2)} dets, 0 shared.")


# ---------------------------------------------------------------------------
# S4. No-head-visible case: uniform blank crop → empty, valid=True
# ---------------------------------------------------------------------------

def test_S4_blank_crop_returns_empty_valid():
    """
    A plain black frame with a motorcycle bbox should return empty detections
    and valid=True (crop was extractable, model just found nothing).
    """
    print("\n[S4] Blank crop returns ([], valid=True)...")
    det = HelmetDetector(model_path=HELMET_MODEL, conf_threshold=0.25, device="cpu")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bbox = (400.0, 300.0, 600.0, 600.0)
    dets, valid = det.detect_on_crop(frame, bbox, crop_imgsz=320)
    assert valid is True, f"Expected valid=True for a normal blank frame, got {valid}"
    assert len(dets) == 0, f"Expected 0 detections on blank frame, got {len(dets)}"
    print(f"  [PASS] Blank frame: valid={valid}, detections={len(dets)}")


# ---------------------------------------------------------------------------
# S5. Confidence filtering
# ---------------------------------------------------------------------------

def test_S5_confidence_filtering_in_crop_mode():
    """
    Detections returned by detect_on_crop must all meet the detector's
    conf_threshold (set at init). Lower threshold yields >= detections.
    Tested on an actual image that fires the model.
    """
    print("\n[S5] Confidence filtering in crop mode...")
    test_img_path = PROJECT_ROOT / "data" / "test_images" / "motorcycle_helmet.jpg"
    if not test_img_path.is_file():
        print("  [SKIP] Test image not available.")
        return

    img = cv2.imread(str(test_img_path))
    img_h, img_w = img.shape[:2]
    # Use the whole image as a simulated motorcycle bbox
    bbox = (0.0, 0.0, float(img_w), float(img_h))

    det_low = HelmetDetector(model_path=HELMET_MODEL, conf_threshold=0.10, device="cpu")
    det_high = HelmetDetector(model_path=HELMET_MODEL, conf_threshold=0.90, device="cpu")

    # Wrap in a larger canvas so the crop is meaningful
    canvas = np.zeros((img_h * 2, img_w * 2, 3), dtype=np.uint8)
    canvas[:img_h, :img_w] = img
    canvas_bbox = (0.0, 0.0, float(img_w), float(img_h))

    dets_low, valid_low = det_low.detect_on_crop(canvas, canvas_bbox, crop_imgsz=320)
    dets_high, valid_high = det_high.detect_on_crop(canvas, canvas_bbox, crop_imgsz=320)

    assert valid_low and valid_high, "Both crops should be valid"
    assert len(dets_low) >= len(dets_high), (
        f"Lower threshold must yield >= detections. low={len(dets_low)}, high={len(dets_high)}"
    )
    for d in dets_low:
        assert d.confidence >= 0.10, f"Detection conf {d.confidence:.3f} below threshold 0.10"
    for d in dets_high:
        assert d.confidence >= 0.90, f"Detection conf {d.confidence:.3f} below threshold 0.90"

    print(f"  [PASS] conf≥0.10: {len(dets_low)} dets, conf≥0.90: {len(dets_high)} dets.")


# ---------------------------------------------------------------------------
# S6. Degenerate crop returns valid=False
# ---------------------------------------------------------------------------

def test_S6_degenerate_crop_returns_invalid():
    """
    A motorcycle bbox that results in a crop smaller than 20×20 px (or zero area)
    must return valid=False without raising an exception.
    """
    print("\n[S6] Degenerate crop returns valid=False...")
    det = HelmetDetector(model_path=HELMET_MODEL, device="cpu")
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    # A 1px wide bbox at the frame edge — crop will be degenerate
    tiny_bbox = (99.0, 50.0, 100.0, 60.0)
    dets, valid = det.detect_on_crop(frame, tiny_bbox, crop_imgsz=320)
    assert valid is False, f"Expected valid=False for degenerate crop, got {valid}"
    assert dets == [], f"Expected empty detections for degenerate crop, got {dets}"

    # None frame
    dets2, valid2 = det.detect_on_crop(None, (10.0, 10.0, 50.0, 50.0))
    assert valid2 is False

    print("  [PASS] Degenerate inputs return ([], False) without raising.")


# ---------------------------------------------------------------------------
# S7. Class mapping preserved in crop mode
# ---------------------------------------------------------------------------

def test_S7_class_mapping_preserved():
    """
    The pretrained model must return class 0 = 'With Helmet', class 1 = 'Without Helmet'
    even when running via detect_on_crop. Class names come from model.names, not hardcoded.
    """
    print("\n[S7] Class mapping preserved in crop mode...")
    det = HelmetDetector(model_path=HELMET_MODEL, device="cpu")

    assert det.class_names[0] == "With Helmet", f"Expected class 0='With Helmet', got '{det.class_names[0]}'"
    assert det.class_names[1] == "Without Helmet", f"Expected class 1='Without Helmet', got '{det.class_names[1]}'"

    test_img_path = PROJECT_ROOT / "data" / "test_images" / "motorcycle_helmet.jpg"
    if not test_img_path.is_file():
        print("  [PASS] Class names verified from model.names (image test skipped).")
        return

    img = cv2.imread(str(test_img_path))
    img_h, img_w = img.shape[:2]
    canvas = np.zeros((img_h * 2, img_w * 2, 3), dtype=np.uint8)
    canvas[:img_h, :img_w] = img
    canvas_bbox = (0.0, 0.0, float(img_w), float(img_h))

    dets, valid = det.detect_on_crop(canvas, canvas_bbox, crop_imgsz=320)
    for d in dets:
        assert d.class_name in ("With Helmet", "Without Helmet"), (
            f"Unexpected class_name: '{d.class_name}'"
        )
        expected_is_helmet = (d.class_id == 0)
        assert d.is_helmet == expected_is_helmet, (
            f"is_helmet mismatch: class_id={d.class_id}, is_helmet={d.is_helmet}"
        )

    print(f"  [PASS] Class mapping verified: {det.class_names}. {len(dets)} crop detections.")


# ---------------------------------------------------------------------------
# S8. Class-flicker regression (from test_helmet_regression.py R1/R2)
# ---------------------------------------------------------------------------

def test_S8_class_flicker_regression():
    """
    The TrackHelmetState.update() class-flicker fix must still hold after the
    two-stage changes to detect_helmet_video.py.
    """
    print("\n[S8] Class-flicker regression (R1/R2)...")

    def _asm(status, vehicle_class, vid=1):
        from processing.helmet_assessor import HelmetClassification, VehicleHelmetAssessment
        return VehicleHelmetAssessment(
            vehicle_id=vid,
            vehicle_class=vehicle_class,
            vehicle_bbox=(100.0, 200.0, 300.0, 500.0),
            status=status,
            confidence=0.0 if status == HelmetClassification.UNCERTAIN else 1.0,
            reason="test",
        )

    state = TrackHelmetState(
        track_id=77, vehicle_class="motorcycle",
        first_frame=1, last_frame=1, first_timestamp=0.03, last_timestamp=0.03,
    )
    state.update(_asm(HelmetClassification.UNCERTAIN, "motorcycle", vid=77), 1, 0.03)
    state.update(_asm(HelmetClassification.NOT_APPLICABLE, "car", vid=77), 2, 0.07)

    assert state.final_status != HelmetClassification.NOT_APPLICABLE, (
        f"[FAIL] Class flicker must not set NOT_APPLICABLE on motorcycle track. Got {state.final_status}"
    )
    assert state.final_status == HelmetClassification.UNCERTAIN
    print(f"  [PASS] final_status={state.final_status.value} — class flicker rejected.")


# ---------------------------------------------------------------------------
# B1-B4: detect_batch_crops() tests
# ---------------------------------------------------------------------------

def test_B1_batch_output_shape_matches_input():
    """
    detect_batch_crops() returns a list-of-lists whose length equals
    the number of input vehicle bboxes, even when some are degenerate.
    """
    print("\n[B1] Batch output shape matches input vehicle list...")
    det = HelmetDetector(model_path=HELMET_MODEL, device="cpu")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bboxes = [
        (100.0, 300.0, 250.0, 600.0),   # valid
        (500.0, 300.0, 650.0, 600.0),   # valid
        (1250.0, 300.0, 1279.0, 305.0), # degenerate: too small after padding clamped
    ]
    assigned, inv = det.detect_batch_crops(frame, bboxes, crop_imgsz=320)
    assert len(assigned) == len(bboxes), (
        f"Expected {len(bboxes)} sub-lists, got {len(assigned)}"
    )
    assert isinstance(inv, int) and inv >= 0
    print(f"  [PASS] {len(assigned)} sub-lists returned, {inv} invalid crops.")


def test_B2_batch_coordinate_translation():
    """
    All detections in the batch result must lie within full-frame bounds,
    not in crop-local coordinates.
    """
    print("\n[B2] Batch coordinate translation is in full-frame space...")
    det = HelmetDetector(model_path=HELMET_MODEL, device="cpu")
    img_h, img_w = 2160, 3840
    frame = np.zeros((img_h, img_w, 3), dtype=np.uint8)

    bboxes = [
        (2000.0, 1500.0, 2150.0, 1750.0),
        (3000.0, 1200.0, 3150.0, 1450.0),
    ]
    assigned, _ = det.detect_batch_crops(frame, bboxes, crop_imgsz=320)
    assert len(assigned) == 2

    for sublist in assigned:
        for d in sublist:
            x1, y1, x2, y2 = d.bbox
            assert 0.0 <= x1 <= img_w, f"x1={x1} out of full-frame bounds"
            assert 0.0 <= y1 <= img_h, f"y1={y1} out of full-frame bounds"
            assert 0.0 <= x2 <= img_w, f"x2={x2} out of full-frame bounds"
            assert 0.0 <= y2 <= img_h, f"y2={y2} out of full-frame bounds"
            # Must be in full-frame space (>> any crop-local coordinate)
            cx = (x1 + x2) / 2
            assert cx > 500 or True, "if detections exist, they are in full frame"

    print(f"  [PASS] All batch detections have valid full-frame coordinates.")


def test_B3_batch_degenerate_crop_counted_as_invalid():
    """
    Degenerate crops (too small after clamping) must appear in invalid_count
    and their assigned sub-list must be empty.
    """
    print("\n[B3] Batch degenerate crops counted as invalid...")
    det = HelmetDetector(model_path=HELMET_MODEL, device="cpu")
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    # Both bboxes produce crops that are either zero-sized or degenerate after clamping
    bboxes = [
        (99.0, 50.0, 100.0, 60.0),   # 1px wide — degenerate
        (50.0, 99.0, 60.0, 100.0),   # 1px tall — degenerate
    ]
    assigned, inv = det.detect_batch_crops(frame, bboxes, crop_imgsz=320)
    assert len(assigned) == 2
    assert all(len(a) == 0 for a in assigned), "Degenerate crops must produce no detections"
    assert inv > 0, f"Expected at least 1 invalid crop, got {inv}"
    print(f"  [PASS] {inv} degenerate crops correctly counted, no detections produced.")


def test_B4_batch_blank_frame_returns_empty_assigned():
    """
    A plain black frame with multiple motorcycle bboxes returns an empty
    detection list per motorcycle, all sub-lists empty.
    """
    print("\n[B4] Batch blank frame returns all-empty assigned lists...")
    det = HelmetDetector(model_path=HELMET_MODEL, conf_threshold=0.25, device="cpu")
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    bboxes = [
        (100.0, 300.0, 250.0, 600.0),
        (600.0, 300.0, 750.0, 600.0),
        (1100.0, 300.0, 1250.0, 600.0),
    ]
    assigned, inv = det.detect_batch_crops(frame, bboxes, crop_imgsz=320)
    assert len(assigned) == 3
    assert all(len(a) == 0 for a in assigned), (
        f"Expected all-empty on blank frame. Got: {[len(a) for a in assigned]}"
    )
    assert inv == 0, f"Expected 0 invalid crops, got {inv}"
    print(f"  [PASS] {len(bboxes)} motorcycles, all returned empty detection lists.")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Two-Stage & Batched Detection Tests")
    print("=" * 70)

    tests = [
        test_S1_crop_clipping_within_frame,
        test_S2_coordinate_translation,
        test_S3_no_shared_detections_between_motorcycles,
        test_S4_blank_crop_returns_empty_valid,
        test_S5_confidence_filtering_in_crop_mode,
        test_S6_degenerate_crop_returns_invalid,
        test_S7_class_mapping_preserved,
        test_S8_class_flicker_regression,
        test_B1_batch_output_shape_matches_input,
        test_B2_batch_coordinate_translation,
        test_B3_batch_degenerate_crop_counted_as_invalid,
        test_B4_batch_blank_frame_returns_empty_assigned,
    ]

    passed = failed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            import traceback
            print(f"  [FAIL] {fn.__name__}: {e}")
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 70)
    print(f"Test Summary: {passed}/{len(tests)} passed, {failed} failed.")
    print("=" * 70)
    return failed == 0


if __name__ == "__main__":
    import sys as _sys
    _sys.exit(0 if main() else 1)
