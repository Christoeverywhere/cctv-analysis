"""
test_helmet_detection.py - Automated Unit & Integration Tests for Phase 6
Covers:
1. Missing model weights handling
2. Invalid image inputs handling
3. Invalid or empty video frames handling
4. Bounding-box clipping to frame boundaries
5. Correct mapping of verified model class IDs
6. Confidence-threshold filtering
7. CPU fallback capability
8. Helmet detection result structure
9. Conservative handling of uncertain or ambiguous detections
10. Rider/helmet association edge cases
11. Annotated output generation
12. Video tracking pipeline integration and CSV generation
"""

from pathlib import Path
import shutil
import sys
import cv2
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.helmet_detector import HelmetDetector, HelmetDetection
from processing.helmet_assessor import (
    HelmetAssessor,
    HelmetClassification,
    VehicleHelmetAssessment
)
from test_helmet_detection import run_standalone_test
from detect_helmet_video import process_video_helmets


HELMET_MODEL_PATH = PROJECT_ROOT / "models" / "helmet_detector.pt"
VEHICLE_MODEL_PATH = PROJECT_ROOT / "models" / "yolo11s.pt"
HELMET_IMG_PATH = PROJECT_ROOT / "data" / "test_images" / "motorcycle_helmet.jpg"
NO_HELMET_IMG_PATH = PROJECT_ROOT / "data" / "test_images" / "motorcycle_no_helmet.jpg"
SAMPLE_VIDEO_PATH = PROJECT_ROOT / "data" / "test_videos" / "sample_feed.mp4"
TMP_TEST_DIR = PROJECT_ROOT / "outputs" / "test_helmet_tmp"


def test_1_missing_model_weights():
    """Verify that initializing detector with non-existent weights raises FileNotFoundError."""
    print("\n[TEST 1] Missing model weights error handling...")
    fake_path = PROJECT_ROOT / "models" / "non_existent_weights_999.pt"
    try:
        HelmetDetector(model_path=fake_path)
        assert False, "Expected FileNotFoundError when loading non-existent model weights"
    except FileNotFoundError as e:
        print(f"  [PASS] Correctly raised FileNotFoundError: {e}")


def test_2_invalid_image_inputs():
    """Verify detector handles None, empty numpy arrays, and non-existent file paths gracefully."""
    print("\n[TEST 2] Detector handling of invalid image inputs...")
    detector = HelmetDetector(model_path=HELMET_MODEL_PATH)

    # 1. Non-existent file path
    try:
        detector.detect("data/test_images/non_existent_img_12345.jpg")
        assert False, "Expected FileNotFoundError for missing image file"
    except FileNotFoundError:
        pass

    # 2. Empty numpy array
    try:
        detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))
        assert False, "Expected ValueError for empty numpy array"
    except ValueError:
        pass

    # 3. None input
    try:
        detector.detect(None)
        assert False, "Expected TypeError for None input"
    except (TypeError, ValueError):
        pass

    print("  [PASS] Invalid detector image inputs rejected with proper exceptions.")


def test_3_invalid_or_empty_frames():
    """Verify crop and frame annotation gracefully handle empty, None, and degenerate arrays."""
    print("\n[TEST 3] Handling of invalid or empty video frames...")
    detector = HelmetDetector(model_path=HELMET_MODEL_PATH)
    fake_det = HelmetDetection(
        bbox=(10.0, 10.0, 50.0, 50.0),
        confidence=0.85,
        class_id=0,
        class_name="With Helmet"
    )

    # Empty frame crop
    crop_empty = detector.crop_detection(np.zeros((0, 0, 3), dtype=np.uint8), fake_det)
    assert crop_empty is None, "Expected None crop for empty frame"

    # None frame crop
    crop_none = detector.crop_detection(None, fake_det)
    assert crop_none is None, "Expected None crop for None frame"

    print("  [PASS] Empty and invalid frames handled gracefully without exceptions.")


def test_4_bounding_box_clipping():
    """Verify detector strictly clips bounding boxes to frame boundaries [0, w] and [0, h]."""
    print("\n[TEST 4] Bounding-box boundary clipping...")
    detector = HelmetDetector(model_path=HELMET_MODEL_PATH)
    assert HELMET_IMG_PATH.is_file(), f"Missing {HELMET_IMG_PATH}"
    img = cv2.imread(str(HELMET_IMG_PATH))
    h, w = img.shape[:2]

    detections = detector.detect(img)
    assert len(detections) > 0, "Expected at least 1 helmet detection on test image"

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        assert 0.0 <= x1 <= w, f"x1 {x1} out of bounds [0, {w}]"
        assert 0.0 <= y1 <= h, f"y1 {y1} out of bounds [0, {h}]"
        assert 0.0 <= x2 <= w, f"x2 {x2} out of bounds [0, {w}]"
        assert 0.0 <= y2 <= h, f"y2 {y2} out of bounds [0, {h}]"

    print(f"  [PASS] All {len(detections)} bounding boxes clipped to frame dimensions {w}x{h}.")


def test_5_correct_mapping_model_class_ids():
    """Verify exact mapping of actual model class IDs (0 -> 'With Helmet', 1 -> 'Without Helmet')."""
    print("\n[TEST 5] Correct mapping of verified model class IDs...")
    detector = HelmetDetector(model_path=HELMET_MODEL_PATH)

    assert 0 in detector.class_names, "Missing class ID 0 in model"
    assert 1 in detector.class_names, "Missing class ID 1 in model"

    assert detector.class_names[0] == "With Helmet", f"Unexpected class 0: {detector.class_names[0]}"
    assert detector.class_names[1] == "Without Helmet", f"Unexpected class 1: {detector.class_names[1]}"

    print(f"  [PASS] Model class IDs verified: {detector.class_names}")


def test_6_confidence_threshold_handling():
    """Verify detector filters out detections below specified confidence threshold."""
    print("\n[TEST 6] Confidence-threshold handling...")
    # Low threshold: detects helmets
    det_low = HelmetDetector(model_path=HELMET_MODEL_PATH, conf_threshold=0.10)
    res_low = det_low.detect(str(HELMET_IMG_PATH))

    # Extreme threshold (0.99): should return empty
    det_high = HelmetDetector(model_path=HELMET_MODEL_PATH, conf_threshold=0.99)
    res_high = det_high.detect(str(HELMET_IMG_PATH))

    assert len(res_low) >= len(res_high), "Lower threshold should yield at least as many detections"
    assert len(res_high) == 0, f"Expected 0 detections at 0.99 conf, got {len(res_high)}"

    for d in res_low:
        assert d.confidence >= 0.10, f"Detection conf {d.confidence} below threshold 0.10"

    print(f"  [PASS] Confidence filtering verified: {len(res_low)} detections at 0.10 conf, 0 at 0.99 conf.")


def test_7_cpu_fallback_capability():
    """Verify detector can initialize and run inference explicitly on CPU (Host)."""
    print("\n[TEST 7] CPU fallback capability...")
    cpu_detector = HelmetDetector(model_path=HELMET_MODEL_PATH, device="cpu")
    assert cpu_detector.device == "cpu"
    assert "CPU" in cpu_detector.device_name

    test_img = np.zeros((224, 224, 3), dtype=np.uint8)
    dets = cpu_detector.detect(test_img)
    assert isinstance(dets, list)

    print(f"  [PASS] CPU fallback inference succeeded on device: {cpu_detector.device_name}.")


def test_8_detection_result_structure():
    """Verify structured attributes, properties, and serialization of HelmetDetection."""
    print("\n[TEST 8] Helmet detection result structure...")
    det = HelmetDetection(
        bbox=(50.0, 60.0, 150.0, 180.0),
        confidence=0.8845,
        class_id=0,
        class_name="With Helmet",
        frame_index=42
    )

    assert det.width == 100.0
    assert det.height == 120.0
    assert det.area == 12000.0
    assert det.center == (100.0, 120.0)
    assert det.is_helmet is True

    d_dict = det.to_dict()
    assert d_dict["class_id"] == 0
    assert d_dict["class_name"] == "With Helmet"
    assert d_dict["confidence"] == 0.8845
    assert d_dict["frame_index"] == 42
    assert d_dict["bbox"] == [50.0, 60.0, 150.0, 180.0]

    # Without helmet instance
    det_no = HelmetDetection(
        bbox=(10.0, 20.0, 40.0, 60.0),
        confidence=0.75,
        class_id=1,
        class_name="Without Helmet"
    )
    assert det_no.is_helmet is False

    print("  [PASS] HelmetDetection schema, properties, and serialization verified.")


def test_9_conservative_uncertainty_handling():
    """
    Verify conservative handling:
    - Missing detections -> UNCERTAIN (never NO_HELMET_DETECTED)
    - Low confidence -> UNCERTAIN
    - Conflicting labels on same head -> UNCERTAIN
    - Non-motorcycle -> NOT_APPLICABLE
    """
    print("\n[TEST 9] Conservative uncertainty and safety classification policy...")
    assessor = HelmetAssessor(min_confidence=0.35)
    mc_box = (100.0, 200.0, 300.0, 500.0)

    # 1. Motorcycle with NO detections -> must be UNCERTAIN (never NO_HELMET)
    asm_empty = assessor.assess_vehicle("motorcycle", mc_box, [])
    assert asm_empty.status == HelmetClassification.UNCERTAIN, (
        f"Missing detection must be UNCERTAIN, got {asm_empty.status}"
    )

    # 2. Motorcycle with low-confidence detection -> UNCERTAIN
    weak_det = HelmetDetection(
        bbox=(180.0, 160.0, 220.0, 220.0),
        confidence=0.20,  # Below 0.35 threshold
        class_id=1,
        class_name="Without Helmet"
    )
    asm_weak = assessor.assess_vehicle("motorcycle", mc_box, [weak_det])
    assert asm_weak.status == HelmetClassification.UNCERTAIN, (
        f"Weak detection must be UNCERTAIN, got {asm_weak.status}"
    )

    # 3. Conflicting overlapping detections on same head -> UNCERTAIN
    conf_pos = HelmetDetection(
        bbox=(180.0, 160.0, 220.0, 220.0),
        confidence=0.65,
        class_id=0,
        class_name="With Helmet"
    )
    conf_neg = HelmetDetection(
        bbox=(182.0, 162.0, 222.0, 222.0),
        confidence=0.62,
        class_id=1,
        class_name="Without Helmet"
    )
    asm_conflict = assessor.assess_vehicle("motorcycle", mc_box, [conf_pos, conf_neg])
    assert asm_conflict.status == HelmetClassification.UNCERTAIN, (
        f"Conflicting detections must be UNCERTAIN, got {asm_conflict.status}"
    )

    # 4. Non-motorcycle vehicle -> NOT_APPLICABLE
    for v_class in ["car", "bus", "truck", "van"]:
        asm_car = assessor.assess_vehicle(v_class, mc_box, [conf_pos])
        assert asm_car.status == HelmetClassification.NOT_APPLICABLE, (
            f"Expected NOT_APPLICABLE for {v_class}, got {asm_car.status}"
        )

    print("  [PASS] Conservative uncertainty rules strictly enforced across all conditions.")


def test_10_rider_association_edge_cases():
    """
    Verify spatial association:
    - Distant helmet outside rider zone is rejected
    - Pillion rider without helmet flags safety violation
    - Multi-motorcycle assignment resolves to closest vehicle
    """
    print("\n[TEST 10] Rider/helmet association edge cases...")
    assessor = HelmetAssessor()

    # Motorcycle 1 at left, Motorcycle 2 at right
    mc1_box = (50.0, 200.0, 200.0, 450.0)
    mc2_box = (500.0, 200.0, 650.0, 450.0)

    # Helmet near MC1
    h_mc1 = HelmetDetection(
        bbox=(100.0, 150.0, 150.0, 210.0),
        confidence=0.80,
        class_id=0,
        class_name="With Helmet"
    )

    # Helmet far away in the sky (not in rider zone)
    h_distant = HelmetDetection(
        bbox=(1000.0, 20.0, 1050.0, 70.0),
        confidence=0.90,
        class_id=0,
        class_name="With Helmet"
    )

    assigned = assessor.associate_helmets_to_motorcycles([mc1_box, mc2_box], [h_mc1, h_distant])
    assert len(assigned[0]) == 1 and assigned[0][0] == h_mc1, "MC1 should claim h_mc1"
    assert len(assigned[1]) == 0, "MC2 should have 0 helmets"

    # Multi-rider: driver wears helmet, pillion rider has no helmet -> NO_HELMET_DETECTED violation
    h_driver = HelmetDetection(
        bbox=(90.0, 160.0, 130.0, 210.0),
        confidence=0.75,
        class_id=0,
        class_name="With Helmet"
    )
    h_pillion = HelmetDetection(
        bbox=(140.0, 160.0, 180.0, 210.0),
        confidence=0.78,
        class_id=1,
        class_name="Without Helmet"
    )
    asm_multirider = assessor.assess_vehicle("motorcycle", mc1_box, [h_driver, h_pillion])
    assert asm_multirider.status == HelmetClassification.NO_HELMET_DETECTED, (
        f"Unhelmeted passenger must flag NO_HELMET_DETECTED, got {asm_multirider.status}"
    )

    print("  [PASS] Spatial association and multi-rider violation logic verified.")


def test_11_annotated_output_generation():
    """Verify detector and assessor generate annotated images with expected drawing elements."""
    print("\n[TEST 11] Annotated output generation...")
    detector = HelmetDetector(model_path=HELMET_MODEL_PATH)
    assessor = HelmetAssessor()

    canvas = np.full((400, 400, 3), 50, dtype=np.uint8)
    h_det = HelmetDetection(
        bbox=(50.0, 50.0, 120.0, 120.0),
        confidence=0.82,
        class_id=0,
        class_name="With Helmet"
    )

    # Annotate with detector
    ann_det = detector.annotate_frame(canvas, [h_det])
    assert ann_det.shape == canvas.shape
    assert not np.array_equal(ann_det, canvas), "Annotated frame should differ from blank canvas"

    # Annotate with assessor
    asm = VehicleHelmetAssessment(
        vehicle_id=1,
        vehicle_class="motorcycle",
        vehicle_bbox=(40.0, 100.0, 180.0, 300.0),
        status=HelmetClassification.HELMET_DETECTED,
        confidence=0.82,
        helmet_detections=[h_det],
        evidence_bbox=h_det.bbox
    )
    ann_asm = assessor.annotate_assessment(canvas, [asm])
    assert ann_asm.shape == canvas.shape
    assert not np.array_equal(ann_asm, canvas)

    print("  [PASS] Visual annotation generators produce valid non-empty annotated frames.")


def test_12_video_pipeline_integration():
    """Verify video tracking pipeline runs end-to-end and outputs valid MP4 and CSV audit log."""
    print("\n[TEST 12] Video pipeline execution and audit log generation...")
    TMP_TEST_DIR.mkdir(parents=True, exist_ok=True)
    out_video = TMP_TEST_DIR / "test_pipeline_output.mp4"
    out_csv = TMP_TEST_DIR / "test_helmet_log.csv"
    out_evidence = TMP_TEST_DIR / "evidence"

    success = process_video_helmets(
        input_video=str(SAMPLE_VIDEO_PATH),
        output_video=str(out_video),
        output_csv=str(out_csv),
        evidence_dir=str(out_evidence),
        max_frames=30
    )

    assert success is True, "Pipeline failed to execute"
    assert out_video.is_file() and out_video.stat().st_size > 0, "Missing or empty output video"
    assert out_csv.is_file() and out_csv.stat().st_size > 0, "Missing or empty output CSV"

    # Cleanup temp directory
    shutil.rmtree(TMP_TEST_DIR, ignore_errors=True)
    print("  [PASS] End-to-end video pipeline successfully executed with tracking & helmet logging.")


def main():
    print("=" * 70)
    print("Running Automated Tests for Phase 6 (Pretrained Helmet Detection)")
    print("=" * 70)

    tests = [
        test_1_missing_model_weights,
        test_2_invalid_image_inputs,
        test_3_invalid_or_empty_frames,
        test_4_bounding_box_clipping,
        test_5_correct_mapping_model_class_ids,
        test_6_confidence_threshold_handling,
        test_7_cpu_fallback_capability,
        test_8_detection_result_structure,
        test_9_conservative_uncertainty_handling,
        test_10_rider_association_edge_cases,
        test_11_annotated_output_generation,
        test_12_video_pipeline_integration,
    ]

    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {test_fn.__name__}: {e}")
            failed += 1

    print("\n" + "=" * 70)
    print(f"Phase 6 Test Suite Summary: {passed}/{len(tests)} passed, {failed} failed.")
    print("=" * 70)

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
