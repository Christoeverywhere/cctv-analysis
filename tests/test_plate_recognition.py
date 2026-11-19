"""
test_plate_recognition.py - Automated Unit & Integration Tests for Phase 5
Covers:
1. Model initialization & missing weights error handling
2. Detector handling of invalid and empty image inputs
3. Bounding-box clipping to frame boundaries
4. Detector cropping and empty crop handling
5. Real plate detection output structure
6. Multiple plates detection in a single frame
7. OCR handling of empty, None, and degenerate crops
8. Conservative text normalization (no blind character replacements)
9. Indian registration format validation and state code resolution
10. OCR CPU fallback capability
11. Standalone test execution and artifact generation (annotated image + crops)
12. Video pipeline execution and CSV audit log generation
"""

from pathlib import Path
import sys
import shutil
import cv2
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.plate_detector import LicensePlateDetector, PlateDetection
from recognition.plate_ocr import LicensePlateOCR, OCRResult, INDIAN_STATE_CODES
from test_plate_recognition import run_standalone_test
from recognize_plates_video import process_video_plates


PLATE_MODEL_PATH = PROJECT_ROOT / "models" / "license_plate.pt"
VEHICLE_MODEL_PATH = PROJECT_ROOT / "models" / "yolo11s.pt"
ALCAZAR_IMG_PATH = PROJECT_ROOT / "data" / "test_images" / "2021_Hyundai_Alcazar_front_view.png"
CHANDIGARH_IMG_PATH = PROJECT_ROOT / "data" / "test_images" / "India_-_Targa_Chandigarh.JPG"
MULTI_PLATE_IMG_PATH = PROJECT_ROOT / "data" / "test_images" / "Maruti_Suzuki_driving_school.jpg"
SAMPLE_VIDEO_PATH = PROJECT_ROOT / "data" / "test_videos" / "sample_feed.mp4"
TMP_TEST_DIR = PROJECT_ROOT / "outputs" / "test_tmp"


def test_1_missing_model_weights():
    """Verify that initializing detector with non-existent weights raises FileNotFoundError."""
    print("\n[TEST 1] Missing model weights error handling...")
    fake_path = PROJECT_ROOT / "models" / "non_existent_weights.pt"
    try:
        LicensePlateDetector(model_path=fake_path)
        assert False, "Expected FileNotFoundError when loading non-existent model weights"
    except FileNotFoundError as e:
        print(f"  [PASS] Correctly raised FileNotFoundError: {e}")


def test_2_detector_invalid_inputs():
    """Verify detector handles None, empty numpy arrays, and non-existent file paths gracefully."""
    print("\n[TEST 2] Detector handling of invalid image inputs...")
    detector = LicensePlateDetector(model_path=PLATE_MODEL_PATH)

    # 1. Non-existent file path
    try:
        detector.detect("data/test_images/does_not_exist_999.jpg")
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

    print("  [PASS] Invalid detector inputs rejected with proper exceptions.")


def test_3_bounding_box_clipping():
    """Verify detector clips bounding boxes safely to frame boundaries [0, w] and [0, h]."""
    print("\n[TEST 3] Bounding-box boundary clipping...")
    detector = LicensePlateDetector(model_path=PLATE_MODEL_PATH)

    # Run on Chandigarh image (where box reaches border 0 and width)
    assert CHANDIGARH_IMG_PATH.is_file(), f"Missing {CHANDIGARH_IMG_PATH}"
    img = cv2.imread(str(CHANDIGARH_IMG_PATH))
    h, w = img.shape[:2]

    detections = detector.detect(img)
    assert len(detections) > 0, "Expected at least 1 detection"

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        assert 0.0 <= x1 <= w, f"x1 {x1} out of bounds [0, {w}]"
        assert 0.0 <= y1 <= h, f"y1 {y1} out of bounds [0, {h}]"
        assert 0.0 <= x2 <= w, f"x2 {x2} out of bounds [0, {w}]"
        assert 0.0 <= y2 <= h, f"y2 {y2} out of bounds [0, {h}]"
        assert x2 > x1, f"Invalid box width: {x1} to {x2}"
        assert y2 > y1, f"Invalid box height: {y1} to {y2}"

    print(f"  [PASS] All {len(detections)} plate bounding boxes clipped to frame dimensions {w}x{h}.")


def test_4_detector_crop_plates_and_empty():
    """Verify crop_plates correctly extracts crops and handles empty detection lists."""
    print("\n[TEST 4] Detector cropping and empty crop handling...")
    detector = LicensePlateDetector(model_path=PLATE_MODEL_PATH)
    sample_frame = np.zeros((400, 600, 3), dtype=np.uint8)

    # Empty detections list
    crops = detector.crop_plates(sample_frame, [])
    assert crops == [], f"Expected empty crop list, got {crops}"

    # Invalid frame array
    try:
        detector.crop_plates(np.zeros((0, 0, 3), dtype=np.uint8), [])
        assert False, "Expected ValueError on empty frame"
    except ValueError:
        pass

    # Valid synthetic detection
    fake_det = PlateDetection(bbox=(50.0, 50.0, 150.0, 100.0), confidence=0.85)
    crops = detector.crop_plates(sample_frame, [fake_det], padding_px=5)
    assert len(crops) == 1, "Expected 1 crop"
    det_out, crop_arr = crops[0]
    assert crop_arr.shape == (50 + 10, 100 + 10, 3), f"Unexpected crop shape: {crop_arr.shape}"

    print("  [PASS] Cropping utilities and empty lists handled cleanly.")


def test_5_real_plate_detection_structure():
    """Verify real plate detection outputs structured PlateDetection instances."""
    print("\n[TEST 5] Real plate detection output structure...")
    detector = LicensePlateDetector(model_path=PLATE_MODEL_PATH)
    img = cv2.imread(str(ALCAZAR_IMG_PATH))
    assert img is not None, "Failed to load Alcazar test image"

    detections = detector.detect(img)
    assert len(detections) >= 1, "Expected at least 1 plate detection on Alcazar car"

    first_det = detections[0]
    assert isinstance(first_det, PlateDetection), "Result must be PlateDetection instance"
    assert len(first_det.bbox) == 4, "Bbox must be a 4-tuple"
    assert 0.0 <= first_det.confidence <= 1.0, f"Confidence {first_det.confidence} not in [0, 1]"
    assert first_det.width > 50, f"Plate width too small: {first_det.width}"
    assert first_det.height > 20, f"Plate height too small: {first_det.height}"
    assert first_det.class_name == "license_plate", f"Unexpected class name: {first_det.class_name}"

    d_dict = first_det.to_dict()
    assert "bbox" in d_dict and "confidence" in d_dict and "class_name" in d_dict
    print(f"  [PASS] Detection structure verified: {first_det.to_dict()}")


def test_6_multiple_plates_detection():
    """Verify detector identifies multiple plates in a multi-vehicle image."""
    print("\n[TEST 6] Multiple plates detection in single frame...")
    detector = LicensePlateDetector(model_path=PLATE_MODEL_PATH)
    assert MULTI_PLATE_IMG_PATH.is_file(), f"Missing {MULTI_PLATE_IMG_PATH}"
    img = cv2.imread(str(MULTI_PLATE_IMG_PATH))
    assert img is not None

    detections = detector.detect(img)
    assert len(detections) >= 2, f"Expected at least 2 plates, got {len(detections)}"
    print(f"  [PASS] Successfully detected {len(detections)} licence plates in multi-vehicle image.")


def test_7_ocr_empty_and_invalid_inputs():
    """Verify OCR engine handles None, empty numpy arrays, and small degenerate crops gracefully."""
    print("\n[TEST 7] OCR handling of empty, None, and degenerate crops...")
    ocr = LicensePlateOCR()

    # 1. None input
    res_none = ocr.read_plate(None)
    assert isinstance(res_none, OCRResult)
    assert res_none.raw_text == ""
    assert res_none.confidence == 0.0
    assert res_none.needs_review is True

    # 2. Empty array
    res_empty = ocr.read_plate(np.zeros((0, 0, 3), dtype=np.uint8))
    assert res_empty.raw_text == ""
    assert res_empty.confidence == 0.0

    # 3. Degenerate tiny crop (e.g. 2x2 pixels)
    res_tiny = ocr.read_plate(np.zeros((2, 2, 3), dtype=np.uint8))
    assert res_tiny.raw_text == ""
    assert res_tiny.confidence == 0.0
    assert res_tiny.needs_review is True

    print("  [PASS] OCR handled all empty and invalid inputs gracefully without crashing.")


def test_8_conservative_text_normalization():
    """Verify conservative normalization removes formatting noise without destructive substitutions."""
    print("\n[TEST 8] Conservative text normalization...")
    ocr = LicensePlateOCR()

    # Standard plates with spaces, hyphens, noise
    assert ocr.normalize_plate_text("TN-38-AB-1234") == "TN38AB1234"
    assert ocr.normalize_plate_text("tn 01 cd 5678") == "TN01CD5678"
    assert ocr.normalize_plate_text("CH-03-9359") == "CH039359"
    assert ocr.normalize_plate_text("22 BH 1234 AA") == "22BH1234AA"

    # High-security plate 'IND' prefix stripping
    assert ocr.normalize_plate_text("INDTN38AB1234") == "TN38AB1234"

    # Non-destructive test: Must NEVER replace 'O' with '0' or 'I' with '1'
    assert ocr.normalize_plate_text("TN01CO1234") == "TN01CO1234", "Must not replace 'O' with '0'"
    assert ocr.normalize_plate_text("TN01CI1234") == "TN01CI1234", "Must not replace 'I' with '1'"

    print("  [PASS] Text normalization verified: spaces/hyphens removed, character integrity preserved.")


def test_9_indian_registration_format_validation():
    """Verify regex format validation matches valid Indian registration patterns and resolves states."""
    print("\n[TEST 9] Indian registration format validation & state code lookup...")
    ocr = LicensePlateOCR()

    # Valid Tamil Nadu standard format
    valid_tn, state_tn, name_tn = ocr.validate_indian_registration("TN38AB1234")
    assert valid_tn is True
    assert state_tn == "TN"
    assert name_tn == "Tamil Nadu"

    # Valid Chandigarh vintage format
    valid_ch, state_ch, name_ch = ocr.validate_indian_registration("CH039359")
    assert valid_ch is True
    assert state_ch == "CH"
    assert name_ch == "Chandigarh"

    # Valid Bharat Series format
    valid_bh, state_bh, name_bh = ocr.validate_indian_registration("22BH1234AA")
    assert valid_bh is True
    assert state_bh == "BH"

    # Invalid / foreign / incomplete formats
    valid_inv1, _, _ = ocr.validate_indian_registration("XYZ123")
    assert valid_inv1 is False, "Arbitrary text should not validate as Indian registration"

    valid_inv2, _, _ = ocr.validate_indian_registration("ZZ99AB1234")
    assert valid_inv2 is False, "Unrecognized state code ZZ should fail validation"

    print("  [PASS] Indian plate format validation and state lookup verified.")


def test_10_ocr_cpu_fallback():
    """Verify that OCR can be explicitly initialized on CPU and perform inference."""
    print("\n[TEST 10] OCR CPU fallback capability...")
    ocr_cpu = LicensePlateOCR(use_gpu=False)
    assert ocr_cpu.use_gpu is False, "Expected use_gpu to be False"
    assert "CPU" in ocr_cpu.device_name, f"Expected CPU in device name, got {ocr_cpu.device_name}"

    # Perform inference on small synthetic crop
    synthetic_plate = np.full((60, 200, 3), 255, dtype=np.uint8)
    cv2.putText(synthetic_plate, "TN38AB1234", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    res = ocr_cpu.read_plate(synthetic_plate)
    assert isinstance(res, OCRResult)
    assert "TN" in res.normalized_text, f"Expected TN in CPU OCR result, got {res.normalized_text}"
    print(f"  [PASS] CPU fallback inference succeeded: read {res.normalized_text!r} on {ocr_cpu.device_name}.")


def test_11_standalone_script_artifact_generation():
    """Verify test_plate_recognition.py executes and generates valid image and crop artifacts."""
    print("\n[TEST 11] Standalone test script artifact generation...")
    test_out_img = TMP_TEST_DIR / "standalone_annotated.jpg"
    test_crops_dir = TMP_TEST_DIR / "standalone_crops"

    if TMP_TEST_DIR.exists():
        shutil.rmtree(TMP_TEST_DIR)
    TMP_TEST_DIR.mkdir(parents=True, exist_ok=True)

    success = run_standalone_test(
        image_path=str(ALCAZAR_IMG_PATH),
        model_path=str(PLATE_MODEL_PATH),
        output_annotated=str(test_out_img),
        crops_dir=str(test_crops_dir)
    )

    assert success is True, "Standalone test failed"
    assert test_out_img.is_file() and test_out_img.stat().st_size > 0, "Annotated image not generated"

    crops = list(test_crops_dir.glob("*.jpg"))
    assert len(crops) >= 1, "Expected at least 1 plate crop file"
    assert crops[0].stat().st_size > 0, "Plate crop file is empty"

    print(f"  [PASS] Standalone artifacts verified: {test_out_img.name} and {len(crops)} crop(s).")


def test_12_video_pipeline_and_csv_generation():
    """Verify recognize_plates_video.py processes video and generates MP4 and CSV outputs."""
    print("\n[TEST 12] Video pipeline and CSV generation...")
    test_out_vid = TMP_TEST_DIR / "test_video_annotated.mp4"
    test_out_csv = TMP_TEST_DIR / "test_plate_log.csv"
    test_crops_dir = TMP_TEST_DIR / "test_video_crops"

    success = process_video_plates(
        video_path=str(SAMPLE_VIDEO_PATH),
        output_video_path=str(test_out_vid),
        output_csv_path=str(test_out_csv),
        crops_dir=str(test_crops_dir),
        vehicle_model_path=str(VEHICLE_MODEL_PATH),
        plate_model_path=str(PLATE_MODEL_PATH),
        ocr_interval_frames=10
    )

    assert success is True, "Video pipeline failed"
    assert test_out_vid.is_file() and test_out_vid.stat().st_size > 0, "Output video missing or empty"
    assert test_out_csv.is_file() and test_out_csv.stat().st_size > 0, "Output CSV missing or empty"

    # Verify CSV has proper header
    with open(test_out_csv, "r", encoding="utf-8") as f:
        header = f.readline().strip()
        assert "tracking_id" in header and "normalized_plate" in header and "ocr_confidence" in header

    # Cleanup temp test dir
    shutil.rmtree(TMP_TEST_DIR, ignore_errors=True)
    print("  [PASS] Video pipeline generated valid MP4 and CSV audit log.")


def main():
    print("=" * 70)
    print("Running Automated Tests for Phase 5 (Plate Detection & OCR)")
    print("=" * 70)

    tests = [
        test_1_missing_model_weights,
        test_2_detector_invalid_inputs,
        test_3_bounding_box_clipping,
        test_4_detector_crop_plates_and_empty,
        test_5_real_plate_detection_structure,
        test_6_multiple_plates_detection,
        test_7_ocr_empty_and_invalid_inputs,
        test_8_conservative_text_normalization,
        test_9_indian_registration_format_validation,
        test_10_ocr_cpu_fallback,
        test_11_standalone_script_artifact_generation,
        test_12_video_pipeline_and_csv_generation,
    ]

    passed = 0
    failed = 0

    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"\n[-] FAILED: {t.__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 70)
    print(f"Test Suite Summary: {passed}/{len(tests)} passed, {failed} failed.")
    print("=" * 70)

    return failed == 0


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
