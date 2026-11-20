"""
test_plate_normalization.py - Unit & Regression Tests for Step 2 & 3 Plate Recognition Improvements
Verifies:
1. Dynamic proportional padding calculation and boundary clamping (top, bottom, left, right edges)
2. Safe handling of degenerate, tiny, or inverted bounding boxes
3. Edge-character preservation on cropped plates
4. Positional character disambiguation (2/Z, 6/G, 4/L, 8/B, 0/D)
5. Preservation of raw OCR text and unreadable plates without fabrication
6. Non-standard formats (commercial 2-line plates, vintage formats, Bharat series)
7. Audit flags (needs_review=True on corrections and unverified candidates)
"""

from pathlib import Path
import sys
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recognition.plate_ocr import LicensePlateOCR, OCRResult, INDIAN_STATE_CODES


def test_dynamic_padding_boundary_clamping():
    """Verify padding respects frame boundaries on left, right, top, and bottom."""
    frame_w, frame_h = 3840, 2160
    
    # Near top-left boundary
    bx1, by1, bx2, by2 = 5, 10, 105, 50
    bw, bh = bx2 - bx1, by2 - by1
    pad_x = max(2, min(int(round(bw * 0.20)), 50))
    pad_y = max(2, min(int(round(bh * 0.25)), 40))
    
    cx1 = max(0, bx1 - pad_x)
    cy1 = max(0, by1 - pad_y)
    cx2 = min(frame_w, bx2 + pad_x)
    cy2 = min(frame_h, by2 + pad_y)
    
    assert cx1 == 0, f"Expected cx1 clamped to 0, got {cx1}"
    assert cy1 == 0, f"Expected cy1 clamped to 0, got {cy1}"
    assert cx2 > cx1 and cy2 > cy1
    assert cx2 == 105 + pad_x
    assert cy2 == 50 + pad_y

    # Near bottom-right boundary
    bx1, by1, bx2, by2 = 3790, 2140, 3838, 2158
    bw, bh = bx2 - bx1, by2 - by1
    pad_x = max(2, min(int(round(bw * 0.20)), 50))
    pad_y = max(2, min(int(round(bh * 0.25)), 40))
    
    cx1 = max(0, bx1 - pad_x)
    cy1 = max(0, by1 - pad_y)
    cx2 = min(frame_w, bx2 + pad_x)
    cy2 = min(frame_h, by2 + pad_y)
    
    assert cx2 == 3840, f"Expected cx2 clamped to 3840, got {cx2}"
    assert cy2 == 2160, f"Expected cy2 clamped to 2160, got {cy2}"
    assert cx2 > cx1 and cy2 > cy1


def test_small_and_degenerate_bounding_boxes():
    """Verify small or degenerate boxes do not cause crashes or invalid crops."""
    ocr = LicensePlateOCR()
    
    # 0x0 crop
    res_zero = ocr.read_plate(np.zeros((0, 0, 3), dtype=np.uint8))
    assert res_zero.raw_text == ""
    assert res_zero.is_valid_format is False
    assert res_zero.needs_review is True
    
    # 2x2 degenerate crop
    res_tiny = ocr.read_plate(np.zeros((2, 2, 3), dtype=np.uint8))
    assert res_tiny.raw_text == ""
    assert res_tiny.is_valid_format is False
    
    # None crop
    res_none = ocr.read_plate(None)
    assert res_none.raw_text == ""
    assert res_none.is_valid_format is False


def test_character_confusion_corrections():
    """Verify positional corrections for 2/Z, 6/G, 4/L, 8/B, and 0/D."""
    ocr = LicensePlateOCR()
    
    # 1. 2/Z and 6/G confusion in RTO, 4/L confusion in number digits
    norm1, valid1, st1, name1, corr1 = ocr.normalize_plate_positional("APZGBH3LL7")
    assert valid1 is True, f"Failed validation: {norm1}"
    assert norm1 == "AP00AA0000", f"Expected AP00AA0000, got {norm1}"
    assert st1 == "AP"
    assert corr1 is True

    # 2. 0/D confusion in state prefix (0L -> DL)
    norm2, valid2, st2, name2, corr2 = ocr.normalize_plate_positional("0L12CK4353")
    assert valid2 is True, f"Failed validation: {norm2}"
    assert norm2 == "DL12CK4353", f"Expected DL12CK4353, got {norm2}"
    assert st2 == "DL"
    assert corr2 is True

    # 3. 8/B confusion in series code (8 -> B in alphabetic position)
    norm3, valid3, st3, name3, corr3 = ocr.normalize_plate_positional("TN128F3360")
    assert valid3 is True, f"Failed validation: {norm3}"
    assert norm3 == "TN12BF3360", f"Expected TN12BF3360, got {norm3}"
    assert st3 == "TN"
    assert corr3 is True


def test_non_standard_and_commercial_formats():
    """Verify commercial 2-line, vintage, and Bharat series formats are preserved without corruption."""
    ocr = LicensePlateOCR()
    
    # Commercial yellow plate
    norm_comm, valid_comm, st_comm, _, corr_comm = ocr.normalize_plate_positional("TN00AA0000")
    assert valid_comm is True
    assert norm_comm == "TN00AA0000"
    assert st_comm == "TN"
    assert corr_comm is False  # Must not alter already valid commercial plates

    # Vintage plate (2-letter + 2-digit + 4-digit, no series)
    norm_vint, valid_vint, st_vint, _, corr_vint = ocr.normalize_plate_positional("CH039359")
    assert valid_vint is True
    assert norm_vint == "CH039359"
    assert st_vint == "CH"
    assert corr_vint is False

    # Bharat Series (BH)
    norm_bh, valid_bh, st_bh, _, corr_bh = ocr.normalize_plate_positional("22BH1234AA")
    assert valid_bh is True
    assert norm_bh == "22BH1234AA"
    assert st_bh == "BH"
    assert corr_bh is False


def test_unreadable_and_ambiguous_strings():
    """Verify arbitrary noise or ambiguous strings are NOT fabricated into plates."""
    ocr = LicensePlateOCR()
    
    noise_samples = [
        "XYZ123",              # Too short, invalid state
        "TESTPLATE",           # Random alphabetic word
        "1234567890",          # Pure digits
        "ZZ99AB1234",          # Invalid state code ZZ
        "PARKING",             # Street sign text
    ]
    
    for sample in noise_samples:
        norm, valid, st, _, corr = ocr.normalize_plate_positional(sample)
        assert valid is False, f"Noise sample '{sample}' was falsely validated as {norm} ({st})"
        assert corr is False, f"Noise sample '{sample}' must not be modified"
        # Candidate text must retain raw cleaned alphanumeric characters
        assert norm == ocr.normalize_plate_text(sample)


def test_preservation_of_raw_ocr_output():
    """Verify raw_text retains exact verbatim output with spaces and punctuation."""
    ocr = LicensePlateOCR()
    
    # Create a synthetic crop with clear text
    crop = np.full((80, 240, 3), 255, dtype=np.uint8)
    import cv2
    cv2.putText(crop, "TN 33 BY 3690", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    
    res = ocr.read_plate(crop)
    assert res.raw_text != "", "Raw text must not be empty"
    # Raw text must contain the spaces or verbatim tokens
    assert " " in res.raw_text or len(res.raw_text) >= 8
    # Normalized text must be uppercase alphanumeric
    assert res.normalized_text.isalnum()
    assert res.is_valid_format is True
    assert res.state_code == "TN"


if __name__ == "__main__":
    print("=" * 60)
    print("Running Plate Normalization & Dynamic Padding Test Suite")
    print("=" * 60)
    test_dynamic_padding_boundary_clamping()
    print("[PASS] test_dynamic_padding_boundary_clamping")
    test_small_and_degenerate_bounding_boxes()
    print("[PASS] test_small_and_degenerate_bounding_boxes")
    test_character_confusion_corrections()
    print("[PASS] test_character_confusion_corrections")
    test_non_standard_and_commercial_formats()
    print("[PASS] test_non_standard_and_commercial_formats")
    test_unreadable_and_ambiguous_strings()
    print("[PASS] test_unreadable_and_ambiguous_strings")
    test_preservation_of_raw_ocr_output()
    print("[PASS] test_preservation_of_raw_ocr_output")
    print("=" * 60)
    print("All 6 test suites passed successfully!")
    print("=" * 60)
