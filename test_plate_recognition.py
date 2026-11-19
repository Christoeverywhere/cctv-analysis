"""
test_plate_recognition.py - Standalone Verification Script for CampusSecurityAI Phase 5
Performs end-to-end licence plate detection, cropping, OCR character reading,
and Indian registration validation on a test image.
"""

import argparse
import sys
import time
from pathlib import Path
import cv2

# Import Phase 5 detector and OCR modules
from detection.plate_detector import LicensePlateDetector
from recognition.plate_ocr import LicensePlateOCR


def run_standalone_test(
    image_path: str = "data/test_images/2021_Hyundai_Alcazar_front_view.png",
    model_path: str = "models/license_plate.pt",
    output_annotated: str = "outputs/plate_test_annotated.jpg",
    crops_dir: str = "outputs/plate_crops",
    device: str = None,
    conf_thresh: float = 0.25
) -> bool:
    """
    Execute standalone plate detection and OCR pipeline on a test image.

    Args:
        image_path: Path to vehicle test image with visible licence plate.
        model_path: Path to licence plate detector YOLO weights.
        output_annotated: Output destination for annotated image.
        crops_dir: Output directory for saving extracted plate crops.
        device: '0' for GPU, 'cpu' for CPU, None for auto-detect.
        conf_thresh: Detection confidence threshold.

    Returns:
        True if detection, OCR, and file saving succeeded.
    """
    print("=" * 70)
    print("CampusSecurityAI - Phase 5 Standalone Licence Plate Recognition Test")
    print("=" * 70)

    img_file = Path(image_path)
    if not img_file.is_file():
        print(f"[-] ERROR: Test image not found at '{img_file.resolve()}'.")
        print("    Please provide a valid public vehicle image.")
        return False

    weights_file = Path(model_path)
    if not weights_file.is_file():
        print(f"[-] ERROR: Model weights not found at '{weights_file.resolve()}'.")
        return False

    out_annotated_path = Path(output_annotated)
    out_crops_dir = Path(crops_dir)
    out_annotated_path.parent.mkdir(parents=True, exist_ok=True)
    out_crops_dir.mkdir(parents=True, exist_ok=True)

    # 1. Initialize detector
    print(f"\n[1/6] Loading Pretrained Licence Plate Detector from '{weights_file}'...")
    try:
        detector = LicensePlateDetector(
            model_path=weights_file,
            conf_threshold=conf_thresh,
            device=device
        )
        print(f"      Detector initialized successfully. Device: {detector.device_name}")
    except Exception as e:
        print(f"[-] Failed to load plate detector: {e}")
        return False

    # 2. Initialize OCR engine
    print("\n[2/6] Loading Pretrained OCR Engine (EasyOCR)...")
    try:
        use_gpu_flag = (device != "cpu") if device is not None else None
        ocr_engine = LicensePlateOCR(use_gpu=use_gpu_flag)
        print(f"      OCR engine initialized successfully. Device: {ocr_engine.device_name}")
    except Exception as e:
        print(f"[-] Failed to load OCR engine: {e}")
        return False

    # 3. Read image
    print(f"\n[3/6] Reading input image from '{img_file}'...")
    frame = cv2.imread(str(img_file))
    if frame is None:
        print(f"[-] Failed to decode image file: {img_file}")
        return False
    h, w = frame.shape[:2]
    print(f"      Image resolution: {w}x{h} ({frame.shape[2]} channels)")

    # 4. Detect licence plates
    print("\n[4/6] Running licence plate detection...")
    t0 = time.perf_counter()
    detections = detector.detect(frame)
    det_time_ms = (time.perf_counter() - t0) * 1000.0
    print(f"      Inference latency: {det_time_ms:.2f} ms")
    print(f"      Plates detected: {len(detections)}")

    if not detections:
        print("[-] No licence plates detected in image.")
        return False

    # 5. Crop plates and perform OCR
    print("\n[5/6] Cropping plates and running OCR character recognition...")
    crops = detector.crop_plates(frame, detections, padding_px=4)

    annotated = frame.copy()
    saved_crops = []

    for idx, (det, crop) in enumerate(crops):
        crop_filename = out_crops_dir / f"plate_{idx+1}.jpg"
        cv2.imwrite(str(crop_filename), crop)
        saved_crops.append(crop_filename)

        # Run OCR on crop
        t_ocr_0 = time.perf_counter()
        ocr_res = ocr_engine.read_plate(crop)
        ocr_time_ms = (time.perf_counter() - t_ocr_0) * 1000.0

        x1, y1, x2, y2 = [int(round(c)) for c in det.bbox]

        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 215, 255), 3)

        # Draw annotation box with plate text and confidences
        disp_text = f"PLATE: {ocr_res.normalized_text or 'UNREADABLE'}"
        sub_text = f"Det:{det.confidence:.2f} | OCR:{ocr_res.confidence:.2f}"
        if ocr_res.needs_review:
            sub_text += " [REVIEW]"

        # Draw background banner
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        (tw1, th1), b1 = cv2.getTextSize(disp_text, font, font_scale, 2)
        (tw2, th2), b2 = cv2.getTextSize(sub_text, font, 0.45, 1)
        max_tw = max(tw1, tw2)
        banner_h = th1 + th2 + b1 + b2 + 10

        by1 = max(0, y1 - banner_h)
        by2 = y1
        cv2.rectangle(annotated, (x1, by1), (x1 + max_tw + 12, by2), (0, 215, 255), -1)

        # Text labels
        cv2.putText(annotated, disp_text, (x1 + 6, by1 + th1 + 2), font, font_scale, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(annotated, sub_text, (x1 + 6, by2 - 4), font, 0.45, (40, 40, 40), 1, cv2.LINE_AA)

        # Print detection & OCR breakdown
        print(f"\n      --- Plate #{idx+1} ---")
        print(f"      Bounding Box:       [{x1}, {y1}, {x2}, {y2}] ({det.width:.0f}x{det.height:.0f} px)")
        print(f"      Detector Conf:      {det.confidence:.4f}")
        print(f"      OCR Verbatim Raw:   {ocr_res.raw_text!r}")
        print(f"      Normalized Plate:   {ocr_res.normalized_text!r}")
        print(f"      OCR Confidence:     {ocr_res.confidence:.4f} ({ocr_time_ms:.2f} ms)")
        print(f"      Valid Indian Format: {ocr_res.is_valid_format}")
        print(f"      State Identified:   {ocr_res.state_name} ({ocr_res.state_code})")
        print(f"      Human Review Flag:  {'YES (requires review)' if ocr_res.needs_review else 'NO (verified high confidence)'}")
        print(f"      Saved Crop Path:    {crop_filename} ({crop.shape[1]}x{crop.shape[0]} px)")

    # 6. Save annotated image and verify outputs
    print(f"\n[6/6] Saving annotated image to '{out_annotated_path}'...")
    cv2.imwrite(str(out_annotated_path), annotated)

    # Verification of generated files
    print("\nVerifying output artifacts...")
    all_valid = True

    if not out_annotated_path.is_file() or out_annotated_path.stat().st_size == 0:
        print(f"[-] Annotated output file missing or empty: {out_annotated_path}")
        all_valid = False
    else:
        print(f"[+] Annotated image verified: {out_annotated_path} ({out_annotated_path.stat().st_size / 1024:.1f} KB)")

    for cpath in saved_crops:
        if not cpath.is_file() or cpath.stat().st_size == 0:
            print(f"[-] Plate crop file missing or empty: {cpath}")
            all_valid = False
        else:
            print(f"[+] Plate crop verified:      {cpath} ({cpath.stat().st_size / 1024:.1f} KB)")

    if all_valid:
        print("\n" + "=" * 70)
        print("[SUCCESS] Phase 5 Standalone Licence Plate Recognition Test PASSED!")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print("[-] Phase 5 Standalone Test FAILED during artifact verification.")
        print("=" * 70)

    return all_valid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CampusSecurityAI Phase 5 Standalone Plate Recognition Test")
    parser.add_argument("--image", default="data/test_images/2021_Hyundai_Alcazar_front_view.png", help="Path to test image")
    parser.add_argument("--model", default="models/license_plate.pt", help="Path to plate weights")
    parser.add_argument("--output", default="outputs/plate_test_annotated.jpg", help="Output annotated image path")
    parser.add_argument("--crops-dir", default="outputs/plate_crops", help="Output directory for plate crops")
    parser.add_argument("--device", default=None, help="Device ('0', 'cpu', or None for auto)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")

    args = parser.parse_args()

    success = run_standalone_test(
        image_path=args.image,
        model_path=args.model,
        output_annotated=args.output,
        crops_dir=args.crops_dir,
        device=args.device,
        conf_thresh=args.conf
    )

    sys.exit(0 if success else 1)
