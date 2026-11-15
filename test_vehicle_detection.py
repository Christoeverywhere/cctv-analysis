"""
test_vehicle_detection.py - Smoke test for Pretrained Vehicle Detection
Downloads an official Ultralytics sample image, executes inference on GPU/CPU,
saves annotated results in outputs/, and verifies dimensions and detection outputs.
"""

from pathlib import Path
import sys
import urllib.request
import cv2

from detection.vehicle_detector import VehicleDetector


SAMPLE_IMAGE_URLS = [
    "https://ultralytics.com/images/bus.jpg",
    "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg"
]
LOCAL_SAMPLE_PATH = Path("data/test_images/bus.jpg")
OUTPUT_DIR = Path("outputs")
OUTPUT_IMAGE_PATH = OUTPUT_DIR / "annotated_bus.jpg"


def download_sample_image(destination: Path) -> Path:
    """Download official sample image with fallback."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 0:
        print(f"[INFO] Sample image already cached at: {destination.resolve()} ({destination.stat().st_size} bytes)")
        return destination

    print(f"[INFO] Downloading sample image to {destination}...")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    last_error = None
    for url in SAMPLE_IMAGE_URLS:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
                destination.write_bytes(data)
                print(f"[SUCCESS] Downloaded {len(data)} bytes from {url}")
                return destination
        except Exception as e:
            last_error = e
            print(f"[WARN] Failed downloading from {url}: {e}")

    raise RuntimeError(f"Could not download sample image from any mirror: {last_error}")


def main():
    print("=" * 65)
    print(" CampusSecurityAI - Phase 2 Vehicle Detection Smoke Test")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Download/Verify sample image
    try:
        sample_path = download_sample_image(LOCAL_SAMPLE_PATH)
    except Exception as e:
        print(f"[FAIL] Error acquiring sample image: {e}")
        return 1

    # 2. Initialize Detector (GPU with automatic fallback)
    print("\n--- Initializing VehicleDetector ---")
    try:
        detector = VehicleDetector(model_path="models/yolo11s.pt", conf_threshold=0.25)
    except Exception as e:
        print(f"[FAIL] Error initializing detector: {e}")
        return 1

    print(f"Active Device:       {detector.device}")
    print(f"Device Name:         {detector.device_name}")
    print(f"Model Path:          {detector.model_path.resolve()}")
    print(f"Target Classes:      {list(detector.target_classes.values())}")

    # 3. Read image with OpenCV
    orig_bgr = cv2.imread(str(sample_path))
    if orig_bgr is None:
        print(f"[FAIL] OpenCV could not decode image at {sample_path}")
        return 1
    h, w, c = orig_bgr.shape
    print(f"Input Image Size:    {w}x{h} (channels: {c})")

    # 4. Run Detection on Primary Device (GPU)
    print("\n--- Running Inference (Primary Device) ---")
    try:
        detections = detector.detect(orig_bgr)
    except Exception as e:
        print(f"[FAIL] Inference failed: {e}")
        return 1

    print(f"Total Vehicles Detected: {len(detections)}")
    for i, det in enumerate(detections, 1):
        x1, y1, x2, y2 = det.bbox
        print(f"  [{i}] Class: {det.class_name.upper():<10} Confidence: {det.confidence:.4f} "
              f"BBox: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")

    # 5. Annotate and Save Output Image
    print("\n--- Annotating and Saving Output Image ---")
    annotated_bgr = detector.annotate_frame(orig_bgr, detections)
    success = cv2.imwrite(str(OUTPUT_IMAGE_PATH), annotated_bgr)
    if not success or not OUTPUT_IMAGE_PATH.is_file():
        print(f"[FAIL] Failed to save annotated image to {OUTPUT_IMAGE_PATH}")
        return 1

    out_file_size = OUTPUT_IMAGE_PATH.stat().st_size
    readback = cv2.imread(str(OUTPUT_IMAGE_PATH))
    out_h, out_w, _ = readback.shape
    print(f"[SUCCESS] Saved annotated image: {OUTPUT_IMAGE_PATH.resolve()}")
    print(f"Output File Size:    {out_file_size} bytes")
    print(f"Output Resolution:   {out_w}x{out_h} (preserves input: {out_w == w and out_h == h})")

    # 6. Verify CPU Fallback Execution
    print("\n--- Verifying CPU Fallback Execution ---")
    try:
        cpu_detector = VehicleDetector(model_path="models/yolo11s.pt", conf_threshold=0.25, device="cpu")
        cpu_detections = cpu_detector.detect(orig_bgr)
        print(f"[PASS] CPU inference executed successfully. Found {len(cpu_detections)} vehicle(s).")
    except Exception as e:
        print(f"[FAIL] CPU fallback inference failed: {e}")
        return 1

    print("\n" + "=" * 65)
    print(">> Phase 2 Vehicle Detection Smoke Test PASSED.")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(main())
