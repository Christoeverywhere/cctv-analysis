"""
test_helmet_detection.py - Standalone Verification Script for CampusSecurityAI Phase 6
Tests pretrained motorcycle helmet detection independently on an image or video file.
Reports device, throughput, detection counts per verified class, and saves annotated artifacts.
"""

import argparse
from collections import Counter
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional
import cv2
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.helmet_detector import HelmetDetector, HelmetDetection
from processing.helmet_assessor import HelmetAssessor, HelmetClassification, VehicleHelmetAssessment


def process_image(
    image_path: Path,
    detector: HelmetDetector,
    assessor: Optional[HelmetAssessor],
    output_dir: Path
) -> Dict:
    """Run helmet detection on a single image and save artifacts."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError(f"Failed to decode image: {image_path}")

    h, w = frame.shape[:2]

    # Measure inference time
    t0 = time.perf_counter()
    detections = detector.detect(frame)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    counts = Counter(d.class_name for d in detections)

    # Annotate frame
    annotated = detector.annotate_frame(frame, detections)

    # Save annotated output
    output_image_path = output_dir / f"annotated_{image_path.name}"
    cv2.imwrite(str(output_image_path), annotated)

    # Save individual crops
    crops_dir = output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    saved_crops = []
    for i, det in enumerate(detections, start=1):
        crop = detector.crop_detection(frame, det, padding=6)
        if crop is not None:
            clean_name = det.class_name.lower().replace(" ", "_")
            crop_path = crops_dir / f"{image_path.stem}_{clean_name}_{i}.jpg"
            cv2.imwrite(str(crop_path), crop)
            saved_crops.append(str(crop_path))

    return {
        "frames_processed": 1,
        "latency_ms": latency_ms,
        "fps": 1000.0 / latency_ms if latency_ms > 0 else 0.0,
        "detections": detections,
        "class_counts": dict(counts),
        "annotated_path": str(output_image_path),
        "saved_crops": saved_crops,
        "resolution": (w, h)
    }


def process_video(
    video_path: Path,
    detector: HelmetDetector,
    output_dir: Path,
    max_frames: Optional[int] = None
) -> Dict:
    """Run helmet detection on a video stream and save annotated video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video file: {video_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if max_frames and max_frames < total_frames:
        target_frames = max_frames
    else:
        target_frames = total_frames

    output_video_path = output_dir / f"annotated_{video_path.stem}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (w, h))

    frame_idx = 0
    all_detections: List[HelmetDetection] = []
    total_latency_ms = 0.0

    print(f"      Processing video ({target_frames} frames)...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if max_frames and frame_idx > max_frames:
            break

        t0 = time.perf_counter()
        detections = detector.detect(frame, frame_index=frame_idx)
        step_ms = (time.perf_counter() - t0) * 1000.0

        total_latency_ms += step_ms
        all_detections.extend(detections)

        # Annotate and write
        annotated = detector.annotate_frame(frame, detections)
        writer.write(annotated)

        if frame_idx % 25 == 0 or frame_idx == target_frames:
            current_fps = (frame_idx / (total_latency_ms / 1000.0)) if total_latency_ms > 0 else 0.0
            print(f"      Frame {frame_idx}/{target_frames} - Latency: {step_ms:.1f}ms ({current_fps:.1f} FPS)")

    cap.release()
    writer.release()

    counts = Counter(d.class_name for d in all_detections)
    avg_latency = (total_latency_ms / frame_idx) if frame_idx > 0 else 0.0
    avg_fps = (frame_idx / (total_latency_ms / 1000.0)) if total_latency_ms > 0 else 0.0

    return {
        "frames_processed": frame_idx,
        "latency_ms": total_latency_ms,
        "avg_latency_ms": avg_latency,
        "fps": avg_fps,
        "detections": all_detections,
        "class_counts": dict(counts),
        "annotated_path": str(output_video_path),
        "resolution": (w, h)
    }


def run_standalone_test(
    input_path: str = "data/test_images/motorcycle_helmet.jpg",
    model_path: str = "models/helmet_detector.pt",
    output_dir: str = "outputs/helmet_detection",
    conf_threshold: float = 0.25,
    device: Optional[str] = None,
    max_frames: Optional[int] = None
) -> bool:
    """
    Run standalone helmet detection verification on image or video.

    Returns:
        True if execution succeeded and artifacts were created.
    """
    print("=" * 70)
    print("CampusSecurityAI - Phase 6 Standalone Helmet Detection Verification")
    print("=" * 70)

    in_file = Path(input_path)
    if not in_file.exists():
        print(f"[-] ERROR: Input file does not exist: {in_file.resolve()}")
        return False

    weights_file = Path(model_path)
    if not weights_file.exists():
        print(f"[-] ERROR: Model weights file not found: {weights_file.resolve()}")
        return False

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"\n[1/4] Loading Pretrained Helmet Detector from '{weights_file}'...")
    try:
        detector = HelmetDetector(
            model_path=weights_file,
            conf_threshold=conf_threshold,
            device=device
        )
        print(f"      Inference Device: {detector.device_name}")
        print(f"      Verified Classes: {detector.class_names}")
    except Exception as e:
        print(f"[-] ERROR: Failed to initialize HelmetDetector: {e}")
        return False

    # Check input type
    is_video = in_file.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")

    print(f"\n[2/4] Reading input media from '{in_file}'...")
    print(f"      Media Type: {'Video' if is_video else 'Image'}")
    print(f"      Confidence Threshold: {conf_threshold:.2f}")

    print("\n[3/4] Running helmet detection inference...")
    try:
        if is_video:
            results = process_video(
                video_path=in_file,
                detector=detector,
                output_dir=out_path,
                max_frames=max_frames
            )
        else:
            results = process_image(
                image_path=in_file,
                detector=detector,
                assessor=None,
                output_dir=out_path
            )
    except Exception as e:
        print(f"[-] ERROR during inference: {e}")
        return False

    print("\n[4/4] Verifying and reporting results...")
    print(f"      Frames Processed:   {results['frames_processed']}")
    print(f"      Measured Latency:   {results.get('latency_ms', 0):.2f} ms total")
    if "avg_latency_ms" in results:
        print(f"      Average Per-Frame:  {results['avg_latency_ms']:.2f} ms")
    print(f"      Measured FPS:       {results['fps']:.2f} FPS")
    print(f"      Total Detections:   {len(results['detections'])}")
    print("      Detections by Class:")
    if results["class_counts"]:
        for cls_name, count in results["class_counts"].items():
            print(f"        - {cls_name}: {count}")
    else:
        print("        - (None)")

    # Print individual detections if single image
    if not is_video and results["detections"]:
        print("\n      Detected Instances:")
        for idx, d in enumerate(results["detections"], start=1):
            coords = [int(round(c)) for c in d.bbox]
            print(f"        #{idx}: {d.class_name} (conf={d.confidence:.4f}) at bbox {coords}")

    annotated_path = Path(results["annotated_path"])
    if annotated_path.exists() and annotated_path.stat().st_size > 0:
        print(f"\n[+] Verified Artifact: {annotated_path} ({annotated_path.stat().st_size / 1024:.1f} KB)")
    else:
        print(f"[-] Missing or empty artifact at {annotated_path}")
        return False

    print("\n" + "=" * 70)
    print("[SUCCESS] Phase 6 Standalone Helmet Detection Verification PASSED!")
    print("=" * 70)
    return True


def main():
    parser = argparse.ArgumentParser(description="CampusSecurityAI - Phase 6 Helmet Detection Test")
    parser.add_argument("--input", "-i", default="data/test_images/motorcycle_helmet.jpg", help="Path to test image or video")
    parser.add_argument("--model", "-m", default="models/helmet_detector.pt", help="Path to helmet model weights")
    parser.add_argument("--output-dir", "-o", default="outputs/helmet_detection", help="Directory for output artifacts")
    parser.add_argument("--conf", "-c", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--device", "-d", default=None, help="Device ('0', 'cpu', None for auto)")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames to process if video")

    args = parser.parse_args()

    success = run_standalone_test(
        input_path=args.input,
        model_path=args.model,
        output_dir=args.output_dir,
        conf_threshold=args.conf,
        device=args.device,
        max_frames=args.max_frames
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
