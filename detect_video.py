"""
detect_video.py - Video Vehicle Detection Inference for CampusSecurityAI
Processes a local video file frame-by-frame using VehicleDetector, draws vehicle
bounding boxes and telemetry, preserves video FPS, and writes the annotated output MP4.
"""

import argparse
from pathlib import Path
import sys
import time
import cv2
import numpy as np

from detection.vehicle_detector import VehicleDetector


def process_video(
    input_path: Path,
    output_path: Path,
    model_path: str = "models/yolo11s.pt",
    conf_threshold: float = 0.25,
    device: str = None,
    max_frames: int = None
) -> dict:
    """
    Runs vehicle detection across all frames of a video and writes annotated output.

    Returns:
        dict containing execution metrics (total_frames, elapsed_sec, avg_fps, output_path).
    """
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video file not found: {input_path.resolve()}")

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n[INFO] Opening input video: {input_path.resolve()}")
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video stream from {input_path}")

    # Video properties
    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = orig_fps if (orig_fps > 0 and orig_fps < 240) else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video dimensions: {width}x{height}")

    print(f"[INFO] Video resolution: {width}x{height} | FPS: {fps:.2f} | Total frames: {total_frames}")

    # Initialize detector
    detector = VehicleDetector(
        model_path=model_path,
        conf_threshold=conf_threshold,
        device=device
    )
    print(f"[INFO] Using inference device: {detector.device_name} (device arg: '{detector.device}')")

    # Initialize VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for {output_path}")

    frame_count = 0
    total_detections_count = 0
    start_time = time.perf_counter()

    try:
        while True:
            if max_frames and frame_count >= max_frames:
                print(f"[INFO] Reached requested max frames limit ({max_frames}). Stopping.")
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_count += 1
            frame_t0 = time.perf_counter()

            # Run detection
            detections = detector.detect(frame)
            total_detections_count += len(detections)

            # Annotate
            annotated = detector.annotate_frame(frame, detections)

            # Add upper status banner with FPS and counts
            frame_ms = (time.perf_counter() - frame_t0) * 1000
            current_fps = 1000.0 / frame_ms if frame_ms > 0 else 0
            banner_text = f"CampusSecurityAI | Vehicles: {len(detections)} | Inf: {frame_ms:.1f}ms ({current_fps:.1f} FPS) | {detector.device_name}"
            
            # Subtle dark banner overlay on top
            cv2.rectangle(annotated, (0, 0), (width, 32), (20, 20, 20), -1)
            cv2.putText(
                annotated,
                banner_text,
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 200),
                1,
                cv2.LINE_AA
            )

            writer.write(annotated)

            # Progress log every 30 frames or on completion
            if frame_count % 30 == 0 or (total_frames > 0 and frame_count == total_frames):
                elapsed_so_far = time.perf_counter() - start_time
                avg_fps_so_far = frame_count / elapsed_so_far if elapsed_so_far > 0 else 0
                pct = f"({(frame_count / total_frames * 100):.1f}%)" if total_frames > 0 else ""
                print(f"  Frame {frame_count}/{total_frames} {pct} - Avg FPS: {avg_fps_so_far:.2f} - Active Vehicles: {len(detections)}")

    finally:
        cap.release()
        writer.release()

    total_elapsed = time.perf_counter() - start_time
    avg_fps = frame_count / total_elapsed if total_elapsed > 0 else 0.0

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Output video was not successfully written to {output_path}")

    metrics = {
        "processed_frames": frame_count,
        "total_video_frames": total_frames,
        "elapsed_seconds": round(total_elapsed, 3),
        "average_fps": round(avg_fps, 2),
        "total_detections": total_detections_count,
        "output_path": str(output_path.resolve()),
        "output_size_bytes": output_path.stat().st_size,
        "device_name": detector.device_name
    }

    return metrics


def main():
    parser = argparse.ArgumentParser(description="CampusSecurityAI Video Vehicle Detector")
    parser.add_argument("--input", "-i", type=str, required=True, help="Path to input video file")
    parser.add_argument("--output", "-o", type=str, default=None, help="Path for output annotated MP4")
    parser.add_argument("--model", "-m", type=str, default="models/yolo11s.pt", help="Path to YOLO weights")
    parser.add_argument("--conf", "-c", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--device", "-d", type=str, default=None, help="Inference device ('0', 'cpu', None for auto)")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit maximum frames to process")

    args = parser.parse_args()

    input_p = Path(args.input)
    if args.output:
        output_p = Path(args.output)
    else:
        out_name = f"annotated_{input_p.stem}.mp4"
        output_p = Path("outputs") / out_name

    try:
        metrics = process_video(
            input_path=input_p,
            output_path=output_p,
            model_path=args.model,
            conf_threshold=args.conf,
            device=args.device,
            max_frames=args.max_frames
        )

        print("\n" + "=" * 65)
        print(" Video Processing Complete")
        print("=" * 65)
        print(f"Output Video:      {metrics['output_path']}")
        print(f"Output File Size:  {metrics['output_size_bytes']} bytes")
        print(f"Frames Processed:  {metrics['processed_frames']}")
        print(f"Total Time:        {metrics['elapsed_seconds']} s")
        print(f"Average FPS:       {metrics['average_fps']}")
        print(f"Inference Device:  {metrics['device_name']}")
        print("=" * 65)
        return 0

    except Exception as e:
        print(f"\n[ERROR] Video processing failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
