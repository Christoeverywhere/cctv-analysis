"""
track_video.py - Persistent Vehicle Tracking Video Demonstration for CampusSecurityAI
Processes a video sequentially using VehicleTracker with ByteTrack, preserves video FPS
and dimensions, renders persistent tracking IDs and telemetry, and outputs MP4 to outputs/.
"""

import argparse
from pathlib import Path
import sys
import time
import cv2

from tracking.vehicle_tracker import VehicleTracker


def run_video_tracking(
    input_path: Path,
    output_path: Path,
    model_path: str = "models/yolo11s.pt",
    tracker_config: str = "bytetrack.yaml",
    conf_threshold: float = 0.25,
    device: str = None,
    max_frames: int = None
) -> dict:
    """
    Executes sequential ByteTrack tracking across all frames of a video and writes the annotated MP4.

    Returns:
        Dictionary containing tracking metrics and execution telemetry.
    """
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video file not found: {input_path.resolve()}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n[INFO] Opening input video: {input_path.resolve()}")
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video stream from {input_path}")

    # Read video properties
    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = orig_fps if (orig_fps > 0 and orig_fps < 240) else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video dimensions: {width}x{height}")

    print(f"[INFO] Video resolution: {width}x{height} | FPS: {fps:.2f} | Total frames: {total_frames}")

    # Initialize tracker
    tracker = VehicleTracker(
        model_path=model_path,
        tracker_config=tracker_config,
        conf_threshold=conf_threshold,
        device=device
    )
    # Ensure fresh tracker state for new video
    tracker.reset()
    print(f"[INFO] Initialized VehicleTracker: {tracker.device_name} (device: '{tracker.device}')")
    print(f"[INFO] Tracker algorithm: ByteTrack ({tracker_config})")

    # Initialize VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}")

    frame_count = 0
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

            # Run tracking inference with persistence
            tracked_vehicles = tracker.track(frame, persist=True)

            # Annotate bounding boxes and persistent tracking tags
            annotated = tracker.annotate_frame(frame, tracked_vehicles)

            # Calculate instantaneous frame telemetry
            frame_ms = (time.perf_counter() - frame_t0) * 1000
            current_fps = 1000.0 / frame_ms if frame_ms > 0 else 0

            # Render top telemetry status bar
            banner_text = (
                f"CampusSecurityAI Track | Active: {len(tracked_vehicles)} | "
                f"Total IDs: {len(tracker.all_seen_track_ids)} | "
                f"Inf: {frame_ms:.1f}ms ({current_fps:.1f} FPS) | {tracker.device_name}"
            )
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

            # Log periodic progress
            if frame_count % 30 == 0 or (total_frames > 0 and frame_count == total_frames):
                elapsed_so_far = time.perf_counter() - start_time
                avg_fps_so_far = frame_count / elapsed_so_far if elapsed_so_far > 0 else 0
                pct = f"({(frame_count / total_frames * 100):.1f}%)" if total_frames > 0 else ""
                print(
                    f"  Frame {frame_count}/{total_frames} {pct} - "
                    f"Avg FPS: {avg_fps_so_far:.2f} - "
                    f"Active: {len(tracked_vehicles)} - "
                    f"Unique IDs: {len(tracker.all_seen_track_ids)}"
                )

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
        "unique_track_ids": len(tracker.all_seen_track_ids),
        "track_ids_seen": sorted(list(tracker.all_seen_track_ids)),
        "output_path": str(output_path.resolve()),
        "output_size_bytes": output_path.stat().st_size,
        "device_name": tracker.device_name
    }

    return metrics


def main():
    parser = argparse.ArgumentParser(description="CampusSecurityAI ByteTrack Video Vehicle Tracker")
    parser.add_argument(
        "--input", "-i", type=str, default="data/test_videos/sample_feed.mp4",
        help="Path to input video file (default: data/test_videos/sample_feed.mp4)"
    )
    parser.add_argument(
        "--output", "-o", type=str, default="outputs/tracked_sample_feed.mp4",
        help="Path for output annotated MP4 (default: outputs/tracked_sample_feed.mp4)"
    )
    parser.add_argument(
        "--model", "-m", type=str, default="models/yolo11s.pt",
        help="Path to YOLO weights (default: models/yolo11s.pt)"
    )
    parser.add_argument(
        "--tracker", "-t", type=str, default="bytetrack.yaml",
        help="Tracker config file (default: bytetrack.yaml)"
    )
    parser.add_argument(
        "--conf", "-c", type=float, default=0.25,
        help="Confidence threshold (default: 0.25)"
    )
    parser.add_argument(
        "--device", "-d", type=str, default=None,
        help="Inference device ('0', 'cpu', None for auto)"
    )
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Limit maximum frames to process"
    )

    args = parser.parse_args()

    input_p = Path(args.input)
    output_p = Path(args.output)

    try:
        metrics = run_video_tracking(
            input_path=input_p,
            output_path=output_p,
            model_path=args.model,
            tracker_config=args.tracker,
            conf_threshold=args.conf,
            device=args.device,
            max_frames=args.max_frames
        )

        print("\n" + "=" * 65)
        print(" ByteTrack Vehicle Tracking Complete")
        print("=" * 65)
        print(f"Output Video:        {metrics['output_path']}")
        print(f"Output File Size:    {metrics['output_size_bytes']} bytes")
        print(f"Frames Processed:    {metrics['processed_frames']}")
        print(f"Total Execution Time:{metrics['elapsed_seconds']} s")
        print(f"Measured Average FPS:{metrics['average_fps']}")
        print(f"Unique Track IDs:    {metrics['unique_track_ids']} (IDs: {metrics['track_ids_seen']})")
        print(f"Inference Device:    {metrics['device_name']}")
        print("=" * 65)
        return 0

    except Exception as e:
        print(f"\n[ERROR] Video tracking failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
