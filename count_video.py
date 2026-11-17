"""
count_video.py - Full Video Entry/Exit Vehicle Counter for CampusSecurityAI
Combines VehicleTracker (YOLO11 + ByteTrack) with EntryExitCounter (virtual line geometry)
to detect vehicles, track trajectories, classify ENTRY/EXIT crossings, and output annotated
MP4 video and structured CSV crossing logs under outputs/.
"""

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple, Union
import cv2

from processing.entry_exit_counter import EntryExitCounter, VirtualLine, CrossingEvent
from tracking.vehicle_tracker import VehicleTracker


def process_video_counting(
    input_path: Path,
    output_video_path: Path,
    output_csv_path: Path,
    line_coords: Tuple[float, float, float, float] = (0.1, 0.5, 0.9, 0.5),
    entry_direction: str = "A_to_B",
    hysteresis_px: float = 10.0,
    ref_point: str = "bottom_center",
    allow_reentry: bool = True,
    model_path: str = "models/yolo11s.pt",
    conf_threshold: float = 0.25,
    device: str = None,
    camera_id: str = "cam_gate_1",
    max_frames: int = None,
    db_path: Optional[str] = None,
    run_id: Optional[str] = None
) -> dict:

    """
    Executes vehicle tracking and virtual line entry/exit counting on a video file.

    Returns:
        dict containing execution metrics, count totals, and file paths.
    """
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video file not found: {input_path.resolve()}")

    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)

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

    if width <= 0 or height <= 0 or total_frames == 0:
        cap.release()
        raise RuntimeError(f"Invalid or empty video file: dimensions {width}x{height}, total frames {total_frames}")

    print(f"[INFO] Video resolution: {width}x{height} | FPS: {fps:.2f} | Total frames: {total_frames}")

    # Initialize Tracker and Counter
    tracker = VehicleTracker(
        model_path=model_path,
        conf_threshold=conf_threshold,
        device=device
    )
    tracker.reset()

    virtual_line = VirtualLine(
        x1=line_coords[0],
        y1=line_coords[1],
        x2=line_coords[2],
        y2=line_coords[3],
        normalized=True
    )
    counter = EntryExitCounter(
        line=virtual_line,
        entry_direction=entry_direction,
        hysteresis_px=hysteresis_px,
        ref_point=ref_point,
        allow_reentry=allow_reentry,
        camera_id=camera_id
    )
    counter.reset()

    (ax, ay), (bx, by) = virtual_line.to_absolute(width, height)
    print(f"[INFO] Inference device: {tracker.device_name} (device arg: '{tracker.device}')")
    print(f"[INFO] Virtual Line endpoints: A=({ax:.1f}, {ay:.1f}) to B=({bx:.1f}, {by:.1f})")
    print(f"[INFO] Configured ENTRY direction: '{counter.entry_direction}'")

    # Initialize VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter for {output_video_path}")

    frame_count = 0
    start_time = time.perf_counter()
    recent_events_window = []  # Maintain recent events for visual highlight (last 15 frames)

    base_timestamp = datetime.now()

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
            video_sec = (frame_count - 1) / fps
            current_ts = (base_timestamp + timedelta(seconds=video_sec)).strftime("%Y-%m-%d %H:%M:%S")

            # 1. Run tracking inference
            tracked_vehicles = tracker.track(frame, persist=True)

            # 2. Check line crossing events
            new_events = counter.update(
                tracked_vehicles=tracked_vehicles,
                frame_idx=frame_count,
                frame_width=width,
                frame_height=height,
                video_time_sec=video_sec,
                timestamp=current_ts
            )

            # Update recent events for display window
            if new_events:
                for ev in new_events:
                    print(f"  >>> [FRAME {frame_count}] {ev.direction} CONFIRMED: Track #{ev.tracking_id} ({ev.vehicle_class.upper()}, conf: {ev.confidence:.2f})")
                    recent_events_window.append((frame_count, ev))

            # Prune events older than 15 frames
            recent_events_window = [e for e in recent_events_window if (frame_count - e[0]) <= 15]
            active_recent_events = [e[1] for e in recent_events_window]

            # 3. Draw annotations and counting overlay
            annotated = tracker.annotate_frame(frame, tracked_vehicles)
            final_frame = counter.draw_overlay(
                frame=annotated,
                tracked_vehicles=tracked_vehicles,
                recent_events=active_recent_events,
                show_hud=True
            )

            writer.write(final_frame)

            # Periodic progress logging
            if frame_count % 30 == 0 or (total_frames > 0 and frame_count == total_frames):
                elapsed_so_far = time.perf_counter() - start_time
                avg_fps_so_far = frame_count / elapsed_so_far if elapsed_so_far > 0 else 0
                pct = f"({(frame_count / total_frames * 100):.1f}%)" if total_frames > 0 else ""
                print(
                    f"  Frame {frame_count}/{total_frames} {pct} - "
                    f"Avg FPS: {avg_fps_so_far:.2f} - "
                    f"Entries: {counter.total_entries} - "
                    f"Exits: {counter.total_exits} - "
                    f"Active: {len(tracked_vehicles)}"
                )

    finally:
        cap.release()
        writer.release()

    total_elapsed = time.perf_counter() - start_time
    avg_fps = frame_count / total_elapsed if total_elapsed > 0 else 0.0

    # Write CSV report of all confirmed crossings
    with open(output_csv_path, mode="w", newline="", encoding="utf-8") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow([
            "timestamp",
            "video_time_sec",
            "frame_index",
            "tracking_id",
            "vehicle_class",
            "direction",
            "confidence",
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
            "camera_id"
        ])
        for event in counter.all_events:
            csv_writer.writerow(event.to_csv_row())

    # Optional SQLite persistence (Phase 7)
    db_events_inserted = 0
    if db_path:
        from database import DatabaseManager, EventRepository, SecurityEventRecord
        db_mgr = DatabaseManager(db_path)
        repo = EventRepository(db_mgr)
        active_run_id = run_id or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        for event in counter.all_events:
            evt_id = EventRepository.generate_event_id(
                processing_run_id=active_run_id,
                camera_id=event.camera_id,
                event_type="ENTRY_EXIT",
                track_id=event.tracking_id,
                frame_index=event.frame_index,
                qualifier=event.direction
            )
            rec = SecurityEventRecord(
                event_id=evt_id,
                event_type="ENTRY_EXIT",
                timestamp=event.timestamp,
                camera_id=event.camera_id,
                processing_run_id=active_run_id,
                track_id=event.tracking_id,
                vehicle_class=event.vehicle_class,
                direction=event.direction,
                plate_confidence=event.confidence,
                frame_index=event.frame_index,
                video_time_sec=event.video_time_sec,
                bbox=event.bbox,
                needs_review=False,
                review_status="CONFIRMED"
            )
            inserted, _ = repo.insert_event(rec)
            if inserted:
                db_events_inserted += 1

        print(f"[INFO] Persisted {db_events_inserted} crossing events to SQLite database: {db_path}")

    metrics = {
        "processed_frames": frame_count,
        "total_video_frames": total_frames,
        "elapsed_seconds": round(total_elapsed, 3),
        "average_fps": round(avg_fps, 2),
        "total_entries": counter.total_entries,
        "total_exits": counter.total_exits,
        "net_inside": counter.total_entries - counter.total_exits,
        "total_crossing_events": len(counter.all_events),
        "db_events_inserted": db_events_inserted,
        "output_video_path": str(output_video_path.resolve()),
        "output_video_size_bytes": output_video_path.stat().st_size if output_video_path.is_file() else 0,
        "output_csv_path": str(output_csv_path.resolve()),
        "output_csv_size_bytes": output_csv_path.stat().st_size if output_csv_path.is_file() else 0,
        "device_name": tracker.device_name
    }

    return metrics



def parse_line_coords(coords_str: str) -> Tuple[float, float, float, float]:
    """Parses 'x1,y1,x2,y2' string into a tuple of 4 floats."""
    parts = [float(p.strip()) for p in coords_str.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"Expected 4 comma-separated values (x1,y1,x2,y2), got '{coords_str}'")
    return (parts[0], parts[1], parts[2], parts[3])


def main():
    parser = argparse.ArgumentParser(description="CampusSecurityAI Vehicle Entry/Exit Video Counter")
    parser.add_argument(
        "--input", "-i", type=str, default="data/test_videos/sample_feed.mp4",
        help="Path to input video file (default: data/test_videos/sample_feed.mp4)"
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Path for output annotated MP4 (default: outputs/counted_<input_name>.mp4)"
    )
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Path for output crossing events CSV (default: outputs/crossings_<input_name>.csv)"
    )
    parser.add_argument(
        "--line", "-l", type=parse_line_coords, default=(0.1, 0.5, 0.9, 0.5),
        help="Normalized virtual line coordinates x1,y1,x2,y2 in [0.0, 1.0] (default: 0.1,0.5,0.9,0.5)"
    )
    parser.add_argument(
        "--direction", "-d", type=str, default="A_to_B",
        help="Entry direction: 'A_to_B', 'B_to_A', 'top_to_bottom', 'bottom_to_top', 'left_to_right', 'right_to_left' (default: A_to_B)"
    )
    parser.add_argument(
        "--hysteresis", type=float, default=10.0,
        help="Hysteresis margin in pixels to reject line jitter (default: 10.0)"
    )
    parser.add_argument(
        "--ref-point", type=str, default="bottom_center", choices=["bottom_center", "center", "top_center"],
        help="Vehicle reference point on bounding box (default: bottom_center)"
    )
    parser.add_argument(
        "--no-reentry", action="store_true",
        help="Disable allowing a vehicle to cross again in opposite direction"
    )
    parser.add_argument(
        "--model", "-m", type=str, default="models/yolo11s.pt",
        help="Path to YOLO weights (default: models/yolo11s.pt)"
    )
    parser.add_argument(
        "--conf", "-c", type=float, default=0.25,
        help="Confidence threshold (default: 0.25)"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Inference device ('0', 'cpu', None for auto)"
    )
    parser.add_argument(
        "--camera-id", type=str, default="cam_gate_main",
        help="Camera identifier for audit logs (default: cam_gate_main)"
    )
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Limit maximum frames to process"
    )
    parser.add_argument(
        "--db", type=str, default=None,
        help="Path to SQLite database to persist crossing events (Phase 7)"
    )
    parser.add_argument(
        "--run-id", type=str, default=None,
        help="Processing run identifier for SQLite event deduplication"
    )

    args = parser.parse_args()

    input_p = Path(args.input)
    if args.output:
        output_p = Path(args.output)
    else:
        output_p = Path("outputs") / f"counted_{input_p.stem}.mp4"

    if args.csv:
        csv_p = Path(args.csv)
    else:
        csv_p = Path("outputs") / f"crossings_{input_p.stem}.csv"

    try:
        metrics = process_video_counting(
            input_path=input_p,
            output_video_path=output_p,
            output_csv_path=csv_p,
            line_coords=args.line,
            entry_direction=args.direction,
            hysteresis_px=args.hysteresis,
            ref_point=args.ref_point,
            allow_reentry=not args.no_reentry,
            model_path=args.model,
            conf_threshold=args.conf,
            device=args.device,
            camera_id=args.camera_id,
            max_frames=args.max_frames,
            db_path=args.db,
            run_id=args.run_id
        )


        print("\n" + "=" * 65)
        print(" Video Entry/Exit Counting Complete")
        print("=" * 65)
        print(f"Output Video:         {metrics['output_video_path']} ({metrics['output_video_size_bytes']} bytes)")
        print(f"Output CSV Log:       {metrics['output_csv_path']} ({metrics['output_csv_size_bytes']} bytes)")
        print(f"Frames Processed:     {metrics['processed_frames']}")
        print(f"Total Execution Time: {metrics['elapsed_seconds']} s")
        print(f"Measured Average FPS: {metrics['average_fps']}")
        print(f"Total ENTRIES:        {metrics['total_entries']}")
        print(f"Total EXITS:          {metrics['total_exits']}")
        print(f"Net Inside:           {metrics['net_inside']}")
        print(f"Total Crossing Events:{metrics['total_crossing_events']}")
        print(f"Inference Device:     {metrics['device_name']}")
        print("=" * 65)
        return 0

    except Exception as e:
        print(f"\n[ERROR] Entry/Exit video counting failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
