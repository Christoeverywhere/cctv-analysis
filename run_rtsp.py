"""
run_rtsp.py - Dedicated Secure Live RTSP CCTV Processing Entry Point
CampusSecurityAI - Phase 11: Decoupled Live Camera Stream Ingestion

Usage:
    # 1. Using environment variable (RECOMMENDED for security):
    $env:CAMPUS_RTSP_URL="rtsp://admin:password@192.168.1.100:554/stream1"
    python run_rtsp.py --camera-id cam_gate_main --db data/campus_security.db

    # 2. Specifying URL directly:
    python run_rtsp.py --rtsp-url "rtsp://192.168.1.100:554/live" --camera-id cam_gate_main

    # 3. Tuning bounded queue and reconnect backoff:
    python run_rtsp.py --camera-id cam_gate_01 --queue-size 5 --drop-policy drop_oldest \
                       --reconnect-delay 1.0 --max-reconnect-delay 30.0 --db data/campus_security.db
"""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import sys
import threading
from typing import Optional

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rtsp.capture_worker import RTSPStreamConfig, sanitize_rtsp_url
from rtsp.live_pipeline import run_live_rtsp_pipeline


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CampusSecurityAI - Secure Live RTSP CCTV Video Pipeline (Phase 11)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Camera & Stream Ingestion
    cam_group = parser.add_argument_group("Camera Ingestion & Network")
    cam_group.add_argument(
        "--camera-id",
        default="cam_gate_main",
        help="Unique camera identifier string (e.g. cam_gate_01, cam_north_exit)"
    )
    cam_group.add_argument(
        "--rtsp-url",
        default=None,
        help="RTSP camera endpoint URL. If omitted, falls back to environment variable."
    )
    cam_group.add_argument(
        "--env-url",
        default="CAMPUS_RTSP_URL",
        help="Name of environment variable containing the RTSP stream URL or credentials"
    )
    cam_group.add_argument(
        "--queue-size",
        type=int,
        default=10,
        help="Capacity of thread-safe bounded frame queue"
    )
    cam_group.add_argument(
        "--drop-policy",
        choices=["drop_oldest", "drop_newest"],
        default="drop_oldest",
        help="Policy for frame buffer overflow. 'drop_oldest' prioritizes low-latency real-time view."
    )
    cam_group.add_argument(
        "--read-timeout",
        type=float,
        default=5.0,
        help="Timeout in seconds for stalled or blocked frame reads before triggering reconnect"
    )
    cam_group.add_argument(
        "--reconnect-delay",
        type=float,
        default=1.0,
        help="Initial backoff delay in seconds for reconnection attempts"
    )
    cam_group.add_argument(
        "--max-reconnect-delay",
        type=float,
        default=30.0,
        help="Maximum backoff cap in seconds for reconnection attempts"
    )
    cam_group.add_argument(
        "--max-reconnect-attempts",
        type=int,
        default=None,
        help="Maximum reconnection retries before stopping (None for infinite retries)"
    )
    cam_group.add_argument(
        "--transport",
        choices=["tcp", "udp"],
        default="tcp",
        help="Underlying RTSP transport protocol"
    )

    # Database & Storage
    store_group = parser.add_argument_group("Storage, Database & Evidence")
    store_group.add_argument(
        "--db",
        default="data/campus_security.db",
        help="Path to SQLite database file for event persistence"
    )
    store_group.add_argument(
        "--evidence-dir",
        default=None,
        help="Directory to save image crops (crossings, plates, helmet violations)"
    )
    store_group.add_argument(
        "--output-csv",
        default=None,
        help="Path for output structured CSV audit log"
    )
    store_group.add_argument(
        "--run-id",
        default=None,
        help="Session/run identifier for idempotent deduplication"
    )
    store_group.add_argument(
        "--status-file",
        default=None,
        help="Path for writing JSON camera lifecycle status file"
    )

    # Virtual Line & Counting
    count_group = parser.add_argument_group("Virtual Line Counting")
    count_group.add_argument(
        "--line",
        default="0.1,0.5,0.9,0.5",
        help="Virtual counting line coordinates x1,y1,x2,y2 (normalized 0.0 to 1.0)"
    )
    count_group.add_argument(
        "--direction",
        default="A_to_B",
        help="Crossing direction mapping ('A_to_B', 'B_to_A', 'bottom_to_top', 'top_to_bottom')"
    )
    count_group.add_argument(
        "--hysteresis",
        type=float,
        default=10.0,
        help="Pixel distance hysteresis threshold to reject boundary bounce"
    )

    # Models & Thresholds
    model_group = parser.add_argument_group("Models & Detector Thresholds")
    model_group.add_argument(
        "--vehicle-model",
        default="models/yolo11s.pt",
        help="Path to YOLO vehicle detection model weights"
    )
    model_group.add_argument(
        "--plate-model",
        default="models/license_plate.pt",
        help="Path to YOLO licence plate detection model weights"
    )
    model_group.add_argument(
        "--helmet-model",
        default="models/helmet_detector.pt",
        help="Path to YOLO motorcycle helmet detection model weights"
    )
    model_group.add_argument(
        "--conf-vehicle",
        type=float,
        default=0.25,
        help="Vehicle detection confidence threshold"
    )
    model_group.add_argument(
        "--conf-plate",
        type=float,
        default=0.25,
        help="Licence plate detection confidence threshold"
    )
    model_group.add_argument(
        "--conf-helmet",
        type=float,
        default=0.25,
        help="Motorcycle helmet detection confidence threshold"
    )
    model_group.add_argument(
        "--ocr-interval",
        type=int,
        default=5,
        help="Frame interval for running OCR inference per active track"
    )
    model_group.add_argument(
        "--device",
        default=None,
        help="Compute device ('cuda', '0', 'cpu', or auto-select)"
    )

    # Feature Toggles & Limits
    exec_group = parser.add_argument_group("Execution Controls")
    exec_group.add_argument(
        "--skip-counting",
        action="store_true",
        help="Disable virtual line entry/exit counting"
    )
    exec_group.add_argument(
        "--skip-plate",
        action="store_true",
        help="Disable licence plate detection & OCR"
    )
    exec_group.add_argument(
        "--skip-helmet",
        action="store_true",
        help="Disable motorcycle helmet safety assessment"
    )
    exec_group.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop processing after receiving this number of frames"
    )
    exec_group.add_argument(
        "--duration-sec",
        type=float,
        default=None,
        help="Stop processing after this many seconds of operation"
    )

    return parser.parse_args()


def resolve_rtsp_url(args: argparse.Namespace) -> str:
    """
    Resolve camera URL securely from command line argument or environment variable.
    Prevents credentials from needing to be hardcoded in scripts or files.
    """
    # 1. Direct CLI argument
    if args.rtsp_url and str(args.rtsp_url).strip():
        return str(args.rtsp_url).strip()

    # 2. Camera-specific environment variable (e.g. CAMPUS_RTSP_URL_CAM_01)
    cam_env_var = f"{args.env_url}_{args.camera_id.upper()}"
    if cam_env_var in os.environ and os.environ[cam_env_var].strip():
        return os.environ[cam_env_var].strip()

    # 3. Global environment variable (e.g. CAMPUS_RTSP_URL)
    if args.env_url in os.environ and os.environ[args.env_url].strip():
        return os.environ[args.env_url].strip()

    # 4. Assembled credentials from user/password/host env vars
    user = os.environ.get("CAMPUS_RTSP_USER", "")
    pwd = os.environ.get("CAMPUS_RTSP_PASS", "") or os.environ.get("CAMPUS_RTSP_PASSWORD", "")
    host = os.environ.get("CAMPUS_RTSP_HOST", "")
    port = os.environ.get("CAMPUS_RTSP_PORT", "554")
    path = os.environ.get("CAMPUS_RTSP_PATH", "")

    if host:
        if user and pwd:
            return f"rtsp://{user}:{pwd}@{host}:{port}/{path}".rstrip("/")
        else:
            return f"rtsp://{host}:{port}/{path}".rstrip("/")

    return ""


def validate_configuration(args: argparse.Namespace, raw_url: str) -> None:
    """Validate arguments and file dependencies before attempting network connection."""
    errors = []

    if not raw_url:
        errors.append(
            f"No RTSP camera URL provided. Either pass --rtsp-url or set environment variable "
            f"'{args.env_url}' (or CAMPUS_RTSP_USER / CAMPUS_RTSP_PASS / CAMPUS_RTSP_HOST)."
        )

    # Validate virtual line coordinates
    try:
        coords = [float(x.strip()) for x in args.line.split(",")]
        if len(coords) != 4:
            errors.append(f"--line must contain exactly 4 comma-separated numbers (got {len(coords)}).")
        for c in coords:
            if not (0.0 <= c <= 1.0):
                errors.append(f"--line coordinates must be in [0.0, 1.0], got {coords}.")
                break
    except Exception as e:
        errors.append(f"Invalid --line coordinate format: {e}")

    # Validate model weights
    if not args.skip_counting:
        p_veh = Path(args.vehicle_model)
        if not p_veh.is_file():
            errors.append(f"Vehicle detector model weights not found at '{p_veh.resolve()}'.")

    if not args.skip_plate:
        p_plate = Path(args.plate_model)
        if not p_plate.is_file():
            errors.append(f"Licence plate model weights not found at '{p_plate.resolve()}'.")

    if not args.skip_helmet:
        p_helmet = Path(args.helmet_model)
        if not p_helmet.is_file():
            errors.append(f"Helmet detector model weights not found at '{p_helmet.resolve()}'.")

    # Validate queue size
    if args.queue_size <= 0:
        errors.append(f"--queue-size must be greater than zero, got {args.queue_size}.")

    if errors:
        print("\n" + "!" * 70, file=sys.stderr)
        print("CONFIGURATION VALIDATION FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  • {err}", file=sys.stderr)
        print("!" * 70 + "\n", file=sys.stderr)
        sys.exit(1)


def main():
    args = parse_arguments()

    raw_url = resolve_rtsp_url(args)
    validate_configuration(args, raw_url)

    line_vals = [float(x.strip()) for x in args.line.split(",")]
    status_p = Path(args.status_file) if args.status_file else None

    # Construct camera config
    cam_config = RTSPStreamConfig(
        camera_id=args.camera_id,
        rtsp_url=raw_url,
        queue_size=args.queue_size,
        drop_policy=args.drop_policy,
        initial_reconnect_delay=args.reconnect_delay,
        max_reconnect_delay=args.max_reconnect_delay,
        max_reconnect_attempts=args.max_reconnect_attempts,
        read_timeout_sec=args.read_timeout,
        ffmpeg_transport=args.transport,
        status_file=status_p
    )

    # Set up graceful shutdown event and signal handlers
    stop_event = threading.Event()

    def handle_signal(sig, frame):
        sig_name = signal.Signals(sig).name if hasattr(signal, "Signals") else str(sig)
        print(f"\n[SIGNAL] Received {sig_name}. Initiating graceful shutdown...")
        stop_event.set()

    signal.signal(signal.SIGINT, handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handle_signal)

    try:
        metrics = run_live_rtsp_pipeline(
            camera_config=cam_config,
            output_csv=args.output_csv,
            evidence_dir=args.evidence_dir,
            db_path=args.db,
            run_id=args.run_id,
            line_coords=(line_vals[0], line_vals[1], line_vals[2], line_vals[3]),
            entry_direction=args.direction,
            hysteresis_px=args.hysteresis,
            vehicle_model_path=args.vehicle_model,
            plate_model_path=args.plate_model,
            helmet_model_path=args.helmet_model,
            conf_vehicle=args.conf_vehicle,
            conf_plate=args.conf_plate,
            conf_helmet=args.conf_helmet,
            ocr_interval_frames=args.ocr_interval,
            max_frames=args.max_frames,
            max_duration_sec=args.duration_sec,
            device=args.device,
            skip_counting=args.skip_counting,
            skip_plate=args.skip_plate,
            skip_helmet=args.skip_helmet,
            stop_event=stop_event
        )
        sys.exit(0)
    except Exception as e:
        sanitized_err = sanitize_rtsp_url(str(e))
        print(f"\n[FATAL] Pipeline failed: {sanitized_err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
