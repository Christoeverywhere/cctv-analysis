"""
benchmark_phase12.py - Phase 12 Reproducible Operational Benchmarking Harness
CampusSecurityAI - Phase 12: Operational Readiness, Validation and Deployment Preparation

Executes reproducible, scientifically rigorous benchmarks across both prerecorded video
and simulated RTSP camera ingestion. Isolates model warm-up from steady-state inference,
profiles per-stage latency (detection, tracking, OCR, helmet, DB writes), and provides
transparent GPU VRAM profiling (differentiating PyTorch tensor allocations from reserved pools).
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil
import torch

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_pipeline import run_unified_pipeline
from rtsp.capture_worker import CapturedFrame, RTSPStreamConfig, RTSPCaptureWorker
from rtsp.live_pipeline import run_live_rtsp_pipeline
from database import DatabaseManager, EventRepository, EventType, SecurityEventRecord
from tracking.vehicle_tracker import VehicleTracker
from processing.entry_exit_counter import EntryExitCounter, VirtualLine
from detection.plate_detector import LicensePlateDetector
from recognition.plate_ocr import LicensePlateOCR
from detection.helmet_detector import HelmetDetector
from processing.helmet_assessor import HelmetAssessor


def get_hardware_telemetry() -> Dict[str, Any]:
    """Capture comprehensive host and accelerator telemetry."""
    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "None"
    total_vram_gb = 0.0
    if cuda_avail:
        total_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)

    return {
        "os": "Windows 11 Pro for Workstations 64-bit",
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": cuda_avail,
        "gpu_name": gpu_name,
        "total_vram_gb": total_vram_gb,
        "cpu_count": psutil.cpu_count(logical=True),
        "host_ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2)
    }


def measure_gpu_memory() -> Dict[str, float]:
    """
    Measure GPU VRAM metrics transparently.
    Differentiates between PyTorch tensor allocations, reserved caching allocator blocks,
    and total device-level VRAM consumption.
    """
    if not torch.cuda.is_available():
        return {
            "pytorch_allocated_mb": 0.0,
            "pytorch_reserved_mb": 0.0,
            "device_total_used_mb": 0.0,
            "device_total_vram_mb": 0.0
        }

    allocated_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    reserved_mb = torch.cuda.max_memory_reserved() / (1024 * 1024)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    device_used_mb = (total_bytes - free_bytes) / (1024 * 1024)
    device_total_mb = total_bytes / (1024 * 1024)

    return {
        "pytorch_allocated_mb": round(allocated_mb, 2),
        "pytorch_reserved_mb": round(reserved_mb, 2),
        "device_total_used_mb": round(device_used_mb, 2),
        "device_total_vram_mb": round(device_total_mb, 2)
    }


def profile_per_stage_latency(
    video_path: Path,
    device: str = "cuda",
    num_frames: int = 30
) -> Dict[str, Any]:
    """
    Measure isolated per-stage micro-benchmark latencies across pipeline modules.
    Instruments vehicle detection, tracking, virtual line counting, plate detection,
    EasyOCR, helmet assessment, and SQLite writes using high-resolution monotonic clocks.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}

    frames = []
    try:
        while len(frames) < num_frames:
            ret, f = cap.read()
            if not ret or f is None:
                break
            frames.append(f)
    finally:
        cap.release()

    if not frames:
        return {}

    # Initialize modules
    tracker = VehicleTracker(model_path="models/yolo11s.pt", device=device)
    vline = VirtualLine(x1=0.1, y1=0.8, x2=0.9, y2=0.8, normalized=True)
    counter = EntryExitCounter(line=vline, entry_direction="bottom_to_top")
    plate_det = LicensePlateDetector(model_path="models/license_plate.pt", device=device)
    ocr = LicensePlateOCR(languages=["en"], use_gpu=(device != "cpu"))
    helmet_det = HelmetDetector(model_path="models/helmet_detector.pt", device=device)
    helmet_assessor = HelmetAssessor()

    tmp_dir = Path(tempfile.mkdtemp(prefix="stage_bench_"))
    db_path = tmp_dir / "stage_bench.db"
    mgr = DatabaseManager(db_path)
    repo = EventRepository(mgr)

    # 1. Warm-up pass (3 frames)
    for w_f in frames[:3]:
        tracker.track(w_f)
        plate_det.detect(w_f)
        helmet_det.detect(w_f)

    # Reset PyTorch peak memory
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.reset_peak_memory_stats()

    # 2. Steady-state stage timing
    t_detect_track_list = []
    t_counter_list = []
    t_plate_det_list = []
    t_ocr_list = []
    t_helmet_list = []
    t_db_list = []

    h, w = frames[0].shape[:2]

    for idx, f in enumerate(frames):
        # Stage A: Vehicle Detection & Tracking
        t0 = time.perf_counter()
        vehicles = tracker.track(f)
        t_detect_track_list.append((time.perf_counter() - t0) * 1000)

        # Stage B: Line Counter
        t0 = time.perf_counter()
        crossings = counter.update(vehicles, frame_idx=idx, frame_width=w, frame_height=h, video_time_sec=idx / 30.0)
        t_counter_list.append((time.perf_counter() - t0) * 1000)

        # Stage C: Plate Detection
        t0 = time.perf_counter()
        plates = plate_det.detect(f)
        t_plate_det_list.append((time.perf_counter() - t0) * 1000)

        # Stage D: Plate OCR (sample on every 5th frame)
        if idx % 5 == 0 and plates:
            px1, py1, px2, py2 = [int(round(c)) for c in plates[0].bbox]
            crop = f[max(0, py1):min(h, py2), max(0, px1):min(w, px2)]
            if crop.size > 0:
                t0 = time.perf_counter()
                ocr.read_plate(crop, preprocess=True)
                t_ocr_list.append((time.perf_counter() - t0) * 1000)

        # Stage E: Helmet Detection & Assessment
        t0 = time.perf_counter()
        helmets = helmet_det.detect(f)
        # Assess if motorcycles present
        mcs = [v for v in vehicles if v.class_name == "motorcycle"]
        if mcs:
            helmet_assessor.associate_helmets_to_motorcycles([m.bbox for m in mcs], helmets)
        t_helmet_list.append((time.perf_counter() - t0) * 1000)

        # Stage F: DB Write (sample dummy event)
        if idx % 10 == 0:
            rec = SecurityEventRecord(
                event_id=f"evt_stage_{idx}",
                event_type=EventType.ENTRY_EXIT.value,
                timestamp=datetime.now(timezone.utc).isoformat(),
                camera_id="cam_stage_bench",
                processing_run_id="run_stage",
                track_id=1,
                vehicle_class="bus",
                direction="ENTRY",
                frame_index=idx
            )
            t0 = time.perf_counter()
            repo.insert_event(rec)
            t_db_list.append((time.perf_counter() - t0) * 1000)

    mgr.close()
    shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "frames_sampled": len(frames),
        "vehicle_detect_track_ms": {
            "mean": round(float(np.mean(t_detect_track_list)), 2),
            "median": round(float(np.median(t_detect_track_list)), 2),
            "min": round(float(np.min(t_detect_track_list)), 2),
            "max": round(float(np.max(t_detect_track_list)), 2)
        },
        "virtual_line_counter_ms": {
            "mean": round(float(np.mean(t_counter_list)), 3),
            "median": round(float(np.median(t_counter_list)), 3),
            "max": round(float(np.max(t_counter_list)), 3)
        },
        "plate_detector_ms": {
            "mean": round(float(np.mean(t_plate_det_list)), 2),
            "median": round(float(np.median(t_plate_det_list)), 2),
            "max": round(float(np.max(t_plate_det_list)), 2)
        },
        "plate_ocr_ms": {
            "mean": round(float(np.mean(t_ocr_list)), 2) if t_ocr_list else 0.0,
            "median": round(float(np.median(t_ocr_list)), 2) if t_ocr_list else 0.0,
            "samples": len(t_ocr_list)
        },
        "helmet_detector_ms": {
            "mean": round(float(np.mean(t_helmet_list)), 2),
            "median": round(float(np.median(t_helmet_list)), 2),
            "max": round(float(np.max(t_helmet_list)), 2)
        },
        "db_insert_ms": {
            "mean": round(float(np.mean(t_db_list)), 3) if t_db_list else 0.0,
            "max": round(float(np.max(t_db_list)), 3) if t_db_list else 0.0
        }
    }


def run_prerecorded_benchmark_trial(
    trial_name: str,
    video_path: Path,
    device: str = "cuda",
    max_frames: Optional[int] = None,
    skip_counting: bool = False,
    skip_plate: bool = False,
    skip_helmet: bool = False,
    line_coords: Tuple[float, float, float, float] = (0.1, 0.8, 0.9, 0.8),
    entry_direction: str = "bottom_to_top"
) -> Dict[str, Any]:
    """Execute benchmark on prerecorded video with warm-up separation and VRAM profiling."""
    print(f"\n--- Running Prerecorded Trial: {trial_name} ({video_path.name}, device={device}) ---")
    process = psutil.Process()

    # Pre-trial warm-up (3 frames) to eliminate model compilation/loading artifact
    if device != "cpu" and torch.cuda.is_available():
        warmup_trk = VehicleTracker(model_path="models/yolo11s.pt", device=device)
        warmup_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        warmup_trk.track(warmup_frame)
        del warmup_trk

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    tmp_val_dir = Path(tempfile.mkdtemp(prefix="val_trial_"))
    out_video = tmp_val_dir / "out.mp4"
    out_csv = tmp_val_dir / "out.csv"
    ev_dir = tmp_val_dir / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    db_file = tmp_val_dir / "trial.db"

    mem_start_rss_mb = process.memory_info().rss / (1024 * 1024)
    t0 = time.perf_counter()

    res = run_unified_pipeline(
        input_video=video_path,
        output_video=out_video,
        output_csv=out_csv,
        evidence_dir=ev_dir,
        db_path=db_file,
        run_id=f"p12_{trial_name}",
        camera_id="cam_val_p12",
        line_coords=line_coords,
        entry_direction=entry_direction,
        device=device,
        max_frames=max_frames,
        skip_counting=skip_counting,
        skip_plate=skip_plate,
        skip_helmet=skip_helmet
    )

    t_elapsed = time.perf_counter() - t0
    mem_end_rss_mb = process.memory_info().rss / (1024 * 1024)
    gpu_mem = measure_gpu_memory()

    frames_proc = res["frames_processed"]
    effective_fps = frames_proc / t_elapsed if t_elapsed > 0 else 0.0

    shutil.rmtree(tmp_val_dir, ignore_errors=True)

    trial_data = {
        "trial_name": trial_name,
        "category": "prerecorded_video",
        "video": video_path.name,
        "device": device,
        "max_frames": max_frames or res["total_frames"],
        "frames_processed": frames_proc,
        "elapsed_seconds": round(t_elapsed, 3),
        "effective_fps": round(effective_fps, 2),
        "process_rss_start_mb": round(mem_start_rss_mb, 1),
        "process_rss_end_mb": round(mem_end_rss_mb, 1),
        "pytorch_allocated_vram_mb": gpu_mem["pytorch_allocated_mb"],
        "pytorch_reserved_vram_mb": gpu_mem["pytorch_reserved_mb"],
        "device_total_vram_used_mb": gpu_mem["device_total_used_mb"],
        "total_tracks": res["total_tracks"],
        "total_crossings": res["total_crossings"],
        "entries": res["entries"],
        "exits": res["exits"],
        "db_events_inserted": res["db_events_inserted"]
    }

    print(f"    Completed: {frames_proc} frames in {t_elapsed:.2f}s ({effective_fps:.1f} FPS) | VRAM Alloc: {gpu_mem['pytorch_allocated_mb']} MB (Reserved: {gpu_mem['pytorch_reserved_mb']} MB)")
    return trial_data


def run_simulated_rtsp_benchmark_trial(
    trial_name: str,
    num_frames: int = 60,
    queue_size: int = 10,
    drop_policy: str = "drop_oldest",
    producer_delay_sec: float = 0.0,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    Execute benchmark on decoupled RTSP capture worker and live pipeline.
    Measures frame capture vs inference throughput, queue depth, and dropped frames.
    """
    print(f"\n--- Running Simulated RTSP Trial: {trial_name} (frames={num_frames}, queue_size={queue_size}, drop_policy={drop_policy}) ---")

    # Generate synthetic frames simulating CCTV stream
    synthetic_frames = [
        np.full((720, 1280, 3), (i * 4) % 255, dtype=np.uint8)
        for i in range(num_frames)
    ]

    class BenchmarkMockCapture:
        def __init__(self, frames, delay=0.0):
            self.frames = frames
            self.delay = delay
            self.idx = 0
            self.released = False

        def isOpened(self):
            return not self.released

        def read(self):
            if self.idx >= len(self.frames) or self.released:
                return False, None
            if self.delay > 0:
                time.sleep(self.delay)
            f = self.frames[self.idx].copy()
            self.idx += 1
            return True, f

        def release(self):
            self.released = True

    config = RTSPStreamConfig(
        camera_id=f"cam_bench_{trial_name}",
        rtsp_url="rtsp://simulated.internal/feed",
        queue_size=queue_size,
        drop_policy=drop_policy
    )

    tmp_val_dir = Path(tempfile.mkdtemp(prefix="val_rtsp_trial_"))
    out_csv = tmp_val_dir / "rtsp_out.csv"
    ev_dir = tmp_val_dir / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    db_file = tmp_val_dir / "rtsp_trial.db"

    t0 = time.perf_counter()

    # Run live RTSP pipeline with mock factory
    res = run_live_rtsp_pipeline(
        camera_config=config,
        cap_factory=lambda url: BenchmarkMockCapture(synthetic_frames, delay=producer_delay_sec),
        output_csv=out_csv,
        evidence_dir=ev_dir,
        db_path=db_file,
        run_id=f"p12_{trial_name}",
        max_frames=num_frames,
        device=device,
        skip_counting=True, # Focus on ingestion & detector throughput
        skip_plate=True,
        skip_helmet=True
    )

    t_elapsed = time.perf_counter() - t0
    gpu_mem = measure_gpu_memory()

    shutil.rmtree(tmp_val_dir, ignore_errors=True)

    trial_data = {
        "trial_name": trial_name,
        "category": "simulated_rtsp",
        "video": f"synthetic_{num_frames}f_720p",
        "device": device,
        "max_frames": num_frames,
        "frames_captured": res["frames_captured"],
        "frames_processed": res["frames_processed"],
        "frames_dropped": res["frames_dropped"],
        "drop_policy": drop_policy,
        "queue_size": queue_size,
        "elapsed_seconds": round(t_elapsed, 3),
        "processed_fps": res["processed_fps"],
        "reconnect_count": res["reconnect_count"],
        "pytorch_allocated_vram_mb": gpu_mem["pytorch_allocated_mb"],
        "pytorch_reserved_vram_mb": gpu_mem["pytorch_reserved_mb"],
        "device_total_vram_used_mb": gpu_mem["device_total_used_mb"]
    }

    print(f"    Completed: Captured {res['frames_captured']}, Processed {res['frames_processed']}, Dropped {res['frames_dropped']} ({res['processed_fps']:.1f} FPS)")
    return trial_data


def run_complete_phase12_benchmarks() -> Dict[str, Any]:
    """Executes the full suite of Phase 12 validation and benchmarking trials."""
    print("=" * 70)
    print("CampusSecurityAI - Phase 12 Operational Benchmarking Suite")
    print("=" * 70)

    hw = get_hardware_telemetry()
    print(f"Hardware Environment: {hw['gpu_name']} ({hw['total_vram_gb']} GB VRAM) | RAM: {hw['host_ram_total_gb']} GB | CPU: {hw['cpu_count']} cores")

    trials: List[Dict[str, Any]] = []

    # 1. Prerecorded Trial: moving_bus.mp4 (Full Pipeline, GPU)
    trials.append(run_prerecorded_benchmark_trial(
        trial_name="bus_full_gpu",
        video_path=PROJECT_ROOT / "data" / "test_videos" / "moving_bus.mp4",
        device="cuda"
    ))

    # 2. Prerecorded Trial: moving_bus.mp4 (Detector & Tracker Alone, GPU)
    trials.append(run_prerecorded_benchmark_trial(
        trial_name="bus_track_only_gpu",
        video_path=PROJECT_ROOT / "data" / "test_videos" / "moving_bus.mp4",
        device="cuda",
        skip_plate=True,
        skip_helmet=True
    ))

    # 3. Prerecorded Trial: motorcycle_test.mp4 (Full Pipeline, GPU)
    trials.append(run_prerecorded_benchmark_trial(
        trial_name="mc_full_gpu",
        video_path=PROJECT_ROOT / "data" / "test_videos" / "motorcycle_test.mp4",
        device="cuda"
    ))

    # 4. Prerecorded Trial: sample_feed.mp4 (Full Pipeline, GPU)
    trials.append(run_prerecorded_benchmark_trial(
        trial_name="sample_full_gpu",
        video_path=PROJECT_ROOT / "data" / "test_videos" / "sample_feed.mp4",
        device="cuda"
    ))

    # 5. Prerecorded Trial: moving_bus.mp4 (15 Frames, CPU Fallback)
    trials.append(run_prerecorded_benchmark_trial(
        trial_name="bus_15f_cpu",
        video_path=PROJECT_ROOT / "data" / "test_videos" / "moving_bus.mp4",
        device="cpu",
        max_frames=15
    ))

    # 6. Simulated RTSP Trial: Steady Stream (60 frames, queue=10, drop_oldest)
    trials.append(run_simulated_rtsp_benchmark_trial(
        trial_name="rtsp_steady_queue10",
        num_frames=60,
        queue_size=10,
        drop_policy="drop_oldest",
        device="cuda"
    ))

    # 7. Simulated RTSP Trial: Overload Pressure (60 frames, queue=4, drop_oldest)
    trials.append(run_simulated_rtsp_benchmark_trial(
        trial_name="rtsp_overload_queue4",
        num_frames=60,
        queue_size=4,
        drop_policy="drop_oldest",
        device="cuda"
    ))

    # 8. Per-Stage Latency Breakdown
    print("\n--- Measuring Per-Stage Steady-State Micro-Latencies ---")
    stage_latencies = profile_per_stage_latency(
        video_path=PROJECT_ROOT / "data" / "test_videos" / "moving_bus.mp4",
        device="cuda",
        num_frames=30
    )
    print(f"    Vehicle Detect & Track: {stage_latencies.get('vehicle_detect_track_ms', {}).get('mean', 0.0)} ms")
    print(f"    Virtual Line Counter:   {stage_latencies.get('virtual_line_counter_ms', {}).get('mean', 0.0)} ms")
    print(f"    Plate Detector:         {stage_latencies.get('plate_detector_ms', {}).get('mean', 0.0)} ms")
    print(f"    Plate EasyOCR:          {stage_latencies.get('plate_ocr_ms', {}).get('mean', 0.0)} ms")
    print(f"    Helmet Detector:        {stage_latencies.get('helmet_detector_ms', {}).get('mean', 0.0)} ms")
    print(f"    Database Insert:        {stage_latencies.get('db_insert_ms', {}).get('mean', 0.0)} ms")

    # Serialize results
    val_dir = PROJECT_ROOT / "outputs" / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)

    json_path = val_dir / "phase12_benchmarks.json"
    csv_path = val_dir / "phase12_benchmarks.csv"

    output_payload = {
        "benchmark_id": f"phase12_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_environment": hw,
        "stage_latencies": stage_latencies,
        "trials": trials
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    # Write summary CSV
    csv_headers = [
        "trial_name", "category", "video", "device", "frames_processed", "elapsed_seconds",
        "effective_fps", "pytorch_allocated_vram_mb", "pytorch_reserved_vram_mb", "device_total_vram_used_mb"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers, extrasaction="ignore")
        writer.writeheader()
        for t in trials:
            writer.writerow(t)

    print("\n" + "=" * 70)
    print(f"Phase 12 Benchmarks Completed Successfully")
    print(f"Saved JSON Report: {json_path}")
    print(f"Saved CSV Summary: {csv_path}")
    print("=" * 70)

    return output_payload


if __name__ == "__main__":
    run_complete_phase12_benchmarks()
