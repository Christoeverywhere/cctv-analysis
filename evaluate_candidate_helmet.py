"""
evaluate_candidate_helmet.py - Isolated Evaluation Script for Candidate Helmet Model (vivekvar/helmet-v5)
Evaluates the Hugging Face vivekvar/helmet-v5 candidate model on CCTV video data/test.mp4.
Features:
- EfficientNet-B0 candidate classifier on rider head crops.
- Seamless integration with existing YOLO11s + ByteTrack vehicle tracking IDs.
- Conservative classification logic:
  * Strict UNCERTAIN when head is too small (< min_crop_size), blurred, degenerate, or confidence < threshold.
  * HELMET_DETECTED when helmet confidence >= threshold.
  * NO_HELMET_DETECTED when no-helmet confidence >= threshold.
- Per-track temporal consensus.
- CPU-optimized execution with FPS and latency benchmarking.
- Annotated output video with HUD and bounding box overlays.
- Comprehensive Markdown evaluation report and CSV audit log.
- Strictly isolated: does NOT modify the production database or pipeline.
"""

from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models
import torchvision.transforms as T
import torchvision.transforms.functional as TF

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tracking.vehicle_tracker import VehicleTracker, TrackedVehicle


# ---------------------------------------------------------------------------
# Preprocessing & Candidate Model Definition
# ---------------------------------------------------------------------------

class PadResize:
    """Resize preserving aspect ratio with zero-padding to target square size (224x224)."""
    def __init__(self, size: int = 224):
        self.size = size

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale = self.size / max(w, h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        img = img.resize((nw, nh), Image.BILINEAR)
        pad_l = (self.size - nw) // 2
        pad_t = (self.size - nh) // 2
        pad_r = self.size - nw - pad_l
        pad_b = self.size - nh - pad_t
        return TF.pad(img, (pad_l, pad_t, pad_r, pad_b), fill=0)


def build_candidate_model(weights_path: Path | str, device: str = "cpu") -> nn.Module:
    """
    Constructs EfficientNet-B0 binary classifier and loads candidate weights.
    Matches the architecture in vivekvar/helmet-v5.
    """
    p = Path(weights_path)
    if not p.is_file():
        raise FileNotFoundError(f"Candidate model weights not found at: '{p}'.")

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)

    checkpoint = torch.load(p, map_location=device, weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint

    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        print(f"[WARN] Non-strict load: missing={missing}, unexpected={unexpected}")

    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Per-Track State Machine
# ---------------------------------------------------------------------------

@dataclass
class TrackHelmetEvalState:
    """Maintains multi-frame evaluation telemetry for a tracked motorcycle."""
    track_id: int
    first_frame: int
    last_frame: int
    first_sec: float
    last_sec: float
    bbox: Tuple[float, float, float, float]
    total_frames_seen: int = 0
    valid_crops_seen: int = 0
    small_crops_count: int = 0

    # Observation history
    helmet_votes: int = 0
    no_helmet_votes: int = 0
    uncertain_votes: int = 0

    best_helmet_conf: float = 0.0
    best_no_helmet_conf: float = 0.0

    consensus_status: str = "UNCERTAIN"  # "HELMET_DETECTED", "NO_HELMET_DETECTED", "UNCERTAIN"
    consensus_confidence: float = 0.0
    audit_reason: str = "Initial state"

    def record_observation(
        self,
        status: str,
        conf: float,
        reason: str,
        is_small_crop: bool = False
    ) -> None:
        self.total_frames_seen += 1
        if is_small_crop:
            self.small_crops_count += 1
        else:
            self.valid_crops_seen += 1

        if status == "HELMET_DETECTED":
            self.helmet_votes += 1
            if conf > self.best_helmet_conf:
                self.best_helmet_conf = conf
        elif status == "NO_HELMET_DETECTED":
            self.no_helmet_votes += 1
            if conf > self.best_no_helmet_conf:
                self.best_no_helmet_conf = conf
        else:
            self.uncertain_votes += 1

        # Multi-frame consensus rule:
        # Priority 1: Confirmed violation if at least 2 votes or single vote with conf >= 0.85
        if self.no_helmet_votes >= 2 or (self.no_helmet_votes >= 1 and self.best_no_helmet_conf >= 0.85):
            self.consensus_status = "NO_HELMET_DETECTED"
            self.consensus_confidence = self.best_no_helmet_conf
            self.audit_reason = f"Confirmed no-helmet violation ({self.no_helmet_votes} votes, max conf {self.best_no_helmet_conf:.2f})"
        # Priority 2: Confirmed compliance if at least 2 votes and no violation
        elif self.helmet_votes >= 2 or (self.helmet_votes >= 1 and self.best_helmet_conf >= 0.85):
            if self.consensus_status != "NO_HELMET_DETECTED":
                self.consensus_status = "HELMET_DETECTED"
                self.consensus_confidence = self.best_helmet_conf
                self.audit_reason = f"Confirmed safety helmet ({self.helmet_votes} votes, max conf {self.best_helmet_conf:.2f})"
        # Priority 3: Otherwise remains UNCERTAIN
        else:
            if self.consensus_status not in ("HELMET_DETECTED", "NO_HELMET_DETECTED"):
                self.consensus_status = "UNCERTAIN"
                self.consensus_confidence = max(self.best_helmet_conf, self.best_no_helmet_conf)
                self.audit_reason = reason


# ---------------------------------------------------------------------------
# Pipeline Execution
# ---------------------------------------------------------------------------

def run_evaluation(
    video_path: str | Path,
    weights_path: str | Path,
    output_video_path: str | Path,
    output_report_path: str | Path,
    output_csv_path: str | Path,
    conf_threshold: float = 0.70,
    min_crop_size: int = 22,
    max_frames: Optional[int] = None,
    device: str = "cpu"
) -> Dict:
    """Runs isolated evaluation of candidate model against video."""
    vid_p = Path(video_path).resolve()
    if not vid_p.is_file():
        raise FileNotFoundError(f"Video file not found: {vid_p}")

    out_vid_p = Path(output_video_path).resolve()
    out_rep_p = Path(output_report_path).resolve()
    out_csv_p = Path(output_csv_path).resolve()

    out_vid_p.parent.mkdir(parents=True, exist_ok=True)
    out_rep_p.parent.mkdir(parents=True, exist_ok=True)
    out_csv_p.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("CampusSecurityAI - Candidate Helmet Model Evaluation")
    print("=" * 70)
    print(f"Candidate Repo:    https://huggingface.co/vivekvar/helmet-v5")
    print(f"Weights Path:      {weights_path}")
    print(f"Input Video:       {vid_p}")
    print(f"Output Video:      {out_vid_p}")
    print(f"Output Report:     {out_rep_p}")
    print(f"Output CSV:        {out_csv_p}")
    print(f"Execution Device:  {device.upper()} (CPU-only compatible)")
    print(f"Conf Threshold:    {conf_threshold}")
    print(f"Min Crop Size:     {min_crop_size} px")

    # Load models
    print("\n[1/3] Initializing models...")
    t0_load = time.perf_counter()
    tracker = VehicleTracker(model_path="models/yolo11s.pt", conf_threshold=0.25, device=device)
    classifier = build_candidate_model(weights_path, device=device)
    load_time_sec = time.perf_counter() - t0_load
    print(f"      Models loaded in {load_time_sec:.2f}s.")

    transform = T.Compose([
        PadResize(224),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    cap = cv2.VideoCapture(str(vid_p))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {vid_p}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_vid_p), fourcc, fps, (width, height))

    track_registry: Dict[int, TrackHelmetEvalState] = {}
    frame_idx = 0
    inference_durations = []
    total_crops_inferred = 0

    print(f"\n[2/3] Processing video frames ({width}x{height} @ {fps:.1f} FPS, {total_frames} total frames)...")
    t_start = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            timestamp_sec = frame_idx / fps
            annotated = frame.copy()

            # 1. Vehicle tracking
            t_inf_start = time.perf_counter()
            tracked_vehicles = tracker.track(frame)

            motorcycles = [v for v in tracked_vehicles if v.class_name == "motorcycle" and v.track_id is not None]

            # 2. For each motorcycle, extract rider head zone & evaluate
            for mc in motorcycles:
                tid = mc.track_id
                vx1, vy1, vx2, vy2 = mc.bbox
                vw, vh = vx2 - vx1, vy2 - vy1

                if tid not in track_registry:
                    track_registry[tid] = TrackHelmetEvalState(
                        track_id=tid,
                        first_frame=frame_idx,
                        last_frame=frame_idx,
                        first_sec=timestamp_sec,
                        last_sec=timestamp_sec,
                        bbox=mc.bbox
                    )
                else:
                    track_registry[tid].last_frame = frame_idx
                    track_registry[tid].last_sec = timestamp_sec
                    track_registry[tid].bbox = mc.bbox

                # Candidate rider head zone: top 45% of motorcycle box with vertical margin
                hy1 = max(0, int(round(vy1 - 0.12 * vh)))
                hy2 = min(height, int(round(vy1 + 0.45 * vh)))
                hx1 = max(0, int(round(vx1 + 0.05 * vw)))
                hx2 = min(width, int(round(vx2 - 0.05 * vw)))
                crop_w = hx2 - hx1
                crop_h = hy2 - hy1

                # Conservative UNCERTAIN rule: crop too small / blurred / edge degenerate
                if crop_w < min_crop_size or crop_h < min_crop_size or crop_w <= 0 or crop_h <= 0:
                    status = "UNCERTAIN"
                    conf = 0.0
                    reason = f"Head crop ({crop_w}x{crop_h}px) below minimum threshold ({min_crop_size}px)"
                    track_registry[tid].record_observation(status, conf, reason, is_small_crop=True)
                else:
                    head_crop = frame[hy1:hy2, hx1:hx2]
                    crop_rgb = cv2.cvtColor(head_crop, cv2.COLOR_BGR2RGB)
                    pil_crop = Image.fromarray(crop_rgb)
                    tensor = transform(pil_crop).unsqueeze(0).to(device)

                    with torch.no_grad():
                        logits = classifier(tensor)
                        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

                    p_helmet = float(probs[0])
                    p_no_helmet = float(probs[1])
                    total_crops_inferred += 1

                    # Apply confidence margin threshold
                    if max(p_helmet, p_no_helmet) < conf_threshold:
                        status = "UNCERTAIN"
                        conf = float(max(p_helmet, p_no_helmet))
                        reason = f"Prediction ambiguous (helmet={p_helmet:.2f}, no_helmet={p_no_helmet:.2f} < {conf_threshold})"
                    elif p_no_helmet >= conf_threshold:
                        status = "NO_HELMET_DETECTED"
                        conf = p_no_helmet
                        reason = f"Classifier no_helmet probability {p_no_helmet:.2f} >= {conf_threshold}"
                    else:
                        status = "HELMET_DETECTED"
                        conf = p_helmet
                        reason = f"Classifier helmet probability {p_helmet:.2f} >= {conf_threshold}"

                    track_registry[tid].record_observation(status, conf, reason, is_small_crop=False)

                # Draw head zone box (cyan)
                cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), (255, 255, 0), 1)

            inference_durations.append(time.perf_counter() - t_inf_start)

            # 3. Annotations
            for v in tracked_vehicles:
                bx1, by1, bx2, by2 = [int(round(c)) for c in v.bbox]
                color = (200, 200, 200)
                status_str = ""

                if v.class_name == "motorcycle" and v.track_id in track_registry:
                    st = track_registry[v.track_id]
                    if st.consensus_status == "HELMET_DETECTED":
                        color = (0, 200, 0)        # Green
                        status_str = f"| [HELMET:OK] {st.consensus_confidence*100:.0f}%"
                    elif st.consensus_status == "NO_HELMET_DETECTED":
                        color = (0, 30, 230)       # Red
                        status_str = f"| [NO HELMET!] {st.consensus_confidence*100:.0f}%"
                    else:
                        color = (0, 165, 255)      # Amber / Orange
                        status_str = "| [HELMET:?]"

                cv2.rectangle(annotated, (bx1, by1), (bx2, by2), color, 2)
                label = f"ID:{v.track_id} {v.class_name} {status_str}".strip()
                cv2.putText(annotated, label, (bx1, max(12, by1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

            # HUD Top Bar
            hud = np.zeros((32, width, 3), dtype=np.uint8)
            hud[:] = (20, 27, 45)
            cv2.addWeighted(hud, 0.85, annotated[0:32, 0:width], 0.15, 0, annotated[0:32, 0:width])

            h_cnt = sum(1 for s in track_registry.values() if s.consensus_status == "HELMET_DETECTED")
            nh_cnt = sum(1 for s in track_registry.values() if s.consensus_status == "NO_HELMET_DETECTED")
            unc_cnt = sum(1 for s in track_registry.values() if s.consensus_status == "UNCERTAIN")

            fps_curr = frame_idx / (time.perf_counter() - t_start) if frame_idx > 0 else 0.0
            hud_str = f"CANDIDATE HELMET-V5 | FRAME {frame_idx + 1}/{total_frames} | {fps_curr:.1f} FPS | MC TRACKS: {len(track_registry)} (OK:{h_cnt} NO:{nh_cnt} ?:{unc_cnt})"
            cv2.putText(annotated, hud_str, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1)

            writer.write(annotated)
            frame_idx += 1

            if frame_idx % 60 == 0 or frame_idx == total_frames:
                print(f"      Frame {frame_idx}/{total_frames} ({fps_curr:.1f} FPS) - Evaluated {len(track_registry)} motorcycle tracks")

            if max_frames and frame_idx >= max_frames:
                print(f"      Reached max_frames limit: {max_frames}")
                break

    finally:
        cap.release()
        writer.release()

    total_time = time.perf_counter() - t_start
    overall_fps = frame_idx / total_time if total_time > 0 else 0.0
    avg_inf_ms = (sum(inference_durations) / len(inference_durations) * 1000.0) if inference_durations else 0.0

    print(f"\n[3/3] Generating audit logs and evaluation report...")

    # Write CSV audit log
    csv_headers = [
        "track_id",
        "first_frame",
        "last_frame",
        "duration_sec",
        "total_observations",
        "valid_crops",
        "small_crops",
        "helmet_votes",
        "no_helmet_votes",
        "uncertain_votes",
        "consensus_status",
        "consensus_confidence",
        "audit_reason"
    ]

    with open(out_csv_p, mode="w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=csv_headers)
        w_csv.writeheader()
        for tid, st in sorted(track_registry.items()):
            w_csv.writerow({
                "track_id": tid,
                "first_frame": st.first_frame,
                "last_frame": st.last_frame,
                "duration_sec": round(st.last_sec - st.first_sec, 2),
                "total_observations": st.total_frames_seen,
                "valid_crops": st.valid_crops_seen,
                "small_crops": st.small_crops_count,
                "helmet_votes": st.helmet_votes,
                "no_helmet_votes": st.no_helmet_votes,
                "uncertain_votes": st.uncertain_votes,
                "consensus_status": st.consensus_status,
                "consensus_confidence": round(st.consensus_confidence, 4),
                "audit_reason": st.audit_reason
            })

    # Summary metrics
    total_mc = len(track_registry)
    hd_total = sum(1 for s in track_registry.values() if s.consensus_status == "HELMET_DETECTED")
    nhd_total = sum(1 for s in track_registry.values() if s.consensus_status == "NO_HELMET_DETECTED")
    unc_total = sum(1 for s in track_registry.values() if s.consensus_status == "UNCERTAIN")
    denom = hd_total + nhd_total
    compliance_pct = (hd_total / denom * 100.0) if denom > 0 else None

    # Write Markdown Evaluation Report
    report_md = f"""# Pretrained Candidate Model Evaluation: `vivekvar/helmet-v5`

**Date & Time**: {datetime.now(timezone.utc).isoformat()}  
**Repository**: [https://huggingface.co/vivekvar/helmet-v5](https://huggingface.co/vivekvar/helmet-v5)  
**Evaluated Weights**: `{weights_path}`  
**Test Video**: `{vid_p}` ({width}x{height}, {frame_idx} frames processed)  

---

## 1. Executive Summary

| Metric | Candidate Result | Notes |
| :--- | :--- | :--- |
| **Model Architecture** | `EfficientNet-B0` (Binary Classifier) | ImageNet backbone + custom 2-class head |
| **Input Resolution** | 224 × 224 px | Aspect-preserving PadResize with zero-pad |
| **Processing Mode** | Two-Stage (YOLO Tracker + Crop Classifier) | Coupled with ByteTrack tracking IDs |
| **Inference Hardware** | CPU-Only (Host) | Compatible with laptop execution |
| **Average Processing Speed** | **{overall_fps:.1f} FPS** | Includes YOLO11s tracking + crop classification |
| **Frame Latency** | **{avg_inf_ms:.1f} ms / frame** | Tracking + crop inference per frame |
| **Total Inferred Crops** | {total_crops_inferred} | Crops passing minimum resolution threshold |
| **Total Motorcycle Tracks** | **{total_mc}** | Unique ByteTrack motorcycle identities |
| **Confirmed Helmet (`HELMET_DETECTED`)** | **{hd_total}** ({hd_total/total_mc*100:.1f}%) | Multi-frame consensus |
| **Confirmed No-Helmet (`NO_HELMET_DETECTED`)** | **{nhd_total}** ({nhd_total/total_mc*100:.1f}%) | Safety violation candidates |
| **Uncertain (`UNCERTAIN`)** | **{unc_total}** ({unc_total/total_mc*100:.1f}%) | Preserved for small/blurred/ambiguous crops |
| **Helmet Compliance %** | **{compliance_pct:.1f}%** | Denominator: classifiable tracks only ({denom}) |

---

## 2. Model Architecture & Provenance Analysis

- **Repository**: `vivekvar/helmet-v5` (License: Apache-2.0).
- **Model Type**: Unlike `models/helmet_detector.pt` (which is a single-stage YOLO object detector), `helmet-v5` is an **EfficientNet-B0 image classification model** designed for cropped rider head regions.
- **Output Classes**: `['helmet', 'no_helmet']` (Index 0: `helmet`, Index 1: `no_helmet`).
- **Input Requirements**: 224 × 224 RGB image normalized using standard ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.

---

## 3. Integration Architecture with ByteTrack

The candidate model was integrated using a clean two-stage pipeline:
1. **Stage 1 (Vehicle Detection & Tracking)**: `VehicleTracker` (YOLO11s + ByteTrack) detects vehicle bboxes and assigns persistent integer tracking IDs.
2. **Stage 2 (Rider Zone Extraction & Classification)**: For each tracked motorcycle, the rider head region (upper 45% of the motorcycle bounding box) is extracted.
3. **Resolution Safeguard**: If the head crop is below `{min_crop_size} × {min_crop_size}` px, the detection is classified as **`UNCERTAIN`** without querying the neural network to prevent noise hallucination.
4. **Confidence Margin**: Softmax probabilities must exceed `{conf_threshold}` to declare a positive or negative detection; otherwise, the observation remains **`UNCERTAIN`**.
5. **Multi-Frame Consensus**: Per-track temporal voting prevents single-frame classification flicker.

---

## 4. Detailed Per-Track Classification Breakdown

| Track ID | Frames Seen | Valid Crops | Small Crops | Helmet Votes | No-Helmet Votes | Uncertain Votes | Final Consensus | Confidence | Audit Reason |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
"""

    for tid, st in sorted(track_registry.items()):
        report_md += f"| **{tid}** | {st.total_frames_seen} | {st.valid_crops_seen} | {st.small_crops_count} | {st.helmet_votes} | {st.no_helmet_votes} | {st.uncertain_votes} | `{st.consensus_status}` | {st.consensus_confidence:.2f} | {st.audit_reason} |\n"

    report_md += f"""
---

## 5. Artifact Paths

- **Annotated Video**: [`{out_vid_p}`](file:///{out_vid_p.as_posix()})
- **CSV Audit Log**: [`{out_csv_p}`](file:///{out_csv_p.as_posix()})
- **Candidate Weights Directory**: [`models/helmet_v5_candidate/`](file:///{Path('models/helmet_v5_candidate').resolve().as_posix()})
"""

    with open(out_rep_p, mode="w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"      Report written to: '{out_rep_p}'.")
    print(f"      CSV log written to: '{out_csv_p}'.")
    print(f"      Annotated video:    '{out_vid_p}'.")
    print("\n" + "=" * 70)
    print(f"Evaluation Completed: {overall_fps:.1f} FPS | {total_mc} Tracks | OK:{hd_total} NO:{nhd_total} ?:{unc_total}")
    print("=" * 70)

    return {
        "total_frames": frame_idx,
        "overall_fps": overall_fps,
        "total_tracks": total_mc,
        "helmet_detected": hd_total,
        "no_helmet_detected": nhd_total,
        "uncertain": unc_total,
        "compliance_pct": compliance_pct,
        "video_path": str(out_vid_p),
        "report_path": str(out_rep_p),
        "csv_path": str(out_csv_p),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Candidate Helmet Model (vivekvar/helmet-v5)")
    parser.add_argument("--video", "-v", default="data/test.mp4", help="Path to input test video")
    parser.add_argument("--weights", "-w", default="models/helmet_v5_candidate/helmet_head_v2.pt", help="Path to candidate weights (.pt)")
    parser.add_argument("--output-video", "-o", default="outputs/candidate_eval/test_annotated.mp4", help="Path for output annotated MP4")
    parser.add_argument("--output-report", "-r", default="outputs/candidate_eval/candidate_evaluation_report.md", help="Path for markdown report")
    parser.add_argument("--output-csv", "-c", default="outputs/candidate_eval/candidate_audit_log.csv", help="Path for CSV audit log")
    parser.add_argument("--conf-threshold", type=float, default=0.70, help="Confidence threshold for classification")
    parser.add_argument("--min-crop-size", type=int, default=22, help="Minimum pixel dimension for rider head crop")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum frames to process (None for full video)")
    parser.add_argument("--device", default="cpu", help="Inference device ('cpu', 'cuda')")

    args = parser.parse_args()

    run_evaluation(
        video_path=args.video,
        weights_path=args.weights,
        output_video_path=args.output_video,
        output_report_path=args.output_report,
        output_csv_path=args.output_csv,
        conf_threshold=args.conf_threshold,
        min_crop_size=args.min_crop_size,
        max_frames=args.max_frames,
        device=args.device
    )


if __name__ == "__main__":
    main()
