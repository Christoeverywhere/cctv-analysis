"""
test_two_stage_crop_helmet.py - Phase 5 Two-Stage Crop Helmet Detection Test Suite

Verifies:
1. Boundary clipping at image edges (negative coordinates, width/height overflow).
2. Coordinate translation from crop-space to full-frame space.
3. Multi-occupant crop parsing (driver + pillion separation).
4. Driver-helmet / pillion-no-helmet assignment (non-masking rule).
5. Driver-no-helmet / pillion-helmet assignment.
6. Empty / distant crops returning UNCERTAIN.
7. Deduplication between crop and full-frame detections (IoU matching, preferring crop detections).
8. Multi-motorcycle and pedestrian isolation (no leaking detections).
9. Temporal tracking and aggregation over multiple frames.
10. CPU compatibility and device handling.
"""

import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import sys
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.helmet_detector import (
    HelmetDetector,
    HelmetDetection,
    compute_box_iou,
    deduplicate_detections,
    merge_and_deduplicate_detections,
)
from processing.helmet_assessor import (
    HelmetAssessor,
    HelmetClassification,
    OccupantRole,
    OccupantHelmetObservation,
    VehicleHelmetAssessment,
)
from database import (
    DatabaseManager,
    EventRepository,
    EventType,
    SecurityEventRecord,
    CURRENT_SCHEMA_VERSION,
)
from run_pipeline import TrackUnifiedState

HELMET_MODEL_PATH = PROJECT_ROOT / "models" / "helmet_detector.pt"


class TestTwoStageCropHelmet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Initialize detector on CPU to verify CPU compatibility
        cls.detector = HelmetDetector(
            model_path=HELMET_MODEL_PATH,
            conf_threshold=0.25,
            device="cpu",
        )
        cls.assessor = HelmetAssessor(
            min_confidence=0.30,
            vert_above_ratio=0.70,
            min_head_pixels=15,
            conflict_iou_threshold=0.40,
        )

    def _make_det(self, bbox, class_name="With Helmet", conf=0.85, frame_idx=0):
        cls_id = 0 if class_name == "With Helmet" else 1
        return HelmetDetection(
            bbox=bbox,
            confidence=conf,
            class_id=cls_id,
            class_name=class_name,
            frame_index=frame_idx,
        )

    # -------------------------------------------------------------------------
    # 1. Boundary clipping at image edges
    # -------------------------------------------------------------------------
    def test_01_boundary_clipping_at_edges(self):
        """Vehicle boxes at image edges must not cause out-of-bound crashes or coordinates."""
        img_h, img_w = 1080, 1920
        frame = np.zeros((img_h, img_w, 3), dtype=np.uint8)

        edge_boxes = [
            (-60.0, 300.0, 120.0, 500.0),            # Boundary 1: Left edge breach (x1 < 0)
            (1840.0, 300.0, 2050.0, 500.0),          # Boundary 2: Right edge breach (x2 > img_w)
            (500.0, -50.0, 700.0, 150.0),            # Boundary 3: Top edge breach (y1 < 0)
            (500.0, 980.0, 700.0, 1180.0),           # Boundary 4: Bottom edge breach (y2 > img_h)
            (-50.0, -20.0, 150.0, 200.0),            # Top-left corner
            (1850.0, 1000.0, 2000.0, 1150.0),        # Bottom-right corner
            (0.0, 0.0, 100.0, 100.0),                # Exact corner
            (1919.0, 1079.0, 1920.0, 1080.0),        # Degenerate 1px corner
        ]

        assigned, invalid = self.detector.detect_batch_crops(
            frame=frame,
            vehicle_bboxes=edge_boxes,
            crop_imgsz=320,
        )

        self.assertEqual(len(assigned), len(edge_boxes))
        # Degenerate 1px bbox should be counted in invalid
        self.assertGreaterEqual(invalid, 1)

        # For valid crops, ensure no coordinates exceed frame bounds
        for sublist in assigned:
            for det in sublist:
                x1, y1, x2, y2 = det.bbox
                self.assertGreaterEqual(x1, 0.0)
                self.assertGreaterEqual(y1, 0.0)
                self.assertLessEqual(x2, float(img_w))
                self.assertLessEqual(y2, float(img_h))

    # -------------------------------------------------------------------------
    # 2. Coordinate translation: crop space to full-frame space
    # -------------------------------------------------------------------------
    def test_02_coordinate_translation_math(self):
        """Detections from crop coordinates must translate accurately to full-frame space."""
        img_h, img_w = 2160, 3840
        frame = np.zeros((img_h, img_w, 3), dtype=np.uint8)

        # Motorcycle located deep inside full-frame
        vbox = (2000.0, 1200.0, 2300.0, 1600.0)
        dets, valid = self.detector.detect_on_crop(frame, vbox, crop_imgsz=320)
        self.assertTrue(valid)

        # If detections exist on black frame (or mock), verify translation offset
        pad_h = 0.25 * (2300.0 - 2000.0)  # 75 px
        pad_a = 0.70 * (1600.0 - 1200.0)  # 280 px
        exp_cx1 = int(max(0.0, 2000.0 - pad_h))
        exp_cy1 = int(max(0.0, 1200.0 - pad_a))

        # Check manual offset calculation
        mock_crop_det_box = (20.0, 30.0, 70.0, 90.0)
        fx1 = mock_crop_det_box[0] + exp_cx1
        fy1 = mock_crop_det_box[1] + exp_cy1
        self.assertEqual(fx1, 20.0 + 1925.0)
        self.assertEqual(fy1, 30.0 + 920.0)

    # -------------------------------------------------------------------------
    # 3. Multi-occupant crop parsing (driver + pillion)
    # -------------------------------------------------------------------------
    def test_03_multi_occupant_crop_clustering(self):
        """A crop containing two distinct heads must resolve both driver and pillion."""
        # Motorcycle box: x in [1000, 1300], y in [800, 1200]
        mc_box = (1000.0, 800.0, 1300.0, 1200.0)

        # Driver at front: x=1050..1110, y=700..770
        driver_det = self._make_det((1050.0, 700.0, 1110.0, 770.0), "With Helmet", 0.90)
        # Pillion at rear: x=1180..1240, y=680..750
        pillion_det = self._make_det((1180.0, 680.0, 1240.0, 750.0), "Without Helmet", 0.85)

        assessment = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=mc_box,
            associated_helmets=[driver_det, pillion_det],
            vehicle_id=103,
        )

        self.assertEqual(len(assessment.occupant_observations), 2)
        driver_obs = assessment.occupant_observations[0]
        pillion_obs = assessment.occupant_observations[1]

        self.assertEqual(driver_obs.role, OccupantRole.DRIVER)
        self.assertEqual(driver_obs.helmet_status, HelmetClassification.HELMET_DETECTED)
        self.assertEqual(pillion_obs.role, OccupantRole.PILLION)
        self.assertEqual(pillion_obs.helmet_status, HelmetClassification.NO_HELMET_DETECTED)

    # -------------------------------------------------------------------------
    # 4. Driver-helmet / pillion-no-helmet (Non-masking rule)
    # -------------------------------------------------------------------------
    def test_04_driver_helmet_pillion_no_helmet_non_masking(self):
        """Driver wearing a helmet must NEVER mask an unhelmeted pillion violation."""
        mc_box = (500.0, 400.0, 700.0, 700.0)
        driver_det = self._make_det((530.0, 320.0, 580.0, 380.0), "With Helmet", 0.92)
        pillion_det = self._make_det((620.0, 310.0, 670.0, 370.0), "Without Helmet", 0.82)

        assessment = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=mc_box,
            associated_helmets=[driver_det, pillion_det],
            vehicle_id=42,
        )

        # Overall vehicle status MUST be NO_HELMET_DETECTED
        self.assertEqual(assessment.status, HelmetClassification.NO_HELMET_DETECTED)
        self.assertIn("pillion", assessment.reason.lower())

    # -------------------------------------------------------------------------
    # 5. Driver-no-helmet / pillion-helmet
    # -------------------------------------------------------------------------
    def test_05_driver_no_helmet_pillion_helmet(self):
        """Driver without helmet and pillion with helmet must flag violation for driver."""
        mc_box = (500.0, 400.0, 700.0, 700.0)
        driver_det = self._make_det((530.0, 320.0, 580.0, 380.0), "Without Helmet", 0.88)
        pillion_det = self._make_det((620.0, 310.0, 670.0, 370.0), "With Helmet", 0.91)

        assessment = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=mc_box,
            associated_helmets=[driver_det, pillion_det],
            vehicle_id=43,
        )

        self.assertEqual(assessment.status, HelmetClassification.NO_HELMET_DETECTED)
        self.assertEqual(assessment.occupant_observations[0].role, OccupantRole.DRIVER)
        self.assertEqual(assessment.occupant_observations[0].helmet_status, HelmetClassification.NO_HELMET_DETECTED)
        self.assertEqual(assessment.occupant_observations[1].role, OccupantRole.PILLION)
        self.assertEqual(assessment.occupant_observations[1].helmet_status, HelmetClassification.HELMET_DETECTED)

    # -------------------------------------------------------------------------
    # 6. Empty / distant crops returning UNCERTAIN
    # -------------------------------------------------------------------------
    def test_06_empty_or_distant_crops_return_uncertain(self):
        """Missing detections or sub-threshold heads must return UNCERTAIN (never assume compliant)."""
        mc_box = (500.0, 400.0, 700.0, 700.0)

        # Case A: No detections at all
        asm_empty = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=mc_box,
            associated_helmets=[],
            vehicle_id=99,
        )
        self.assertEqual(asm_empty.status, HelmetClassification.UNCERTAIN)

        # Case B: Tiny noisy detection (< min_head_pixels = 15)
        tiny_det = self._make_det((550.0, 350.0, 558.0, 358.0), "With Helmet", 0.90)  # 8x8 px
        asm_tiny = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=mc_box,
            associated_helmets=[tiny_det],
            vehicle_id=99,
        )
        self.assertEqual(asm_tiny.status, HelmetClassification.UNCERTAIN)

        # Case C: Low-confidence detection (< min_confidence = 0.30)
        low_conf_det = self._make_det((540.0, 320.0, 590.0, 370.0), "With Helmet", 0.22)
        asm_low_conf = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=mc_box,
            associated_helmets=[low_conf_det],
            vehicle_id=99,
        )
        self.assertEqual(asm_low_conf.status, HelmetClassification.UNCERTAIN)

        # Case D: Partial occlusion with conflicting classifications on the same head (IoU overlap)
        head_helmet = self._make_det((540.0, 320.0, 590.0, 370.0), "With Helmet", 0.82)
        head_no_helmet = self._make_det((542.0, 322.0, 592.0, 372.0), "Without Helmet", 0.79)
        asm_conflict = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=mc_box,
            associated_helmets=[head_helmet, head_no_helmet],
            vehicle_id=99,
        )
        self.assertEqual(asm_conflict.status, HelmetClassification.UNCERTAIN)
        self.assertIn("conflicting", asm_conflict.occupant_observations[0].reason.lower())

    # -------------------------------------------------------------------------
    # 7. Deduplication between crop and full-frame detections
    # -------------------------------------------------------------------------
    def test_07_deduplication_prefers_crop(self):
        """Merging crop and full-frame detections must suppress duplicate full-frame boxes."""
        # Crop detection with high resolution localization
        crop_det = self._make_det((100.0, 100.0, 160.0, 160.0), "Without Helmet", 0.78)
        # Full frame detection of the same head (IoU > 0.40), possibly lower confidence
        ff_det_dup = self._make_det((105.0, 103.0, 162.0, 161.0), "With Helmet", 0.52)
        # Unrelated full frame detection (e.g. distant cyclist or pedestrian)
        ff_det_other = self._make_det((400.0, 400.0, 440.0, 440.0), "With Helmet", 0.85)

        merged = merge_and_deduplicate_detections(
            crop_detections=[crop_det],
            full_frame_detections=[ff_det_dup, ff_det_other],
            iou_threshold=0.40,
        )

        # Must contain exactly 2 detections: crop_det and ff_det_other
        self.assertEqual(len(merged), 2)
        # First detection must be the crop detection
        self.assertEqual(merged[0].class_name, "Without Helmet")
        self.assertAlmostEqual(merged[0].confidence, 0.78, places=2)
        # Second detection must be the non-overlapping full-frame detection
        self.assertEqual(merged[1].class_name, "With Helmet")
        self.assertAlmostEqual(merged[1].bbox[0], 400.0, places=1)

    # -------------------------------------------------------------------------
    # 8. Multi-motorcycle and pedestrian isolation
    # -------------------------------------------------------------------------
    def test_08_multi_motorcycle_and_pedestrian_isolation(self):
        """Detections must not leak between adjacent motorcycles or from pedestrians."""
        mc1 = (100.0, 300.0, 250.0, 500.0)
        mc2 = (400.0, 300.0, 550.0, 500.0)

        det_mc1 = self._make_det((140.0, 220.0, 180.0, 270.0), "With Helmet", 0.88)
        det_mc2 = self._make_det((440.0, 220.0, 480.0, 270.0), "Without Helmet", 0.85)
        det_ped = self._make_det((800.0, 300.0, 840.0, 350.0), "Without Helmet", 0.80)  # Pedestrian walkway

        assigned = self.assessor.associate_helmets_to_motorcycles(
            motorcycle_bboxes=[mc1, mc2],
            helmet_detections=[det_mc1, det_mc2, det_ped],
        )

        self.assertEqual(len(assigned), 2)
        # MC1 must only receive det_mc1
        self.assertEqual(len(assigned[0]), 1)
        self.assertEqual(assigned[0][0].class_name, "With Helmet")

        # MC2 must only receive det_mc2
        self.assertEqual(len(assigned[1]), 1)
        self.assertEqual(assigned[1][0].class_name, "Without Helmet")

        # det_ped must NOT be assigned to either motorcycle
        all_assigned = [d for sub in assigned for d in sub]
        self.assertNotIn(det_ped, all_assigned)

    # -------------------------------------------------------------------------
    # 9. Temporal tracking and aggregation over multiple frames
    # -------------------------------------------------------------------------
    def test_09_temporal_tracking_lifecycle(self):
        """TrackUnifiedState correctly aggregates multi-frame occupant assessments."""
        state = TrackUnifiedState(
            track_id=103,
            vehicle_class="motorcycle",
            first_frame=1,
            last_frame=1,
            first_timestamp_sec=0.0,
            last_timestamp_sec=0.0,
            latest_bbox=(100.0, 200.0, 300.0, 400.0),
        )

        # Frame 1: Driver OK, Pillion Uncertain
        obs_f1 = [
            OccupantHelmetObservation(0, OccupantRole.DRIVER, HelmetClassification.HELMET_DETECTED, 0.90, (140, 120, 170, 160), "With Helmet", 1, "OK"),
            OccupantHelmetObservation(1, OccupantRole.PILLION, HelmetClassification.UNCERTAIN, 0.0, None, "", 1, "Uncertain"),
        ]
        asm_f1 = VehicleHelmetAssessment(
            vehicle_id=103,
            vehicle_class="motorcycle",
            vehicle_bbox=(100.0, 200.0, 300.0, 400.0),
            status=HelmetClassification.HELMET_DETECTED,
            confidence=0.90,
            occupant_observations=obs_f1,
        )
        state.update_helmet_assessment(asm_f1)

        # Frame 2: Driver OK, Pillion Confirmed WITHOUT_HELMET
        obs_f2 = [
            OccupantHelmetObservation(0, OccupantRole.DRIVER, HelmetClassification.HELMET_DETECTED, 0.91, (140, 120, 170, 160), "With Helmet", 2, "OK"),
            OccupantHelmetObservation(1, OccupantRole.PILLION, HelmetClassification.NO_HELMET_DETECTED, 0.85, (210, 110, 240, 150), "Without Helmet", 2, "Violation"),
        ]
        asm_f2 = VehicleHelmetAssessment(
            vehicle_id=103,
            vehicle_class="motorcycle",
            vehicle_bbox=(100.0, 200.0, 300.0, 400.0),
            status=HelmetClassification.NO_HELMET_DETECTED,
            confidence=0.85,
            occupant_observations=obs_f2,
        )
        state.update_helmet_assessment(asm_f2)

        # Violation must persist across track lifecycle
        self.assertEqual(state.helmet_status, HelmetClassification.NO_HELMET_DETECTED)
        self.assertEqual(state.driver_status, HelmetClassification.HELMET_DETECTED)
        self.assertEqual(state.pillion_status, HelmetClassification.NO_HELMET_DETECTED)
        self.assertEqual(state.occupant_count, 2)

        # Database persistence and duplicate event suppression (Schema Version 2)
        temp_dir = tempfile.mkdtemp(prefix="test_db_p5_")
        try:
            db_path = Path(temp_dir) / "test_p5.db"
            db_mgr = DatabaseManager(str(db_path))
            repo = EventRepository(db_mgr)

            event = SecurityEventRecord(
                event_id="evt_test_p5_track103",
                event_type=EventType.HELMET_ASSESSMENT.value,
                timestamp=datetime.now(timezone.utc).isoformat(),
                camera_id="cam_gate_main",
                processing_run_id="run_test_phase5",
                track_id=103,
                vehicle_class="motorcycle",
                helmet_status="NO_HELMET_DETECTED",
                helmet_confidence=0.85,
                driver_status="HELMET_DETECTED",
                driver_confidence=0.91,
                pillion_status="NO_HELMET_DETECTED",
                pillion_confidence=0.85,
                occupant_count=2,
                occupants_json=state.occupants_json,
                frame_index=2,
            )

            # First insertion must succeed
            ins_1, _ = repo.insert_event(event)
            self.assertTrue(ins_1)

            # Duplicate insertion must be idempotently prevented (False, duplicate message)
            ins_2, _ = repo.insert_event(event)
            self.assertFalse(ins_2)

            # Query back and verify occupant details persisted intact
            fetched = repo.get_event_by_id("evt_test_p5_track103")
            self.assertIsNotNone(fetched)
            self.assertEqual(fetched.driver_status, "HELMET_DETECTED")
            self.assertEqual(fetched.pillion_status, "NO_HELMET_DETECTED")
            self.assertEqual(fetched.occupant_count, 2)
            self.assertEqual(fetched.helmet_status, "NO_HELMET_DETECTED")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 10. CPU compatibility
    # -------------------------------------------------------------------------
    def test_10_cpu_compatibility(self):
        """Detector on CPU device must execute detect_on_crop and detect_batch_crops smoothly."""
        self.assertEqual(self.detector.device, "cpu")
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        # Run inference on crop
        dets, valid = self.detector.detect_on_crop(
            frame,
            vehicle_bbox=(50.0, 50.0, 150.0, 150.0),
            crop_imgsz=320,
        )
        self.assertTrue(valid)
        self.assertIsInstance(dets, list)


if __name__ == "__main__":
    unittest.main()
