"""
test_occupant_compliance.py - Phase 4 Comprehensive Test Suite
Verifies Individual Driver and Pillion Motorcycle Helmet Compliance.

Covers the 10 Required Test Scenarios:
1. Driver and pillion both wearing helmets.
2. Driver wearing a helmet, pillion without one (violation not masked).
3. Driver without a helmet, pillion wearing one.
4. Both occupants without helmets.
5. Single-rider motorcycle.
6. Partially occluded or distant occupants (conservative UNCERTAIN).
7. Dark hair, cap, or conflicting detections on the same head (UNCERTAIN).
8. Multiple motorcycles and nearby pedestrians (spatial separation).
9. Repeated observations and duplicate-event suppression.
10. Existing pipeline, database persistence, and migration regression tests.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.helmet_detector import HelmetDetection
from processing.helmet_assessor import (
    HelmetAssessor,
    HelmetClassification,
    OccupantRole,
    OccupantHelmetObservation,
    VehicleHelmetAssessment
)
from database import DatabaseManager, EventRepository, EventType, SecurityEventRecord, CURRENT_SCHEMA_VERSION
from run_pipeline import TrackUnifiedState


class TestPhase4OccupantCompliance(unittest.TestCase):
    def setUp(self):
        self.assessor = HelmetAssessor(
            min_confidence=0.30,
            vert_above_ratio=0.50,
            min_head_pixels=15,
            conflict_iou_threshold=0.40
        )
        # Standard motorcycle box: width 200, height 200, from (100, 200) to (300, 400)
        # Rider zone: x in [80, 320], y in [100, 360]
        self.mc_bbox = (100.0, 200.0, 300.0, 400.0)

    def _make_det(self, bbox, class_name="With Helmet", conf=0.85):
        cls_id = 0 if class_name == "With Helmet" else 1
        return HelmetDetection(
            bbox=bbox,
            confidence=conf,
            class_id=cls_id,
            class_name=class_name
        )

    # -------------------------------------------------------------------------
    # Scenario 1: Driver and pillion both wearing helmets
    # -------------------------------------------------------------------------
    def test_scenario_1_both_wearing_helmets(self):
        """Driver (front) and pillion (rear) both wearing helmets."""
        # Driver at front: x=140..170, Pillion at rear: x=210..240
        driver_det = self._make_det((140.0, 120.0, 170.0, 160.0), "With Helmet", 0.90)
        pillion_det = self._make_det((210.0, 110.0, 240.0, 150.0), "With Helmet", 0.88)

        assessment = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=self.mc_bbox,
            associated_helmets=[driver_det, pillion_det],
            vehicle_id=101
        )

        self.assertEqual(len(assessment.occupant_observations), 2)
        driver_obs = assessment.occupant_observations[0]
        pillion_obs = assessment.occupant_observations[1]

        self.assertEqual(driver_obs.role, OccupantRole.DRIVER)
        self.assertEqual(driver_obs.helmet_status, HelmetClassification.HELMET_DETECTED)
        self.assertEqual(pillion_obs.role, OccupantRole.PILLION)
        self.assertEqual(pillion_obs.helmet_status, HelmetClassification.HELMET_DETECTED)
        self.assertEqual(assessment.status, HelmetClassification.HELMET_DETECTED)

    # -------------------------------------------------------------------------
    # Scenario 2: Driver wearing a helmet, pillion without one
    # CRITICAL: Driver's helmet must NEVER mask pillion violation!
    # -------------------------------------------------------------------------
    def test_scenario_2_driver_helmet_pillion_no_helmet(self):
        """Driver wears helmet, pillion does NOT wear helmet. Violation must be flagged."""
        driver_det = self._make_det((140.0, 120.0, 170.0, 160.0), "With Helmet", 0.92)
        pillion_det = self._make_det((210.0, 110.0, 240.0, 150.0), "Without Helmet", 0.85)

        assessment = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=self.mc_bbox,
            associated_helmets=[driver_det, pillion_det],
            vehicle_id=102
        )

        self.assertEqual(len(assessment.occupant_observations), 2)
        driver_obs = assessment.occupant_observations[0]
        pillion_obs = assessment.occupant_observations[1]

        self.assertEqual(driver_obs.role, OccupantRole.DRIVER)
        self.assertEqual(driver_obs.helmet_status, HelmetClassification.HELMET_DETECTED)
        self.assertEqual(pillion_obs.role, OccupantRole.PILLION)
        self.assertEqual(pillion_obs.helmet_status, HelmetClassification.NO_HELMET_DETECTED)

        # Vehicle-level status must flag NO_HELMET_DETECTED despite compliant driver
        self.assertEqual(assessment.status, HelmetClassification.NO_HELMET_DETECTED)
        self.assertIn("does not mask violation", assessment.reason)

    # -------------------------------------------------------------------------
    # Scenario 3: Driver without a helmet, pillion wearing one
    # -------------------------------------------------------------------------
    def test_scenario_3_driver_no_helmet_pillion_helmet(self):
        """Driver without helmet, pillion wearing helmet. Violation must be flagged."""
        driver_det = self._make_det((140.0, 120.0, 170.0, 160.0), "Without Helmet", 0.89)
        pillion_det = self._make_det((210.0, 110.0, 240.0, 150.0), "With Helmet", 0.91)

        assessment = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=self.mc_bbox,
            associated_helmets=[driver_det, pillion_det],
            vehicle_id=103
        )

        self.assertEqual(len(assessment.occupant_observations), 2)
        driver_obs = assessment.occupant_observations[0]
        pillion_obs = assessment.occupant_observations[1]

        self.assertEqual(driver_obs.role, OccupantRole.DRIVER)
        self.assertEqual(driver_obs.helmet_status, HelmetClassification.NO_HELMET_DETECTED)
        self.assertEqual(pillion_obs.role, OccupantRole.PILLION)
        self.assertEqual(pillion_obs.helmet_status, HelmetClassification.HELMET_DETECTED)
        self.assertEqual(assessment.status, HelmetClassification.NO_HELMET_DETECTED)

    # -------------------------------------------------------------------------
    # Scenario 4: Both occupants without helmets
    # -------------------------------------------------------------------------
    def test_scenario_4_both_without_helmets(self):
        """Both occupants without helmets."""
        driver_det = self._make_det((140.0, 120.0, 170.0, 160.0), "Without Helmet", 0.84)
        pillion_det = self._make_det((210.0, 110.0, 240.0, 150.0), "Without Helmet", 0.87)

        assessment = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=self.mc_bbox,
            associated_helmets=[driver_det, pillion_det],
            vehicle_id=104
        )

        self.assertEqual(len(assessment.occupant_observations), 2)
        driver_obs = assessment.occupant_observations[0]
        pillion_obs = assessment.occupant_observations[1]

        self.assertEqual(driver_obs.helmet_status, HelmetClassification.NO_HELMET_DETECTED)
        self.assertEqual(pillion_obs.helmet_status, HelmetClassification.NO_HELMET_DETECTED)
        self.assertEqual(assessment.status, HelmetClassification.NO_HELMET_DETECTED)

    # -------------------------------------------------------------------------
    # Scenario 5: Single-rider motorcycle
    # -------------------------------------------------------------------------
    def test_scenario_5_single_rider_motorcycle(self):
        """Single occupant motorcycle."""
        solo_det = self._make_det((180.0, 120.0, 220.0, 160.0), "With Helmet", 0.94)

        assessment = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=self.mc_bbox,
            associated_helmets=[solo_det],
            vehicle_id=105
        )

        self.assertEqual(len(assessment.occupant_observations), 1)
        solo_obs = assessment.occupant_observations[0]
        self.assertEqual(solo_obs.role, OccupantRole.DRIVER)
        self.assertEqual(solo_obs.helmet_status, HelmetClassification.HELMET_DETECTED)
        self.assertEqual(assessment.status, HelmetClassification.HELMET_DETECTED)

    # -------------------------------------------------------------------------
    # Scenario 6: Partially occluded or distant occupants (conservative UNCERTAIN)
    # -------------------------------------------------------------------------
    def test_scenario_6_partially_occluded_or_distant(self):
        """Low confidence or small head boxes must evaluate to UNCERTAIN."""
        # 1. Low confidence detection (below min_confidence 0.30)
        weak_det = self._make_det((150.0, 120.0, 180.0, 150.0), "With Helmet", 0.18)
        asm_weak = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=self.mc_bbox,
            associated_helmets=[weak_det],
            vehicle_id=106
        )
        self.assertEqual(asm_weak.status, HelmetClassification.UNCERTAIN)

        # 2. Too small head bounding box (under min_head_pixels 15)
        tiny_det = self._make_det((150.0, 120.0, 158.0, 128.0), "Without Helmet", 0.85)
        asm_tiny = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=self.mc_bbox,
            associated_helmets=[tiny_det],
            vehicle_id=107
        )
        self.assertEqual(asm_tiny.status, HelmetClassification.UNCERTAIN)

        # 3. Missing detection entirely -> UNCERTAIN (never assume without helmet!)
        asm_empty = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=self.mc_bbox,
            associated_helmets=[],
            vehicle_id=108
        )
        self.assertEqual(asm_empty.status, HelmetClassification.UNCERTAIN)
        self.assertIn("missing detection != absence", asm_empty.reason)

    # -------------------------------------------------------------------------
    # Scenario 7: Dark hair or cap conflicting detections
    # -------------------------------------------------------------------------
    def test_scenario_7_conflicting_detections_on_same_head(self):
        """Conflicting detections on the same head region must evaluate to UNCERTAIN."""
        # Two bounding boxes covering the same physical head (IoU > conflict threshold)
        det_pos = self._make_det((150.0, 120.0, 190.0, 160.0), "With Helmet", 0.72)
        det_neg = self._make_det((152.0, 122.0, 192.0, 162.0), "Without Helmet", 0.68)

        assessment = self.assessor.assess_vehicle_occupants(
            vehicle_class="motorcycle",
            vehicle_bbox=self.mc_bbox,
            associated_helmets=[det_pos, det_neg],
            vehicle_id=109
        )

        self.assertEqual(len(assessment.occupant_observations), 1)
        obs = assessment.occupant_observations[0]
        self.assertEqual(obs.helmet_status, HelmetClassification.UNCERTAIN)
        self.assertEqual(assessment.status, HelmetClassification.UNCERTAIN)
        self.assertIn("Conflicting", obs.reason)

    # -------------------------------------------------------------------------
    # Scenario 8: Multiple motorcycles and nearby pedestrians
    # -------------------------------------------------------------------------
    def test_scenario_8_multiple_motorcycles_and_pedestrian(self):
        """Ensure helmets are assigned to correct motorcycles and pedestrian head is ignored."""
        mc1_box = (100.0, 200.0, 300.0, 400.0)
        mc2_box = (500.0, 200.0, 700.0, 400.0)
        # Pedestrian at x=900
        ped_head = self._make_det((900.0, 100.0, 930.0, 140.0), "Without Helmet", 0.90)

        # MC1 rider and MC2 rider
        mc1_rider = self._make_det((180.0, 120.0, 220.0, 160.0), "With Helmet", 0.90)
        mc2_rider = self._make_det((580.0, 120.0, 620.0, 160.0), "Without Helmet", 0.88)

        all_dets = [mc1_rider, mc2_rider, ped_head]
        assigned = self.assessor.associate_helmets_to_motorcycles([mc1_box, mc2_box], all_dets)

        self.assertEqual(len(assigned), 2)
        self.assertIn(mc1_rider, assigned[0])
        self.assertNotIn(ped_head, assigned[0])
        self.assertNotIn(mc2_rider, assigned[0])

        self.assertIn(mc2_rider, assigned[1])
        self.assertNotIn(ped_head, assigned[1])
        self.assertNotIn(mc1_rider, assigned[1])

        asm1 = self.assessor.assess_vehicle_occupants("motorcycle", mc1_box, assigned[0], 201)
        asm2 = self.assessor.assess_vehicle_occupants("motorcycle", mc2_box, assigned[1], 202)
        self.assertEqual(asm1.status, HelmetClassification.HELMET_DETECTED)
        self.assertEqual(asm2.status, HelmetClassification.NO_HELMET_DETECTED)

    # -------------------------------------------------------------------------
    # Scenario 9: Repeated observations and duplicate-event suppression
    # -------------------------------------------------------------------------
    def test_scenario_9_repeated_observations_and_deduplication(self):
        """TrackUnifiedState temporal updates and deterministic deduplication."""
        state = TrackUnifiedState(
            track_id=301,
            vehicle_class="motorcycle",
            first_frame=1,
            last_frame=1,
            first_timestamp_sec=0.1,
            last_timestamp_sec=0.1,
            latest_bbox=self.mc_bbox
        )

        # Frame 1: Driver helmeted, pillion not yet clearly observed (single detection)
        det_d = self._make_det((140.0, 120.0, 170.0, 160.0), "With Helmet", 0.85)
        asm1 = self.assessor.assess_vehicle_occupants("motorcycle", self.mc_bbox, [det_d], 301)
        state.update_helmet_assessment(asm1, frame=None, evidence_dir=None)

        self.assertEqual(state.helmet_status, HelmetClassification.HELMET_DETECTED)
        self.assertEqual(state.driver_status, HelmetClassification.HELMET_DETECTED)
        self.assertEqual(state.occupant_count, 1)

        # Frame 10: Pillion now visible WITHOUT helmet!
        det_p = self._make_det((210.0, 110.0, 240.0, 150.0), "Without Helmet", 0.90)
        asm2 = self.assessor.assess_vehicle_occupants("motorcycle", self.mc_bbox, [det_d, det_p], 301)
        state.update_helmet_assessment(asm2, frame=None, evidence_dir=None)

        # Vehicle must transition to NO_HELMET_DETECTED and pillion status recorded
        self.assertEqual(state.helmet_status, HelmetClassification.NO_HELMET_DETECTED)
        self.assertEqual(state.driver_status, HelmetClassification.HELMET_DETECTED)
        self.assertEqual(state.pillion_status, HelmetClassification.NO_HELMET_DETECTED)
        self.assertEqual(state.occupant_count, 2)

        # Frame 20: Missing detection or temporary occlusion (UNCERTAIN)
        asm3 = self.assessor.assess_vehicle_occupants("motorcycle", self.mc_bbox, [], 301)
        state.update_helmet_assessment(asm3, frame=None, evidence_dir=None)

        # Critical: Missing detection does NOT overwrite prior violation!
        self.assertEqual(state.helmet_status, HelmetClassification.NO_HELMET_DETECTED)
        self.assertEqual(state.driver_status, HelmetClassification.HELMET_DETECTED)
        self.assertEqual(state.pillion_status, HelmetClassification.NO_HELMET_DETECTED)

        # Deterministic event ID generation for duplicate suppression
        evt_id_1 = EventRepository.generate_event_id("run_01", "cam_01", "HELMET_ASSESSMENT", 301, 1, state.helmet_status.value)
        evt_id_2 = EventRepository.generate_event_id("run_01", "cam_01", "HELMET_ASSESSMENT", 301, 1, state.helmet_status.value)
        self.assertEqual(evt_id_1, evt_id_2)

    # -------------------------------------------------------------------------
    # Scenario 10: Existing pipeline, database persistence, and migration regression
    # -------------------------------------------------------------------------
    def test_scenario_10_database_and_pipeline_regression(self):
        """Database schema migration version 2, persistence of occupant fields, and retrieval."""
        tmp_dir = Path(tempfile.mkdtemp(prefix="test_phase4_db_"))
        db_path = tmp_dir / "test.db"

        try:
            db_mgr = DatabaseManager(db_path)
            ver = db_mgr.initialize_schema()
            self.assertEqual(ver, CURRENT_SCHEMA_VERSION)
            self.assertEqual(ver, 2)

            repo = EventRepository(db_mgr)

            # Persist event with occupant information
            rec = SecurityEventRecord(
                event_id="evt_phase4_test_01",
                event_type=EventType.HELMET_ASSESSMENT.value,
                timestamp="2026-10-29T10:00:00Z",
                camera_id="cam_gate_main",
                processing_run_id="run_p4",
                track_id=401,
                vehicle_class="motorcycle",
                helmet_status=HelmetClassification.NO_HELMET_DETECTED.value,
                helmet_confidence=0.91,
                occupant_count=2,
                driver_status=HelmetClassification.HELMET_DETECTED.value,
                driver_confidence=0.88,
                pillion_status=HelmetClassification.NO_HELMET_DETECTED.value,
                pillion_confidence=0.91,
                occupants_json=json.dumps([
                    {"role": "DRIVER", "status": "HELMET_DETECTED", "confidence": 0.88},
                    {"role": "PILLION", "status": "NO_HELMET_DETECTED", "confidence": 0.91}
                ]),
                frame_index=150,
                video_time_sec=5.0
            )

            inserted, _ = repo.insert_event(rec)
            self.assertTrue(inserted)

            # Retrieve event and verify all person-level fields
            fetched = repo.get_event_by_id("evt_phase4_test_01")
            self.assertIsNotNone(fetched)
            self.assertEqual(fetched.occupant_count, 2)
            self.assertEqual(fetched.driver_status, "HELMET_DETECTED")
            self.assertAlmostEqual(fetched.driver_confidence, 0.88, places=2)
            self.assertEqual(fetched.pillion_status, "NO_HELMET_DETECTED")
            self.assertAlmostEqual(fetched.pillion_confidence, 0.91, places=2)
            self.assertIsNotNone(fetched.occupants_json)

            # Verify CSV export includes occupant fields
            csv_path = tmp_dir / "export.csv"
            repo.export_to_csv(csv_path)
            with open(csv_path, "r", encoding="utf-8") as f:
                content = f.read()
                self.assertIn("occupant_count", content)
                self.assertIn("driver_status", content)
                self.assertIn("pillion_status", content)
                self.assertIn("evt_phase4_test_01", content)

        finally:
            db_mgr.close()
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
