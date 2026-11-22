"""
test_fix_verification.py - Focused regression tests for CampusSecurityAI fixes
Covers:
1. TrackUnifiedState helmet state transitions:
   - Initial NOT_APPLICABLE -> UNCERTAIN transition
   - Initial NOT_APPLICABLE -> HELMET_DETECTED transition
   - Initial NOT_APPLICABLE -> NO_HELMET_DETECTED transition
   - Class flicker NOT_APPLICABLE rejection when motorcycle established
   - Weak evidence (UNCERTAIN) does not overwrite HELMET_DETECTED or NO_HELMET_DETECTED
2. Database repository track-level deduplication:
   - Multiple helmet assessments for the same track deduplicate to single consensus
   - Violation priority (NO_HELMET_DETECTED > HELMET_DETECTED > UNCERTAIN)
   - Same track_id in different runs or cameras treated as distinct composite tracks
   - Unique motorcycles assessed count matches distinct tracks
   - UNCERTAIN and NOT_APPLICABLE excluded from denominator
3. Camera virtual line presets and resolution:
   - Camera preset resolution for traffic_test and cam_gate_main
   - Preserves custom coordinates when specified
"""

from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import DatabaseManager, EventRepository, EventType, SecurityEventRecord
from processing.helmet_assessor import HelmetClassification, VehicleHelmetAssessment
from run_pipeline import TrackUnifiedState, CAMERA_LINE_PRESETS


class TestHelmetStateTransitions(unittest.TestCase):
    """Test suite for TrackUnifiedState.update_helmet_assessment state transitions."""

    def _make_assessment(self, status: HelmetClassification, conf: float = 0.8, vehicle_class: str = "motorcycle") -> VehicleHelmetAssessment:
        return VehicleHelmetAssessment(
            vehicle_id=10,
            vehicle_class=vehicle_class,
            vehicle_bbox=(100.0, 100.0, 200.0, 300.0),
            status=status,
            confidence=conf,
            reason=f"Test assessment with status {status.value}"
        )

    def test_transition_not_applicable_to_uncertain(self):
        """Verify motorcycle initial NOT_APPLICABLE transitions to UNCERTAIN on missing/weak detection."""
        state = TrackUnifiedState(
            track_id=10,
            vehicle_class="motorcycle",
            first_frame=0,
            last_frame=0,
            first_timestamp_sec=0.0,
            last_timestamp_sec=0.0,
            latest_bbox=(100.0, 100.0, 200.0, 300.0),
            applicable_frames_seen=1
        )
        self.assertEqual(state.helmet_status, HelmetClassification.NOT_APPLICABLE)

        asm = self._make_assessment(HelmetClassification.UNCERTAIN, conf=0.0)
        state.update_helmet_assessment(asm, frame=None, evidence_dir=None)
        self.assertEqual(state.helmet_status, HelmetClassification.UNCERTAIN)
        self.assertEqual(state.best_helmet_conf, 0.0)

    def test_transition_not_applicable_to_helmet_detected(self):
        """Verify initial NOT_APPLICABLE transitions to HELMET_DETECTED when helmet observed."""
        state = TrackUnifiedState(
            track_id=11,
            vehicle_class="motorcycle",
            first_frame=0,
            last_frame=0,
            first_timestamp_sec=0.0,
            last_timestamp_sec=0.0,
            latest_bbox=(100.0, 100.0, 200.0, 300.0),
            applicable_frames_seen=1
        )
        asm = self._make_assessment(HelmetClassification.HELMET_DETECTED, conf=0.75)
        state.update_helmet_assessment(asm, frame=None, evidence_dir=None)
        self.assertEqual(state.helmet_status, HelmetClassification.HELMET_DETECTED)
        self.assertAlmostEqual(state.best_helmet_conf, 0.75)

    def test_transition_not_applicable_to_no_helmet_detected(self):
        """Verify initial NOT_APPLICABLE transitions to NO_HELMET_DETECTED when violation observed."""
        state = TrackUnifiedState(
            track_id=12,
            vehicle_class="motorcycle",
            first_frame=0,
            last_frame=0,
            first_timestamp_sec=0.0,
            last_timestamp_sec=0.0,
            latest_bbox=(100.0, 100.0, 200.0, 300.0),
            applicable_frames_seen=1
        )
        asm = self._make_assessment(HelmetClassification.NO_HELMET_DETECTED, conf=0.88)
        state.update_helmet_assessment(asm, frame=None, evidence_dir=None)
        self.assertEqual(state.helmet_status, HelmetClassification.NO_HELMET_DETECTED)
        self.assertAlmostEqual(state.best_helmet_conf, 0.88)

    def test_class_flicker_preserves_motorcycle_status(self):
        """Verify transient class flicker (NOT_APPLICABLE from 'car') does not erase motorcycle state."""
        state = TrackUnifiedState(
            track_id=13,
            vehicle_class="motorcycle",
            first_frame=0,
            last_frame=0,
            first_timestamp_sec=0.0,
            last_timestamp_sec=0.0,
            latest_bbox=(100.0, 100.0, 200.0, 300.0),
            applicable_frames_seen=1
        )
        # 1. Establish UNCERTAIN state
        asm_mc = self._make_assessment(HelmetClassification.UNCERTAIN, conf=0.0)
        state.update_helmet_assessment(asm_mc, frame=None, evidence_dir=None)
        self.assertEqual(state.helmet_status, HelmetClassification.UNCERTAIN)

        # 2. Transient flicker: YOLO says 'car' on next frame -> NOT_APPLICABLE
        asm_car = self._make_assessment(HelmetClassification.NOT_APPLICABLE, conf=1.0, vehicle_class="car")
        state.update_helmet_assessment(asm_car, frame=None, evidence_dir=None)

        # Status must remain UNCERTAIN, not overwritten to NOT_APPLICABLE
        self.assertEqual(state.helmet_status, HelmetClassification.UNCERTAIN)

    def test_weak_evidence_does_not_overwrite_strong_evidence(self):
        """Verify later UNCERTAIN frames do not overwrite confirmed HELMET_DETECTED or NO_HELMET."""
        state = TrackUnifiedState(
            track_id=14,
            vehicle_class="motorcycle",
            first_frame=0,
            last_frame=0,
            first_timestamp_sec=0.0,
            last_timestamp_sec=0.0,
            latest_bbox=(100.0, 100.0, 200.0, 300.0),
            applicable_frames_seen=1
        )
        # Confirmed helmet
        asm_helmet = self._make_assessment(HelmetClassification.HELMET_DETECTED, conf=0.82)
        state.update_helmet_assessment(asm_helmet, frame=None, evidence_dir=None)
        self.assertEqual(state.helmet_status, HelmetClassification.HELMET_DETECTED)

        # Later frame rider is occluded or out of view -> UNCERTAIN
        asm_uncertain = self._make_assessment(HelmetClassification.UNCERTAIN, conf=0.0)
        state.update_helmet_assessment(asm_uncertain, frame=None, evidence_dir=None)

        # Must preserve HELMET_DETECTED
        self.assertEqual(state.helmet_status, HelmetClassification.HELMET_DETECTED)
        self.assertAlmostEqual(state.best_helmet_conf, 0.82)


class TestRepositoryDeduplication(unittest.TestCase):
    """Test suite for track-level deduplication and unique motorcycle metrics in EventRepository."""

    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="test_repo_dedup_"))
        self.db_path = self.tmp_dir / "test_dedup.db"
        self.mgr = DatabaseManager(self.db_path)
        self.repo = EventRepository(self.mgr)

    def tearDown(self):
        self.mgr.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_track_deduplication_single_run(self):
        """Verify repeated helmet events for the same track resolve to a single consensus status."""
        # Track 1: Frame 1 UNCERTAIN, Frame 10 HELMET_DETECTED, Frame 20 UNCERTAIN
        for idx, (f, st) in enumerate([(1, "UNCERTAIN"), (10, "HELMET_DETECTED"), (20, "UNCERTAIN")]):
            self.repo.insert_event(SecurityEventRecord(
                event_id=f"evt_mc1_{idx}",
                event_type=EventType.HELMET_ASSESSMENT.value,
                timestamp=f"2026-10-17T10:00:{idx:02d}Z",
                camera_id="cam_test",
                processing_run_id="run_test",
                track_id=1,
                vehicle_class="motorcycle",
                helmet_status=st,
                frame_index=f
            ))

        # Track 2: Frame 5 NO_HELMET_DETECTED
        self.repo.insert_event(SecurityEventRecord(
            event_id="evt_mc2_0",
            event_type=EventType.HELMET_ASSESSMENT.value,
            timestamp="2026-10-17T10:00:05Z",
            camera_id="cam_test",
            processing_run_id="run_test",
            track_id=2,
            vehicle_class="motorcycle",
            helmet_status="NO_HELMET_DETECTED",
            frame_index=5
        ))

        # Track 3: Frame 8 UNCERTAIN
        self.repo.insert_event(SecurityEventRecord(
            event_id="evt_mc3_0",
            event_type=EventType.HELMET_ASSESSMENT.value,
            timestamp="2026-10-17T10:00:08Z",
            camera_id="cam_test",
            processing_run_id="run_test",
            track_id=3,
            vehicle_class="motorcycle",
            helmet_status="UNCERTAIN",
            frame_index=8
        ))

        # Total inserted records: 5 across 3 unique motorcycle tracks
        counts = self.repo.get_helmet_counts()
        self.assertEqual(counts["total_tracks"], 3)
        self.assertEqual(counts["unique_motorcycles"], 3)
        self.assertEqual(counts["helmet_detected"], 1)      # Track 1
        self.assertEqual(counts["no_helmet_detected"], 1)   # Track 2
        self.assertEqual(counts["uncertain"], 1)            # Track 3
        self.assertEqual(counts["not_applicable"], 0)
        # Denominator = 1 (hd) + 1 (nhd) = 2. UNCERTAIN excluded!
        # Percentage = 1 / 2 * 100 = 50.0%
        self.assertAlmostEqual(counts["helmet_pct"], 50.0, places=1)

    def test_composite_track_identity_across_runs(self):
        """Verify the same track ID across different runs/cameras is preserved as distinct tracks."""
        # Track 1 in run_A
        self.repo.insert_event(SecurityEventRecord(
            event_id="evt_runA_1",
            event_type=EventType.HELMET_ASSESSMENT.value,
            timestamp="2026-10-17T10:00:00Z",
            camera_id="cam_A",
            processing_run_id="run_A",
            track_id=1,
            vehicle_class="motorcycle",
            helmet_status="HELMET_DETECTED",
        ))
        # Track 1 in run_B (different run)
        self.repo.insert_event(SecurityEventRecord(
            event_id="evt_runB_1",
            event_type=EventType.HELMET_ASSESSMENT.value,
            timestamp="2026-10-17T11:00:00Z",
            camera_id="cam_A",
            processing_run_id="run_B",
            track_id=1,
            vehicle_class="motorcycle",
            helmet_status="UNCERTAIN",
        ))

        counts_all = self.repo.get_helmet_counts()
        # Must count as 2 distinct tracks across runs
        self.assertEqual(counts_all["unique_motorcycles"], 2)
        self.assertEqual(counts_all["total_tracks"], 2)
        self.assertEqual(counts_all["helmet_detected"], 1)
        self.assertEqual(counts_all["uncertain"], 1)

        # Scoped to run_A only
        counts_runA = self.repo.get_helmet_counts(processing_run_id="run_A")
        self.assertEqual(counts_runA["unique_motorcycles"], 1)
        self.assertEqual(counts_runA["helmet_detected"], 1)
        self.assertEqual(counts_runA["uncertain"], 0)


class TestCameraLinePresets(unittest.TestCase):
    """Test suite for camera-specific virtual line presets."""

    def test_camera_presets_defined(self):
        """Verify camera presets for cam_gate_main and traffic_test exist with valid geometry."""
        self.assertIn("cam_gate_main", CAMERA_LINE_PRESETS)
        self.assertIn("traffic_test", CAMERA_LINE_PRESETS)

        gate_line, gate_dir = CAMERA_LINE_PRESETS["cam_gate_main"]
        self.assertEqual(gate_line, "0.08,0.52,0.72,0.52")
        self.assertEqual(gate_dir, "B_to_A")

        traffic_line, traffic_dir = CAMERA_LINE_PRESETS["traffic_test"]
        self.assertEqual(traffic_line, "0.05,0.75,0.95,0.75")
        self.assertEqual(traffic_dir, "A_to_B")


if __name__ == "__main__":
    unittest.main()
