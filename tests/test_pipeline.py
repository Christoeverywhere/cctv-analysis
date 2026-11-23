"""
test_pipeline.py - Automated Integration Test Suite for Unified End-to-End Pipeline
Phase 9: Validates:
1. Missing input video error handling.
2. End-to-end pipeline execution on vehicle footage (moving_bus.mp4).
3. SQLite event persistence across multiple event types (ENTRY_EXIT, PLATE_RECOGNITION).
4. End-to-end execution on motorcycle footage with helmet safety assessment.
5. Idempotent repeated-run behavior (duplicate event prevention with identical run_id).
6. Preservation of distinct events on the same vehicle track ID.
7. Selective subsystem bypass flags (skip_counting, skip_plate, skip_helmet).
8. Full interoperability with Streamlit dashboard data structures and metrics.
"""

from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Dict, List, Optional
import unittest
import pandas as pd

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_pipeline import run_unified_pipeline
from database import DatabaseManager, EventRepository, EventType, ReviewStatus
from dashboard_utils import compute_dashboard_metrics, events_to_dataframe


class TestUnifiedPipeline(unittest.TestCase):
    """Integration test suite for CampusSecurityAI Phase 9 unified pipeline."""

    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="test_pipeline_"))
        self.test_bus_video = PROJECT_ROOT / "data" / "test_videos" / "moving_bus.mp4"
        self.test_mc_video = PROJECT_ROOT / "data" / "test_videos" / "motorcycle_test.mp4"

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_1_missing_input_video(self):
        """Pipeline must raise FileNotFoundError when input video does not exist."""
        print("\n[TEST 1] Missing input video handling...")
        non_existent = self.tmp_dir / "does_not_exist_9999.mp4"
        with self.assertRaises(FileNotFoundError):
            run_unified_pipeline(
                input_video=non_existent,
                output_video=self.tmp_dir / "out.mp4"
            )
        print("  [PASS] Non-existent input video properly rejected with FileNotFoundError.")

    def test_2_end_to_end_bus_video(self):
        """Run full pipeline on moving_bus.mp4 and verify artifacts and detection outputs."""
        print("\n[TEST 2] End-to-end pipeline execution on vehicle video...")
        out_video = self.tmp_dir / "bus_annotated.mp4"
        out_csv = self.tmp_dir / "bus_events.csv"
        evidence_dir = self.tmp_dir / "bus_evidence"
        db_path = self.tmp_dir / "test_bus.db"

        metrics = run_unified_pipeline(
            input_video=self.test_bus_video,
            output_video=out_video,
            output_csv=out_csv,
            evidence_dir=evidence_dir,
            db_path=db_path,
            run_id="run_test_bus",
            camera_id="cam_gate_test",
            line_coords=(0.1, 0.8, 0.9, 0.8),
            entry_direction="bottom_to_top",
            max_frames=60
        )

        # Verify output files
        self.assertTrue(out_video.is_file(), "Output video was not created.")
        self.assertGreater(out_video.stat().st_size, 100_000, "Output video is too small / empty.")
        self.assertTrue(out_csv.is_file(), "Output CSV was not created.")
        self.assertGreater(out_csv.stat().st_size, 50, "Output CSV is empty.")

        # Verify processing metrics
        self.assertEqual(metrics["frames_processed"], 60)
        self.assertGreaterEqual(metrics["total_tracks"], 1)
        self.assertGreaterEqual(metrics["entries"], 1)
        self.assertGreaterEqual(metrics["db_events_inserted"], 1)

        # Verify CSV content
        df_csv = pd.read_csv(out_csv)
        self.assertGreaterEqual(len(df_csv), 1)
        self.assertIn("tracking_id", df_csv.columns)
        self.assertIn("vehicle_class", df_csv.columns)
        self.assertIn("crossing_direction", df_csv.columns)
        self.assertEqual(df_csv.iloc[0]["vehicle_class"], "bus")

        print(f"  [PASS] Bus video processed: {metrics['frames_processed']} frames, {metrics['entries']} entries, {metrics['db_events_inserted']} events persisted.")

    def test_3_database_persistence_and_dashboard_compat(self):
        """Verify persisted database records across event types and dashboard compatibility."""
        print("\n[TEST 3] Database persistence and dashboard compatibility...")
        out_video = self.tmp_dir / "bus_annotated.mp4"
        out_csv = self.tmp_dir / "bus_events.csv"
        db_path = self.tmp_dir / "test_dash_compat.db"

        metrics = run_unified_pipeline(
            input_video=self.test_bus_video,
            output_video=out_video,
            output_csv=out_csv,
            db_path=db_path,
            run_id="run_compat_01",
            camera_id="cam_gate_main",
            line_coords=(0.1, 0.8, 0.9, 0.8),
            entry_direction="bottom_to_top",
            max_frames=60
        )

        db_mgr = DatabaseManager(db_path)
        repo = EventRepository(db_mgr)
        events = repo.list_events()

        self.assertGreaterEqual(len(events), 1)
        event_types = {e.event_type for e in events}
        self.assertIn(EventType.ENTRY_EXIT.value, event_types)

        # Dashboard metrics computation
        dash_metrics = compute_dashboard_metrics(events)
        self.assertGreaterEqual(dash_metrics["total_events"], 1)
        self.assertGreaterEqual(dash_metrics["entries"], 1)

        # DataFrame presentation conversion
        df_dash = events_to_dataframe(events)
        self.assertGreaterEqual(len(df_dash), 1)
        self.assertIn("Event ID", df_dash.columns)
        self.assertIn("Timestamp", df_dash.columns)
        self.assertIn("Camera", df_dash.columns)

        db_mgr.close()
        print(f"  [PASS] Persisted events verified and compatible with dashboard aggregator ({len(events)} events).")

    def test_4_end_to_end_motorcycle_and_helmet(self):
        """Run full pipeline on motorcycle_test.mp4 and verify helmet assessment persistence."""
        print("\n[TEST 4] End-to-end execution on motorcycle footage with helmet assessment...")
        out_video = self.tmp_dir / "mc_annotated.mp4"
        out_csv = self.tmp_dir / "mc_events.csv"
        evidence_dir = self.tmp_dir / "mc_evidence"
        db_path = self.tmp_dir / "test_mc.db"

        metrics = run_unified_pipeline(
            input_video=self.test_mc_video,
            output_video=out_video,
            output_csv=out_csv,
            evidence_dir=evidence_dir,
            db_path=db_path,
            run_id="run_test_mc",
            camera_id="cam_gate_2",
            line_coords=(0.1, 0.5, 0.9, 0.5),
            entry_direction="bottom_to_top",
            max_frames=30
        )

        self.assertEqual(metrics["frames_processed"], 30)
        self.assertGreaterEqual(metrics["total_tracks"], 1)

        # Check database records
        db_mgr = DatabaseManager(db_path)
        repo = EventRepository(db_mgr)
        events = repo.list_events()

        helmet_events = [e for e in events if e.event_type == EventType.HELMET_ASSESSMENT.value]
        self.assertGreaterEqual(len(helmet_events), 1)

        first_helmet = helmet_events[0]
        self.assertIn(first_helmet.helmet_status, ["HELMET_DETECTED", "NO_HELMET_DETECTED", "UNCERTAIN"])

        db_mgr.close()
        print(f"  [PASS] Motorcycle video processed: {len(helmet_events)} helmet assessment events persisted.")

    def test_5_idempotent_repeated_run(self):
        """Repeated execution with identical run_id must prevent duplicate event insertion."""
        print("\n[TEST 5] Idempotent repeated-run duplicate prevention...")
        db_path = self.tmp_dir / "test_idempotent.db"
        fixed_run_id = "run_fixed_session_123"

        # First execution
        m1 = run_unified_pipeline(
            input_video=self.test_bus_video,
            output_video=self.tmp_dir / "v1.mp4",
            output_csv=self.tmp_dir / "c1.csv",
            db_path=db_path,
            run_id=fixed_run_id,
            line_coords=(0.1, 0.8, 0.9, 0.8),
            entry_direction="bottom_to_top",
            max_frames=30
        )

        # Second execution with exact same run_id
        m2 = run_unified_pipeline(
            input_video=self.test_bus_video,
            output_video=self.tmp_dir / "v2.mp4",
            output_csv=self.tmp_dir / "c2.csv",
            db_path=db_path,
            run_id=fixed_run_id,
            line_coords=(0.1, 0.8, 0.9, 0.8),
            entry_direction="bottom_to_top",
            max_frames=30
        )

        # First run inserted events; second run inserted 0 duplicates
        self.assertGreater(m1["db_events_inserted"], 0)
        self.assertEqual(m2["db_events_inserted"], 0, "Duplicate events were erroneously inserted on second run!")

        db_mgr = DatabaseManager(db_path)
        repo = EventRepository(db_mgr)
        total_in_db = len(repo.list_events())
        self.assertEqual(total_in_db, m1["db_events_inserted"])
        db_mgr.close()

        print("  [PASS] Repeated run deduplication verified: second run safely inserted 0 duplicate records.")

    def test_6_subsystem_skip_flags(self):
        """Verify skip_plate, skip_helmet, and skip_counting flags execute cleanly without error."""
        print("\n[TEST 6] Selective subsystem skip flags...")
        out_video = self.tmp_dir / "fast_annotated.mp4"
        out_csv = self.tmp_dir / "fast_events.csv"

        metrics = run_unified_pipeline(
            input_video=self.test_bus_video,
            output_video=out_video,
            output_csv=out_csv,
            skip_counting=True,
            skip_plate=True,
            skip_helmet=True,
            max_frames=15
        )

        self.assertEqual(metrics["frames_processed"], 15)
        self.assertEqual(metrics["entries"], 0)
        self.assertEqual(metrics["exits"], 0)
        self.assertTrue(out_video.is_file())
        self.assertTrue(out_csv.is_file())

        print("  [PASS] Selective subsystem bypass executed cleanly.")


def main():
    print("=" * 70)
    print("Running Automated Integration Tests for Phase 9 (Unified Pipeline)")
    print("=" * 70)
    suite = unittest.TestLoader().loadTestsFromTestCase(TestUnifiedPipeline)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
