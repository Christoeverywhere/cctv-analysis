"""
test_analytics.py - Automated Unit & Integration Test Suite for Traffic Analytics
Phase 8: Tests analytics queries, KPI cards, aggregations, boundary conditions,
time-series groupings, duplicate prevention, and CSV exports against isolated fixtures.
"""

from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Dict, List, Tuple
import unittest
import pandas as pd

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import (
    DatabaseManager,
    EventRepository,
    EventType,
    SecurityEventRecord,
)


def create_isolated_test_repo() -> Tuple[Path, DatabaseManager, EventRepository]:
    """Create a temporary database with schema initialized for isolated testing."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="test_analytics_"))
    db_file = tmp_dir / "analytics_test.db"
    mgr = DatabaseManager(db_path=db_file)
    repo = EventRepository(mgr)
    return tmp_dir, mgr, repo


class TestAnalytics(unittest.TestCase):
    """Test suite for Phase 8 Dashboard Analytics implementation."""

    def setUp(self):
        self.tmp_dir, self.mgr, self.repo = create_isolated_test_repo()

    def tearDown(self):
        self.mgr.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_start_end_time_boundaries(self):
        """1. Verify inclusive start/end boundary filtering and exclusion outside window."""
        print("\n[TEST 1] Start/end time boundary condition testing...")
        events = [
            SecurityEventRecord(
                event_id="evt_b_01",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T09:59:59Z",  # 1s before
                camera_id="cam_main",
                processing_run_id="run_b",
                direction="ENTRY",
            ),
            SecurityEventRecord(
                event_id="evt_b_02",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T10:00:00Z",  # Exact start
                camera_id="cam_main",
                processing_run_id="run_b",
                direction="ENTRY",
            ),
            SecurityEventRecord(
                event_id="evt_b_03",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T10:30:00Z",  # Interior
                camera_id="cam_main",
                processing_run_id="run_b",
                direction="EXIT",
            ),
            SecurityEventRecord(
                event_id="evt_b_04",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T11:00:00Z",  # Exact end
                camera_id="cam_main",
                processing_run_id="run_b",
                direction="EXIT",
            ),
            SecurityEventRecord(
                event_id="evt_b_05",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T11:00:01Z",  # 1s after
                camera_id="cam_main",
                processing_run_id="run_b",
                direction="ENTRY",
            ),
        ]
        for e in events:
            self.repo.insert_event(e)

        # Query exact [10:00:00, 11:00:00] interval
        st = "2026-10-09T10:00:00Z"
        et = "2026-10-09T11:00:00Z"
        results = self.repo.list_events(start_time=st, end_time=et)
        result_ids = {r.event_id for r in results}

        self.assertEqual(len(results), 3, "Expected exactly 3 events inside/on boundary")
        self.assertIn("evt_b_02", result_ids, "Exact start_time boundary must be included")
        self.assertIn("evt_b_03", result_ids, "Interior event must be included")
        self.assertIn("evt_b_04", result_ids, "Exact end_time boundary must be included")
        self.assertNotIn("evt_b_01", result_ids, "Event before start_time must be excluded")
        self.assertNotIn("evt_b_05", result_ids, "Event after end_time must be excluded")

        counts = self.repo.get_crossing_counts(start_time=st, end_time=et)
        self.assertEqual(counts["total"], 3)
        self.assertEqual(counts["entry"], 1)
        self.assertEqual(counts["exit"], 2)
        print("  [PASS] Start and end boundaries inclusive, external timestamps safely excluded.")

    def test_empty_periods(self):
        """2. Verify querying periods with no events returns zeros and None (N/A) without division error."""
        print("\n[TEST 2] Empty period handling...")
        # Database has no events in 2025
        st = "2025-01-01T00:00:00Z"
        et = "2025-01-02T00:00:00Z"

        counts = self.repo.get_crossing_counts(start_time=st, end_time=et)
        self.assertEqual(counts["total"], 0)
        self.assertEqual(counts["entry"], 0)
        self.assertEqual(counts["exit"], 0)
        self.assertEqual(counts["motorcycle"], 0)

        helmets = self.repo.get_helmet_counts(start_time=st, end_time=et)
        self.assertEqual(helmets["helmet_detected"], 0)
        self.assertEqual(helmets["no_helmet_detected"], 0)
        self.assertEqual(helmets["uncertain"], 0)
        self.assertEqual(helmets["not_applicable"], 0)
        self.assertIsNone(helmets["helmet_pct"], "Zero classifiable assessments must yield None (N/A)")

        cross_ts = self.repo.get_crossings_time_series(start_time=st, end_time=et)
        self.assertEqual(cross_ts, [])

        helmet_ts = self.repo.get_helmet_time_series(start_time=st, end_time=et)
        self.assertEqual(helmet_ts, [])

        veh_dist = self.repo.get_vehicle_type_distribution(start_time=st, end_time=et)
        self.assertEqual(veh_dist, [])

        evts = self.repo.list_events(start_time=st, end_time=et)
        self.assertEqual(evts, [])
        print("  [PASS] Empty time periods return zero-aggregates and N/A percentage safely.")

    def test_duplicate_event_handling(self):
        """3. Verify deterministic event deduplication prevents double-counting."""
        print("\n[TEST 3] Duplicate event prevention...")
        event_id = EventRepository.generate_event_id(
            processing_run_id="run_dedup",
            camera_id="cam_main",
            event_type="ENTRY_EXIT",
            track_id=10,
            frame_index=100,
            qualifier="ENTRY",
        )
        e1 = SecurityEventRecord(
            event_id=event_id,
            event_type="ENTRY_EXIT",
            timestamp="2026-10-09T10:00:00Z",
            camera_id="cam_main",
            processing_run_id="run_dedup",
            track_id=10,
            frame_index=100,
            direction="ENTRY",
            vehicle_class="car",
        )
        # First insertion succeeds
        inserted1, id1 = self.repo.insert_event(e1)
        self.assertTrue(inserted1)

        # Duplicate insertion with exact same event_id is safely ignored
        inserted2, id2 = self.repo.insert_event(e1, on_conflict="ignore")
        self.assertFalse(inserted2)

        # Confirm count remains exactly 1
        stats = self.repo.get_crossing_counts()
        self.assertEqual(stats["total"], 1, "Duplicate record must not increase total count")
        print("  [PASS] Duplicate events safely rejected; counts remain deduplicated.")

    def test_incoming_outgoing_totals(self):
        """4. Verify total crossings equals sum of incoming (ENTRY) and outgoing (EXIT)."""
        print("\n[TEST 4] Incoming/outgoing crossing totals...")
        records = [
            SecurityEventRecord(
                event_id=f"evt_io_{i}",
                event_type="ENTRY_EXIT",
                timestamp=f"2026-10-09T10:{i:02d}:00Z",
                camera_id="cam_main",
                processing_run_id="run_io",
                direction="ENTRY" if i < 3 else "EXIT",
                vehicle_class="car" if i % 2 == 0 else "motorcycle",
            )
            for i in range(5)  # 3 ENTRY (0, 1, 2), 2 EXIT (3, 4)
        ]
        for r in records:
            self.repo.insert_event(r)

        # All directions
        all_stats = self.repo.get_crossing_counts()
        self.assertEqual(all_stats["total"], 5)
        self.assertEqual(all_stats["entry"], 3)
        self.assertEqual(all_stats["exit"], 2)
        self.assertEqual(all_stats["entry"] + all_stats["exit"], all_stats["total"])

        # Filter by ENTRY
        entry_stats = self.repo.get_crossing_counts(direction="ENTRY")
        self.assertEqual(entry_stats["total"], 3)
        self.assertEqual(entry_stats["entry"], 3)
        self.assertEqual(entry_stats["exit"], 0)

        # Filter by EXIT
        exit_stats = self.repo.get_crossing_counts(direction="EXIT")
        self.assertEqual(exit_stats["total"], 2)
        self.assertEqual(exit_stats["entry"], 0)
        self.assertEqual(exit_stats["exit"], 2)
        print("  [PASS] Incoming + outgoing totals match aggregate crossings perfectly.")

    def test_helmet_percentage_denominator(self):
        """5. Verify helmet detection percentage uses HELMET_DETECTED / (HELMET_DETECTED + NO_HELMET_DETECTED)."""
        print("\n[TEST 5] Helmet percentage denominator calculation...")
        # 3 HELMET_DETECTED, 1 NO_HELMET_DETECTED
        # Denominator = 3 + 1 = 4. Percentage = 3 / 4 * 100 = 75.0%
        events = [
            SecurityEventRecord(
                event_id="evt_h_01",
                event_type="HELMET_ASSESSMENT",
                timestamp="2026-10-09T10:00:00Z",
                camera_id="cam_main",
                processing_run_id="run_h",
                vehicle_class="motorcycle",
                helmet_status="HELMET_DETECTED",
            ),
            SecurityEventRecord(
                event_id="evt_h_02",
                event_type="HELMET_ASSESSMENT",
                timestamp="2026-10-09T10:01:00Z",
                camera_id="cam_main",
                processing_run_id="run_h",
                vehicle_class="motorcycle",
                helmet_status="HELMET_DETECTED",
            ),
            SecurityEventRecord(
                event_id="evt_h_03",
                event_type="HELMET_ASSESSMENT",
                timestamp="2026-10-09T10:02:00Z",
                camera_id="cam_main",
                processing_run_id="run_h",
                vehicle_class="motorcycle",
                helmet_status="HELMET_DETECTED",
            ),
            SecurityEventRecord(
                event_id="evt_h_04",
                event_type="HELMET_ASSESSMENT",
                timestamp="2026-10-09T10:03:00Z",
                camera_id="cam_main",
                processing_run_id="run_h",
                vehicle_class="motorcycle",
                helmet_status="NO_HELMET_DETECTED",
            ),
        ]
        for e in events:
            self.repo.insert_event(e)

        h_stats = self.repo.get_helmet_counts()
        self.assertEqual(h_stats["helmet_detected"], 3)
        self.assertEqual(h_stats["no_helmet_detected"], 1)
        self.assertAlmostEqual(h_stats["helmet_pct"], 75.0, places=1)
        print("  [PASS] Helmet detection percentage computed accurately: 75.0%.")

    def test_uncertain_and_not_applicable_statuses(self):
        """6. Verify UNCERTAIN and NOT_APPLICABLE are strictly excluded from the percentage denominator."""
        print("\n[TEST 6] Uncertain and NOT_APPLICABLE exclusion...")
        # In addition to 3 HELMET_DETECTED and 1 NO_HELMET_DETECTED (from previous logic),
        # add 2 UNCERTAIN and 5 NOT_APPLICABLE
        events = [
            SecurityEventRecord(
                event_id="evt_u_01",
                event_type="HELMET_ASSESSMENT",
                timestamp="2026-10-09T10:00:00Z",
                camera_id="cam_main",
                processing_run_id="run_u",
                vehicle_class="motorcycle",
                helmet_status="HELMET_DETECTED",
            ),
            SecurityEventRecord(
                event_id="evt_u_02",
                event_type="HELMET_ASSESSMENT",
                timestamp="2026-10-09T10:01:00Z",
                camera_id="cam_main",
                processing_run_id="run_u",
                vehicle_class="motorcycle",
                helmet_status="NO_HELMET_DETECTED",
            ),
            SecurityEventRecord(
                event_id="evt_u_03",
                event_type="HELMET_ASSESSMENT",
                timestamp="2026-10-09T10:02:00Z",
                camera_id="cam_main",
                processing_run_id="run_u",
                vehicle_class="motorcycle",
                helmet_status="UNCERTAIN",
            ),
            SecurityEventRecord(
                event_id="evt_u_04",
                event_type="HELMET_ASSESSMENT",
                timestamp="2026-10-09T10:03:00Z",
                camera_id="cam_main",
                processing_run_id="run_u",
                vehicle_class="motorcycle",
                helmet_status="UNCERTAIN",
            ),
            SecurityEventRecord(
                event_id="evt_u_05",
                event_type="HELMET_ASSESSMENT",
                timestamp="2026-10-09T10:04:00Z",
                camera_id="cam_main",
                processing_run_id="run_u",
                vehicle_class="car",
                helmet_status="NOT_APPLICABLE",
            ),
            SecurityEventRecord(
                event_id="evt_u_06",
                event_type="HELMET_ASSESSMENT",
                timestamp="2026-10-09T10:05:00Z",
                camera_id="cam_main",
                processing_run_id="run_u",
                vehicle_class="bus",
                helmet_status="NOT_APPLICABLE",
            ),
        ]
        for e in events:
            self.repo.insert_event(e)

        h_stats = self.repo.get_helmet_counts()
        self.assertEqual(h_stats["helmet_detected"], 1)
        self.assertEqual(h_stats["no_helmet_detected"], 1)
        self.assertEqual(h_stats["uncertain"], 2)
        self.assertEqual(h_stats["not_applicable"], 2)

        # Denominator must ONLY be 1 + 1 = 2 (UNCERTAIN and NOT_APPLICABLE excluded)
        # Percentage = 1 / 2 * 100 = 50.0%
        self.assertAlmostEqual(h_stats["helmet_pct"], 50.0, places=1)
        print("  [PASS] UNCERTAIN and NOT_APPLICABLE verified excluded from denominator.")

    def test_multiple_cameras(self):
        """7. Verify camera filtering isolates each camera and aggregates correctly."""
        print("\n[TEST 7] Multi-camera isolation and aggregation...")
        events = [
            SecurityEventRecord(
                event_id="evt_cam_01",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T10:00:00Z",
                camera_id="cam_north",
                processing_run_id="run_cam",
                direction="ENTRY",
            ),
            SecurityEventRecord(
                event_id="evt_cam_02",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T10:01:00Z",
                camera_id="cam_north",
                processing_run_id="run_cam",
                direction="EXIT",
            ),
            SecurityEventRecord(
                event_id="evt_cam_03",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T10:02:00Z",
                camera_id="cam_south",
                processing_run_id="run_cam",
                direction="ENTRY",
            ),
        ]
        for e in events:
            self.repo.insert_event(e)

        cams = self.repo.get_distinct_cameras()
        self.assertEqual(cams, ["cam_north", "cam_south"])

        north_stats = self.repo.get_crossing_counts(camera_id="cam_north")
        self.assertEqual(north_stats["total"], 2)

        south_stats = self.repo.get_crossing_counts(camera_id="cam_south")
        self.assertEqual(south_stats["total"], 1)

        all_stats = self.repo.get_crossing_counts(camera_id=None)
        self.assertEqual(all_stats["total"], 3)
        self.assertEqual(north_stats["total"] + south_stats["total"], all_stats["total"])
        print("  [PASS] Camera filtering isolates sensors and combines to All Cameras total.")

    def test_timezone_consistency(self):
        """8. Verify queries handle mixed ISO 8601 (with Z or +00:00) and space timestamps consistently."""
        print("\n[TEST 8] Timezone and timestamp format consistency...")
        events = [
            SecurityEventRecord(
                event_id="evt_tz_01",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T10:15:00Z",  # ISO with Z
                camera_id="cam_main",
                processing_run_id="run_tz",
                direction="ENTRY",
            ),
            SecurityEventRecord(
                event_id="evt_tz_02",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T10:30:00+00:00",  # ISO with offset
                camera_id="cam_main",
                processing_run_id="run_tz",
                direction="EXIT",
            ),
            SecurityEventRecord(
                event_id="evt_tz_03",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09 10:45:00",  # Space-separated local string
                camera_id="cam_main",
                processing_run_id="run_tz",
                direction="ENTRY",
            ),
        ]
        for e in events:
            self.repo.insert_event(e)

        # Query full day range
        stats = self.repo.get_crossing_counts(
            start_time="2026-10-09T00:00:00Z",
            end_time="2026-10-09T23:59:59Z"
        )
        self.assertEqual(stats["total"], 3, "All three timestamp formats must be matched")
        self.assertEqual(stats["entry"], 2)
        self.assertEqual(stats["exit"], 1)

        # Time series grouping should combine into the 10:00 hour
        ts = self.repo.get_crossings_time_series(group_by="hour")
        self.assertEqual(len(ts), 1)
        self.assertEqual(ts[0]["period"], "2026-10-09 10:00")
        self.assertEqual(ts[0]["total"], 3)
        print("  [PASS] Mixed ISO and space-separated timestamps parsed and grouped uniformly.")

    def test_chart_kpi_total_consistency(self):
        """9. Verify time-series chart totals strictly match KPI card aggregates."""
        print("\n[TEST 9] Chart and KPI total consistency...")
        # Create events across 2 different hours
        events = [
            # Hour 1 (08:00)
            SecurityEventRecord(
                event_id="evt_chk_01",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T08:15:00Z",
                camera_id="cam_main",
                processing_run_id="run_chk",
                direction="ENTRY",
                vehicle_class="car",
            ),
            SecurityEventRecord(
                event_id="evt_chk_02",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T08:45:00Z",
                camera_id="cam_main",
                processing_run_id="run_chk",
                direction="EXIT",
                vehicle_class="motorcycle",
            ),
            # Hour 2 (09:00)
            SecurityEventRecord(
                event_id="evt_chk_03",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T09:10:00Z",
                camera_id="cam_main",
                processing_run_id="run_chk",
                direction="ENTRY",
                vehicle_class="car",
            ),
            # Helmets
            SecurityEventRecord(
                event_id="evt_chk_04",
                event_type="HELMET_ASSESSMENT",
                timestamp="2026-10-09T08:45:00Z",
                camera_id="cam_main",
                processing_run_id="run_chk",
                vehicle_class="motorcycle",
                helmet_status="HELMET_DETECTED",
            ),
            SecurityEventRecord(
                event_id="evt_chk_05",
                event_type="HELMET_ASSESSMENT",
                timestamp="2026-10-09T09:20:00Z",
                camera_id="cam_main",
                processing_run_id="run_chk",
                vehicle_class="motorcycle",
                helmet_status="NO_HELMET_DETECTED",
            ),
            SecurityEventRecord(
                event_id="evt_chk_06",
                event_type="HELMET_ASSESSMENT",
                timestamp="2026-10-09T09:25:00Z",
                camera_id="cam_main",
                processing_run_id="run_chk",
                vehicle_class="motorcycle",
                helmet_status="UNCERTAIN",
            ),
        ]
        for e in events:
            self.repo.insert_event(e)

        # 1. Crossing KPI vs Time Series
        crossing_kpi = self.repo.get_crossing_counts()
        crossings_ts = self.repo.get_crossings_time_series(group_by="hour")

        ts_total = sum(p["total"] for p in crossings_ts)
        ts_entry = sum(p["entry"] for p in crossings_ts)
        ts_exit = sum(p["exit"] for p in crossings_ts)

        self.assertEqual(ts_total, crossing_kpi["total"], "Chart total must equal KPI total")
        self.assertEqual(ts_entry, crossing_kpi["entry"], "Chart entry must equal KPI entry")
        self.assertEqual(ts_exit, crossing_kpi["exit"], "Chart exit must equal KPI exit")

        # 2. Helmet KPI vs Time Series
        helmet_kpi = self.repo.get_helmet_counts()
        helmet_ts = self.repo.get_helmet_time_series(group_by="hour")

        ts_hd = sum(p["helmet_detected"] for p in helmet_ts)
        ts_nhd = sum(p["no_helmet_detected"] for p in helmet_ts)
        ts_unc = sum(p["uncertain"] for p in helmet_ts)

        self.assertEqual(ts_hd, helmet_kpi["helmet_detected"])
        self.assertEqual(ts_nhd, helmet_kpi["no_helmet_detected"])
        self.assertEqual(ts_unc, helmet_kpi["uncertain"])

        # 3. Vehicle distribution sum vs event count
        veh_dist = self.repo.get_vehicle_type_distribution()
        veh_total = sum(v["count"] for v in veh_dist)
        self.assertEqual(veh_total, 6)
        print("  [PASS] Time-series chart sums agree 100% with KPI cards.")

    def test_csv_export_matching_filters(self):
        """10. Verify CSV export content accurately matches the applied filter window."""
        print("\n[TEST 10] CSV export filter matching...")
        events = [
            SecurityEventRecord(
                event_id="evt_exp_01",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T10:00:00Z",
                camera_id="cam_gate_1",
                processing_run_id="run_exp",
                direction="ENTRY",
                vehicle_class="car",
            ),
            SecurityEventRecord(
                event_id="evt_exp_02",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T10:05:00Z",
                camera_id="cam_gate_1",
                processing_run_id="run_exp",
                direction="EXIT",
                vehicle_class="truck",
            ),
            SecurityEventRecord(
                event_id="evt_exp_03",
                event_type="ENTRY_EXIT",
                timestamp="2026-10-09T10:10:00Z",
                camera_id="cam_gate_2",
                processing_run_id="run_exp",
                direction="ENTRY",
                vehicle_class="motorcycle",
            ),
        ]
        for e in events:
            self.repo.insert_event(e)

        # Export with filters: direction=ENTRY and camera_id=cam_gate_1
        csv_path = self.tmp_dir / "export_test.csv"
        filters = {
            "direction": "ENTRY",
            "camera_id": "cam_gate_1",
            "start_time": "2026-10-09T09:00:00Z",
            "end_time": "2026-10-09T11:00:00Z",
        }
        count = self.repo.export_to_csv(output_path=csv_path, filters=filters)
        self.assertEqual(count, 1)

        # Validate CSV contents
        df = pd.read_csv(csv_path)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["event_id"], "evt_exp_01")
        self.assertEqual(df.iloc[0]["direction"], "ENTRY")
        self.assertEqual(df.iloc[0]["camera_id"], "cam_gate_1")
        print("  [PASS] CSV export matches active filters and produces valid format.")


def main():
    print("=" * 70)
    print("Running Automated Tests for CampusSecurityAI Traffic Analytics")
    print("=" * 70)
    suite = unittest.TestLoader().loadTestsFromTestCase(TestAnalytics)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    print("=" * 70)
    print(f"Analytics Test Suite: {result.testsRun} run, {len(result.failures)} failures, {len(result.errors)} errors.")
    print("=" * 70)
    return len(result.failures) == 0 and len(result.errors) == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
