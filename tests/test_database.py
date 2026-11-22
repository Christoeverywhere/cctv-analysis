"""
test_database.py - Automated Test Suite for CampusSecurityAI Phase 7 SQLite Storage
Covers all 16 required test scenarios:
1. Database initialization.
2. Schema version and migrations.
3. Inserting an entry/exit event.
4. Inserting a plate observation.
5. Inserting a helmet assessment.
6. Null and not-applicable field handling.
7. Parameterized search queries.
8. Event timestamp and source/run ID preservation.
9. Duplicate-write prevention (idempotency).
10. Preservation of distinct events on the same vehicle track.
11. Transaction rollback after a failed write.
12. Review-state updates without modifying original observations.
13. Missing snapshot handling.
14. CSV export contents.
15. Filtering by time range, plate candidate, and review status.
16. Reopening the database and verifying persistence.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import (
    DatabaseManager,
    EventRepository,
    EventType,
    ReviewStatus,
    SecurityEventRecord,
    ReviewHistoryRecord
)


def get_temp_repo():
    """Helper to create a fresh temporary file-based database and repository."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="campus_sec_test_"))
    db_file = tmp_dir / "test_security.db"
    mgr = DatabaseManager(db_path=db_file)
    repo = EventRepository(mgr)
    return repo, mgr, tmp_dir, db_file


def test_1_database_initialization():
    """Verify tables, indexes, and pragmas are properly initialized."""
    print("\n[TEST 1] Database initialization...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        with mgr.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = {row["name"] for row in cursor.fetchall()}
            assert "schema_migrations" in tables, "Missing schema_migrations table"
            assert "security_events" in tables, "Missing security_events table"
            assert "review_history" in tables, "Missing review_history table"

            cursor.execute("SELECT name FROM sqlite_master WHERE type='index'")
            indexes = {row["name"] for row in cursor.fetchall()}
            assert "idx_events_timestamp" in indexes, "Missing timestamp index"
            assert "idx_events_plate" in indexes, "Missing plate index"
            assert "idx_events_review_status" in indexes, "Missing review_status index"

        print("  [PASS] Tables and indexes initialized successfully.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_2_schema_version_and_migrations():
    """Verify schema version tracking and idempotent migration execution."""
    print("\n[TEST 2] Schema version and migrations...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        from database.db_manager import CURRENT_SCHEMA_VERSION
        ver = mgr.get_current_version()
        assert ver == CURRENT_SCHEMA_VERSION, f"Expected version {CURRENT_SCHEMA_VERSION}, got {ver}"

        # Re-running initialize_schema must be idempotent
        ver_again = mgr.initialize_schema()
        assert ver_again == CURRENT_SCHEMA_VERSION, f"Expected version {CURRENT_SCHEMA_VERSION} after idempotent run, got {ver_again}"

        print(f"  [PASS] Schema version verified: version {ver} (idempotent).")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_3_insert_entry_exit_event():
    """Verify inserting and retrieving a virtual line crossing event."""
    print("\n[TEST 3] Inserting entry/exit crossing event...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        evt_id = EventRepository.generate_event_id("run_01", "cam_gate", "ENTRY_EXIT", 101, 45, "ENTRY")
        rec = SecurityEventRecord(
            event_id=evt_id,
            event_type="ENTRY_EXIT",
            timestamp="2026-10-09T08:00:00Z",
            camera_id="cam_gate",
            processing_run_id="run_01",
            track_id=101,
            vehicle_class="car",
            direction="ENTRY",
            plate_confidence=0.885,
            frame_index=45,
            video_time_sec=1.5,
            bbox=(100.0, 150.0, 300.0, 400.0),
            review_status="CONFIRMED"
        )
        inserted, returned_id = repo.insert_event(rec)
        assert inserted is True, "Failed to insert event"
        assert returned_id == evt_id

        fetched = repo.get_event_by_id(evt_id)
        assert fetched is not None, "Failed to fetch inserted event"
        assert fetched.event_type == "ENTRY_EXIT"
        assert fetched.direction == "ENTRY"
        assert fetched.vehicle_class == "car"
        assert fetched.bbox == (100.0, 150.0, 300.0, 400.0)

        print("  [PASS] Entry/exit event persisted and read back with identical values.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_4_insert_plate_observation():
    """Verify inserting a license plate recognition event with raw OCR and normalized text."""
    print("\n[TEST 4] Inserting licence plate recognition event...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        evt_id = EventRepository.generate_event_id("run_01", "cam_gate", "PLATE_RECOGNITION", 202, 60, "TN00AA0000")
        rec = SecurityEventRecord(
            event_id=evt_id,
            event_type="PLATE_RECOGNITION",
            timestamp="2026-10-09T08:05:00Z",
            camera_id="cam_gate",
            processing_run_id="run_01",
            track_id=202,
            vehicle_class="car",
            raw_ocr_text="TN 00 AA 0000",
            normalized_plate="TN00AA0000",
            plate_confidence=0.8014,
            ocr_confidence=0.4244,
            is_valid_format=True,
            state_code="TN",
            state_name="Tamil Nadu",
            frame_index=60,
            video_time_sec=2.0,
            evidence_path="outputs/plate_crops/plate_202.jpg",
            needs_review=True,
            review_status="PENDING"
        )
        inserted, returned_id = repo.insert_event(rec)
        assert inserted is True

        fetched = repo.get_event_by_id(evt_id)
        assert fetched is not None
        assert fetched.raw_ocr_text == "TN 00 AA 0000"
        assert fetched.normalized_plate == "TN00AA0000"
        assert fetched.is_valid_format is True
        assert fetched.state_code == "TN"
        assert fetched.needs_review is True
        assert fetched.review_status == "PENDING"

        print("  [PASS] Plate recognition event persisted with raw and normalized text.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_5_insert_helmet_assessment():
    """Verify inserting a motorcycle rider helmet safety assessment."""
    print("\n[TEST 5] Inserting helmet safety assessment...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        evt_id = EventRepository.generate_event_id("run_01", "cam_gate", "HELMET_ASSESSMENT", 303, 80, "NO_HELMET_DETECTED")
        rec = SecurityEventRecord(
            event_id=evt_id,
            event_type="HELMET_ASSESSMENT",
            timestamp="2026-10-09T08:10:00Z",
            camera_id="cam_gate",
            processing_run_id="run_01",
            track_id=303,
            vehicle_class="motorcycle",
            helmet_status="NO_HELMET_DETECTED",
            helmet_confidence=0.7814,
            frame_index=80,
            video_time_sec=2.67,
            evidence_path="outputs/helmet_detection/evidence/track_303_no_helmet.jpg",
            needs_review=True,
            review_status="PENDING",
            reviewer_notes="Exposed head without helmet detected"
        )
        inserted, returned_id = repo.insert_event(rec)
        assert inserted is True

        fetched = repo.get_event_by_id(evt_id)
        assert fetched is not None
        assert fetched.helmet_status == "NO_HELMET_DETECTED"
        assert round(fetched.helmet_confidence, 4) == 0.7814
        assert fetched.needs_review is True

        print("  [PASS] Helmet assessment event persisted with status and confidence.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_6_null_and_not_applicable_field_handling():
    """Verify non-applicable fields remain cleanly NULL without error or fabrication."""
    print("\n[TEST 6] Null and not-applicable field handling...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        # Bus crossing: plate OCR is null, helmet is NOT_APPLICABLE
        evt_id = EventRepository.generate_event_id("run_01", "cam_gate", "ENTRY_EXIT", 404, 10, "bus")
        rec = SecurityEventRecord(
            event_id=evt_id,
            event_type="ENTRY_EXIT",
            timestamp="2026-10-09T08:15:00Z",
            camera_id="cam_gate",
            processing_run_id="run_01",
            track_id=404,
            vehicle_class="bus",
            direction="ENTRY",
            helmet_status="NOT_APPLICABLE"
        )
        inserted, _ = repo.insert_event(rec)
        assert inserted is True

        fetched = repo.get_event_by_id(evt_id)
        assert fetched.raw_ocr_text is None, "Expected null raw_ocr_text"
        assert fetched.normalized_plate is None, "Expected null normalized_plate"
        assert fetched.plate_confidence is None, "Expected null plate_confidence"
        assert fetched.ocr_confidence is None, "Expected null ocr_confidence"
        assert fetched.is_valid_format is None, "Expected null is_valid_format"
        assert fetched.bbox is None, "Expected null bbox"
        assert fetched.evidence_path is None, "Expected null evidence_path"
        assert fetched.helmet_status == "NOT_APPLICABLE"

        print("  [PASS] Null and NOT_APPLICABLE fields handled without default value corruption.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_7_parameterized_search_queries():
    """Verify parameterized SQL search queries protect against SQL injection."""
    print("\n[TEST 7] Parameterized search queries (SQL injection safety)...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        evt_id = EventRepository.generate_event_id("run_01", "cam_gate", "PLATE_RECOGNITION", 505, 1, "KA01AB1234")
        rec = SecurityEventRecord(
            event_id=evt_id,
            event_type="PLATE_RECOGNITION",
            timestamp="2026-10-09T08:20:00Z",
            camera_id="cam_gate",
            processing_run_id="run_01",
            track_id=505,
            normalized_plate="KA01AB1234"
        )
        repo.insert_event(rec)

        # Attempt SQL injection string as plate search
        injection_query = "' OR '1'='1"
        res_injection = repo.list_events(plate_query=injection_query)
        assert len(res_injection) == 0, "SQL injection query should return 0 results"

        # Legitimate search
        res_legit = repo.list_events(plate_query="KA01")
        assert len(res_legit) == 1, "Legitimate search should return 1 record"

        print("  [PASS] Queries are properly parameterized; injection patterns treated as literal data.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_8_event_timestamp_and_run_id_preservation():
    """Verify timestamps in UTC ISO 8601 and processing_run_id are preserved exactly."""
    print("\n[TEST 8] Event timestamp and run ID preservation...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        exact_ts = "2026-10-09T08:30:15.123456Z"
        exact_run = "batch_run_campus_2026_alpha"
        evt_id = EventRepository.generate_event_id(exact_run, "cam_gate", "ENTRY_EXIT", 606, 15)
        rec = SecurityEventRecord(
            event_id=evt_id,
            event_type="ENTRY_EXIT",
            timestamp=exact_ts,
            camera_id="cam_gate",
            processing_run_id=exact_run,
            track_id=606
        )
        repo.insert_event(rec)

        fetched = repo.get_event_by_id(evt_id)
        assert fetched.timestamp == exact_ts, f"Timestamp mutated: {fetched.timestamp}"
        assert fetched.processing_run_id == exact_run, f"Run ID mutated: {fetched.processing_run_id}"

        print("  [PASS] UTC ISO timestamp and batch run identifier preserved without alteration.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_9_duplicate_write_prevention():
    """Verify idempotent writes prevent duplicate rows when re-running the same batch/event."""
    print("\n[TEST 9] Duplicate-write prevention (idempotency)...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        evt_id = EventRepository.generate_event_id("run_reprocess", "cam_gate", "ENTRY_EXIT", 707, 30)
        rec = SecurityEventRecord(
            event_id=evt_id,
            event_type="ENTRY_EXIT",
            timestamp="2026-10-09T08:40:00Z",
            camera_id="cam_gate",
            processing_run_id="run_reprocess",
            track_id=707
        )

        # First insert
        ins1, _ = repo.insert_event(rec, on_conflict="ignore")
        assert ins1 is True, "First insert should succeed"

        # Second insert of identical event ID
        ins2, _ = repo.insert_event(rec, on_conflict="ignore")
        assert ins2 is False, "Second insert should be ignored as duplicate"

        # Verify only 1 row exists
        all_events = repo.list_events(processing_run_id="run_reprocess")
        assert len(all_events) == 1, f"Expected exactly 1 event, found {len(all_events)}"

        print("  [PASS] Duplicate insertion safely rejected without error or data duplication.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_10_distinct_events_same_track_preservation():
    """Verify distinct events occurring on the same tracked vehicle are both preserved."""
    print("\n[TEST 10] Preservation of distinct events on the same vehicle track...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        track_id = 808
        run_id = "run_multi_event"

        # Event A: Entry line crossing at frame 20
        evt_cross = EventRepository.generate_event_id(run_id, "cam_gate", "ENTRY_EXIT", track_id, 20)
        rec_cross = SecurityEventRecord(
            event_id=evt_cross,
            event_type="ENTRY_EXIT",
            timestamp="2026-10-09T08:45:00Z",
            camera_id="cam_gate",
            processing_run_id=run_id,
            track_id=track_id,
            direction="ENTRY",
            frame_index=20
        )
        repo.insert_event(rec_cross)

        # Event B: Plate recognition observation at frame 25
        evt_plate = EventRepository.generate_event_id(run_id, "cam_gate", "PLATE_RECOGNITION", track_id, 25)
        rec_plate = SecurityEventRecord(
            event_id=evt_plate,
            event_type="PLATE_RECOGNITION",
            timestamp="2026-10-09T08:45:01Z",
            camera_id="cam_gate",
            processing_run_id=run_id,
            track_id=track_id,
            normalized_plate="DL01XY9999",
            frame_index=25
        )
        repo.insert_event(rec_plate)

        # Query events for track 808
        track_events = repo.list_events(track_id=track_id)
        assert len(track_events) == 2, f"Expected 2 distinct events for track {track_id}, got {len(track_events)}"
        types = {e.event_type for e in track_events}
        assert types == {"ENTRY_EXIT", "PLATE_RECOGNITION"}

        print("  [PASS] Distinct events on identical track ID safely retained.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_11_transaction_rollback():
    """Verify database rolls back atomic transactions on errors without leaving partial data."""
    print("\n[TEST 11] Transaction rollback after failed write...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        # Insert initial valid event
        evt_id = "evt_initial_valid"
        rec = SecurityEventRecord(
            event_id=evt_id,
            event_type="ENTRY_EXIT",
            timestamp="2026-10-09T08:50:00Z",
            camera_id="cam_gate",
            processing_run_id="run_01"
        )
        repo.insert_event(rec)

        # Try a failing transaction block
        try:
            with mgr.get_connection() as conn:
                cur = conn.cursor()
                cur.execute("INSERT INTO security_events (event_id, event_type, timestamp, camera_id, processing_run_id, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                            ("evt_should_rollback", "TEST", "2026-10-09T08:51:00Z", "cam", "run", "2026-10-09T08:51:00Z"))
                # Cause deliberate error (duplicate primary key or invalid foreign key / syntax)
                cur.execute("INSERT INTO non_existent_table VALUES (1)")
                conn.commit()
        except sqlite3.OperationalError:
            pass  # Expected exception

        # Verify evt_should_rollback was rolled back
        rolled_back = repo.get_event_by_id("evt_should_rollback")
        assert rolled_back is None, "Rolled-back record should not exist in database"

        # Verify initial record still intact
        initial = repo.get_event_by_id(evt_id)
        assert initial is not None, "Initial record should remain intact"

        print("  [PASS] Transaction rolled back cleanly; partial writes prevented.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_12_review_state_updates_without_modifying_observations():
    """Verify human review updates state and writes audit history without altering model readings."""
    print("\n[TEST 12] Review-state updates without modifying original observations...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        evt_id = "evt_for_audit_review"
        rec = SecurityEventRecord(
            event_id=evt_id,
            event_type="PLATE_RECOGNITION",
            timestamp="2026-10-09T09:00:00Z",
            camera_id="cam_gate",
            processing_run_id="run_review",
            raw_ocr_text="CH 01 T 1234",
            normalized_plate="CH01T1234",
            ocr_confidence=0.45,
            needs_review=True,
            review_status="PENDING"
        )
        repo.insert_event(rec)

        # Auditor reviews and confirms
        updated = repo.update_review_status(
            event_id=evt_id,
            new_status=ReviewStatus.CONFIRMED,
            reviewer_id="officer_sharma",
            notes="Plate visually verified on CCTV snapshot."
        )
        assert updated is True, "Update review status failed"

        # Verify event row
        fetched = repo.get_event_by_id(evt_id)
        assert fetched.review_status == "CONFIRMED"
        assert fetched.reviewer_id == "officer_sharma"
        assert fetched.reviewer_notes == "Plate visually verified on CCTV snapshot."
        # ORIGINAL MODEL OBSERVATIONS MUST BE 100% UNCHANGED
        assert fetched.raw_ocr_text == "CH 01 T 1234"
        assert fetched.normalized_plate == "CH01T1234"
        assert fetched.ocr_confidence == 0.45
        assert fetched.needs_review is True  # Original model flag preserved

        # Verify audit history table
        history = repo.get_review_history(evt_id)
        assert len(history) == 1, f"Expected 1 history record, got {len(history)}"
        assert history[0].previous_status == "PENDING"
        assert history[0].new_status == "CONFIRMED"
        assert history[0].reviewer_id == "officer_sharma"

        print("  [PASS] Review status updated with audit log while preserving verbatim model evidence.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_13_missing_snapshot_handling():
    """Verify missing evidence snapshot files are handled safely without crashing."""
    print("\n[TEST 13] Missing snapshot handling...")
    assert EventRepository.verify_evidence_path(None) is False
    assert EventRepository.verify_evidence_path("N/A") is False
    assert EventRepository.verify_evidence_path("data/snapshots/definitely_does_not_exist_9999.jpg") is False

    # Check an existing file
    existing_img = PROJECT_ROOT / "data" / "test_images" / "bus.jpg"
    if existing_img.is_file():
        assert EventRepository.verify_evidence_path(str(existing_img)) is True

    print("  [PASS] Missing evidence snapshot files detected safely without exceptions.")


def test_14_csv_export_contents():
    """Verify CSV export writes valid headers and rows matching stored events."""
    print("\n[TEST 14] CSV export contents verification...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        # Populate 2 sample events
        e1 = SecurityEventRecord(
            event_id="evt_export_1",
            event_type="ENTRY_EXIT",
            timestamp="2026-10-09T09:10:00Z",
            camera_id="cam_main",
            processing_run_id="run_csv",
            track_id=1,
            vehicle_class="truck",
            direction="EXIT"
        )
        e2 = SecurityEventRecord(
            event_id="evt_export_2",
            event_type="PLATE_RECOGNITION",
            timestamp="2026-10-09T09:11:00Z",
            camera_id="cam_main",
            processing_run_id="run_csv",
            track_id=2,
            vehicle_class="car",
            normalized_plate="MH12AB1234"
        )
        repo.insert_event(e1)
        repo.insert_event(e2)

        export_csv_path = tmp_dir / "exported_events.csv"
        count = repo.export_to_csv(export_csv_path, filters={"processing_run_id": "run_csv"})
        assert count == 2, f"Expected 2 exported events, got {count}"
        assert export_csv_path.is_file() and export_csv_path.stat().st_size > 0

        # Read back CSV and check headers
        with open(export_csv_path, mode="r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines()]
            assert len(lines) == 3, f"Expected header + 2 rows (3 lines), got {len(lines)}"
            assert "event_id" in lines[0]
            assert "normalized_plate" in lines[0]
            assert "MH12AB1234" in lines[1] or "MH12AB1234" in lines[2]

        print(f"  [PASS] CSV export generated valid format with {count} records.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_15_filtering_time_plate_and_status():
    """Verify multi-criteria filtering by time range, plate candidate, and review status."""
    print("\n[TEST 15] Filtering by time range, plate candidate, and review status...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        # Populate diverse records
        records = [
            SecurityEventRecord(
                event_id=f"evt_filter_{i}",
                event_type="PLATE_RECOGNITION",
                timestamp=f"2026-10-09T10:{i:02d}:00Z",
                camera_id="cam_gate_1" if i % 2 == 0 else "cam_gate_2",
                processing_run_id="run_filt",
                normalized_plate=f"TN{i:02d}AA1000",
                needs_review=(i % 2 == 0),
                review_status="PENDING" if (i % 2 == 0) else "CONFIRMED"
            )
            for i in range(1, 7)
        ]
        for r in records:
            repo.insert_event(r)

        # Filter A: plate substring
        tn02 = repo.list_events(plate_query="TN02")
        assert len(tn02) == 1 and tn02[0].normalized_plate == "TN02AA1000"

        # Filter B: pending reviews
        pending = repo.get_pending_reviews()
        assert len(pending) == 3, f"Expected 3 pending reviews, got {len(pending)}"

        # Filter C: time range
        ranged = repo.list_events(start_time="2026-10-09T10:02:00Z", end_time="2026-10-09T10:04:00Z")
        assert len(ranged) == 3, f"Expected 3 records in range, got {len(ranged)}"

        print("  [PASS] Multi-criteria filtering by time, plate substring, and review status verified.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_16_reopening_database_persistence():
    """Verify data persistence after closing and reopening the SQLite database file."""
    print("\n[TEST 16] Reopening database and verifying persistence...")
    repo, mgr, tmp_dir, db_file = get_temp_repo()
    try:
        evt_id = "evt_persist_check"
        rec = SecurityEventRecord(
            event_id=evt_id,
            event_type="HELMET_ASSESSMENT",
            timestamp="2026-10-09T11:00:00Z",
            camera_id="cam_main",
            processing_run_id="run_persist",
            track_id=999,
            vehicle_class="motorcycle",
            helmet_status="HELMET_DETECTED",
            helmet_confidence=0.88
        )
        repo.insert_event(rec)

        # Close database connection
        mgr.close()

        # Reopen with a completely new DatabaseManager pointing to the exact same file
        mgr_new = DatabaseManager(db_path=db_file)
        repo_new = EventRepository(mgr_new)

        fetched = repo_new.get_event_by_id(evt_id)
        assert fetched is not None, "Failed to retrieve persisted record after reopening database"
        assert fetched.track_id == 999
        assert fetched.helmet_status == "HELMET_DETECTED"
        assert round(fetched.helmet_confidence, 2) == 0.88

        mgr_new.close()
        print("  [PASS] Database successfully reopened; records persisted across connection lifecycles.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    print("=" * 70)
    print("Running Automated Tests for Phase 7 (SQLite Persistence & Audit Trail)")
    print("=" * 70)

    tests = [
        test_1_database_initialization,
        test_2_schema_version_and_migrations,
        test_3_insert_entry_exit_event,
        test_4_insert_plate_observation,
        test_5_insert_helmet_assessment,
        test_6_null_and_not_applicable_field_handling,
        test_7_parameterized_search_queries,
        test_8_event_timestamp_and_run_id_preservation,
        test_9_duplicate_write_prevention,
        test_10_distinct_events_same_track_preservation,
        test_11_transaction_rollback,
        test_12_review_state_updates_without_modifying_observations,
        test_13_missing_snapshot_handling,
        test_14_csv_export_contents,
        test_15_filtering_time_plate_and_status,
        test_16_reopening_database_persistence,
    ]

    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {test_fn.__name__}: {e}")
            failed += 1

    print("\n" + "=" * 70)
    print(f"Phase 7 Test Suite Summary: {passed}/{len(tests)} passed, {failed} failed.")
    print("=" * 70)

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
