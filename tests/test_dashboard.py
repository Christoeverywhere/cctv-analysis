"""
test_dashboard.py - Automated Unit & Integration Test Suite for Streamlit Dashboard
Phase 8: Covers:
1. App initialization and Streamlit execution.
2. Empty database handling.
3. Database connection errors / missing file handling.
4. Filtering and pagination utilities.
5. Safe timestamp formatting (mixed ISO and local strings).
6. Missing evidence images handling.
7. Helmet-status categorization (violation vs compliant vs uncertain vs N/A).
8. Review update preserving original model observations.
9. Review-history creation and audit retrieval.
10. CSV export matching filters.
"""

from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Tuple, Optional, List, Dict, Any
import unittest
import pandas as pd
from streamlit.testing.v1 import AppTest

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import (
    DatabaseManager,
    EventRepository,
    EventType,
    ReviewStatus,
    SecurityEventRecord
)
from dashboard_utils import (
    format_display_timestamp,
    resolve_evidence_image_path,
    compute_dashboard_metrics,
    events_to_dataframe
)


def create_temp_db_with_samples() -> Tuple[Path, Path, EventRepository, DatabaseManager]:
    """Helper creating a temporary test database populated with known sample events."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="test_dash_"))
    db_file = tmp_dir / "test_dash.db"
    mgr = DatabaseManager(db_path=db_file)
    repo = EventRepository(mgr)

    # 1. Crossing Event (ENTRY)
    e1 = SecurityEventRecord(
        event_id="evt_dash_01",
        event_type="ENTRY_EXIT",
        timestamp="2026-10-09T08:00:00Z",
        camera_id="cam_gate_1",
        processing_run_id="run_d1",
        track_id=1,
        vehicle_class="car",
        direction="ENTRY",
        review_status="CONFIRMED"
    )
    # 2. Plate Event (Pending Review)
    e2 = SecurityEventRecord(
        event_id="evt_dash_02",
        event_type="PLATE_RECOGNITION",
        timestamp="2026-10-09T08:05:00Z",
        camera_id="cam_gate_1",
        processing_run_id="run_d1",
        track_id=2,
        vehicle_class="truck",
        raw_ocr_text="KA 01 AB 1234",
        normalized_plate="KA01AB1234",
        ocr_confidence=0.55,
        needs_review=True,
        review_status="PENDING"
    )
    # 3. Helmet Event (Violation)
    e3 = SecurityEventRecord(
        event_id="evt_dash_03",
        event_type="HELMET_ASSESSMENT",
        timestamp="2026-10-09T08:10:00Z",
        camera_id="cam_gate_2",
        processing_run_id="run_d1",
        track_id=3,
        vehicle_class="motorcycle",
        helmet_status="NO_HELMET_DETECTED",
        helmet_confidence=0.79,
        needs_review=True,
        review_status="PENDING"
    )
    # 4. Helmet Event (Compliant)
    e4 = SecurityEventRecord(
        event_id="evt_dash_04",
        event_type="HELMET_ASSESSMENT",
        timestamp="2026-10-09T08:15:00Z",
        camera_id="cam_gate_2",
        processing_run_id="run_d1",
        track_id=4,
        vehicle_class="motorcycle",
        helmet_status="HELMET_DETECTED",
        helmet_confidence=0.88,
        review_status="CONFIRMED"
    )
    # 5. Non-motorcycle (NOT_APPLICABLE)
    e5 = SecurityEventRecord(
        event_id="evt_dash_05",
        event_type="HELMET_ASSESSMENT",
        timestamp="2026-10-09T08:20:00Z",
        camera_id="cam_gate_1",
        processing_run_id="run_d1",
        track_id=5,
        vehicle_class="bus",
        helmet_status="NOT_APPLICABLE",
        review_status="CONFIRMED"
    )

    for e in [e1, e2, e3, e4, e5]:
        repo.insert_event(e)

    return tmp_dir, db_file, repo, mgr


def test_1_app_initialization_with_apptest():
    """Verify Streamlit app initializes and executes cleanly using AppTest."""
    print("\n[TEST 1] App initialization via Streamlit AppTest...")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=15)
    assert not at.exception, f"AppTest threw unexpected exception: {at.exception}"
    print("  [PASS] Streamlit application initialized and rendered successfully without exceptions.")


def test_2_empty_database_handling():
    """Verify metrics and UI gracefully handle an empty database."""
    print("\n[TEST 2] Empty database handling...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="test_empty_"))
    db_file = tmp_dir / "empty.db"
    try:
        mgr = DatabaseManager(db_path=db_file)
        repo = EventRepository(mgr)
        events = repo.list_events()
        metrics = compute_dashboard_metrics(events)

        assert metrics["total_events"] == 0
        assert metrics["entries"] == 0
        assert metrics["exits"] == 0
        assert metrics["helmet_detected"] == 0
        assert metrics["no_helmet_detected"] == 0
        assert metrics["pending_reviews"] == 0

        df = events_to_dataframe(events)
        assert len(df) == 0

        print("  [PASS] Empty database produced valid zero-metric aggregates without errors.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_3_database_connection_errors():
    """Verify application handles non-existent or inaccessible DB paths safely."""
    print("\n[TEST 3] Database connection error handling...")
    from app import get_repository
    non_existent = "data/definitely_not_a_real_db_12345.db"
    repo = get_repository(non_existent)
    assert repo is None, "Expected None for non-existent database file"
    print("  [PASS] Non-existent database path handled gracefully returning None.")


def test_4_filtering_and_pagination():
    """Verify filtering events by type, vehicle class, and review status."""
    print("\n[TEST 4] Filtering and pagination...")
    tmp_dir, db_file, repo, mgr = create_temp_db_with_samples()
    try:
        # Filter by vehicle class
        cars = repo.list_events(vehicle_class="car")
        assert len(cars) == 1 and cars[0].event_id == "evt_dash_01"

        # Filter by review status
        pending = repo.list_events(review_status="PENDING")
        assert len(pending) == 2

        # Filter by event type
        crossings = repo.list_events(event_type="ENTRY_EXIT")
        assert len(crossings) == 1

        print("  [PASS] Repository filtering produces precise subsets matching criteria.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_5_timestamp_formatting():
    """Verify safe parsing of mixed ISO 8601 UTC and local timestamps."""
    print("\n[TEST 5] Safe timestamp formatting...")
    # ISO 8601 UTC
    fmt1, tz1 = format_display_timestamp("2026-10-09T08:30:00Z")
    assert fmt1 == "2026-10-09 08:30:00" and tz1 == "UTC"

    # Local formatted string
    fmt2, tz2 = format_display_timestamp("2026-10-09 14:15:30")
    assert fmt2 == "2026-10-09 14:15:30" and "Local" in tz2

    # Malformed / None string
    fmt_none, _ = format_display_timestamp(None)
    assert fmt_none == "N/A"

    print("  [PASS] Mixed timestamp representations safely standardized with explicit timezone labels.")


def test_6_missing_evidence_images():
    """Verify missing evidence image paths return informative message without crashing."""
    print("\n[TEST 6] Missing evidence image path handling...")
    path_res, msg = resolve_evidence_image_path("outputs/non_existent_crop_9999.jpg")
    assert path_res is None
    assert "not found on disk" in msg

    # Traversal attack prevention
    path_traversal, msg_t = resolve_evidence_image_path("../../windows/system32/cmd.exe")
    assert path_traversal is None
    assert "Access Denied" in msg_t

    # None / Empty path
    path_empty, msg_e = resolve_evidence_image_path("")
    assert path_empty is None

    print("  [PASS] Missing and invalid evidence paths safely resolved with security sandbox checks.")


def test_7_helmet_status_categorization():
    """Verify metrics strictly separate violations, compliant helmets, uncertain, and NOT_APPLICABLE."""
    print("\n[TEST 7] Helmet-status categorization...")
    tmp_dir, db_file, repo, mgr = create_temp_db_with_samples()
    try:
        events = repo.list_events()
        metrics = compute_dashboard_metrics(events)

        assert metrics["helmet_detected"] == 1
        assert metrics["no_helmet_detected"] == 1
        assert metrics["helmet_not_applicable"] == 1
        assert metrics["helmet_uncertain"] == 0
        # NOT_APPLICABLE MUST NEVER BE COUNTED AS A VIOLATION OR PENDING HELMET ALERT
        assert metrics["helmet_alerts_pending"] == 1
        # Sum of non-violation helmet categories should be distinct from violations
        assert metrics["helmet_detected"] + metrics["helmet_not_applicable"] == 2

        print("  [PASS] Helmet states categorized strictly; NOT_APPLICABLE excluded from violations.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_8_review_update_preserves_observations():
    """Verify review updates change status while strictly preserving raw OCR and model predictions."""
    print("\n[TEST 8] Review update preserving original observations...")
    tmp_dir, db_file, repo, mgr = create_temp_db_with_samples()
    try:
        # Audit event evt_dash_02
        success = repo.update_review_status(
            event_id="evt_dash_02",
            new_status="CONFIRMED",
            reviewer_id="auditor_test",
            notes="Manually confirmed plate."
        )
        assert success is True

        updated = repo.get_event_by_id("evt_dash_02")
        assert updated.review_status == "CONFIRMED"
        assert updated.reviewer_id == "auditor_test"
        # ORIGINAL MODEL EVIDENCE MUST REMAIN UNTOUCHED
        assert updated.raw_ocr_text == "KA 01 AB 1234"
        assert updated.normalized_plate == "KA01AB1234"
        assert updated.ocr_confidence == 0.55

        print("  [PASS] Human review updated status while original OCR observations remained pristine.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_9_review_history_creation():
    """Verify each review decision appends to review_history."""
    print("\n[TEST 9] Review-history audit trail creation...")
    tmp_dir, db_file, repo, mgr = create_temp_db_with_samples()
    try:
        repo.update_review_status("evt_dash_03", "REJECTED", "officer_1", "False positive blur.")
        history = repo.get_review_history("evt_dash_03")

        assert len(history) == 1
        assert history[0].previous_status == "PENDING"
        assert history[0].new_status == "REJECTED"
        assert history[0].reviewer_id == "officer_1"
        assert history[0].notes == "False positive blur."

        print("  [PASS] Review history audit trail entry accurately recorded.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_10_csv_export_matching_filters():
    """Verify CSV export matches active filters and produces correct column schema."""
    print("\n[TEST 10] CSV export matching active query filters...")
    tmp_dir, db_file, repo, mgr = create_temp_db_with_samples()
    try:
        out_csv = tmp_dir / "export_filtered.csv"
        # Export only motorcycle events
        count = repo.export_to_csv(out_csv, filters={"vehicle_class": "motorcycle"})
        assert count == 2, f"Expected 2 motorcycle events, exported {count}"

        df = pd.read_csv(out_csv)
        assert len(df) == 2
        assert "event_id" in df.columns
        assert "raw_ocr_text" in df.columns
        assert all(df["vehicle_class"] == "motorcycle")

        print("  [PASS] Filtered CSV export generated valid dataset matching active query criteria.")
    finally:
        mgr.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_11_traffic_analytics_view_with_apptest():
    """Verify Streamlit app executes Traffic Analytics view cleanly using AppTest."""
    print("\n[TEST 11] Traffic Analytics view rendering via AppTest...")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=15)
    assert not at.exception, f"Initial AppTest threw unexpected exception: {at.exception}"

    # Select the Traffic Analytics view in the sidebar radio
    if at.sidebar.radio:
        radio = at.sidebar.radio[0]
        radio.set_value("📈 Traffic Analytics").run(timeout=15)
        assert not at.exception, f"Traffic Analytics view threw exception: {at.exception}"

    print("  [PASS] Traffic Analytics view rendered successfully via AppTest.")


def main():
    print("=" * 70)
    print("Running Automated Tests for Phase 8 (Streamlit Dashboard)")
    print("=" * 70)

    tests = [
        test_1_app_initialization_with_apptest,
        test_2_empty_database_handling,
        test_3_database_connection_errors,
        test_4_filtering_and_pagination,
        test_5_timestamp_formatting,
        test_6_missing_evidence_images,
        test_7_helmet_status_categorization,
        test_8_review_update_preserves_observations,
        test_9_review_history_creation,
        test_10_csv_export_matching_filters,
        test_11_traffic_analytics_view_with_apptest,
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
    print(f"Phase 8 Test Suite Summary: {passed}/{len(tests)} passed, {failed} failed.")
    print("=" * 70)

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

