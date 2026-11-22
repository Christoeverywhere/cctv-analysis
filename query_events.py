"""
query_events.py - Command-Line Query and Audit Tool for CampusSecurityAI
Phase 7: Query events, filter records, manage human reviews, and export CSV audit logs.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Optional

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import DatabaseManager, EventRepository, ReviewStatus


def print_table(headers, rows):
    """Print formatted ASCII table."""
    if not rows:
        print("(No matching records found)")
        return
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(val)))

    header_line = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    sep_line = "-+-".join("-" * col_widths[i] for i in range(len(headers)))
    print(header_line)
    print(sep_line)
    for row in rows:
        print(" | ".join(str(val).ljust(col_widths[i]) for i, val in enumerate(row)))


def main():
    parser = argparse.ArgumentParser(description="CampusSecurityAI SQLite Event Query & Audit Tool")
    parser.add_argument("--db", default="data/campus_security.db", help="Path to SQLite database")
    parser.add_argument("--list", action="store_true", help="List recent events")
    parser.add_argument("--limit", type=int, default=25, help="Maximum records to display")
    parser.add_argument("--type", help="Filter by event type (ENTRY_EXIT, PLATE_RECOGNITION, HELMET_ASSESSMENT)")
    parser.add_argument("--camera", help="Filter by camera ID")
    parser.add_argument("--track", type=int, help="Filter by tracking ID")
    parser.add_argument("--plate", help="Search plate candidate text")
    parser.add_argument("--exact", action="store_true", help="Exact plate match (default is substring)")
    parser.add_argument("--start", help="Start timestamp ISO 8601")
    parser.add_argument("--end", help="End timestamp ISO 8601")
    parser.add_argument("--pending", action="store_true", help="List pending reviews")
    parser.add_argument("--helmet-alerts", action="store_true", help="List helmet violations (NO_HELMET_DETECTED)")
    parser.add_argument("--review-id", help="Event ID to update review status")
    parser.add_argument("--set-status", choices=["PENDING", "CONFIRMED", "REJECTED"], help="New review status")
    parser.add_argument("--notes", help="Reviewer notes")
    parser.add_argument("--reviewer", default="security_officer", help="Reviewer identifier")
    parser.add_argument("--history", help="Show review history for an event ID")
    parser.add_argument("--export", help="Path to export matching results to CSV")
    parser.add_argument("--json", action="store_true", help="Output results in JSON format")

    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists() and not args.review_id:
        print(f"[-] Database file not found at '{db_path.resolve()}'.")
        print("    Run a detection/counting pipeline with --db to populate data.")
        sys.exit(1)

    manager = DatabaseManager(db_path=args.db)
    repo = EventRepository(manager)

    # 1. Update review status
    if args.review_id and args.set_status:
        success = repo.update_review_status(
            event_id=args.review_id,
            new_status=args.set_status,
            reviewer_id=args.reviewer,
            notes=args.notes
        )
        if success:
            print(f"[+] Successfully updated event '{args.review_id}' to status '{args.set_status}'.")
        else:
            print(f"[-] Failed to update event: event '{args.review_id}' not found.")
        sys.exit(0 if success else 1)

    # 2. View review history
    if args.history:
        history = repo.get_review_history(args.history)
        if args.json:
            print(json.dumps([h.to_dict() for h in history], indent=2))
        else:
            print(f"\nReview History for Event: {args.history}")
            headers = ["Updated At", "Previous", "New Status", "Reviewer", "Notes"]
            rows = [
                [h.created_at, h.previous_status, h.new_status, h.reviewer_id, h.notes or ""]
                for h in history
            ]
            print_table(headers, rows)
        sys.exit(0)

    # 3. Build filter criteria
    filters = {}
    if args.type:
        filters["event_type"] = args.type
    if args.camera:
        filters["camera_id"] = args.camera
    if args.track is not None:
        filters["track_id"] = args.track
    if args.plate:
        filters["plate_query"] = args.plate
        filters["exact_plate"] = args.exact
    if args.start:
        filters["start_time"] = args.start
    if args.end:
        filters["end_time"] = args.end

    if args.pending:
        filters["needs_review_only"] = True
        filters["review_status"] = ReviewStatus.PENDING.value
    elif args.helmet_alerts:
        filters["helmet_status"] = "NO_HELMET_DETECTED"

    # 4. Handle CSV export
    if args.export:
        count = repo.export_to_csv(args.export, filters)
        print(f"[+] Successfully exported {count} records to '{args.export}'.")
        sys.exit(0)

    # 5. List events
    filters["limit"] = args.limit
    events = repo.list_events(**filters)

    if args.json:
        print(json.dumps([e.to_dict() for e in events], indent=2))
        sys.exit(0)

    print(f"\nFound {len(events)} matching event(s) in {args.db}:")
    headers = ["Event ID", "Timestamp", "Type", "Cam", "Track", "Vehicle", "Detail", "Conf", "Review"]
    rows = []
    for e in events:
        detail = ""
        conf_str = ""
        if e.event_type == "ENTRY_EXIT":
            detail = e.direction or ""
            conf_str = f"{e.plate_confidence:.2f}" if e.plate_confidence else ""
        elif e.event_type == "PLATE_RECOGNITION":
            detail = e.normalized_plate or (e.raw_ocr_text or "")
            conf_str = f"{e.ocr_confidence:.2f}" if e.ocr_confidence else ""
        elif e.event_type == "HELMET_ASSESSMENT":
            detail = e.helmet_status or ""
            conf_str = f"{e.helmet_confidence:.2f}" if e.helmet_confidence else ""

        rows.append([
            e.event_id,
            e.timestamp,
            e.event_type,
            e.camera_id,
            str(e.track_id) if e.track_id is not None else "",
            e.vehicle_class or "",
            detail,
            conf_str,
            e.review_status
        ])

    print_table(headers, rows)


if __name__ == "__main__":
    main()
