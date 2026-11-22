"""
repository.py - Data Access Repository for CampusSecurityAI SQLite Storage
Phase 7: Implements parameterized CRUD operations, deterministic deduplication,
human-review audit trails, and CSV exports.
"""

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple, Union

from .db_manager import DatabaseManager
from .models import EventType, ReviewHistoryRecord, ReviewStatus, SecurityEventRecord


class EventRepository:
    """
    Repository interface for reading and writing security events,
    recording reviewer audit trails, and exporting query results to CSV.
    """

    def __init__(self, db_manager: DatabaseManager):
        """
        Initialize the event repository with a DatabaseManager.

        Args:
            db_manager: Configured DatabaseManager instance.
        """
        self.db = db_manager
        # Ensure schema is initialized
        self.db.initialize_schema()

    @staticmethod
    def generate_event_id(
        processing_run_id: str,
        camera_id: str,
        event_type: str,
        track_id: Optional[int],
        frame_index: Optional[int],
        qualifier: Optional[str] = None
    ) -> str:
        """
        Generate a deterministic event identifier for deduplication across repeated runs.

        Args:
            processing_run_id: Batch / session run identifier.
            camera_id: Camera identifier.
            event_type: Category of security event.
            track_id: Tracking ID if available.
            frame_index: Frame index if available.
            qualifier: Additional string differentiator (e.g. plate text or crossing direction).

        Returns:
            Deterministic unique string (e.g. 'evt_a1b2c3d4e5f6...').
        """
        key_raw = f"{processing_run_id}|{camera_id}|{event_type}|{track_id}|{frame_index}|{qualifier or ''}"
        digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
        return f"evt_{digest}"

    def insert_event(
        self,
        record: SecurityEventRecord,
        on_conflict: str = "ignore"
    ) -> Tuple[bool, str]:
        """
        Insert a security event record into the database.

        Args:
            record: SecurityEventRecord to persist.
            on_conflict: 'ignore' (returns False on duplicate) or 'error' (raises IntegrityError).

        Returns:
            Tuple of (inserted: bool, event_id: str).
        """
        utc_now = datetime.now(timezone.utc).isoformat()
        created_at = record.created_at or utc_now
        bbox_json = json.dumps(record.bbox) if record.bbox is not None else None

        sql_ignore = """
            INSERT OR IGNORE INTO security_events (
                event_id, event_type, timestamp, camera_id, processing_run_id,
                track_id, vehicle_class, direction, raw_ocr_text, normalized_plate,
                plate_confidence, ocr_confidence, is_valid_format, state_code, state_name,
                helmet_status, helmet_confidence, occupant_count, driver_status, driver_confidence,
                pillion_status, pillion_confidence, occupants_json,
                frame_index, video_time_sec, bbox_json,
                evidence_path, needs_review, review_status, reviewer_notes, reviewed_at,
                reviewer_id, created_at
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?
            )
        """

        sql_strict = """
            INSERT INTO security_events (
                event_id, event_type, timestamp, camera_id, processing_run_id,
                track_id, vehicle_class, direction, raw_ocr_text, normalized_plate,
                plate_confidence, ocr_confidence, is_valid_format, state_code, state_name,
                helmet_status, helmet_confidence, occupant_count, driver_status, driver_confidence,
                pillion_status, pillion_confidence, occupants_json,
                frame_index, video_time_sec, bbox_json,
                evidence_path, needs_review, review_status, reviewer_notes, reviewed_at,
                reviewer_id, created_at
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?
            )
        """

        sql_to_use = sql_strict if on_conflict == "error" else sql_ignore
        params = (
            record.event_id,
            record.event_type,
            record.timestamp,
            record.camera_id,
            record.processing_run_id,
            record.track_id,
            record.vehicle_class,
            record.direction,
            record.raw_ocr_text,
            record.normalized_plate,
            record.plate_confidence,
            record.ocr_confidence,
            1 if record.is_valid_format is True else (0 if record.is_valid_format is False else None),
            record.state_code,
            record.state_name,
            record.helmet_status,
            record.helmet_confidence,
            record.occupant_count,
            record.driver_status,
            record.driver_confidence,
            record.pillion_status,
            record.pillion_confidence,
            record.occupants_json,
            record.frame_index,
            record.video_time_sec,
            bbox_json,
            record.evidence_path,
            1 if record.needs_review else 0,
            record.review_status,
            record.reviewer_notes,
            record.reviewed_at,
            record.reviewer_id,
            created_at,
        )

        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql_to_use, params)
            conn.commit()
            rows_affected = cursor.rowcount
            if rows_affected > 0:
                record.id = cursor.lastrowid
                record.created_at = created_at
                return True, record.event_id
            return False, record.event_id

    def update_review_status(
        self,
        event_id: str,
        new_status: Union[str, ReviewStatus],
        reviewer_id: str = "security_officer",
        notes: Optional[str] = None
    ) -> bool:
        """
        Update the review verification status of an event without altering original observations.
        Records an entry in the review_history table for auditing.

        Args:
            event_id: Event identifier to update.
            new_status: New ReviewStatus ('PENDING', 'CONFIRMED', 'REJECTED').
            reviewer_id: ID or username of reviewing officer.
            notes: Review justification or notes.

        Returns:
            True if status was updated, False if event was not found.
        """
        status_str = new_status.value if isinstance(new_status, ReviewStatus) else str(new_status)
        utc_now = datetime.now(timezone.utc).isoformat()

        with self.db.get_connection() as conn:
            cursor = conn.cursor()

            # Retrieve current status
            cursor.execute("SELECT review_status FROM security_events WHERE event_id = ?", (event_id,))
            row = cursor.fetchone()
            if not row:
                return False

            previous_status = row["review_status"]

            # Update event row
            cursor.execute("""
                UPDATE security_events
                SET review_status = ?,
                    reviewer_notes = ?,
                    reviewed_at = ?,
                    reviewer_id = ?
                WHERE event_id = ?
            """, (status_str, notes, utc_now, reviewer_id, event_id))

            # Record in audit trail
            cursor.execute("""
                INSERT INTO review_history (
                    event_id, previous_status, new_status, reviewer_id, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (event_id, previous_status, status_str, reviewer_id, notes, utc_now))

            conn.commit()
            return True

    def get_event_by_id(self, event_id: str) -> Optional[SecurityEventRecord]:
        """Fetch an individual event by its event_id."""
        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM security_events WHERE event_id = ?", (event_id,))
            row = cursor.fetchone()
            return SecurityEventRecord.from_row(row) if row else None

    def list_events(
        self,
        event_type: Optional[str] = None,
        camera_id: Optional[str] = None,
        track_id: Optional[int] = None,
        vehicle_class: Optional[str] = None,
        direction: Optional[str] = None,
        plate_query: Optional[str] = None,
        exact_plate: bool = False,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        review_status: Optional[str] = None,
        helmet_status: Optional[str] = None,
        processing_run_id: Optional[str] = None,
        needs_review_only: bool = False,
        limit: int = 100,
        offset: int = 0
    ) -> List[SecurityEventRecord]:
        """
        Query security events using safe parameterized SQL filters.

        Args:
            event_type: Filter by event type ('ENTRY_EXIT', etc.).
            camera_id: Filter by camera identifier.
            track_id: Filter by vehicle track ID.
            vehicle_class: Filter by vehicle category.
            direction: Filter by crossing direction ('ENTRY' or 'EXIT').
            plate_query: Search string for license plate.
            exact_plate: If True, matches exact plate. If False, performs substring matching.
            start_time: ISO 8601 or local lower bound timestamp (inclusive).
            end_time: ISO 8601 or local upper bound timestamp (inclusive).
            review_status: Filter by review status ('PENDING', 'CONFIRMED', 'REJECTED').
            helmet_status: Filter by helmet classification.
            processing_run_id: Filter by processing run ID.
            needs_review_only: If True, only events with needs_review=1.
            limit: Maximum records to return.
            offset: Query pagination offset.

        Returns:
            List of matching SecurityEventRecord instances.
        """
        conditions: List[str] = []
        params: List[Any] = []

        if event_type:
            conditions.append("event_type = ?")
            params.append(event_type)

        if camera_id:
            conditions.append("camera_id = ?")
            params.append(camera_id)

        if track_id is not None:
            conditions.append("track_id = ?")
            params.append(int(track_id))

        if vehicle_class:
            conditions.append("vehicle_class = ?")
            params.append(vehicle_class)

        if direction:
            conditions.append("direction = ?")
            params.append(direction)

        if plate_query:
            if exact_plate:
                conditions.append("normalized_plate = ?")
                params.append(plate_query.strip())
            else:
                conditions.append("normalized_plate LIKE ?")
                params.append(f"%{plate_query.strip()}%")

        if start_time:
            conditions.append("(datetime(timestamp) >= datetime(?) OR (datetime(?) IS NULL AND timestamp >= ?))")
            params.extend([start_time, start_time, start_time])

        if end_time:
            conditions.append("(datetime(timestamp) <= datetime(?) OR (datetime(?) IS NULL AND timestamp <= ?))")
            params.extend([end_time, end_time, end_time])

        if review_status:
            conditions.append("review_status = ?")
            params.append(review_status)

        if helmet_status:
            conditions.append("helmet_status = ?")
            params.append(helmet_status)

        if processing_run_id:
            conditions.append("processing_run_id = ?")
            params.append(processing_run_id)

        if needs_review_only:
            conditions.append("needs_review = 1")

        where_clause = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        query = f"""
            SELECT * FROM security_events
            {where_clause}
            ORDER BY timestamp DESC, id DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])

        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, tuple(params))
            rows = cursor.fetchall()
            return [SecurityEventRecord.from_row(r) for r in rows]

    def get_pending_reviews(self, limit: int = 100) -> List[SecurityEventRecord]:
        """Fetch events that require human review and are currently in PENDING status."""
        return self.list_events(needs_review_only=True, review_status=ReviewStatus.PENDING.value, limit=limit)

    def get_helmet_alerts(self, limit: int = 100) -> List[SecurityEventRecord]:
        """Fetch helmet violation events (NO_HELMET_DETECTED) or safety alerts."""
        return self.list_events(helmet_status="NO_HELMET_DETECTED", limit=limit)

    def get_review_history(self, event_id: str) -> List[ReviewHistoryRecord]:
        """Retrieve complete review history trail for an event."""
        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM review_history
                WHERE event_id = ?
                ORDER BY created_at ASC, id ASC
            """, (event_id,))
            rows = cursor.fetchall()
            history = []
            for r in rows:
                history.append(ReviewHistoryRecord(
                    id=r["id"],
                    event_id=r["event_id"],
                    previous_status=r["previous_status"],
                    new_status=r["new_status"],
                    reviewer_id=r["reviewer_id"],
                    notes=r["notes"],
                    created_at=r["created_at"]
                ))
            return history

    def export_to_csv(
        self,
        output_path: Union[str, Path],
        filters: Optional[Dict[str, Any]] = None
    ) -> int:
        """
        Export queried events to a CSV file.

        Args:
            output_path: Destination path for CSV output.
            filters: Optional dictionary of list_events filter kwargs.

        Returns:
            Total count of rows exported.
        """
        filter_kwargs = filters or {}
        # Ensure unlimited export or reasonable high limit for export
        if "limit" not in filter_kwargs:
            filter_kwargs["limit"] = 100000

        events = self.list_events(**filter_kwargs)
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "id",
            "event_id",
            "event_type",
            "timestamp",
            "camera_id",
            "processing_run_id",
            "track_id",
            "vehicle_class",
            "direction",
            "raw_ocr_text",
            "normalized_plate",
            "plate_confidence",
            "ocr_confidence",
            "is_valid_format",
            "state_code",
            "state_name",
            "helmet_status",
            "helmet_confidence",
            "occupant_count",
            "driver_status",
            "driver_confidence",
            "pillion_status",
            "pillion_confidence",
            "occupants_json",
            "frame_index",
            "video_time_sec",
            "bbox",
            "evidence_path",
            "needs_review",
            "review_status",
            "reviewer_notes",
            "reviewed_at",
            "reviewer_id",
            "created_at"
        ]

        with open(out_file, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for evt in events:
                row = evt.to_dict()
                # Format bbox as string for CSV
                if row["bbox"] is not None:
                    row["bbox"] = json.dumps(row["bbox"])
                writer.writerow(row)

        return len(events)

    # ------------------------------------------------------------------
    # Analytics aggregate queries (parameterized SQL, no full-table load)
    # ------------------------------------------------------------------

    def _build_analytics_where(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        camera_id: Optional[str] = None,
        vehicle_class: Optional[str] = None,
        direction: Optional[str] = None,
        event_type: Optional[str] = None,
        processing_run_id: Optional[str] = None,
    ) -> Tuple[str, List[Any]]:
        """Build a reusable WHERE clause and parameter list for analytics queries."""
        conditions: List[str] = []
        params: List[Any] = []
        if event_type:
            conditions.append("event_type = ?")
            params.append(event_type)
        if processing_run_id:
            conditions.append("processing_run_id = ?")
            params.append(processing_run_id)
        if start_time:
            conditions.append("(datetime(timestamp) >= datetime(?) OR (datetime(?) IS NULL AND timestamp >= ?))")
            params.extend([start_time, start_time, start_time])
        if end_time:
            conditions.append("(datetime(timestamp) <= datetime(?) OR (datetime(?) IS NULL AND timestamp <= ?))")
            params.extend([end_time, end_time, end_time])
        if camera_id:
            conditions.append("camera_id = ?")
            params.append(camera_id)
        if vehicle_class:
            conditions.append("vehicle_class = ?")
            params.append(vehicle_class)
        if direction:
            conditions.append("direction = ?")
            params.append(direction)
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        return where, params

    def get_crossing_counts(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        camera_id: Optional[str] = None,
        vehicle_class: Optional[str] = None,
        direction: Optional[str] = None,
        processing_run_id: Optional[str] = None,
    ) -> Dict[str, int]:
        """
        Count ENTRY_EXIT crossing events using aggregate SQL.

        Returns dict with keys: total, entry, exit, motorcycle.
        """
        where, params = self._build_analytics_where(
            start_time=start_time, end_time=end_time,
            camera_id=camera_id, vehicle_class=vehicle_class,
            direction=direction, event_type=EventType.ENTRY_EXIT.value,
            processing_run_id=processing_run_id,
        )
        sql = f"""
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN direction = 'ENTRY' THEN 1 ELSE 0 END) AS entry_count,
                SUM(CASE WHEN direction = 'EXIT' THEN 1 ELSE 0 END) AS exit_count,
                SUM(CASE WHEN vehicle_class = 'motorcycle' THEN 1 ELSE 0 END) AS motorcycle_count
            FROM security_events
            {where}
        """
        with self.db.get_connection() as conn:
            row = conn.cursor().execute(sql, tuple(params)).fetchone()
            return {
                "total": row["total"] or 0,
                "entry": row["entry_count"] or 0,
                "exit": row["exit_count"] or 0,
                "motorcycle": row["motorcycle_count"] or 0,
            }

    def get_helmet_counts(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        camera_id: Optional[str] = None,
        vehicle_class: Optional[str] = None,
        processing_run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Count HELMET_ASSESSMENT events by status using aggregate SQL.
        Deduplicates repeated helmet assessments by composite track identity (camera, run, track_id).

        Returns dict with keys:
            helmet_detected, no_helmet_detected, uncertain, not_applicable,
            unique_motorcycles, total_tracks, helmet_pct (float or None).
        """
        where, params = self._build_analytics_where(
            start_time=start_time, end_time=end_time,
            camera_id=camera_id, vehicle_class=vehicle_class,
            event_type=EventType.HELMET_ASSESSMENT.value,
            processing_run_id=processing_run_id,
        )
        sql = f"""
            WITH deduplicated_tracks AS (
                SELECT
                    camera_id,
                    processing_run_id,
                    COALESCE(CAST(track_id AS TEXT), event_id) AS track_key,
                    MAX(CASE WHEN vehicle_class = 'motorcycle' THEN 1 ELSE 0 END) AS is_motorcycle,
                    CASE
                        WHEN MAX(CASE WHEN helmet_status = 'NO_HELMET_DETECTED' THEN 1 ELSE 0 END) = 1 THEN 'NO_HELMET_DETECTED'
                        WHEN MAX(CASE WHEN helmet_status = 'HELMET_DETECTED' THEN 1 ELSE 0 END) = 1 THEN 'HELMET_DETECTED'
                        WHEN MAX(CASE WHEN helmet_status = 'UNCERTAIN' THEN 1 ELSE 0 END) = 1 THEN 'UNCERTAIN'
                        ELSE 'NOT_APPLICABLE'
                    END AS track_helmet_status
                FROM security_events
                {where}
                GROUP BY camera_id, processing_run_id, COALESCE(CAST(track_id AS TEXT), event_id)
            )
            SELECT
                COUNT(*) AS total_tracks,
                SUM(CASE WHEN is_motorcycle = 1 THEN 1 ELSE 0 END) AS unique_motorcycles,
                SUM(CASE WHEN track_helmet_status = 'HELMET_DETECTED' THEN 1 ELSE 0 END) AS hd,
                SUM(CASE WHEN track_helmet_status = 'NO_HELMET_DETECTED' THEN 1 ELSE 0 END) AS nhd,
                SUM(CASE WHEN track_helmet_status = 'UNCERTAIN' THEN 1 ELSE 0 END) AS unc,
                SUM(CASE WHEN track_helmet_status = 'NOT_APPLICABLE' THEN 1 ELSE 0 END) AS na
            FROM deduplicated_tracks
        """
        with self.db.get_connection() as conn:
            row = conn.cursor().execute(sql, tuple(params)).fetchone()
            hd = row["hd"] or 0
            nhd = row["nhd"] or 0
            unc = row["unc"] or 0
            na = row["na"] or 0
            mc_assessed = row["unique_motorcycles"] or 0
            denom = hd + nhd
            pct = (hd / denom * 100) if denom > 0 else None
            return {
                "helmet_detected": hd,
                "no_helmet_detected": nhd,
                "uncertain": unc,
                "not_applicable": na,
                "unique_motorcycles": mc_assessed,
                "total_tracks": row["total_tracks"] or 0,
                "helmet_pct": round(pct, 1) if pct is not None else None,
            }

    def get_crossings_time_series(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        camera_id: Optional[str] = None,
        vehicle_class: Optional[str] = None,
        direction: Optional[str] = None,
        group_by: str = "hour",
        processing_run_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Time-series of ENTRY_EXIT crossings grouped by hour or day.

        Returns list of dicts with keys: period, total, entry, exit.
        """
        if group_by == "day":
            period_expr = "strftime('%Y-%m-%d', replace(timestamp, 'T', ' '))"
        else:
            period_expr = "strftime('%Y-%m-%d %H:00', replace(timestamp, 'T', ' '))"

        where, params = self._build_analytics_where(
            start_time=start_time, end_time=end_time,
            camera_id=camera_id, vehicle_class=vehicle_class,
            direction=direction,
            event_type=EventType.ENTRY_EXIT.value,
            processing_run_id=processing_run_id,
        )
        sql = f"""
            SELECT
                {period_expr} AS period,
                COUNT(*) AS total,
                SUM(CASE WHEN direction = 'ENTRY' THEN 1 ELSE 0 END) AS entry_count,
                SUM(CASE WHEN direction = 'EXIT' THEN 1 ELSE 0 END) AS exit_count
            FROM security_events
            {where}
            GROUP BY period
            ORDER BY period ASC
        """
        with self.db.get_connection() as conn:
            rows = conn.cursor().execute(sql, tuple(params)).fetchall()
            return [
                {"period": r["period"], "total": r["total"],
                 "entry": r["entry_count"] or 0, "exit": r["exit_count"] or 0}
                for r in rows
            ]

    def get_helmet_time_series(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        camera_id: Optional[str] = None,
        vehicle_class: Optional[str] = None,
        group_by: str = "hour",
        processing_run_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Time-series of HELMET_ASSESSMENT events grouped by hour or day.

        Returns list of dicts with keys: period, helmet_detected, no_helmet_detected,
        uncertain, helmet_pct.
        """
        if group_by == "day":
            period_expr = "strftime('%Y-%m-%d', replace(timestamp, 'T', ' '))"
        else:
            period_expr = "strftime('%Y-%m-%d %H:00', replace(timestamp, 'T', ' '))"

        where, params = self._build_analytics_where(
            start_time=start_time, end_time=end_time,
            camera_id=camera_id, vehicle_class=vehicle_class,
            event_type=EventType.HELMET_ASSESSMENT.value,
            processing_run_id=processing_run_id,
        )
        sql = f"""
            SELECT
                {period_expr} AS period,
                SUM(CASE WHEN helmet_status = 'HELMET_DETECTED' THEN 1 ELSE 0 END) AS hd,
                SUM(CASE WHEN helmet_status = 'NO_HELMET_DETECTED' THEN 1 ELSE 0 END) AS nhd,
                SUM(CASE WHEN helmet_status = 'UNCERTAIN' THEN 1 ELSE 0 END) AS unc
            FROM security_events
            {where}
            GROUP BY period
            ORDER BY period ASC
        """
        with self.db.get_connection() as conn:
            rows = conn.cursor().execute(sql, tuple(params)).fetchall()
            result = []
            for r in rows:
                hd = r["hd"] or 0
                nhd = r["nhd"] or 0
                denom = hd + nhd
                pct = round(hd / denom * 100, 1) if denom > 0 else None
                result.append({
                    "period": r["period"],
                    "helmet_detected": hd,
                    "no_helmet_detected": nhd,
                    "uncertain": r["unc"] or 0,
                    "helmet_pct": pct,
                })
            return result

    def get_vehicle_type_distribution(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        camera_id: Optional[str] = None,
        event_type: Optional[str] = None,
        processing_run_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Count events by vehicle_class.

        Returns list of dicts with keys: vehicle_class, count.
        """
        where, params = self._build_analytics_where(
            start_time=start_time, end_time=end_time,
            camera_id=camera_id, event_type=event_type,
            processing_run_id=processing_run_id,
        )
        extra_cond = "vehicle_class IS NOT NULL"
        if where:
            sql = f"""
                SELECT vehicle_class, COUNT(*) AS cnt
                FROM security_events
                {where} AND {extra_cond}
                GROUP BY vehicle_class
                ORDER BY cnt DESC
            """
        else:
            sql = f"""
                SELECT vehicle_class, COUNT(*) AS cnt
                FROM security_events
                WHERE {extra_cond}
                GROUP BY vehicle_class
                ORDER BY cnt DESC
            """
        with self.db.get_connection() as conn:
            rows = conn.cursor().execute(sql, tuple(params)).fetchall()
            return [{"vehicle_class": r["vehicle_class"], "count": r["cnt"]} for r in rows]

    def get_distinct_cameras(self) -> List[str]:
        """Return list of distinct camera IDs in the database."""
        with self.db.get_connection() as conn:
            rows = conn.cursor().execute(
                "SELECT DISTINCT camera_id FROM security_events ORDER BY camera_id"
            ).fetchall()
            return [r["camera_id"] for r in rows]

    def get_distinct_vehicle_classes(self) -> List[str]:
        """Return list of distinct vehicle classes in the database."""
        with self.db.get_connection() as conn:
            rows = conn.cursor().execute(
                "SELECT DISTINCT vehicle_class FROM security_events WHERE vehicle_class IS NOT NULL ORDER BY vehicle_class"
            ).fetchall()
            return [r["vehicle_class"] for r in rows]

    def get_earliest_timestamp(self) -> Optional[str]:
        """Return the earliest timestamp recorded in the database."""
        with self.db.get_connection() as conn:
            row = conn.cursor().execute("SELECT MIN(timestamp) AS min_ts FROM security_events").fetchone()
            return row["min_ts"] if row and row["min_ts"] else None

    @staticmethod
    def verify_evidence_path(evidence_path: Optional[str]) -> bool:
        """
        Check if an evidence crop file exists on disk without crashing or modifying files.

        Args:
            evidence_path: Relative or absolute path to evidence image.

        Returns:
            True if file exists and has non-zero size, False otherwise.
        """
        if not evidence_path or evidence_path == "N/A":
            return False
        p = Path(evidence_path)
        return p.is_file() and p.stat().st_size > 0
