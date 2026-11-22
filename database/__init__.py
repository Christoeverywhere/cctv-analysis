"""
database package for CampusSecurityAI
Phase 7: SQLite event storage, audit trails, and repository queries.
"""

from .db_manager import DatabaseManager, DEFAULT_DB_PATH, CURRENT_SCHEMA_VERSION
from .models import EventType, ReviewStatus, SecurityEventRecord, ReviewHistoryRecord
from .repository import EventRepository

__all__ = [
    "DatabaseManager",
    "DEFAULT_DB_PATH",
    "CURRENT_SCHEMA_VERSION",
    "EventType",
    "ReviewStatus",
    "SecurityEventRecord",
    "ReviewHistoryRecord",
    "EventRepository",
]
