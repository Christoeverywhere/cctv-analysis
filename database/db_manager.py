"""
db_manager.py - SQLite Connection and Migration Manager for CampusSecurityAI
Phase 7: Manages SQLite database connection lifecycles, WAL mode, pragmas,
and schema migrations.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Generator, Optional, Union


DEFAULT_DB_PATH = Path("data/campus_security.db")
SCHEMA_SQL_PATH = Path(__file__).parent / "schema.sql"
CURRENT_SCHEMA_VERSION = 2


class DatabaseManager:
    """
    Manages local SQLite database connections, initialization, and migrations.
    Configures WAL mode for local concurrent access and enforces foreign keys.
    """

    def __init__(self, db_path: Optional[Union[str, Path]] = None):
        """
        Initialize the database manager.

        Args:
            db_path: Path to SQLite database file, or ':memory:'. Defaults to 'data/campus_security.db'.
        """
        if db_path is None:
            self.db_path = DEFAULT_DB_PATH
            self.is_memory = False
        elif str(db_path) == ":memory:":
            self.db_path = Path(":memory:")
            self.is_memory = True
        else:
            self.db_path = Path(db_path)
            self.is_memory = False

        if not self.is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._memory_conn: Optional[sqlite3.Connection] = None
        if self.is_memory:
            # Keep a persistent connection for in-memory database across calls
            self._memory_conn = self._create_raw_connection()

    def _create_raw_connection(self) -> sqlite3.Connection:
        """Create and configure a raw sqlite3 connection with standard pragmas."""
        target = ":memory:" if self.is_memory else str(self.db_path)
        conn = sqlite3.connect(
            target,
            timeout=10.0,
            check_same_thread=False
        )
        conn.row_factory = sqlite3.Row

        # Apply standard pragmas
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys = ON;")
        cursor.execute("PRAGMA busy_timeout = 5000;")

        if not self.is_memory:
            cursor.execute("PRAGMA journal_mode = WAL;")
            cursor.execute("PRAGMA synchronous = NORMAL;")

        cursor.close()
        return conn

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """
        Context manager providing a managed SQLite connection.
        Yields the connection and commits on success or rolls back on exception.
        """
        if self.is_memory and self._memory_conn is not None:
            conn = self._memory_conn
            try:
                yield conn
            except Exception:
                conn.rollback()
                raise
        else:
            conn = self._create_raw_connection()
            try:
                yield conn
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def initialize_schema(self) -> int:
        """
        Initialize database schema and apply pending migrations.

        Returns:
            Current schema version after initialization.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # Ensure schema_migrations table exists
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL,
                    description TEXT NOT NULL
                )
            """)
            conn.commit()

            cursor.execute("SELECT MAX(version) FROM schema_migrations")
            row = cursor.fetchone()
            current_version = row[0] if (row and row[0] is not None) else 0

            if current_version < 1:
                # Apply version 1 from schema.sql
                schema_sql = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
                cursor.executescript(schema_sql)

                utc_now = datetime.now(timezone.utc).isoformat()
                cursor.execute(
                    "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                    (1, utc_now, "Initial Phase 7 schema: security_events and review_history")
                )
                conn.commit()
                current_version = 1

            if current_version < 2:
                # Apply version 2 migration: add occupant compliance columns
                cursor.execute("PRAGMA table_info(security_events)")
                existing_cols = {col[1] for col in cursor.fetchall()}
                new_cols = [
                    ("occupant_count", "INTEGER"),
                    ("driver_status", "TEXT"),
                    ("driver_confidence", "REAL"),
                    ("pillion_status", "TEXT"),
                    ("pillion_confidence", "REAL"),
                    ("occupants_json", "TEXT"),
                ]
                for col_name, col_type in new_cols:
                    if col_name not in existing_cols:
                        cursor.execute(f"ALTER TABLE security_events ADD COLUMN {col_name} {col_type};")

                utc_now = datetime.now(timezone.utc).isoformat()
                cursor.execute(
                    "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                    (2, utc_now, "Phase 4 schema: Add occupant-level helmet compliance columns")
                )
                conn.commit()
                current_version = 2

            return current_version

    def get_current_version(self) -> int:
        """Returns the current applied schema version."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT MAX(version) FROM schema_migrations")
            row = cursor.fetchone()
            return row[0] if (row and row[0] is not None) else 0

    def close(self) -> None:
        """Close persistent resources if any."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None
