-- CampusSecurityAI - Phase 7 SQLite Schema Definition
-- Version: 1

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS security_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT UNIQUE NOT NULL,
    event_type TEXT NOT NULL,                -- 'ENTRY_EXIT', 'PLATE_RECOGNITION', 'HELMET_ASSESSMENT', etc.
    timestamp TEXT NOT NULL,                 -- ISO 8601 UTC timestamp of occurrence
    camera_id TEXT NOT NULL,                 -- Camera or input source ID
    processing_run_id TEXT NOT NULL,         -- Processing batch or session identifier
    track_id INTEGER,                        -- ByteTrack ID
    vehicle_class TEXT,                      -- Vehicle class label ('car', 'bus', 'motorcycle', 'truck')
    direction TEXT,                          -- 'ENTRY', 'EXIT', or NULL
    raw_ocr_text TEXT,                       -- Verbatim OCR reading
    normalized_plate TEXT,                   -- Cleaned plate string
    plate_confidence REAL,                   -- Plate detector confidence [0.0, 1.0]
    ocr_confidence REAL,                     -- OCR model confidence [0.0, 1.0]
    is_valid_format INTEGER,                 -- 1 if valid Indian registration format, 0 if not, NULL if N/A
    state_code TEXT,                         -- State abbreviation ('TN', 'CH', etc.)
    state_name TEXT,                         -- State full name ('Tamil Nadu', etc.)
    helmet_status TEXT,                      -- 'HELMET_DETECTED', 'NO_HELMET_DETECTED', 'UNCERTAIN', 'NOT_APPLICABLE'
    helmet_confidence REAL,                  -- Helmet model confidence
    occupant_count INTEGER,                  -- Number of visible motorcycle occupants
    driver_status TEXT,                      -- Driver helmet classification
    driver_confidence REAL,                  -- Driver classification confidence
    pillion_status TEXT,                     -- Pillion passenger helmet classification
    pillion_confidence REAL,                 -- Pillion classification confidence
    occupants_json TEXT,                     -- Detailed per-occupant JSON payload
    frame_index INTEGER,                     -- Video frame index
    video_time_sec REAL,                     -- Video timestamp in seconds
    bbox_json TEXT,                          -- JSON array [x1, y1, x2, y2]
    evidence_path TEXT,                      -- File path to crop or evidence snapshot
    needs_review INTEGER NOT NULL DEFAULT 0, -- 1 if human review required, 0 otherwise
    review_status TEXT NOT NULL DEFAULT 'PENDING', -- 'PENDING', 'CONFIRMED', 'REJECTED'
    reviewer_notes TEXT,                     -- Notes entered during manual review
    reviewed_at TEXT,                        -- ISO 8601 UTC timestamp of human review
    reviewer_id TEXT,                        -- User ID of reviewer
    created_at TEXT NOT NULL                 -- ISO 8601 UTC timestamp of row creation
);

CREATE TABLE IF NOT EXISTS review_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    previous_status TEXT NOT NULL,
    new_status TEXT NOT NULL,
    reviewer_id TEXT NOT NULL,
    notes TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (event_id) REFERENCES security_events(event_id) ON DELETE CASCADE
);

-- Performance and Audit Search Indexes
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON security_events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_event_type ON security_events(event_type);
CREATE INDEX IF NOT EXISTS idx_events_camera_id ON security_events(camera_id);
CREATE INDEX IF NOT EXISTS idx_events_track_id ON security_events(track_id);
CREATE INDEX IF NOT EXISTS idx_events_plate ON security_events(normalized_plate);
CREATE INDEX IF NOT EXISTS idx_events_review_status ON security_events(review_status);
CREATE INDEX IF NOT EXISTS idx_events_helmet_status ON security_events(helmet_status);
CREATE INDEX IF NOT EXISTS idx_events_run_id ON security_events(processing_run_id);
CREATE INDEX IF NOT EXISTS idx_review_history_event_id ON review_history(event_id);
