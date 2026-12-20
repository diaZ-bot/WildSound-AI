-- WildSound AI SQLite Schema
-- ASIP Problem B11: Identifying Species by Sound

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS species (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    common_name TEXT NOT NULL UNIQUE,
    scientific_name TEXT NOT NULL,
    taxonomic_group TEXT NOT NULL DEFAULT 'Bird',
    conservation_status TEXT NOT NULL DEFAULT 'Least Concern',
    description TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS reviewers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL DEFAULT 'Bioacoustics Researcher',
    institution TEXT DEFAULT 'WildSound Monitoring Lab',
    email TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS recordings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_code TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    file_format TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    duration_seconds REAL NOT NULL DEFAULT 0.0,
    sample_rate INTEGER NOT NULL DEFAULT 22050,
    channels INTEGER NOT NULL DEFAULT 1,
    location TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    recorded_date TEXT NOT NULL,
    habitat TEXT DEFAULT '',
    device_info TEXT DEFAULT '',
    notes TEXT DEFAULT '',
    validation_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (validation_status IN ('pending', 'approved', 'corrected', 'uncertain', 'rejected', 'expert_review')),
    validated_species_id INTEGER REFERENCES species(id) ON DELETE SET NULL,
    ground_truth_species_id INTEGER REFERENCES species(id) ON DELETE SET NULL,
    is_demo INTEGER NOT NULL DEFAULT 0,
    uploaded_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    species_id INTEGER NOT NULL REFERENCES species(id) ON DELETE CASCADE,
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    rank INTEGER NOT NULL DEFAULT 1,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    is_demo_prediction INTEGER NOT NULL DEFAULT 1,
    start_time_sec REAL DEFAULT 0.0,
    end_time_sec REAL DEFAULT 0.0,
    rationale TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    reviewer_id INTEGER REFERENCES reviewers(id) ON DELETE SET NULL,
    reviewer_name TEXT NOT NULL,
    original_prediction_id INTEGER REFERENCES predictions(id) ON DELETE SET NULL,
    original_species_id INTEGER REFERENCES species(id) ON DELETE SET NULL,
    corrected_species_id INTEGER REFERENCES species(id) ON DELETE SET NULL,
    action TEXT NOT NULL
        CHECK (action IN ('approve', 'correct', 'uncertain', 'reject', 'expert_review')),
    validation_status TEXT NOT NULL
        CHECK (validation_status IN ('pending', 'approved', 'corrected', 'uncertain', 'rejected', 'expert_review')),
    notes TEXT DEFAULT '',
    reviewed_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_recordings_status ON recordings(validation_status);
CREATE INDEX IF NOT EXISTS idx_recordings_date ON recordings(recorded_date);
CREATE INDEX IF NOT EXISTS idx_predictions_recording ON predictions(recording_id, rank);
CREATE INDEX IF NOT EXISTS idx_reviews_recording ON reviews(recording_id, reviewed_at);

CREATE TABLE IF NOT EXISTS source_metadata (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id INTEGER NOT NULL UNIQUE REFERENCES recordings(id) ON DELETE CASCADE,
    source_provider TEXT NOT NULL DEFAULT 'xeno-canto',
    source_recording_id TEXT NOT NULL UNIQUE,
    scientific_name TEXT,
    common_name TEXT,
    genus TEXT,
    species_epithet TEXT,
    subspecies TEXT,
    recordist TEXT,
    country TEXT,
    location TEXT,
    latitude REAL,
    longitude REAL,
    altitude TEXT,
    recorded_date TEXT,
    recorded_time TEXT,
    recording_type TEXT,
    sex TEXT,
    life_stage TEXT,
    recording_method TEXT,
    equipment TEXT,
    microphone TEXT,
    sample_rate_hz INTEGER,
    duration_text TEXT,
    quality TEXT,
    page_url TEXT,
    download_url TEXT,
    licence_url TEXT,
    original_filename TEXT,
    remarks TEXT,
    raw_metadata_json TEXT,
    imported_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS bulk_import_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL CHECK (mode IN ('dry_run', 'import')),
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed', 'stopped')),
    audio_dir TEXT NOT NULL,
    metadata_csv TEXT NOT NULL,
    limit_count INTEGER,
    backup_path TEXT DEFAULT '',
    total_audio_files INTEGER NOT NULL DEFAULT 0,
    metadata_records_found INTEGER NOT NULL DEFAULT 0,
    matched_count INTEGER NOT NULL DEFAULT 0,
    imported_count INTEGER NOT NULL DEFAULT 0,
    birdnet_completed_count INTEGER NOT NULL DEFAULT 0,
    failed_count INTEGER NOT NULL DEFAULT 0,
    skipped_duplicates_count INTEGER NOT NULL DEFAULT 0,
    missing_metadata_count INTEGER NOT NULL DEFAULT 0,
    invalid_files_count INTEGER NOT NULL DEFAULT 0,
    current_index INTEGER NOT NULL DEFAULT 0,
    current_filename TEXT DEFAULT '',
    report_json TEXT DEFAULT '{}',
    error_message TEXT DEFAULT '',
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS bulk_import_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES bulk_import_runs(id) ON DELETE CASCADE,
    xc_id TEXT,
    file_path TEXT NOT NULL,
    filename TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'imported', 'birdnet_failed', 'failed', 'skipped_duplicate', 'missing_metadata', 'invalid_audio', 'dry_run_ready')),
    recording_id INTEGER REFERENCES recordings(id) ON DELETE SET NULL,
    birdnet_completed INTEGER NOT NULL DEFAULT 0,
    error_reason TEXT DEFAULT '',
    processed_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_source_metadata_xc_id ON source_metadata(source_recording_id);
CREATE INDEX IF NOT EXISTS idx_bulk_items_run ON bulk_import_items(run_id, status);
