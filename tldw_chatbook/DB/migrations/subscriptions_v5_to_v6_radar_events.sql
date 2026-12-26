-- Relationships are evidence, never aliases. Retain the provider's event date.
CREATE TABLE radar_events (
    source_id INTEGER NOT NULL REFERENCES radar_profiles(source_id) ON DELETE CASCADE,
    origin TEXT NOT NULL,
    target TEXT NOT NULL,
    kind TEXT NOT NULL,
    provider TEXT NOT NULL,
    event_date TEXT,
    url TEXT NOT NULL,
    item_id INTEGER REFERENCES subscription_items(id) ON DELETE SET NULL,
    PRIMARY KEY(source_id, origin, target, kind)
);
CREATE TABLE radar_analysis_settings (
    source_id INTEGER PRIMARY KEY REFERENCES radar_profiles(source_id) ON DELETE CASCADE,
    endpoint TEXT NOT NULL,
    model TEXT NOT NULL,
    tokens INTEGER NOT NULL,
    usd REAL NOT NULL,
    enabled INTEGER NOT NULL
);
CREATE TABLE radar_jobs (
    job_key TEXT PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES radar_analysis_settings(source_id) ON DELETE CASCADE,
    item_id INTEGER NOT NULL REFERENCES subscription_items(id) ON DELETE CASCADE,
    endpoint TEXT NOT NULL,
    model TEXT NOT NULL,
    created REAL NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    available REAL NOT NULL,
    lease TEXT,
    completed REAL,
    result TEXT
);
CREATE TABLE radar_usage (
    source_id INTEGER NOT NULL REFERENCES radar_analysis_settings(source_id) ON DELETE CASCADE,
    day INTEGER NOT NULL,
    tokens INTEGER NOT NULL,
    usd REAL NOT NULL,
    PRIMARY KEY(source_id, day)
);
DELETE FROM schema_version;
INSERT INTO schema_version(version) VALUES (6);
