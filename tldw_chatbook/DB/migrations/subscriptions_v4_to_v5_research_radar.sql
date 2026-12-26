-- Academic API subscriptions own search settings, never credentials.
CREATE TABLE radar_profiles (
    source_id INTEGER PRIMARY KEY REFERENCES subscriptions(id) ON DELETE CASCADE,
    revision INTEGER NOT NULL DEFAULT 1 CHECK(revision > 0),
    settings TEXT NOT NULL
);
CREATE TABLE radar_progress (
    source_id INTEGER NOT NULL REFERENCES radar_profiles(source_id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    cursor TEXT NOT NULL,
    PRIMARY KEY(source_id, provider)
);
CREATE TABLE radar_works (
    id INTEGER PRIMARY KEY,
    doi TEXT UNIQUE
);
CREATE TABLE radar_aliases (
    provider TEXT NOT NULL,
    record_id TEXT NOT NULL,
    work_id INTEGER NOT NULL REFERENCES radar_works(id),
    PRIMARY KEY(provider, record_id)
);
CREATE TABLE radar_observations (
    source_id INTEGER NOT NULL REFERENCES radar_profiles(source_id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    record_id TEXT NOT NULL,
    version TEXT NOT NULL,
    doi TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT,
    item_id INTEGER REFERENCES subscription_items(id) ON DELETE SET NULL,
    observed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(provider, record_id) REFERENCES radar_aliases(provider, record_id),
    PRIMARY KEY(source_id, provider, record_id, version, doi)
);
CREATE TABLE radar_conflicts (
    source_id INTEGER NOT NULL REFERENCES radar_profiles(source_id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    record_id TEXT NOT NULL,
    version TEXT NOT NULL,
    doi TEXT NOT NULL,
    title TEXT NOT NULL,
    PRIMARY KEY(source_id, provider, record_id, version, doi)
);
DELETE FROM schema_version;
INSERT INTO schema_version(version) VALUES (5);
