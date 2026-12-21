-- ADR-419. Append a receipt for each accepted provider observation.
CREATE TABLE radar_evidence (
    source_id INTEGER NOT NULL REFERENCES radar_profiles(source_id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    record_id TEXT NOT NULL,
    version TEXT NOT NULL,
    run_id INTEGER NOT NULL,
    item_id INTEGER NOT NULL REFERENCES subscription_items(id) ON DELETE CASCADE,
    retrieved TEXT NOT NULL,
    doi TEXT,
    url TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    title TEXT NOT NULL,
    abstract TEXT NOT NULL,
    change_item INTEGER REFERENCES subscription_items(id) ON DELETE SET NULL,
    PRIMARY KEY(source_id, provider, record_id, version, run_id)
);
DELETE FROM schema_version;
INSERT INTO schema_version(version) VALUES (9);
