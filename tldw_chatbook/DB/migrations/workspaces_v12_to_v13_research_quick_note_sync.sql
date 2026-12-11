CREATE TABLE quick_note_sync_selections (
    selection_key TEXT PRIMARY KEY NOT NULL
);
CREATE TABLE quick_note_sync_state (
    uid TEXT PRIMARY KEY NOT NULL,
    head TEXT,
    pending_id TEXT,
    pending_json TEXT,
    CHECK ((pending_id IS NULL) = (pending_json IS NULL))
);
CREATE TABLE quick_note_sync_receipts (
    uid TEXT NOT NULL,
    head TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    mutation_id TEXT,
    expected_head TEXT,
    PRIMARY KEY (uid, head)
);
CREATE TABLE quick_note_sync_reviews (
    uid TEXT PRIMARY KEY NOT NULL,
    head TEXT,
    record_json TEXT,
    local_witness TEXT,
    reason TEXT NOT NULL
);
CREATE TABLE quick_note_sync_installs (
    uid TEXT PRIMARY KEY NOT NULL,
    head TEXT NOT NULL,
    record_json TEXT NOT NULL,
    membership_hash TEXT NOT NULL,
    metadata_hash TEXT NOT NULL
);
INSERT INTO schema_version(version) VALUES (13);
