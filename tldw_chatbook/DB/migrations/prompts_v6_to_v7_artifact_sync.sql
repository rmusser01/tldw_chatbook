CREATE TABLE prompt_sync_home (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    binding TEXT NOT NULL
);

CREATE TABLE prompt_sync_selections (
    selection_key TEXT PRIMARY KEY NOT NULL
);

CREATE TABLE prompt_sync_sources (
    prompt_uuid TEXT PRIMARY KEY NOT NULL,
    source_id TEXT NOT NULL,
    native_id INTEGER NOT NULL,
    native_version INTEGER NOT NULL,
    record_json TEXT
);

CREATE TABLE prompt_sync_state (
    prompt_uuid TEXT PRIMARY KEY NOT NULL,
    native_id INTEGER NOT NULL,
    head TEXT,
    accepted_source_id TEXT,
    pending_id TEXT,
    pending_source_id TEXT,
    pending_json TEXT,
    CHECK((pending_id IS NULL) = (pending_json IS NULL)),
    CHECK((pending_id IS NULL) = (pending_source_id IS NULL))
);

CREATE TABLE prompt_sync_receipts (
    prompt_uuid TEXT NOT NULL,
    head TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    mutation_id TEXT,
    expected_head TEXT,
    PRIMARY KEY(prompt_uuid, head)
);

CREATE TABLE prompt_sync_reviews (
    prompt_uuid TEXT PRIMARY KEY NOT NULL,
    head TEXT,
    record_json TEXT,
    local_source_id TEXT,
    reason TEXT NOT NULL
);

UPDATE schema_version SET version = 7 WHERE version = 6;
