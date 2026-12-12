CREATE TABLE reading_bookmark_bindings (
    authority_key TEXT PRIMARY KEY NOT NULL,
    binding TEXT NOT NULL
);

CREATE TABLE reading_bookmark_records (
    authority_key TEXT NOT NULL REFERENCES reading_bookmark_bindings(authority_key),
    local_id TEXT NOT NULL,
    portable_id TEXT NOT NULL,
    head TEXT,
    acknowledged_hash TEXT,
    pending_id TEXT,
    pending_json TEXT,
    PRIMARY KEY (authority_key, local_id),
    UNIQUE (authority_key, portable_id),
    CHECK ((pending_id IS NULL) = (pending_json IS NULL)),
    CHECK (head IS NOT NULL OR acknowledged_hash IS NULL)
);

CREATE TABLE reading_bookmark_rows (
    authority_key TEXT NOT NULL,
    local_id TEXT NOT NULL,
    PRIMARY KEY (authority_key, local_id),
    FOREIGN KEY (authority_key, local_id) REFERENCES
        reading_bookmark_records(authority_key, local_id) ON DELETE CASCADE,
    FOREIGN KEY (authority_key, local_id) REFERENCES
        collection_capture_items(authority_key, capture_id) ON DELETE CASCADE
);

CREATE TABLE reading_bookmark_receipts (
    authority_key TEXT NOT NULL,
    portable_id TEXT NOT NULL,
    head TEXT NOT NULL,
    payload_hash TEXT,
    mutation_id TEXT,
    expected_head TEXT,
    PRIMARY KEY (authority_key, portable_id, head),
    FOREIGN KEY (authority_key, portable_id) REFERENCES
        reading_bookmark_records(authority_key, portable_id)
);
