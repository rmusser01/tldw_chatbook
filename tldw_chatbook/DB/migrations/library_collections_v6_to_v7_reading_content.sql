CREATE TABLE reading_content_selections (
    authority_key TEXT NOT NULL REFERENCES reading_bookmark_bindings(authority_key),
    selection_key TEXT NOT NULL,
    PRIMARY KEY (authority_key, selection_key)
);

CREATE TABLE reading_content_records (
    authority_key TEXT NOT NULL REFERENCES reading_bookmark_bindings(authority_key),
    portable_id TEXT NOT NULL,
    local_key TEXT,
    head TEXT,
    acknowledged_json TEXT,
    native_json TEXT,
    pending_id TEXT,
    pending_json TEXT,
    pending_native_json TEXT,
    retired INTEGER NOT NULL DEFAULT 0 CHECK (retired IN (0,1)),
    PRIMARY KEY (authority_key, portable_id),
    UNIQUE (authority_key, local_key),
    CHECK ((pending_id IS NULL) = (pending_json IS NULL)),
    CHECK ((pending_id IS NULL) = (pending_native_json IS NULL))
);

CREATE TABLE reading_content_rows (
    authority_key TEXT NOT NULL,
    portable_id TEXT NOT NULL,
    highlight_id TEXT,
    search_id TEXT,
    link_id TEXT,
    media_capture_id TEXT,
    copy_capture_id TEXT,
    copy_file_id TEXT,
    PRIMARY KEY (authority_key, portable_id),
    FOREIGN KEY (authority_key, portable_id) REFERENCES reading_content_records(authority_key, portable_id) ON DELETE CASCADE,
    FOREIGN KEY (authority_key, highlight_id) REFERENCES collection_capture_highlights(authority_key, highlight_id) ON DELETE CASCADE,
    FOREIGN KEY (authority_key, search_id) REFERENCES collection_capture_saved_searches(authority_key, search_id) ON DELETE CASCADE,
    FOREIGN KEY (authority_key, link_id) REFERENCES collection_capture_note_links(authority_key, link_id) ON DELETE CASCADE,
    FOREIGN KEY (authority_key, media_capture_id) REFERENCES collection_capture_items(authority_key, capture_id) ON DELETE CASCADE,
    FOREIGN KEY (authority_key, copy_capture_id) REFERENCES collection_capture_items(authority_key, capture_id) ON DELETE CASCADE,
    CHECK ((highlight_id IS NOT NULL) + (search_id IS NOT NULL) + (link_id IS NOT NULL) + (media_capture_id IS NOT NULL) + (copy_capture_id IS NOT NULL) = 1)
);

CREATE TABLE reading_content_receipts (
    authority_key TEXT NOT NULL,
    portable_id TEXT NOT NULL,
    head TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    mutation_id TEXT,
    expected_head TEXT,
    PRIMARY KEY (authority_key, portable_id, head),
    FOREIGN KEY (authority_key, portable_id) REFERENCES reading_content_records(authority_key, portable_id)
);

CREATE TABLE reading_content_reviews (
    authority_key TEXT NOT NULL REFERENCES reading_bookmark_bindings(authority_key),
    portable_id TEXT NOT NULL,
    head TEXT NOT NULL,
    record_json TEXT NOT NULL,
    local_key TEXT,
    witness TEXT NOT NULL,
    reason TEXT NOT NULL,
    PRIMARY KEY (authority_key, portable_id)
);

CREATE TABLE reading_content_highlight_colors (
    authority_key TEXT NOT NULL,
    highlight_id TEXT NOT NULL,
    color TEXT NOT NULL,
    PRIMARY KEY (authority_key, highlight_id),
    FOREIGN KEY (authority_key, highlight_id) REFERENCES collection_capture_highlights(authority_key, highlight_id) ON DELETE CASCADE
);

CREATE TABLE reading_bookmark_reviews (
    authority_key TEXT NOT NULL REFERENCES reading_bookmark_bindings(authority_key),
    portable_id TEXT NOT NULL,
    local_id TEXT NOT NULL,
    head TEXT NOT NULL,
    witness TEXT NOT NULL,
    record_json TEXT NOT NULL,
    PRIMARY KEY (authority_key, portable_id)
);
