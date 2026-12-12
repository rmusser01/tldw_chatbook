CREATE TABLE research_studio_artifacts (
    id TEXT PRIMARY KEY NOT NULL,
    uid TEXT NOT NULL UNIQUE,
    workspace_id TEXT NOT NULL REFERENCES workspace_records(workspace_id) ON DELETE CASCADE,
    artifact_type TEXT,
    artifact_json TEXT,
    version INTEGER NOT NULL CHECK (version >= 1),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX idx_research_studio_workspace ON research_studio_artifacts(workspace_id, updated_at DESC, id)
WHERE artifact_json IS NOT NULL;

CREATE TABLE studio_sync_selections (
    selection_key TEXT PRIMARY KEY NOT NULL
);

CREATE TABLE studio_sync_state (
    uid TEXT PRIMARY KEY NOT NULL,
    native_id TEXT NOT NULL UNIQUE,
    workspace_uid TEXT NOT NULL,
    head TEXT,
    pending_id TEXT,
    pending_json TEXT,
    CHECK ((pending_id IS NULL) = (pending_json IS NULL))
);

CREATE TABLE studio_sync_receipts (
    uid TEXT NOT NULL,
    head TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    mutation_id TEXT,
    expected_head TEXT,
    PRIMARY KEY (uid, head)
);

CREATE TABLE studio_sync_reviews (
    uid TEXT PRIMARY KEY NOT NULL,
    head TEXT,
    record_json TEXT,
    local_witness TEXT,
    reason TEXT NOT NULL
);

INSERT INTO schema_version(version) VALUES (14);
