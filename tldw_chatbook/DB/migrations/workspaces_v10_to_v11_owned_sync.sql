CREATE TABLE workspace_sync_home (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    binding TEXT NOT NULL
);

CREATE TABLE workspace_sync_selections (
    selection_key TEXT PRIMARY KEY NOT NULL
);

CREATE TABLE workspace_sync_ids (
    native_id TEXT PRIMARY KEY NOT NULL REFERENCES workspace_records(workspace_id) ON DELETE CASCADE,
    uid TEXT NOT NULL UNIQUE,
    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1)
);

CREATE TRIGGER workspace_sync_metadata_changed
AFTER UPDATE OF name, description, archived, authority ON workspace_records
WHEN OLD.name IS NOT NEW.name OR OLD.description IS NOT NEW.description
    OR OLD.archived IS NOT NEW.archived OR OLD.authority IS NOT NEW.authority
BEGIN
    UPDATE workspace_sync_ids SET revision = revision + 1 WHERE native_id = NEW.workspace_id;
END;

CREATE TABLE workspace_sync_state (
    uid TEXT PRIMARY KEY NOT NULL,
    native_id TEXT NOT NULL,
    head TEXT,
    pending_id TEXT,
    pending_json TEXT,
    CHECK ((pending_id IS NULL) = (pending_json IS NULL))
);

CREATE TABLE workspace_sync_receipts (
    uid TEXT NOT NULL,
    head TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    mutation_id TEXT,
    expected_head TEXT,
    PRIMARY KEY (uid, head)
);

CREATE TABLE workspace_sync_reviews (
    uid TEXT PRIMARY KEY NOT NULL,
    head TEXT,
    record_json TEXT,
    local_witness TEXT,
    reason TEXT NOT NULL
);

INSERT INTO schema_version (version) VALUES (11);
