-- The Notes product owns both canonical associations and the receipt of each
-- accepted mutation. Existing local rows have no replica identity or lineage.
ALTER TABLE notes ADD COLUMN conversation_id TEXT;
ALTER TABLE notes ADD COLUMN message_id TEXT;

CREATE TABLE note_sync_replica_heads (
    server_profile_id TEXT NOT NULL,
    authenticated_principal_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    object_id TEXT NOT NULL,
    local_note_id TEXT NOT NULL UNIQUE,
    synced_local_version INTEGER NOT NULL CHECK (synced_local_version >= 0),
    object_revision INTEGER NOT NULL CHECK (object_revision > 0),
    object_hash TEXT NOT NULL,
    server_cursor INTEGER NOT NULL CHECK (server_cursor > 0),
    deleted INTEGER NOT NULL CHECK (deleted IN (0, 1)),
    PRIMARY KEY (server_profile_id, authenticated_principal_id, dataset_id, object_id)
);

-- Keep receipts across hard deletes. A missing formerly live product row
-- must stop a stale pull from recreating it.
CREATE TABLE note_sync_replica_receipts (
    server_profile_id TEXT NOT NULL,
    authenticated_principal_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    server_cursor INTEGER NOT NULL CHECK (server_cursor > 0),
    client_envelope_id TEXT NOT NULL,
    object_id TEXT NOT NULL,
    object_revision INTEGER NOT NULL CHECK (object_revision > 0),
    envelope_fingerprint TEXT NOT NULL,
    PRIMARY KEY (server_profile_id, authenticated_principal_id, dataset_id, server_cursor),
    UNIQUE (server_profile_id, authenticated_principal_id, dataset_id, client_envelope_id),
    UNIQUE (server_profile_id, authenticated_principal_id, dataset_id, object_id, object_revision)
);

-- Cascading evidence distinguishes the previously admitted product row from
-- an unrelated local import that reuses its ID and starts again at version 1.
CREATE TABLE note_sync_replica_rows (
    local_note_id TEXT PRIMARY KEY NOT NULL REFERENCES notes(id) ON DELETE CASCADE
);
