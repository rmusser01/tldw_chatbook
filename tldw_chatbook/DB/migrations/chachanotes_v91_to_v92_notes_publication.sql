-- A copied/restored source must be reviewed before it can send plaintext.
CREATE TABLE note_sync_publish_bindings (
    binding_id INTEGER PRIMARY KEY,
    server_profile_id TEXT NOT NULL,
    authenticated_principal_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    source_dev INTEGER NOT NULL,
    source_ino INTEGER NOT NULL,
    last_sequence INTEGER NOT NULL CHECK (last_sequence >= 0),
    UNIQUE (server_profile_id, authenticated_principal_id, dataset_id, device_id)
);

-- Keep the opaque identity after permanent deletion to fence reused IDs.
CREATE TABLE note_sync_publish_objects (
    local_note_id TEXT PRIMARY KEY NOT NULL,
    binding_id INTEGER NOT NULL REFERENCES note_sync_publish_bindings(binding_id),
    object_id TEXT NOT NULL,
    purged INTEGER NOT NULL DEFAULT 0 CHECK (purged IN (0, 1)),
    UNIQUE (binding_id, object_id)
);

-- Prepared requests survive a lost acknowledgement. Hard delete erases both
-- representations of the content, including on connections with foreign keys off.
CREATE TABLE note_sync_publish_intents (
    binding_id INTEGER NOT NULL REFERENCES note_sync_publish_bindings(binding_id),
    client_sequence INTEGER NOT NULL CHECK (client_sequence > 0),
    local_note_id TEXT NOT NULL REFERENCES note_sync_publish_objects(local_note_id),
    local_version INTEGER NOT NULL CHECK (local_version > 0),
    operation TEXT NOT NULL CHECK (operation IN ('create','edit','trash','restore')),
    payload_json TEXT NOT NULL,
    request_json TEXT,
    blocked_reason TEXT,
    PRIMARY KEY (binding_id, client_sequence),
    UNIQUE (local_note_id, local_version)
);
