-- A home binding survives device replacement and pins the original ledger authority.
CREATE TABLE note_sync_purge_scopes (
    scope_id INTEGER PRIMARY KEY,
    server_profile_id TEXT NOT NULL,
    authenticated_principal_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    authority_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    dataset_generation TEXT NOT NULL,
    verified_dev INTEGER NOT NULL,
    verified_ino INTEGER NOT NULL,
    verified_generation TEXT NOT NULL,
    verified_device_id TEXT NOT NULL,
    rebind_from INTEGER REFERENCES note_sync_publish_bindings(binding_id),
    watermark INTEGER NOT NULL DEFAULT 0 CHECK (watermark >= 0),
    UNIQUE (server_profile_id, authenticated_principal_id, dataset_id)
);

-- A pending decision contains identifiers only. Full plans and reusable consent are retired on acceptance.
CREATE TABLE note_sync_purge_decisions (
    binding_id INTEGER NOT NULL REFERENCES note_sync_publish_bindings(binding_id),
    scope_id INTEGER NOT NULL REFERENCES note_sync_purge_scopes(scope_id),
    idempotency_key TEXT NOT NULL,
    plan_id TEXT NOT NULL,
    consent_id TEXT NOT NULL,
    needs_review INTEGER NOT NULL DEFAULT 0 CHECK (needs_review IN (0, 1)),
    PRIMARY KEY (scope_id, idempotency_key)
);

CREATE TABLE note_sync_purge_pending_items (
    scope_id INTEGER NOT NULL,
    idempotency_key TEXT NOT NULL,
    object_id TEXT NOT NULL,
    incarnation_id TEXT NOT NULL,
    server_cursor INTEGER NOT NULL CHECK (server_cursor > 0),
    object_revision INTEGER NOT NULL CHECK (object_revision > 0),
    object_hash TEXT NOT NULL,
    PRIMARY KEY (scope_id, object_id),
    FOREIGN KEY (scope_id, idempotency_key) REFERENCES note_sync_purge_decisions(scope_id, idempotency_key) ON DELETE CASCADE
);

CREATE TABLE note_sync_purges (
    scope_id INTEGER NOT NULL REFERENCES note_sync_purge_scopes(scope_id),
    purge_id TEXT NOT NULL,
    barrier_sequence INTEGER NOT NULL CHECK (barrier_sequence > 0),
    PRIMARY KEY (scope_id, purge_id),
    UNIQUE (scope_id, barrier_sequence)
);

-- Preserve the original wire identity even on a replica where the product row never arrived.
CREATE TABLE note_sync_purge_items (
    scope_id INTEGER NOT NULL,
    purge_id TEXT NOT NULL,
    object_id TEXT NOT NULL,
    incarnation_id TEXT NOT NULL,
    local_note_id TEXT,
    PRIMARY KEY (scope_id, object_id),
    FOREIGN KEY (scope_id, purge_id) REFERENCES note_sync_purges(scope_id, purge_id)
);

CREATE INDEX idx_note_sync_purge_batch ON note_sync_purge_items(scope_id, purge_id, object_id);

CREATE TABLE note_sync_purge_acks (
    scope_id INTEGER NOT NULL,
    purge_id TEXT NOT NULL,
    binding_id INTEGER NOT NULL REFERENCES note_sync_publish_bindings(binding_id),
    PRIMARY KEY (scope_id, purge_id, binding_id),
    FOREIGN KEY (scope_id, purge_id) REFERENCES note_sync_purges(scope_id, purge_id)
);

CREATE INDEX idx_note_sync_purge_local_id ON note_sync_purge_items(local_note_id);

CREATE TRIGGER note_sync_purge_guard_insert BEFORE INSERT ON notes
WHEN EXISTS(SELECT 1 FROM note_sync_purge_items WHERE local_note_id = NEW.id)
BEGIN
    SELECT RAISE(ABORT, 'Note identity was permanently deleted');
END;

CREATE TRIGGER note_sync_purge_guard_rename BEFORE UPDATE OF id ON notes
WHEN EXISTS(SELECT 1 FROM note_sync_purge_items WHERE local_note_id = NEW.id)
BEGIN
    SELECT RAISE(ABORT, 'Note identity was permanently deleted');
END;
