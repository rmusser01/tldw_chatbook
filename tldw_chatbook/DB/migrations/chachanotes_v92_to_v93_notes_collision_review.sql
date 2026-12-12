-- A review belongs to this incarnation of a local Notes row and source binding.
-- Authored text remains in its product store and the authenticated remote stream.
CREATE TABLE note_sync_collision_reviews (
    review_id TEXT PRIMARY KEY NOT NULL,
    binding_id INTEGER NOT NULL REFERENCES note_sync_publish_bindings(binding_id),
    local_note_id TEXT NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    object_id TEXT NOT NULL,
    frontier INTEGER NOT NULL CHECK (frontier > 0),
    local_version INTEGER NOT NULL CHECK (local_version > 0),
    local_hash TEXT NOT NULL,
    remote_fingerprint TEXT NOT NULL,
    choice TEXT CHECK (choice IN ('adopt', 'keep_both')),
    incoming_local_id TEXT,
    local_object_id TEXT,
    UNIQUE (binding_id, object_id)
);
