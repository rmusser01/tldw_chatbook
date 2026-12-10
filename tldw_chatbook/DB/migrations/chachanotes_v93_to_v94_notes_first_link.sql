-- A first link belongs to the same physical source and authenticated writer as its intents.
CREATE TABLE note_sync_first_links (
    binding_id INTEGER PRIMARY KEY REFERENCES note_sync_publish_bindings(binding_id),
    enrollment_revision TEXT NOT NULL,
    server_owner_user_id TEXT,
    adapter_filter TEXT NOT NULL CHECK (adapter_filter = 'notes.note:v1'),
    phase TEXT NOT NULL CHECK (phase IN ('capture','remote','local','publish','catch_up','recapture','complete')),
    capture_after TEXT,
    frontier INTEGER CHECK (frontier >= 0),
    remote_cursor INTEGER NOT NULL DEFAULT 0 CHECK (remote_cursor >= 0),
    local_through TEXT,
    local_after TEXT,
    local_hold TEXT,
    catch_up_frontier INTEGER CHECK (catch_up_frontier >= 0),
    inventory_offset INTEGER DEFAULT 0 CHECK (inventory_offset >= 0),
    inventory_projected INTEGER NOT NULL DEFAULT 0 CHECK (inventory_projected >= 0),
    inventory_trashed INTEGER NOT NULL DEFAULT 0 CHECK (inventory_trashed >= 0),
    checkpoint_revision INTEGER NOT NULL DEFAULT 0 CHECK (checkpoint_revision >= 0),
    review_object_id TEXT
);

-- Preserve sanctioned local revisions before the remote stream establishes object identity.
CREATE TABLE note_sync_first_link_changes (
    binding_id INTEGER NOT NULL REFERENCES note_sync_first_links(binding_id),
    local_note_id TEXT NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    local_version INTEGER NOT NULL CHECK (local_version > 0),
    operation TEXT NOT NULL CHECK (operation IN ('baseline','create','edit','trash','restore','unverified')),
    deleted INTEGER NOT NULL CHECK (deleted IN (0,1)),
    payload_json TEXT NOT NULL,
    PRIMARY KEY (binding_id,local_note_id,local_version)
);

-- A hard deletion while linked removes the bytes and leaves only the scoped local identity.
CREATE TABLE note_sync_first_link_purges (
    binding_id INTEGER NOT NULL REFERENCES note_sync_first_links(binding_id),
    local_note_id TEXT NOT NULL,
    PRIMARY KEY (binding_id,local_note_id)
);
