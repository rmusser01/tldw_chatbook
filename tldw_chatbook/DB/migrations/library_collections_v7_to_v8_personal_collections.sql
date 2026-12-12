CREATE TABLE personal_collection_items (
    authority_key TEXT NOT NULL,
    collection_id TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK (revision > 0),
    record_json TEXT NOT NULL,
    PRIMARY KEY (authority_key, collection_id)
);

CREATE TABLE personal_collection_imports (
    authority_key TEXT NOT NULL,
    legacy_id TEXT NOT NULL,
    collection_id TEXT NOT NULL,
    witness TEXT NOT NULL,
    PRIMARY KEY (authority_key, legacy_id),
    UNIQUE (authority_key, collection_id),
    FOREIGN KEY (authority_key, collection_id) REFERENCES personal_collection_items(authority_key, collection_id)
);

CREATE TABLE personal_collection_import_members (
    authority_key TEXT NOT NULL,
    legacy_id TEXT NOT NULL,
    membership_id TEXT NOT NULL,
    member_id TEXT NOT NULL,
    source_fingerprint TEXT NOT NULL,
    may_link INTEGER NOT NULL CHECK (may_link IN (0,1)),
    PRIMARY KEY (authority_key, legacy_id, membership_id),
    FOREIGN KEY (authority_key, legacy_id) REFERENCES personal_collection_imports(authority_key, legacy_id)
);

CREATE TABLE personal_collection_import_receipts (
    authority_key TEXT NOT NULL,
    witness TEXT NOT NULL,
    collections INTEGER NOT NULL CHECK (collections >= 0),
    unsupported INTEGER NOT NULL CHECK (unsupported >= 0),
    PRIMARY KEY (authority_key, witness)
);

CREATE TABLE personal_collection_bindings (
    authority_key TEXT PRIMARY KEY NOT NULL,
    binding TEXT NOT NULL
);

CREATE TABLE personal_collection_selections (
    authority_key TEXT NOT NULL REFERENCES personal_collection_bindings(authority_key),
    selection_key TEXT NOT NULL,
    PRIMARY KEY (authority_key, selection_key)
);

CREATE TABLE personal_collection_sync (
    authority_key TEXT NOT NULL REFERENCES personal_collection_bindings(authority_key),
    collection_id TEXT NOT NULL,
    head TEXT,
    acknowledged_revision INTEGER,
    pending_id TEXT,
    pending_revision INTEGER,
    pending_json TEXT,
    PRIMARY KEY (authority_key, collection_id),
    FOREIGN KEY (authority_key, collection_id) REFERENCES personal_collection_items(authority_key, collection_id),
    CHECK ((head IS NULL) = (acknowledged_revision IS NULL)),
    CHECK (acknowledged_revision >= 0),
    CHECK ((pending_id IS NULL) = (pending_revision IS NULL)),
    CHECK ((pending_id IS NULL) = (pending_json IS NULL)),
    CHECK (pending_revision > 0)
);

CREATE TABLE personal_collection_receipts (
    authority_key TEXT NOT NULL,
    collection_id TEXT NOT NULL,
    head TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    mutation_id TEXT,
    expected_head TEXT,
    PRIMARY KEY (authority_key, collection_id, head),
    FOREIGN KEY (authority_key, collection_id) REFERENCES personal_collection_sync(authority_key, collection_id)
);

CREATE TABLE personal_collection_reviews (
    authority_key TEXT NOT NULL,
    collection_id TEXT NOT NULL,
    head TEXT,
    record_json TEXT,
    local_revision INTEGER NOT NULL CHECK (local_revision > 0),
    reason TEXT NOT NULL CHECK (reason IN ('identity_collision','independent_edits','restored_home','missing_from_home')),
    CHECK ((head IS NULL) = (reason = 'missing_from_home')),
    CHECK ((record_json IS NULL) = (reason = 'missing_from_home')),
    PRIMARY KEY (authority_key, collection_id),
    FOREIGN KEY (authority_key, collection_id) REFERENCES personal_collection_sync(authority_key, collection_id)
);
