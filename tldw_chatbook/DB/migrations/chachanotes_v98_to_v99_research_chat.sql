-- ADR-382. Enrollment and thread receipts belong to the native Chat library.
CREATE TABLE research_chat_home (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1), binding TEXT NOT NULL
);
CREATE TABLE research_chat_selections (
    selection_key TEXT PRIMARY KEY
);
CREATE TABLE research_chat_state (
    uid TEXT PRIMARY KEY, conversation_id TEXT NOT NULL UNIQUE,
    workspace_uid TEXT NOT NULL, native_workspace TEXT NOT NULL,
    head TEXT, identities_json TEXT, pending_id TEXT, pending_json TEXT,
    CHECK ((pending_id IS NULL) = (pending_json IS NULL)),
    CHECK ((head IS NULL) = (identities_json IS NULL))
);
CREATE TABLE research_chat_receipts (
    uid TEXT NOT NULL, head TEXT NOT NULL, payload_hash TEXT NOT NULL,
    mutation_id TEXT, expected_head TEXT,
    PRIMARY KEY(uid,head)
);
CREATE TABLE research_chat_reviews (
    uid TEXT PRIMARY KEY, head TEXT, record_json TEXT, local_witness TEXT, reason TEXT NOT NULL
);
