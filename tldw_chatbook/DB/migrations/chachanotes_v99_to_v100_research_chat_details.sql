-- ADR-382. Passive history must never become a Console replay checkpoint.
CREATE TABLE research_chat_message_details (
    message_id TEXT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    tools_json TEXT, citations_json TEXT,
    CHECK (tools_json IS NOT NULL OR citations_json IS NOT NULL)
);
-- Freeze original bytes with the conditional mutation until rejection or receipt.
CREATE TABLE research_chat_pending_files (
    uid TEXT NOT NULL REFERENCES research_chat_state(uid) ON DELETE CASCADE,
    message_id TEXT NOT NULL, position INTEGER NOT NULL, data BLOB NOT NULL,
    PRIMARY KEY (uid, message_id, position)
);
