CREATE TABLE IF NOT EXISTS console_tool_override_preferences (
    conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
    schema_version INTEGER NOT NULL CHECK(schema_version = 1),
    revision INTEGER NOT NULL CHECK(revision >= 0),
    overrides_json TEXT NOT NULL CHECK(length(CAST(overrides_json AS BLOB)) <= 131072)
);
