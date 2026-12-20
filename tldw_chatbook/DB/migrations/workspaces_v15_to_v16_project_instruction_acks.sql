CREATE TABLE workspace_project_instruction_acks (
    ack_key TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    acknowledged_at TEXT NOT NULL,
    FOREIGN KEY(workspace_id)
        REFERENCES workspace_records(workspace_id)
        ON DELETE CASCADE
);

INSERT INTO schema_version(version) VALUES (16);
