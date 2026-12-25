ALTER TABLE agent_runs ADD COLUMN launch_origin TEXT;
ALTER TABLE agent_runs ADD COLUMN queued_entry_id TEXT;
ALTER TABLE agent_runs ADD COLUMN queued_runtime_owner_id TEXT;
ALTER TABLE agent_runs ADD COLUMN queued_definition_id TEXT;
ALTER TABLE agent_runs ADD COLUMN queued_owner_message_id TEXT;
ALTER TABLE agent_runs ADD COLUMN queued_source_parent_message_id TEXT;
ALTER TABLE agent_runs ADD COLUMN queued_settled_at TEXT;
CREATE UNIQUE INDEX idx_agent_runs_queued_entry ON agent_runs(queued_entry_id)
WHERE queued_entry_id IS NOT NULL;
INSERT INTO schema_version(version) VALUES (34);
