CREATE TABLE research_source_positions (
    workspace_id TEXT NOT NULL REFERENCES workspace_records(workspace_id) ON DELETE CASCADE,
    membership_id TEXT PRIMARY KEY NOT NULL REFERENCES workspace_memberships(membership_id) ON DELETE CASCADE,
    position INTEGER NOT NULL
);
CREATE INDEX idx_research_source_positions ON research_source_positions(workspace_id,position);
CREATE TRIGGER research_source_append AFTER INSERT ON workspace_memberships
WHEN NEW.item_type='media' AND NEW.role='source'
BEGIN
    INSERT INTO research_source_positions(workspace_id,membership_id,position)
    SELECT NEW.workspace_id,NEW.membership_id,COALESCE(MAX(position),-1)+1
    FROM research_source_positions WHERE workspace_id=NEW.workspace_id;
END;
CREATE VIEW research_workspace_sources AS
    SELECT m.*,p.position FROM workspace_memberships m
    LEFT JOIN research_source_positions p USING(membership_id)
    WHERE m.item_type='media' AND m.role='source';
CREATE TABLE research_sync_selections (
    selection_key TEXT PRIMARY KEY NOT NULL
);
CREATE TABLE research_sync_associations (
    uid TEXT PRIMARY KEY NOT NULL,
    workspace_uid TEXT NOT NULL,
    media_uid TEXT NOT NULL,
    membership_id TEXT UNIQUE REFERENCES workspace_memberships(membership_id) ON DELETE SET NULL
);
CREATE TABLE research_sync_state (
    uid TEXT PRIMARY KEY NOT NULL,
    head TEXT,
    pending_id TEXT,
    pending_json TEXT,
    CHECK ((pending_id IS NULL) = (pending_json IS NULL))
);
CREATE TABLE research_sync_receipts (
    uid TEXT NOT NULL,
    head TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    mutation_id TEXT,
    expected_head TEXT,
    PRIMARY KEY (uid, head)
);
CREATE TABLE research_sync_reviews (
    uid TEXT PRIMARY KEY NOT NULL,
    head TEXT,
    record_json TEXT,
    local_witness TEXT,
    reason TEXT NOT NULL
);
INSERT INTO schema_version(version) VALUES (12);
