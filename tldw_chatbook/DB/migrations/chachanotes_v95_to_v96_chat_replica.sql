-- A physical Chat library can be enrolled to exactly one authenticated home.
CREATE TABLE chat_sync_binding (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    server_profile_id TEXT NOT NULL, authenticated_principal_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
    source_dev INTEGER NOT NULL, source_ino INTEGER NOT NULL,
    scan_phase TEXT NOT NULL DEFAULT 'chat.conversation',
    scan_after INTEGER NOT NULL DEFAULT 0,
    last_published_cursor INTEGER,
    projecting INTEGER NOT NULL DEFAULT 0 CHECK (projecting IN (0,1))
);

CREATE TABLE sync_native_device_sequences (
    server_profile_id TEXT NOT NULL, authenticated_principal_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
    last_sequence INTEGER NOT NULL CHECK(last_sequence >= 0),
    PRIMARY KEY(server_profile_id,authenticated_principal_id,dataset_id,device_id)
);

CREATE TABLE chat_sync_heads (
    domain TEXT NOT NULL, object_id TEXT NOT NULL,
    object_revision INTEGER NOT NULL, server_cursor INTEGER NOT NULL,
    object_hash TEXT NOT NULL, local_version INTEGER, local_hash TEXT,
    deleted INTEGER NOT NULL, PRIMARY KEY(domain,object_id)
);

CREATE TABLE chat_sync_receipts (
    server_cursor INTEGER PRIMARY KEY, client_envelope_id TEXT NOT NULL UNIQUE,
    domain TEXT NOT NULL, object_id TEXT NOT NULL, object_revision INTEGER NOT NULL,
    fingerprint TEXT NOT NULL, UNIQUE(domain,object_id,object_revision)
);

CREATE TABLE chat_sync_review_holds (
    domain TEXT NOT NULL, object_id TEXT NOT NULL, conversation_id TEXT,
    server_cursor INTEGER NOT NULL UNIQUE, reason TEXT NOT NULL, fingerprint TEXT NOT NULL,
    PRIMARY KEY(domain,object_id)
);

CREATE INDEX chat_sync_review_conversation ON chat_sync_review_holds(conversation_id,server_cursor);

-- Even an unenrolled editor on an enrolled file leaves a content-free marker.
-- An admitted native connection fills in a portable snapshot in this transaction.
CREATE TABLE chat_sync_intents (
    intent_id INTEGER PRIMARY KEY AUTOINCREMENT, domain TEXT NOT NULL, object_id TEXT NOT NULL,
    local_version INTEGER NOT NULL, operation TEXT NOT NULL, payload_json TEXT,
    conversation_id TEXT, parent_message_id TEXT, request_json TEXT, client_sequence INTEGER,
    hold_code TEXT DEFAULT 'chat_unverified_writer'
);

CREATE INDEX chat_sync_intents_object ON chat_sync_intents(domain,object_id,intent_id);

CREATE TABLE chat_sync_undo_receipts (
    receipt_id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, anchor_id TEXT NOT NULL,
    previous_active_leaf_id TEXT, previous_active_before_message_id TEXT,
    restore_cursor INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE chat_sync_undo_items (
    receipt_id TEXT NOT NULL REFERENCES chat_sync_undo_receipts(receipt_id) ON DELETE CASCADE,
    message_id TEXT NOT NULL, tombstone_version INTEGER NOT NULL,
    PRIMARY KEY(receipt_id,message_id)
);

CREATE INDEX chat_sync_undo_message ON chat_sync_undo_items(message_id,tombstone_version);

CREATE TRIGGER chat_sync_conversation_insert AFTER INSERT ON conversations
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    VALUES('chat.conversation',NEW.id,NEW.version,CASE WHEN NEW.deleted THEN 'tombstone' ELSE 'upsert' END);
END;

CREATE TRIGGER chat_sync_conversation_update AFTER UPDATE OF
  title,root_id,assistant_kind,assistant_id,character_id,persona_memory_mode,state,topic_label,
  cluster_id,source,external_ref,rating,scope_type,workspace_id,deleted,system_prompt,metadata,
  thinking_history_policy,parent_conversation_id,forked_from_message_id,assistant_authority_id,
  runtime_backend,discovery_owner,discovery_entity_id,archived,context_summary,console_project_context_json
ON conversations WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    VALUES('chat.conversation',NEW.id,NEW.version,CASE WHEN NEW.deleted THEN 'tombstone' ELSE 'upsert' END);
END;

CREATE TRIGGER chat_sync_conversation_remove AFTER DELETE ON conversations
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    VALUES('chat.conversation',OLD.id,OLD.version,'removed');
END;

CREATE TRIGGER chat_sync_message_insert AFTER INSERT ON messages
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    VALUES('chat.message',NEW.id,NEW.version,CASE WHEN NEW.deleted THEN 'tombstone' ELSE 'append' END);
END;

CREATE TRIGGER chat_sync_message_update AFTER UPDATE OF
  content,sender,role,conversation_id,parent_message_id,timestamp,ranking,deleted,feedback,
  variant_of,variant_number,total_variants,is_selected_variant,metadata_json,
  image_data,image_mime_type,provider_continuation_json,thinking_blocks_json,assistant_generation_state
ON messages WHEN (SELECT projecting=0 FROM chat_sync_binding)
  AND NOT (OLD.deleted=1 AND NEW.deleted=0 AND EXISTS(
    SELECT 1 FROM chat_sync_undo_items WHERE message_id=OLD.id AND tombstone_version=OLD.version))
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    VALUES('chat.message',NEW.id,NEW.version,CASE WHEN NEW.deleted THEN 'tombstone' ELSE 'append' END);
END;

CREATE TRIGGER chat_sync_message_undo AFTER UPDATE OF deleted ON messages
WHEN OLD.deleted=1 AND NEW.deleted=0 AND (SELECT projecting=0 FROM chat_sync_binding)
  AND EXISTS(SELECT 1 FROM chat_sync_undo_items WHERE message_id=OLD.id AND tombstone_version=OLD.version)
BEGIN
    DELETE FROM chat_sync_intents WHERE domain='chat.message' AND object_id=OLD.id
      AND operation='tombstone' AND local_version=OLD.version AND request_json IS NULL;
    UPDATE chat_sync_heads SET local_version=NEW.version WHERE domain='chat.message'
      AND object_id=NEW.id AND local_version=OLD.version-1 AND deleted=0;
    -- A row already in Undo when enrollment began was invisible to the live scan.
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    SELECT 'chat.message',NEW.id,NEW.version,'append' WHERE NOT EXISTS(
        SELECT 1 FROM chat_sync_heads WHERE domain='chat.message' AND object_id=NEW.id
        UNION ALL SELECT 1 FROM chat_sync_intents
        WHERE domain='chat.message' AND object_id=NEW.id AND operation='append');
END;

CREATE TRIGGER chat_sync_message_remove AFTER DELETE ON messages
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    VALUES('chat.message',OLD.id,OLD.version,'removed');
END;

-- These independent authors can add content after the native message has been accepted.
CREATE TRIGGER chat_sync_attachment_insert AFTER INSERT ON message_attachments
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    SELECT 'chat.message',id,version,'append' FROM messages WHERE id=NEW.message_id;
END;

CREATE TRIGGER chat_sync_generation_insert AFTER INSERT ON message_generation_metadata
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    SELECT 'chat.message',id,version,'append' FROM messages WHERE id=NEW.message_id;
END;

CREATE TRIGGER chat_sync_canvas_insert AFTER INSERT ON canvas_documents
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    SELECT 'chat.conversation',id,version,'upsert' FROM conversations WHERE id=NEW.conversation_id;
END;

CREATE TRIGGER chat_sync_citation_insert AFTER INSERT ON rag_message_trace_owners
WHEN NEW.state='active' AND (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    SELECT 'chat.message',id,version,'append' FROM messages WHERE id=NEW.message_id;
END;
