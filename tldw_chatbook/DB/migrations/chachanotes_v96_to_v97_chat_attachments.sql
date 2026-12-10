-- The first attachment already lives in the messages row. Older images may be unnamed.
ALTER TABLE messages ADD COLUMN attachment_display_name TEXT;

-- A send retry owns the exact bytes captured with its source mutation.
CREATE TABLE chat_sync_intent_attachments (
    intent_id INTEGER NOT NULL REFERENCES chat_sync_intents(intent_id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK(position >= 0), data BLOB NOT NULL,
    PRIMARY KEY(intent_id, position)
);

CREATE TRIGGER chat_sync_attachment_delete AFTER DELETE ON message_attachments
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    SELECT 'chat.message',id,version,'append' FROM messages WHERE id=OLD.message_id AND deleted=0;
END;

CREATE TRIGGER chat_sync_attachment_update AFTER UPDATE ON message_attachments
WHEN (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    SELECT 'chat.message',id,version,'append' FROM messages
    WHERE id IN (OLD.message_id, NEW.message_id) AND deleted=0;
END;

CREATE TRIGGER chat_sync_primary_attachment_name AFTER UPDATE OF attachment_display_name ON messages
WHEN OLD.attachment_display_name IS NOT NEW.attachment_display_name AND NEW.deleted=0
  AND (SELECT projecting=0 FROM chat_sync_binding)
BEGIN
    INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
    VALUES('chat.message',NEW.id,NEW.version,'append');
END;
