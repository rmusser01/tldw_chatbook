CREATE TABLE media_original_blobs (
    digest TEXT NOT NULL UNIQUE, size_bytes INTEGER NOT NULL CHECK(size_bytes>=0),
    bytes BLOB CHECK(bytes IS NULL OR length(bytes)=size_bytes)
);
CREATE TABLE media_original_blob_parts (
    digest TEXT NOT NULL REFERENCES media_original_blobs(digest) ON DELETE CASCADE,
    part INTEGER NOT NULL CHECK(part>=0), bytes BLOB NOT NULL,
    PRIMARY KEY(digest,part)
);
CREATE TABLE media_original_files (
    media_uuid TEXT PRIMARY KEY REFERENCES Media(uuid) ON DELETE CASCADE,
    filename TEXT NOT NULL, content_type TEXT NOT NULL, size_bytes INTEGER NOT NULL,
    payload_hash TEXT NOT NULL REFERENCES media_original_blobs(digest)
);
CREATE TABLE media_original_changes (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, media_uuid TEXT NOT NULL, title TEXT,
    media_type TEXT, author TEXT, state TEXT NOT NULL, filename TEXT, content_type TEXT,
    size_bytes INTEGER, payload_hash TEXT
);
CREATE INDEX media_original_changes_owner ON media_original_changes(media_uuid,seq DESC);
CREATE TABLE media_original_home (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1), scope TEXT NOT NULL, cursor INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE media_original_receipts (
    media_uuid TEXT PRIMARY KEY, local_seq INTEGER NOT NULL, remote_head TEXT NOT NULL
);
CREATE VIEW media_original_snapshot AS
    SELECT m.uuid AS media_uuid,m.title,m.type AS media_type,m.author,
           CASE WHEN m.deleted THEN 'purged' WHEN m.is_trash THEN 'trash' ELSE 'active' END AS state,
           f.filename,f.content_type,f.size_bytes,f.payload_hash
    FROM Media m JOIN media_original_files f ON f.media_uuid=m.uuid;
CREATE TRIGGER media_original_link_insert AFTER INSERT ON media_original_files BEGIN
    INSERT INTO media_original_changes(media_uuid,title,media_type,author,state,filename,content_type,size_bytes,payload_hash)
    SELECT * FROM media_original_snapshot WHERE media_uuid=NEW.media_uuid;
END;
CREATE TRIGGER media_original_link_update AFTER UPDATE ON media_original_files
WHEN (NEW.filename,NEW.content_type,NEW.payload_hash) IS NOT (OLD.filename,OLD.content_type,OLD.payload_hash) BEGIN
    INSERT INTO media_original_changes(media_uuid,title,media_type,author,state,filename,content_type,size_bytes,payload_hash)
    SELECT * FROM media_original_snapshot WHERE media_uuid=NEW.media_uuid;
END;
CREATE TRIGGER media_original_record_update AFTER UPDATE OF title,type,author,deleted,is_trash ON Media
WHEN (NEW.title,NEW.type,NEW.author,NEW.deleted,NEW.is_trash) IS NOT (OLD.title,OLD.type,OLD.author,OLD.deleted,OLD.is_trash) BEGIN
    INSERT INTO media_original_changes(media_uuid,title,media_type,author,state,filename,content_type,size_bytes,payload_hash)
    SELECT * FROM media_original_snapshot WHERE media_uuid=NEW.uuid;
    DELETE FROM media_original_files WHERE media_uuid=NEW.uuid AND NEW.deleted;
END;
CREATE TRIGGER media_original_record_purge BEFORE DELETE ON Media
WHEN EXISTS(SELECT 1 FROM media_original_files WHERE media_uuid=OLD.uuid) BEGIN
    INSERT INTO media_original_changes(media_uuid,state) VALUES(OLD.uuid,'purged');
END;
CREATE TRIGGER media_original_unreferenced AFTER DELETE ON media_original_files BEGIN
    DELETE FROM media_original_blobs WHERE digest=OLD.payload_hash AND NOT EXISTS
      (SELECT 1 FROM media_original_files WHERE payload_hash=OLD.payload_hash);
END;
CREATE TRIGGER media_original_replaced AFTER UPDATE OF payload_hash ON media_original_files
WHEN NEW.payload_hash<>OLD.payload_hash BEGIN
    DELETE FROM media_original_blobs WHERE digest=OLD.payload_hash AND NOT EXISTS
      (SELECT 1 FROM media_original_files WHERE payload_hash=OLD.payload_hash);
END;
CREATE TABLE media_original_incomplete(media_uuid TEXT PRIMARY KEY);
UPDATE schema_version SET version=10;
