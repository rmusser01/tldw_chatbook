CREATE TABLE research_studio_file_ids (
    uid TEXT PRIMARY KEY NOT NULL
);

CREATE TABLE research_studio_file_bytes (
    uid TEXT NOT NULL REFERENCES research_studio_artifacts(uid) ON DELETE CASCADE,
    sha256 TEXT NOT NULL CHECK (length(sha256) = 64),
    position INTEGER NOT NULL CHECK (typeof(position) = 'integer' AND position BETWEEN 0 AND 255),
    body BLOB NOT NULL CHECK (typeof(body) = 'blob' AND length(body) BETWEEN 1 AND 524288),
    PRIMARY KEY (uid, sha256, position)
);

INSERT INTO schema_version(version) VALUES (15);
