-- ADR-420. A reference survives loss of live access. The text does not.
CREATE TABLE radar_passages (
    briefing_id INTEGER NOT NULL,
    item_id INTEGER NOT NULL,
    field TEXT NOT NULL,
    job_key TEXT NOT NULL,
    version TEXT NOT NULL,
    section TEXT NOT NULL,
    start_offset INTEGER NOT NULL CHECK(start_offset >= 0),
    end_offset INTEGER NOT NULL CHECK(end_offset > start_offset),
    PRIMARY KEY(briefing_id, item_id, field),
    FOREIGN KEY(briefing_id, item_id) REFERENCES briefing_items(briefing_id, item_id) ON DELETE CASCADE
);
DELETE FROM schema_version;
INSERT INTO schema_version(version) VALUES (10);
