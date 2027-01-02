-- Ranking choices are local to a watch. Never infer a vote from reader state.
CREATE TABLE radar_choices (
    source_id INTEGER NOT NULL REFERENCES radar_profiles(source_id) ON DELETE CASCADE,
    item_id INTEGER NOT NULL REFERENCES subscription_items(id) ON DELETE CASCADE,
    decision TEXT CHECK(decision IN ('relevant','irrelevant','already-known')),
    seed INTEGER NOT NULL DEFAULT 0 CHECK(seed IN (0,1)),
    PRIMARY KEY(source_id,item_id)
);
-- Earlier periods have no trustworthy coverage receipts. Leave them unknown.
CREATE TABLE radar_days (
    source_id INTEGER NOT NULL REFERENCES radar_profiles(source_id) ON DELETE CASCADE,
    day TEXT NOT NULL,
    scope TEXT NOT NULL,
    complete INTEGER NOT NULL,
    backfill INTEGER NOT NULL,
    PRIMARY KEY(source_id,day)
);
DELETE FROM schema_version;
INSERT INTO schema_version(version) VALUES (7);
