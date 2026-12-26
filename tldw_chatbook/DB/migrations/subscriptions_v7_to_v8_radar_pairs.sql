-- Only paper identities, evidence digest and human review state live here.
CREATE TABLE radar_pairs (
    source_id INTEGER NOT NULL REFERENCES radar_profiles(source_id) ON DELETE CASCADE,
    first_item INTEGER NOT NULL REFERENCES subscription_items(id) ON DELETE CASCADE,
    second_item INTEGER NOT NULL REFERENCES subscription_items(id) ON DELETE CASCADE,
    fingerprint TEXT NOT NULL,
    decision TEXT NOT NULL CHECK(decision IN ('candidate','confirmed','dismissed')),
    CHECK(first_item < second_item),
    PRIMARY KEY(source_id,first_item,second_item)
);
DELETE FROM schema_version;
INSERT INTO schema_version(version) VALUES (8);
