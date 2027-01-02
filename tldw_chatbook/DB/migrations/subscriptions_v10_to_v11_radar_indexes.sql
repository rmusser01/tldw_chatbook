-- Deleting one reader item or work looks for children in every Radar table.
-- Without these, each lookup scans the whole table, abstracts included.
CREATE INDEX idx_radar_aliases_work ON radar_aliases(work_id);
CREATE INDEX idx_radar_choices_item ON radar_choices(item_id);
CREATE INDEX idx_radar_events_item ON radar_events(item_id);
CREATE INDEX idx_radar_evidence_change ON radar_evidence(change_item);
CREATE INDEX idx_radar_evidence_item ON radar_evidence(item_id);
CREATE INDEX idx_radar_jobs_item ON radar_jobs(item_id);
CREATE INDEX idx_radar_observations_item ON radar_observations(item_id);
CREATE INDEX idx_radar_observations_record ON radar_observations(provider, record_id);
CREATE INDEX idx_radar_pairs_first ON radar_pairs(first_item);
CREATE INDEX idx_radar_pairs_second ON radar_pairs(second_item);
DELETE FROM schema_version;
INSERT INTO schema_version(version) VALUES (11);
