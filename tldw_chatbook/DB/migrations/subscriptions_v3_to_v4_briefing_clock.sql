-- The final column validates the whole tuple, including pre-existing intervals.
-- Preserve all legacy timing, history, source checks and selection settings.
ALTER TABLE watchlists ADD COLUMN briefing_local_time TEXT;
ALTER TABLE watchlists ADD COLUMN briefing_timezone TEXT;
ALTER TABLE watchlists ADD COLUMN briefing_activated_at TEXT;
ALTER TABLE watchlists ADD COLUMN briefing_last_claimed_date TEXT;
ALTER TABLE watchlists ADD COLUMN briefing_schedule_revision INTEGER NOT NULL DEFAULT 0
    CHECK (typeof(briefing_schedule_revision) = 'integer' AND briefing_schedule_revision >= 0)
    CHECK (
        (briefing_local_time IS NULL AND briefing_timezone IS NULL
         AND briefing_activated_at IS NULL AND briefing_last_claimed_date IS NULL
         AND (briefing_cadence_seconds IS NULL OR
              (typeof(briefing_cadence_seconds) = 'integer' AND briefing_cadence_seconds > 0)))
        OR
        (briefing_cadence_seconds IS NULL
         AND briefing_local_time IS NOT NULL
         AND briefing_local_time GLOB '[0-2][0-9]:[0-5][0-9]' AND briefing_local_time < '24:00'
         AND typeof(briefing_timezone) = 'text' AND length(briefing_timezone) > 0
         AND briefing_activated_at IS NOT NULL
         AND briefing_activated_at GLOB '????-??-??T??:??:??*+00:00'
         AND datetime(briefing_activated_at) IS NOT NULL
         AND (briefing_last_claimed_date IS NULL
              OR briefing_last_claimed_date IS date(briefing_last_claimed_date, '+0 days')))
    );
DELETE FROM schema_version;
INSERT INTO schema_version (version) VALUES (4);
