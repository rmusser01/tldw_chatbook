-- What release 0.1.8.0 (2026-07-09) writes: one source, two items, two unfinished checks.
-- Made with that release's own code, dumped with sqlite3's iterdump().
BEGIN TRANSACTION;
CREATE TABLE local_watchlist_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER NOT NULL,
                    job_id INTEGER,
                    status TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    stats_json TEXT,
                    error_msg TEXT,
                    log_text TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (source_id) REFERENCES subscriptions(id) ON DELETE CASCADE
                );
INSERT INTO "local_watchlist_runs" VALUES(1,1,1,'running',NULL,NULL,NULL,NULL,NULL,'2026-07-09T08:00:00+00:00','2026-07-09T08:00:00+00:00');
INSERT INTO "local_watchlist_runs" VALUES(2,1,1,'queued',NULL,NULL,NULL,NULL,NULL,'2026-07-09T08:00:00+00:00','2026-07-09T08:00:00+00:00');
CREATE TABLE schema_version (
                version INTEGER PRIMARY KEY NOT NULL
            );
INSERT INTO "schema_version" VALUES(1);
CREATE TABLE subscription_filters (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subscription_id INTEGER,
                name TEXT NOT NULL,
                is_active BOOLEAN DEFAULT 1,
                
                -- Filter conditions (JSON)
                conditions TEXT NOT NULL,
                
                -- Actions
                action TEXT NOT NULL CHECK(action IN ('auto_ingest', 'auto_ignore', 'tag', 'priority', 'notify')),
                action_params TEXT,
                
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                
                FOREIGN KEY (subscription_id) REFERENCES subscriptions(id) ON DELETE CASCADE
            );
CREATE TABLE subscription_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subscription_id INTEGER NOT NULL,
                
                -- Common fields
                url TEXT NOT NULL,
                title TEXT,
                content_hash TEXT,
                published_date DATETIME,
                
                -- Enhanced metadata
                author TEXT,
                categories TEXT,
                enclosures TEXT,
                extracted_data TEXT,
                
                -- Status tracking
                status TEXT DEFAULT 'new' CHECK(status IN ('new', 'reviewed', 'ingested', 'ignored', 'error')),
                media_id INTEGER,
                processing_error TEXT,
                
                -- Change tracking for URLs
                previous_hash TEXT,
                change_percentage FLOAT,
                diff_summary TEXT,
                change_type TEXT CHECK(change_type IN (NULL, 'content', 'metadata', 'structural', 'new', 'removed')),
                
                -- Deduplication
                canonical_url TEXT,
                duplicate_of INTEGER,
                
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                
                FOREIGN KEY (subscription_id) REFERENCES subscriptions(id) ON DELETE CASCADE,
                FOREIGN KEY (duplicate_of) REFERENCES subscription_items(id),
                UNIQUE(subscription_id, url, content_hash)
            );
INSERT INTO "subscription_items" VALUES(1,1,'https://a.example/1','First item','h1',NULL,NULL,NULL,NULL,NULL,'new',NULL,NULL,NULL,NULL,NULL,NULL,'https://a.example/1',NULL,'2026-07-09 08:00:00','2026-07-09 08:00:00');
INSERT INTO "subscription_items" VALUES(2,1,'https://a.example/2','Second item','h2',NULL,NULL,NULL,NULL,NULL,'new',NULL,NULL,NULL,NULL,NULL,NULL,'https://a.example/2',NULL,'2026-07-09 08:00:00','2026-07-09 08:00:00');
CREATE TABLE subscription_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subscription_id INTEGER NOT NULL,
                date DATE NOT NULL,
                
                -- Daily statistics
                checks_performed INTEGER DEFAULT 0,
                successful_checks INTEGER DEFAULT 0,
                new_items_found INTEGER DEFAULT 0,
                items_ingested INTEGER DEFAULT 0,
                errors_encountered INTEGER DEFAULT 0,
                
                -- Performance metrics
                avg_response_time_ms INTEGER,
                total_bytes_transferred INTEGER,
                
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                
                FOREIGN KEY (subscription_id) REFERENCES subscriptions(id) ON DELETE CASCADE,
                UNIQUE(subscription_id, date)
            );
CREATE TABLE subscription_templates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                description TEXT,
                category TEXT,
                
                -- Template configuration
                type TEXT NOT NULL,
                check_frequency INTEGER,
                extraction_method TEXT,
                extraction_rules TEXT,
                processing_options TEXT,
                auth_config_template TEXT,
                
                -- Popularity tracking
                usage_count INTEGER DEFAULT 0,
                
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
CREATE TABLE subscriptions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                type TEXT NOT NULL CHECK(type IN ('rss', 'atom', 'json_feed', 'url', 'url_list', 'podcast', 'sitemap', 'api')),
                source TEXT NOT NULL,
                description TEXT,
                
                -- Organization
                tags TEXT,
                priority INTEGER DEFAULT 3 CHECK(priority BETWEEN 1 AND 5),
                folder TEXT,
                
                -- Monitoring configuration
                check_frequency INTEGER DEFAULT 3600,
                last_checked DATETIME,
                last_successful_check DATETIME,
                last_error TEXT,
                error_count INTEGER DEFAULT 0,
                consecutive_failures INTEGER DEFAULT 0,
                is_active BOOLEAN DEFAULT 1,
                is_paused BOOLEAN DEFAULT 0,
                auto_pause_threshold INTEGER DEFAULT 10,
                
                -- Authentication & Headers
                auth_config TEXT,
                custom_headers TEXT,
                rate_limit_config TEXT,
                
                -- Processing options
                extraction_method TEXT DEFAULT 'auto',
                extraction_rules TEXT,
                processing_options TEXT,
                auto_ingest BOOLEAN DEFAULT 0,
                notification_config TEXT,
                
                -- Change detection for URLs
                change_threshold FLOAT DEFAULT 0.1,
                ignore_selectors TEXT,
                
                -- Performance optimization
                etag TEXT,
                last_modified TEXT,
                
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
INSERT INTO "subscriptions" VALUES(1,'Feed A','rss','https://a.example/feed',NULL,NULL,3,NULL,3600,'2026-07-09T08:00:00.931551+00:00','2026-07-09T08:00:00.931551+00:00',NULL,0,0,1,0,10,NULL,NULL,NULL,'auto',NULL,NULL,0,NULL,0.1,NULL,NULL,NULL,'2026-07-09T08:00:00.926790+00:00','2026-07-09 08:00:00');
CREATE TABLE url_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subscription_id INTEGER NOT NULL,
                url TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                extracted_content TEXT,
                raw_html TEXT,
                headers TEXT,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                
                FOREIGN KEY (subscription_id) REFERENCES subscriptions(id) ON DELETE CASCADE
            );
CREATE INDEX idx_subscriptions_priority_active ON subscriptions(priority DESC, is_active, is_paused);
CREATE INDEX idx_subscriptions_tags ON subscriptions(tags);
CREATE INDEX idx_subscriptions_folder ON subscriptions(folder);
CREATE INDEX idx_subscriptions_last_checked ON subscriptions(last_checked);
CREATE INDEX idx_subscription_items_status_created ON subscription_items(subscription_id, status, created_at);
CREATE INDEX idx_subscription_items_canonical_url ON subscription_items(canonical_url);
CREATE INDEX idx_url_snapshots_lookup ON url_snapshots(subscription_id, url, created_at);
CREATE INDEX idx_subscription_stats_date ON subscription_stats(date);
CREATE TRIGGER update_subscriptions_timestamp 
            AFTER UPDATE ON subscriptions
            BEGIN
                UPDATE subscriptions SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;
            END;
CREATE TRIGGER update_subscription_items_timestamp 
            AFTER UPDATE ON subscription_items
            BEGIN
                UPDATE subscription_items SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;
            END;
CREATE TRIGGER update_subscription_filters_timestamp 
            AFTER UPDATE ON subscription_filters
            BEGIN
                UPDATE subscription_filters SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;
            END;
CREATE TRIGGER update_subscription_templates_timestamp 
            AFTER UPDATE ON subscription_templates
            BEGIN
                UPDATE subscription_templates SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;
            END;
COMMIT;
