"""Tests for TASK-896: SiteConfigManager no longer lazily creates site_configs.

SiteConfigManager reads/writes site_configs through its own CharactersRAGDB
connection (unchanged), but the table itself is now declared in
SubscriptionsDB._initialize_schema (tldw_chatbook/DB/Subscriptions_DB.py).
These tests exercise that end-to-end through the public SiteConfigManager
API across fresh, already-migrated, and legacy databases, all against
tmp_path files -- never the real user config/data dirs.
"""

import json
import sqlite3

import pytest
from loguru import logger
from Tests.private_profile import private_profile_test
from contextlib import closing

from tldw_chatbook.Subscriptions.site_config_manager import (
    SiteConfig,
    SiteConfigManager,
)


pytestmark = pytest.mark.bootstrap_profile


def test_fresh_db_manager_can_save_and_load_config(request, tmp_path):
    db_path = str(tmp_path / "subs.db")
    manager = SiteConfigManager(db_path)
    request.addfinalizer(manager.db.close)

    config = manager.get_config("https://example.com/page")
    assert config.domain == "example.com"

    config.rate_limit_requests = 30
    assert manager.save_config(config) is True

    reloaded = manager.get_config("https://example.com/other-page")
    assert reloaded.rate_limit_requests == 30


def test_idempotent_across_multiple_manager_constructions(request, tmp_path):
    # "Already migrated" case at the manager level: a second SiteConfigManager
    # (fresh Python object, fresh CharactersRAGDB/SubscriptionsDB instances)
    # opening the same file must see the first manager's data and must not
    # error on re-running _initialize_schema.
    db_path = str(tmp_path / "subs.db")

    first = SiteConfigManager(db_path)
    request.addfinalizer(first.db.close)
    config = SiteConfig("example.com")
    config.rate_limit_requests = 42
    assert first.save_config(config) is True

    second = SiteConfigManager(db_path)
    request.addfinalizer(second.db.close)
    domains = {row["domain"] for row in second.list_configs()}
    assert "example.com" in domains

    reloaded = second.get_config("https://example.com/")
    assert reloaded.rate_limit_requests == 42

    # A third construction, after the second has also written, stays
    # consistent -- covers "fresh, already-migrated, and legacy" all landing
    # on the same code path with no drift between opens.
    config2 = SiteConfig("other.example.com")
    assert second.save_config(config2) is True
    third = SiteConfigManager(db_path)
    request.addfinalizer(third.db.close)
    domains = {row["domain"] for row in third.list_configs()}
    assert domains == {"example.com", "other.example.com"}


def test_manager_survives_legacy_db_with_existing_site_configs_rows(request, tmp_path):
    # A database created before this relocation: site_configs already exists
    # (created on demand by the old SiteConfigManager._create_tables path)
    # and already has a row in it. Existing site configs must survive.
    path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(path)) as legacy_conn:
        legacy_conn.executescript(
            """
            CREATE TABLE site_configs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT UNIQUE NOT NULL,
                config_data TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX idx_site_configs_domain ON site_configs(domain);
            """
        )
        legacy_conn.execute(
            "INSERT INTO site_configs (domain, config_data) VALUES (?, ?)",
            (
                "legacy.example.com",
                '{"rate_limit_requests": 15, "domain": "legacy.example.com"}',
            ),
        )
        legacy_conn.commit()

    manager = SiteConfigManager(str(path))
    request.addfinalizer(manager.db.close)

    domains = {row["domain"] for row in manager.list_configs()}
    assert "legacy.example.com" in domains

    existing = manager.get_config("https://legacy.example.com/")
    assert existing.rate_limit_requests == 15

    # New writes alongside the pre-existing legacy row keep working too.
    new_config = SiteConfig("new.example.com")
    assert manager.save_config(new_config) is True
    domains = {row["domain"] for row in manager.list_configs()}
    assert domains == {"legacy.example.com", "new.example.com"}


def test_apply_preset_and_delete_still_work(request, tmp_path):
    # Smoke-covers the public surface SiteConfigSettings/web_scraping_pipelines
    # exercise, so a regression in either would show up here too.
    manager = SiteConfigManager(str(tmp_path / "subs.db"))
    request.addfinalizer(manager.db.close)

    assert manager.apply_preset("github.com", "github.com") is True
    config = manager.get_config("https://github.com/")
    assert config.content_selector == ".markdown-body"

    assert manager.delete_config("github.com") is True
    domains = {row["domain"] for row in manager.list_configs()}
    assert "github.com" not in domains


@pytest.mark.asyncio
@private_profile_test
async def test_session_credentials_round_trip_and_failed_update_preserves_stored_row(
    request, tmp_path, monkeypatch
):
    from tldw_chatbook import config as app_config

    path = tmp_path / "subscriptions.db"

    def manager():
        service = SiteConfigManager(str(path))
        request.addfinalizer(service.db.close)
        return service

    def stored():
        with closing(sqlite3.connect(path)) as connection:
            return connection.execute(
                "SELECT config_data FROM site_configs WHERE domain = ?",
                ("example.test",),
            ).fetchone()[0]

    logs = []
    sink = logger.add(logs.append, format="{message}")
    request.addfinalizer(lambda: logger.remove(sink))
    monkeypatch.setattr(app_config, "_ENCRYPTION_PASSWORD", "fixture-session-only")
    service = manager()
    first = SiteConfig(
        "example.test",
        {
            "auth_type": "bearer",
            "auth_credentials": {"token": "synthetic-token-67"},
            "cookies": {"session": "synthetic-cookie-68"},
            "custom_headers": {
                "Authorization": "synthetic-header-69",
                "Accept": "text/html",
            },
        },
    )
    assert service.save_config(first)
    original = stored()
    fields = json.loads(original)
    assert fields["auth_credentials"]["token"].startswith("enc:")
    assert fields["cookies"]["session"].startswith("enc:")
    assert fields["custom_headers"]["Authorization"].startswith("enc:")
    assert fields["custom_headers"]["Accept"] == "text/html"
    exported = tmp_path / "sites.json"
    assert service.export_configs(exported)
    export_data = json.loads(exported.read_text())["configs"][0]["config"]
    assert export_data["custom_headers"] == {"Accept": "text/html"}
    assert "auth_credentials" not in export_data and "cookies" not in export_data
    assert not any(
        marker in original
        for marker in (
            "synthetic-token-67",
            "synthetic-cookie-68",
            "synthetic-header-69",
        )
    )
    reloaded = manager().get_config("https://example.test/")
    assert reloaded.auth_credentials == first.auth_credentials
    assert reloaded.cookies == first.cookies
    assert reloaded.custom_headers == first.custom_headers

    monkeypatch.setattr(app_config, "_ENCRYPTION_PASSWORD", None)
    first.auth_credentials["token"] = "synthetic-change-70"
    assert service.save_config(first) is False
    assert stored() == original
    for password in (None, "incorrect-fixture"):
        monkeypatch.setattr(app_config, "_ENCRYPTION_PASSWORD", password)
        with pytest.raises(ValueError, match="unlock"):
            manager().get_config("https://example.test/")
        assert service.save_config(SiteConfig("example.test")) is False
        assert stored() == original
    assert not any(
        marker in "".join(logs)
        for marker in (
            "synthetic-token-67",
            "synthetic-cookie-68",
            "synthetic-header-69",
            "synthetic-change-70",
        )
    )
