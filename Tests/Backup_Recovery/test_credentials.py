"""Staged managed-credential processing never changes source/private peers."""

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest
import toml

from tldw_chatbook.Backup_Recovery import credentials
from tldw_chatbook.Backup_Recovery.credentials import (
    plan_credential_scopes,
    process_credentials,
    restore_credential_values,
    sanitize_config,
)
from tldw_chatbook.Backup_Recovery.models import Inventory, StorageItem


def inventory(path, owner="config"):
    return Inventory(
        (StorageItem(owner, "profile:p:" + owner, path, "included", ()),),
        True,
        "scope",
        (),
    )


def config_file(tmp_path, content):
    staging = tmp_path / "stage"
    staging.mkdir(mode=0o700, parents=True)
    path = staging / "config.toml"
    path.write_bytes(toml.dumps(content).encode())
    path.chmod(0o600)
    return staging, path


def test_config_secret_is_removed_without_mutating_source():
    original = {"API": {"openai_api_key": "synthetic-secret-sentinel"}}
    sanitized = sanitize_config(original)
    assert "synthetic-secret-sentinel" not in repr(sanitized)
    assert original["API"]["openai_api_key"] == "synthetic-secret-sentinel"


@pytest.mark.parametrize("owner", ["config", "config.history"])
@pytest.mark.parametrize("prefix", ["https:", ""])
def test_excluded_url_credentials_are_removed_from_staged_config(
    tmp_path, owner, prefix
):
    """Network-path endpoints receive the same credential exclusion as HTTPS."""
    content = {
        "connection": {
            "endpoint": prefix
            + "//user:synthetic-password@host/path?token=synthetic-token&keep=yes#fragment"
        }
    }
    staging, path = config_file(tmp_path, content)

    assert (
        process_credentials(
            staging, inventory(path, owner), mode="exclude", encrypted=False
        )
        == ()
    )

    result = toml.loads(path.read_text())
    assert result["connection"]["endpoint"] == prefix + "//host/path?keep=yes#fragment"
    assert "synthetic-password" in content["connection"]["endpoint"]


def test_semantic_aliases_headers_arrays_and_encrypted_blobs():
    original = {
        "API": {"OPENAI_API_KEY_fallback": "secret"},
        "providers": [
            {"api_key": "secret", "api_key_env_var": "OPENAI_API_KEY", "max_tokens": 10}
        ],
        "connection": {
            "auth": {"type": "api_key", "header": "X-Owned", "key": "secret"},
            "headers": {"X-Owned": "secret"},
        },
        "encrypted_other": "enc:secret",
        "encryption": {"enabled": True, "password_verifier": "secret"},
    }
    result = sanitize_config(original)
    assert "secret" not in repr(result)
    assert result["providers"] == [
        {"api_key_env_var": "OPENAI_API_KEY", "max_tokens": 10}
    ]
    assert original["connection"]["headers"]["X-Owned"] == "secret"


@pytest.mark.parametrize("mode", ["include", "rollback"])
def test_encryption_required_before_any_value_read(tmp_path, mode):
    with pytest.raises(ValueError, match="credentials_require_encryption"):
        process_credentials(
            tmp_path / "absent",
            inventory(tmp_path / "secret"),
            mode=mode,
            encrypted=False,
        )


@pytest.mark.parametrize("owner", ["config", "config.history"])
def test_staged_current_and_history_leave_source_untouched(tmp_path, owner):
    source = tmp_path / "source.toml"
    content = {"API": {"openai_api_key": "synthetic-managed-secret"}}
    source.write_text(toml.dumps(content))
    staging, path = config_file(tmp_path, content)
    assert (
        process_credentials(
            staging, inventory(path, owner), mode="exclude", encrypted=False
        )
        == ()
    )
    assert b"synthetic-managed-secret" not in path.read_bytes()
    assert "synthetic-managed-secret" in source.read_text()


@pytest.mark.parametrize("kind", ["outside", "hardlink", "symlink"])
def test_source_or_alias_never_sanitized(tmp_path, kind):
    source = tmp_path / "source.toml"
    source.write_text('[API]\nopenai_api_key="keep"\n')
    source.chmod(0o600)
    staging = tmp_path / "stage"
    staging.mkdir(mode=0o700, parents=True)
    path = source
    if kind != "outside":
        path = staging / "config.toml"
        path.hardlink_to(source) if kind == "hardlink" else path.symlink_to(source)
    assert process_credentials(
        staging, inventory(path), mode="exclude", encrypted=False
    )
    assert '"keep"' in source.read_text()


def test_unknown_credential_history_refuses_completeness(tmp_path):
    staging, path = config_file(tmp_path, {})
    path.write_bytes(b"broken-config=secret")
    assert process_credentials(
        staging, inventory(path, "config.history"), mode="exclude", encrypted=False
    )
    assert path.read_bytes() == b"broken-config=secret"


def test_subscription_rebuild_removes_freed_secrets_preserves_ids(tmp_path):
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB

    staging = tmp_path / "stage"
    staging.mkdir(mode=0o700, parents=True)
    path = staging / "subscriptions.db"
    store = SubscriptionsDB(path)
    store.close()
    secret = "synthetic-freed-secret-" * 500
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA secure_delete=OFF")
        db.execute(
            "INSERT INTO subscriptions(id,name,type,source,auth_config) VALUES (70,'Keep','rss','https://example.invalid',?)",
            (json.dumps({"type": "bearer", "token": secret}),),
        )
        db.execute(
            "INSERT INTO subscriptions(id,name,type,source,auth_config) VALUES (71,'Delete','rss','https://example.invalid',?)",
            (json.dumps({"token": secret}),),
        )
        db.commit()
        db.execute("DELETE FROM subscriptions WHERE id=71")
        db.execute(
            "INSERT INTO subscription_items(id,subscription_id,url,title) VALUES (91,70,'https://example.invalid/item','preserved searchable word')"
        )
        db.commit()
        before_search = db.execute(
            "SELECT rowid FROM subscription_items_fts WHERE subscription_items_fts MATCH 'searchable'"
        ).fetchall()
        assert before_search == [(91,)]
        before_shadows = {
            name: db.execute('SELECT * FROM "' + name + '"').fetchall()
            for (name,) in db.execute(
                "SELECT name FROM sqlite_schema WHERE type='table' AND name LIKE 'subscription_items_fts_%'"
            )
        }
    source = tmp_path / "source.db"
    source.write_bytes(path.read_bytes())
    source_bytes = source.read_bytes()
    assert b"synthetic-freed-secret" in path.read_bytes()
    assert (
        process_credentials(
            staging,
            inventory(path, "db.subscriptions"),
            mode="exclude",
            encrypted=False,
        )
        == ()
    )
    assert b"synthetic-freed-secret" not in path.read_bytes()
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT id,name FROM subscriptions").fetchall() == [
            (70, "Keep")
        ]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert (
            db.execute(
                "SELECT rowid FROM subscription_items_fts WHERE subscription_items_fts MATCH 'searchable'"
            ).fetchall()
            == before_search
        )
        for name, rows in before_shadows.items():
            assert db.execute('SELECT * FROM "' + name + '"').fetchall() == rows
    assert source.read_bytes() == source_bytes


def test_setup_marker_never_reads_shared_keyring():
    from tldw_chatbook.MCP.unified_control_models import ConfiguredServerTarget
    from tldw_chatbook.runtime_policy.server_context import RuntimeServerContextProvider
    from tldw_chatbook.runtime_policy.server_credentials import RECOVERY_SETUP_REQUIRED

    reads = []
    provider = SimpleNamespace(
        _purpose_from_auth_reference=RuntimeServerContextProvider._purpose_from_auth_reference,
        _purposes_for_auth_mode=RuntimeServerContextProvider._purposes_for_auth_mode,
        _get_credential_secret=lambda *args: reads.append(args) or "shared-secret",
        _legacy_api_config=dict,
    )
    target = ConfiguredServerTarget.from_dict(
        {
            "server_id": "peer",
            "base_url": "https://example.invalid",
            "auth_reference": RECOVERY_SETUP_REQUIRED,
        }
    )
    assert RuntimeServerContextProvider._resolve_auth_token(
        provider, "peer", target, allow_legacy_config=False
    ) == (None, "none")
    assert reads == []


def test_research_hidden_rowid_survives_credential_reconstruction(tmp_path):
    from Tests.Backup_Recovery.test_sqlite_validation import research_candidate

    staging = tmp_path / "stage"
    staging.mkdir(mode=0o700)
    _, path = research_candidate(staging)
    path.chmod(0o600)
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "UPDATE research_runs SET rowid=93,provider_overrides_json=?",
            (json.dumps({"api_key": "research-secret"}),),
        )
        db.commit()
    assert (
        process_credentials(
            staging, inventory(path, "research.local"), mode="exclude", encrypted=False
        )
        == ()
    )
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT rowid,id,query FROM research_runs").fetchall() == [
            (93, "kept", "nebula")
        ]
    assert b"research-secret" not in path.read_bytes()


def test_existing_reconfigure_replaces_setup_marker(tmp_path):
    from tldw_chatbook.MCP.server_target_store import ConfiguredServerTargetStore
    from tldw_chatbook.MCP.unified_control_models import ConfiguredServerTarget

    store = ConfiguredServerTargetStore(tmp_path / "targets.json")
    store.save_targets(
        [
            ConfiguredServerTarget(
                server_id="https://example.invalid",
                label="Restored",
                base_url="https://example.invalid",
                auth_reference="recovery:setup_required",
            )
        ]
    )
    updated = store.upsert_legacy_config_target(
        {
            "tldw_api": {
                "base_url": "https://example.invalid",
                "api_key": "newly-entered",
            }
        }
    )
    assert updated.auth_reference == "legacy:tldw_api"


def test_implicit_config_keyring_is_retained_with_explicit_issue(
    tmp_path, keyring_capture
):
    _, _, store, _ = keyring_capture
    store.set_secret("https://example.invalid", "api_key", "implicit-secret")
    staging, path = config_file(
        tmp_path / "config", {"tldw_api": {"base_url": "https://example.invalid/"}}
    )
    issues = process_credentials(
        staging, inventory(path), mode="include", encrypted=True
    )
    # The server's three other slots are empty and say nothing.
    (issue,) = issues
    assert issue.startswith("credential_manual_recovery_required:")
    assert "implicit-secret" in (staging / "credential-recovery.json").read_text()
    assert restore_credential_values(staging, plan_credential_scopes(staging))


def test_staging_directory_must_be_private(tmp_path):
    staging, path = config_file(tmp_path, {"api_key": "keep"})
    staging.chmod(0o755)
    assert process_credentials(
        staging, inventory(path), mode="exclude", encrypted=False
    )
    assert "keep" in path.read_text()


@pytest.fixture
def keyring_capture(tmp_path, monkeypatch):
    from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
    from tldw_chatbook.runtime_policy.server_credentials import (
        KeyringServerCredentialStore,
    )

    backend = FakeKeyring()
    store = KeyringServerCredentialStore(keyring_backend=backend)
    monkeypatch.setattr(credentials, "_credential_store", lambda: store)
    staging = tmp_path / "stage"
    staging.mkdir(mode=0o700, parents=True)
    path = staging / "targets.json"
    path.write_text(
        json.dumps(
            {
                "targets": [
                    {
                        "server_id": "shared-peer",
                        "base_url": "https://example.invalid",
                        "auth_reference": "keyring:api_key",
                    }
                ]
            }
        )
    )
    path.chmod(0o600)
    store.set_secret("shared-peer", "api_key", "synthetic-captured-secret")
    return staging, path, store, backend


@pytest.mark.parametrize("change", ["changed", "deleted", "same"])
def test_changed_or_deleted_keyring_value_restores_isolated_scope(
    keyring_capture, change
):
    staging, path, store, backend = keyring_capture
    assert (
        process_credentials(
            staging, inventory(path, "mcp.targets"), mode="include", encrypted=True
        )
        == ()
    )
    if change == "changed":
        store.set_secret("shared-peer", "api_key", "peer-owned-secret")
    elif change == "deleted":
        store.delete_secret("shared-peer", "api_key")
    before = dict(backend.values)
    plan = plan_credential_scopes(staging)
    assert backend.values == before
    assert "synthetic-captured-secret" not in repr(plan)
    assert restore_credential_values(staging, plan) == ()
    purpose = json.loads(path.read_text())["targets"][0]["auth_reference"].removeprefix(
        "keyring:"
    )
    assert store.get_secret("shared-peer", purpose) == "synthetic-captured-secret"
    if change == "same":
        assert purpose == "api_key" and backend.values == before
    else:
        assert purpose.startswith("recovery_")
        assert store.get_secret("shared-peer", "api_key") == (
            "peer-owned-secret" if change == "changed" else None
        )


@pytest.mark.parametrize("drift", ["source", "destination", "reference", "material"])
def test_scope_drift_invalidates_plan_without_overwriting(keyring_capture, drift):
    staging, path, store, backend = keyring_capture
    process_credentials(
        staging, inventory(path, "mcp.targets"), mode="rollback", encrypted=True
    )
    store.set_secret("shared-peer", "api_key", "different")
    plan = plan_credential_scopes(staging)
    if drift == "source":
        store.set_secret("shared-peer", "api_key", "changed-again")
    elif drift == "destination":
        purpose = json.loads(next(iter(plan.values())))["purpose"]
        store.set_secret("shared-peer", purpose, "someone-else")
    elif drift == "reference":
        path.write_text(
            json.dumps(
                {
                    "targets": [
                        {"server_id": "shared-peer", "auth_reference": "keyring:other"}
                    ]
                }
            )
        )
    else:
        material = staging / "credential-recovery.json"
        data = json.loads(material.read_text())
        data["records"][0]["value"] = "changed-after-plan"
        material.write_text(json.dumps(data))
    before = dict(backend.values)
    assert restore_credential_values(staging, plan)
    assert backend.values == before


def test_excluded_target_keeps_only_setup_marker(keyring_capture):
    staging, path, _store, backend = keyring_capture
    before = dict(backend.values)
    assert (
        process_credentials(
            staging, inventory(path, "mcp.targets"), mode="exclude", encrypted=False
        )
        == ()
    )
    assert backend.values == before
    assert (
        json.loads(path.read_text())["targets"][0]["auth_reference"]
        == "recovery:setup_required"
    )


def test_missing_keyring_reports_omission_without_secret_error(
    keyring_capture, monkeypatch
):
    staging, path, _, _ = keyring_capture

    def missing():
        raise RuntimeError("synthetic-provider-secret")

    monkeypatch.setattr(credentials, "_credential_store", missing)
    issues = process_credentials(
        staging, inventory(path, "mcp.targets"), mode="include", encrypted=True
    )
    assert issues and "synthetic-provider-secret" not in repr(issues)
    assert (
        "synthetic-provider-secret"
        not in (staging / "credential-recovery.json").read_text()
    )


def _shipped_config(tmp_path):
    """The config every new profile starts with; no password is saved for it yet."""
    from tldw_chatbook.config import CONFIG_TOML_CONTENT

    staging, path = config_file(tmp_path, {})
    path.write_text(CONFIG_TOML_CONTENT, encoding="utf-8")
    return staging, path


@pytest.mark.parametrize("mode", ["include", "rollback"])
@pytest.mark.parametrize("owner", ["config", "mcp.targets"])
def test_password_slots_nobody_filled_are_not_omissions(tmp_path, owner, mode):
    staging, path = _shipped_config(tmp_path)
    if owner == "mcp.targets":
        target = {
            "server_id": "http://127.0.0.1:8000",
            "auth_reference": "legacy:tldw_api",
        }
        path.write_text(json.dumps({"targets": [target]}))
    assert (
        process_credentials(staging, inventory(path, owner), mode=mode, encrypted=True)
        == ()
    )


def test_an_empty_password_slot_that_is_named_stays_an_omission(keyring_capture):
    staging, path, store, _ = keyring_capture
    store.delete_secret("shared-peer", "api_key")
    (issue,) = process_credentials(
        staging, inventory(path, "mcp.targets"), mode="include", encrypted=True
    )
    assert issue.startswith("credential_missing:")


def test_unused_password_slots_that_cannot_be_read_stay_omissions(
    tmp_path, monkeypatch
):
    """A keyring that does not answer says nothing about what its slots hold."""

    def locked():
        raise RuntimeError("synthetic-locked-keyring")

    monkeypatch.setattr(credentials, "_credential_store", locked)
    staging, path = _shipped_config(tmp_path)
    issues = process_credentials(
        staging, inventory(path), mode="include", encrypted=True
    )
    assert {issue.partition(":")[0] for issue in issues} == {"credential_unreadable"}


def test_scope_destination_probe_redacts_backend_error(keyring_capture, monkeypatch):
    staging, path, store, backend = keyring_capture
    assert (
        process_credentials(
            staging, inventory(path, "mcp.targets"), mode="include", encrypted=True
        )
        == ()
    )
    store.set_secret("shared-peer", "api_key", "changed-peer-value")
    before = dict(backend.values)
    original = backend.get_password

    def read(service, username):
        if "recovery_" in username:
            raise RuntimeError("synthetic-destination-secret")
        return original(service, username)

    monkeypatch.setattr(backend, "get_password", read)
    with pytest.raises(ValueError, match="^credential_store_unavailable$") as error:
        plan_credential_scopes(staging)
    assert "synthetic-destination-secret" not in str(error.value)
    assert error.value.__suppress_context__
    assert backend.values == before


@pytest.mark.parametrize("unlock", [None, "incorrect", "correct"])
def test_encrypted_config_requires_its_own_unlock(tmp_path, monkeypatch, unlock):
    from tldw_chatbook import config
    from tldw_chatbook.Utils.config_encryption import ConfigEncryption

    cipher = ConfigEncryption().encrypt_value("synthetic-unlocked-secret", "correct")
    staging, path = config_file(tmp_path, {"API": {"openai_api_key": cipher}})
    original = path.read_bytes()
    monkeypatch.setattr(config, "get_encryption_password", lambda: unlock)
    issues = process_credentials(
        staging, inventory(path), mode="include", encrypted=True
    )
    assert path.read_bytes() == original
    material = (staging / "credential-recovery.json").read_text()
    assert ("synthetic-unlocked-secret" in material) == (unlock == "correct")
    assert bool(issues) == (unlock != "correct")


def test_rollback_retains_unparseable_config_bytes(tmp_path):
    staging, path = config_file(tmp_path, {})
    path.write_bytes(b"broken-synthetic-secret")
    assert process_credentials(
        staging, inventory(path), mode="rollback", encrypted=True
    )
    assert path.read_bytes() == b"broken-synthetic-secret"


@pytest.mark.parametrize(
    "section,backend",
    [("image_generation", "openrouter"), ("video_generation", "minimax")],
)
def test_excluded_generation_config_never_reuses_shared_keyring(
    monkeypatch, section, backend
):
    import importlib

    module = importlib.import_module(
        "tldw_chatbook."
        + ("Image_Generation" if section == "image_generation" else "Video_Generation")
        + ".config"
    )
    reads = []
    for variable in module._SECRETS[backend][1]:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(
        module, "_keyring_get", lambda name: reads.append(name) or "peer-secret"
    )
    assert module._resolve_secret(backend, {})[1] == "peer-secret"
    reads.clear()
    sanitized = sanitize_config({section: {backend: {"api_key": "removed"}}})
    assert module._resolve_secret(backend, sanitized[section][backend])[1] is None
    assert reads == []


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_unprocessed_sidecars_refuse_credential_completeness(tmp_path, suffix):
    staging, path = config_file(tmp_path, {"api_key": "keep"})
    path.with_name(path.name + suffix).write_text("sidecar-secret")
    assert process_credentials(
        staging, inventory(path), mode="exclude", encrypted=False
    )
    assert "keep" in path.read_text()


def test_sqlite_encrypted_values_require_independent_unlock(tmp_path, monkeypatch):
    from Tests.Backup_Recovery.test_sqlite_validation import research_candidate
    from tldw_chatbook import config
    from tldw_chatbook.Utils.config_encryption import ConfigEncryption

    staging = tmp_path / "stage"
    staging.mkdir(mode=0o700)
    _, path = research_candidate(staging)
    path.chmod(0o600)
    value = ConfigEncryption().encrypt_value("sqlite-owned-secret", "correct")
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "UPDATE research_runs SET provider_overrides_json=?",
            (json.dumps({"api_key": value}),),
        )
        db.commit()
    before = path.read_bytes()
    monkeypatch.setattr(config, "get_encryption_password", lambda: None)
    issues = process_credentials(
        staging, inventory(path, "research.local"), mode="include", encrypted=True
    )
    assert any("unlock_required" in issue for issue in issues)
    assert path.read_bytes() == before
    assert (
        "sqlite-owned-secret" not in (staging / "credential-recovery.json").read_text()
    )


@pytest.mark.parametrize("value", ["revoked-token-fixture", "expired-token-fixture"])
def test_capture_does_not_claim_remote_token_validity(keyring_capture, value):
    staging, path, store, _ = keyring_capture
    store.set_secret("shared-peer", "api_key", value)
    assert (
        process_credentials(
            staging, inventory(path, "mcp.targets"), mode="include", encrypted=True
        )
        == ()
    )
    records = json.loads((staging / "credential-recovery.json").read_text())["records"]
    assert records[0]["value"] == value
    assert "valid" not in records[0]


def test_exclusion_marks_absent_generation_sections(tmp_path):
    staging, path = config_file(tmp_path, {})
    assert (
        process_credentials(staging, inventory(path), mode="exclude", encrypted=False)
        == ()
    )
    data = toml.loads(path.read_text())
    assert (
        data["image_generation"]["openrouter"]["auth_reference"]
        == "recovery:setup_required"
    )
    assert (
        data["video_generation"]["minimax"]["auth_reference"]
        == "recovery:setup_required"
    )


def test_unrecognized_mcp_launch_credentials_refuse_excluded_completeness(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir(mode=0o700)
    path = staging / "mcp.json"
    path.write_text(
        json.dumps(
            {
                "profiles": [
                    {
                        "command": "custom-server",
                        "args": ["--opaque", "synthetic-connection-secret"],
                    }
                ]
            }
        )
    )
    path.chmod(0o600)
    before = path.read_bytes()
    assert process_credentials(
        staging, inventory(path, "mcp.local"), mode="exclude", encrypted=False
    )
    assert path.read_bytes() == before


@pytest.fixture(autouse=True)
def no_real_keyring(monkeypatch):
    """All credential tests use synthetic stores, including optional fixed slots."""
    backend = SimpleNamespace(get_password=lambda *args: None)
    monkeypatch.setattr(
        credentials,
        "_credential_store",
        lambda: SimpleNamespace(
            _keyring=backend,
            get_scoped_secret=lambda scope: None,
        ),
    )


def test_generation_keyring_only_without_config_subsections(tmp_path, monkeypatch):
    staging, path = config_file(tmp_path, {})
    reads = []

    def get(service, username):
        reads.append((service, username))
        return "synthetic-keyring-only" if username == "minimax" else None

    monkeypatch.setattr(
        credentials,
        "_credential_store",
        lambda: SimpleNamespace(
            _keyring=SimpleNamespace(get_password=get),
        ),
    )
    issues = process_credentials(
        staging, inventory(path), mode="include", encrypted=True
    )
    records = json.loads((staging / "credential-recovery.json").read_text())["records"]
    assert any(row.get("value") == "synthetic-keyring-only" for row in records)
    assert any("manual_recovery" in issue for issue in issues)
    assert ("tldw_chatbook_videogen", "minimax") in reads


@pytest.mark.parametrize("method", ["load_key", "provision_key"])
def test_excluded_citation_reference_never_reads_or_provisions_key(method):
    from tldw_chatbook.Chat.citation_trace_identity import (
        CitationFingerprintKeyUnavailable,
        KeyringCitationFingerprintKeyProvider,
    )

    provider = KeyringCitationFingerprintKeyProvider()
    provider._secure_backend = lambda: pytest.fail("excluded key reached backend")
    with pytest.raises(CitationFingerprintKeyUnavailable):
        getattr(provider, method)("recovery:setup_required")


@pytest.mark.parametrize("mode", ["exclude", "include", "rollback"])
def test_skill_trust_bytes_are_retained_with_explicit_key_cache_coverage(
    tmp_path, monkeypatch, mode
):
    from tldw_chatbook.Backup_Recovery.models import FileMetadata

    staging, path = config_file(tmp_path, {})
    path = staging / "snapshot.enc"
    path.write_bytes(b"synthetic-encrypted-trust")
    path.chmod(0o600)
    item = StorageItem(
        "skills",
        "profile:p:skills:trust",
        path,
        "included",
        (),
        metadata=FileMetadata(
            1, "skills", "trust/snapshots/old.enc", None, "file", 0o600, 0, "private"
        ),
    )
    monkeypatch.setattr(
        credentials, "_credential_store", lambda: pytest.fail("trust keyring read")
    )
    issues = process_credentials(
        staging,
        Inventory((item,), True, "scope", ()),
        mode=mode,
        encrypted=mode != "exclude",
    )
    assert issues == (
        ()
        if mode == "exclude"
        else ("credential_skill_trust_manual_unlock_required:" + item.logical_id,)
    )
    assert path.read_bytes() == b"synthetic-encrypted-trust"


@pytest.mark.parametrize("mode", ["exclude", "include", "invalid", "unused", "lost"])
def test_citation_credential_policy_uses_real_staged_identity(tmp_path, mode):
    """The database names a key from the start; the app makes one at its first use."""
    from Tests.Backup_Recovery.test_home_citation_retirement import _run

    _run(
        tmp_path,
        mode,
        "citation",
        script=r"""
import base64, json, sqlite3, sys
from pathlib import Path
from contextlib import closing
from types import SimpleNamespace
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Backup_Recovery import credentials
from tldw_chatbook.Backup_Recovery.models import Inventory, StorageItem
root=Path.home()/'stage'; root.mkdir(mode=0o700)
path=root/'notes.db'
db=CharactersRAGDB(path, client_id='test'); db.close_connection(); path.chmod(0o600)
mode=sys.argv[1]
with closing(sqlite3.connect(path)) as conn:
    conn.execute("UPDATE rag_identity_context SET fingerprint_key_id='synthetic-citation-key'")
    if mode=='lost':
        conn.execute("INSERT INTO rag_payload_tombstones VALUES('p','n','i','s','r','v','2026','2027')")
    conn.commit()
reads=[]
def get(service, key):
    reads.append((service,key))
    if mode=='exclude': raise AssertionError('excluded key read')
    if mode in ('unused','lost'): return None
    return 'invalid-base64' if mode=='invalid' else base64.b64encode(b'k'*32).decode()
credentials._credential_store=lambda: SimpleNamespace(_keyring=SimpleNamespace(get_password=get))
inv=Inventory((StorageItem('db.chachanotes.primary','profile:p:notes',path,'included',()),), True,'scope',())
issues=credentials.process_credentials(root,inv,mode='exclude' if mode=='exclude' else 'include',encrypted=mode!='exclude')
if mode=='exclude':
    assert not issues, issues
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute('SELECT fingerprint_key_id FROM rag_identity_context').fetchone()[0]=='recovery:setup_required'
    assert b'synthetic-citation-key' not in path.read_bytes()
    assert not reads
elif mode=='unused':
    assert not issues, issues
elif mode=='lost':
    assert [issue.partition(':')[0] for issue in issues]==['credential_missing'], issues
else:
    records=json.loads((root/'credential-recovery.json').read_text())['records']
    selected=[r for r in records if r['kind']=='citation']
    assert len(selected)==1, records
    assert reads==[('tldw_chatbook.citation-provenance.v1','synthetic-citation-key')]
    assert selected[0]['status']==('unreadable' if mode=='invalid' else 'captured')
    if mode=='include':
        before=list(reads)
        plan=credentials.plan_credential_scopes(root)
        assert credentials.restore_credential_values(root,plan)
        assert reads==before
print('retired and reopened')
""",
    )


@pytest.mark.parametrize("mode", ["exclude", "include"])
@pytest.mark.parametrize("shared_group", [None, "forged-semantic-tag"])
def test_known_rag_profile_credentials_use_typed_config_policy(
    tmp_path, mode, shared_group
):
    from tldw_chatbook.Backup_Recovery.models import FileMetadata

    staging, _unused = config_file(tmp_path, {})
    path = staging / "profile.json"
    path.write_text(
        json.dumps(
            {
                "name": "research",
                "rag_config": {"embedding": {"api_key": "synthetic-rag-secret"}},
            }
        )
    )
    path.chmod(0o600)
    item = StorageItem(
        "rag.definitions",
        "profile:p:rag",
        path,
        "included",
        (),
        shared_group=shared_group,
        metadata=FileMetadata(
            1, "rag", "profile.json", None, "file", 0o600, 0, "private"
        ),
    )
    assert not process_credentials(
        staging,
        Inventory((item,), True, "scope", ()),
        mode=mode,
        encrypted=mode == "include",
    )
    assert ("synthetic-rag-secret" in path.read_text()) == (mode == "include")


@pytest.mark.parametrize(
    "relative", ["", "experiments/run.json", "custom_profiles.json", "other.json"]
)
def test_unqualified_rag_definition_is_explicit_credential_coverage(tmp_path, relative):
    from tldw_chatbook.Backup_Recovery.models import FileMetadata

    staging, path = config_file(tmp_path, {})
    path.write_text('{"provider":{"api_key":"synthetic-unknown"}}')
    item = StorageItem(
        "rag.definitions",
        "profile:p:rag:unknown",
        path,
        "included",
        (),
        shared_group="rag-definitions:profiles",
        metadata=FileMetadata(1, "rag", relative, None, "file", 0o600, 0, "private"),
    )
    issues = process_credentials(
        staging, Inventory((item,), True, "scope", ()), mode="exclude", encrypted=False
    )
    assert issues == (
        "credential_rag_definition_format_unsupported:profile:p:rag:unknown",
    )
    assert "synthetic-unknown" in path.read_text()


@pytest.mark.parametrize("mode", ["exclude", "include"])
def test_shared_citation_payloads_apply_identical_credential_policy(tmp_path, mode):
    from Tests.Backup_Recovery.test_home_citation_retirement import _run

    _run(
        tmp_path,
        mode,
        "aliases",
        script=r"""
import base64, json, shutil, sqlite3, sys
from pathlib import Path
from contextlib import closing
from types import SimpleNamespace
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Backup_Recovery import credentials
from tldw_chatbook.Backup_Recovery.models import Inventory, StorageItem
root=Path.home()/'stage'; root.mkdir(mode=0o700)
source=root/'notes.db'
db=CharactersRAGDB(source,client_id='test'); db.close_connection(); source.chmod(0o600)
with closing(sqlite3.connect(source)) as conn:
    conn.execute("UPDATE rag_identity_context SET fingerprint_key_id='synthetic-shared-citation'")
    conn.commit()
owners=['db.chachanotes.primary','chat.attachments','study.local','quiz.local','notes.sync_bindings']
paths=[source]
for index in range(1,len(owners)):
    path=root/f'alias{index}.db'; shutil.copyfile(source,path);path.chmod(0o600);paths.append(path)
items=tuple(StorageItem(owner,'profile:p:'+owner,path,'included',(),shared_group='shared:chachanotes:profile:p') for owner,path in zip(owners,paths))
credentials._credential_store=lambda: SimpleNamespace(_keyring=SimpleNamespace(get_password=lambda *args:base64.b64encode(b'x'*32).decode()))
mode=sys.argv[1]
issues=credentials.process_credentials(root,Inventory(items,True,'scope',()),mode=mode,encrypted=mode=='include')
assert not issues if mode=='exclude' else all('manual_recovery' in issue for issue in issues),issues
payloads=[path.read_bytes() for path in paths]
assert all(payload==payloads[0] for payload in payloads)
if mode=='exclude':
    assert all(b'synthetic-shared-citation' not in payload for payload in payloads)
else:
    records=json.loads((root/'credential-recovery.json').read_text())['records']
    assert {record['file'] for record in records if record['kind']=='citation'}=={path.name for path in paths}
print('retired and reopened')
""",
    )


def test_native_capture_snapshot_is_self_contained_without_changing_source_wal(
    tmp_path, monkeypatch
):
    from Tests.Backup_Recovery.test_core_owners import application_authority
    from tldw_chatbook.DB.private_sqlite import copy_private_sqlite

    source = tmp_path / "source.sqlite"
    with closing(sqlite3.connect(source)) as connection:
        assert connection.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        connection.execute("CREATE TABLE retained(value TEXT)")
        connection.execute("INSERT INTO retained VALUES ('retained')")
        connection.commit()
    source.chmod(0o600)
    before = source.read_bytes()
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    candidate = stage / "candidate.sqlite"
    authority = application_authority(tmp_path, source, monkeypatch)
    with (
        authority.maintenance(("core", "bootstrap.unbound"), 1) as session,
        session.capture_scope((source,), stage),
    ):
        copy_private_sqlite("recovery.core.chachanotes", source, candidate)
        with closing(
            sqlite3.connect(candidate.as_uri() + "?mode=ro", uri=True)
        ) as connection:
            assert connection.execute("PRAGMA journal_mode").fetchone() == ("delete",)
            assert connection.execute("SELECT value FROM retained").fetchall() == [
                ("retained",)
            ]
        assert not any(
            candidate.with_name(candidate.name + suffix).exists()
            for suffix in ("-wal", "-shm", "-journal")
        )
    assert source.read_bytes() == before
    assert before[18:20] == b"\x02\x02"


# TASK-40134: the Personal Context profile key as a credential record. The
# keyring is the in-process SecureKeyring dict from the Personal Context tests,
# reached only through a patched credential store; nothing touches the OS keyring.


def _personal_context_stage(tmp_path, backend):
    import shutil

    from Tests.Architecture.test_backup_owner_inventory import _device_only_record
    from tldw_chatbook.Personal_Context.key_protector import KeyringProfileKeyProtector
    from tldw_chatbook.Personal_Context.repository import PersonalContextRepository
    from tldw_chatbook.Personal_Context.service import PersonalContextService

    live = tmp_path / "live"
    live.mkdir(mode=0o700)
    source = live / "tldw_chatbook_personal_context.db"
    repository = PersonalContextRepository(
        source, key_protector=KeyringProfileKeyProtector(backend)
    )
    PersonalContextService(repository).create_profile()
    repository.commit_record_version(
        _device_only_record(repository), expected_version_id=None
    )
    staging = tmp_path / "stage"
    staging.mkdir(mode=0o700)
    staged = staging / source.name
    shutil.copyfile(source, staged)
    staged.chmod(0o600)
    with closing(sqlite3.connect(staged)) as connection:
        (account,) = connection.execute("SELECT key_account FROM profile_meta").fetchone()
    item = StorageItem(
        "personal_context.repository",
        "profile:p:personal_context.repository",
        staged,
        "included",
        (),
    )
    return staging, staged, account, Inventory((item,), True, "scope", ())


@pytest.mark.parametrize("key", ["matching", "other_database"])
def test_included_profile_key_is_recorded_only_once_it_opens_the_captured_copy(
    tmp_path, monkeypatch, key
):
    """AC#3: include mode records the key as a ``personal_context`` record after it
    authenticates the captured copy; a different key with the same key_version
    under that account is never written."""
    import hashlib

    from Tests.Personal_Context.test_key_protector import SecureKeyring
    from tldw_chatbook.Personal_Context.key_protector import (
        KeyringProfileKeyProtector,
        ProfileKeyMaterial,
    )

    backend = SecureKeyring()
    staging, staged, account, inv = _personal_context_stage(tmp_path, backend)
    entry = ("tldw_chatbook.personal_context", account)
    if key == "other_database":
        KeyringProfileKeyProtector(backend).replace(
            account, ProfileKeyMaterial(b"o" * 32, b"p" * 32)
        )
    stored = backend.values[entry]
    before = hashlib.sha256(staged.read_bytes()).hexdigest()
    monkeypatch.setattr(
        credentials, "_credential_store", lambda: SimpleNamespace(_keyring=backend)
    )

    issues = process_credentials(staging, inv, mode="include", encrypted=True)

    records = json.loads((staging / "credential-recovery.json").read_text())["records"]
    (record,) = [row for row in records if row["kind"] == "personal_context"]
    assert (record["service"], record["username"], record["remappable"]) == (
        "tldw_chatbook.personal_context",
        account,
        False,
    )
    link_keys = "credential_personal_context_link_keys_excluded:" + inv.items[0].logical_id
    if key == "matching":
        assert record["status"] == "captured" and record["value"] == stored
        assert set(issues) == {
            "credential_manual_recovery_required:" + record["id"],
            link_keys,
        }
        assert [row["id"] for row in credentials._material(staging)] == [record["id"]]
        plan = plan_credential_scopes(staging)
        assert json.loads(plan[record["id"]])["action"] == "retain"
    else:
        assert record["status"] == "unreadable" and "value" not in record
        assert set(issues) == {"credential_unreadable:" + record["id"], link_keys}
    assert hashlib.sha256(staged.read_bytes()).hexdigest() == before
    assert backend.values[entry] == stored


@pytest.mark.parametrize("reference", ["named", "empty"])
def test_profile_key_reference_survives_exclusion_and_empty_carries_no_key(
    tmp_path, monkeypatch, reference
):
    """AC#4: exclude mode reads no key and keeps the database byte-for-byte, its
    reference included; an empty reference carries no key record in any mode."""
    import hashlib

    from Tests.Personal_Context.test_key_protector import SecureKeyring

    backend = SecureKeyring()
    staging, staged, account, inv = _personal_context_stage(tmp_path, backend)
    if reference == "empty":
        with closing(sqlite3.connect(staged)) as connection, connection:
            connection.execute("UPDATE profile_meta SET key_account = ''")
    before = staged.read_bytes()
    monkeypatch.setattr(
        credentials,
        "_credential_store",
        lambda: pytest.fail("exclude mode read the Personal Context key"),
    )

    assert process_credentials(staging, inv, mode="exclude", encrypted=False) == ()
    assert staged.read_bytes() == before
    assert not (staging / "credential-recovery.json").exists()
    with closing(sqlite3.connect(staged)) as connection:
        assert connection.execute("SELECT key_account FROM profile_meta").fetchone() == (
            account if reference == "named" else "",
        )
    if reference == "empty":
        monkeypatch.setattr(
            credentials, "_credential_store", lambda: SimpleNamespace(_keyring=backend)
        )
        process_credentials(staging, inv, mode="include", encrypted=True)
        records = json.loads((staging / "credential-recovery.json").read_text())
        assert not [r for r in records["records"] if r["kind"] == "personal_context"]
        assert hashlib.sha256(staged.read_bytes()).digest() == hashlib.sha256(
            before
        ).digest()


# TASK-40135: a replace restore installs an authenticated key into a new account,
# or leaves the marker. The keyring is the in-process SecureKeyring dict.


def _tables(path):
    """Every row of every table, with ``profile_meta.key_account`` left out."""
    with closing(sqlite3.connect(path)) as connection:
        names = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_schema WHERE type='table' ORDER BY name"
            )
        ]
        dump = {}
        for name in names:
            cursor = connection.execute(f'SELECT * FROM "{name}"')  # nosec B608 - catalog names
            columns = [column[0] for column in cursor.description]
            dump[name] = sorted(
                tuple(
                    value
                    for column, value in zip(columns, row)
                    if (name, column) != ("profile_meta", "key_account")
                )
                for row in cursor
            )
        return dump


def _restore_case(tmp_path, monkeypatch, source):
    """A staged archived copy, its record value, a target path, and the store."""
    from Tests.Personal_Context.test_key_protector import SecureKeyring

    backend = SecureKeyring()
    staging, staged, account, _inv = _personal_context_stage(tmp_path, backend)
    record = backend.values[("tldw_chatbook.personal_context", account)]
    target = tmp_path / "target" / "tldw_chatbook_personal_context.db"
    if source == "record":
        backend.values.clear()  # another device: the record is the only key
    elif source == "legacy":
        legacy = "personal-context:" + hashlib.sha256(
            os.fsencode(str(target.absolute()))
        ).hexdigest()
        backend.values = {("tldw_chatbook.personal_context", legacy): record}
        with closing(sqlite3.connect(staged)) as connection, connection:
            connection.execute("UPDATE profile_meta SET key_account = ''")
    monkeypatch.setattr(
        credentials, "_credential_store", lambda: SimpleNamespace(_keyring=backend)
    )
    return staged, record, target, backend


def _publish(staged, target):
    import shutil

    target.parent.mkdir(mode=0o700, exist_ok=True)
    shutil.copyfile(staged, target)
    target.chmod(0o600)


def _open_restored(staged, target, backend):
    from tldw_chatbook.Personal_Context.key_protector import KeyringProfileKeyProtector
    from tldw_chatbook.Personal_Context.repository import PersonalContextRepository

    _publish(staged, target)
    return PersonalContextRepository(
        target, key_protector=KeyringProfileKeyProtector(backend)
    )


_KEY = "profile:p:personal_context.repository"


def _stamp(staged, target, *, record=None, planned, account="personal-context:recovery_" + "a" * 32):
    from tldw_chatbook.Personal_Context import recovery

    recovery.stamp_restored_key(
        staged, record_value=record, target=target, logical_id=_KEY,
        planned=planned, account=account,
    )
    return account


@pytest.mark.parametrize("source", ["record", "named", "legacy"])
def test_restore_names_a_new_account_for_an_authenticated_key(
    tmp_path, monkeypatch, source
):
    """TASK-40135 AC#2-4: with a key that authenticates the copy (the archive's
    record, the account the copy names on this device, or the target path's
    legacy account), staging names a new, unused account and writes nothing to
    the keyring; only ``key_account`` changes, and the key it found opens it."""
    from tldw_chatbook.Personal_Context import recovery
    from tldw_chatbook.Personal_Context.key_protector import (
        KeyringProfileKeyProtector,
        decode_keyring_material,
    )

    staged, record, target, backend = _restore_case(tmp_path, monkeypatch, source)
    before, rows = dict(backend.values), _tables(staged)

    account = _stamp(
        staged, target, record=record if source == "record" else None,
        planned=recovery.RESTORE_READABLE + ":" + _KEY,
    )

    assert backend.values == before
    assert _tables(staged) == rows
    with closing(sqlite3.connect(staged)) as connection:
        assert connection.execute("SELECT key_account FROM profile_meta").fetchone() == (
            account,
        )
    KeyringProfileKeyProtector(backend).install(account, decode_keyring_material(record))
    repository = _open_restored(staged, target, backend)
    assert [row.record_id for row in repository.list_records()] == ["record-device-only"]
    assert recovery.verify_restored_key(target) is None


def test_restore_never_names_an_account_already_in_use(tmp_path, monkeypatch):
    """TASK-40135 AC#2 (ADR-126 decision 8): an occupied fresh name refuses."""
    from tldw_chatbook.Personal_Context import recovery

    staged, record, target, backend = _restore_case(tmp_path, monkeypatch, "named")
    account = "personal-context:recovery_" + "b" * 32
    backend.values[("tldw_chatbook.personal_context", account)] = record
    data, before = staged.read_bytes(), dict(backend.values)
    with pytest.raises(ValueError, match="personal_context_key_account_in_use"):
        _stamp(staged, target, planned=recovery.RESTORE_READABLE + ":" + _KEY,
               account=account)
    assert staged.read_bytes() == data and backend.values == before


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("no_key", "personal_context_key_not_in_backup"),
        ("other_key", "personal_context_key_not_in_backup"),
        ("no_keyring", "personal_context_key_install_unavailable"),
    ],
)
def test_restore_without_an_authenticating_key_leaves_the_marker(
    tmp_path, monkeypatch, case, reason
):
    """TASK-40135 AC#3: nothing authenticates, or no secure keyring: the copy names
    the marker, no keyring entry changes, every other row stays, and it is locked."""
    from tldw_chatbook.Personal_Context import recovery
    from tldw_chatbook.Personal_Context.key_protector import (
        KeyringProfileKeyProtector,
        ProfileKeyMaterial,
        ProfileLockedError,
    )

    staged, record, target, backend = _restore_case(tmp_path, monkeypatch, "named")
    if case == "other_key":
        (entry,) = backend.values
        KeyringProfileKeyProtector(backend).replace(
            entry[1], ProfileKeyMaterial(b"o" * 32, b"p" * 32)
        )
    if case == "no_key":
        backend.values.clear()
    before, rows = dict(backend.values), _tables(staged)
    if case == "no_keyring":
        from Tests.Personal_Context.test_key_protector import PlaintextKeyring

        monkeypatch.setattr(
            credentials,
            "_credential_store",
            lambda: SimpleNamespace(_keyring=PlaintextKeyring()),
        )

    _stamp(
        staged, target, record=record if case == "no_keyring" else None,
        planned=recovery.RESTORE_LOCKED + ":" + reason + ":" + _KEY,
    )

    assert backend.values == before
    assert _tables(staged) == rows
    with closing(sqlite3.connect(staged)) as connection:
        assert connection.execute("SELECT key_account FROM profile_meta").fetchone() == (
            "recovery:setup_required:" + reason,
        )
    with pytest.raises(ProfileLockedError):
        _open_restored(staged, target, backend).list_records()
    assert backend.values == before


def test_restore_refuses_an_outcome_the_plan_did_not_say(tmp_path, monkeypatch):
    """TASK-40135 AC#10: the plan said readable; a key gone since then refuses
    before any write instead of quietly ending locked."""
    from tldw_chatbook.Personal_Context import recovery

    staged, _record, target, backend = _restore_case(tmp_path, monkeypatch, "named")
    backend.values.clear()
    data = staged.read_bytes()
    with pytest.raises(ValueError, match="personal_context_restore_changed"):
        _stamp(staged, target, planned=recovery.RESTORE_READABLE + ":" + _KEY)
    assert staged.read_bytes() == data and backend.values == {}


def test_failed_verification_removes_only_the_account_the_restore_created(
    tmp_path, monkeypatch
):
    """TASK-40135 AC#6: a published copy its new account cannot open keeps its data;
    only that account goes, and Personal Context is locked."""
    from tldw_chatbook.Personal_Context import recovery
    from tldw_chatbook.Personal_Context.key_protector import (
        KeyringProfileKeyProtector,
        ProfileKeyMaterial,
        ProfileLockedError,
    )

    staged, _record, target, backend = _restore_case(tmp_path, monkeypatch, "named")
    account = _stamp(staged, target, planned=recovery.RESTORE_READABLE + ":" + _KEY)
    KeyringProfileKeyProtector(backend).install(
        account, ProfileKeyMaterial(b"w" * 32, b"x" * 32)
    )  # not the key that opens the copy
    _publish(staged, target)
    others = {
        key: value
        for key, value in backend.values.items()
        if key != ("tldw_chatbook.personal_context", account)
    }
    data = target.read_bytes()

    assert recovery.verify_restored_key(target) == recovery.KEY_UNVERIFIED

    assert backend.values == others
    assert target.read_bytes() == data
    with pytest.raises(ProfileLockedError):
        _open_restored(staged, target, backend).list_records()


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("record", "personal_context_keyring_unavailable"),
        ("device_account", "personal_context_keyring_unavailable"),
        ("neither", "personal_context_key_not_in_backup"),
    ],
)
def test_isolated_restore_marks_the_copy_with_the_case_spec_row_names(
    tmp_path, monkeypatch, case, reason
):
    """TASK-40136 AC#1/#5: an isolated copy has no keyring, so it is always marked
    and nothing is written; ``key_not_in_backup`` only when the archive had no key
    and no account on this device opens the copy."""
    from tldw_chatbook.Personal_Context import recovery

    staged, record, target, backend = _restore_case(tmp_path, monkeypatch, "named")
    if case != "device_account":
        backend.values.clear()
    before, rows = dict(backend.values), _tables(staged)

    recovery.stamp_restored_key(
        staged,
        record_value=record if case == "record" else None,
        target=target,
        logical_id=_KEY,
        planned=recovery.RESTORE_LOCKED + ":" + reason + ":" + _KEY,
        account="personal-context:recovery_" + "c" * 32,
        isolated=True,
    )

    assert backend.values == before and _tables(staged) == rows
    with closing(sqlite3.connect(staged)) as connection:
        assert connection.execute("SELECT key_account FROM profile_meta").fetchone() == (
            "recovery:setup_required:" + reason,
        )


@pytest.mark.parametrize("mode", ["replace", "isolated"])
def test_a_locked_restore_is_acknowledged_before_staging_writes(tmp_path, mode):
    """TASK-40136 AC#4: each case that will leave Personal Context locked needs
    its acknowledgement; without it staging refuses before writing anything."""
    from threading import Event

    from Tests.Backup_Recovery.test_restore_data_groups import _personal_context_archive
    from tldw_chatbook.Backup_Recovery.capture import CaptureReviewRequired
    from tldw_chatbook.Backup_Recovery.restore_plan import RestorePlan
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    archive = _personal_context_archive(tmp_path, b"x")
    issue = (
        "personal_context_restore_locked:personal_context_key_not_in_backup:" + _KEY
    )
    plan = RestorePlan(archive.digest, mode, (), (), (), "", issues=(issue,))
    work = tmp_path / "work"
    with pytest.raises(CaptureReviewRequired) as refused:
        stage_restore(archive, plan, work, Event())
    assert refused.value.issues == ("credential_" + issue,)
    assert not work.exists()


def test_a_keyring_that_does_not_answer_is_never_no_key(tmp_path, monkeypatch):
    """TASK-40135/40136: a failed keyring read refuses the restore step instead of
    planning a lock, and a failed read after publication keeps the new entry."""
    from tldw_chatbook.Personal_Context import recovery

    staged, _record, target, backend = _restore_case(tmp_path, monkeypatch, "named")
    account = _stamp(staged, target, planned=recovery.RESTORE_READABLE + ":" + _KEY)
    from tldw_chatbook.Personal_Context.key_protector import (
        KeyringProfileKeyProtector,
        decode_keyring_material,
    )

    KeyringProfileKeyProtector(backend).install(
        account, decode_keyring_material(_record)
    )
    _publish(staged, target)
    before, data = dict(backend.values), staged.read_bytes()

    def silent(*_args):
        raise RuntimeError("keyring did not answer")

    monkeypatch.setattr(backend, "get_password", silent)
    with pytest.raises(ValueError, match="^personal_context_keyring_read_failed$"):
        _stamp(staged, target, planned=recovery.RESTORE_READABLE + ":" + _KEY,
               account="personal-context:recovery_" + "e" * 32)
    assert recovery.verify_restored_key(target) == recovery.KEY_CHECK_UNAVAILABLE
    assert backend.values == before and staged.read_bytes() == data


@pytest.mark.parametrize("cause", ["no_secure_keyring", "read_error"])
def test_a_key_check_that_cannot_tell_keeps_the_entry(tmp_path, monkeypatch, cause):
    """TASK-40135 AC#6 (review r14pccA): only a definite authentication failure
    deletes the restore's account; "could not check" keeps it and says so."""
    from tldw_chatbook.Personal_Context import recovery
    from tldw_chatbook.Personal_Context.key_protector import (
        KeyringProfileKeyProtector,
        decode_keyring_material,
    )
    from tldw_chatbook.Personal_Context.repository import PersonalContextRepository

    staged, record, target, backend = _restore_case(tmp_path, monkeypatch, "named")
    account = _stamp(staged, target, planned=recovery.RESTORE_READABLE + ":" + _KEY)
    KeyringProfileKeyProtector(backend).install(account, decode_keyring_material(record))
    _publish(staged, target)
    before = dict(backend.values)
    if cause == "no_secure_keyring":
        from Tests.Personal_Context.test_key_protector import PlaintextKeyring

        monkeypatch.setattr(
            credentials,
            "_credential_store",
            lambda: SimpleNamespace(_keyring=PlaintextKeyring()),
        )
    else:

        def unreadable(self, connection, keys):
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(PersonalContextRepository, "_authenticate_keys", unreadable)

    assert recovery.verify_restored_key(target) == recovery.KEY_CHECK_UNAVAILABLE
    assert backend.values == before


@pytest.mark.parametrize(
    "code",
    [
        "personal_context_restore_changed",
        "personal_context_key_account_in_use",
        "personal_context_key_install_failed",
        "personal_context_validation_unavailable",
        "personal_context_keyring_read_failed",
        "personal_context_key_check_unavailable",
    ],
)
def test_personal_context_restore_refusals_are_named(code):
    """TASK-40135 (review r14pccA): each refusal reaches the user by name."""
    from tldw_chatbook.Backup_Recovery import recovery_service

    assert recovery_service.issue_code(ValueError(code)) == code
    assert recovery_service.issue_message(code) != recovery_service.issue_message(
        "an_unknown_code"
    )
