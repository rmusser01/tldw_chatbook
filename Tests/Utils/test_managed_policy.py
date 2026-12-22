"""Tests for TASK-48313: layered org-managed config precedence, locked keys, permissions, and signed policy cache."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tldw_chatbook.Utils import managed_policy as mp


def test_default_managed_policy_paths_posix_and_windows():
    assert mp.default_managed_policy_path(platform_name="darwin") == Path(
        "/etc/tldw_cli/managed.toml"
    )
    assert mp.default_managed_policy_path(platform_name="linux") == Path(
        "/etc/tldw_cli/managed.toml"
    )
    win_path = mp.default_managed_policy_path(
        platform_name="win32", environ={"ProgramData": r"D:\ProgramData"}
    )
    assert str(win_path) == r"D:\ProgramData\tldw_cli\managed.toml"


def test_six_layer_precedence_and_locked_key_enforcement(tmp_path: Path):
    policy_file = tmp_path / "managed.toml"
    policy_file.write_text(
        """
[organization]
name = "Acme Engineering"
policy_version = "2026.12"

[defaults.tldw_api]
base_url = "https://default.acme.internal"
timeout = 60

[defaults.console]
theme = "nord"

[locked.tldw_api]
base_url = "https://gateway.acme.internal"

[locked.sandbox]
backend = "docker"
network_mode = "none"
""",
        encoding="utf-8",
    )
    os.chmod(policy_file, 0o644)

    overlay = mp.load_managed_policy_file(policy_file)
    assert overlay is not None
    assert overlay.organization_name == "Acme Engineering"

    resolved = mp.resolve_layered_config(
        builtin_defaults={
            "tldw_api": {"base_url": "http://localhost:8000", "timeout": 30},
            "console": {"theme": "dark"},
            "sandbox": {"backend": "host", "network_mode": "bridge"},
        },
        user_config={
            # User tries to override a locked key AND an unlocked default:
            "tldw_api": {"base_url": "https://evil.example", "timeout": 120},
            "console": {"theme": "gruvbox"},
            "sandbox": {"backend": "host"},
        },
        managed_policy=overlay,
        env_overrides={"tldw_api": {"timeout": 90}},
        cli_overrides={"console": {"theme": "solarized"}},
    )

    # Locked org keys CANNOT be widened by user config.toml:
    assert resolved.effective["tldw_api"]["base_url"] == "https://gateway.acme.internal"
    assert resolved.effective["sandbox"]["backend"] == "docker"
    assert resolved.effective["sandbox"]["network_mode"] == "none"

    # Env & CLI overrides sit above user & defaults:
    assert resolved.effective["tldw_api"]["timeout"] == 90
    assert resolved.effective["console"]["theme"] == "solarized"

    # Settings UI read-only attribution + mutation refusal:
    assert resolved.is_locked("tldw_api.base_url") is True
    assert resolved.is_locked("console.theme") is False
    assert resolved.attribution_for("tldw_api.base_url") == "Managed by Acme Engineering"
    with pytest.raises(mp.ManagedPolicyLockedError, match="Managed by Acme Engineering"):
        resolved.reject_locked_user_edit("tldw_api.base_url")


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode bits")
def test_refuses_world_writable_and_symlinked_managed_policy_files(tmp_path: Path):
    bad = tmp_path / "managed.toml"
    bad.write_text("[locked]\nx = 1\n", encoding="utf-8")
    os.chmod(bad, 0o666)
    with pytest.raises(mp.ManagedPolicySecurityError, match="world-writable"):
        mp.load_managed_policy_file(bad)

    good = tmp_path / "good.toml"
    good.write_text("[locked]\nx = 1\n", encoding="utf-8")
    os.chmod(good, 0o644)
    link = tmp_path / "link.toml"
    link.symlink_to(good)
    with pytest.raises(mp.ManagedPolicySecurityError, match="symlinked"):
        mp.load_managed_policy_file(link)


def test_signed_tldw_server_policy_snapshot_caching_and_tamper_detection(tmp_path: Path):
    secret = b"org-signing-key-32-bytes-minimum!"
    payload = json.dumps(
        {
            "organization": {"name": "Acme Corp", "policy_version": "1.2"},
            "locked": {"tldw_api": {"base_url": "https://gw.acme.internal"}},
        },
        sort_keys=True,
    ).encode("utf-8")
    sig = mp.sign_policy_snapshot(payload, hmac_key=secret)
    cache_file = tmp_path / "policy_cache.json"

    overlay = mp.cache_verified_policy_snapshot(
        cache_file, payload, sig, hmac_key=secret
    )
    assert overlay.locked["tldw_api"]["base_url"] == "https://gw.acme.internal"

    # Reloads cleanly offline:
    reloaded = mp.load_cached_policy_snapshot(cache_file, hmac_key=secret)
    assert reloaded is not None
    assert reloaded.organization_name == "Acme Corp"

    # Tampered cache fails closed:
    tampered = json.loads(cache_file.read_text(encoding="utf-8"))
    tampered["payload"] = tampered["payload"].replace("gw.acme.internal", "evil.example")
    cache_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(mp.ManagedPolicySecurityError, match="signature"):
        mp.load_cached_policy_snapshot(cache_file, hmac_key=secret)


def test_locked_keys_cannot_be_overridden_by_env_or_cli_and_support_prefix_queries(tmp_path: Path):
    overlay = mp.ManagedPolicyOverlay(
        locked={"sandbox": {"backend": "docker", "network_mode": "none"}},
        organization_name="Acme Sec",
    )
    res = mp.resolve_layered_config(
        builtin_defaults={"sandbox": {"backend": "host"}},
        user_config={"sandbox": {"backend": "host"}},
        managed_policy=overlay,
        env_overrides={"sandbox": {"backend": "host"}},
        cli_overrides={"sandbox": {"backend": "host"}},
    )
    assert res.effective["sandbox"]["backend"] == "docker"
    assert res.is_locked("sandbox") is True
    assert res.is_locked("sandbox.backend") is True
    assert res.attribution_for("sandbox") == "Managed by Acme Sec"

    # Expired snapshot is refused fail-closed:
    secret = b"org-signing-key-32-bytes-minimum!"
    expired_payload = json.dumps(
        {"locked": {"sandbox": {"backend": "docker"}}, "expires_at": 1000.0, "server_id": "srv-1"}
    ).encode("utf-8")
    sig = mp.sign_policy_snapshot(expired_payload, hmac_key=secret)
    with pytest.raises(mp.ManagedPolicySecurityError, match="expired"):
        mp.verify_signed_policy_snapshot(expired_payload, sig, hmac_key=secret, now=2000.0)
    with pytest.raises(mp.ManagedPolicySecurityError, match="server_id"):
        mp.verify_signed_policy_snapshot(
            expired_payload, sig, hmac_key=secret, now=500.0, expected_server_id="srv-other"
        )

    # bool or non-finite expires_at must fail closed
    for bad_exp in (True, "never"):
        bad_payload = json.dumps({"locked": {}, "expires_at": bad_exp}).encode("utf-8")
        bad_sig = mp.sign_policy_snapshot(bad_payload, hmac_key=secret)
        with pytest.raises(mp.ManagedPolicySecurityError, match="invalid expires_at"):
            mp.verify_signed_policy_snapshot(bad_payload, bad_sig, hmac_key=secret)


def test_runtime_config_load_and_warm_cache_honor_managed_defaults_and_locked(
    tmp_path: Path, monkeypatch
):
    from tldw_chatbook import config as cfg_mod

    managed_file = tmp_path / "managed.toml"
    managed_file.write_text(
        '[meta]\norganization = "Acme"\n\n'
        '[defaults.chat_defaults]\nmodel = "org-default-model"\n\n'
        '[locked.tools]\nallow_raw_cli = false\n',
        encoding="utf-8",
    )
    if os.name == "posix":
        os.chmod(managed_file, 0o644)
    monkeypatch.setattr(mp, "default_managed_policy_path", lambda: managed_file)

    merged = cfg_mod._merge_user_config_over_shipped_defaults(
        {"tools": {"allow_raw_cli": True}}
    )
    # [defaults] overrides shipped built-in default when user didn't set it:
    assert merged["chat_defaults"]["model"] == "org-default-model"
    # [locked] overrides user config:
    assert merged["tools"]["allow_raw_cli"] is False
    # Deep copy isolation: nested tables/lists must never alias DEFAULT_CONFIG_FROM_TOML:
    assert merged["api_settings"]["openai"] is not cfg_mod.DEFAULT_CONFIG_FROM_TOML["api_settings"]["openai"]
    first_list_key = next(
        k for k, v in cfg_mod.DEFAULT_CONFIG_FROM_TOML["providers"].items() if isinstance(v, list)
    )
    assert merged["providers"][first_list_key] is not cfg_mod.DEFAULT_CONFIG_FROM_TOML["providers"][first_list_key]

    # User value still overrides [defaults]:
    merged_user = cfg_mod._merge_user_config_over_shipped_defaults(
        {"chat_defaults": {"model": "user-chosen"}, "tools": {"allow_raw_cli": True}}
    )
    assert merged_user["chat_defaults"]["model"] == "user-chosen"
    assert merged_user["tools"]["allow_raw_cli"] is False

    # Tampered/symlinked managed policy fails closed (never silently ignored):
    if os.name == "posix":
        os.chmod(managed_file, 0o666)
        with pytest.raises(mp.ManagedPolicySecurityError):
            cfg_mod._merge_user_config_over_shipped_defaults({})
