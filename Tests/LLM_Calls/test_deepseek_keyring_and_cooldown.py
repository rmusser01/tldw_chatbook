"""Tests for TASK-48304: DeepSeek auto-refresh, cache usage, keyring default, and cooldown failover."""

from __future__ import annotations

import pytest

from tldw_chatbook.Chat.provider_usage import ProviderUsage
from tldw_chatbook.LLM_Calls import provider_credentials_and_cooldown as creds
from tldw_chatbook.LLM_Provider_Catalog.model_catalog_settings import (
    AUTO_REFRESH_PROVIDER_LIST_KEYS,
)
from tldw_chatbook.provider_registry import DEEPSEEK


def test_deepseek_auto_refresh_enabled_in_registry_and_catalog_settings():
    assert DEEPSEEK.auto_refresh is True
    assert "DeepSeek" in AUTO_REFRESH_PROVIDER_LIST_KEYS


def test_deepseek_top_level_prompt_cache_hit_tokens_normalized_disjointly():
    # DeepSeek real wire shape: prompt_tokens = hit + miss, no prompt_tokens_details
    usage = ProviderUsage.from_provider_payload(
        {
            "prompt_tokens": 1200,
            "completion_tokens": 150,
            "prompt_cache_hit_tokens": 900,
            "prompt_cache_miss_tokens": 300,
        },
        provider="deepseek",
        model="deepseek-chat",
    )
    assert usage is not None
    assert usage.cache_read == 900
    assert usage.uncached_input == 300
    assert usage.output == 150
    assert usage.total_tokens == 1350

    # Nested prompt_tokens_details.cached_tokens still wins when both exist
    nested = ProviderUsage.from_provider_payload(
        {
            "prompt_tokens": 1000,
            "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 400},
            "prompt_cache_hit_tokens": 999,
        },
        provider="openai",
        model="gpt-5",
    )
    assert nested is not None
    assert nested.cache_read == 400
    assert nested.uncached_input == 600


def test_provider_api_key_defaults_to_keyring_and_preserves_env_precedence():
    kr = creds.InMemoryProviderKeyring()
    saved = creds.save_provider_api_key("DeepSeek", "sk-ds-secret-1", keyring_backend=kr)
    assert saved.storage == "keyring"
    assert saved.config_value == "keyring:deepseek"
    assert "sk-ds-secret-1" not in saved.config_value

    # Resolves from keyring when no env var set
    val, src = creds.resolve_provider_credential(
        "deepseek",
        env_var_names=("DEEPSEEK_API_KEY",),
        config_value=saved.config_value,
        env={},
        keyring_backend=kr,
    )
    assert val == "sk-ds-secret-1"
    assert src == "keyring"

    # Env var ALWAYS takes precedence over keyring and config
    val_env, src_env = creds.resolve_provider_credential(
        "deepseek",
        env_var_names=("DEEPSEEK_API_KEY",),
        config_value=saved.config_value,
        env={"DEEPSEEK_API_KEY": "sk-ds-env-override"},
        keyring_backend=kr,
    )
    assert val_env == "sk-ds-env-override"
    assert src_env == "env:DEEPSEEK_API_KEY"

    # Deleting removes from keyring
    assert creds.delete_provider_api_key("deepseek", keyring_backend=kr) is True
    val_after, src_after = creds.resolve_provider_credential(
        "deepseek",
        config_value=saved.config_value,
        env={},
        keyring_backend=kr,
    )
    assert val_after is None
    assert src_after == "missing"


def test_provider_api_key_refuses_silent_plaintext_downgrade_without_opt_in():
    class _BrokenKeyring:
        pass

    with pytest.raises(creds.ProviderKeyringUnavailableError):
        creds.save_provider_api_key(
            "deepseek", "sk-ds-secret", keyring_backend=_BrokenKeyring()
        )

    opted_in = creds.save_provider_api_key(
        "deepseek",
        "sk-ds-secret",
        keyring_backend=_BrokenKeyring(),
        allow_plaintext_fallback=True,
    )
    assert opted_in.storage == "plaintext_opt_in"
    assert opted_in.config_value == "sk-ds-secret"


def test_route_cooldown_registry_rotates_on_429_and_quota_exhaustion():
    reg = creds.RouteCooldownRegistry(
        rate_limit_base_seconds=30.0,
        rate_limit_max_seconds=120.0,
        quota_cooldown_seconds=600.0,
    )
    routes = ("anthropic:oauth", "tldw_server:anthropic", "anthropic:direct-2")
    assert reg.select_ready_route(routes, now=100.0) == "anthropic:oauth"

    # First route hits 429 -> rotates to second route
    s1 = reg.record_rate_limit("anthropic:oauth", now=100.0)
    assert s1.available_at == 130.0
    assert reg.select_ready_route(routes, now=110.0) == "tldw_server:anthropic"

    # Second route hits quota exhaustion -> rotates to third route
    s2 = reg.record_quota_exhausted("tldw_server:anthropic", now=110.0)
    assert s2.available_at == 710.0
    assert reg.select_ready_route(routes, now=115.0) == "anthropic:direct-2"

    # Third route also rate-limited with Retry-After=5s -> soonest route reported cleanly
    reg.record_rate_limit("anthropic:direct-2", retry_after_seconds=5.0, now=115.0)
    assert reg.select_ready_route(routes, now=116.0) is None
    best, wait = reg.next_ready_route_with_wait(routes, now=116.0)
    assert best == "anthropic:direct-2"
    assert wait == pytest.approx(4.0)

    # Once cooldown elapses, route is ready again; success clears failure counter
    assert reg.select_ready_route(routes, now=131.0) == "anthropic:oauth"
    reg.record_success("anthropic:oauth")
    assert reg.remaining_cooldown_seconds("anthropic:oauth", now=131.0) == 0.0


def test_deepseek_base_url_discovery_supported_and_cache_miss_only_usage_normalized():
    from tldw_chatbook.LLM_Provider_Catalog.openai_compatible_model_discovery import (
        supports_openai_compatible_model_discovery,
    )
    from tldw_chatbook.Chat.provider_usage import ProviderUsage

    assert supports_openai_compatible_model_discovery(
        "deepseek", "https://api.deepseek.com"
    ) is True

    miss_only = ProviderUsage.from_provider_payload(
        {"prompt_cache_miss_tokens": 250, "completion_tokens": 40},
        provider="deepseek",
        model="deepseek-chat",
    )
    assert miss_only is not None
    assert miss_only.uncached_input == 250
    assert miss_only.cache_read == 0
    assert miss_only.output == 40


def test_provider_readiness_resolves_keyring_sentinel_and_fallback_respects_cooldown(monkeypatch):
    from tldw_chatbook.Agents.fallback_chain import resolve_fallback_chain
    from tldw_chatbook.Chat.provider_readiness import resolve_provider_credential
    from tldw_chatbook.LLM_Calls import provider_credentials_and_cooldown as pcc

    kr = pcc.InMemoryProviderKeyring()
    pcc.save_provider_api_key("deepseek", "sk-ds-keyring-real", keyring_backend=kr)
    monkeypatch.setattr(pcc, "_resolve_backend", lambda _b=None: kr)

    key, source, _env_var = resolve_provider_credential(
        "deepseek", {"api_key": "keyring:deepseek"}, environ={}
    )
    assert key == "sk-ds-keyring-real"
    assert key != "keyring:deepseek"
    assert source == "config:api_settings.deepseek.api_key"

    reg = pcc.RouteCooldownRegistry()
    reg.record_rate_limit("deepseek", retry_after_seconds=120.0)
    candidates = resolve_fallback_chain(
        ["deepseek", "openai"],
        primary="anthropic",
        is_ready=lambda _p: True,
        cooldown_registry=reg,
    )
    assert candidates[0].provider == "deepseek"
    assert candidates[0].ready is False
    assert "cooling down" in candidates[0].skip_reason
    assert candidates[1].provider == "openai"
    assert candidates[1].ready is True
