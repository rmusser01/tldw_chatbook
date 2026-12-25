"""Unit tests for ready-provider discovery on the Console Get started setup card."""

from __future__ import annotations

from tldw_chatbook.Chat.console_onboarding_state import (
    ConsoleReadyProviderChoice,
    build_console_ready_provider_action,
    configured_ready_other_providers,
    env_keyed_provider_for_recovery,
)
from tldw_chatbook.config import DEFAULT_CONFIG_FROM_TOML

_ANTHROPIC_KEY = "sk-ant-" + "a" * 40
_GOOGLE_KEY = "AIza" + "b" * 35


def test_shipped_template_default_config_reports_no_ready_other_providers() -> None:
    """Untouched template defaults (e.g. llama.cpp/ollama template URLs) must not false-positive."""
    ready = configured_ready_other_providers(
        DEFAULT_CONFIG_FROM_TOML, "openai", environ={}
    )
    assert ready == ()


def test_configured_cloud_and_custom_local_providers_are_detected() -> None:
    config = {
        "chat_defaults": {"provider": "openai", "model": "gpt-4.1"},
        "api_settings": {
            "openai": {"api_key": ""},
            "anthropic": {"api_key": _ANTHROPIC_KEY, "model": "claude-sonnet-4"},
            "google": {"api_key": _GOOGLE_KEY, "model": "gemini-2.5-flash"},
            "ollama": {
                "api_url": "http://127.0.0.1:11434",
                "model": "qwen2.5-coder:14b",
            },
            "llama_cpp": {
                "api_url": "http://127.0.0.1:9099",
                "model": "qwen3-8b",
            },
        },
        "custom_endpoints": {
            "local-proxy": {
                "display_name": "Local Proxy",
                "family": "openai_compatible",
                "base_url": "http://127.0.0.1:8010/v1",
                "models": ["proxy-model"],
            }
        },
    }
    ready = configured_ready_other_providers(config, "openai", environ={})
    keys = [choice.provider_key for choice in ready]
    assert "anthropic" in keys
    assert "google" in keys
    assert "ollama" in keys
    assert "llama_cpp" in keys
    assert "custom-ep:local-proxy" in keys
    assert "openai" not in keys


def test_shipped_local_provider_table_is_ignored_when_unmodified() -> None:
    config = {
        "chat_defaults": {"provider": "openai"},
        "api_settings": {
            "openai": {"api_key": ""},
            "ollama": dict(DEFAULT_CONFIG_FROM_TOML["api_settings"]["ollama"]),
            "llama_cpp": dict(DEFAULT_CONFIG_FROM_TOML["api_settings"]["llama_cpp"]),
        },
    }
    assert configured_ready_other_providers(config, "openai", environ={}) == ()


def test_ready_provider_action_copy_for_single_and_multiple_providers() -> None:
    single = build_console_ready_provider_action(
        (ConsoleReadyProviderChoice("anthropic", "Anthropic"),),
        card_mode="card",
    )
    assert single is not None
    assert single.label == "Switch to Anthropic (Alt+M)"
    assert "Anthropic" in single.tooltip

    multi = build_console_ready_provider_action(
        (
            ConsoleReadyProviderChoice("anthropic", "Anthropic"),
            ConsoleReadyProviderChoice("ollama", "Ollama"),
        ),
        card_mode="card",
    )
    assert multi is not None
    assert multi.label == "Switch to ready provider (Alt+M)"
    assert "Anthropic" in multi.tooltip and "Ollama" in multi.tooltip

    assert build_console_ready_provider_action(single.providers, card_mode="quiet") is None
    assert build_console_ready_provider_action((), card_mode="card") is None


def test_ready_provider_lookup_uses_background_credentials(monkeypatch) -> None:
    from tldw_chatbook.Chat import provider_readiness

    seen: list[dict] = []
    real = provider_readiness.get_provider_readiness

    def recording(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(provider_readiness, "get_provider_readiness", recording)
    configured_ready_other_providers(
        {"api_settings": {"openai": {"api_key": ""}}},
        "openai",
        environ={"ANTHROPIC_API_KEY": _ANTHROPIC_KEY},
    )
    assert seen and all(kwargs.get("background_credentials") is True for kwargs in seen)


def test_env_keyed_provider_recovery_falls_back_to_config_saved_key() -> None:
    config = {
        "chat_defaults": {"provider": "openai"},
        "api_settings": {
            "openai": {"api_key": ""},
            "anthropic": {"api_key": _ANTHROPIC_KEY},
        },
    }
    assert env_keyed_provider_for_recovery(config, "openai", environ={}) == "anthropic"
