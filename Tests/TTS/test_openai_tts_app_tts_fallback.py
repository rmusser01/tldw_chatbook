"""The OpenAI TTS backend reads ``[app_tts] OPENAI_API_KEY_fallback`` (TASK-34100.43).

The fallback was read with ``get_cli_setting("app_tts")``. That shape has no
key, so it returns None and ignores the file: the TTS-only fallback had been
dead since 60757e8af2 (2025-07-19). Bringing a credential source back also
brings back its template values. ``resolve_provider_api_key`` accepts
``"sk-..."`` (``DEFAULT_APP_TTS_CONFIG``) and ``"sk-your-api-key"`` (the
2025-07 template) as real keys, so the backend screens them itself.

These tests write a real config file into an isolated ``TLDW_CONFIG_PATH`` and
read it through the real ``get_cli_setting`` and ``get_api_key``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from loguru import logger

from Tests.Backup_Recovery.config_test_support import select_config_source
from tldw_chatbook.TTS.backends import openai as openai_backend
from tldw_chatbook.Utils import tls_trust

FALLBACK = "sk-g20-fallback-0123456789abcdef"


def _select(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    root = tmp_path / "profile"
    root.mkdir(mode=0o700)
    target = root / "config.toml"
    target.write_text(text, encoding="utf-8")
    target.chmod(0o600)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    select_config_source(monkeypatch, target, openai_backend.__dict__, tls_trust.__dict__)


def _app_tts(value: str) -> str:
    return f'[app_tts]\nOPENAI_API_KEY_fallback = "{value}"\n'


def test_the_fallback_comes_from_the_saved_app_tts_table(tmp_path, monkeypatch):
    _select(tmp_path, monkeypatch, _app_tts(FALLBACK))

    assert openai_backend.OpenAITTSBackend({}).api_key == FALLBACK


def test_a_padded_fallback_is_stripped(tmp_path, monkeypatch):
    _select(tmp_path, monkeypatch, _app_tts(f"  {FALLBACK}  "))

    assert openai_backend.OpenAITTSBackend({}).api_key == FALLBACK


def test_a_provider_key_still_outranks_the_tts_fallback(tmp_path, monkeypatch):
    _select(
        tmp_path,
        monkeypatch,
        '[api_settings.openai]\napi_key = "sk-g20-stored-provider-key"\n' + _app_tts(FALLBACK),
    )

    assert openai_backend.OpenAITTSBackend({}).api_key == "sk-g20-stored-provider-key"


@pytest.mark.parametrize(
    "placeholder",
    [
        "sk-...",  # DEFAULT_APP_TTS_CONFIG's value
        "sk-your-api-key",  # the 2025-07 template (Docs/Development/TTS/TTS_MODULE_GUIDE.md)
        "<API_KEY_HERE>",
        "",
        "   ",
        "enc:still-encrypted",
    ],
)
def test_no_placeholder_becomes_the_api_key(tmp_path, monkeypatch, placeholder):
    _select(tmp_path, monkeypatch, _app_tts(placeholder))

    assert openai_backend.OpenAITTSBackend({}).api_key is None


def test_the_shipped_default_fallback_never_becomes_the_api_key(tmp_path, monkeypatch):
    """Whatever value the app ships for this key, saved in a real ``[app_tts]``
    table, never becomes the key. A no-regression guard backed by mutation,
    not a RED test: on dev the fallback was dead, so every value gave None;
    removing the placeholder screen turns it red (review r1 replaced a check
    of the screen set against the value it is built from)."""
    from tldw_chatbook.config import DEFAULT_APP_TTS_CONFIG

    _select(tmp_path, monkeypatch, _app_tts(DEFAULT_APP_TTS_CONFIG["OPENAI_API_KEY_fallback"]))

    assert openai_backend.OpenAITTSBackend({}).api_key is None


def test_the_fallback_value_is_never_logged(tmp_path, monkeypatch):
    _select(tmp_path, monkeypatch, _app_tts(FALLBACK))
    messages: list[str] = []
    sink = logger.add(messages.append, level="TRACE", format="{message}")
    try:
        backend = openai_backend.OpenAITTSBackend({})
    finally:
        logger.remove(sink)

    assert backend.api_key == FALLBACK
    assert messages, "the backend logs its key resolution"
    assert not [message for message in messages if FALLBACK in message]
