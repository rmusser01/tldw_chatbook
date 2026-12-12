"""TASK-2523: the legacy-key bridge reads the table readiness reads.

``config.py::_normalize_legacy_provider_api_key`` decides the key the nine
bridged providers' legacy ``<provider>_api`` dict holds, and copies a legacy
``[API] <provider>_api_key`` into the provider's ``api_settings`` table.
Readiness (``provider_settings_for_key``) takes the FIRST table whose
normalized name is the provider key, so ``[api_settings.OpenAI]`` counts as
``openai``. The bridge looked up only the exact lowercase name: it missed a
hand-edited header, fell back to the legacy key and wrote a second,
lowercase table beside it -- readiness showed one key, the spend used the
other. All keys here are obvious fakes.
"""

from __future__ import annotations

import pytest

from Tests.Backup_Recovery.config_test_support import install_config_source
from tldw_chatbook.Chat.provider_readiness import get_provider_readiness
from tldw_chatbook.config import (
    _LEGACY_PROVIDER_API_KEY_BRIDGE,
    _normalize_legacy_provider_api_key,
    normalize_provider_config_key,
)

_MODERN = "sk-fake-modern-2523"
_LEGACY = "sk-fake-legacy-2523"
_OTHER = "sk-fake-other-table-2523"
_BRIDGE = {row[0]: row for row in _LEGACY_PROVIDER_API_KEY_BRIDGE}


def _clear_bridge_env(monkeypatch) -> None:
    for _, _, env_var in _LEGACY_PROVIDER_API_KEY_BRIDGE:
        monkeypatch.delenv(env_var, raising=False)


def _bridge(monkeypatch, api_settings, provider_key="openai"):
    """Run the bridge with a legacy ``[API]`` key present and no env var."""
    _, toml_key, env_var = _BRIDGE[provider_key]
    _clear_bridge_env(monkeypatch)
    filled: set[str] = set()
    value = _normalize_legacy_provider_api_key(
        api_settings,
        provider_key,
        raw_api_section={toml_key: _LEGACY},
        toml_key=toml_key,
        env_var=env_var,
        bridged_from_legacy=filled,
    )
    return value, filled


def _readiness_key(api_settings, provider_key="openai"):
    return get_provider_readiness(
        provider_key, {"api_settings": api_settings}, environ={}
    ).api_key


def test_a_non_canonical_header_key_is_the_modern_value(monkeypatch):
    """AC#2: ``[api_settings.OpenAI]`` with a real key wins over legacy
    ``[API]``; no lowercase duplicate is written beside it."""
    api_settings = {"OpenAI": {"api_key": _MODERN}}

    value, filled = _bridge(monkeypatch, api_settings)

    assert value == _MODERN
    assert api_settings == {"OpenAI": {"api_key": _MODERN}}
    assert filled == set()
    assert _readiness_key(api_settings) == value


def test_a_legacy_key_fills_the_non_canonical_table_readiness_reads(monkeypatch):
    """With no key of its own, ``[api_settings.OpenAI]`` receives the legacy
    key itself -- a new ``openai`` table would sit behind it, unread."""
    api_settings = {"OpenAI": {"model": "fake-model"}}

    value, filled = _bridge(monkeypatch, api_settings)

    assert value == _LEGACY
    assert api_settings == {"OpenAI": {"model": "fake-model", "api_key": _LEGACY}}
    assert filled == {"OpenAI"}
    assert _readiness_key(api_settings) == value


@pytest.mark.parametrize(
    ("api_settings", "expected_value", "expected_settings", "expected_filled"),
    [
        (
            {"openai": {"api_key": _MODERN}},
            _MODERN,
            {"openai": {"api_key": _MODERN}},
            set(),
        ),
        (
            {"openai": {"model": "fake-model"}},
            _LEGACY,
            {"openai": {"model": "fake-model", "api_key": _LEGACY}},
            {"openai"},
        ),
        ({}, _LEGACY, {"openai": {"api_key": _LEGACY}}, {"openai"}),
        (
            {"openai": "not-a-table"},
            _LEGACY,
            {"openai": {"api_key": _LEGACY}},
            {"openai"},
        ),
    ],
    ids=["own-key", "no-key", "no-table", "not-a-table"],
)
def test_the_canonical_table_keeps_its_precedence_and_write_back(
    monkeypatch, api_settings, expected_value, expected_settings, expected_filled
):
    """AC#3: the lowercase ``[api_settings.openai]`` case is unchanged."""
    value, filled = _bridge(monkeypatch, api_settings)

    assert value == expected_value
    assert api_settings == expected_settings
    assert filled == expected_filled
    assert _readiness_key(api_settings) == value


@pytest.mark.parametrize(
    "first_has_key", [True, False], ids=["first-keyed", "first-keyless"]
)
@pytest.mark.parametrize(
    "canonical_first", [True, False], ids=["canonical-first", "alias-first"]
)
@pytest.mark.parametrize("provider_key", sorted(_BRIDGE))
def test_with_both_tables_the_bridge_uses_the_one_readiness_reads(
    monkeypatch, provider_key, canonical_first, first_has_key
):
    """``[api_settings.<Provider>]`` and ``[api_settings.<provider>]`` both
    present: readiness reads the first in order, so the bridge does too --
    its key, or the legacy one written into it -- and writes no third table."""
    alias = provider_key.upper()
    assert normalize_provider_config_key(alias) == provider_key
    first, second = (provider_key, alias) if canonical_first else (alias, provider_key)
    api_settings = {
        first: {"api_key": _MODERN} if first_has_key else {"model": "fake-model"},
        second: {"api_key": _OTHER},
    }

    value, _ = _bridge(monkeypatch, api_settings, provider_key)

    assert value == (_MODERN if first_has_key else _LEGACY)
    assert value == _readiness_key(api_settings, provider_key)
    assert list(api_settings) == [first, second]
    assert api_settings[second] == {"api_key": _OTHER}


def _load(tmp_path, monkeypatch, toml_text):
    """The real loader on a scratch config (the bridge runs in load_settings)."""
    _clear_bridge_env(monkeypatch)
    path = tmp_path / "legacy-bridge-table-match.toml"
    path.write_text(toml_text, encoding="utf-8")
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(path))
    fresh = install_config_source(monkeypatch)
    fresh.load_cli_config_and_ensure_existence(force_reload=True)
    return fresh.load_settings(force_reload=True)


def test_a_hand_edited_mistral_header_reaches_both_readers_through_the_loader(
    tmp_path, monkeypatch
):
    """The shipped template has no ``[api_settings.mistral]`` table, so a
    hand-written ``[api_settings.Mistral]`` is the only one: its key is the
    one readiness shows and the one the spend dict holds."""
    settings = _load(
        tmp_path,
        monkeypatch,
        f'[api_settings.Mistral]\napi_key = "{_MODERN}"\n\n'
        f'[API]\nmistral_api_key = "{_LEGACY}"\n',
    )

    assert get_provider_readiness("mistral", settings, environ={}).api_key == _MODERN
    assert settings["mistral_api"]["api_key"] == _MODERN
    assert "mistral" not in settings["api_settings"]
    assert settings["legacy_api_key_providers"] == ()


def test_a_hand_edited_openai_header_beside_the_shipped_table_agrees(
    tmp_path, monkeypatch
):
    """The loader merges the user's file over the shipped template, whose
    ``[api_settings.openai]`` comes first: readiness reads that table, and so
    does the bridge, filling it from legacy ``[API]``. Both readers agree."""
    settings = _load(
        tmp_path,
        monkeypatch,
        f'[api_settings.OpenAI]\napi_key = "{_MODERN}"\n\n'
        f'[API]\nopenai_api_key = "{_LEGACY}"\n',
    )
    tables = [
        name
        for name in settings["api_settings"]
        if normalize_provider_config_key(name) == "openai"
    ]

    readiness_key = get_provider_readiness("openai", settings, environ={}).api_key
    assert tables == ["openai", "OpenAI"]
    assert readiness_key is not None
    assert settings["openai_api"]["api_key"] == readiness_key
