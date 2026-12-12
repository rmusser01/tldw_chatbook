"""TASK-2523: the legacy-key bridge reads the table readiness reads.

``config.py::_normalize_legacy_provider_api_key`` decides the key the nine
bridged providers' legacy ``<provider>_api`` dict holds, and copies a legacy
``[API] <provider>_api_key`` into the provider's ``api_settings`` table.
Readiness (``provider_settings_for_key``) takes the FIRST table whose
normalized name is the provider key, so ``[api_settings.OpenAI]`` counts as
``openai``. The bridge looked up only the exact lowercase name: it missed a
hand-edited header, fell back to the legacy key and wrote a second,
lowercase table beside it -- readiness showed one key, the spend used the
other.

Through the real loader the shipped template's lowercase table comes first
for 8 of the 9 providers, so a hand-edited alias there is still shadowed for
both readers (pinned below as known shadowing); mistral ships none, so
``[api_settings.Mistral]`` is the live case.

All keys here are obvious fakes. Every key comparison goes through
``_expect``/``_expect_tables``, which fail with labels only: inside a plain
``assert``, pytest's rewrite would print the key it was given.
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
from tldw_chatbook.LLM_Calls import mistral as mistral_module
from tldw_chatbook.Provider_Contract import ChatConfigurationError

_MODERN = "sk-fake-modern-2523"
_LEGACY = "sk-fake-legacy-2523"
_OTHER = "sk-fake-other-table-2523"
_ENV = "sk-fake-env-2523"
_CIPHER = "enc:fake-ciphertext-2523"
_ENV_VAR = "TLDW_FAKE_TASK_2523_KEY"
_LABELS = {
    _MODERN: "modern",
    _LEGACY: "legacy",
    _OTHER: "other-table",
    _ENV: "env",
    _CIPHER: "ciphertext",
}
_BRIDGE = {row[0]: row for row in _LEGACY_PROVIDER_API_KEY_BRIDGE}


def _label(value):
    """A key's label (``None`` stays ``None``); never the key itself."""
    if value is None:
        return None
    return _LABELS.get(value, "<unrecognised value>")


def _labelled(api_settings):
    """``api_settings`` with every table's ``api_key`` replaced by its label."""
    return {
        name: (
            {k: _label(v) if k == "api_key" else v for k, v in table.items()}
            if isinstance(table, dict)
            else table
        )
        for name, table in api_settings.items()
    }


def _expect(value, label) -> None:
    """Fail unless ``value`` is the key labelled ``label`` (or both None)."""
    got = _label(value)
    if got != label:
        raise AssertionError(f"key is {got!r}, expected {label!r}")


def _expect_tables(api_settings, labelled) -> None:
    """Fail unless ``api_settings``, keys labelled, equals ``labelled``."""
    got = _labelled(api_settings)
    if got != labelled:
        raise AssertionError(f"tables are {got!r}, expected {labelled!r}")


def _clear_bridge_env(monkeypatch) -> None:
    for _, _, env_var in _LEGACY_PROVIDER_API_KEY_BRIDGE:
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.delenv(_ENV_VAR, raising=False)


def _bridge(monkeypatch, api_settings, provider_key="openai", environ=None):
    """Run the bridge with a legacy ``[API]`` key present and only ``environ``
    exported."""
    _, toml_key, env_var = _BRIDGE[provider_key]
    _clear_bridge_env(monkeypatch)
    for name, value in (environ or {}).items():
        monkeypatch.setenv(name, value)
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


def _readiness_key(api_settings, provider_key="openai", environ=None):
    return get_provider_readiness(
        provider_key, {"api_settings": api_settings}, environ=environ or {}
    ).api_key


def test_a_non_canonical_header_key_is_the_modern_value(monkeypatch):
    """AC#2, at the bridge: ``[api_settings.OpenAI]`` with a real key wins
    over legacy ``[API]``; no lowercase duplicate is written beside it.
    (Through the real loader the template shadows it: last test.)"""
    api_settings = {"OpenAI": {"api_key": _MODERN}}

    value, filled = _bridge(monkeypatch, api_settings)

    _expect(value, "modern")
    _expect_tables(api_settings, {"OpenAI": {"api_key": "modern"}})
    assert filled == set()
    _expect(_readiness_key(api_settings), "modern")


def test_a_legacy_key_fills_the_non_canonical_table_readiness_reads(monkeypatch):
    """With no key of its own, ``[api_settings.OpenAI]`` receives the legacy
    key itself -- a new ``openai`` table would sit behind it, unread."""
    api_settings = {"OpenAI": {"model": "fake-model"}}

    value, filled = _bridge(monkeypatch, api_settings)

    _expect(value, "legacy")
    _expect_tables(
        api_settings, {"OpenAI": {"model": "fake-model", "api_key": "legacy"}}
    )
    assert filled == {"OpenAI"}
    _expect(_readiness_key(api_settings), "legacy")


@pytest.mark.parametrize(
    ("table", "expected"),
    [
        ({"credential_source": "none"}, None),
        ({"credential_source": "environment", "api_key_env_var": _ENV_VAR}, "env"),
        ({"api_key": _CIPHER}, None),
    ],
    ids=["source-none", "source-environment", "ciphertext-key"],
)
def test_an_alias_tables_credential_decision_binds_the_bridge(
    monkeypatch, table, expected
):
    """The alias table's own decision holds for both readers, as the
    lowercase table's does: "none" uses no key, "environment" only the
    variable it names, and still-encrypted ciphertext blocks. None of them
    falls back to legacy ``[API]`` or gains a lowercase copy."""
    api_settings = {"OpenAI": dict(table)}
    exported = {_ENV_VAR: _ENV}

    value, filled = _bridge(monkeypatch, api_settings, environ=exported)

    _expect(value, expected)
    _expect_tables(api_settings, _labelled({"OpenAI": table}))
    assert filled == set()
    _expect(_readiness_key(api_settings, environ=exported), expected)


@pytest.mark.parametrize(
    ("api_settings", "expected_value", "expected_settings", "expected_filled"),
    [
        (
            {"openai": {"api_key": _MODERN}},
            "modern",
            {"openai": {"api_key": "modern"}},
            set(),
        ),
        (
            {"openai": {"model": "fake-model"}},
            "legacy",
            {"openai": {"model": "fake-model", "api_key": "legacy"}},
            {"openai"},
        ),
        ({}, "legacy", {"openai": {"api_key": "legacy"}}, {"openai"}),
        (
            {"openai": "not-a-table"},
            "legacy",
            {"openai": {"api_key": "legacy"}},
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

    _expect(value, expected_value)
    _expect_tables(api_settings, expected_settings)
    assert filled == expected_filled
    _expect(_readiness_key(api_settings), expected_value)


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

    _expect(value, "modern" if first_has_key else "legacy")
    _expect(_readiness_key(api_settings, provider_key), _label(value))
    table_names = list(api_settings)
    assert table_names == [first, second]
    _expect_tables({second: api_settings[second]}, {second: {"api_key": "other-table"}})


def _load(tmp_path, monkeypatch, toml_text):
    """The real loader on a scratch config (the bridge runs in load_settings).

    Returns the fresh config module too, so a handler can be bound to it.
    """
    _clear_bridge_env(monkeypatch)
    path = tmp_path / "legacy-bridge-table-match.toml"
    path.write_text(toml_text, encoding="utf-8")
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(path))
    fresh = install_config_source(monkeypatch)
    fresh.load_cli_config_and_ensure_existence(force_reload=True)
    return fresh, fresh.load_settings(force_reload=True)


def _network_must_not_be_reached(*_args, **_kwargs):
    raise AssertionError("the handler reached the network")


@pytest.mark.parametrize("keyed", [True, False], ids=["alias-keyed", "alias-keyless"])
def test_a_hand_edited_mistral_header_is_the_table_both_readers_use(
    tmp_path, monkeypatch, keyed
):
    """The shipped template has no ``[api_settings.mistral]``, so a
    hand-written ``[api_settings.Mistral]`` is the only mistral table:
    readiness and the ``mistral_api`` dict both use its key, or the legacy key
    written into it, and no lowercase ``mistral`` table is created.

    Consequence the owner decides on: ``chat_with_mistral`` reads
    ``api_settings.mistral`` by exact key, so a call that passes no key now
    raises "Mistral API Key required" in both rows. Before TASK-2523 the
    bridge's lowercase copy held the legacy key and such a call spent it --
    in the keyless row the user's only key (readiness then said not ready),
    in the keyed row a key readiness did not show. Console and Library RAG
    pass readiness's key. A handler that used ``provider_settings_for_key``
    would flip the last assertion.
    """
    table = f'api_key = "{_MODERN}"' if keyed else 'model = "fake-model"'
    fresh, settings = _load(
        tmp_path,
        monkeypatch,
        f'[api_settings.Mistral]\n{table}\n\n[API]\nmistral_api_key = "{_LEGACY}"\n',
    )
    expected = "modern" if keyed else "legacy"

    _expect(get_provider_readiness("mistral", settings, environ={}).api_key, expected)
    _expect(settings["mistral_api"]["api_key"], expected)
    _expect(settings["api_settings"]["Mistral"].get("api_key"), expected)
    lowercase_table_created = "mistral" in settings["api_settings"]
    assert not lowercase_table_created
    assert settings["legacy_api_key_providers"] == (() if keyed else ("Mistral",))

    monkeypatch.setattr(
        mistral_module, "get_runtime_config_snapshot", fresh.get_runtime_config_snapshot
    )
    monkeypatch.setattr("requests.Session.post", _network_must_not_be_reached)
    with pytest.raises(ChatConfigurationError):
        mistral_module.chat_with_mistral([{"role": "user", "content": "hi"}])


def test_a_hand_edited_openai_header_is_shadowed_by_the_shipped_table(
    tmp_path, monkeypatch
):
    """KNOWN SHADOWING, not fixed by TASK-2523 (AC#2 in the real app): the
    loader merges the user's file over the shipped template, whose keyless
    ``[api_settings.openai]`` comes first. Readiness reads that table, so the
    bridge does too and fills it from legacy ``[API]`` (``OPENAI_API_KEY``
    would win if set): the user's own ``[api_settings.OpenAI]`` key loses for
    both readers. They agree; fixing it needs a loader or readiness change.
    The same holds for every bridged provider whose template table ships.
    """
    _, settings = _load(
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

    assert tables == ["openai", "OpenAI"]
    _expect(get_provider_readiness("openai", settings, environ={}).api_key, "legacy")
    _expect(settings["openai_api"]["api_key"], "legacy")
    _expect(settings["api_settings"]["OpenAI"].get("api_key"), "modern")
    assert settings["legacy_api_key_providers"] == ("openai",)
