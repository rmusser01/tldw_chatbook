"""The Summary's provider rows equal Console readiness (TASK-34100.20).

Coordinator rulings: code review item 1b (keyless providers) and re-review
item 1 (keyed providers too). Asked about one provider, the Summary's
question, ``has_usable_chat_provider(..., provider=)`` returns
``get_provider_readiness(provider, ...).ready``, the verdict Console gives, so
the two cannot drift. The only exception is a provider set to the Claude
subscription: readiness would read the subscription credential file, and the
setup core does no I/O, so the Summary keeps its credential answer there
without reading anything (pinned separately below).

The matrix covers every catalog provider (the wizard's canonical keys, plus
the template's own "OpenAI" spelling) over the twelve config shapes of the
re-review's class probe, which compared the Summary rows with readiness
on dev and on the branch. The any-provider
question (boot offer, env-key notice) is unchanged and pinned in
test_setup_usable_chat_provider.py.
"""

from __future__ import annotations

from copy import deepcopy

import pytest

from tldw_chatbook.Chat import provider_setup_persistence as psp
from tldw_chatbook.Chat.provider_readiness import (
    get_provider_readiness,
    provider_config_key,
)
from tldw_chatbook.Chat.provider_setup_persistence import (
    ProviderSetupDraft,
    build_provider_setup_mutation,
)
from tldw_chatbook.config import DEFAULT_CONFIG_FROM_TOML
from tldw_chatbook.provider_registry import (
    KEYLESS_PROVIDER_KEYS,
    default_api_key_env_var,
)
from tldw_chatbook.Setup.entry import has_usable_chat_provider
from tldw_chatbook.UI.Wizards.first_run_setup_state import build_summary_rows

KEY = "sk-g08rr-real-looking-key-0123456789"
USER_URL = "http://127.0.0.1:8194"
CATALOG = (*sorted(psp._CANONICAL_PROVIDER_KEYS), "OpenAI")
SHAPES = (
    "no_table",
    "table_without",
    "confirmed",
    "template_sample",
    "env_only",
    "stored",
    "leftover_env_source",
    "leftover_env_source+env",
    "src_none_with_key",
    "enc_key_only",
    "real_save",
    "real_save_no_record",
)


def _apply(config: dict, mutation) -> dict:
    for dotted, values in mutation.section_values.items():
        table = config
        for part in dotted.split("."):
            table = table.setdefault(part, {})
        table.update(values)
    for dotted, keys in mutation.delete_keys.items():
        table = config
        for part in dotted.split("."):
            table = table.get(part, {})
        for key in keys:
            table.pop(key, None)
    return config


def _table_name(config: dict, key: str) -> str | None:
    return next(
        (name for name in config["api_settings"] if provider_config_key(name) == key),
        None,
    )


def _table(config: dict, key: str) -> dict:
    name = _table_name(config, key)
    if name is None:
        name = key
        config["api_settings"][name] = {}
    return config["api_settings"][name]


def _variable(config: dict, key: str) -> str | None:
    name = _table_name(config, key)
    named = config["api_settings"].get(name, {}).get("api_key_env_var") if name else None
    if isinstance(named, str) and named.strip():
        return named.strip()
    return default_api_key_env_var(key)


def _base(provider: str) -> dict:
    config = deepcopy(DEFAULT_CONFIG_FROM_TOML)
    config["chat_defaults"] = {"provider": provider, "model": "m1"}
    config["first_run"] = {"setup_started": True}
    return config


def _shape(provider: str, shape: str) -> tuple[dict, dict[str, str]]:
    """One of the re-review's twelve shapes for ``provider``."""
    key = provider_config_key(provider)
    other = "anthropic" if key != "anthropic" else "openai"
    if shape in ("real_save", "real_save_no_record"):
        config = deepcopy(DEFAULT_CONFIG_FROM_TOML)
        if key in KEYLESS_PROVIDER_KEYS:
            draft = ProviderSetupDraft(
                provider=provider, model="m1", endpoint=USER_URL,
                credential_source="none", credential_revision=0, draft_generation=0,
            )
        else:
            draft = ProviderSetupDraft(
                provider=provider, model="m1", endpoint="",
                credential_source="stored", credential_revision=1,
                draft_generation=0, credential_value=KEY,
            )
        _apply(config, build_provider_setup_mutation(draft, config))
        if shape == "real_save_no_record":
            config.pop("provider_setup", None)
        config["first_run"] = {"setup_started": True}
        return config, {}
    config = _base(provider)
    environ: dict[str, str] = {}
    if shape == "table_without":
        config["provider_setup"] = {"confirmed": {other: True}}
    elif shape == "confirmed":
        config["provider_setup"] = {"confirmed": {key: True}}
    elif shape == "template_sample":
        _table(config, key)["template_sample"] = True
        config["provider_setup"] = {"confirmed": {key: True}}
    elif shape == "env_only":
        variable = _variable(config, key)
        environ = {variable: KEY} if variable else {}
    elif shape == "stored":
        _table(config, key)["api_key"] = KEY
    elif shape in ("leftover_env_source", "leftover_env_source+env"):
        table = _table(config, key)
        table["api_key"] = KEY
        table["credential_source"] = "environment"
        if shape.endswith("+env"):
            variable = _variable(config, key)
            environ = {variable: KEY} if variable else {}
    elif shape == "src_none_with_key":
        table = _table(config, key)
        table["api_key"] = KEY
        table["credential_source"] = "none"
    elif shape == "enc_key_only":
        _table(config, key)["api_key"] = "enc:abcdef"
    return config, environ


def _summary(config: dict, environ: dict[str, str]) -> tuple[bool, bool]:
    rows = {
        row.label: row
        for row in build_summary_rows(config, environ, rag_deps_installed=False)
    }
    return rows["Provider"].ok, rows["Default model"].ok


@pytest.mark.parametrize("provider", CATALOG)
def test_the_summary_equals_readiness_for_every_catalog_provider(provider):
    mismatches = []
    verdicts = set()
    for shape in SHAPES:
        config, environ = _shape(provider, shape)
        default = config["chat_defaults"]["provider"]
        verdict = get_provider_readiness(default, config, environ=environ).ready
        verdicts.add(verdict)
        answer = has_usable_chat_provider(config, environ, provider=default)
        rows = _summary(config, environ)
        if answer is not verdict or rows != (verdict, verdict):
            mismatches.append((shape, verdict, answer, rows))
    assert mismatches == []
    # Re-review M2: every provider has a not-ready shape, so an answer that
    # always says ready cannot pass.
    assert False in verdicts


# --- the negative arm (re-review M2) -------------------------------------------
# The 1b matrix was all-ready (76 of 76), so its keyless readiness helper
# returning True survived the suite. `Setup/entry._readiness_verdict` now
# answers for every provider; each shape here is not ready in Console and
# must read ✗ on the Summary, so an always-ready verdict cannot pass.


def _not_ready_shapes():
    keyless_enc = _base("llama_cpp")
    _table(keyless_enc, "llama_cpp")["api_key"] = "enc:abcdef"
    keyed_no_key = _base("OpenAI")
    azure_no_url = _base("azure")
    _table(azure_no_url, "azure")["api_key"] = KEY
    return {
        "keyless_with_encrypted_key": (keyless_enc, "llama_cpp"),
        "keyed_with_no_key": (keyed_no_key, "OpenAI"),
        "azure_key_without_url": (azure_no_url, "azure"),
    }


@pytest.mark.parametrize(
    "shape", ["keyless_with_encrypted_key", "keyed_with_no_key", "azure_key_without_url"]
)
def test_a_default_console_calls_not_ready_never_ticks(shape):
    config, provider = _not_ready_shapes()[shape]

    assert get_provider_readiness(provider, config, environ={}).ready is False
    assert has_usable_chat_provider(config, {}, provider=provider) is False
    assert _summary(config, {}) == (False, False)


# --- the shapes the re-review named (RED on 32f7bcff4c) ------------------------


def test_an_exported_key_for_a_provider_with_no_table_of_its_own_ticks():
    """"mistral" has no table (the template ships [api_settings.mistralai]);
    readiness resolves its default variable, so Console is Ready."""
    config = _base("mistral")
    environ = {"MISTRAL_API_KEY": KEY}

    assert get_provider_readiness("mistral", config, environ=environ).ready is True
    assert has_usable_chat_provider(config, environ, provider="mistral") is True
    assert _summary(config, environ) == (True, True)


def test_a_qwencloud_key_in_an_alias_table_ticks():
    """Readiness merges an alias table under the canonical one."""
    config = _base("qwencloud")
    config["api_settings"]["QwenCloud"] = {"api_key": KEY}

    assert get_provider_readiness("qwencloud", config, environ={}).ready is True
    assert _summary(config, {}) == (True, True)


@pytest.mark.parametrize("provider", ["azure", "cloudflare", "databricks"])
def test_a_key_without_the_required_base_url_never_ticks(provider):
    """Readiness blocks a per-account provider with no base URL."""
    config = _base(provider)
    _table(config, provider)["api_key"] = KEY

    assert get_provider_readiness(provider, config, environ={}).ready is False
    assert has_usable_chat_provider(config, {}, provider=provider) is False
    assert _summary(config, {}) == (False, False)


@pytest.mark.parametrize(("provider", "duplicate"), [("moonshot", "Moonshot"), ("zai", "ZAI")])
def test_a_duplicate_table_spelling_never_ticks(provider, duplicate):
    """Readiness refuses duplicate normalised spellings for moonshot and zai."""
    config = _base(provider)
    _table(config, provider)["api_key"] = KEY
    config["api_settings"][duplicate] = {"api_key": KEY}

    assert get_provider_readiness(provider, config, environ={}).ready is False
    assert _summary(config, {}) == (False, False)


# --- the Claude subscription: the one guarded case -----------------------------


@pytest.fixture
def no_subscription_reads(monkeypatch):
    """Fail the test if anything reads the Claude subscription credential."""
    from tldw_chatbook.LLM_Calls import anthropic_subscription

    def refuse(*_args, **_kwargs):
        raise AssertionError("the subscription credential was read")

    monkeypatch.setattr(anthropic_subscription, "subscription_credential_status", refuse)
    monkeypatch.setattr(anthropic_subscription, "read_claude_code_credential", refuse)


@pytest.mark.usefixtures("no_subscription_reads")
@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("spelling", ["anthropic", "Anthropic", " anthropic ", "ANTHROPIC"])
def test_a_claude_subscription_default_keeps_its_credential_answer(spelling, stored):
    """Readiness would read the subscription credential file; the Summary
    keeps the credential answer instead and reads nothing."""
    config = _base(spelling)
    config["api_settings"]["anthropic"]["auth_source"] = "claude_subscription"
    if stored:
        config["api_settings"]["anthropic"]["api_key"] = KEY

    assert has_usable_chat_provider(config, {}, provider=spelling) is stored
    assert _summary(config, {}) == (stored, stored)


@pytest.mark.usefixtures("no_subscription_reads")
@pytest.mark.parametrize("provider", CATALOG)
def test_no_question_reads_the_subscription_credential(provider):
    """Every setup question, every catalog provider, with Anthropic set to
    the subscription: nothing reads the credential file."""
    from tldw_chatbook.Setup.entry import (
        env_keys_that_silenced_first_run,
        should_offer_wizard,
    )

    for environ in ({}, {"ANTHROPIC_API_KEY": KEY, "OPENAI_API_KEY": KEY}):
        config = _base(provider)
        config["api_settings"]["anthropic"]["auth_source"] = "claude_subscription"
        has_usable_chat_provider(config, environ, provider=provider)
        _summary(config, environ)
        # _base marks setup started, which the offer and the notice return on
        # before reading any provider; drop it so both read the providers.
        config.pop("first_run")
        usable = has_usable_chat_provider(config, environ)
        assert should_offer_wizard(config, environ) is (not usable)
        env_keys_that_silenced_first_run(config, environ)
