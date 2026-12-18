"""A still-encrypted saved search key reads as not configured (TASK-34100.4.1).

`search_backend_settings` is the one place every web-search engine, the
Settings ▸ Web Search status lines and the Settings "Test search" probe read
their saved values from. An `enc:` value left in config (encryption off with a
stranded value, a copied config, a session that never unlocked) used to read
as "Saved in local config" with nothing to fix, so Test search was enabled and
sent the ciphertext. These pins use an obviously fake `enc:` value: the screen
is a prefix check, so no real ciphertext is needed.

They live in their own file because Tests/Web_Scraping/test_search_backend_settings.py
has been red on dev since TASK-32894 (f25f707e6e) changed the request seam
its Mock responses model.
"""

from __future__ import annotations

import pytest

from tldw_chatbook.Web_Scraping import search_backend_settings as catalog

STRANDED = "enc:fake-stranded-ciphertext"
SERPER_KEY = catalog.BACKENDS["serper"].fields[0]
BING_KEY = catalog.BACKENDS["bing"].fields[0]


@pytest.fixture(autouse=True)
def _no_search_env(monkeypatch):
    for spec in catalog.BACKENDS.values():
        for field in spec.fields:
            monkeypatch.delenv(field.env_var, raising=False)


def test_a_still_encrypted_saved_key_reads_as_absent_and_names_its_state():
    raw = {"SearchEngines": {"serper_search_api_key": STRANDED}}

    assert catalog.saved_field_value(SERPER_KEY, raw) == ""
    assert catalog.resolve_backend_fields("serper", raw) == {
        "serper_search_api_key": ""
    }
    assert catalog.saved_field_still_encrypted(SERPER_KEY, raw) is True
    assert catalog.field_source(SERPER_KEY, raw) == "Saved API key is still encrypted"


def test_a_still_encrypted_saved_key_is_a_setup_blocker_not_a_missing_key():
    raw = {"SearchEngines": {"serper_search_api_key": STRANDED}}

    assert catalog.setup_issues("serper", raw) == [
        "Saved API key for Serper is still encrypted — re-enter or clear it."
    ]


def test_web_search_uses_readiness_s_one_still_encrypted_sentence():
    # Code review (Minor 1): Web Search and Speech & TTS show one sentence,
    # defined once in provider_readiness (TASK-34100.4.2 reuses it too).
    from tldw_chatbook.Chat.provider_readiness import (
        STILL_ENCRYPTED_REASON,
        STILL_ENCRYPTED_REENTER_OR_CLEAR,
    )

    assert STILL_ENCRYPTED_REENTER_OR_CLEAR == (
        "Saved API key is still encrypted — re-enter or clear it."
    )
    assert catalog.still_encrypted_source(SERPER_KEY) == STILL_ENCRYPTED_REASON
    assert catalog.still_encrypted_hint(SERPER_KEY) == STILL_ENCRYPTED_REENTER_OR_CLEAR
    (blocker,) = catalog.setup_issues(
        "serper", {"SearchEngines": {"serper_search_api_key": STRANDED}}
    )
    # The blocker keeps its neighbours' "for <Backend>" shape (diff check,
    # Minor 1) and differs from the shared sentence only by the backend.
    assert blocker.replace(" for Serper", "", 1) == STILL_ENCRYPTED_REENTER_OR_CLEAR


def test_a_hand_encrypted_plain_field_is_named_by_its_own_label():
    # The app never encrypts a non-secret field; a hand-edited `enc:` one
    # keeps its own label with the shared ending.
    folder = catalog.BACKENDS["yandex"].fields[1]

    assert folder.secret is False
    assert catalog.still_encrypted_hint(folder) == (
        "Saved Folder ID is still encrypted — re-enter or clear it."
    )


def test_a_still_encrypted_projection_is_screened_too():
    # The normalized `load_settings` tables carry the same raw value.
    raw = {"search_engines_keys": {"serper_search_api_key": STRANDED}}

    assert catalog.saved_field_value(SERPER_KEY, raw) == ""
    assert catalog.saved_field_still_encrypted(SERPER_KEY, raw) is True


def test_a_plain_legacy_alias_is_used_when_the_canonical_key_is_still_encrypted():
    raw = {
        "SearchEngines": {
            "bing_search_api_key": STRANDED,
            "search_engine_api_key_bing": "legacy-plain",
        }
    }

    assert catalog.saved_field_value(BING_KEY, raw) == "legacy-plain"
    assert catalog.saved_field_still_encrypted(BING_KEY, raw) is False
    assert catalog.field_source(BING_KEY, raw) == "Saved in local config"


def test_the_environment_wins_over_a_still_encrypted_saved_key(monkeypatch):
    monkeypatch.setenv("SERPER_API_KEY", "env-serper-key")
    raw = {"SearchEngines": {"serper_search_api_key": STRANDED}}

    assert catalog.resolve_backend_fields("serper", raw) == {
        "serper_search_api_key": "env-serper-key"
    }
    assert catalog.field_source(SERPER_KEY, raw) == "Environment: SERPER_API_KEY"
    assert catalog.setup_issues("serper", raw) == []


@pytest.mark.parametrize(
    ("saved", "source", "issues"),
    [
        ({"serper_search_api_key": "plain"}, "Saved in local config", []),
        (
            {},
            "Not set",
            ["Add API key for Serper (or set SERPER_API_KEY)."],
        ),
    ],
    ids=["plain", "absent"],
)
def test_plain_and_absent_keys_keep_their_copy(saved, source, issues):
    raw = {"SearchEngines": saved}

    assert catalog.saved_field_still_encrypted(SERPER_KEY, raw) is False
    assert catalog.field_source(SERPER_KEY, raw) == source
    assert catalog.setup_issues("serper", raw) == issues
