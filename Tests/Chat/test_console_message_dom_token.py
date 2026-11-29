"""The one message-id -> widget-id mapping the Console transcript uses.

TASK-33620.1.18.1.5. The transcript builds widget ids and ``#...`` selectors
from Console message ids. ``:`` and ``.`` are not Textual identifier
characters, so an id holding one raised BadIdentifier while its row was
built: live, the durable hook row's old ``hook:<preparation id>``; on reopen,
a thinking reply whose stored id is not an identifier (restore keeps that id
as the Console id, and inbound Sync stores ids unvalidated).
``message_dom_token`` is the single mapping every such id and selector goes
through; these tests pin its contract:

* an id made only of identifier characters (every uuid, ``hook-<uuid>``,
  ``raw-cli-run-...``) is returned byte-identical, so existing selectors,
  tests and CSS keep working;
* every other id is escaped, and two distinct ids never share a token, so
  ``hook:abc`` and ``hook-abc`` (the shape TASK-33620.1.18.1.4 now mints)
  can sit in one transcript without a DuplicateIds;
* ``message_id_from_dom_token`` inverts it, for the code that reads a
  message id back out of a widget id.
"""
from __future__ import annotations

import re
import uuid

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from textual.css.tokenize import IDENTIFIER
from textual.dom import check_identifiers

from tldw_chatbook.Chat.console_chat_models import (
    MESSAGE_DOM_TOKEN_ESCAPE,
    message_dom_token,
    message_id_from_dom_token,
)

#: The widget-id prefixes the transcript puts in front of a token. Every one
#: starts with a letter, so a token that starts with a digit (a uuid) is fine.
_PREFIXES = (
    "console-message-",
    "console-message-header-",
    "console-message-action-copy-",
    "console-tool-diff-",
    "console-turn-file-card-",
)

_TEXTUAL_IDENTIFIER = re.compile(IDENTIFIER)


@pytest.mark.parametrize(
    "message_id",
    [
        str(uuid.UUID("5d0c6a2e-7a4b-4c1e-9f3a-0b6f2d8e1c47")),
        uuid.UUID("5d0c6a2e-7a4b-4c1e-9f3a-0b6f2d8e1c47").hex,
        "hook-5d0c6a2e-7a4b-4c1e-9f3a-0b6f2d8e1c47",
        "raw-cli-run-3",
        "thinking-0f1e2d3c4b5a69788796a5b4c3d2e1f0",
        "m1",
        "user_row",
        "-leading-hyphen",
        "9starts-with-a-digit",
    ],
)
def test_an_id_made_of_identifier_characters_is_returned_byte_identical(
    message_id: str,
) -> None:
    assert message_dom_token(message_id) == message_id
    assert message_id_from_dom_token(message_id) == message_id


@pytest.mark.parametrize(
    "message_id",
    [
        "hook:5d0c6a2e-7a4b-4c1e-9f3a-0b6f2d8e1c47",
        "hook:abc",
        "a.b",
        "a b",
        "a/b",
        "a#b",
        "é",
        "",
        "line\nbreak",
        "x\ud800y",  # a lone surrogate must not raise either
    ],
)
def test_an_id_with_any_other_character_becomes_a_valid_widget_id(
    message_id: str,
) -> None:
    token = message_dom_token(message_id)

    assert token.startswith(MESSAGE_DOM_TOKEN_ESCAPE)
    for prefix in _PREFIXES:
        check_identifiers("id", prefix + token)  # raises BadIdentifier if not
    assert message_id_from_dom_token(token) == message_id


def test_the_colon_and_hyphen_hook_shapes_never_share_a_token() -> None:
    """``hook:X`` (persisted before #3811) and ``hook-X`` (minted since)."""
    preparation = "5d0c6a2e-7a4b-4c1e-9f3a-0b6f2d8e1c47"

    colon = message_dom_token(f"hook:{preparation}")
    hyphen = message_dom_token(f"hook-{preparation}")

    assert hyphen == f"hook-{preparation}"
    assert colon != hyphen
    assert colon == MESSAGE_DOM_TOKEN_ESCAPE + f"hook:{preparation}".encode().hex()


def test_a_valid_id_that_starts_with_the_escape_marker_is_escaped_too() -> None:
    """``:`` escapes to ``_x3a``, which is itself a valid id. Were ``_x3a``
    returned unchanged, the two would share a token; escaping every id that
    starts with the marker keeps the escaped and unchanged images disjoint."""
    escaped_colon = message_dom_token(":")
    assert escaped_colon == MESSAGE_DOM_TOKEN_ESCAPE + "3a"

    marker_led = message_dom_token(escaped_colon)

    assert marker_led != escaped_colon
    assert marker_led.startswith(MESSAGE_DOM_TOKEN_ESCAPE)
    assert message_id_from_dom_token(marker_led) == escaped_colon
    assert message_id_from_dom_token(escaped_colon) == ":"


@pytest.mark.parametrize("token", ["_xZZ", "_x3", "_x 3a", "_x3A", "_x41", "_x2d"])
def test_a_marker_led_token_this_mapping_never_mints_decodes_to_itself(
    token: str,
) -> None:
    """Uppercase hex, odd length or spaces never come out of the mapping, so
    the inverse refuses to decode them rather than guessing. Nor do ``_x41``
    or ``_x2d``: their decoded ``A`` and ``-`` pass through unescaped, so the
    mapping never mints those tokens."""
    assert message_id_from_dom_token(token) == token


@settings(max_examples=400, deadline=None)
@given(st.text(max_size=40))
def test_every_id_maps_to_a_valid_widget_id_and_round_trips(message_id: str) -> None:
    token = message_dom_token(message_id)

    assert _TEXTUAL_IDENTIFIER.fullmatch("console-message-" + token)
    assert message_id_from_dom_token(token) == message_id


@settings(max_examples=400, deadline=None)
@given(st.text(max_size=12), st.text(max_size=12))
def test_two_distinct_ids_never_share_a_token(first: str, second: str) -> None:
    if first != second:
        assert message_dom_token(first) != message_dom_token(second)


@settings(max_examples=400, deadline=None)
@given(st.text(max_size=30))
def test_an_escaped_token_is_never_itself_a_passthrough_id(message_id: str) -> None:
    """A token the mapping escaped must not map to itself when used as an id.

    Otherwise the valid id spelled like that token and the id it escapes
    share one widget id. Checked against the token itself, so the property
    holds whatever marker string the mapping uses.
    """
    token = message_dom_token(message_id)
    if token != message_id:
        assert message_dom_token(token) != token


@settings(max_examples=400, deadline=None)
@given(
    st.one_of(
        st.text(max_size=30),
        st.text(max_size=15).map(
            lambda text: MESSAGE_DOM_TOKEN_ESCAPE
            + text.encode("utf-8", "surrogatepass").hex()
        ),
    )
)
def test_the_inverse_only_decodes_tokens_the_mapping_mints(token: str) -> None:
    """Whatever the inverse decodes, the mapping maps straight back to it."""
    decoded = message_id_from_dom_token(token)
    if decoded != token:
        assert message_dom_token(decoded) == token


@settings(max_examples=200, deadline=None)
@given(st.text(max_size=20))
def test_an_id_spelled_like_another_ids_escape_never_shares_its_token(
    message_id: str,
) -> None:
    """The one pair random strings almost never draw: an id, and a second id
    that is literally the first one's escaped spelling."""
    escaped_spelling = (
        MESSAGE_DOM_TOKEN_ESCAPE + message_id.encode("utf-8", "surrogatepass").hex()
    )

    assert message_dom_token(escaped_spelling) != message_dom_token(message_id)


@settings(max_examples=200, deadline=None)
@given(
    st.text(
        alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-",
        min_size=1,
        max_size=40,
    )
)
def test_an_identifier_shaped_id_is_unchanged_unless_it_starts_with_the_marker(
    message_id: str,
) -> None:
    token = message_dom_token(message_id)
    if message_id.startswith(MESSAGE_DOM_TOKEN_ESCAPE):
        assert token != message_id
    else:
        assert token == message_id
