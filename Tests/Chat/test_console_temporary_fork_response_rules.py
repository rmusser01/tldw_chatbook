"""A temporary fork keeps its own response rule choices (TASK-62585).

A temporary chat's rule choices live in memory until the chat is saved. Only
new chats were declared temporary to the rules store, so a choice made in a
temporary fork was written to SQLite, where it must belong to a saved chat.

The Console store, the rules store and the SQLite file are real.
"""

from __future__ import annotations

import pytest

from Tests.Chat.response_rules_store_fixtures import activate
from Tests.Chat.response_rules_store_fixtures import rule_store as _rule_store_fixture
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.response_rules.models import RuleBinding, RuleScope

pytestmark = pytest.mark.bootstrap_profile

rule_store = _rule_store_fixture
GLOBAL = RuleScope("global", "profile")


@pytest.fixture
def chats(rule_store):
    """A Console with one rule that applies to every chat."""
    rules, db, origin = rule_store
    activate(rules, origin)
    rules.promote("rule", 1, GLOBAL, expected_binding_revision=0)
    return ConsoleChatStore(
        persistence=ChatPersistenceService(db), response_rule_store=rules
    )


def _snapshot(chats, *, durable=False):
    chat = chats.create_session(
        ephemeral=True,
        settings=ConsoleSessionSettings(provider="openai", model="gpt-test"),
    )
    chats.append_message(chat.id, role=ConsoleMessageRole.USER, content="Question")
    answer = chats.append_message(
        chat.id, role=ConsoleMessageRole.ASSISTANT, content="Answer"
    )
    return chats.stage_fork_snapshot(
        chats.issue_fork_fence(answer.id),
        title="Fork",
        fork_session_id="fork",
        fork_conversation_id="fork-chat" if durable else None,
        destination_durable=durable,
    )


def _choose(chats, scope, state):
    """Do what "Exclude" and "Disable for this chat" do in the rules manager."""
    return chats.response_rule_store.set_binding(
        RuleBinding(scope, "rule", 1, state, 1), expected_binding_revision=0
    )


def _applied(chats, scope):
    rules = chats.response_rule_store.effective_rules(scope, None, GLOBAL)
    return [rule.rule_id for rule in rules]


def _stored(chats):
    with chats.persistence.db.transaction() as cursor:
        rows = cursor.execute("SELECT * FROM console_response_rule_bindings").fetchall()
    return [tuple(row) for row in rows]


@pytest.mark.parametrize("state", ["excluded", "disabled"])
def test_a_rule_choice_in_a_temporary_fork_is_kept_when_the_fork_is_saved(chats, state):
    fork = chats.register_fork_snapshot(_snapshot(chats))
    scope = RuleScope("chat", fork.id)
    assert _applied(chats, scope) == ["rule"]
    stored = _stored(chats)

    _choose(chats, scope, state)

    assert _applied(chats, scope) == []
    assert _stored(chats) == stored

    saved = RuleScope("chat", chats.promote_ephemeral_session(fork.id))

    assert [b.state for b in chats.response_rule_store.list_bindings(saved)] == [state]
    assert _applied(chats, saved) == []
    assert fork.id not in chats.response_rule_store._temporary


def test_a_saved_fork_is_not_declared_temporary(chats):
    fork = chats.register_fork_snapshot(_snapshot(chats, durable=True))

    assert not fork.ephemeral
    assert fork.id not in chats.response_rule_store._temporary


def test_a_fork_that_fails_to_open_leaves_no_rule_memory(chats, monkeypatch):
    snapshot = _snapshot(chats)

    def fail(*_args):
        raise RuntimeError("could not open")

    with monkeypatch.context() as patch:
        # The last step of opening a fork, after its rule memory began.
        patch.setattr(chats, "_activate_session", fail)
        with pytest.raises(RuntimeError, match="could not open"):
            chats.register_fork_snapshot(snapshot, activate=True)
    assert "fork" not in chats.response_rule_store._temporary

    fork = chats.register_fork_snapshot(snapshot)
    _choose(chats, RuleScope("chat", fork.id), "excluded")
    assert _applied(chats, RuleScope("chat", fork.id)) == []
