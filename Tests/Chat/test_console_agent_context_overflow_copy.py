"""TASK-47846: an agent run refused mid-run by its context budget says why.

Live 2026-12-19: llama_cpp with an unverified context window (planned as
4,096 tokens), Full agent tools. The run died after two rounds with only
"Agent run failed: request exceeds model context budget." -- no model, no
window, not that the window was assumed, and no fix.

Real bridge, real first-request plan and agent loop; only the provider stream
is scripted. A small window makes the plan compact (it carries an input
ceiling), and the first reply's long text makes the second request outgrow it.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_agent_bridge import (
    _bridge_with_gateway,
    _ChunkGateway,
    _run,
    _test_resolution,
)
from tldw_chatbook.Agents.agent_models import AgentConfig, ContextOverflowFacts
from tldw_chatbook.Chat.console_agent_preparation import _word_context_overflow
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_context_budget_copy import (
    MAX_TOKENS_SETTING,
    MODEL_WINDOW_SETTING,
)
from tldw_chatbook.Utils.token_counter import ContextWindowResolution

pytestmark = pytest.mark.bootstrap_profile

_FIND_TOOLS = (
    '```tool_call\n{"name": "find_tools", "arguments": {"query": "notes"}}\n```'
)


@pytest.mark.parametrize("verified", [False, True], ids=["assumed", "verified"])
def test_a_run_that_outgrows_its_window_names_it_and_the_fix(
    tmp_path, verified, monkeypatch
):
    from tldw_chatbook.Agents import agent_service

    recorded = []
    monkeypatch.setattr(
        agent_service,
        "persist_failure",
        lambda component, event, error, *, level=logging.ERROR: recorded.append(
            (event, type(error).__name__, level)
        ),
    )
    gateway = _ChunkGateway([["word " * 3000 + _FIND_TOOLS], ["never sent"]])
    bridge, _db, store, session, assistant_id = _bridge_with_gateway(
        tmp_path, gateway
    )

    outcome = _run(
        bridge,
        store,
        session,
        assistant_id,
        resolution=_test_resolution(
            model="local-model",
            max_tokens=1024,
            context_window=ContextWindowResolution(3000, "default", verified),
        ),
    )

    # Refused before the second request went out, for the context budget.
    assert gateway.calls == 1
    # PR #4319 review round 3: the refusal is the product's, on purpose, so
    # its failure record is a warning, not an error.
    assert recorded == [
        ("agent_run_failed", "ContextBudgetExceeded", logging.WARNING)
    ]
    assert outcome.status == "error"
    # PR #4319 review (Minor 5): the outcome kept the live exception, whose
    # traceback pinned the request payload's frames; it keeps the facts.
    facts = outcome.console_context_overflow
    assert not isinstance(facts, BaseException)
    assert facts == ContextOverflowFacts(
        "over_budget", facts.used, facts.available, facts.window_tokens
    )
    assert outcome.steps[-1].summary == "request exceeds model context budget"
    copy = ConsoleChatController._agent_failure_visible_copy(outcome)
    assert "exceeds model context budget" not in copy
    assert copy.startswith("Agent run stopped: ")
    window = "local-model's 3,000-token context window"
    assert (window + (" (assumed)" if not verified else " leaves")) in copy
    # TASK-47846 review: the numbers compared, the plan's input ceiling here.
    assert copy.startswith("Agent run stopped: its next request needs ")
    assert MAX_TOKENS_SETTING in copy
    assert (MODEL_WINDOW_SETTING in copy) is not verified


def _overflow_outcome(error):
    return SimpleNamespace(console_context_overflow=error, console_copy=None)


@pytest.mark.parametrize("verified", [False, True], ids=["assumed", "verified"])
def test_the_window_named_is_the_model_limit_when_that_was_compared(verified):
    """TASK-47846 review: the run compared the model's own limit (8,192), not
    the plan's window (262,144); the copy named the plan's."""
    outcome = _overflow_outcome(
        ContextOverflowFacts(
            cause="over_budget", used=9_000, available=7_168, window_tokens=8_192
        )
    )
    resolution = SimpleNamespace(
        model="qwen", context_window=ContextWindowResolution(262_144, "server metadata", verified)
    )

    _word_context_overflow(
        outcome, resolution, AgentConfig(model="qwen", system_prompt="s"), "llama_cpp"
    )

    assert "qwen's 8,192-token context window (assumed) leaves 7,168" in outcome.console_copy
    assert "262,144" not in outcome.console_copy


def test_a_count_failure_is_not_worded_as_a_window_overflow():
    outcome = _overflow_outcome(
        ContextOverflowFacts(
            cause="count_failed", used=None, available=None, window_tokens=None
        )
    )
    resolution = SimpleNamespace(
        model="qwen", context_window=ContextWindowResolution(4_096, "default", False)
    )

    _word_context_overflow(
        outcome, resolution, AgentConfig(model="qwen", system_prompt="s"), "llama_cpp"
    )

    assert outcome.console_copy.startswith(
        "Agent run stopped: the size of its next request could not be counted"
    )
    assert "window" not in outcome.console_copy
