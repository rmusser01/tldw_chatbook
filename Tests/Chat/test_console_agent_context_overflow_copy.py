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

import pytest

from Tests.Chat.test_console_agent_bridge import (
    _bridge_with_gateway,
    _ChunkGateway,
    _run,
    _test_resolution,
)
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
def test_a_run_that_outgrows_its_window_names_it_and_the_fix(tmp_path, verified):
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
    assert outcome.status == "error"
    assert outcome.steps[-1].summary == "request exceeds model context budget"
    copy = ConsoleChatController._agent_failure_visible_copy(outcome)
    assert "exceeds model context budget" not in copy
    assert copy.startswith("Agent run stopped: ")
    window = "local-model's 3,000-token context window"
    assert (window + (" (assumed)" if not verified else " with")) in copy
    assert MAX_TOKENS_SETTING in copy
    assert (MODEL_WINDOW_SETTING in copy) is not verified
