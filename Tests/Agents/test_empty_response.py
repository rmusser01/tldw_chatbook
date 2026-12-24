"""An empty model turn is not a finished answer.

TASK-26002. `run_agent_loop` returned RUN_DONE for any turn with no tool calls,
without checking it produced anything -- so a provider returning empty output
looked to the user exactly like the agent deciding it was finished. A named grep
for empty_response / blank response across Agents/ returned zero.

A single empty is a blip and is retried. Two consecutive empties from the same
provider and model are deterministic: something is wrong with the request or the
model, and asking again spends money to reach the same place.

The case that must NOT trip: a turn with tool calls and no text. That is the
normal shape of a model deciding to call a tool.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tldw_chatbook.Agents.agent_models import (
    AgentConfig,
    ModelTurn,
    RunBudget,
    ToolCall,
    ToolResult,
)
from tldw_chatbook.Agents.agent_runtime import (
    RUN_DONE,
    RUN_STUCK,
    STEP_MODEL_ERROR,
    LoopDeps,
    run_agent_loop,
)

#: TASK-48402 review round 11: a reply that is only a call it never finished.
_CUT_OFF_ONLY = '```tool_call\n{"name": "calculator", "argu'


def _run(script, *, provider="openai", model="gpt-x", traces=None):
    remaining = list(script)

    def call_model(messages, active_schemas):
        turn = remaining.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn

    deps = LoopDeps(
        call_model=call_model,
        invoke_tool=lambda c: ToolResult(ok=True, content="tool-ok"),
        spawn=lambda task: ToolResult(ok=True, content="x"),
        find_tools=lambda q: [],
        load_schemas=lambda _i, _m, _c: None,
        should_cancel=lambda: False,
        clock=lambda: 0.0,
        sleep=lambda s: None,
        on_trace_step=(traces if traces is not None else []).append,
    )
    cfg = AgentConfig(
        model=model,
        system_prompt="s",
        provider=provider,
        allowed_tools=("calculator",),
        budget=RunBudget(),
    )
    outcome = run_agent_loop(cfg, [{"role": "user", "content": "hi"}], [], deps)
    return outcome, remaining


def test_one_empty_then_a_real_answer_completes():
    """AC#3: a single blank is a blip, not a verdict."""
    outcome, remaining = _run([ModelTurn(text=""), ModelTurn(text="Tokyo.")])

    assert outcome.status == RUN_DONE
    assert outcome.final_text == "Tokyo."
    assert not remaining


def test_two_consecutive_empties_stop_the_run():
    """AC#2: deterministic emptiness must not be retried forever."""
    outcome, _ = _run([ModelTurn(text="")] * 6)

    assert outcome.status == RUN_STUCK


def test_the_terminal_message_names_the_provider_and_model():
    """AC#4: the user has to know what to go and fix."""
    outcome, _ = _run(
        [ModelTurn(text="")] * 4, provider="anthropic", model="claude-x"
    )

    summaries = " | ".join(str(s.summary) for s in outcome.steps)
    assert "anthropic" in summaries
    assert "claude-x" in summaries


@pytest.mark.parametrize("blank", ["", "   ", "\n", "\t\n  "])
def test_whitespace_only_counts_as_empty(blank):
    outcome, _ = _run([ModelTurn(text=blank)] * 4)

    assert outcome.status == RUN_STUCK


@pytest.mark.parametrize(
    ("reply", "retries"),
    [
        (_CUT_OFF_ONLY, []),
        ("", ["Empty response from 'openai' model 'gpt-x'; retrying (1 of 2)"]),
    ],
    ids=["cut-off", "empty"],
)
def test_only_an_empty_reply_is_asked_again(reply, retries):
    """TASK-48402 review round 13 reverses round 11: a reply that is only a
    cut-off call is not retried as empty, since a second try repeats the same
    long reply. An empty reply keeps its retry and its diagnostic."""
    traces = []
    outcome, remaining = _run(
        [ModelTurn(text=reply), ModelTurn(text="Tokyo.")], traces=traces
    )

    assert outcome.status == (RUN_STUCK if not retries else RUN_DONE)
    assert len(remaining) == (0 if retries else 1)
    assert [t.summary for t in traces if t.kind == STEP_MODEL_ERROR] == retries


#: TASK-48402 review round 12: the stuck copy says why the run stopped.
_EMPTY_COPY = (
    "2 consecutive empty responses from provider 'openai' model 'gpt-x' — "
    "stopping rather than retrying a deterministic fault"
)
#: Round 13: one cut-off reply is enough to stop. The summary is for the model
#: and the run log; the Console row names the provider as the status bar does
#: and adds the advice.
_CUT_OFF_COPY = (
    "The reply from provider 'openai' model 'gpt-x' stopped partway through a "
    "tool call, usually at its output limit, so the call did not run"
)
_CUT_OFF_ROW = (
    "Agent run stuck: The reply from OpenAI · gpt-x stopped partway through a "
    "tool call, probably because it hit the reply limit (Max tokens), so the "
    "call did not run. Ask for smaller steps, or raise Max tokens in Chat "
    "settings ▸ Model and generation (Ctrl+O)."
)
_CALL = ModelTurn(
    text="", tool_calls=(ToolCall(name="calculator", args={}, call_id="c1"),)
)


@pytest.mark.parametrize(
    ("replies", "copy", "asked"),
    [
        ([_CUT_OFF_ONLY, ""], _CUT_OFF_COPY, 1),
        (["", _CUT_OFF_ONLY], _CUT_OFF_COPY, 2),
        (["", ""], _EMPTY_COPY, 2),
    ],
    ids=["cut-off", "empty-then-cut-off", "empty"],
)
def test_the_stuck_copy_says_why_the_run_stopped(replies, copy, asked):
    """TASK-48402 review round 12: replies cut off inside a call were reported
    as empty, which is false and names no next step. Round 13: one such reply
    stops the run, after an empty one too. Empty replies keep their copy byte
    for byte."""
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    script = [ModelTurn(text=reply) for reply in replies] + [ModelTurn(text="x")]
    outcome, remaining = _run(script)

    assert outcome.status == RUN_STUCK and len(script) - len(remaining) == asked
    assert [s.summary for s in outcome.steps if s.kind == "error"] == [copy]
    resolution = SimpleNamespace(provider="openai", model="gpt-x")
    row = ConsoleChatController._agent_failure_visible_copy(outcome, resolution)
    assert row == (f"Agent run stuck: {copy}." if copy == _EMPTY_COPY else _CUT_OFF_ROW)
    assert ".." not in row and "stuck: Agent" not in row


def test_after_a_tool_round_a_cut_off_reply_still_stops_at_once():
    """Round 13: an empty reply and a tool round before it change nothing."""
    cut = ModelTurn(text="So far: 43.\n" + _CUT_OFF_ONLY)
    outcome, remaining = _run([ModelTurn(text=""), _CALL, cut, ModelTurn(text="x")])

    assert (outcome.status, outcome.final_text, len(remaining)) == (
        RUN_STUCK,
        "So far: 43.",
        1,
    )
    assert [s.summary for s in outcome.steps if s.kind == "error"] == [_CUT_OFF_COPY]


def test_a_tool_call_with_no_text_is_not_empty():
    """AC#5: the normal shape of a model calling a tool must not trip this."""
    outcome, _ = _run(
        [
            ModelTurn(
                text="",
                tool_calls=(ToolCall(name="calculator", args={}, call_id="c1"),),
            ),
            ModelTurn(text="It is 42."),
        ]
    )

    assert outcome.status == RUN_DONE
    assert outcome.final_text == "It is 42."


def test_the_empty_counter_resets_on_intervening_content():
    """Two empties SEPARATED by content are not 'consecutive'.

    The intervening turn has to be a TOOL CALL, not text: a turn with text and
    no calls is a finished answer and ends the run, so it could never sit in
    the middle of a sequence. (The first version of this test used text and was
    simply wrong about the loop's shape.)
    """
    outcome, remaining = _run(
        [
            ModelTurn(text=""),
            ModelTurn(
                text="",
                tool_calls=(ToolCall(name="calculator", args={}, call_id="c1"),),
            ),
            ModelTurn(text=""),
            ModelTurn(text="Tokyo."),
        ]
    )

    assert outcome.status == RUN_DONE
    assert outcome.final_text == "Tokyo."
    assert not remaining


def test_a_normal_answer_is_unaffected():
    outcome, _ = _run([ModelTurn(text="Tokyo.")])

    assert outcome.status == RUN_DONE
    assert outcome.final_text == "Tokyo."


# --- review round (2026-08-31): two holes found by driving the real loop ----


def test_a_fenced_tool_call_resets_the_empty_counter():
    """Review I1, proven empirically before the fix.

    The reset sat BEFORE the fence split, so only native `turn.tool_calls`
    reset the streak -- a call parsed out of fence text never did. Per the
    ADR-110 correction, fence providers are almost entirely local inference
    servers, which are exactly the flaky-empties population this task was
    written for: the guard misfired on its own target audience.
    """
    import json

    fence = "```tool_call\n" + json.dumps(
        {"name": "calculator", "arguments": {"expression": "6*7"}}
    ) + "\n```"

    outcome, remaining = _run(
        [
            ModelTurn(text=""),
            ModelTurn(text=fence),
            ModelTurn(text=""),
            ModelTurn(text="Tokyo."),
        ]
    )

    assert outcome.status == RUN_DONE, (
        f"fence call did not reset the streak: {outcome.status}"
    )
    assert outcome.final_text == "Tokyo."
    assert not remaining


@pytest.mark.parametrize("text", ["", _CUT_OFF_ONLY], ids=["empty", "cut-off"])
def test_an_empty_turn_never_persists_a_final_continuation(text):
    """Review I2. The continuation-persistence block ran BEFORE the empty
    check, so an empty turn carrying a state="complete" checkpoint durably
    persisted a FinalContinuation with empty content -- and the retry then
    re-asked with a *completed* checkpoint as the in-flight continuation,
    which the validators were never written for. Empty is a fault; classify
    it before persisting anything about it.
    """
    from tldw_chatbook.Agents.agent_models import ContinuationEventContext
    from tldw_chatbook.Provider_Contract.provider_continuation import (
        ContinuationRound,
        ProviderContinuationCheckpoint,
    )

    final = ProviderContinuationCheckpoint(
        schema_version=1,
        checkpoint_revision=1,
        provider="moonshot",
        protocol="chat_completions",
        model="kimi-k2-thinking",
        api_base_url="https://api.moonshot.ai/v1",
        state="complete",
        rounds=(
            ContinuationRound(
                assistant_content=text,
                reasoning_blocks=("private",),
                calls=(),
            ),
        ),
    )

    persisted = []
    remaining = [
        ModelTurn(text=text, provider_continuation=final),
        ModelTurn(text="Recovered."),
    ]

    def call_model(messages, active_schemas, current_continuation=None):
        return remaining.pop(0)

    deps = LoopDeps(
        call_model=call_model,
        invoke_tool=lambda c: ToolResult(ok=True, content="x"),
        spawn=lambda task: ToolResult(ok=True, content="x"),
        find_tools=lambda q: [],
        load_schemas=lambda _i, _m, _c: None,
        should_cancel=lambda: False,
        clock=lambda: 0.0,
        continuation_context=ContinuationEventContext(
            owner_message_id="assistant-owner",
            run_id="run-1",
            agent_kind="primary",
            durability="persistent",
        ),
        persist_provider_continuation=persisted.append,
        sleep=lambda s: None,
    )
    cfg = AgentConfig(
        model="kimi-k2-thinking",
        system_prompt="s",
        provider="moonshot",
        budget=RunBudget(),
    )
    outcome = run_agent_loop(cfg, [{"role": "user", "content": "hi"}], [], deps)

    assert persisted == [], (
        f"an empty turn persisted a continuation: {persisted}"
    )
    # Round 13: a cut-off reply is not asked again, so nothing recovers it.
    assert (outcome.status, outcome.final_text) == (
        (RUN_DONE, "Recovered.") if not text else (RUN_STUCK, "")
    )


def test_a_reply_budget_spent_thinking_stops_at_once():
    """TASK-47844: not an empty turn, so not generated a second time.

    Live, a llama.cpp reasoning model spent all 4,096 Max tokens thinking; the
    run retried the empty turn (a second ~3-minute generation) and then said
    "stuck" without naming Max tokens. The transport now raises the token-limit
    error instead of returning the empty reply, and the run ends on it.
    """
    from tldw_chatbook.Provider_Contract import ChatReplyBudgetExhaustedError

    error = ChatReplyBudgetExhaustedError("llama.cpp", provider="llama_cpp")
    # A retry would be answered by the second turn and finish RUN_DONE.
    with pytest.raises(ChatReplyBudgetExhaustedError):
        _run([error, ModelTurn(text="never asked")], provider="llama_cpp")
