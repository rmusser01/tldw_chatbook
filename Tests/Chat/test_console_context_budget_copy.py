"""TASK-34350: copy for a Console send the context budget cannot take.

The owner ruling (2026-10-03): a send over budget prompts to compact,
auto-compacts when that is enabled, or alerts when compacting cannot make
room. The alert must name what fills the window and the setting that changes
it, and say when the window is only assumed and where to set the real one.
"""

from __future__ import annotations

import pytest

from tldw_chatbook.Chat.console_context_budget_copy import (
    MAX_TOKENS_SETTING,
    MODEL_WINDOW_SETTING,
    ContextOverflowCause,
    agent_context_overflow_copy,
    compaction_hold_detail,
    compaction_prompt_copy,
    context_overflow_alert_copy,
)


def _alert(cause, *, estimated=False, **overrides):
    values = dict(
        model="gpt-test",
        window_tokens=4_096,
        window_estimated=estimated,
        response_tokens=4_096,
        input_ceiling_tokens=0,
    )
    values.update(overrides)
    return context_overflow_alert_copy(cause, **values)


@pytest.mark.parametrize("cause", list(ContextOverflowCause))
def test_every_alert_says_the_message_was_not_sent(cause) -> None:
    assert _alert(cause).startswith("Your message was not sent:")


def test_reservation_alert_names_max_tokens_and_its_value() -> None:
    copy = _alert(ContextOverflowCause.NO_INPUT_CAPACITY)

    assert "4,096-token context window" in copy
    assert "Max tokens (4,096)" in copy
    assert "compacting older turns cannot make room" in copy
    assert MAX_TOKENS_SETTING in copy


def test_mandatory_alert_names_what_fills_the_window() -> None:
    copy = _alert(
        ContextOverflowCause.MANDATORY_EXCEEDS,
        window_tokens=128_000,
        response_tokens=4_096,
        input_ceiling_tokens=121_344,
    )

    assert "system prompt, tools and attached context" in copy
    assert "121,344 tokens" in copy
    assert MAX_TOKENS_SETTING in copy


def test_nothing_to_compact_alert_offers_shortening_or_a_new_chat() -> None:
    copy = _alert(ContextOverflowCause.NOTHING_TO_COMPACT, window_tokens=32_000)

    assert "no older complete turns to compact" in copy
    assert "start a new chat" in copy


@pytest.mark.parametrize("cause", list(ContextOverflowCause))
def test_an_estimated_window_is_called_assumed_with_where_to_fix_it(cause) -> None:
    copy = _alert(cause, estimated=True)

    # Rewritten on purpose (review of #3057, R4 M13): the word is "assumed".
    assert "(assumed)" in copy and "is assumed, not known" in copy
    assert MODEL_WINDOW_SETTING in copy


@pytest.mark.parametrize("cause", list(ContextOverflowCause))
def test_a_verified_window_is_not_called_assumed(cause) -> None:
    copy = _alert(cause, estimated=False)

    assert "assumed" not in copy


def test_compaction_prompt_states_the_threshold_and_the_choice() -> None:
    copy = compaction_prompt_copy(
        used_tokens=1_650, budget_tokens=1_800, estimated=False
    )

    assert "1,650 of 1,800 tokens" in copy
    for choice in ("Compact and send", "Send without compacting", "Cancel"):
        assert choice in copy
    assert "assumed" not in copy


def test_compaction_prompt_flags_an_estimated_budget() -> None:
    copy = compaction_prompt_copy(
        used_tokens=30_000, budget_tokens=32_000, estimated=True
    )

    assert "an assumed context window" in copy
    assert MODEL_WINDOW_SETTING in copy


def test_hold_detail_gives_the_numbers_and_what_each_choice_does() -> None:
    usage, choices, _preview = compaction_hold_detail(
        used_tokens=1_650, budget_tokens=1_800, estimated=False
    )

    assert "1,650 of 1,800 tokens" in usage
    assert "assumed" not in usage
    assert "Nothing was sent" in choices
    assert "one extra model call" in choices
    assert "back in the composer" in choices


def test_hold_detail_names_the_trigger_and_the_policy_and_preview_routes() -> None:
    """TASK-33621.4 AC#1: tokens used, budget AND trigger; change the policy;
    and (owner decision 2026-10-27) a pointer to /rewind's own preview."""
    usage, choices, preview = compaction_hold_detail(
        used_tokens=1_656, budget_tokens=1_500, estimated=False, trigger_tokens=1_200
    )

    assert "1,656 of 1,500 tokens" in usage
    assert "1,200 tokens" in usage
    assert "80%" in usage
    assert "Change policy" in choices
    assert "Context and memory" in choices
    assert "/rewind" in preview
    assert "Summarize" in preview
    assert "preview" in preview


def test_hold_detail_flags_an_estimated_window() -> None:
    usage, _choices, _preview = compaction_hold_detail(
        used_tokens=30_000, budget_tokens=32_000, estimated=True
    )

    assert "an assumed context window" in usage
    assert MODEL_WINDOW_SETTING in usage


# TASK-47846: an agent run refused mid-run by its planned context budget. Live
# 2026-12-19 the user read only "Agent run failed: request exceeds model
# context budget." -- no model, no window, no way out.


def test_a_mid_run_refusal_on_an_assumed_window_says_so_and_where_to_set_it() -> None:
    copy = agent_context_overflow_copy(
        model="qwen3-8b", window_tokens=4_096, window_estimated=True
    )

    assert copy == (
        "Agent run stopped: its next request does not fit qwen3-8b's "
        "4,096-token context window (assumed) with room kept for the reply. "
        "Run /compact to summarize older turns, start a new chat, or lower "
        "Max tokens in Chat settings ▸ Model and generation (Ctrl+O). This "
        "model's context window is assumed, not known; if it is larger, set "
        "the real value in Settings ▸ Providers & Models (F4)."
    )


def test_a_mid_run_refusal_on_a_verified_window_is_not_called_assumed() -> None:
    copy = agent_context_overflow_copy(
        model="gpt-test", window_tokens=32_768, window_estimated=False
    )

    assert copy == (
        "Agent run stopped: its next request does not fit gpt-test's "
        "32,768-token context window with room kept for the reply. Run "
        "/compact to summarize older turns, start a new chat, or lower Max "
        "tokens in Chat settings ▸ Model and generation (Ctrl+O)."
    )


def test_a_mid_run_refusal_gives_what_the_request_needs_and_what_was_left() -> None:
    """TASK-47846 review: the refusal carries the numbers it compared."""
    copy = agent_context_overflow_copy(
        model="gpt-test",
        window_tokens=32_768,
        window_estimated=False,
        used_tokens=31_000,
        available_tokens=28_672,
    )

    assert copy.startswith(
        "Agent run stopped: its next request needs 31,000 tokens, but "
        "gpt-test's 32,768-token context window leaves 28,672 with room kept "
        "for the reply. Run /compact"
    )


def test_a_request_that_could_not_be_counted_does_not_blame_the_window() -> None:
    copy = agent_context_overflow_copy(
        model="gpt-test",
        window_tokens=32_768,
        window_estimated=True,
        cause="count_failed",
    )

    assert copy == (
        "Agent run stopped: the size of its next request could not be "
        "counted, so it was not sent. Try again, or start a new chat."
    )


def test_a_model_with_no_usable_limit_says_where_to_set_one() -> None:
    copy = agent_context_overflow_copy(
        model="gpt-test", window_tokens=None, window_estimated=False, cause="invalid_limit"
    )

    assert copy == (
        "Agent run stopped: there is no usable context window or Max tokens "
        "to check gpt-test's next request against, so it was not sent. Set "
        f"the model's context window in {MODEL_WINDOW_SETTING}, or check "
        f"{MAX_TOKENS_SETTING}."
    )
