"""TASK-33621.5 AC#2: the card's Impact line comes from a recorded fact.

"Impact: The provider was not contacted" was hard-coded on every trace card,
including after the provider had answered HTTP 429. The line now follows the
controller's provider-contacted record (yes, no or unknown).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tldw_chatbook.Chat.console_trace_call_recovery import (
    TraceCallProviderContact,
    TraceProviderRejection,
)
from tldw_chatbook.Chat.console_turn_preparation import (
    ConsolePreparationPauseKind,
    ConsoleTurnPreparationState,
)
from tldw_chatbook.UI.Console_Modules.provider_continuation_recovery import (
    _trace_call_copy,
    trace_call_recovery_state,
)

pytestmark = pytest.mark.bootstrap_profile

NOT_CONTACTED = "Impact: The provider was not contacted. Choose how to continue."


def _paused(kind: ConsolePreparationPauseKind) -> SimpleNamespace:
    return SimpleNamespace(
        preparation_id="p1",
        state=ConsoleTurnPreparationState.PAUSED,
        pause_kind=kind,
    )


def _impact(kind, contact) -> str:
    state = trace_call_recovery_state(_paused(kind), provider_contact=contact)
    copy = _trace_call_copy(state)
    return NOT_CONTACTED if copy is None else copy[2]


@pytest.mark.parametrize(
    ("contact", "impact"),
    [
        (TraceCallProviderContact("no"), NOT_CONTACTED),
        (None, "Impact: It is not known whether the provider was contacted."),
        (
            TraceCallProviderContact("unknown"),
            "Impact: It is not known whether the provider was contacted.",
        ),
        (
            TraceCallProviderContact("yes"),
            "Impact: The provider was contacted earlier in this send; this "
            "request was not sent.",
        ),
        (
            TraceCallProviderContact(
                "yes", TraceProviderRejection("Anthropic", 504, "gateway timed out")
            ),
            "Impact: Anthropic was contacted; no reply arrived. Note: the "
            "automatic retry was not sent",
        ),
    ],
)
def test_a_trace_call_card_says_what_was_recorded(contact, impact) -> None:
    assert _impact(ConsolePreparationPauseKind.TRACE_CALL, contact).startswith(impact)


def test_a_recorded_refusal_leads_and_names_status_and_meaning() -> None:
    state = trace_call_recovery_state(
        _paused(ConsolePreparationPauseKind.TRACE_CALL),
        provider_contact=TraceCallProviderContact(
            "yes", TraceProviderRejection("OpenAI", 429, "rate limit exceeded")
        ),
    )
    title, problem, _impact_line = _trace_call_copy(state)
    assert title == "OpenAI returned HTTP 429 (rate limit exceeded)"
    assert problem == "Problem: OpenAI returned HTTP 429 (rate limit exceeded)."


@pytest.mark.parametrize(
    "kind",
    [
        ConsolePreparationPauseKind.TRACE_PROVENANCE,
        ConsolePreparationPauseKind.TEMPORARY_CAPTURE,
    ],
)
def test_pauses_before_any_call_still_say_not_contacted(kind) -> None:
    """Both pause before dispatch; a stray record never reaches their card."""
    contact = TraceCallProviderContact("yes")
    assert _impact(kind, contact) == NOT_CONTACTED


@pytest.mark.asyncio
@pytest.mark.parametrize("unconfirmed", [False, True])
async def test_an_unconfirmed_capture_makes_send_without_capture_primary(
    unconfirmed,
) -> None:
    """Review follow-up: after Capture-On Retry was refused as unconfirmed,
    Retry can never succeed, yet it stayed the primary action."""
    from textual.app import App
    from textual.widgets import Button

    from tldw_chatbook.UI.Console_Modules.provider_continuation_recovery import (
        TraceCallRecoveryCallout,
    )

    contact = TraceCallProviderContact(
        "yes",
        TraceProviderRejection("OpenAI", 429, "rate limit exceeded"),
        capture_unconfirmed=unconfirmed,
    )
    state = trace_call_recovery_state(
        _paused(ConsolePreparationPauseKind.TRACE_CALL), provider_contact=contact
    )

    class _Host(App):
        def compose(self):
            yield TraceCallRecoveryCallout(state=state, on_action=lambda *_: None)

    host = _Host()
    async with host.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        retry = host.query_one("#console-trace-retry", Button)
        send_without = host.query_one("#console-trace-send-without", Button)
        assert retry.display and send_without.display
        assert (retry.variant == "primary") is not unconfirmed
        assert (send_without.variant == "primary") is unconfirmed


@pytest.mark.asyncio
@pytest.mark.parametrize("trimmed", [0, 3])
async def test_a_trimmed_history_names_the_trim_and_leads_with_send_without_capture(
    trimmed,
) -> None:
    """TASK-45922: a send refused because its request left out earlier
    messages to fit the window says so and what to do, and Retry (which
    stops at the same card) is not the lead. Untrimmed, the card is as it was."""
    from textual.app import App
    from textual.widgets import Button, Static

    from tldw_chatbook.UI.Console_Modules.provider_continuation_recovery import (
        TraceCallRecoveryCallout,
    )

    state = trace_call_recovery_state(
        _paused(ConsolePreparationPauseKind.TRACE_CALL),
        provider_contact=TraceCallProviderContact("no", history_trimmed=trimmed),
    )

    class _Host(App):
        def compose(self):
            yield TraceCallRecoveryCallout(state=state, on_action=lambda *_: None)

    host = _Host()
    async with host.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        title = str(host.query_one("#console-trace-title", Static).content)
        _owner, problem, impact = (
            str(row.content) for row in host.query(".console-trace-detail")
        )
        retry = host.query_one("#console-trace-retry", Button)
        send_without = host.query_one("#console-trace-send-without", Button)
        assert title == "Trace capture blocked"
        if trimmed:
            assert problem == (
                "Problem: Earlier messages were left out to fit the model's "
                "context window (3 dropped), and trace capture cannot record a "
                "request that drops history it already recorded."
            )
            assert impact == (
                "Impact: The provider was not contacted. Later messages stop "
                "here too until the chat is compacted. Choose Send without "
                "capture for this one. To keep capturing, run /compact (or "
                "Compact now in Chat settings ▸ Context and memory, Ctrl+O) "
                "before your next message; to keep sending without a trace, "
                "turn Capture off for this chat."
            )
        else:
            assert problem == "Problem: Trace capture could not be saved."
            assert impact == NOT_CONTACTED
        assert retry.display and retry.variant == "warning"
        assert send_without.display
        assert send_without.variant == ("primary" if trimmed else "warning")
