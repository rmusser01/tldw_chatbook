"""TASK-34100.3.1 AC#7: an unavailable Retry anyway says why on the panel.

The delivery-unknown panel offered **Retry anyway** as a disabled button whose
only explanation was its hover tooltip, and that tooltip said "Retry response
is unavailable ..." although the button reads Retry anyway. Clicking a
disabled button does nothing (no UI change, no log line), so live users saw a
button that did nothing (TASK-34100.3's review, ``g3-verify-k3/30``). A press
that landed while a recovery action was already in flight also returned
silently.

Why Retry anyway is disabled for every ordinary composer send (its evidence
reads as not reconstructable) is TASK-33621.70's, not this file's: these
tests take a send that really is not reconstructable and check what the panel
says about it.

The recovery owners come from a real ``ConsoleDispatchRepository`` over a
file-backed ChaChaNotes database, reconciled the way a relaunch reads them.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from textual.app import App
from textual.widgets import Button, Static

from Tests.Chat.test_console_dispatch_recovery import (
    _acceptance,
    _database,
    _insert,
    _reconcile,
    _reconstructability,
    _start,
)
from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
    DISPATCH_RECOVERY_BUSY_COPY,
    ConsoleDispatchRecoveryRegion,
)

UNRECONSTRUCTABLE_TAIL = (
    "is unavailable because one-shot prefill or transient evidence cannot be "
    "reconstructed exactly."
)


def _relaunched_owner(tmp_path, *, started: bool, reconstructable: bool):
    """A dispatch owner as a relaunch reconciles it from the database."""
    truth = replace(
        _reconstructability(), evidence_reconstructable=reconstructable
    )
    tmp_path.mkdir(parents=True, exist_ok=True)
    db, conversation_id, repository = _database(tmp_path / "recovery.sqlite")
    try:
        checkpoint = _insert(
            db, repository, _acceptance(conversation_id, state_truth=truth)
        )
        if started:
            _start(repository, checkpoint)
        return _reconcile(repository, conversation_id)
    finally:
        db.close()


def _texts(region: ConsoleDispatchRecoveryRegion) -> list[str]:
    return [
        str(static.render())
        for static in region.query(Static)
        if static.display and not isinstance(static, Button)
    ]


class _Host(App):
    def __init__(self, recovery, intents: list) -> None:
        super().__init__()
        self._recovery = recovery
        self._intents = intents

    def compose(self):
        yield ConsoleDispatchRecoveryRegion(
            self._recovery,
            session_id="session-1",
            on_action=lambda *intent: self._intents.append(intent),
        )


def test_the_reason_names_the_action_it_disables(tmp_path) -> None:
    """Retry anyway's reason says Retry anyway, not Retry response."""
    started = _relaunched_owner(tmp_path / "started", started=True, reconstructable=False)
    accepted = _relaunched_owner(
        tmp_path / "accepted", started=False, reconstructable=False
    )

    retry_anyway = started.actions[0]
    retry_response = accepted.actions[0]
    assert (retry_anyway.label, retry_anyway.enabled) == ("Retry anyway", False)
    assert retry_anyway.disabled_reason == f"Retry anyway {UNRECONSTRUCTABLE_TAIL}"
    assert (retry_response.label, retry_response.enabled) == ("Retry response", False)
    assert retry_response.disabled_reason == f"Retry response {UNRECONSTRUCTABLE_TAIL}"


@pytest.mark.asyncio
async def test_an_unavailable_retry_anyway_says_why_on_the_panel(tmp_path) -> None:
    """The reason is drawn as text on the panel, not only as a tooltip."""
    recovery = _relaunched_owner(tmp_path, started=True, reconstructable=False)
    host = _Host(recovery, [])
    async with host.run_test(size=(100, 14)) as pilot:
        await pilot.pause()
        region = host.query_one(ConsoleDispatchRecoveryRegion)
        retry = region.query_one("#console-dispatch-recovery-retry_anyway", Button)
        assert retry.disabled

        reason = f"Retry anyway {UNRECONSTRUCTABLE_TAIL}"
        assert reason in _texts(region), _texts(region)
        line = next(
            static
            for static in region.query(Static)
            if str(static.render()) == reason
        )
        assert line.region.height > 0, "the reason line is not painted"
        assert str(region.query_one("#console-dispatch-recovery-copy", Static).render()) == (
            "Response delivery status is unknown."
        )


@pytest.mark.asyncio
async def test_available_actions_add_no_reason_line(tmp_path) -> None:
    """A panel whose actions are all available keeps its two text lines."""
    recovery = _relaunched_owner(tmp_path, started=True, reconstructable=True)
    host = _Host(recovery, [])
    async with host.run_test(size=(100, 14)) as pilot:
        await pilot.pause()
        region = host.query_one(ConsoleDispatchRecoveryRegion)
        assert not region.query_one(
            "#console-dispatch-recovery-retry_anyway", Button
        ).disabled
        assert _texts(region) == [
            "Response delivery status is unknown.",
            "Retry anyway may send a duplicate request because delivery status is unknown.",
        ]


@pytest.mark.asyncio
async def test_a_press_while_an_action_is_in_flight_says_why(tmp_path) -> None:
    """A press landing after the owner went in flight, before the panel
    repainted, used to return silently. It now shows the busy state at once
    and forwards nothing."""
    recovery = _relaunched_owner(tmp_path, started=True, reconstructable=True)
    intents: list = []
    host = _Host(recovery, intents)
    async with host.run_test(size=(100, 14)) as pilot:
        await pilot.pause()
        region = host.query_one(ConsoleDispatchRecoveryRegion)
        retry = region.query_one("#console-dispatch-recovery-retry_anyway", Button)
        warning = region.query_one("#console-dispatch-recovery-warning", Static)

        # Another surface claimed the owner: the model is now in flight, and
        # the panel's repaint is still queued when the click is handled.
        region.sync_recovery("session-1", recovery.with_in_flight(True))
        assert not retry.disabled
        region.on_button_pressed(Button.Pressed(retry))

        assert intents == []
        assert retry.disabled
        assert str(warning.render()) == DISPATCH_RECOVERY_BUSY_COPY
