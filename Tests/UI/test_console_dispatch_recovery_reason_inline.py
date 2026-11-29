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

import time
from dataclasses import replace

import pytest
from textual.app import App
from textual.widgets import Button, Static

from Tests.Chat.test_console_dispatch_recovery import (
    _acceptance,
    _database,
    _insert,
    _NoReplayGateway,
    _reconcile,
    _reconstructability,
    _restored_store,
    _start,
)
from Tests.private_profile import private_profile_test
from Tests.UI.test_console_dictation import _mounted_console, _ready_host
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_predispatch_block import (
    RETRY_DISABLED_REASON as PREDISPATCH_RETRY_DISABLED_REASON,
)
from tldw_chatbook.Chat.console_predispatch_block import note_predispatch_block
from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
    DISPATCH_RECOVERY_BUSY_COPY,
    ConsoleDispatchRecoveryRegion,
)

#: The accepted owner's model reason is dev's copy, unchanged; it stays the
#: button's tooltip.
RETRY_RESPONSE_REASON = (
    "Retry response is unavailable because one-shot prefill or transient "
    "evidence cannot be reconstructed exactly."
)
#: What the accepted panel draws instead (review r2 F4): the model copy on
#: every accepted panel was jargon, and false for an ordinary composer send
#: (TASK-33621.70, live ``g04v6-v2o/16``).
RETRY_RESPONSE_PANEL_REASON = "Retry response: can't resend exactly. Discard, then Resend."
#: Plain words that fit on the buttons' row at 80 columns (review r1): the
#: earlier "Retry anyway is unavailable because one-shot prefill or transient
#: evidence cannot be reconstructed exactly." wrapped to three lines there and
#: only its first, "Retry anyway is unavailable because", was painted.
RETRY_ANYWAY_REASON = "Retry anyway: can't resend exactly."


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
    assert retry_anyway.disabled_reason == RETRY_ANYWAY_REASON
    assert (retry_response.label, retry_response.enabled) == ("Retry response", False)
    assert retry_response.disabled_reason == RETRY_RESPONSE_REASON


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

        # Text only: this bare App has none of the Console's stylesheet, so
        # what is painted is pinned by the mounted test below.
        assert _texts(region) == [
            "Response delivery status is unknown.",
            # Dev's duplicate warning stays: a genuine unknown delivery shows
            # it even while Retry anyway is unavailable
            # (test_console_trace_recovery_after_provider_error.py).
            "Retry anyway may send a duplicate request because delivery status is unknown.",
            RETRY_ANYWAY_REASON,
        ]
        reason = region.query_one("#console-dispatch-recovery-reason", Static)
        assert reason.parent is region.query_one("#console-dispatch-recovery-actions")


@pytest.mark.asyncio
async def test_a_panel_without_a_warning_says_why_on_its_warning_line(
    tmp_path,
) -> None:
    """An accepted turn's panel has no warning, so the reason takes that
    line instead of the buttons' row, and it is back once an action ends. It
    is drawn in plain words with the way out; the button's tooltip keeps the
    model's copy (review r2 F4)."""
    recovery = _relaunched_owner(tmp_path, started=False, reconstructable=False)
    intents: list = []
    host = _Host(recovery, intents)
    async with host.run_test(size=(100, 14)) as pilot:
        await pilot.pause()
        region = host.query_one(ConsoleDispatchRecoveryRegion)
        warning = region.query_one("#console-dispatch-recovery-warning", Static)
        retry = region.query_one("#console-dispatch-recovery-retry_response", Button)
        assert retry.disabled
        assert retry.tooltip == RETRY_RESPONSE_REASON
        assert str(warning.render()) == RETRY_RESPONSE_PANEL_REASON
        assert "one-shot prefill" not in " ".join(_texts(region))
        assert not region.query("#console-dispatch-recovery-reason")

        region.query_one("#console-dispatch-recovery-discard", Button).press()
        await pilot.pause()
        assert str(warning.render()) == "Discarding…"
        intents[0][3]()  # the outcome arrived
        await pilot.pause()
        assert str(warning.render()) == RETRY_RESPONSE_PANEL_REASON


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



def _painted_rows(screen, widget) -> tuple[int, int]:
    """``(rows the compositor paints, rows the widget has)`` for ``widget``.

    A widget outside the compositor map (not laid out yet, or scrolled out
    of every clip) paints nothing.
    """
    try:
        geometry = screen.find_widget(widget)
    except Exception:  # noqa: BLE001 -- not in the compositor map: not painted
        return 0, widget.size.height
    return geometry.region.intersection(geometry.clip).height, widget.size.height


class _ScreenReadGateway(_NoReplayGateway):
    """The Chat-level double plus the read the mounted Console polls.

    The Console's 0.25 s credential-readiness poll reads
    ``cached_context_window`` from the runtime's gateway; the bare double has
    no such method, so a poll landing after the swap failed the test from a
    timer (review r1). ``test_console_restored_dispatch_recovery.py`` pairs
    its gateway the same way.
    """

    def cached_context_window(self, _selection):
        return 4096


_LAYOUT_SETTLE_SECONDS = 10.0


async def _until_laid_out(pilot, screen, widgets) -> None:
    """Wait until every widget has a size and a place in the compositor map."""
    deadline = time.monotonic() + _LAYOUT_SETTLE_SECONDS
    while time.monotonic() < deadline:
        await pilot.pause(0.05)
        if all(
            widget.size.height > 0 and _painted_rows(screen, widget)[0] > 0
            for widget in widgets
        ):
            break
    # Two more frames, so a layout that is still settling shows its final rows.
    await pilot.pause(0.05)
    await pilot.pause(0.05)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "width"),
    [
        ("dispatch-started", 80),
        ("dispatch-started", 120),
        ("accepted", 80),
        ("not-sent", 80),
    ],
)
@private_profile_test
async def test_the_whole_reason_and_both_buttons_are_painted(
    tmp_path, kind, width, request
) -> None:
    """At 80 columns a reason on a row of its own left neither button on
    screen (the panel's max-height is 8, live ``g04v6-oai/10``): Discard, the
    one working action, was below the fold. Beside the buttons, a reason that
    wraps is clipped to its first line, "Retry anyway is unavailable because"
    (review r1, live ``g04v6-oai/11``), so every row of the reason and of both
    buttons must be painted, not just one. 120 columns is a control width.
    Mounted on the real Console screen, so the panel has its real stylesheet
    and ``ds-panel`` chrome."""
    truth = replace(_reconstructability(), evidence_reconstructable=False)
    db, conversation_id, repository = _database(tmp_path / "restored.sqlite")
    checkpoint = _insert(
        db, repository, _acceptance(conversation_id, state_truth=truth)
    )
    if kind == "dispatch-started":
        _start(repository, checkpoint)
    if kind == "not-sent":
        note_predispatch_block(checkpoint.assistant_message_id)
    expected_reason = {
        "dispatch-started": RETRY_ANYWAY_REASON,
        "accepted": RETRY_RESPONSE_PANEL_REASON,
        "not-sent": PREDISPATCH_RETRY_DISABLED_REASON,
    }[kind]
    store, session_id = _restored_store(db, conversation_id)
    gateway = _ScreenReadGateway(db)
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="llama_cpp",
        model="test-model",
        agent_runtime_enabled=False,
    )
    retry_id = "retry_anyway" if kind == "dispatch-started" else "retry_response"
    _app, host = _ready_host()
    try:
        async with host.run_test(size=(width, 24)) as pilot:
            console = await _mounted_console(host, pilot)
            runtime = console._console_runtime()
            runtime.set_chat_store(store)
            runtime.set_provider_gateway(gateway)
            runtime.set_chat_controller(controller)
            runtime.attach_view(console)
            console._sync_console_composer_action_state(can_save_chatbook=False)
            await pilot.pause()
            region = console.query_one(
                "#console-dispatch-recovery", ConsoleDispatchRecoveryRegion
            )
            assert region.display is True
            retry = region.query_one(f"#console-dispatch-recovery-{retry_id}", Button)
            discard = region.query_one("#console-dispatch-recovery-discard", Button)
            assert retry.disabled and not discard.disabled
            reason = next(
                (
                    static
                    for static in region.query(Static)
                    if not isinstance(static, Button)
                    and str(static.render()) == expected_reason
                ),
                None,
            )
            assert reason is not None, _texts(region)

            await _until_laid_out(pilot, host.screen, (retry, discard, reason))
            painted = {
                "discard": _painted_rows(host.screen, discard),
                str(retry.label): _painted_rows(host.screen, retry),
                "reason": _painted_rows(host.screen, reason),
            }
            assert all(
                rows == height and height >= 1
                for rows, height in painted.values()
            ), painted
    finally:
        db.close_connection()
