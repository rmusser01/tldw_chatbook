"""TASK-34100.3.1 AC#7: an unavailable Retry anyway says why on the panel.

The delivery-unknown panel offered **Retry anyway** as a disabled button whose
only explanation was its hover tooltip. Clicking a disabled button does
nothing (no UI change, no log line), so live users saw a button that did
nothing (TASK-34100.3's review, ``g3-verify-k3/30``). A press that landed
while a recovery action was already in flight also returned silently.

When Retry is disabled, and its words, are TASK-33621.70's: the panel draws
the model's reason (``CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON``) whole,
as dev's own tests pin it for the tooltip and the refusal. These tests take a
send that really is not reconstructable and check what the panel says.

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
from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_DISPATCH_DUPLICATE_WARNING,
    CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON,
)
from tldw_chatbook.Chat.console_predispatch_block import (
    RETRY_DISABLED_REASON as PREDISPATCH_RETRY_DISABLED_REASON,
)
from tldw_chatbook.Chat.console_predispatch_block import note_predispatch_block
from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
    DISPATCH_RECOVERY_BUSY_COPY,
    ConsoleDispatchRecoveryRegion,
)
from tldw_chatbook.Widgets.Console.console_background_effect import (
    active_console_transcript,
)

#: The model's reason for both retry actions (TASK-33621.70), drawn whole.
REASON = CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON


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


def test_both_retry_actions_carry_the_models_reason(tmp_path) -> None:
    """Retry anyway and Retry response give the model's one reason, which
    names neither label ("Retry is unavailable ..."), so it is true for both
    and the panel draws it as it is."""
    started = _relaunched_owner(tmp_path / "started", started=True, reconstructable=False)
    accepted = _relaunched_owner(
        tmp_path / "accepted", started=False, reconstructable=False
    )

    retry_anyway = started.actions[0]
    retry_response = accepted.actions[0]
    assert (retry_anyway.label, retry_anyway.enabled) == ("Retry anyway", False)
    assert retry_anyway.disabled_reason == REASON
    assert (retry_response.label, retry_response.enabled) == ("Retry response", False)
    assert retry_response.disabled_reason == REASON


@pytest.mark.asyncio
async def test_an_unavailable_retry_anyway_says_why_on_the_panel(tmp_path) -> None:
    """The reason is drawn as text on the panel, not only as a tooltip, on a
    line of its own between the duplicate warning and the buttons."""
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
            CONSOLE_DISPATCH_DUPLICATE_WARNING,
            REASON,
        ]
        assert [child.id for child in region.children] == [
            "console-dispatch-recovery-copy",
            "console-dispatch-recovery-warning",
            "console-dispatch-recovery-reason",
            "console-dispatch-recovery-actions",
        ]


@pytest.mark.asyncio
async def test_a_panel_without_a_warning_says_why_on_its_warning_line(
    tmp_path,
) -> None:
    """An accepted turn's panel has no warning, so the reason takes that
    line, and it is back once an action ends. The line and the button's
    tooltip are the model's copy."""
    recovery = _relaunched_owner(tmp_path, started=False, reconstructable=False)
    intents: list = []
    host = _Host(recovery, intents)
    async with host.run_test(size=(100, 14)) as pilot:
        await pilot.pause()
        region = host.query_one(ConsoleDispatchRecoveryRegion)
        warning = region.query_one("#console-dispatch-recovery-warning", Static)
        retry = region.query_one("#console-dispatch-recovery-retry_response", Button)
        assert retry.disabled
        assert retry.tooltip == REASON
        assert str(warning.render()) == REASON
        assert not region.query("#console-dispatch-recovery-reason")

        region.query_one("#console-dispatch-recovery-discard", Button).press()
        await pilot.pause()
        assert str(warning.render()) == "Discarding…"
        intents[0][3]()  # the outcome arrived
        await pilot.pause()
        assert str(warning.render()) == REASON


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
            CONSOLE_DISPATCH_DUPLICATE_WARNING,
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
    """Every row of the reason and of both buttons is painted, at 80 columns
    too, and the transcript keeps the rows it has on dev. ``.ds-panel``'s
    padding (1 row top and bottom) outranked the region's own, so a cap of
    8 rows left four for the copy, the two-line duplicate warning and the
    buttons: a reason on a row of its own pushed both buttons below the fold
    (live ``g04v6-oai/10``), and beside the buttons the model's reason had
    38 cells, wrapped to four lines and only "Retry is unavailable because
    the" was painted (``g04v6-cr-fixes/01``). Raising the cap to 10 instead
    left the transcript no visible row at 80x24 (re-review item 3). The
    reason sits on its own line above the buttons, the panel drops its
    vertical padding, and the cap stays 8. 120 columns is a control width.
    Mounted on the real Console screen, so the panel has its real
    stylesheet and ``ds-panel`` chrome."""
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
        "dispatch-started": REASON,
        "accepted": REASON,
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
            # Above the buttons, in no more rows than dev's panel, and the
            # transcript keeps dev's two visible rows at 80x24 (re-review
            # item 3: with a 10-row panel it had none).
            assert reason.region.bottom <= retry.region.y, (reason.region, retry.region)
            assert region.outer_size.height <= 8, region.outer_size
            transcript = active_console_transcript(console)
            assert transcript is not None
            assert _painted_rows(host.screen, transcript)[0] >= 2, (
                transcript.region,
                region.region,
            )
    finally:
        db.close_connection()


def _held_owner(
    tmp_path, monkeypatch, *, started=False, reconstructable=True, stopped=True
):
    """A relaunched card whose Retry stopped at the Ask threshold (TASK-46522);
    with ``stopped=False``, the same card before any stop.

    Returns ``(db, store, session_id, assistant_message_id)``; the caller
    closes ``db``. The module's records are this test's own.
    """
    from collections import OrderedDict

    from tldw_chatbook.Chat import console_predispatch_block as predispatch
    from tldw_chatbook.Chat.console_context_budget_copy import THRESHOLD_STOP_COPY

    monkeypatch.setattr(predispatch, "_HELD", OrderedDict())
    monkeypatch.setattr(predispatch, "_NOTED", OrderedDict())
    truth = replace(_reconstructability(), evidence_reconstructable=reconstructable)
    db, conversation_id, repository = _database(tmp_path / "restored.sqlite")
    checkpoint = _insert(
        db, repository, _acceptance(conversation_id, state_truth=truth)
    )
    if started:
        _start(repository, checkpoint)
    store, session_id = _restored_store(db, conversation_id)
    if stopped:  # the seam every Ask stop after commit goes through
        predispatch.block_copy(
            store, session_id, checkpoint.assistant_message_id, THRESHOLD_STOP_COPY
        )
    return db, store, session_id, checkpoint.assistant_message_id


@pytest.mark.parametrize("disabled", ["unreconstructable", "not-sent", "in-flight"])
def test_send_without_compacting_is_disabled_with_retrys_reason(
    tmp_path, monkeypatch, disabled
) -> None:
    """TASK-46522 review: the hold's answer is that Retry, so it is disabled
    exactly when the Retry is, with the Retry's reason."""
    from tldw_chatbook.Chat.console_chat_models import (
        CONSOLE_DISPATCH_IN_FLIGHT_REASON,
        ConsoleDispatchRecoveryActionId,
    )
    from tldw_chatbook.Chat.console_predispatch_block import claim_offered_action
    from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
        derive_dispatch_recovery_presentation,
    )

    db, store, session_id, message_id = _held_owner(
        tmp_path, monkeypatch, reconstructable=disabled != "unreconstructable"
    )
    try:
        if disabled == "not-sent":
            note_predispatch_block(message_id)
        if disabled == "in-flight":
            claimed, refusal = claim_offered_action(
                store,
                session_id,
                store.dispatch_recovery_for_session(session_id),
                ConsoleDispatchRecoveryActionId.RETRY_RESPONSE,
            )
            assert claimed is not None, refusal
        shown = derive_dispatch_recovery_presentation(
            store.dispatch_recovery_for_presentation(session_id)
        )
        rows = {
            action.action_id: (action.label, action.enabled, action.disabled_reason)
            for action in shown.actions
        }
        reason = {
            "unreconstructable": REASON,
            "not-sent": PREDISPATCH_RETRY_DISABLED_REASON,
            "in-flight": CONSOLE_DISPATCH_IN_FLIGHT_REASON,
        }[disabled]
        assert rows["retry_response"] == ("Retry response", False, reason)
        assert rows["send_uncompacted"] == ("Send without compacting", False, reason)
    finally:
        db.close_connection()


@pytest.mark.parametrize("stopped", [True, False], ids=["offering", "not-offering"])
def test_a_discard_press_shows_send_without_compacting_only_if_the_card_offered_it(
    tmp_path, monkeypatch, stopped
) -> None:
    """TASK-46522 review r2: while a press of the card is in flight, the
    disabled Send without compacting is shown only on a card that offered it
    when pressed; a Discard press of any other card does not grow one."""
    from tldw_chatbook.Chat.console_chat_models import (
        CONSOLE_DISPATCH_IN_FLIGHT_REASON,
        ConsoleDispatchRecoveryActionId,
    )
    from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
        derive_dispatch_recovery_presentation,
    )

    db, store, session_id, _message_id = _held_owner(
        tmp_path, monkeypatch, stopped=stopped
    )
    try:
        claimed = store.claim_dispatch_recovery_action(
            session_id, ConsoleDispatchRecoveryActionId.DISCARD
        )
        assert claimed is not None and claimed.in_flight
        shown = derive_dispatch_recovery_presentation(
            store.dispatch_recovery_for_presentation(session_id)
        )
        offer = ("Send without compacting", False, CONSOLE_DISPATCH_IN_FLIGHT_REASON)
        assert [
            (action.label, action.enabled, action.disabled_reason)
            for action in shown.actions
        ] == [
            ("Retry response", False, CONSOLE_DISPATCH_IN_FLIGHT_REASON),
            *([offer] if stopped else []),
            ("Discard", False, CONSOLE_DISPATCH_IN_FLIGHT_REASON),
        ]
    finally:
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["accepted", "dispatch-started"])
@private_profile_test
async def test_send_without_compacting_is_painted_whole_beside_retry_at_80_columns(
    tmp_path, monkeypatch, kind, request
) -> None:
    """TASK-46522: once a card's Retry stopped at the Ask compaction threshold,
    the card offers Send without compacting between its Retry and Discard
    (warned "Send anyway" on a delivery-unknown card, under its two-line
    duplicate warning). At 80 columns every button is painted whole, label
    and padding, every row and column, on the real Console screen; the panel
    stays within 8 rows and the transcript keeps its two visible rows."""
    db, store, session_id, _message_id = _held_owner(
        tmp_path, monkeypatch, started=kind == "dispatch-started"
    )
    gateway = _ScreenReadGateway(db)
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="llama_cpp",
        model="test-model",
        agent_runtime_enabled=False,
    )
    expected = (
        [("Retry anyway", False), ("Send anyway without compacting", False)]
        if kind == "dispatch-started"
        else [("Retry response", False), ("Send without compacting", False)]
    ) + [("Discard", False)]
    _app, host = _ready_host()
    try:
        async with host.run_test(size=(80, 24)) as pilot:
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
            buttons = list(region.query("#console-dispatch-recovery-actions Button"))
            assert [(str(b.label), b.disabled) for b in buttons] == expected
            if kind == "dispatch-started":
                warning = region.query_one("#console-dispatch-recovery-warning", Static)
                assert str(warning.render()) == CONSOLE_DISPATCH_DUPLICATE_WARNING

            await _until_laid_out(pilot, host.screen, buttons)
            painted = {}
            for button in buttons:
                geometry = host.screen.find_widget(button)
                shown = geometry.region.intersection(geometry.clip)
                content = button.content_region.width
                painted[str(button.label)] = (shown.size, geometry.region.size, content)
            # Whole: every cell painted; the label fits its content, with at
            # least a cell of the button's own on either side.
            assert all(
                shown == size
                and content >= len(label)
                and size.width >= len(label) + 2
                and size.height >= 1
                for label, (shown, size, content) in painted.items()
            ), painted
            assert region.outer_size.height <= 8, region.outer_size
            transcript = active_console_transcript(console)
            assert transcript is not None
            assert _painted_rows(host.screen, transcript)[0] >= 2, (
                transcript.region,
                region.region,
            )
    finally:
        db.close_connection()
