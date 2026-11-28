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
    _NoReplayGateway,
    _reconcile,
    _reconstructability,
    _restored_store,
    _start,
)
from Tests.private_profile import private_profile_test
from Tests.UI.test_console_dictation import _mounted_console, _ready_host
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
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



def _visible_rows(screen, widget) -> int:
    """How many of ``widget``'s rows the compositor actually paints."""
    try:
        geometry = screen.find_widget(widget)
    except Exception:  # noqa: BLE001 -- not in the compositor map: not painted
        return 0
    return geometry.region.intersection(geometry.clip).height


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [80, 120])
@private_profile_test
async def test_the_reason_never_pushes_the_buttons_out_of_view(
    tmp_path, width, request
) -> None:
    """At 80 columns a reason on a row of its own left neither button on
    screen (the panel's max-height is 8, live ``g04v6-oai/10``): Discard, the
    one working action, was below the fold. Mounted on the real Console
    screen, so the panel has its real stylesheet and ``ds-panel`` chrome."""
    truth = replace(_reconstructability(), evidence_reconstructable=False)
    db, conversation_id, repository = _database(tmp_path / "restored.sqlite")
    _start(
        repository,
        _insert(db, repository, _acceptance(conversation_id, state_truth=truth)),
    )
    store, session_id = _restored_store(db, conversation_id)
    gateway = _NoReplayGateway(db)
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="llama_cpp",
        model="test-model",
        agent_runtime_enabled=False,
    )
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
            retry = region.query_one(
                "#console-dispatch-recovery-retry_anyway", Button
            )
            discard = region.query_one("#console-dispatch-recovery-discard", Button)
            reason = region.query_one("#console-dispatch-recovery-reason", Static)
            assert retry.disabled and not discard.disabled
            assert str(reason.render()) == f"Retry anyway {UNRECONSTRUCTABLE_TAIL}"

            painted = {
                "discard": _visible_rows(host.screen, discard),
                "retry anyway": _visible_rows(host.screen, retry),
                "reason": _visible_rows(host.screen, reason),
            }
            assert all(rows >= 1 for rows in painted.values()), painted
    finally:
        db.close_connection()
