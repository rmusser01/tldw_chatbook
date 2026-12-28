"""Issue #2708: a failed recovery must not strand the mounted controls."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from textual.content import Content
from textual.widgets import Button, Static

from Tests.Chat.test_console_dispatch_recovery import (
    _acceptance,
    _database,
    _insert,
    _NoReplayGateway,
    _restored_store,
    _start,
)
from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from Tests.UI.test_console_dictation import _mounted_console, _ready_host
from Tests.UI.test_console_dispatch_recovery import _state
from Tests.UI.test_console_prompt_queue import _ui_controller
from Tests.UI.test_console_send_disabled_state import _wait_for_condition
from tldw_chatbook.Chat.console_chat_controller import (
    ConsoleChatController,
    ConsoleSubmitResult,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus
from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
    ConsoleDispatchRecoveryRegion,
)
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from Tests.Chat.console_controller_factory import bind_runtime_app


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["refused", "exception", "cancelled"])
async def test_recovery_rearms_after_unchanged_failed_action(outcome):
    """Exercise completion repaint through the production UI dispatcher."""
    recovery = _state(started=True)
    attempts = []
    pending = []

    async def recover(_session_id):
        attempts.append(True)
        if len(attempts) == 1:
            if outcome == "exception":
                raise RuntimeError("recovery unavailable")
            if outcome == "cancelled":
                raise asyncio.CancelledError
        return ConsoleSubmitResult(False, False, "Try again or discard.")

    ui = _ui_controller(
        SimpleNamespace(
            retry_dispatch_recovery=recover,
            discard_dispatch_recovery=recover,
            store=SimpleNamespace(active_session_id="session-1"),
        ),
        {"notified": [], "sync": []},
    )

    def dispatch(session_id, _assistant_id, action, on_complete):
        pending.append(
            asyncio.create_task(
                ui.handle_primary_intent(
                    session_id,
                    action=action,
                    expected_revision=0,
                    on_recovery_complete=on_complete,
                )
            )
        )

    region = ConsoleDispatchRecoveryRegion(
        recovery, session_id="session-1", on_action=dispatch
    )

    class RecoveryApp(ConsolidatedCSSApp):
        def compose(self):
            yield region

    async def sync_ui():
        region.sync_recovery("session-1", recovery)

    ui._sync_ui = sync_ui
    async with RecoveryApp().run_test() as pilot:
        region.query_one("#console-dispatch-recovery-retry_anyway", Button).press()
        await pilot.pause()
        result = (await asyncio.gather(*pending, return_exceptions=True))[0]
        if outcome == "exception":
            assert isinstance(result, RuntimeError)
        elif outcome == "cancelled":
            assert isinstance(result, asyncio.CancelledError)
        region.query_one("#console-dispatch-recovery-discard", Button).press()
        await pilot.pause()
        await asyncio.gather(*pending, return_exceptions=True)
        assert len(attempts) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("model_in_flight", [False, True])
async def test_pending_recovery_still_ignores_duplicate_clicks(model_in_flight):
    recovery = _state(started=True)
    attempts = []
    region = ConsoleDispatchRecoveryRegion(
        recovery, session_id="session-1", on_action=lambda *args: attempts.append(args)
    )

    class RecoveryApp(ConsolidatedCSSApp):
        def compose(self):
            yield region

    async with RecoveryApp().run_test() as pilot:
        retry = region.query_one("#console-dispatch-recovery-retry_anyway", Button)
        retry.press()
        retry.press()
        await pilot.pause()
        region.sync_recovery("session-1", recovery.with_in_flight(model_in_flight))
        await pilot.pause()
        region.query_one("#console-dispatch-recovery-discard", Button).press()
        await pilot.pause()
        assert len(attempts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("check_copy", [False, True])
@pytest.mark.parametrize("first_attempt", ["discard_failure", "retry_cancel"])
@private_profile_test
async def test_restored_recovery_failed_discard_can_be_discarded_again(
    request, check_copy, first_attempt, monkeypatch
):
    """Real SQLite rollback, store release, screen callback, and composer."""
    _app, host = _ready_host()
    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        db, conversation_id, repository = _database(":memory:")
        request.addfinalizer(db.close)
        checkpoint = _insert(db, repository, _acceptance(conversation_id))
        _start(repository, checkpoint)
        store, session_id = _restored_store(db, conversation_id)
        gateway = _NoReplayGateway(db)
        controller = ConsoleChatController(
            store=store, provider_gateway=gateway, agent_runtime_enabled=False
        )
        runtime = console._console_runtime()
        runtime.set_chat_store(store)
        bind_runtime_app(controller, runtime)
        runtime.set_chat_controller(controller)
        runtime.attach_view(console)
        store.set_session_draft(session_id, "next prompt")
        await console._sync_native_console_chat_ui()
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        console._sync_console_composer_action_state(can_save_chatbook=False)
        await pilot.pause()
        syncs = []
        sync_ui = console._prompt_queue._sync_ui

        async def completed_sync():
            await sync_ui()
            syncs.append(True)

        monkeypatch.setattr(console._prompt_queue, "_sync_ui", completed_sync)
        region = console.query_one(ConsoleDispatchRecoveryRegion)
        if check_copy:
            reason = composer.query_one("#console-send-disabled-reason", Static)
            assert reason.renderable.plain == (
                "Send blocked — resolve response recovery first"
            )
            assert (
                "recovery"
                in str(
                    composer.query_one("#console-send-message", Button).tooltip
                ).lower()
            )
            assert not composer.has_class("console-composer-setup-blocked")
            composer.insert_text("!")
            assert reason.renderable.plain == (
                "Send blocked — resolve response recovery first"
            )
            await pilot.pause()
        if first_attempt == "discard_failure":
            with db.transaction() as connection:
                connection.execute(
                    "CREATE TRIGGER fail_discard_delete BEFORE DELETE ON "
                    "console_dispatch_checkpoints BEGIN SELECT RAISE(ABORT, 'fail'); END"
                )
            region.query_one("#console-dispatch-recovery-discard", Button).press()
        else:
            claimed = asyncio.Event()

            async def pending_context(*_args):
                claimed.set()
                await asyncio.Future()

            monkeypatch.setattr(
                controller, "_resolve_dispatch_retry_context", pending_context
            )
            region.query_one("#console-dispatch-recovery-retry_anyway", Button).press()
            await _wait_for_condition(pilot, claimed.is_set)
            assert store.dispatch_recovery_for_session(session_id).in_flight
            worker = next(
                worker
                for worker in console.workers
                if worker.group == "console-dispatch-recovery-action"
            )
            worker.cancel()
        await _wait_for_condition(pilot, lambda: len(syncs) == 1)
        await pilot.pause()
        recovery = store.dispatch_recovery_for_session(session_id)
        assert recovery is not None and not recovery.in_flight
        if first_attempt == "discard_failure":
            with db.transaction() as connection:
                connection.execute("DROP TRIGGER fail_discard_delete")
        region.query_one("#console-dispatch-recovery-discard", Button).press()
        await _wait_for_condition(pilot, lambda: len(syncs) == 2)
        await pilot.pause()
        assert store.dispatch_recovery_for_session(session_id) is None
        assert store.get_message("assistant-1").status == "discarded"
        assert not composer.query_one("#console-send-message", Button).disabled
        assert (
            composer.query_one("#console-send-disabled-reason", Static).styles.display
            == "none"
        )


def test_a_background_chat_in_recovery_gets_its_own_toast_wording():
    """TASK-49402: the toast asks for Retry or Discard; it does not say "failed"."""
    toasts, os_kinds = [], []
    screen = SimpleNamespace(
        _console_chat_controller=object(),
        _workspace=SimpleNamespace(
            _console_session_title_and_workspace_name=lambda *_: ("Notes [/]", "Lab")
        ),
        _console_os_notification_display=lambda title, workspace: title,
        app_instance=SimpleNamespace(notify=toasts.append),
        _fire_console_os_notification=lambda kind, *_, **__: os_kinds.append(kind),
    )

    ChatScreen._notify_console_run_outcome(
        screen, "session-1", ConsoleRunStatus.BLOCKED
    )

    assert [Content.from_markup(toast).plain for toast in toasts] == [
        "Agent in Notes [/] (Lab) needs you to retry or discard its response."
    ]
    assert os_kinds == ["run_failed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", ["open", "left", "closed"])
async def test_a_refused_recovery_names_its_chat_once_the_user_has_left(chat):
    """TASK-49402: the warning is app-wide, so it says which chat it is about."""

    async def refuse(_session_id):
        return ConsoleSubmitResult(False, False, "The retry was not sent.")

    notified = []
    rows = [SimpleNamespace(id="session-1", title="Notes [/]")]
    ui = _ui_controller(
        SimpleNamespace(
            retry_dispatch_recovery=refuse,
            store=SimpleNamespace(
                active_session_id="session-1" if chat == "open" else "session-2",
                sessions=lambda: [] if chat == "closed" else rows,
            ),
        ),
        {"notified": notified, "sync": []},
    )
    await ui.handle_primary_intent(
        "session-1", action="retry_anyway", expected_revision=0
    )

    ((text, severity),) = notified
    shown = Content.from_markup(text).plain
    assert (
        shown == ("Notes [/]: " if chat == "left" else "") + "The retry was not sent."
    )
    assert severity == "warning"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("repaint_cancelled", [False, True])
async def test_repaint_failure_preserves_original_recovery_error(
    cancelled, repaint_cancelled
):
    original = asyncio.CancelledError() if cancelled else RuntimeError("action failed")

    async def recover(_session_id):
        raise original

    async def repaint():
        if repaint_cancelled:
            raise asyncio.CancelledError("repaint cancelled")
        raise ValueError("repaint failed")

    ui = _ui_controller(
        SimpleNamespace(discard_dispatch_recovery=recover),
        {"notified": [], "sync": []},
    )
    ui._sync_ui = repaint
    with pytest.raises(type(original)) as caught:
        await ui.handle_primary_intent(
            "session-1", action="discard", expected_revision=0
        )
    assert caught.value is original


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_repaint_failure_propagates_after_successful_recovery(cancelled):
    repaint_error = (
        asyncio.CancelledError("repaint cancelled")
        if cancelled
        else ValueError("repaint failed")
    )

    async def recover(_session_id):
        return ConsoleSubmitResult(True, False, "Discarded")

    async def repaint():
        raise repaint_error

    ui = _ui_controller(
        SimpleNamespace(discard_dispatch_recovery=recover),
        {"notified": [], "sync": []},
    )
    ui._sync_ui = repaint
    with pytest.raises(type(repaint_error)) as caught:
        await ui.handle_primary_intent(
            "session-1", action="discard", expected_revision=0
        )
    assert caught.value is repaint_error


@pytest.mark.parametrize("change_owner", [False, True])
def test_stale_completion_cannot_release_a_new_click(change_owner):
    recovery = _state(started=True)
    attempts = []
    region = ConsoleDispatchRecoveryRegion(
        recovery, session_id="session-1", on_action=lambda *args: attempts.append(args)
    )
    button = Button("Discard", id="console-dispatch-recovery-discard")
    region.on_button_pressed(Button.Pressed(button))
    first_complete = attempts[0][3]
    if change_owner:
        region.sync_recovery("session-2", recovery)
    else:
        first_complete()
    region.on_button_pressed(Button.Pressed(button))
    first_complete()
    region.on_button_pressed(Button.Pressed(button))
    assert len(attempts) == 2
    attempts[1][3]()
    region.on_button_pressed(Button.Pressed(button))
    assert len(attempts) == 3


def test_completion_does_not_release_model_owned_claim():
    recovery = _state(started=True)
    attempts = []
    region = ConsoleDispatchRecoveryRegion(
        recovery, session_id="session-1", on_action=lambda *args: attempts.append(args)
    )
    button = Button("Discard", id="console-dispatch-recovery-discard")
    region.on_button_pressed(Button.Pressed(button))
    region.sync_recovery("session-1", recovery.with_in_flight(True))
    attempts[0][3]()
    region.on_button_pressed(Button.Pressed(button))
    assert len(attempts) == 1
    region.sync_recovery("session-1", recovery)
    region.on_button_pressed(Button.Pressed(button))
    assert len(attempts) == 2


def test_scheduling_failure_releases_click():
    attempts = []

    def fail_to_schedule(*_args):
        attempts.append(True)
        raise RuntimeError("could not schedule")

    region = ConsoleDispatchRecoveryRegion(
        _state(started=True), session_id="session-1", on_action=fail_to_schedule
    )
    button = Button("Discard", id="console-dispatch-recovery-discard")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="could not schedule"):
            region.on_button_pressed(Button.Pressed(button))
    assert len(attempts) == 2
