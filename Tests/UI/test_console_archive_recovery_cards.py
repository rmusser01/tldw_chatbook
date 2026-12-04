"""Mounted one-shot archive recovery controls."""

import time

import pytest
from textual.app import App, ComposeResult
from textual.widget import Widget
from textual.widgets import Button, Select

from tldw_chatbook.Chat.archive_recovery.contracts import (
    ArchiveTarget,
    ArchiveWorkspaceSnapshot,
    RecoveryConfirmation,
)
from tldw_chatbook.Widgets.Chat_Widgets.archive_recovery_cards import (
    ArchiveRecoveryConfirmCard,
)
from tldw_chatbook.Widgets.Console.console_transcript import ConsoleTranscript

# UI autouse fixtures import the app, whose config participant binds at collection.
pytestmark = pytest.mark.bootstrap_profile


class RecoveryTranscript(ConsoleTranscript):
    """Mount the native transcript lookup with only the recovery test children."""

    def __init__(self, *children: Widget):
        super().__init__(id="console-native-transcript")
        self.recovery_children = children

    def compose(self) -> ComposeResult:
        yield from self.recovery_children


class RecoveryCardApp(App):
    def __init__(self, confirmation):
        super().__init__()
        self.confirmation = confirmation
        self.decisions = []

    def compose(self) -> ComposeResult:
        yield ArchiveRecoveryConfirmCard(self.confirmation)

    def on_archive_recovery_confirm_card_recovery_decided(self, event):
        self.decisions.append(event)


def _empty_source_store():
    """A real store whose active chat ``source`` holds no messages."""
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    store = ConsoleChatStore()
    store.create_session(session_id="source")
    return store


def confirmation(*, expired=False):
    return RecoveryConfirmation(
        "request",
        "operation",
        "source",
        ArchiveTarget(
            "original",
            3,
            "[bold]Original\x1b title",
            True,
            "project",
            ArchiveWorkspaceSnapshot("project", "Project", True, None, 1),
        ),
        ("chat_only", "chat_and_workspace"),
        None,
        None,
        time.monotonic() + (-1 if expired else 300),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["compose", "scope_mount"])
@pytest.mark.parametrize("updates", ["empty", "replace", "clear"])
async def test_pending_controls_render_latest_confirmation_on_mount(boundary, updates):
    from dataclasses import replace

    from textual.events import Compose, Mount

    from tldw_chatbook.Widgets.Chat_Widgets.archive_recovery_cards import (
        RecoveryDecisionButton,
    )

    first = confirmation()
    latest = replace(
        first,
        session_id="latest-source",
        request_id="latest-request",
        selected_scope="chat_only",
        target=replace(first.target, title="Latest target"),
    )
    payloads = {
        "empty": [None],
        "replace": [first, latest],
        "clear": [first, latest, None],
    }[updates]
    card = ArchiveRecoveryConfirmCard()
    observed = []

    class PendingCardApp(RecoveryCardApp):
        def compose(self):
            yield card

    def update_pending_controls(message):
        sender = message._sender
        at_boundary = (
            isinstance(message, Compose) and sender is card
            if boundary == "compose"
            else isinstance(message, Mount)
            and isinstance(sender, Select)
            and sender.id == "recovery-scope"
        )
        if not at_boundary:
            return
        assert not card.is_mounted
        for payload in payloads:
            assert card.set_confirmation(payload) is False
        observed.append(True)

    app = PendingCardApp(None)
    async with app.run_test(message_hook=update_pending_controls) as pilot:
        assert observed == [True]
        assert not app.decisions
        expected = latest if updates == "replace" else None
        assert card.confirmation is expected
        assert card.display == (expected is not None)
        button = card.query_one("#recovery-confirm", RecoveryDecisionButton)
        for control in card.query(RecoveryDecisionButton):
            assert control.is_mounted
            assert control.binding == (
                (latest.session_id, latest.request_id) if expected else None
            )
        if expected is None:
            assert button.disabled
            return
        assert card.query_one("#recovery-scope", Select).value == "chat_only"
        assert str(button.label) == "Confirm restore · Latest target"
        assert not button.disabled
        await pilot.click("#recovery-confirm")
        await pilot.pause()
        assert len(app.decisions) == 1
        decision = app.decisions[0]
        assert (
            decision.session_id,
            decision.request_id,
            decision.allow,
            decision.scope,
        ) == ("latest-source", "latest-request", True, "chat_only")
        assert button.disabled


@pytest.mark.asyncio
async def test_queryable_retiring_confirmation_clears_without_children():
    from textual.containers import Vertical

    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoveryView,
    )

    observed = []

    class RetiringCard(ArchiveRecoveryConfirmCard):
        def on_unmount(self):
            assert self.is_mounted
            assert not self.children
            assert self.app.view._confirmation() is self
            observed.append(self.app.view.show_confirmation(None))
            assert self.confirmation is None
            assert not self.display

    class RetiringCardApp(RecoveryCardApp):
        def compose(self):
            self.view = ConsoleArchiveRecoveryView(self.screen)
            yield RecoveryTranscript(
                Vertical(
                    RetiringCard(self.confirmation),
                    id="console-archive-recovery-controls",
                )
            )

    app = RetiringCardApp(confirmation())
    async with app.run_test():
        await app.query_one(RetiringCard).remove()
        assert observed == [False]
        assert not app.decisions


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["target_removed", "scope_unmount"])
async def test_partial_controls_cannot_acknowledge_or_answer_replacement(boundary):
    from dataclasses import replace
    from types import SimpleNamespace

    from textual.containers import Vertical
    from textual.events import Unmount

    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoveryView,
    )
    from tldw_chatbook.Widgets.Chat_Widgets.archive_recovery_cards import (
        RecoveryDecisionButton,
    )

    first = replace(confirmation(), selected_scope="chat_only")
    latest = replace(first, request_id="replacement")
    observed = []
    card = scope = old_event = None

    class PartialCardApp(RecoveryCardApp):
        def compose(self):
            self.screen._console_chat_store = SimpleNamespace(
                active_session_id="source"
            )
            self.screen._console_runtime = lambda: SimpleNamespace(view=self.screen)
            self.view = ConsoleArchiveRecoveryView(self.screen)
            yield RecoveryTranscript(
                Vertical(
                    ArchiveRecoveryConfirmCard(first),
                    id="console-archive-recovery-controls",
                )
            )

    def check_replacement():
        assert app.view.is_answerable("source")
        observed.append(app.view.show_confirmation(latest))
        assert observed == [False]
        assert card.confirmation is latest
        card.post_message(old_event)

    def observe_retirement(message):
        if (
            boundary == "scope_unmount"
            and isinstance(message, Unmount)
            and message._sender is scope
        ):
            assert scope.is_mounted
            assert not scope.children
            assert len(card.children) == 6
            check_replacement()

    app = PartialCardApp(first)
    async with app.run_test(message_hook=observe_retirement) as pilot:
        card = app.query_one(ArchiveRecoveryConfirmCard)
        scope = card.query_one("#recovery-scope", Select)
        button = card.query_one("#recovery-confirm", RecoveryDecisionButton)
        old_event = RecoveryDecisionButton.Pressed(button)
        if boundary == "target_removed":
            await card.query_one("#recovery-target").remove()
            check_replacement()
        else:
            await scope.remove()
        await pilot.pause()
        assert observed == [False]
        assert not app.decisions


@pytest.mark.asyncio
@pytest.mark.parametrize("keyboard", [False, True])
async def test_visible_scope_is_exact_one_shot_decision(keyboard):
    app = RecoveryCardApp(confirmation())
    async with app.run_test(size=(70, 30)) as pilot:
        app.query_one("#recovery-scope", Select).value = "chat_and_workspace"
        await pilot.pause()
        if keyboard:
            app.query_one("#recovery-scope").focus()
            await pilot.press("tab", "enter")
        else:
            await pilot.click("#recovery-confirm")
        await pilot.pause()
        assert len(app.decisions) == 1
        event = app.decisions[0]
        assert (event.session_id, event.request_id, event.allow, event.scope) == (
            "source",
            "request",
            True,
            "chat_and_workspace",
        )
        assert app.query_one("#recovery-confirm", Button).disabled
        assert not app.query("Checkbox")


@pytest.mark.asyncio
async def test_expired_card_cannot_emit_allow():
    app = RecoveryCardApp(confirmation(expired=True))
    async with app.run_test() as pilot:
        await pilot.click("#recovery-confirm")
        assert not app.decisions


@pytest.mark.asyncio
async def test_queued_old_control_event_cannot_answer_replacement(monkeypatch):
    from dataclasses import replace

    from tldw_chatbook.Widgets.Chat_Widgets.archive_recovery_cards import (
        RecoveryDecisionButton,
    )

    app = RecoveryCardApp(confirmation())
    async with app.run_test() as pilot:
        card = app.query_one(ArchiveRecoveryConfirmCard)
        app.query_one("#recovery-scope", Select).value = "chat_only"
        await pilot.pause()
        emitted = []
        button = app.query_one("#recovery-confirm", RecoveryDecisionButton)
        with monkeypatch.context() as capture:
            capture.setattr(button, "post_message", emitted.append)
            button.press()
        pressed = [
            event
            for event in emitted
            if isinstance(event, RecoveryDecisionButton.Pressed)
        ]
        assert len(pressed) == 1
        old_event = pressed[0]
        card.set_confirmation(
            replace(
                confirmation(),
                request_id="replacement",
                session_id="other",
                selected_scope="chat_only",
            )
        )
        card.post_message(old_event)
        await pilot.pause()
        assert not app.decisions
        # Native Button ignores both mouse and Enter while its active effect runs.
        ready_deadline = time.monotonic() + 2
        while button.has_class("-active"):
            assert time.monotonic() < ready_deadline
            await pilot.pause(0.05)
        button.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert len(app.decisions) == 1
        assert (app.decisions[0].session_id, app.decisions[0].request_id) == (
            "other",
            "replacement",
        )


@pytest.mark.asyncio
async def test_stale_scope_event_cannot_override_visible_choice():
    app = RecoveryCardApp(confirmation())
    async with app.run_test() as pilot:
        card = app.query_one(ArchiveRecoveryConfirmCard)
        scope = app.query_one("#recovery-scope", Select)
        from dataclasses import replace

        old_event = Select.Changed(scope, "chat_only")
        card.set_confirmation(
            replace(
                confirmation(),
                request_id="replacement",
                session_id="other",
                selected_scope="chat_and_workspace",
            )
        )
        card.post_message(old_event)
        await pilot.pause()
        assert "other active chats" in str(app.query_one("#recovery-effects").content)
        await pilot.click("#recovery-confirm")
        assert app.decisions[0].scope == scope.value == "chat_and_workspace"


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["result", "imported"])
async def test_library_recovery_navigation_can_await_a_leave_dialog(route):
    import asyncio
    from types import SimpleNamespace

    from textual import on
    from textual.screen import ModalScreen

    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoverySurface,
        ConsoleArchiveRecoveryView,
    )
    from tldw_chatbook.Widgets.Chat_Widgets.archive_recovery_cards import (
        ArchiveRecoveryResultsCard,
    )

    completed = asyncio.Event()

    class LeaveDialog(ModalScreen[bool]):
        def compose(self):
            yield Button("Leave", id="confirm-leave")

        @on(Button.Pressed)
        def confirm(self):
            self.dismiss(True)

    class NavigationApp(App):
        async def navigate(self, *args, **kwargs):
            assert await self.push_screen_wait(LeaveDialog())
            completed.set()

        def compose(self):
            view = ConsoleArchiveRecoveryView(SimpleNamespace(app=self))
            view.open_library = self.navigate
            view.is_answerable = lambda session_id: session_id == "source"
            button = Button("Search Library", id="recovery-manual-library")
            button.source_session_id = "source"
            with ConsoleArchiveRecoverySurface(view):
                yield button

    app = NavigationApp()
    async with app.run_test(size=(80, 25)) as pilot:
        surface = app.query_one(ConsoleArchiveRecoverySurface)
        if route == "result":
            surface.post_message(
                ArchiveRecoveryResultsCard.ActionRequested(
                    "source",
                    "page",
                    None,
                    "library",
                )
            )
        else:
            app.query_one("#recovery-manual-library", Button).press()
        async with asyncio.timeout(2):
            while not isinstance(app.screen, LeaveDialog):
                await pilot.pause(0.01)
        await pilot.click("#confirm-leave")
        await asyncio.wait_for(completed.wait(), timeout=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("lose_during_mount", [False, True])
async def test_queued_results_retire_on_source_loss_and_remount_on_return(
    monkeypatch, lose_during_mount
):
    from types import SimpleNamespace

    from tldw_chatbook.Chat.archive_recovery.contracts import ArchiveSearchRequest
    from tldw_chatbook.Chat.archive_recovery.runtime import ArchiveRecoveryPresentation
    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoverySurface,
        ConsoleArchiveRecoveryView,
    )
    from tldw_chatbook.Widgets.Chat_Widgets.archive_recovery_cards import (
        ArchiveRecoveryResultsCard,
    )

    view = ConsoleArchiveRecoveryView(SimpleNamespace())

    class ResultApp(App):
        def compose(self):
            yield ConsoleArchiveRecoverySurface(view)

    app = ResultApp()
    answerable = lose_during_mount
    view._session_id = "source"
    view.is_answerable = lambda session_id: answerable
    record = ArchiveRecoveryPresentation(
        "source",
        ArchiveSearchRequest(),
        {"result_set_id": "page", "items": [], "cursor": None},
        False,
        0,
    )
    async with app.run_test(size=(80, 25)):
        surface = app.query_one(ConsoleArchiveRecoverySurface)
        view._surface = lambda: surface
        mount = surface.mount

        async def mount_and_lose_source(*args, **kwargs):
            nonlocal answerable
            await mount(*args, **kwargs)
            answerable = False

        monkeypatch.setattr(surface, "mount", mount_and_lose_source)
        await view._mount_results(record)
        assert not surface.query(ArchiveRecoveryResultsCard)
        assert "page" not in view._rendered_sets
        answerable = True
        monkeypatch.setattr(surface, "mount", mount)
        await view._mount_results(record)
        assert len(surface.query(ArchiveRecoveryResultsCard)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent", [False, True])
async def test_sync_waits_for_recovery_root_mount_then_initializes_controls(
    monkeypatch, concurrent
):
    import asyncio
    from types import SimpleNamespace

    from textual.containers import Vertical

    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoveryView,
    )

    class RecoveryRoot(Vertical):
        async def on_mount(self):
            assert not self.is_mounted
            await self.app.view.sync()
            assert not self.query("#console-archive-recovery-controls")
            self.app.checked_pending_mount = True

    class MountApp(App):
        checked_pending_mount = False

        def compose(self):
            store = _empty_source_store()
            runtime = SimpleNamespace(
                presentations=lambda _: [],
                coordinator=SimpleNamespace(
                    snapshot=lambda _: None, receipts=lambda _: []
                ),
            )
            self.screen._console_chat_store = store
            self.screen._console_runtime = lambda: SimpleNamespace(
                view=self.screen, ensure_archive_recovery=lambda: runtime
            )
            self.view = ConsoleArchiveRecoveryView(self.screen)
            yield RecoveryTranscript(RecoveryRoot(id="console-archive-recovery"))

    app = MountApp()
    async with app.run_test():
        assert app.checked_pending_mount
        assert app.query_one("#console-archive-recovery").is_mounted
        await app.view.sync()
        assert not app.query(ArchiveRecoveryConfirmCard)
        if concurrent:
            root = app.query_one("#console-archive-recovery")
            mount = root.mount
            entered, release = asyncio.Event(), asyncio.Event()
            mount_calls = []

            async def blocked_mount(*args, **kwargs):
                mount_calls.append(args)
                entered.set()
                await release.wait()
                await mount(*args, **kwargs)

            monkeypatch.setattr(root, "mount", blocked_mount)
            first = asyncio.create_task(app.view.sync(prepare=True))
            await asyncio.wait_for(entered.wait(), 2)
            second = asyncio.create_task(app.view.sync(prepare=True))
            try:
                await asyncio.sleep(0)
                assert len(mount_calls) == 1
            finally:
                release.set()
                await asyncio.gather(first, second)
        else:
            await app.view.sync(prepare=True)
        assert len(app.query(ArchiveRecoveryConfirmCard)) == 1
        assert app.query_one(ArchiveRecoveryConfirmCard).is_mounted
        assert app.view.is_answerable("source")


@pytest.mark.asyncio
async def test_sync_ignores_recovery_root_during_app_exit():
    from textual.containers import Vertical

    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoveryView,
    )

    class MountApp(App):
        def compose(self):
            yield RecoveryTranscript(Vertical(id="console-archive-recovery"))

    app = MountApp()
    async with app.run_test():
        root = app.query_one("#console-archive-recovery")
        assert root.is_mounted and not root._pruning and not root._closing
        view = ConsoleArchiveRecoveryView(app.screen)
        app._exit = True
        try:
            assert not root.is_attached
            await view.sync()
            assert not root.children
        finally:
            app._exit = False


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_during_mount", [False, True])
async def test_recovery_controls_are_inert_when_app_exits(
    monkeypatch, exit_during_mount
):
    from types import SimpleNamespace

    from textual.containers import Vertical

    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoveryView,
    )

    class MountApp(App):
        def compose(self):
            self.screen._console_chat_store = _empty_source_store()
            runtime = SimpleNamespace(
                presentations=lambda _: [],
                coordinator=SimpleNamespace(
                    snapshot=lambda _: None, receipts=lambda _: []
                ),
            )
            self.screen._console_runtime = lambda: SimpleNamespace(
                view=self.screen, ensure_archive_recovery=lambda: runtime
            )
            self.view = ConsoleArchiveRecoveryView(self.screen)
            yield RecoveryTranscript(Vertical(id="console-archive-recovery"))

    app = MountApp()
    async with app.run_test():
        root = app.query_one("#console-archive-recovery")
        mount = root.mount

        async def mount_then_exit(*args, **kwargs):
            await mount(*args, **kwargs)
            app._exit = True

        if exit_during_mount:
            monkeypatch.setattr(root, "mount", mount_then_exit)
        try:
            await app.view.sync(prepare=True)
            if exit_during_mount:
                assert not app.query(ArchiveRecoveryConfirmCard)
            else:
                assert app.view.is_answerable("source")
                app._exit = True
            assert not app.view.is_answerable("source")
        finally:
            app._exit = False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,own_operation", [("busy", False), ("expired", False), ("expired", True)]
)
async def test_receipt_only_retires_its_own_mounted_confirmation(status, own_operation):
    from types import SimpleNamespace

    from textual.containers import Vertical

    from tldw_chatbook.Chat.archive_recovery.contracts import RecoveryOperationSnapshot
    from tldw_chatbook.Chat.archive_recovery.operations import recovery_outcome
    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoveryView,
    )

    pending = confirmation()
    snapshot = RecoveryOperationSnapshot(
        "operation", "source", "awaiting_confirmation", pending, None
    )
    receipts = []

    class ReceiptApp(App):
        def compose(self):
            self.screen._console_chat_store = _empty_source_store()
            runtime = SimpleNamespace(
                presentations=lambda _: [],
                coordinator=SimpleNamespace(
                    snapshot=lambda _: snapshot, receipts=lambda _: receipts
                ),
            )
            self.screen._console_runtime = lambda: SimpleNamespace(
                view=self.screen, ensure_archive_recovery=lambda: runtime
            )
            self.view = ConsoleArchiveRecoveryView(self.screen)
            yield RecoveryTranscript(
                Vertical(
                    Button("Refresh", id="recovery-refresh"),
                    id="console-archive-recovery",
                )
            )

    app = ReceiptApp()
    async with app.run_test(size=(80, 30)) as pilot:
        await app.view.sync()
        card = app.query_one(ArchiveRecoveryConfirmCard)
        scope = app.query_one("#recovery-scope", Select)
        scope.value = "chat_and_workspace"
        await pilot.pause()
        button = app.query_one("#recovery-confirm", Button)
        button.focus()
        await pilot.pause()
        assert app.focused is button
        assert card.confirmation is pending and card.display
        receipt = RecoveryOperationSnapshot(
            pending.operation_id if own_operation else "other-operation",
            "source",
            "settled",
            None,
            recovery_outcome(status, pending.target, next_action="refresh"),
        )
        assert await app.view.show_receipt(receipt)
        receipts.append(receipt)
        if own_operation:
            snapshot = None
            assert card.confirmation is None and not card.display
            assert app.focused is app.query_one("#recovery-refresh")
        else:
            assert card.confirmation is pending
            assert card.display and card.visible
            assert scope.value == "chat_and_workspace"
            assert app.focused is button
            await app.view.sync()
            await pilot.pause()
            assert card.confirmation is pending
            assert card.display and card.visible
            assert scope.value == "chat_and_workspace"
            assert app.focused is button
            assert not button.disabled


@pytest.mark.asyncio
@pytest.mark.parametrize("during", ["controls", "imported"])
async def test_sync_stops_when_its_chat_is_replaced_mid_sync(monkeypatch, during):
    """TASK-38652: a sync must not read or write for a chat replaced under it.

    Console's first-chat handoff switches to its own chat and closes the
    untouched one, and it can run while ``sync`` awaits a surface mount.
    During the controls mount, the old sync then asked the store for the
    closed chat's messages and raised KeyError, which ends the app. During
    the imported-recovery mount, it cleared the confirmation just presented
    for the new chat. The next sync must show the new chat.
    """
    import json
    from dataclasses import replace
    from types import SimpleNamespace

    from textual.containers import Vertical

    from tldw_chatbook.Chat.archive_recovery.contracts import RecoveryOperationSnapshot
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoverySurface,
        ConsoleArchiveRecoveryView,
    )

    store = ConsoleChatStore()
    untouched = store.create_session()
    handoff = store.create_session(activate=False)
    if during == "imported":
        store.append_message(
            untouched.id,
            role=ConsoleMessageRole.ASSISTANT,
            content=json.dumps({"result_set_id": "page", "result_ref": "ref"}),
        )
    pending = replace(confirmation(), session_id=handoff.id)
    snapshots = {
        handoff.id: RecoveryOperationSnapshot(
            "operation", handoff.id, "awaiting_confirmation", pending, None
        )
    }

    class HandoffApp(App):
        def compose(self):
            self.screen._console_chat_store = store
            runtime = SimpleNamespace(
                presentations=lambda _: (),
                coordinator=SimpleNamespace(
                    snapshot=snapshots.get, receipts=lambda _: ()
                ),
            )
            self.screen._console_runtime = lambda: SimpleNamespace(
                view=self.screen, ensure_archive_recovery=lambda: runtime
            )
            self.view = ConsoleArchiveRecoveryView(self.screen)
            yield RecoveryTranscript(Vertical(id="console-archive-recovery"))

    app = HandoffApp()
    mount = ConsoleArchiveRecoverySurface.mount
    trigger = ArchiveRecoveryConfirmCard if during == "controls" else Vertical

    async def mount_then_hand_off(surface, *widgets, **kwargs):
        await mount(surface, *widgets, **kwargs)
        if store.active_session_id == untouched.id and type(widgets[0]) is trigger:
            store.switch_session(handoff.id)
            store.close_session(untouched.id)
            if during == "imported":
                assert app.view.show_confirmation(pending)

    monkeypatch.setattr(ConsoleArchiveRecoverySurface, "mount", mount_then_hand_off)
    async with app.run_test(size=(80, 30)):
        await app.view.sync(prepare=during == "controls")
        assert store.active_session_id == handoff.id
        if during == "imported":
            assert app.query_one(ArchiveRecoveryConfirmCard).confirmation is pending

        await app.view.sync()
        assert app.view._session_id == handoff.id
        card = app.query_one(ArchiveRecoveryConfirmCard)
        assert card.confirmation is pending and card.display
        assert not app.query("#recovery-manual-library")


@pytest.mark.asyncio
@pytest.mark.parametrize("imported", ["none", "split", "saved", "streamed"])
async def test_sync_answers_imported_recovery_without_copying_the_transcript(
    monkeypatch, imported
):
    """TASK-38688: a sync with no live presentations copies no message.

    Whether to show the imported-recovery copy needs only one message whose
    text carries both ``result_set_id`` and ``result_ref``. The sync used to
    ask ``messages_for_session``, which snapshots every message of the chat,
    and it runs on every full Console sync. Counted only around the syncs,
    as TASK-24300 counts the keystroke path, so the setup's own appends
    (each returns a snapshot) are not billed to the sync.
    """
    import json
    from types import SimpleNamespace

    from textual.containers import Vertical

    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoveryView,
    )

    store = ConsoleChatStore()
    chat = store.create_session()
    assistant = ConsoleMessageRole.ASSISTANT
    for index in range(40):
        role = assistant if index % 2 else ConsoleMessageRole.USER
        store.append_message(chat.id, role=role, content=f"turn {index}")
    if imported == "split":  # Both keys, but never in one message.
        store.append_message(chat.id, role=assistant, content='{"result_set_id": 1}')
        store.append_message(chat.id, role=assistant, content='{"result_ref": 2}')
    elif imported == "saved":
        payload = json.dumps({"result_set_id": "page", "result_ref": "ref"})
        store.append_message(chat.id, role=assistant, content=payload)
    elif imported == "streamed":  # Still in the unfolded stream buffer.
        reply = store.append_message(chat.id, role=assistant, content="")
        store.append_stream_chunk(reply.id, '{"result_set_id": "page", ')
        store.append_stream_chunk(reply.id, '"result_ref": "ref"}')

    copies = []
    real_messages_for_session = ConsoleChatStore.messages_for_session
    real_snapshot = ConsoleChatStore._snapshot

    def counted_messages_for_session(self, session_id):
        copies.append("messages_for_session")
        return real_messages_for_session(self, session_id)

    def counted_snapshot(message):
        copies.append(message.id)
        return real_snapshot(message)

    class SyncApp(App):
        def compose(self):
            self.screen._console_chat_store = store
            runtime = SimpleNamespace(
                presentations=lambda _: (),
                coordinator=SimpleNamespace(
                    snapshot=lambda _: None, receipts=lambda _: ()
                ),
            )
            self.screen._console_runtime = lambda: SimpleNamespace(
                view=self.screen, ensure_archive_recovery=lambda: runtime
            )
            self.view = ConsoleArchiveRecoveryView(self.screen)
            yield RecoveryTranscript(Vertical(id="console-archive-recovery"))

    app = SyncApp()
    async with app.run_test(size=(80, 30)):
        monkeypatch.setattr(
            ConsoleChatStore, "messages_for_session", counted_messages_for_session
        )
        monkeypatch.setattr(
            ConsoleChatStore, "_snapshot", staticmethod(counted_snapshot)
        )
        await app.view.sync()
        await app.view.sync()  # A settled second sync copies nothing either.
        monkeypatch.undo()
        shown = bool(app.query("#recovery-manual-library"))
    assert not copies, (
        f"two syncs of a {store.message_count(chat.id)}-message chat made "
        f"{copies.count('messages_for_session')} messages_for_session calls and "
        f"{len(copies) - copies.count('messages_for_session')} message snapshots"
    )
    assert shown is (imported in {"saved", "streamed"})


@pytest.mark.asyncio
async def test_sync_whose_runtime_is_disposed_in_flight_stops_without_crashing():
    """A sync that reaches a disposed Console runtime renders nothing and survives.

    Perf Guard (2026-11-03): a compact-setup gate's dispose case crashed the
    app in this sync. A disposed runtime builds nothing new, so when no
    recovery ran before quit, ``ensure_archive_recovery()`` answers ``None``.
    The sync read it after its first await (mounting its surface) and called
    ``presentations()`` on ``None``. Here the runtime is disposed during that
    very await.
    """
    from types import SimpleNamespace

    from textual.containers import Vertical

    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoveryView,
    )

    store = _empty_source_store()
    runtime = ConsoleRuntime(SimpleNamespace())

    class DisposingRoot(Vertical):
        async def mount(self, *widgets, **kwargs):
            await runtime.dispose()  # Quit lands during the sync's first await.
            return await super().mount(*widgets, **kwargs)

    class DisposeApp(App):
        def compose(self):
            self.screen._console_chat_store = store
            self.screen._console_runtime = lambda: runtime
            self.view = ConsoleArchiveRecoveryView(self.screen)
            yield RecoveryTranscript(DisposingRoot(id="console-archive-recovery"))

    app = DisposeApp()
    crashes = []
    async with app.run_test(size=(80, 30)):
        try:
            await app.view.sync(prepare=True)
        except Exception as exc:  # noqa: BLE001 - the crash is what is measured.
            crashes.append(exc)
        assert runtime._disposed
        assert not crashes, (
            f"the sync crashed after the runtime was disposed: {crashes!r}"
        )
        assert not app.query(ArchiveRecoveryConfirmCard)


@pytest.mark.asyncio
async def test_a_card_pruned_before_its_scope_control_composes_never_exits_the_app(
    monkeypatch,
):
    """TASK-38951: a quit or session switch may prune the card mid-mount.

    Every Console sync that renders a new chat mounts a fresh card, and the
    next switch's ``remove_children`` (or a quit) can prune it before the
    scope control has composed. Textual then skips that control's child
    mounts, yet still runs its ``Select._on_mount``, which looks up
    ``SelectOverlay``: on dev it raised ``NoMatches`` and exited the app.
    The prune here lands where the real one does, as the control composes.
    """
    from textual.containers import Vertical

    class HostApp(App):
        def compose(self):
            yield Vertical(id="console-archive-recovery")

    real_compose = Select.compose

    def compose_after_a_prune(select):
        if select.id == "recovery-scope":
            select.parent.remove()  # Sets ``_pruning`` on the card's subtree now.
        return real_compose(select)

    monkeypatch.setattr(Select, "compose", compose_after_a_prune)
    app = HostApp()
    async with app.run_test() as pilot:
        surface = app.query_one("#console-archive-recovery")
        await surface.mount(ArchiveRecoveryConfirmCard())
        await pilot.pause()
        assert not app.query(ArchiveRecoveryConfirmCard)
        assert app.is_running


@pytest.mark.asyncio
async def test_a_card_composed_after_app_exit_began_never_crashes_and_keeps_its_options(
    monkeypatch,
):
    """TASK-40323: a Console sync can mount a card while the app shuts down.

    Once ``App._exit`` is set (``TldwCli._shutdown`` sets it first, and
    ``App.exit`` does too), ``mount_all`` mounts nothing, so a scope control
    that composes then gets no ``SelectOverlay``, yet ``Select._on_mount``
    still runs and the card still reaches ``set_confirmation`` ->
    ``set_options``. Both looked the overlay up and raised ``NoMatches``,
    which failed the stock skill-trust controls at their run_test teardown.
    """
    from textual.containers import Vertical
    from textual.widgets._select import SelectOverlay

    class HostApp(App):
        def compose(self):
            yield Vertical(id="console-archive-recovery")

    real_compose = Select.compose

    def compose_as_exit_begins(select):
        if select.id == "recovery-scope":
            select.app._exit = True  # What App.exit and TldwCli._shutdown set.
        return real_compose(select)

    monkeypatch.setattr(Select, "compose", compose_as_exit_begins)
    app = HostApp()
    latest = confirmation()
    async with app.run_test() as pilot:
        try:
            card = ArchiveRecoveryConfirmCard()
            await app.query_one("#console-archive-recovery").mount(card)
            await pilot.pause()
            scope = card.query_one("#recovery-scope", Select)
            assert scope.is_mounted and not scope.query(SelectOverlay)
            assert app._exception is None, "the scope control's own mount crashed"
            assert card.set_confirmation(latest) is True
            assert app._exception is None
            assert [
                value for _label, value in scope._options if value != Select.NULL
            ] == ["chat_only", "chat_and_workspace"]
        finally:
            app._exit = False  # Let run_test's own teardown run as usual.


@pytest.mark.asyncio
async def test_a_card_whose_scope_label_composes_after_app_exit_began_keeps_its_value(
    monkeypatch,
):
    """TASK-40323 (review r14ti-rev2): the `_watch_value` half of the exit gate.

    When `App._exit` lands after the scope control has mounted its
    `SelectCurrent` but before that composes `#label`, a stock `Select`
    raises `NoMatches('#label')` on its next value change.
    """
    from dataclasses import replace

    from textual.containers import Vertical
    from textual.widgets._select import SelectCurrent

    class HostApp(App):
        def compose(self):
            yield Vertical(id="console-archive-recovery")

    real_compose = SelectCurrent.compose

    def compose_as_exit_begins(current):
        current.app._exit = True  # What App.exit and TldwCli._shutdown set.
        return real_compose(current)

    monkeypatch.setattr(SelectCurrent, "compose", compose_as_exit_begins)
    app = HostApp()
    async with app.run_test() as pilot:
        try:
            card = ArchiveRecoveryConfirmCard()
            await app.query_one("#console-archive-recovery").mount(card)
            await pilot.pause()
            scope = card.query_one("#recovery-scope", Select)
            assert not scope.query("#label")
            chosen = replace(confirmation(), selected_scope="chat_only")
            assert card.set_confirmation(chosen) is True
            assert app._exception is None
            assert scope.value == "chat_only"
        finally:
            app._exit = False


def test_a_scope_select_value_can_be_set_outside_any_app():
    """Review r14ti-rev2: the exit gate must not need an active app."""
    from tldw_chatbook.Widgets.prune_safe_select import PruneSafeSelect

    select = PruneSafeSelect([("A", "a"), ("B", "b")])
    select.value = "b"  # Raised NoActiveAppError when `_retired` read `self.app`.
    assert select.value == "b"


@pytest.mark.asyncio
async def test_a_stock_select_composed_after_app_exit_began_does_not_crash(
    monkeypatch,
):
    """TASK-41141: the exit gate covers stock `Select`, not only PruneSafeSelect.

    Past `App._exit`, `mount` refuses and `mount_all` mounts nothing, so the
    one way a `Select` composes then is a mount already in flight. It gets no
    `SelectOverlay`, and its `_on_mount` and `set_options` raised `NoMatches`
    on that lookup. Constructing the app installs the gate.
    """
    from textual.containers import Vertical

    from Tests.UI.app_factory import _build_test_app
    from textual.widgets._select import SelectOverlay

    class HostApp(App):
        def compose(self):
            yield Vertical(id="host")

    real_compose = Select.compose

    def compose_as_exit_begins(select):
        select.app._exit = True  # What App.exit and TldwCli._shutdown set.
        return real_compose(select)

    _build_test_app()  # TldwCli.__init__ installs the gate on stock Select.
    monkeypatch.setattr(Select, "compose", compose_as_exit_begins)
    app = HostApp()
    async with app.run_test() as pilot:
        try:
            select = Select([("A", "a"), ("B", "b")], id="stock")
            await app.query_one("#host").mount(select)
            await pilot.pause()
            assert select.is_mounted and not select.query(SelectOverlay)
            assert app._exception is None, "the stock Select's mount crashed"
            select.set_options([("C", "c")])
            select.value = "c"
            assert app._exception is None
            assert select.value == "c"
        finally:
            app._exit = False  # Let run_test's own teardown run as usual.


@pytest.mark.asyncio
async def test_a_stock_select_whose_label_composes_after_app_exit_keeps_its_value(
    monkeypatch,
):
    """TASK-41141 review: the `_watch_value` half of the stock Select gate.

    `SelectCurrent` mounts before `App._exit` and composes `#label` after it,
    so the label never mounts; the stock watcher then raised
    `NoMatches('#label')` on the next value change.
    """
    from textual.containers import Vertical
    from textual.widgets._select import SelectCurrent

    from Tests.UI.app_factory import _build_test_app

    class HostApp(App):
        def compose(self):
            yield Vertical(id="host")

    real_compose = SelectCurrent.compose

    def compose_as_exit_begins(current):
        current.app._exit = True  # What App.exit and TldwCli._shutdown set.
        return real_compose(current)

    _build_test_app()  # TldwCli.__init__ installs the gate on stock Select.
    monkeypatch.setattr(SelectCurrent, "compose", compose_as_exit_begins)
    app = HostApp()
    async with app.run_test() as pilot:
        try:
            select = Select([("A", "a"), ("B", "b")], id="stock")
            await app.query_one("#host").mount(select)
            await pilot.pause()
            assert not select.query("#label")
            select.value = "b"
            await pilot.pause()
            assert app._exception is None, "the stock Select's value change crashed"
            assert select.value == "b"
        finally:
            app._exit = False


@pytest.mark.asyncio
async def test_an_idle_recovery_view_stops_searching_the_transcript(monkeypatch):
    """TASK-40608: the 0.2 s poll syncs this view on every tick of every run.

    With nothing to recover a pass searched the transcript about ten times and
    reset the hidden card's controls, to change nothing. A settled idle view
    returns before any of that, and the first input that says "something to
    show" ends the idle state on the same pass.
    """
    from types import SimpleNamespace

    from textual.containers import Vertical

    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoveryView,
    )

    state = SimpleNamespace(presentations=[], receipts=[], snapshot=None)
    runtime = SimpleNamespace(
        presentations=lambda session_id: list(state.presentations),
        coordinator=SimpleNamespace(
            snapshot=lambda session_id: state.snapshot,
            receipts=lambda session_id: list(state.receipts),
        ),
    )
    store = _empty_source_store()

    class IdleApp(RecoveryCardApp):
        def compose(self):
            self.screen._console_chat_store = store
            self.screen._console_runtime = lambda: SimpleNamespace(
                view=self.screen, ensure_archive_recovery=lambda: runtime
            )
            self.view = ConsoleArchiveRecoveryView(self.screen)
            yield RecoveryTranscript(Vertical(id="console-archive-recovery"))

    app = IdleApp(None)
    async with app.run_test() as pilot:
        view = app.view
        await view.sync(prepare=True)  # Turn admission mounts the hidden card.
        await pilot.pause()
        await view.sync()
        card = app.query_one(ArchiveRecoveryConfirmCard)
        assert card.controls_cleared and not card.display
        assert view._idle is not None

        transcript = app.query_one(RecoveryTranscript)
        searches, resets = [], []
        search = transcript.query
        reset = card.set_confirmation
        monkeypatch.setattr(
            transcript, "query", lambda *a, **k: searches.append(a) or search(*a, **k)
        )
        monkeypatch.setattr(
            card, "set_confirmation", lambda value: resets.append(value) or reset(value)
        )
        await view.sync()
        await view.sync(prepare=True)
        assert searches == [] and resets == []

        # A control changed behind the view's back is not "as the last pass left it".
        card.controls_cleared = False
        await view.sync()
        assert resets == [None] and searches
        assert card.controls_cleared and view._idle is not None

        # A pending confirmation is read on the very next pass.
        searches.clear()
        resets.clear()
        state.snapshot = SimpleNamespace(confirmation=confirmation())
        await view.sync()
        assert searches and view._idle is None
        state.snapshot = None
        await view.sync()
        assert card.confirmation is None and view._idle is not None

        # So is a chat that is no longer the one the pass settled on.
        store.create_session(session_id="other")  # Creating a chat activates it.
        assert store.active_session_id == "other"
        searches.clear()
        await view.sync()
        assert searches


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("changed", "idle"),
    [
        ("nothing", True),
        ("presentation", False),
        ("receipt", False),
        ("imported recovery text", False),
        ("text with one of the two markers", True),
    ],
)
async def test_each_input_a_recovery_pass_reads_ends_the_idle_state(monkeypatch, changed, idle):
    """TASK-40608 (review): the idle check names every input, and each is read.

    The test above ends the idle state through a pending confirmation, a
    session switch and a changed control. A presentation, a receipt and
    imported recovery text in a message are inputs of a pass too; with any of
    them left out of the check, the view would go on skipping passes that
    have something to show.
    """
    from types import SimpleNamespace

    from textual.containers import Vertical

    from tldw_chatbook.UI.Console_Modules import archive_recovery
    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoveryView,
    )

    state = SimpleNamespace(presentations=[], receipts=[], texts=[])
    runtime = SimpleNamespace(
        presentations=lambda session_id: list(state.presentations),
        coordinator=SimpleNamespace(
            snapshot=lambda session_id: None,
            receipts=lambda session_id: list(state.receipts),
        ),
    )
    store = _empty_source_store()
    monkeypatch.setattr(
        archive_recovery, "visible_message_texts", lambda store, session_id: list(state.texts)
    )

    class IdleApp(RecoveryCardApp):
        def compose(self):
            self.screen._console_chat_store = store
            self.screen._console_runtime = lambda: SimpleNamespace(
                view=self.screen, ensure_archive_recovery=lambda: runtime
            )
            self.view = ConsoleArchiveRecoveryView(self.screen)
            yield RecoveryTranscript(Vertical(id="console-archive-recovery"))

    app = IdleApp(None)
    async with app.run_test() as pilot:
        view = app.view
        await view.sync(prepare=True)
        await pilot.pause()
        await view.sync()
        transcript = app.query_one(RecoveryTranscript)
        assert view._still_idle(transcript), "the control: a settled empty view is idle"

        if changed == "presentation":
            state.presentations = [object()]
        elif changed == "receipt":
            state.receipts = [object()]
        elif changed == "imported recovery text":
            state.texts = ['{"result_set_id": "set", "result_ref": "ref"}']
        elif changed == "text with one of the two markers":
            state.texts = ['{"result_set_id": "set"}', "result_ref alone"]

        assert view._still_idle(transcript) is idle


@pytest.mark.asyncio
async def test_app_exit_before_archive_scope_child_mount_does_not_raise(monkeypatch):
    from textual.containers import Vertical
    from textual.widget import Widget
    from textual.widgets._select import SelectOverlay

    class HostApp(App):
        def compose(self):
            yield Vertical(id="console-archive-recovery")

    mount_all = Widget.mount_all
    exit_before_mount = []

    def mount_at_exit(node, widgets, **kwargs):
        if node.id == "recovery-scope":
            widgets = tuple(widgets)
            assert any(isinstance(child, SelectOverlay) for child in widgets)
            node.app.exit()
            assert node.app._exit and not node._pruning and not node._closing
            await_mount = mount_all(node, widgets, **kwargs)
            assert not node.children
            exit_before_mount.append(node)
            return await_mount
        return mount_all(node, widgets, **kwargs)

    monkeypatch.setattr(Widget, "mount_all", mount_at_exit)
    app = HostApp()
    async with app.run_test():
        surface = app.query_one("#console-archive-recovery")
        await surface.mount(ArchiveRecoveryConfirmCard())
        assert len(exit_before_mount) == 1
    assert app._exception is None
