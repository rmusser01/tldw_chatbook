"""Workspace rename/archive lifecycle through the switcher modal (TASK-714)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from textual.css.query import QueryError
from textual.widgets import Button, Input

from Tests.UI.background_signals import wait_for_signal
from Tests.UI.pump_probe import until
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.Console import (
    ConsoleWorkspaceRenameModal,
    ConsoleWorkspaceSwitcherModal,
)
from tldw_chatbook.Widgets.Console.console_workspace_switcher_modal import (
    WorkspaceArchiveReceiptModal,
)
from tldw_chatbook.Workspaces import DEFAULT_WORKSPACE_ID

# These tests mount the real app through app_factory. Under the per-test
# TLDW_CONFIG_PATH redirect its first guarded config read fails closed with
# RecoveryRequired("raw_source_selection_changed"), as TASK-45970 found for
# the Watchlists files; no test here selects a config of its own.
pytestmark = pytest.mark.bootstrap_profile


#: Bound on worker-driven UI landing: generous for a loaded runner, short
#: enough that something that never lands fails in seconds. Each wait returns
#: on the first poll where its condition holds, so the bound only decides how
#: long a broken case takes to fail; it matches ``_wait_for_console_quiet``.
_SETTLE_SECONDS = 15.0

#: ``console_pending_startup_work()`` names for the Console's native sync,
#: including a sync that is requested or owed by the control bar's coalesced
#: replay: right after the receipt those can start the next sync run.
_CONSOLE_SYNC_WORK = frozenset(
    {
        "sync in progress",
        "sync requested",
        "control-bar sync scheduled",
        "control-bar replay owed",
        "worker _sync_native_console_chat_ui",
    }
)


async def _wait_for_console_sync(pilot, console) -> None:
    """Wait, bounded, until the Console's native sync has finished.

    The archive receipt starts ``_sync_native_console_chat_ui`` just before
    the receipt wait returns, so ending archive-flow there left that worker
    running into teardown. ``_wait_for_console_quiet`` never settles while
    the receipt covers the Console (attach reconciles on resume), and after a
    resume it also waits for the resume work, which overran its fixed 15 s
    bound on a loaded runner. Not used where the test ends with the Console
    resuming (Restore as, Undo): a 3-run-per-head A/B (TASK-39072 notes) saw
    2 teardown errors in Restore as with this wait and 0 without; too few runs
    to be sure, but there the wait would extend into the resume's thread work.

    The check cannot tell a finished sync from one not started yet; the
    receipt wait's closing ``pilot.pause()`` lets the receipt's sync start
    first, and requiring the sync to be seen once would time out on a sync
    that finishes before the first poll.

    A sync requested while a modal covers the Console is held until the
    Console resumes, so it is not running work to wait for.
    """

    def pending() -> list[str]:
        held = {"sync requested"} if console._console_sync_suspended else set()
        return [
            name
            for name in console.console_pending_startup_work()
            if name in _CONSOLE_SYNC_WORK - held
        ]

    assert await until(lambda: not pending(), _SETTLE_SECONDS), (
        f"the Console sync never finished: {pending()}"
    )
    await pilot.pause()


async def _wait_for_modal(host, pilot, screen_type, what, *, ready=lambda _: True):
    """Wait, bounded, until a mounted ``screen_type`` is on top and ``ready``.

    The switcher and the archive confirmation are both pushed by a worker
    after an off-loop registry read, so they can land well after the press
    that asked for them; a fixed pause read the Console screen or an
    unmounted modal in some whole-file runs (TASK-39072).
    """

    def opened() -> bool:
        top = host.screen_stack[-1]
        return isinstance(top, screen_type) and top.is_mounted and ready(top)

    assert await until(opened, _SETTLE_SECONDS), (
        f"{what} never opened; top screen: {type(host.screen_stack[-1]).__name__}"
    )
    await pilot.pause()
    modal = host.screen_stack[-1]
    assert isinstance(modal, screen_type)
    return modal


async def _wait_for_archive_confirmation(host, pilot, pause: float):
    """Keep the test's old pause, then wait for the confirmation's button.

    The pause is pacing, not the wait. Answering sooner left the archive's
    queued tray rebuilds running into teardown, where they raise a test-only
    ``DuplicateIds``: ``run_test`` stops the app without ``exit()``
    (TASK-39072.1 / PR #4142). Drop the pause once #4142 lands.
    """
    await pilot.pause(pause)
    return await _wait_for_modal(
        host,
        pilot,
        ConfirmationDialog,
        "the archive confirmation",
        ready=lambda dialog: bool(dialog.query("#confirm-button")),
    )


async def _wait_for_archive_receipt(host, pilot):
    """Wait for the receipt, which appears only after the archive committed.

    The archive runs off-loop from the confirmation's callback; the receipt
    is pushed after the write, the active-workspace fallback and the
    "stay saved" notice, so waiting for it replaces a fixed pause.
    """
    return await _wait_for_modal(
        host,
        pilot,
        WorkspaceArchiveReceiptModal,
        "the archive receipt",
        ready=lambda receipt: bool(receipt.query("#workspace-archive-undo")),
    )


async def _open_switcher(host, pilot):
    """Press Alt+W and wait for the switcher's rows (not a fixed pause).

    Each test still asserts the Rename or Archive control it needs, so a
    missing one fails there.
    """
    await pilot.press("alt+w")
    return await _wait_for_modal(
        host,
        pilot,
        ConsoleWorkspaceSwitcherModal,
        "the workspace switcher",
        ready=lambda modal: bool(modal.query(".console-workspace-switcher-row")),
    )


@pytest.mark.asyncio
async def test_rename_flow_renames_workspace() -> None:
    app = _build_test_app()
    registry = app.workspace_registry_service
    registry.create_workspace(workspace_id="ws-a", name="Workspace 1")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.2)
        notifications: list[str] = []
        app.notify = lambda message, **kwargs: notifications.append(str(message))

        modal = await _open_switcher(host, pilot)
        rename_buttons = [
            button
            for button in modal.query(".console-workspace-switcher-lifecycle")
            if str(button.label) == "Rename"
        ]
        assert rename_buttons, "expected a Rename button for the non-default row"
        rename_buttons[0].press()
        rename_modal = await _wait_for_modal(
            host,
            pilot,
            ConsoleWorkspaceRenameModal,
            "the rename modal",
            ready=lambda modal: bool(modal.query("#console-workspace-rename-save")),
        )
        name_input = rename_modal.query_one("#console-workspace-rename-input", Input)
        name_input.value = "Client A"
        rename_modal.query_one("#console-workspace-rename-save", Button).press()
        # The rename is applied from the modal's dismiss callback, which
        # announces it; a fixed pause missed it on a loaded runner.
        assert await until(
            lambda: any("Client A" in message for message in notifications),
            _SETTLE_SECONDS,
        ), (
            f"the rename never finished; notices: {notifications}, name: "
            f"{registry.get_workspace('ws-a').name}, top screen: "
            f"{type(host.screen_stack[-1]).__name__}"
        )

        record = registry.get_workspace("ws-a")
        assert record is not None and record.name == "Client A"
        assert any("Client A" in message for message in notifications)


@pytest.mark.asyncio
async def test_archive_flow_confirms_and_falls_back_to_default() -> None:
    app = _build_test_app()
    registry = app.workspace_registry_service
    registry.create_workspace(workspace_id="ws-a", name="Workspace 1")
    registry.set_active_workspace("ws-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.2)
        console = host.screen
        notifications: list[str] = []
        app.notify = lambda message, **kwargs: notifications.append(str(message))

        modal = await _open_switcher(host, pilot)
        archive_buttons = [
            button
            for button in modal.query(".console-workspace-switcher-lifecycle")
            if str(button.label) == "Archive"
        ]
        assert archive_buttons, "expected an Archive button for the non-default row"
        archive_buttons[0].press()
        confirm = await _wait_for_archive_confirmation(host, pilot, 0.3)
        confirm.query_one("#confirm-button", Button).press()
        await _wait_for_archive_receipt(host, pilot)

        record = registry.get_workspace("ws-a")
        assert record is not None and record.archived is True
        active = registry.get_active_workspace()
        assert active is not None
        assert active.workspace_id == DEFAULT_WORKSPACE_ID
        assert any("stay saved" in message for message in notifications)
        # The receipt starts a Console sync worker; let it finish before
        # teardown rather than leave it running there.
        await _wait_for_console_sync(pilot, console)


@pytest.mark.asyncio
async def test_default_workspace_has_no_lifecycle_buttons() -> None:
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.2)
        modal = await _open_switcher(host, pilot)
        assert not list(modal.query(".console-workspace-switcher-lifecycle")), (
            "the built-in Default workspace must not offer rename/archive"
        )


@pytest.mark.asyncio
async def test_default_row_labeled_everyday_chats() -> None:
    """ADR-027 (TASK-723): the switcher annotates Default so it agrees with
    the browser filing Default-workspace conversations under Chats."""
    app = _build_test_app()
    registry = app.workspace_registry_service
    registry.create_workspace(workspace_id="ws-a", name="Workspace 1")
    registry.set_active_workspace("ws-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.2)
        modal = await _open_switcher(host, pilot)
        default_buttons = [
            button
            for button in modal.query(".console-workspace-switcher-option")
            if "Default" in str(getattr(button, "label", ""))
        ]
        assert default_buttons, "expected the Default row as a switch option"
        assert "everyday chats" in str(default_buttons[0].label)

        console = host.screen_stack[-2]
        state = console._workspace._build_console_workspace_context_state()
        assert [node.workspace_id for node in state.workspace_tree] == ["ws-a"]
        assert DEFAULT_WORKSPACE_ID not in {
            node.workspace_id for node in state.workspace_tree
        }


@pytest.mark.asyncio
async def test_owner_tokens_fall_back_while_rail_widgets_are_unmounted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.2)
        console = host.screen_stack[-1]
        controller = console._workspace

        def query_unmounted(*_args, **_kwargs):
            raise QueryError("rail widget is not mounted")

        with monkeypatch.context() as patch:
            patch.setattr(
                console,
                "_console_conversation_browser_owner",
                None,
                raising=False,
            )
            patch.setattr(console, "query_one", query_unmounted)

            assert controller._workspace_tree_owner_token() is None
            assert controller._flat_conversation_owner_token() is console


@pytest.mark.asyncio
async def test_mounted_page_request_publishes_loading_and_suppresses_duplicate() -> (
    None
):
    # This case owns the manual request lifecycle.  Explicitly persist no
    # expanded workspaces so the startup expansion loader does not claim the
    # same lane before the test installs its controlled async service.
    app = _build_test_app(
        config_overrides={
            "console": {
                "conversation_browser": {"expanded_workspace_ids": []},
            },
        }
    )
    app.workspace_registry_service.create_workspace(
        workspace_id="ws-a", name="Workspace 1"
    )
    started = asyncio.Event()
    release = asyncio.Event()
    service_calls: list[dict[str, object]] = []

    async def list_conversations(**kwargs):
        service_calls.append(kwargs)
        if not (
            kwargs.get("scope_type") == "workspace"
            and kwargs.get("workspace_id") == "ws-a"
        ):
            return {"items": [], "pagination": {"total": 0}}
        started.set()
        await release.wait()
        return {
            "items": [{"id": "page-row", "title": "Page row", "state": "saved"}],
            "pagination": {"total": 1},
        }

    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.2)
        console = host.screen_stack[-1]
        controller = console._workspace
        published = []
        original_sync = console._sync_console_workspace_context

        def capture_sync():
            published.append(controller.workspace_tree_projection())
            return original_sync()

        controller._sync_workspace_context_fn = capture_sync
        app.local_chat_conversation_service = None
        app.chat_conversation_scope_service = SimpleNamespace(
            list_conversations=list_conversations,
            local_service=None,
        )
        controller._invalidate_console_persisted_rows_cache()
        controller.request_workspace_tree_page("ws-a", 0)
        await wait_for_signal(started, what="workspace page request start")

        assert published
        loading_node = {node.workspace_id: node for node in published[-1]}["ws-a"]
        assert loading_node.loading is True

        controller.request_workspace_tree_page("ws-a", 0)
        await pilot.pause(0.1)
        page_calls = [
            call
            for call in service_calls
            if call.get("scope_type") == "workspace"
            and call.get("workspace_id") == "ws-a"
        ]
        assert len(page_calls) == 1

        release.set()
        await pilot.pause(0.3)
        final_state = controller._build_console_workspace_context_state()
        final_node = {node.workspace_id: node for node in final_state.workspace_tree}[
            "ws-a"
        ]
        assert final_node.loading is False
        assert [row.conversation_id for row in final_node.conversations] == ["page-row"]
        assert any(call not in page_calls for call in service_calls)
        assert controller._console_persisted_rows_cache is not None
        assert all(
            row.conversation_id != "page-row"
            for row in controller._console_persisted_rows_cache[0]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(100, 30), (160, 44)])
async def test_switcher_shows_archived_and_restores_as_without_switching(
    size, tmp_path
) -> None:
    from textual.widgets import Checkbox

    app = _build_test_app()
    registry = app.workspace_registry_service
    registry.create_workspace(workspace_id="ws-old", name="Client A")
    registry.archive_workspace("ws-old")
    registry.create_workspace(workspace_id="ws-new", name="Client A")
    active_id = registry.get_active_workspace().workspace_id
    host = ConsoleHarness(app)
    async with host.run_test(size=size) as pilot:
        await pilot.pause(0.2)
        notices = []
        app.notify = lambda message, **kwargs: notices.append(str(message))
        modal = await _open_switcher(host, pilot)
        assert "(archived)" not in host.export_screenshot()
        modal.query_one("#console-workspace-show-archived", Checkbox).focus()
        await pilot.press("space")
        await pilot.pause(0.3)
        assert "(archived)" in host.export_screenshot()
        host.save_screenshot(
            filename=f"workspace-switcher-{size[0]}.svg", path=str(tmp_path)
        )
        button = next(b for b in modal.query(Button) if str(b.label) == "Restore as…")
        button.focus()
        await pilot.press("enter")
        # Restore as reads the record on a worker before it pushes the modal.
        rename = await _wait_for_modal(
            host,
            pilot,
            ConsoleWorkspaceRenameModal,
            "the Restore as rename modal",
            ready=lambda modal: bool(modal.query("#console-workspace-rename-save")),
        )
        rename.query_one("#console-workspace-rename-input", Input).value = "Recovered A"
        rename.query_one("#console-workspace-rename-save", Button).press()
        # The restore writes on a worker and announces itself after the write.
        assert await until(
            lambda: any("Restored Recovered A" in message for message in notices),
            _SETTLE_SECONDS,
        ), (
            f"the restore never finished; notices: {notices}, archived: "
            f"{registry.get_workspace('ws-old').archived}, top screen: "
            f"{type(host.screen_stack[-1]).__name__}"
        )
        assert registry.get_workspace("ws-old").name == "Recovered A"
        assert not registry.get_workspace("ws-old").archived
        assert registry.get_active_workspace().workspace_id == active_id
        assert any("Restored Recovered A" in message for message in notices)


@pytest.mark.asyncio
async def test_archive_receipt_undo_restores_without_activation() -> None:
    app = _build_test_app()
    registry = app.workspace_registry_service
    registry.create_workspace(workspace_id="ws-receipt", name="Receipt")
    registry.set_active_workspace("ws-receipt")
    host = ConsoleHarness(app)
    async with host.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.2)
        notices: list[str] = []
        app.notify = lambda message, **kwargs: notices.append(str(message))
        modal = await _open_switcher(host, pilot)
        next(b for b in modal.query(Button) if str(b.label) == "Archive").press()
        await _wait_for_archive_confirmation(host, pilot, 0.2)
        host.screen.query_one("#confirm-button", Button).press()
        receipt = await _wait_for_archive_receipt(host, pilot)
        assert registry.get_workspace("ws-receipt").archived
        assert "View archived" in host.export_screenshot().replace("&#160;", " ")
        receipt.query_one("#workspace-archive-undo", Button).press()
        # Undo restores on a worker and announces itself after the write, so
        # the notice (not the record alone) marks the end of the flow.
        assert await until(
            lambda: any("Restored Receipt" in message for message in notices),
            _SETTLE_SECONDS,
        ), (
            "Undo never restored the archived workspace; archived: "
            f"{registry.get_workspace('ws-receipt').archived}, notices: "
            f"{notices}, top screen: {type(host.screen_stack[-1]).__name__}"
        )
        assert not registry.get_workspace("ws-receipt").archived
        assert registry.get_active_workspace().workspace_id == DEFAULT_WORKSPACE_ID


@pytest.mark.asyncio
async def test_workspace_archive_rechecks_draft_after_confirmation() -> None:
    app = _build_test_app()
    registry = app.workspace_registry_service
    registry.create_workspace(workspace_id="ws-draft", name="Draft")
    registry.set_active_workspace("ws-draft")
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.2)
        notices: list[str] = []
        app.notify = lambda message, **kwargs: notices.append(str(message))
        console = host.screen
        store = console._ensure_console_chat_store()
        modal = await _open_switcher(host, pilot)
        next(b for b in modal.query(Button) if str(b.label) == "Archive").press()
        await _wait_for_archive_confirmation(host, pilot, 0.2)
        session = next(s for s in store.sessions() if s.workspace_id == "ws-draft")
        console._console_composer_or_none().load_draft("Keep this draft")
        host.screen.query_one("#confirm-button", Button).press()
        # A late archive would also leave the record unarchived for a while;
        # the refusal notice is what proves the recheck ran and said no.
        assert await until(
            lambda: any("before archiving" in message for message in notices),
            _SETTLE_SECONDS,
        ), (
            f"the archive was never refused; notices: {notices}, archived: "
            f"{registry.get_workspace('ws-draft').archived}, top screen: "
            f"{type(host.screen_stack[-1]).__name__}"
        )
        assert any("Send or clear the draft" in message for message in notices), notices
        assert not registry.get_workspace("ws-draft").archived
        assert store.session_draft(session.id) == "Keep this draft"
