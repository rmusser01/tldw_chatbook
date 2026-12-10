"""Mounted Workbench controls use the production selection owner."""

from __future__ import annotations

from typing import ClassVar

import pytest
from textual.widgets import Button

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from Tests.UI.test_library_shell import _wait_for_condition
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_prompt_mixin_service import ConsolePromptMixinService
from tldw_chatbook.DB.Prompts_DB import PromptsDatabase
from tldw_chatbook.Prompt_Management.prompt_scope_service import (
    LocalPromptService,
    PromptScopeService,
)
from tldw_chatbook.UI.Console_Modules.prompts import (
    _ConsolePromptMixinsFlow,
    _ConsolePromptSource,
)
from tldw_chatbook.Widgets.Console.console_prompts_modal import ConsolePromptsModal

pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture
def runtime(tmp_path):
    database = PromptsDatabase(tmp_path / "prompts.db", client_id="workbench-test")
    scope = PromptScopeService(
        local_service=LocalPromptService(database), server_service=None
    )
    store = ConsoleChatStore()
    origin = store.create_session(session_id="origin", ephemeral=True)
    other = store.create_session(session_id="other", ephemeral=True)
    store.switch_session(origin.id)
    service = ConsolePromptMixinService(
        store=store, prompt_scope_service=scope, persistence=None
    )
    yield database, scope, store, origin, other, service
    for session in store.sessions():
        store.close_session(session.id)
    store.end_app_runtime()
    database.close_connection()


class WorkbenchHarness(ConsolidatedCSSApp):
    CSS_PATH: ClassVar = list(APP_STYLESHEETS)

    def __init__(self, runtime, initial_mode="mixins"):
        super().__init__()
        self.runtime = runtime
        self.initial_mode = initial_mode

    def open_workbench(self):
        _, scope, store, origin, _, service = self.runtime
        source = _ConsolePromptSource(scope)
        self.flow = _ConsolePromptMixinsFlow(
            service=service,
            session_id=origin.id,
            is_current=lambda: store.active_session_id == origin.id,
        )
        self.modal = ConsolePromptsModal(
            capabilities=source.capabilities,
            list_page=source.list_page,
            search=source.search,
            detail=source.detail,
            save=source.save,
            initial_mode=self.initial_mode,
            mixin_flow=self.flow,
        )
        self.push_screen(self.modal)

    def on_mount(self):
        self.open_workbench()


async def ready(app):
    await app.pilot.pause()
    await app.workers.wait_for_complete()
    await _wait_for_condition(
        app.pilot,
        lambda: bool(app.screen.query("#console-mixins-add")),
        message="Mix-ins did not load",
    )


async def add(app, name):
    from textual.widgets import Select

    select = app.screen.query_one("#console-mixins-library", Select)
    key = next(value for label, value in select._options if str(label) == name)
    select.value = key
    app.screen.query_one("#console-mixins-add", Button).press()
    await ready(app)
    assert any(
        row.name == name for row in app.runtime[-1].preferences("origin").entries
    ), str(app.screen.query_one("#console-mixins-status").render())


async def seed(scope):
    for name, placement in [
        ("Style", "before"),
        ("Summary", "after"),
        ("Diagram", "after"),
    ]:
        await scope.save_prompt(
            mode="local",
            name=name,
            artifact_type="mixin",
            prompt_format="structured",
            prompt_schema_version=3,
            prompt_definition={
                "kind": "text_mixin",
                "schema_version": 3,
                "body": name + " literal {body}\n",
                "placement": placement,
            },
        )


@pytest.mark.asyncio
async def test_mounted_selection_order_toggles_reopen_and_origin_fence(runtime):
    _, scope, store, origin, other, service = runtime
    await seed(scope)
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        for name in ("Style", "Summary", "Diagram"):
            await add(app, name)
        checkbox = app.screen.query_one("#console-mixin-enabled-1")
        checkbox.focus()
        await pilot.press("space")
        await ready(app)
        up = app.screen.query_one("#console-mixin-up-2", Button)
        up.focus()
        await pilot.press("enter")
        await ready(app)
        prefs = service.preferences(origin.id)
        assert [row.name for row in prefs.entries] == ["Style", "Diagram", "Summary"]
        assert [row.enabled for row in prefs.entries] == [True, True, False]
        app.screen.query_one("#console-prompts-close", Button).press()
        await pilot.pause()
        app.open_workbench()
        await ready(app)
        assert service.preferences(origin.id) == prefs
        store.switch_session(other.id)
        app.screen.query_one("#console-mixin-remove-0", Button).press()
        await ready(app)
        assert service.preferences(origin.id) == prefs
        assert not service.preferences(other.id).entries


@pytest.mark.asyncio
async def test_deleted_disabled_and_enabled_choices_keep_count_and_preview_is_read_only(
    runtime,
):
    from dataclasses import replace

    from textual.widgets import Static

    database, scope, _, origin, _, service = runtime
    await seed(scope)
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(80, 24)) as pilot:
        app.pilot = pilot
        await ready(app)
        for name in ("Style", "Summary"):
            await add(app, name)
        prefs = service.preferences(origin.id)
        service.replace_preferences(
            origin.id,
            expected_revision=prefs.revision,
            value=replace(
                prefs,
                entries=(prefs.entries[0], replace(prefs.entries[1], enabled=False)),
            ),
        )
        prefs = service.preferences(origin.id)
        before = prefs
        from tldw_chatbook.Widgets.Console.console_prompt_mixins_view import (
            MixinWorkbenchIntent,
        )

        snapshot, _ = await app.flow.preview(
            MixinWorkbenchIntent(
                origin.id, origin.incarnation_id, prefs.revision, "inspect"
            )
        )
        assert snapshot.items[0].definition.body == "Style literal {body}\n"
        assert service.preferences(origin.id) == before
        for row in prefs.entries:
            database.delete_prompt(row.source.record_uuid)
        await app.modal._refresh_mixins()
        view = app.screen.query_one("ConsolePromptMixinsView")
        assert len(view.projection.unavailable) == 2
        assert (
            str(view.query_one("#console-mixins-count", Static).render())
            == "Mix-ins · 1 enabled"
        )
        view.query_one("#console-mixins-preview", Button).press()
        await ready(app)
        assert "unavailable" in str(
            view.query_one("#console-mixins-status", Static).render()
        )
        assert service.preferences(origin.id) == prefs


@pytest.mark.asyncio
async def test_shared_editor_dirty_close_invalid_save_and_version_change_preserve_draft(
    runtime,
):
    from textual.widgets import Input, Static, TextArea

    _, scope, _, origin, _, service = runtime
    await seed(scope)
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        await add(app, "Style")
        app.screen.query_one("#console-mixin-inspect-0", Button).press()
        await ready(app)
        app.screen.query_one("#mixin-body", TextArea).load_text("")
        app.screen.query_one("#console-mixins-save", Button).press()
        await ready(app)
        assert "not saved" in str(
            app.screen.query_one("#console-mixins-status", Static).render()
        )
        assert app.screen.query_one("#mixin-body", TextArea).text == ""
        await pilot.press("escape")
        assert app.screen.query_one("#console-prompts-dirty-guard").display
        app.screen.query_one("#console-prompts-keep-editing", Button).press()
        await pilot.pause()
        app.screen.query_one("#mixin-body", TextArea).load_text(
            "Changed exact {body}\n"
        )
        app.screen.query_one("#mixin-name", Input).value = "Style updated"
        app.screen.query_one("#console-mixins-save", Button).press()
        await ready(app)
        source = service.preferences(origin.id).entries[0].source
        records = await scope.read_mixin_records(
            mode="local", record_uuids=(source.record_uuid,)
        )
        assert records[0]["name"] == "Style updated"
        assert records[0]["version"] == 2
        assert service.preferences(origin.id).entries[0].last_used_version is None


@pytest.mark.asyncio
async def test_mixin_save_writes_the_prompt_off_the_event_loop(runtime):
    """The Console mix-in Save runs its prompt write in a worker thread.

    update_prompt_by_id begins IMMEDIATE (TASK-38686), so a contended save
    waits for SQLite's write lock, for up to the 10 s busy timeout. On the
    event loop that wait would freeze the UI. The saved state, the focus it
    leaves, and the refusal copy for a write that fails in the worker are the
    ones the on-loop save produced.
    """
    import threading

    from textual.widgets import Input, Static

    from tldw_chatbook.DB.Prompts_DB import ExpectedVersionConflictError
    from tldw_chatbook.Widgets.Prompts.prompt_mixin_editor import PromptMixinEditor

    database, scope, _, origin, _, service = runtime
    await seed(scope)
    loop_thread = threading.get_ident()
    writers, refuse = [], []
    update = database.update_prompt_by_id

    def recording_update(*args, **kwargs):
        writers.append(threading.get_ident())
        if refuse:
            raise ExpectedVersionConflictError("changed", "Prompts", args[0])
        return update(*args, **kwargs)

    database.update_prompt_by_id = recording_update
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        await add(app, "Style")
        app.screen.query_one("#console-mixin-inspect-0", Button).press()
        await ready(app)
        app.screen.query_one("#mixin-name", Input).value = "Style saved"
        app.screen.query_one("#console-mixins-save", Button).press()
        await ready(app)
        source = service.preferences(origin.id).entries[0].source
        records = await scope.read_mixin_records(
            mode="local", record_uuids=(source.record_uuid,)
        )
        assert records[0]["name"] == "Style saved"
        assert not app.modal.query(PromptMixinEditor)
        # Measured while this save still ran on the event loop.
        assert getattr(app.focused, "id", None) == "console-prompts-close"

        app.screen.query_one("#console-mixin-inspect-0", Button).press()
        await ready(app)
        app.screen.query_one("#mixin-name", Input).value = "Style refused"
        refuse.append(True)
        app.screen.query_one("#console-mixins-save", Button).press()
        await ready(app)
        assert "Library changes were not saved" in str(
            app.screen.query_one("#console-mixins-status", Static).render()
        )
        assert app.screen.query_one("#mixin-name", Input).value == "Style refused"
    assert len(writers) == 2, writers
    assert loop_thread not in writers, "the prompt write ran on the event loop"


_SECOND_PRESSES = [
    "save",
    "preview",
    "escape",
    "back",
    "close",
    "reopen",
    "keep",
    "fail",
    "covered",
    "covered-fail",
    "quit",
    "clean-close",
    "clean-browse",
    "reverted-refresh",
    "reverted-toggle",
    "reverted-close",
    "discard-then-type",
    "discard-then-escape",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("second", _SECOND_PRESSES)
async def test_press_during_contended_mixin_save_cannot_cancel_it(
    runtime, second, monkeypatch
):
    """A press while a contended mix-in save waits cannot cancel it.

    The save's write runs in a worker thread (AC#5) and here waits for another
    writer's lock. Save and Preview start exclusive "console-mixins" workers,
    which used to cancel the save after its write landed. The editor then kept
    version 1 as unsaved, the preferences were never reconciled, and the next
    Save was refused (TASK-38686 review). Discard from Escape, Back or Close
    used to dismiss a modal opened on Mix-ins, cancelling its workers; in a
    modal opened on Browse it went back there, and reopening Mix-ins started
    an exclusive worker (TASK-38748). A leave now waits for a successful save
    (``fail``: a failed one keeps the edit; ``keep``: Keep editing cancels the
    leave; ``covered``: one finished under Ctrl+Q's question runs after Wait;
    ``covered-fail``: one failed under it stays dropped even when the resume
    runs before the save's StateChanged).
    Ctrl+Q refuses during the save (``quit``). ``clean-*`` save an unchanged
    editor and ``reverted-*`` undo the edit after Save, so Close, Browse,
    Refresh and a toggle skip the dirty guard; an undone edit's Close asks
    once the save makes it unsaved again (``reverted-close``). Typing after
    the Discard, or reopening the guard, replaces the waiting leave
    (``discard-then-*``).
    """
    import asyncio
    import sqlite3
    import threading
    from contextlib import closing

    from textual.widgets import Checkbox, Input, Static

    from tldw_chatbook.DB.Prompts_DB import ExpectedVersionConflictError
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
    from tldw_chatbook.Widgets.Prompts.prompt_mixin_editor import PromptMixinEditor

    database, scope, _, origin, _, service = runtime
    await seed(scope)
    writing, released = threading.Event(), threading.Event()
    failing = [True] if second in {"fail", "covered-fail"} else []
    update = database.update_prompt_by_id

    def entering_update(*args, **kwargs):
        writing.set()
        if failing:
            released.wait(10)
            raise ExpectedVersionConflictError("changed", "Prompts", args[0])
        return update(*args, **kwargs)

    def status_text():
        return str(app.modal.query_one("#console-mixins-status", Static).render())

    async def until(predicate, what):
        await _wait_for_condition(pilot, predicate, message=what)

    database.update_prompt_by_id = entering_update
    clean = second.startswith("clean-")
    reverted = second.startswith("reverted-")
    discard = second in {
        "escape",
        "back",
        "close",
        "reopen",
        "keep",
        "fail",
        "covered",
        "covered-fail",
        "discard-then-type",
        "discard-then-escape",
    }
    leaves = second in {"escape", "back", "close", "covered", "clean-close"}
    to_browse = second in {"reopen", "clean-browse"}
    kept_open = reverted or second == "discard-then-type"
    on_browse = second in {"reopen", "discard-then-escape"}
    name = "Style" if clean else "Style saved"
    app = WorkbenchHarness(runtime, "browse" if on_browse else "mixins")
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        if on_browse:
            await until(lambda: bool(app.screen.query("#console-prompts-mixins")), "Browse")
            app.screen.query_one("#console-prompts-mixins", Button).press()
        await ready(app)
        await add(app, "Style")
        app.screen.query_one("#console-mixin-inspect-0", Button).press()
        await ready(app)
        app.screen.query_one("#mixin-name", Input).value = name
        source = service.preferences(origin.id).entries[0].source

        def stored_version():
            with closing(sqlite3.connect(str(database.db_path))) as reader:
                return reader.execute(
                    "SELECT version FROM Prompts WHERE uuid = ?", (source.record_uuid,)
                ).fetchone()[0]

        enabled = app.modal.query_one("#console-mixin-enabled-0", Checkbox).value
        blocker = sqlite3.connect(str(database.db_path), isolation_level=None)
        try:
            blocker.execute("BEGIN IMMEDIATE")  # another writer holds the lock
            app.screen.query_one("#console-mixins-save", Button).press()
            # The save's write has started in its thread and waits for the lock.
            assert await asyncio.to_thread(writing.wait, 10)
            # Clear the Save press's own copy: the second press must show it.
            app.modal.query_one("#console-mixins-status", Static).update("")
            if reverted:  # the view is clean again while the edit saves
                app.modal.query_one("#mixin-name", Input).value = "Style"
                await pilot.pause()
            buttons = {
                "save": "#console-mixins-save",
                "preview": "#console-mixins-preview",
                "back": "#console-prompts-back",
                "reopen": "#console-prompts-back",
                "discard-then-escape": "#console-prompts-back",
                "close": "#console-prompts-close",
                "clean-close": "#console-prompts-close",
                "clean-browse": "#console-mixins-browse",
                "reverted-refresh": "#console-mixins-search",
                "reverted-close": "#console-prompts-close",
            }
            if second in buttons:
                app.screen.query_one(buttons[second], Button).press()
            elif second == "reverted-toggle":
                app.modal.query_one("#console-mixin-enabled-0", Checkbox).toggle()
            elif second == "quit":
                asked = app.run_worker(app.modal.confirm_quit(), exit_on_error=False)
                await until(lambda: asked.is_finished, "Ctrl+Q asked instead of refusing")
                assert asked.result is False
                assert any(
                    "Still saving Library changes." in note.message
                    for note in app._notifications
                )
            else:
                await pilot.press("escape")
            await pilot.pause()
            if discard:
                assert app.screen.query_one("#console-prompts-dirty-guard").display
                app.screen.query_one("#console-prompts-discard", Button).press()
                await pilot.pause()
            assert app.screen is app.modal and app.modal.query(
                "#console-mixins-status"
            ), "the press left Mix-ins while the save ran"
            if second != "quit":
                assert "Saving" in status_text()
            if second == "reverted-toggle":
                toggled = app.modal.query_one("#console-mixin-enabled-0", Checkbox)
                assert toggled.value is enabled
            if second in {"keep", "discard-then-escape"}:
                await pilot.press("escape")
                await pilot.pause()
                assert app.screen.query_one("#console-prompts-dirty-guard").display
            if second == "keep":
                app.screen.query_one("#console-prompts-keep-editing", Button).press()
                await pilot.pause()
            if second == "discard-then-type":
                app.modal.query_one("#mixin-name", Input).value = "Style typed"
                await pilot.pause()
            if second == "covered-fail":
                # Hold the save's StateChanged so the resume after Wait runs first.
                held, handler = [], ConsolePromptsModal.on_worker_state_changed

                async def hold(_modal, event):
                    held.append(event)

                monkeypatch.setattr(ConsolePromptsModal, "on_worker_state_changed", hold)
            if second in {"covered", "covered-fail"}:
                assert await app.modal.confirm_quit() is False
                asked = app.run_worker(app.modal.confirm_quit(), exit_on_error=False)
                await until(
                    lambda: isinstance(app.screen, ConfirmationDialog),
                    "the quit-anyway question",
                )
                question = app.screen
        finally:
            blocker.execute("COMMIT")
            blocker.close()
            released.set()
        if second == "covered-fail":
            await until(
                lambda: app.modal._mixin_save_worker.is_finished,
                "the save to fail under the question",
            )
            await until(lambda: "not saved" in status_text(), "the failure copy")
            assert app.screen is question and held, "StateChanged was not held"
            await pilot.click("#cancel-button")  # Wait: the resume runs first
            await until(lambda: asked.is_finished, "Wait to answer")
            await pilot.pause(0.2)
            assert app.screen is app.modal, "the resume left Mix-ins after a failed save"
            monkeypatch.setattr(ConsolePromptsModal, "on_worker_state_changed", handler)
            for event in held:  # the late StateChanged agrees
                await handler(app.modal, event)
            await pilot.pause()
            assert app.screen is app.modal
        if second in {"fail", "covered-fail"}:
            await until(lambda: "not saved" in status_text(), "the failure copy")
            await app.workers.wait_for_complete()
            assert app.screen is app.modal, "a failed save still left Mix-ins"
            assert app.modal.query_one("#mixin-name", Input).value == name
            assert (stored_version(), service.preferences(origin.id).entries[0].name) == (
                1,
                "Style",
            )
            failing.clear()
            app.modal.query_one("#console-mixins-save", Button).press()
            await ready(app)
        if second == "covered":
            # Not workers.wait_for_complete(): the question's worker waits for Wait.
            await until(
                lambda: app.modal._mixin_save_worker.is_finished,
                "the save to finish under the question",
            )
            await pilot.pause(0.2)
            assert app.screen is question and app.modal in app.screen_stack
            await pilot.click("#cancel-button")  # Wait
            await until(lambda: asked.is_finished, "Wait to answer")
            assert asked.result is False
        if second == "discard-then-escape":
            # The guard asked again, so the Discard before it no longer applies.
            await app.workers.wait_for_complete()
            await pilot.pause(0.2)
            assert app.screen is app.modal and app.modal.query(
                "#console-mixins-status"
            ), "the replaced Discard still left Mix-ins"
            assert app.screen.query_one("#console-prompts-dirty-guard").display
            app.screen.query_one("#console-prompts-keep-editing", Button).press()
            await pilot.pause()
        if leaves:
            await until(
                lambda: app.modal not in app.screen_stack,
                "the leave did not run after the save",
            )
        elif to_browse:
            await until(
                lambda: bool(app.screen.query("#console-prompts-mixins")),
                "the leave did not go back to Browse after the save",
            )
        elif second == "reverted-close":
            # The save made "Style" differ from what was saved, so Close asks.
            await until(
                lambda: app.modal.query_one("#console-prompts-dirty-guard").display,
                "the undone edit's Close did not ask after the save",
            )
            assert app.screen is app.modal
            assert "Earlier Library edit saved" in status_text()
            app.screen.query_one("#console-prompts-keep-editing", Button).press()
            await ready(app)
        else:
            await ready(app)
            assert app.screen is app.modal, "the Discard ran over a newer choice"
            if kept_open:
                assert "Earlier Library edit saved" in status_text()
                if second == "discard-then-type":
                    typed = app.modal.query_one("#mixin-name", Input).value
                    assert typed == "Style typed"
            else:
                assert not app.modal.query(PromptMixinEditor), "the editor kept version 1"
        await until(lambda: stored_version() == 2, "the write did not land")
        await app.workers.wait_for_complete()
        # Checked before any reopen: a reopened projection reconciles on its own.
        assert service.preferences(origin.id).entries[0].name == name
        if to_browse:
            app.screen.query_one("#console-prompts-mixins", Button).press()
            await ready(app)
        elif leaves:
            app.open_workbench()
            await ready(app)

        if not app.modal.query(PromptMixinEditor):  # kept_open cases keep it
            app.screen.query_one("#console-mixin-inspect-0", Button).press()
            await ready(app)
        app.screen.query_one("#mixin-name", Input).value = "Style again"
        app.screen.query_one("#console-mixins-save", Button).press()
        await ready(app)
        records = await scope.read_mixin_records(
            mode="local", record_uuids=(source.record_uuid,)
        )
        assert (records[0]["version"], records[0]["name"]) == (3, "Style again")


@pytest.mark.asyncio
async def test_source_replacement_and_stale_revision_refuse_captured_intent(runtime):
    from dataclasses import replace

    from tldw_chatbook.Chat.console_prompt_mixins import MixinSourceChangedError

    _, scope, _, origin, _, service = runtime
    await seed(scope)
    flow = _ConsolePromptMixinsFlow(
        service=service, session_id=origin.id, is_current=lambda: True
    )
    projection = await flow.project()
    from tldw_chatbook.Widgets.Console.console_prompt_mixins_view import (
        MixinWorkbenchIntent,
    )

    intent = MixinWorkbenchIntent(
        origin.id, origin.incarnation_id, 0, "add", projection.candidates[0][1]
    )
    await flow.apply(intent)
    with pytest.raises(MixinSourceChangedError):
        await flow.apply(intent)
    intent = replace(intent, revision=1)
    service.prompt_scope_service = PromptScopeService(
        local_service=LocalPromptService(runtime[0]), server_service=None
    )
    with pytest.raises(MixinSourceChangedError):
        await flow.apply(intent)
    service.prompt_scope_service = scope


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(160, 45), (100, 30), (80, 24)])
async def test_real_console_prompts_action_retains_browse_and_controls_runtime(
    runtime, size
):
    from Tests.UI.app_factory import attach_chachanotes_db
    from Tests.UI.test_console_prompts_controller import (
        ConsoleHarness,
        _configure_native_ready_console,
    )
    from Tests.UI.test_destination_shells import _wait_for_selector
    from Tests.UI.test_library_prompts_canvas import _build_test_app
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleComposerBar
    from tldw_chatbook.Widgets.Console.console_composer_menu_modal import ACTION_PROMPTS

    _, scope, _, _, _, _ = runtime
    await seed(scope)
    application = _build_test_app()
    attach_chachanotes_db(application)
    _configure_native_ready_console(application)
    application.prompt_scope_service = scope

    class NativeHarness(ConsoleHarness):
        CSS_PATH = TldwCli.CSS_PATH

    host = NativeHarness(application)
    try:
        async with host.run_test(size=size) as pilot:
            host.pilot = pilot
            console = host.screen
            await _wait_for_selector(console, pilot, "#console-native-composer")
            store = console._ensure_console_chat_store()
            origin = store.active_session_id
            service = console._prompts._mixin_service()
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            composer.insert_text("Original draft")
            system = store.session_settings(origin).system_prompt
            console._handle_console_composer_menu_choice(ACTION_PROMPTS)
            await _wait_for_condition(
                pilot,
                lambda: bool(host.screen.query("#console-prompts-mixins")),
                message="Prompts action did not open Browse",
            )
            assert host.screen.state.mode == "browse"
            assert await pilot.click("#console-prompts-mixins")
            await ready(host)
            # Reuse the real runtime accessor when asserting Add controls.
            host.runtime = (None, scope, store, store._sessions[origin], None, service)
            select = host.screen.query_one("#console-mixins-library")
            select.value = next(
                value for label, value in select._options if str(label) == "Style"
            )
            host.screen.query_one("#console-mixins-add", Button).press()
            await ready(host)
            assert [row.name for row in service.preferences(origin).entries] == [
                "Style"
            ]
            for name in ("Summary", "Diagram"):
                select = host.screen.query_one("#console-mixins-library")
                select.value = next(
                    value for label, value in select._options if str(label) == name
                )
                host.screen.query_one("#console-mixins-add", Button).press()
                await ready(host)
            checkbox = host.screen.query_one("#console-mixin-enabled-1")
            checkbox.focus()
            await pilot.press("space")
            await ready(host)
            host.screen.query_one("#console-mixin-up-2", Button).focus()
            await pilot.press("enter")
            await ready(host)
            assert [row.name for row in service.preferences(origin).entries] == [
                "Style",
                "Diagram",
                "Summary",
            ]
            assert [row.enabled for row in service.preferences(origin).entries] == [
                True,
                True,
                False,
            ]
            assert composer.draft_text() == "Original draft"
            assert store.session_settings(origin).system_prompt == system
            before_preview = service.preferences(origin)
            host.screen.query_one("#console-mixins-preview", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: (
                    "Exact next-send preview"
                    in str(
                        host.screen.query_one(
                            "#console-mixins-preview-content"
                        ).render()
                    )
                ),
                message="Next-send preview did not finish",
            )
            preview = str(
                host.screen.query_one("#console-mixins-preview-content").render()
            )
            assert "Style literal" in preview and "Diagram literal" in preview
            assert "Summary literal" not in preview and "Original draft" in preview
            assert service.preferences(origin) == before_preview
            import os

            capture_dir = os.environ.get("TASK8_CAPTURE_DIR")
            if capture_dir:
                from pathlib import Path

                Path(capture_dir).mkdir(parents=True, exist_ok=True)
                host.save_screenshot(
                    path=capture_dir, filename=f"workbench-{size[0]}x{size[1]}.svg"
                )
            host.screen.query_one("#console-mixin-enabled-0").focus()
            await pilot.press("tab")
            assert host.focused.id == "console-mixin-inspect-0"
            await pilot.press("enter")
            await _wait_for_condition(
                pilot,
                lambda: bool(host.screen.query("#mixin-name")),
                message="Shared editor did not open",
            )
            await host.workers.wait_for_complete()
            await pilot.pause()
            if capture_dir:
                host.save_screenshot(
                    path=capture_dir, filename=f"editor-{size[0]}x{size[1]}.svg"
                )
            await pilot.press("escape")
            await pilot.pause()
            assert host.screen is console
            await _wait_for_condition(
                pilot,
                lambda: host.focused is composer,
                message="Composer opener focus was not restored",
            )
    finally:
        await application._shutdown_app_owned_lifecycles()
        await application.evaluation_orchestrator.aclose()
        application.local_workspace_db.close()
        application.local_library_collections_db.close()
        application.subscriptions_db.close()


@pytest.mark.asyncio
async def test_live_unsaved_choices_retry_existing_settings_component(runtime):
    from dataclasses import replace

    from tldw_chatbook.Chat.console_chat_store import ConsoleSettingsComponent

    _, scope, store, origin, _, service = runtime
    await seed(scope)

    class FailingPersistence:
        fail = True

        def save_conversation_mixin_preferences(
            self, *, conversation_id, expected_revision, value
        ):
            if self.fail:
                raise OSError("injected storage failure")
            return replace(value, revision=expected_revision + 1)

    persistence = FailingPersistence()
    store.persistence = persistence
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        await add(app, "Style")
        origin.ephemeral = False
        origin.persisted_conversation_id = "saved-origin"
        outcome = await store.persist_prompt_mixin_preferences(origin.id)
        assert ConsoleSettingsComponent.PROMPT_MIXINS in outcome.failed_components
        await app.modal._refresh_mixins()
        retry = app.screen.query_one("#console-mixins-retry", Button)
        assert retry.display
        prefs = service.preferences(origin.id)
        persistence.fail = False
        retry.focus()
        await pilot.press("enter")
        await ready(app)
        assert not app.screen.query_one("#console-mixins-retry", Button).display
        assert service.preferences(origin.id).entries == prefs.entries


@pytest.mark.asyncio
async def test_external_placement_edit_moves_disabled_choice_once_to_group_end(runtime):
    from dataclasses import replace

    _, scope, _, origin, _, service = runtime
    await seed(scope)
    flow = _ConsolePromptMixinsFlow(
        service=service, session_id=origin.id, is_current=lambda: True
    )
    from tldw_chatbook.Widgets.Console.console_prompt_mixins_view import (
        MixinWorkbenchIntent,
    )

    for name in ("Style", "Summary", "Diagram"):
        projection = await flow.project()
        ref = next(ref for label, ref in projection.candidates if label == name)
        await flow.apply(
            MixinWorkbenchIntent(
                origin.id,
                origin.incarnation_id,
                projection.preferences.revision,
                "add",
                ref,
            )
        )
    prefs = service.preferences(origin.id)
    service.replace_preferences(
        origin.id,
        expected_revision=prefs.revision,
        value=replace(
            prefs,
            entries=(replace(prefs.entries[0], enabled=False), *prefs.entries[1:]),
        ),
    )
    prefs = service.preferences(origin.id)
    await scope.save_prompt(
        mode="local",
        prompt_identifier=prefs.entries[0].source.record_uuid,
        expected_version=1,
        name="Style",
        artifact_type="mixin",
        prompt_format="structured",
        prompt_schema_version=3,
        prompt_definition={
            "kind": "text_mixin",
            "schema_version": 3,
            "body": "new body",
            "placement": "after",
        },
    )
    projected = await flow.project()
    assert [row.name for row in projected.preferences.entries] == [
        "Summary",
        "Diagram",
        "Style",
    ]
    assert not projected.preferences.entries[-1].enabled
    assert projected.preferences.entries[-1].last_used_version is None
    revision = projected.preferences.revision
    assert (await flow.project()).preferences.revision == revision


@pytest.mark.asyncio
async def test_held_refresh_cannot_overwrite_newer_toggle(runtime):
    import asyncio
    from dataclasses import replace

    _, scope, _, origin, _, service = runtime
    await seed(scope)
    flow = _ConsolePromptMixinsFlow(
        service=service, session_id=origin.id, is_current=lambda: True
    )
    from tldw_chatbook.Widgets.Console.console_prompt_mixins_view import (
        MixinWorkbenchIntent,
    )

    projection = await flow.project()
    await flow.apply(
        MixinWorkbenchIntent(
            origin.id, origin.incarnation_id, 0, "add", projection.candidates[0][1]
        )
    )
    entered, release = asyncio.Event(), asyncio.Event()
    original = scope.read_mixin_records

    async def held(**kwargs):
        entered.set()
        await asyncio.wait_for(release.wait(), 5)
        return await original(**kwargs)

    scope.read_mixin_records = held
    pending = asyncio.create_task(flow.project())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        prefs = service.preferences(origin.id)
        wanted = service.replace_preferences(
            origin.id,
            expected_revision=prefs.revision,
            value=replace(prefs, entries=(replace(prefs.entries[0], enabled=False),)),
        )
        release.set()
        with pytest.raises(ValueError, match="mixin_workbench_revision_changed"):
            await pending
        assert service.preferences(origin.id) == wanted
    finally:
        release.set()
        scope.read_mixin_records = original
        if not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_held_projection_cannot_replace_browse_after_navigation(runtime, failed):
    import asyncio

    from tldw_chatbook.Widgets.Console.console_prompt_mixins_view import (
        ConsolePromptMixinsView,
    )
    from tldw_chatbook.Widgets.Console.console_prompts_browse import (
        ConsolePromptsBrowse,
    )

    _, scope, _, _, _, _ = runtime
    await seed(scope)
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        entered, release = asyncio.Event(), asyncio.Event()
        original = app.flow.project

        async def held(**kwargs):
            projected = await original(**kwargs)
            entered.set()
            await asyncio.wait_for(release.wait(), 5)
            if failed:
                raise ValueError("injected projection failure")
            return projected

        app.flow.project = held
        worker = app.modal.run_worker(
            app.modal._refresh_mixins(), group="console-mixins"
        )
        try:
            await asyncio.wait_for(entered.wait(), 5)
            await app.modal.enter_mode("browse")
            browse = app.modal.query_one(ConsolePromptsBrowse)
            release.set()
            await worker.wait()
            assert app.modal.state.mode == "browse"
            assert app.modal.query_one(ConsolePromptsBrowse) is browse
            assert not app.modal.query(ConsolePromptMixinsView)
        finally:
            release.set()


@pytest.mark.asyncio
async def test_held_save_preserves_newer_raw_editor_draft_and_can_save_again(runtime):
    import asyncio

    from textual.widgets import Input, Select, TextArea

    from tldw_chatbook.Widgets.Prompts.prompt_mixin_editor import PromptMixinEditor

    _, scope, _, origin, _, service = runtime
    await seed(scope)
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        await add(app, "Style")
        app.modal.query_one("#console-mixin-inspect-0", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: bool(app.modal.query("#mixin-placement #label")),
            message="Editor placement control did not finish mounting",
        )
        editor = app.modal.query_one(PromptMixinEditor)
        editor.query_one("#mixin-name", Input).value = "Saved Style"
        editor.query_one("#mixin-placement", Select).value = "after"
        editor.query_one("#mixin-body", TextArea).load_text("saved first draft")
        entered, release = asyncio.Event(), asyncio.Event()
        original = app.flow.save

        async def held(*args):
            entered.set()
            await asyncio.wait_for(release.wait(), 5)
            return await original(*args)

        app.flow.save = held
        app.modal.query_one("#console-mixins-save", Button).press()
        try:
            await asyncio.wait_for(entered.wait(), 5)
            editor.query_one("#mixin-body", TextArea).load_text("newer unsaved draft")
            release.set()
            await app.workers.wait_for_complete()
            assert app.modal.query_one(PromptMixinEditor) is editor
            assert editor.read_draft()[1] == "newer unsaved draft"
            assert app.modal._holds_dirty_edit()
            reference = service.preferences(origin.id).entries[0].source
            records = await scope.read_mixin_records(
                mode="local", record_uuids=(reference.record_uuid,)
            )
            assert records[0]["version"] == 2
            assert records[0]["user_prompt"] == "saved first draft"
            app.flow.save = original
            app.modal.query_one("#console-mixins-save", Button).press()
            await ready(app)
            records = await scope.read_mixin_records(
                mode="local", record_uuids=(reference.record_uuid,)
            )
            assert records[0]["version"] == 3
            assert records[0]["user_prompt"] == "newer unsaved draft"
            assert not app.modal.query(PromptMixinEditor)
        finally:
            release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["inspect", "save", "preview"])
@pytest.mark.parametrize("failed", [False, True])
async def test_held_completion_cannot_publish_into_new_workbench_mode(
    runtime, operation, failed
):
    import asyncio

    from textual.widgets import TextArea

    from tldw_chatbook.Widgets.Console.console_prompt_mixins_view import (
        ConsolePromptMixinsView,
    )
    from tldw_chatbook.Widgets.Console.console_prompts_browse import (
        ConsolePromptsBrowse,
    )
    from tldw_chatbook.Widgets.Prompts.prompt_mixin_editor import PromptMixinEditor

    _, scope, _, _, _, _ = runtime
    await seed(scope)
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        await add(app, "Style")
        if operation == "save":
            app.modal.query_one("#console-mixin-inspect-0", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: bool(app.modal.query(PromptMixinEditor)),
                message="Editor did not mount",
            )
            await app.workers.wait_for_complete()
            app.modal.query_one("#mixin-body", TextArea).load_text(
                "Explicitly saved edit"
            )
        entered, release = asyncio.Event(), asyncio.Event()
        original = getattr(app.flow, operation)

        async def held(*args, **kwargs):
            try:
                result = await original(*args, **kwargs)
            except Exception as exc:
                app.delayed_error = exc
                entered.set()
                raise
            entered.set()
            await asyncio.wait_for(release.wait(), 5)
            if failed:
                raise ValueError("injected delayed completion failure")
            return result

        setattr(app.flow, operation, held)
        view = app.modal.query_one(ConsolePromptMixinsView)
        pending = (
            app.modal._save_mixin_editor()
            if operation == "save"
            else app.modal._preview_mixins()
            if operation == "preview"
            else app.modal._apply_mixin_intent(
                view.intent("inspect", view.projection.preferences.entries[0].source)
            )
        )
        worker = app.modal.run_worker(pending, group="console-mixins")
        try:
            await asyncio.wait_for(entered.wait(), 5)
            assert not hasattr(app, "delayed_error"), repr(
                getattr(app, "delayed_error", None)
            )
            await app.modal.enter_mode("browse")
            browse = app.modal.query_one(ConsolePromptsBrowse)
            release.set()
            await worker.wait()
            assert app.modal.state.mode == "browse"
            assert app.modal.query_one(ConsolePromptsBrowse) is browse
            assert not app.modal.query(ConsolePromptMixinsView)
        finally:
            release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["server", "local"])
async def test_ordinary_browse_mixin_capability_refusal_and_local_open(runtime, source):
    from textual.widgets import Static

    from Tests.Prompt_Management.test_prompt_scope_service import (
        FakeServerPromptService,
        modern_prompt_health,
    )
    from tldw_chatbook.Widgets.Console.console_prompt_mixins_view import (
        ConsolePromptMixinsView,
    )
    from tldw_chatbook.Widgets.Console.console_prompts_browse import (
        ConsolePromptsBrowse,
    )

    db, scope, _, _, _, _ = runtime
    await seed(scope)
    record = db.get_prompt_by_id(db.get_all_active_prompt_ids()[0])
    health = modern_prompt_health(
        structured_kinds=[{"schema_version": 3, "kind": "text_mixin"}]
    )
    health["capabilities"]["artifact_types"].append("mixin")
    server = FakeServerPromptService(health=health)
    server.prompt = record
    scope.server_service = server
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        app.modal.state = app.modal.state.with_source(source)
        await app.modal.enter_mode("browse")
        await pilot.pause()
        browse = app.modal.query_one(ConsolePromptsBrowse)
        await app.modal.open_artifact(
            record["name"] if source == "local" else str(record["id"])
        )
        await pilot.pause()
        if source == "server":
            assert app.modal.state.mode == "browse"
            assert app.modal.state.source == "server"
            assert app.modal.query_one(ConsolePromptsBrowse) is browse
            assert "cannot capture Mix-ins" in str(
                browse.query_one("#console-prompts-browse-status", Static).render()
            )
            assert not app.modal.query(ConsolePromptMixinsView)
        else:
            assert app.modal.state.mode == "mixins"
            assert app.modal.query("PromptMixinEditor")


@pytest.mark.asyncio
@pytest.mark.parametrize("completion", ["stale", "failure"])
async def test_browse_mixin_open_awaited_transition_is_fenced(
    runtime, monkeypatch, completion
):
    import asyncio

    from tldw_chatbook.Widgets.Console.console_prompts_browse import (
        ConsolePromptsBrowse,
    )

    db, scope, _, _, _, _ = runtime
    await seed(scope)
    record = db.get_prompt_by_id(db.get_all_active_prompt_ids()[0])
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        await app.modal.enter_mode("browse")
        entered, release = asyncio.Event(), asyncio.Event()
        original = app.flow.project

        async def held(**kwargs):
            entered.set()
            await release.wait()
            if completion == "failure":
                raise ValueError("source unavailable")
            return await original(**kwargs)

        monkeypatch.setattr(app.flow, "project", held)
        task = asyncio.create_task(app.modal.open_artifact(record["name"]))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            if completion == "stale":
                await app.modal.enter_mode("browse")
        finally:
            release.set()
        await asyncio.wait_for(task, 5)
        assert not app.modal.query("PromptMixinEditor")
        if completion == "stale":
            assert app.modal.state.mode == "browse"
            assert app.modal.query(ConsolePromptsBrowse)


@pytest.mark.asyncio
@pytest.mark.parametrize("transition", ["keep", "save", "discard"])
async def test_dirty_toggle_restores_truth_without_losing_editor(runtime, transition):
    from textual.widgets import Checkbox, TextArea

    _, scope, _, origin, _, service = runtime
    await seed(scope)
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        await add(app, "Style")
        app.screen.query_one("#console-mixin-inspect-0", Button).press()
        await ready(app)
        editor = app.screen.query_one("#mixin-body", TextArea)
        editor.load_text("Unsaved exact {body}")
        before = service.preferences(origin.id)
        checkbox = app.screen.query_one("#console-mixin-enabled-0", Checkbox)
        checkbox.focus()
        await pilot.press("space")
        await pilot.pause()
        assert checkbox.value is before.entries[0].enabled
        assert service.preferences(origin.id) == before
        assert editor.text == "Unsaved exact {body}"
        assert app.screen.query_one("#console-prompts-dirty-guard").display
        if transition == "discard":
            app.screen.query_one("#console-prompts-discard", Button).press()
            await pilot.pause()
            app.open_workbench()
        else:
            app.screen.query_one("#console-prompts-keep-editing", Button).press()
            await pilot.pause()
            assert editor.text == "Unsaved exact {body}"
            if transition == "save":
                app.screen.query_one("#console-mixins-save", Button).press()
        await ready(app)
        assert app.screen.query_one("#console-mixin-enabled-0", Checkbox).value
        assert service.preferences(origin.id).entries[0].enabled
        if transition != "save":
            assert service.preferences(origin.id) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["source", "stale"])
async def test_failed_toggle_restores_authoritative_state_once(
    runtime, monkeypatch, failure
):
    from dataclasses import replace

    from textual.widgets import Checkbox

    from tldw_chatbook.Chat.console_prompt_mixins import MixinSourceChangedError

    _, scope, _, origin, _, service = runtime
    await seed(scope)
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        await add(app, "Style")
        before = service.preferences(origin.id)
        calls = []
        apply = app.flow.apply

        async def fail(intent):
            calls.append(intent)
            if failure == "source":
                raise MixinSourceChangedError("mixin_source_changed")
            service.replace_preferences(
                origin.id,
                expected_revision=before.revision,
                value=replace(
                    before, entries=(replace(before.entries[0], enabled=False),)
                ),
            )
            return await apply(intent)

        monkeypatch.setattr(app.flow, "apply", fail)
        checkbox = app.screen.query_one("#console-mixin-enabled-0", Checkbox)
        checkbox.focus()
        await pilot.press("space")
        await ready(app)
        assert len(calls) == 1
        assert checkbox.value is service.preferences(origin.id).entries[0].enabled


@pytest.mark.asyncio
@pytest.mark.parametrize("scope_name", ["conversation", "global"])
async def test_artifact_event_keeps_confirmation_pump_responsive(runtime, scope_name):
    from Tests.UI.test_console_capture_policy_dialog import _PolicyHost, _snapshot
    from tldw_chatbook.Chat.console_exchange_capture import CaptureDetail
    from tldw_chatbook.Widgets.Console.console_capture_policy_dialog import (
        CaptureScope,
        ConsoleCapturePolicyDialog,
    )
    from tldw_chatbook.Widgets.Console.console_prompts_browse import (
        ConsolePromptsBrowse,
    )

    _, source, _, _, _, _ = runtime
    await seed(source)
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        await app.modal.enter_mode("browse")
        await pilot.pause()
        original = app.modal._detail
        host = _PolicyHost(_snapshot())
        finished = []

        async def detail(backend, identifier):
            # Exercise the production modal wait through the actual ArtifactSelected
            # dispatch route, rather than calling open_artifact from a test worker.
            dialog = ConsoleCapturePolicyDialog(host.bindings())
            await app.push_screen(dialog)
            result = await dialog.apply(CaptureScope(scope_name), CaptureDetail.FULL)
            finished.append(result)
            dialog.dismiss(None)
            return await original(backend, identifier)

        app.modal._detail = detail
        identifier = "Style"
        app.modal.query_one(ConsolePromptsBrowse).post_message(
            ConsolePromptsBrowse.ArtifactSelected(identifier)
        )
        cancel_id = (
            "#global-full-cancel" if scope_name == "global" else "#cancel-button"
        )
        await _wait_for_condition(
            pilot,
            lambda: bool(app.screen.query(cancel_id)),
            message="Artifact worker did not reach real confirmation",
        )
        app.screen.query_one(cancel_id, Button).press()
        await _wait_for_condition(
            pilot, lambda: bool(finished), message="Cancel blocked the event pump"
        )
        await app.workers.wait_for_complete()
        assert finished == [None]
        assert not host.calls
        assert app.screen is app.modal


@pytest.mark.asyncio
async def test_accepted_toggle_preserves_editor_dirtied_during_apply(
    runtime, monkeypatch
):
    import asyncio

    from textual.widgets import Checkbox, TextArea

    _, scope, _, origin, _, service = runtime
    await seed(scope)
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        await add(app, "Style")
        app.screen.query_one("#console-mixin-inspect-0", Button).press()
        await ready(app)
        entered, release = asyncio.Event(), asyncio.Event()
        apply = app.flow.apply

        async def held(intent):
            entered.set()
            await release.wait()
            return await apply(intent)

        monkeypatch.setattr(app.flow, "apply", held)
        editor = app.screen.query_one("#mixin-body", TextArea)
        checkbox = app.screen.query_one("#console-mixin-enabled-0", Checkbox)
        checkbox.focus()
        await pilot.press("space")
        try:
            await asyncio.wait_for(entered.wait(), 5)
            editor.load_text("newer unsaved {body}")
        finally:
            release.set()
        await ready(app)
        assert not service.preferences(origin.id).entries[0].enabled
        assert checkbox.value is False
        assert "0 enabled" in str(
            app.screen.query_one("#console-mixins-count").render()
        )
        assert app.screen.query_one("#mixin-body", TextArea) is editor
        assert editor.text == "newer unsaved {body}"
        checkbox.focus()
        await pilot.press("space")
        await pilot.pause()
        assert checkbox.value is False
        assert app.screen.query_one("#console-prompts-dirty-guard").display
        assert not service.preferences(origin.id).entries[0].enabled
        assert editor.text == "newer unsaved {body}"


@pytest.mark.asyncio
async def test_accepted_layout_observation_invalidates_old_workbench_intent(runtime):

    from tldw_chatbook.Chat.console_prompt_mixins import (
        MixinPreferenceConflictError,
        MixinSourceChangedError,
    )
    from tldw_chatbook.Widgets.Console.console_prompt_mixins_view import (
        MixinWorkbenchIntent,
    )

    _, scope, _, origin, _, service = runtime
    await seed(scope)
    flow = _ConsolePromptMixinsFlow(
        service=service, session_id=origin.id, is_current=lambda: True
    )
    for name in ("Style", "Summary"):
        projection = await flow.project()
        source = next(
            source for label, source in projection.candidates if label == name
        )
        await flow.apply(
            MixinWorkbenchIntent(
                origin.id,
                origin.incarnation_id,
                projection.preferences.revision,
                "add",
                source,
            )
        )
    before = service.preferences(origin.id)
    source = before.entries[0].source
    old_intent = MixinWorkbenchIntent(
        origin.id, origin.incarnation_id, before.revision, "down", source
    )
    await scope.save_prompt(
        mode="local",
        prompt_identifier=source.record_uuid,
        expected_version=1,
        name="Style moved",
        artifact_type="mixin",
        prompt_format="structured",
        prompt_schema_version=3,
        prompt_definition={
            "kind": "text_mixin",
            "schema_version": 3,
            "body": "new body",
            "placement": "after",
        },
    )
    current = service._capture_currentness(origin.id, expected_revision=before.revision)
    snapshot = await service.capture(origin.id, expected_revision=before.revision)
    assert snapshot.items[-1].source == source
    assert snapshot.items[-1].definition.placement == "after"
    service.publish_accepted_usage(
        origin.id, snapshot, observed_revision=current.revision
    )
    # The old pre-acceptance witness and UI intent are now stale. Accepted
    # execution is already beyond that fence (covered by native sends).
    with pytest.raises(MixinPreferenceConflictError):
        current()
    facts = service.preferences(origin.id)
    assert facts.revision == before.revision + 1
    assert facts.entries[-1].source == source
    assert facts.entries[-1].last_used_version == 2
    with pytest.raises(MixinSourceChangedError):
        await flow.apply(old_intent)
    projected = await flow.project()
    assert projected.preferences.revision > before.revision
    assert projected.preferences.entries[-1].source == source
    assert projected.preferences.entries[-1].name == "Style moved"
    assert source not in projected.updated
    with pytest.raises(MixinSourceChangedError):
        await flow.apply(old_intent)


@pytest.mark.asyncio
@pytest.mark.parametrize("artifact_type", ["prompt", "recipe"])
@pytest.mark.parametrize("departure", ["dirty_mixins", "source", "unmount"])
async def test_artifact_capture_completion_cannot_replace_newer_work(
    runtime, artifact_type, departure
):
    import asyncio

    from textual.widgets import TextArea

    from Tests.UI.test_console_prompts_modal import _definition
    from tldw_chatbook.Widgets.Console.console_prompts_browse import (
        ConsolePromptsBrowse,
    )

    _, scope, _, _, _, _ = runtime
    await seed(scope)
    await scope.save_prompt(
        mode="local",
        name="Held artifact",
        artifact_type=artifact_type,
        prompt_format="structured",
        prompt_schema_version=2,
        prompt_definition=_definition("block_" + artifact_type),
    )
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 35)) as pilot:
        app.pilot = pilot
        await ready(app)
        await add(app, "Style")
        if artifact_type == "recipe":
            await app.modal.enter_mode("improve")
            app.modal.query_one("#console-prompts-structured-recipe", Button).press()
            await pilot.pause()
            app.modal.query_one("#console-prompts-recipe-saved", Button).press()
            await pilot.pause()
            assert app.modal._recipe_selecting
        else:
            await app.modal.enter_mode("browse")
        entered, release = asyncio.Event(), asyncio.Event()
        target = object()

        async def capture():
            entered.set()
            await release.wait()
            return target

        app.modal._capture_manual_resolution = capture
        app.modal.query_one(ConsolePromptsBrowse).post_message(
            ConsolePromptsBrowse.ArtifactSelected("Held artifact")
        )
        editor = None
        generation = app.modal._mixin_generation
        try:
            await asyncio.wait_for(entered.wait(), 5)
            if departure == "dirty_mixins":
                app.modal.query_one("#console-prompts-mixins", Button).press()
                await _wait_for_condition(
                    pilot,
                    lambda: bool(app.modal.query("#console-mixin-inspect-0")),
                    message="New mix-ins view missing",
                )
                app.modal.query_one("#console-mixin-inspect-0", Button).press()
                await _wait_for_condition(
                    pilot,
                    lambda: bool(app.modal.query("#mixin-body")),
                    message="New editor missing",
                )
                editor = app.modal.query_one("#mixin-body", TextArea)
                editor.load_text("unsaved current work")
                await pilot.pause()
            elif departure == "source":
                app.modal.query_one(ConsolePromptsBrowse).post_message(
                    ConsolePromptsBrowse.SourceChanged("draft_shelf")
                )
                await _wait_for_condition(
                    pilot,
                    lambda: app.modal.state.source == "draft_shelf",
                    message="Source did not change",
                )
            else:
                await app.modal.dismiss(None)
                await app.modal.remove()
                await pilot.pause()
        finally:
            release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.modal._manual_apply_resolution is not target
        if editor is not None:
            assert app.modal.state.mode == "mixins"
            assert app.modal.query_one("#mixin-body", TextArea) is editor
            assert editor.text == "unsaved current work"
        elif departure == "source":
            assert app.modal.state.source == "draft_shelf"
            assert app.modal.state.mode == "browse"
        else:
            assert app.modal not in app.screen_stack
            assert app.modal._mixin_generation > generation


@pytest.mark.asyncio
@pytest.mark.parametrize("departure", ["close", "back"])
async def test_browse_mixins_read_does_not_hold_navigation(runtime, departure):
    import asyncio

    from tldw_chatbook.Widgets.Console.console_prompts_browse import (
        ConsolePromptsBrowse,
    )

    _, scope, _, _, _, _ = runtime
    await seed(scope)
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        app.pilot = pilot
        await ready(app)
        await add(app, "Style")
        await app.modal.enter_mode("browse")
        await app.modal.reload_browse()
        await pilot.pause()
        entered, release = asyncio.Event(), asyncio.Event()
        original = scope.read_mixin_records

        async def held(**kwargs):
            entered.set()
            await release.wait()
            return await original(**kwargs)

        scope.read_mixin_records = held
        app.modal.query_one("#console-prompts-mixins", Button).press()
        try:
            await asyncio.wait_for(entered.wait(), 5)
            app.modal.query_one(f"#console-prompts-{departure}", Button).press()
            for _ in range(250):
                departed = (
                    app.screen is not app.modal
                    if departure == "close"
                    else app.modal.state.mode == "browse"
                    and bool(app.modal.query(ConsolePromptsBrowse))
                )
                if departed:
                    break
                await asyncio.sleep(0.02)
            assert departed, "Mix-ins source read held the modal navigation pump"
            generation = app.modal._mixin_generation
        finally:
            release.set()
            scope.read_mixin_records = original
        await app.workers.wait_for_complete()
        await pilot.pause()
        if departure == "close":
            assert app.modal not in app.screen_stack
        else:
            assert app.modal.state.mode == "browse"
            assert app.modal.query(ConsolePromptsBrowse)
            assert not app.modal.query("#console-mixins-add")
        assert app.modal._mixin_generation == generation


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (100, 30)], ids=["80x24", "100x30"])
async def test_mixins_actions_fit_without_clipping_and_enter_searches(
    runtime, size: tuple[int, int]
):
    """TASK-45500.5 (F-07 + F-33): Add/Search/Previous/Next fit and Enter searches."""
    from textual.widgets import Input

    _, scope, _, _, _, _ = runtime
    await seed(scope)
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=size) as pilot:
        app.pilot = pilot
        await ready(app)
        shell = app.screen.query_one("#console-prompts-modal")
        for selector in (
            "#console-mixins-browse",
            "#console-mixins-preview",
            "#console-mixins-search",
            "#console-mixins-add",
            "#console-mixins-previous",
            "#console-mixins-next",
        ):
            button = app.screen.query_one(selector, Button)
            assert shell.content_region.contains_region(button.region), (
                f"{selector} clipped at {size}: button={button.region!r}, "
                f"shell={shell.content_region!r}"
            )
            assert app.screen.region.contains_region(button.region)

        query = app.screen.query_one("#console-mixins-query", Input)
        query.focus()
        query.value = "Diagram"
        await pilot.press("enter")
        await ready(app)
        assert app.screen.query_one("#console-mixins-query", Input).value == "Diagram"
