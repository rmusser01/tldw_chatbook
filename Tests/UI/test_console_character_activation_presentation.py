"""Installed switcher activation must reveal an exact real Console target."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace

import pytest
import pytest_asyncio
from textual.widgets import Button, Input, Static

from Tests.UI.pump_probe import task_factory
from Tests.UI.test_console_workbench_contract import (
    ConsoleHarness,
    _configure_native_ready_console,
)
from Tests.UI.test_library_inspection_admission import library  # noqa: F401
from tldw_chatbook.Chat.console_conversation_activation import (
    CharacterConversationActivationRequest,
    ConsoleActivationPhase,
    ConsoleActivationResultKind,
)
from tldw_chatbook.Chat.console_switcher_state import SwitcherMode
from tldw_chatbook.Widgets.Console.console_session_switcher_modal import (
    ConsoleSessionSwitcherModal,
)

pytestmark = pytest.mark.bootstrap_profile
_additional_activation_databases = pytest.StashKey[list[object]]()


def register_activation_database(
    request: pytest.FixtureRequest, database: object
) -> None:
    """Register an exact additional test owner after activation runtime disposal.

    Args:
        request: The test node using the activation_library fixture.
        database: Explicitly created disposable database; never inferred from app state.
    """
    request.node.stash[_additional_activation_databases].append(database)


@pytest_asyncio.fixture
async def activation_library(library, request):  # noqa: F811 - imported pytest fixture
    """End this Console fixture's runtime before its borrowed file owner closes."""
    owner, _, _ = library
    databases = []
    request.node.stash[_additional_activation_databases] = databases
    try:
        yield library
    finally:
        runtime = owner.console_runtime
        await asyncio.wait_for(runtime.dispose(), WAIT_SECONDS)
        # The fixture owns this runtime's entire temporary AgentRuns file.
        from Tests.conftest import _close_database_instance

        _close_database_instance(runtime._agent_runs_db)
        for database in databases:
            _close_database_instance(database)


#: Only stops a hang. 3 and 5 s ran out at load 95-155 (TASK-49460).
WAIT_SECONDS = 30.0


async def _until(predicate):
    async with asyncio.timeout(WAIT_SECONDS):
        while not predicate():
            await asyncio.sleep(0.01)


def _seed(owner, db):
    from tldw_chatbook.Character_Chat.local_chat_dictionary_service import (
        LocalChatDictionaryService,
    )

    _configure_native_ready_console(owner)
    owner.chat_dictionary_scope_service.local_service = LocalChatDictionaryService(db)
    card = db.add_character_card({"name": "Activation fixture"})
    record = db.get_conversation_by_id("exact")
    db.update_conversation(
        "exact",
        {
            "character_id": card,
            "assistant_kind": "character",
            "assistant_id": str(card),
            "assistant_authority_id": db.get_local_authority_id(),
        },
        record["version"],
    )
    db.add_message(
        {
            "id": "activation-message",
            "conversation_id": "exact",
            "role": "user",
            "sender": "user",
            "content": "Exact selected content",
        }
    )


async def _open_switcher(chat, host):
    await chat.action_open_console_session_switcher(
        initial_mode=SwitcherMode.CHARACTER_CHATS,
        initial_character_query="Exact",
    )
    await _until(
        lambda: (
            isinstance(host.screen, ConsoleSessionSwitcherModal)
            and not host.screen._query_pending
            and host.screen._entries
        )
    )
    return host.screen


async def _settle_reloads(owner, host, modal, pilot):
    """Wait for the reloads that opening the switcher leaves behind."""
    hydration = owner.console_runtime.ensure_activity_hydration()
    if hydration is not None:
        await hydration
    await pilot.pause()
    modal._poll_active_projection()
    await _until(
        lambda: (
            not modal._query_pending
            and all(
                worker.is_finished
                for worker in host.workers
                if worker.group == "console-session-switcher-reconcile"
            )
        )
    )


@pytest.mark.asyncio
async def test_installed_owner_opens_cold_reuses_warm_and_keeps_composer_focus(
    activation_library,
):
    owner, _, db = activation_library
    _seed(owner, db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        # A non-composer opener reproduces Continue-search focus restoration.
        opener = Button("Continue search", id="activation-opener")
        await chat.mount(opener)
        store = chat._ensure_console_chat_store()
        prior = store.active_session_id
        target_session = None
        for _ in range(2):
            chat.set_focus(opener)
            modal = await _open_switcher(chat, host)
            target = modal._entries[0].target
            await pilot.press("enter")
            await _until(
                lambda modal=modal: (
                    modal._activation_task is not None and modal._activation_task.done()
                )
            )
            assert host.screen is chat, modal._activation_failure_kind
            await pilot.pause()
            assert chat._workspace._character_conversation_target_visible(target)
            assert chat.focused is chat.query_one("#console-native-composer")
            matching = [
                s for s in store.sessions() if s.persisted_conversation_id == "exact"
            ]
            assert len(matching) == 1
            if target_session is not None:
                assert matching[0] is target_session
            target_session = matching[0]
            assert target_session.id != prior


@pytest.mark.asyncio
@pytest.mark.parametrize("supersede", [False, True])
async def test_prepared_character_switcher_yields_to_due_timer_before_dismissal(
    activation_library, monkeypatch, supersede
):
    owner, _, db = activation_library
    _seed(owner, db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        modal = await _open_switcher(chat, host)
        target = modal._entries[0].target
        workspace = chat._workspace
        store = chat._ensure_console_chat_store()
        prior = store.active_session_id
        open_conversation = workspace.open_console_workspace_conversation
        sync_transcript = chat._sync_native_console_transcript
        preparing = None
        observed = []

        async def open_saved(conversation_id, **kwargs):
            nonlocal preparing
            opened = await open_conversation(conversation_id, **kwargs)
            if opened:
                preparing = asyncio.current_task()
            return opened

        def timer_due():
            observed.append(
                host.screen is modal and not modal._activation_completion_consumed
            )
            if supersede:
                selected = store.active_session_id
                store.switch_session(prior)
                store.switch_session(selected)

        async def publish_transcript(*, force=False):
            # Dev's Library-outcome repaint passes force=True through this seam.
            nonlocal preparing
            projected = await sync_transcript(force=force)
            if preparing is asyncio.current_task():
                preparing = None
                loop = asyncio.get_running_loop()
                loop.call_at(loop.time(), timer_due)
            return projected

        monkeypatch.setattr(
            workspace, "open_console_workspace_conversation", open_saved
        )
        monkeypatch.setattr(chat, "_sync_native_console_transcript", publish_transcript)
        await pilot.press("enter")
        await _until(
            lambda: modal._activation_task is not None and modal._activation_task.done()
        )
        assert observed == [True]
        if supersede:
            assert host.screen is modal
            assert not modal._activation_completion_consumed
            assert store.active_session_id == prior
            assert not any(
                s.persisted_conversation_id == "exact" for s in store.sessions()
            )
        else:
            assert host.screen is chat
            assert modal._activation_completion_consumed
            assert workspace._character_conversation_target_visible(target)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["settings", "target", "payload", "none"])
async def test_token_preparation_is_off_loop_before_activation_and_fences_settings(
    activation_library,
    monkeypatch,
    change,
):
    owner, _, db = activation_library
    _seed(owner, db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)):
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        store = chat._ensure_console_chat_store()
        prior = store.active_session_id
        # Seed a real inactive runtime through the canonical hydrator, then
        # exercise the existing warm-session open path with a held estimator.
        from tldw_chatbook.Chat import console_session_settings
        from tldw_chatbook.Chat.console_conversation_hydration import (
            hydrate_console_session,
            load_console_conversation_tree,
        )

        tree = await load_console_conversation_tree(owner, "exact")
        hydration = chat._workspace._console_session_settings_for_resume(
            tree["conversation"]
        )
        session = await hydrate_console_session(
            app=owner,
            store=store,
            conversation_id="exact",
            tree=tree,
            settings=hydration.settings,
            generation_durable_snapshot=hydration.durable_snapshot,
            generation_metadata_status=hydration.metadata_status,
            activate=False,
        )
        entered, release = threading.Event(), threading.Event()
        released = []  # A raise in held() would look like the refused open.
        main_thread = threading.get_ident()
        estimate = console_session_settings._estimate_tokens_locally

        def held(messages, model, provider):
            assert threading.get_ident() != main_thread
            entered.set()
            released.append(release.wait(WAIT_SECONDS))
            return estimate(messages, model, provider)

        monkeypatch.setattr(console_session_settings, "_estimate_tokens_locally", held)
        task = asyncio.create_task(
            chat._workspace.open_console_workspace_conversation("exact")
        )
        try:
            await _until(lambda: entered.is_set() or task.done())
            assert entered.is_set(), "open never prepared the tokenizer off-loop"
            assert store.active_session_id == prior
            await asyncio.sleep(0.02)  # loop remains actionable while worker held
            if change == "settings":
                store.replace_session_settings(
                    session.id,
                    replace(store.session_settings(session.id), model="new-model"),
                )
            elif change == "target":
                session.persisted_conversation_id = "changed"
            elif change == "payload":
                store._bump_payload_revision(session.id)
        finally:
            release.set()
            await asyncio.wait_for(task, WAIT_SECONDS)
        assert released and all(released), "the held estimator was not released"
        if change == "none":
            assert store.active_session_id == session.id
            assert task.result() is True
        else:
            assert store.active_session_id == prior
            assert task.result() is None  # incumbent warm-open transient-failure result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    [
        "cancel",
        "open-failure",
        "transcript",
        "overlay",
        "away-back",
        "generation",
    ],
)
async def test_installed_activation_rejects_stale_or_failed_owner_and_preserves_visit(
    activation_library,
    monkeypatch,
    fault,
):
    from textual.screen import Screen

    from tldw_chatbook.Chat.console_conversation_activation import (
        ConsoleActivationCommit,
    )

    owner, _, db = activation_library
    _seed(owner, db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        modal = await _open_switcher(chat, host)
        workspace = chat._workspace
        store = chat._ensure_console_chat_store()
        prior = store.active_session_id
        entered, release = asyncio.Event(), asyncio.Event()
        name = (
            "_revalidate_character_conversation_target"
            if fault == "cancel"
            else "_open_character_conversation_activation"
        )
        original = getattr(workspace, name)

        faulted = []  # The coordinator turns a raise in held() into FAILED.

        async def held(request):
            result = await original(request)
            entered.set()
            await asyncio.wait_for(release.wait(), WAIT_SECONDS)
            if fault == "transcript":
                # After held()'s last await: nothing (e.g. a re-projection of
                # the retained viewport, ADR-365) can repair the visible
                # transcript before the coordinator's synchronous proof.
                from tldw_chatbook.Widgets.Console.console_background_effect import (
                    active_console_transcript,
                )

                faulted.append(active_console_transcript(chat))
                faulted[-1]._session_identity = "wrong"
            if fault == "open-failure":
                return ConsoleActivationCommit(False, result.owned_runtime_token)
            return result

        monkeypatch.setattr(workspace, name, held)
        await pilot.press("enter")
        try:
            await asyncio.wait_for(entered.wait(), WAIT_SECONDS)
            if fault == "cancel":
                await pilot.press("escape")
            elif fault == "transcript":
                pass  # Applied in held() above, after its last await.
            elif fault in {"overlay", "away-back"}:
                await host.push_screen(Screen())
                if fault == "away-back":
                    await host.pop_screen()
            elif fault == "generation":
                modal._request_generation += 1
        finally:
            release.set()
            await asyncio.wait_for(modal._activation_task, WAIT_SECONDS)
        if fault == "transcript":
            assert len(faulted) == 1 and faulted[0] is not None
        assert store.active_session_id == prior
        assert not [
            s for s in store.sessions() if s.persisted_conversation_id == "exact"
        ]
        assert modal.is_mounted
        assert modal.query_one("#console-switcher-query", Input).value == "Exact"
        assert modal._entries[modal._candidate_index].target.conversation_id == "exact"
        assert not modal._activation_completion_consumed
        if fault != "overlay":
            assert host.screen is modal


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cause", "size"),
    [
        ("owned-quit", (120, 50)),
        ("owned-quit", (52, 20)),
        ("owned-enter", (120, 50)),
        ("owned-click", (120, 50)),
        ("foreign-question", (120, 50)),
        ("open-failure", (120, 50)),
        ("stale-owner", (120, 50)),
    ],
)
async def test_character_open_under_quit_question_explains_only_owned_interruption(
    activation_library, monkeypatch, tmp_path, cause, size
):
    """An intentional quit fence is recoverable, not an unexplained open failure."""
    from tldw_chatbook.Chat.console_conversation_activation import (
        ConsoleActivationCommit,
    )
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

    owner, _, db = activation_library
    _seed(owner, db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=size) as pilot:
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        modal = await _open_switcher(chat, host)
        store = chat._ensure_console_chat_store()
        prior = store.active_session_id
        selected = modal._entries[modal._candidate_index].target
        entered, release = asyncio.Event(), asyncio.Event()
        original = chat._workspace._open_character_conversation_activation

        async def held(request):
            opened = await original(request)
            entered.set()
            await asyncio.wait_for(release.wait(), WAIT_SECONDS)
            if cause == "open-failure":
                return ConsoleActivationCommit(False, opened.owned_runtime_token)
            return opened

        monkeypatch.setattr(
            chat._workspace, "_open_character_conversation_activation", held
        )
        await pilot.press("enter")
        quit_worker = None
        try:
            await asyncio.wait_for(entered.wait(), WAIT_SECONDS)
            await _until(
                lambda: modal._activation_phase is ConsoleActivationPhase.COMMITTING
            )
            if cause == "foreign-question":
                # Identical words are not evidence that this switcher owns the question.
                question = ConfirmationDialog(
                    title="Quit while still working?", cancel_label="Wait"
                )
                await host.push_screen(question)
            else:
                assert await modal.confirm_quit() is False
                quit_worker = host.run_worker(modal.confirm_quit(), exit_on_error=False)
                await _until(lambda: isinstance(host.screen, ConfirmationDialog))
                question = host.screen
            if cause == "stale-owner":
                modal._request_generation += 1
        finally:
            release.set()
            await asyncio.wait_for(modal._activation_task, WAIT_SECONDS)
        assert host.screen is question
        assert modal in host.screen_stack
        assert store.active_session_id == prior
        assert not [
            s for s in store.sessions() if s.persisted_conversation_id == "exact"
        ]
        expected = (
            "Open interrupted by quit confirmation"
            if cause.startswith("owned-")
            else "Could not open chat"
        )
        assert (
            str(modal.query_one("#console-switcher-status", Static).renderable)
            == expected
        )

        await pilot.press("escape")  # Wait, through the question's own safe action.
        if quit_worker is not None:
            assert await quit_worker.wait() is False
        await _until(lambda: host.screen is modal)
        await pilot.pause()
        assert modal.query_one("#console-switcher-query", Input).value == "Exact"
        assert modal._entries[modal._candidate_index].target == selected
        if cause.startswith("owned-"):
            modal._poll_active_projection()
            selected_button = modal._button_for_key(modal._candidate_key())
            assert "RESUME CHAT" in str(selected_button.label)
            recovery = modal.query_one("#console-switcher-recovery", Button)
            assert recovery.display and not recovery.disabled
            assert str(recovery.label) == "Retry"
            assert (
                expected
                in modal.query_one(
                    "#console-switcher-selected-detail", Static
                ).renderable.plain
            )
            host.save_screenshot(path=str(tmp_path), filename="quit-interruption.svg")
            # Retry is explicit and starts a fresh exact attempt; no automatic replay.
            monkeypatch.setattr(
                chat._workspace, "_open_character_conversation_activation", original
            )
            previous_attempt = modal._activation_task
            if cause == "owned-enter":
                modal.query_one("#console-switcher-query", Input).focus()
                await pilot.press("enter")
            elif cause == "owned-click":
                await pilot.click(selected_button)
            else:
                await pilot.click("#console-switcher-recovery")
            await _until(lambda: modal._activation_task is not previous_attempt)
            await asyncio.wait_for(modal._activation_task, WAIT_SECONDS)
            assert host.screen is chat, (
                modal._activation_failure_kind,
                str(modal.query_one("#console-switcher-status", Static).renderable),
            )
            assert chat._workspace._character_conversation_target_visible(selected)
            assert (
                len(
                    [
                        s
                        for s in store.sessions()
                        if s.persisted_conversation_id == "exact"
                    ]
                )
                == 1
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("gesture", ["retry", "enter"])
@pytest.mark.parametrize("cause", ["failed-open", "other-chat-write"])
async def test_retry_after_failed_open_uses_the_current_search_revision(
    activation_library, monkeypatch, cause, gesture
):
    """TASK-50213: any write, even the failed open's own, moved the revision."""
    from tldw_chatbook.Chat.console_conversation_activation import (
        ConsoleActivationCommit,
    )

    # Its 0.2 s poll may reload the list first, and then the open succeeds.
    monkeypatch.setattr(
        "tldw_chatbook.Widgets.Console.console_session_switcher_modal"
        ".ACTIVE_PROJECTION_POLL_SECONDS",
        3600,
    )
    owner, _, db = activation_library
    _seed(owner, db)

    def revision():
        return (
            db.get_connection()
            .execute("SELECT data_revision FROM character_conversation_search_revision")
            .fetchone()[0]
        )

    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        modal = await _open_switcher(chat, host)
        # One that lands after the write below would already show the new revision.
        await _settle_reloads(owner, host, modal, pilot)
        selected = modal._entries[modal._candidate_index].target
        loaded = modal._character_data_revision
        assert loaded == revision()
        original = chat._workspace._open_character_conversation_activation

        attempts = 0

        async def fail_first_open(request):
            # The coordinator keeps this opener, so it must recover by itself.
            nonlocal attempts
            attempts += 1
            opened = await original(request)
            if attempts == 1:
                return ConsoleActivationCommit(False, opened.owned_runtime_token)
            return opened

        if cause == "failed-open":
            monkeypatch.setattr(
                chat._workspace,
                "_open_character_conversation_activation",
                fail_first_open,
            )
        else:
            db.add_conversation({"id": "other", "title": "Unrelated"})
        await pilot.press("enter")
        await _until(lambda: modal._activation_task is not None)
        await asyncio.wait_for(modal._activation_task, 15)
        assert modal._activation_failure_kind is ConsoleActivationResultKind.FAILED
        assert revision() > loaded

        # The rolled-back session changed the live projection: Retry outlives it.
        modal._poll_active_projection()
        await pilot.pause()
        assert modal.query_one("#console-switcher-recovery", Button).display
        assert modal._character_data_revision == loaded

        failed_attempt = modal._activation_task
        if gesture == "retry":
            await pilot.click("#console-switcher-recovery")
        else:
            modal.query_one("#console-switcher-query", Input).focus()
            await pilot.press("enter")
        await _until(lambda: modal._activation_task is not failed_attempt)
        await asyncio.wait_for(modal._activation_task, 15)

        assert host.screen is chat, str(
            modal.query_one("#console-switcher-status", Static).renderable
        )
        assert chat._workspace._character_conversation_target_visible(selected)


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [True, False])
@pytest.mark.parametrize(
    "change",
    [
        None,
        "deleted",
        "deleted-enter",
        "reload-error",
        "query",
        "mode",
        "overlay",
        "close",
        "open-agents",
    ],
)
async def test_failed_retry_refreshes_only_the_same_live_target(change, interrupted):
    """A refreshed neighbor or a changed visit cannot inherit the Retry action."""
    from textual.screen import Screen

    from Tests.UI.test_console_character_switcher import (
        _character_row,
        _CharacterSwitcherApp,
    )
    from tldw_chatbook.Character_Chat.character_conversation_navigation import (
        CharacterConversationPage,
    )
    from tldw_chatbook.Chat.console_conversation_activation import (
        ConsoleConversationActivationResult,
    )

    exact = _character_row("exact", "Exact", "2026-09-01T12:00:00Z")
    neighbor = _character_row("neighbor", "Exact neighbor", "2026-09-01T12:00:00Z")
    entered, release = asyncio.Event(), asyncio.Event()
    calls = 0
    opened = []

    async def load(**_kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            entered.set()
            await asyncio.wait_for(release.wait(), WAIT_SECONDS)
            if change == "reload-error":
                raise RuntimeError("reload failed")
        rows = (
            (neighbor,)
            if calls > 1 and change in ("deleted", "deleted-enter")
            else (exact, neighbor)
        )
        return CharacterConversationPage(rows, len(rows), None, calls)

    async def activate(request, _cancellation):
        opened.append(request)
        return ConsoleConversationActivationResult(
            ConsoleActivationResultKind.FAILED, request.target, False
        )

    host = _CharacterSwitcherApp(
        character_loader=load,
        character_activate=activate,
        initial_mode=SwitcherMode.CHARACTER_CHATS,
        initial_character_query="Exact",
    )
    async with host.run_test() as pilot:
        modal = host.screen
        await _until(lambda: modal._entries and not modal._query_pending)
        modal._committed_character_result = modal._entries[0]
        modal._activation_interrupted_by_quit = interrupted
        modal._show_activation_failure(ConsoleActivationResultKind.FAILED)
        submitted = None
        if change == "deleted-enter":
            modal.query_one("#console-switcher-query", Input).focus()
            await pilot.pause()
        retry = asyncio.create_task(
            modal._recover_character_activation(
                Button.Pressed(modal.query_one("#console-switcher-recovery", Button))
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), WAIT_SECONDS)
            refresh_attempt = modal._activation_task
            if change == "deleted-enter":
                submitted = asyncio.create_task(pilot.press("enter"))
                await _until(lambda: submitted.done() or calls > 2)
            if change == "query":
                modal.query_one("#console-switcher-query", Input).value = "Other"
            elif change == "mode":
                modal._mode = SwitcherMode.ACTIVE
            elif change == "overlay":
                await host.push_screen(Screen())
            elif change == "close":
                modal.dismiss_safe_once(None)
            elif change == "open-agents":
                # The live list moved on; no poll has seen it yet.
                now = (modal._profile_authority, modal._authority_token, 1)
                modal._authority_snapshot = lambda: now
                modal._active_projection_loader = lambda: ((), *now, "ready")
            release.set()
            await asyncio.wait_for(retry, WAIT_SECONDS)
            await asyncio.wait_for(refresh_attempt, WAIT_SECONDS)
            if submitted is not None:
                await asyncio.wait_for(submitted, WAIT_SECONDS)
            await pilot.pause()
            if change in (None, "open-agents"):
                # With "open-agents" the poll's reload takes the retry over.
                await _until(lambda: opened)
                await asyncio.wait_for(modal._activation_task, WAIT_SECONDS)
                assert len(opened) == 1
                assert opened[0].target == exact.target
                assert opened[0].data_revision == calls == (2 if change is None else 3)
            else:
                assert not opened
            # Only a toast or the divider is on screen; the status line is hidden.
            gone = [
                n for n in host._notifications if "no longer available" in n.message
            ]
            assert len(gone) == (change in ("deleted", "deleted-enter"))
            if change == "reload-error":
                assert "Keyword search unavailable" in str(
                    modal.query_one("#console-switcher-empty", Static).renderable
                )
        finally:
            release.set()
            await asyncio.gather(retry, return_exceptions=True)
            if submitted is not None:
                await asyncio.gather(submitted, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_second_failure_keeps_the_highlight_on_the_retried_chat():
    """A reload highlights row 0; Enter must still mean the chat that failed."""
    from Tests.UI.test_console_character_switcher import (
        _character_row,
        _CharacterSwitcherApp,
    )
    from tldw_chatbook.Character_Chat.character_conversation_navigation import (
        CharacterConversationPage,
    )
    from tldw_chatbook.Chat.console_conversation_activation import (
        ConsoleConversationActivationResult,
    )

    first = _character_row("first", "Exact first", "2026-09-01T12:00:00Z")
    second = _character_row("second", "Exact second", "2026-09-01T12:00:00Z")
    loads = 0
    opened = []

    async def load(**_kwargs):
        nonlocal loads
        loads += 1
        return CharacterConversationPage((first, second), 2, None, loads)

    async def activate(request, _cancellation):
        opened.append(request)
        return ConsoleConversationActivationResult(
            ConsoleActivationResultKind.FAILED, request.target, False
        )

    host = _CharacterSwitcherApp(
        character_loader=load,
        character_activate=activate,
        initial_mode=SwitcherMode.CHARACTER_CHATS,
        initial_character_query="Exact",
    )
    async with host.run_test() as pilot:
        modal = host.screen
        await _until(lambda: modal._entries and not modal._query_pending)
        assert modal._entries[1].target == second.target
        modal._result_buttons()[1].focus()
        await pilot.pause()
        for attempt in range(1, 4):
            if attempt == 2:
                await pilot.click("#console-switcher-recovery")
            else:
                await pilot.press("enter")
            await _until(
                lambda attempt=attempt: (
                    len(opened) == attempt
                    and modal._activation_phase
                    is ConsoleActivationPhase.FAILURE_VISIBLE
                )
            )
            await pilot.pause()
            assert opened[-1].target == second.target
            assert opened[-1].data_revision == attempt
            assert modal._entries[modal._candidate_index].target == second.target
            assert modal.query_one("#console-switcher-recovery", Button).display


@pytest.mark.asyncio
async def test_ordinary_caller_cannot_claim_underlay_and_source_consumes_once(
    activation_library,
    monkeypatch,
):
    from tldw_chatbook.Chat.console_conversation_activation import (
        CharacterConversationActivationRequest,
    )

    owner, _, db = activation_library
    _seed(owner, db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        modal = await _open_switcher(chat, host)
        target = modal._entries[0].target
        request = CharacterConversationActivationRequest(
            target,
            db.get_local_authority_id(),
            modal._character_data_revision,
        )
        result = await chat._workspace.activate_character_conversation(request)
        assert result.kind is ConsoleActivationResultKind.FAILED
        assert host.screen is modal
        completion = modal.complete_character_activation
        consumes = []

        def observed(request, result, **kwargs):
            consumes.append(completion(request, result, **kwargs))
            consumes.append(completion(request, result, **kwargs))
            return consumes[0]

        monkeypatch.setattr(modal, "complete_character_activation", observed)
        # The refused open can reload the list and change the database. Wait for
        # those reloads, because an Enter whose own refresh is overtaken is
        # dropped (TASK-50118). Then refresh: a stale revision is refused.
        await _settle_reloads(owner, host, modal, pilot)
        assert await modal._refresh_results("Exact")
        await pilot.press("enter")
        await _until(
            lambda: modal._activation_task is not None and modal._activation_task.done()
        )
        assert host.screen is chat
        assert consumes == [True, False]
        assert not completion(request, result, console=chat)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_queued_switcher_acknowledges_only_its_own_commit(
    activation_library, monkeypatch, cancel
):
    owner, _, db = activation_library
    _seed(owner, db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        # Complete genuine first-use hydration before capturing both equal
        # requests: it persists settings and legitimately advances DB revision.
        await chat._workspace.open_console_workspace_conversation("exact")
        modal = await _open_switcher(chat, host)
        workspace = chat._workspace
        request = CharacterConversationActivationRequest(
            modal._entries[0].target,
            db.get_local_authority_id(),
            modal._character_data_revision,
        )
        a_open, b_validate, b_open = (asyncio.Event() for _ in range(3))
        release_a, release_validate, release_b = (asyncio.Event() for _ in range(3))
        actual_open = workspace._open_character_conversation_activation
        actual_validate = workspace._revalidate_character_conversation_target
        opens = []

        async def validate(candidate):
            result = await actual_validate(candidate)
            if candidate is not request:
                b_validate.set()
                await asyncio.wait_for(release_validate.wait(), WAIT_SECONDS)
            return result

        async def open_target(candidate):
            opens.append(candidate)
            if candidate is request:
                result = await actual_open(candidate)
                a_open.set()
                await asyncio.wait_for(release_a.wait(), WAIT_SECONDS)
                return result
            b_open.set()
            await asyncio.wait_for(release_b.wait(), WAIT_SECONDS)
            return await actual_open(candidate)

        monkeypatch.setattr(
            workspace, "_revalidate_character_conversation_target", validate
        )
        monkeypatch.setattr(
            workspace, "_open_character_conversation_activation", open_target
        )
        ordinary = asyncio.create_task(
            workspace.activate_character_conversation(request)
        )
        try:
            await asyncio.wait_for(a_open.wait(), WAIT_SECONDS)
            await pilot.press("enter")
            await pilot.pause()
            assert modal._activation_request == request
            assert modal._activation_phase is ConsoleActivationPhase.OPENING_CANCELLABLE
            assert len(opens) == 1
            if cancel:
                await pilot.press("escape")
                assert modal._activation_cancellation.is_set()
            release_a.set()
            await asyncio.wait_for(b_validate.wait(), WAIT_SECONDS)
            assert modal._activation_phase is ConsoleActivationPhase.OPENING_CANCELLABLE
            release_validate.set()
            if not cancel:
                await asyncio.wait_for(b_open.wait(), WAIT_SECONDS)
                await _until(
                    lambda: modal._activation_phase is ConsoleActivationPhase.COMMITTING
                )
                await pilot.press("escape")
                assert not modal._activation_cancellation.is_set()
        finally:
            release_a.set()
            release_validate.set()
            release_b.set()
            await asyncio.wait_for(ordinary, WAIT_SECONDS)
            if modal._activation_task is not None:
                await asyncio.wait_for(modal._activation_task, WAIT_SECONDS)
        assert ordinary.result().kind is ConsoleActivationResultKind.FAILED
        if cancel:
            assert len(opens) == 1
            assert host.screen is modal
            assert not modal._activation_completion_consumed
        else:
            assert len(opens) == 2
            assert host.screen is chat
            assert workspace._character_conversation_target_visible(request)


@pytest.mark.asyncio
async def test_successful_joined_character_adopts_before_original_creator_rollback(
    activation_library, monkeypatch
):
    import tldw_chatbook.UI.Console_Modules.conversation_token_preparation as tokens
    from tldw_chatbook.Character_Chat.character_conversation_navigation import (
        LocalCharacterConversationTarget,
        ResolvedLocalCharacterKey,
    )

    owner, _, db = activation_library
    _seed(owner, db)
    host = ConsoleHarness(owner)
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []
    original = tokens.prepare_conversation_tokens

    async def hold_creator(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            entered.set()
            await release.wait()
        return await original(*args, **kwargs)

    monkeypatch.setattr(tokens, "prepare_conversation_tokens", hold_creator)
    async with host.run_test(size=(120, 50)):
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        store = chat._ensure_console_chat_store()
        current = [True]
        creator = asyncio.create_task(
            chat._workspace._resume_console_workspace_conversation(
                "exact", resume_if=lambda: current[0]
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), WAIT_SECONDS)
            row = db.get_conversation_by_id("exact")
            target = LocalCharacterConversationTarget(
                ResolvedLocalCharacterKey(
                    db.get_local_authority_id(), int(row["character_id"])
                ),
                "exact",
            )
            request = CharacterConversationActivationRequest(
                target,
                db.get_local_authority_id(),
                db.get_character_conversation_search_revision(),
            )
            exact = next(
                s for s in store.sessions() if s.persisted_conversation_id == "exact"
            )
            result = await chat._workspace.activate_character_conversation_after_commit(
                request
            )
            assert result.kind is ConsoleActivationResultKind.OPENED
            assert chat._workspace._character_conversation_target_visible(request)
            assert store._sessions[exact.id] is exact
            current[0] = False
            release.set()
            assert await creator is None
            assert store._sessions.get(exact.id) is exact
            assert store.active_session_id == exact.id
            assert any(
                m.content == "Exact selected content"
                for m in store.messages_for_session(exact.id)
            )
            assert chat._workspace._character_conversation_target_visible(request)
        finally:
            release.set()
            await asyncio.gather(creator, return_exceptions=True)


def _exact_request(db):
    from tldw_chatbook.Character_Chat.character_conversation_navigation import (
        LocalCharacterConversationTarget,
        ResolvedLocalCharacterKey,
    )

    authority = db.get_local_authority_id()
    row = db.get_conversation_by_id("exact")
    return CharacterConversationActivationRequest(
        LocalCharacterConversationTarget(
            ResolvedLocalCharacterKey(authority, int(row["character_id"])), "exact"
        ),
        authority,
        db.get_character_conversation_search_revision(),
    )


@pytest_asyncio.fixture
async def eager_tasks():
    """Start tasks at once, as the real app does and ``run_test`` does not."""
    with task_factory("eager"):
        yield


def _hold_activation(monkeypatch, workspace, phase):
    """Pause the next character activation at one point; return its two events."""
    import tldw_chatbook.UI.Console_Modules.conversation_token_preparation as tokens

    entered, release = asyncio.Event(), asyncio.Event()
    chat = workspace._screen
    opened = []

    async def hold():
        if not entered.is_set():
            entered.set()
            await asyncio.wait_for(release.wait(), WAIT_SECONDS)

    def held(owner, name, *, before=False, ready=lambda: True):
        actual = getattr(owner, name)

        async def call(*args, **kwargs):
            if before and ready():
                await hold()
            result = await actual(*args, **kwargs)
            if name == "open_console_workspace_conversation":
                opened.append(asyncio.current_task())
            if not before and ready():
                await hold()
            return result

        monkeypatch.setattr(owner, name, call)

    held_open = "open_console_workspace_conversation"
    if phase == "loading":
        held(tokens, "prepare_conversation_tokens", before=True)
    elif phase == "opened":
        held(workspace, held_open)
    elif phase == "repainting":
        held(workspace, held_open, ready=lambda: False)
        held(
            chat,
            "_sync_native_console_transcript",
            ready=lambda: asyncio.current_task() in opened,
        )
    else:
        held(workspace, held_open, ready=lambda: False)
        held(
            workspace,
            "_revalidate_character_conversation_target",
            before=True,
            ready=lambda: bool(opened),
        )
    return entered, release


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry", "phase"),
    [
        (entry, phase)
        for entry in ("roleplay", "console")
        for phase in ("loading", "opened", "repainting", "rechecking", "recheck_fails")
        # Opening from the Console itself has no recheck after the open.
        if entry == "roleplay" or not phase.startswith("recheck")
    ],
)
@pytest.mark.usefixtures("eager_tasks")
async def test_switching_chats_during_a_character_activation_keeps_the_users_chat(
    activation_library, monkeypatch, entry, phase
):
    """TASK-51217: the user's own tab press outranks an activation in progress."""
    owner, _, db = activation_library
    _seed(owner, db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        workspace, store = chat._workspace, chat._ensure_console_chat_store()
        registry = owner.workspace_registry_service
        registry.create_workspace(workspace_id="ws-elsewhere", name="Elsewhere")
        prior = store.active_session_id
        elsewhere = store.create_session(
            title="Elsewhere", workspace_id="ws-elsewhere", activate=False
        )
        await chat._sync_native_console_chat_ui()
        tab = f"#console-session-tab-{elsewhere.id}"
        await _until(lambda: chat.query(tab))
        notices = []
        monkeypatch.setattr(owner, "notify", lambda *a, **k: notices.append(a))
        entered, release = _hold_activation(monkeypatch, workspace, phase)
        if phase == "recheck_fails":
            recheck = workspace._revalidate_character_conversation_target

            async def fail_recheck(target):
                await recheck(target)
                if entered.is_set():
                    return ConsoleActivationResultKind.NOT_FOUND

            monkeypatch.setattr(
                workspace, "_revalidate_character_conversation_target", fail_recheck
            )
        promoted = []

        async def promote():
            promoted.append(store.active_session_id)

        request = _exact_request(db)
        activation = asyncio.create_task(
            workspace.activate_character_conversation_after_commit(
                request, finalize_visible=promote
            )
            if entry == "roleplay"
            else workspace.open_character_navigation_target(request)
        )
        try:
            await asyncio.wait_for(entered.wait(), WAIT_SECONDS)
            chat.query_one(tab, Button).press()
            await _until(lambda: store.active_session_id == elsewhere.id)
            # The strip shows the character chat too, even before it has loaded.
            (opening,) = [
                s for s in store.sessions() if s.persisted_conversation_id == "exact"
            ]
            await _until(lambda: chat.query(f"#console-session-tab-{opening.id}"))
        finally:
            release.set()
        result = await asyncio.wait_for(activation, WAIT_SECONDS)
        await pilot.pause()

        assert store.active_session_id == elsewhere.id
        assert chat._session._console_visible_draft_session_id == elsewhere.id
        assert registry.get_active_workspace().workspace_id == "ws-elsewhere"
        assert len(notices) == (phase == "recheck_fails")
        if entry == "roleplay":
            assert result.kind is ConsoleActivationResultKind.SUPERSEDED
            # The Console the user is working in replaces Roleplay, once.
            assert promoted == [elsewhere.id]
        else:
            assert result is True
        exact = [s for s in store.sessions() if s.persisted_conversation_id == "exact"]
        assert exact == ([] if phase in ("loading", "recheck_fails") else [opening])
        if not exact:
            # Its tab goes too, and a late press on it does not end the screen.
            await _until(lambda: not chat.query(f"#console-session-tab-{opening.id}"))
            await chat._session._handle_console_session_tab_press(
                Button.Pressed(Button(id=f"console-session-tab-{opening.id}"))
            )
            assert store.active_session_id == elsewhere.id
        assert prior in {session.id for session in store.sessions()}
        # Nothing provisional is left behind: the same chat still opens.
        assert await workspace.open_console_workspace_conversation("exact")
        # The opener itself does not wait for the composer's focus.
        await _until(lambda: workspace._character_conversation_target_ready(request))


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["roleplay", "console", "saved_chat"])
@pytest.mark.usefixtures("eager_tasks")
async def test_a_load_that_fails_after_the_user_moved_leaves_them_there(
    activation_library, monkeypatch, entry
):
    """The real opener undoes only its own switch, and it had not switched yet."""
    from tldw_chatbook.UI.Console_Modules import workspace as workspace_module

    owner, _, db = activation_library
    _seed(owner, db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)):
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        workspace, store = chat._workspace, chat._ensure_console_chat_store()
        elsewhere = store.create_session(title="Elsewhere", activate=False)
        await chat._sync_native_console_chat_ui()
        tab = f"#console-session-tab-{elsewhere.id}"
        await _until(lambda: chat.query(tab))
        entered, release = asyncio.Event(), asyncio.Event()

        async def fail_load(*_args):
            entered.set()
            await asyncio.wait_for(release.wait(), WAIT_SECONDS)
            raise workspace_module.ConversationLoadFailed("synthetic")

        monkeypatch.setattr(
            workspace_module, "load_console_conversation_tree", fail_load
        )
        notices, promoted = [], []
        monkeypatch.setattr(owner, "notify", lambda *a, **k: notices.append(a[0]))

        async def promote():
            promoted.append(True)

        request = _exact_request(db)
        activation = asyncio.create_task(
            {
                "roleplay": lambda: (
                    workspace.activate_character_conversation_after_commit(
                        request, finalize_visible=promote
                    )
                ),
                "console": lambda: workspace.open_character_navigation_target(request),
                "saved_chat": lambda: workspace.open_console_workspace_conversation(
                    "exact"
                ),
            }[entry]()
        )
        try:
            await asyncio.wait_for(entered.wait(), WAIT_SECONDS)
            chat.query_one(tab, Button).press()
            await _until(lambda: store.active_session_id == elsewhere.id)
        finally:
            release.set()
        await asyncio.wait_for(activation, WAIT_SECONDS)

        assert store.active_session_id == elsewhere.id
        assert chat._session._console_visible_draft_session_id == elsewhere.id
        # The failure is still reported, once, by the opener.
        assert notices == [
            workspace_module.CONSOLE_SAVED_CONVERSATION_RESUME_FAILURE_COPY
        ]
        assert promoted == ([True] if entry == "roleplay" else [])


@pytest.mark.asyncio
@pytest.mark.usefixtures("eager_tasks")
async def test_closing_the_starting_tab_during_a_load_still_opens_the_chat(
    activation_library, monkeypatch
):
    """The neighbour a closed tab uncovers is not a chat the user went to."""
    owner, _, db = activation_library
    _seed(owner, db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)):
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        workspace, store = chat._workspace, chat._ensure_console_chat_store()
        prior = store.active_session_id
        neighbour = store.create_session(title="Neighbour", activate=False)
        entered, release = _hold_activation(monkeypatch, workspace, "loading")
        request = _exact_request(db)
        activation = asyncio.create_task(
            workspace.activate_character_conversation_after_commit(request)
        )
        try:
            await asyncio.wait_for(entered.wait(), WAIT_SECONDS)
            store.close_session(prior)
            assert store.active_session_id == neighbour.id
        finally:
            release.set()
        result = await asyncio.wait_for(activation, WAIT_SECONDS)

        assert result.kind is ConsoleActivationResultKind.OPENED
        assert workspace._character_conversation_target_visible(request)


@pytest.mark.asyncio
@pytest.mark.usefixtures("eager_tasks")
async def test_a_failed_open_from_the_console_says_so_and_goes_back(
    activation_library, monkeypatch
):
    """The user did not move, so the open really failed: they are told."""
    owner, _, db = activation_library
    _seed(owner, db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)):
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        workspace, store = chat._workspace, chat._ensure_console_chat_store()
        prior = store.active_session_id
        chats = {s.id for s in store.sessions()}
        open_target = workspace._open_character_conversation_activation

        async def open_then_settle(target):
            opened = await open_target(target)
            # A running sync pass only takes note of a repaint. With none running
            # the repaint starts at once, before the way back (eager tasks).
            await _until(lambda: not chat._console_sync_in_progress)
            return opened

        monkeypatch.setattr(
            workspace, "_open_character_conversation_activation", open_then_settle
        )
        monkeypatch.setattr(
            workspace, "_character_conversation_target_visible", lambda _request: False
        )
        notices = []
        monkeypatch.setattr(owner, "notify", lambda *a, **k: notices.append(a[0]))

        assert not await workspace.open_character_navigation_target(_exact_request(db))

        assert notices == ["The conversation could not be opened."]
        assert store.active_session_id == prior
        assert {s.id for s in store.sessions()} == chats
