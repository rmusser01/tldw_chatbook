"""Native-report regressions: exact History reuse and visible mode ownership."""

from __future__ import annotations

import asyncio

import pytest
from textual.widgets import Button, Input

from Tests.UI.app_factory import swap_app_aliases
from Tests.UI.test_console_character_activation_presentation import (
    WAIT_SECONDS,
    _seed,
    _until,
    activation_library,  # noqa: F401
)
from Tests.UI.test_console_character_switcher_geometry import _GeometryApp
from Tests.UI.test_console_mcp_approval import _wait_for_production_console_ready
from Tests.UI.test_console_scope_row import (
    _AlwaysExistsMediaDB,
    _open_inspector_and_get_row,
)
from Tests.UI.test_console_workbench_contract import ConsoleHarness
from Tests.UI.test_library_inspection_admission import library  # noqa: F401
from tldw_chatbook.Character_Chat.character_conversation_navigation import (
    LocalCharacterConversationTarget,
    ResolvedLocalCharacterKey,
)
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.console_chat_models import message_dom_token
from tldw_chatbook.Chat.console_conversation_activation import (
    ConsoleActivationResultKind,
)
from tldw_chatbook.Chat.console_switcher_state import SwitcherMode
from tldw_chatbook.Chat.rag_scope import RagScope, ScopeItem
from tldw_chatbook.Widgets.Console.console_background_effect import (
    active_console_transcript,
)
from tldw_chatbook.Widgets.Console.console_session_switcher_modal import (
    ConsoleSessionSwitcherModal,
    ConsoleSwitcherChoice,
)
from tldw_chatbook.Widgets.Console.console_status_chips import ConsoleStatusChips

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.asyncio
async def test_character_activation_publishes_target_during_coalesced_console_sync(
    activation_library,  # noqa: F811
    monkeypatch,
):
    """An occupied whole-Console refresh cannot falsely fail an exact warm open.

    Args:
        activation_library: Isolated installed app, profile, and local SQLite owners.
        monkeypatch: Test-scoped patch holding the broad sync before publication.
    """
    owner, _, db = activation_library
    _seed(owner, db)
    owner.local_chat_conversation_service = ChatConversationService(db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = await _wait_for_production_console_ready(host, pilot)
        store = chat._ensure_console_chat_store()
        prior = store.active_session_id
        assert await chat._workspace._resume_console_workspace_conversation("exact")
        warm_id = store.active_session_id
        await chat._session._activate_native_console_session(prior)
        await _wait_for_production_console_ready(host, pilot)
        assert active_console_transcript(chat)._session_identity == prior
        record = db.get_conversation_by_id("exact")
        target = LocalCharacterConversationTarget(
            ResolvedLocalCharacterKey(
                db.get_local_authority_id(), record["character_id"]
            ),
            "exact",
        )

        entered = asyncio.Event()
        release = asyncio.Event()
        original_summary = (
            chat._retrieval._refresh_active_dictionaries_summary_if_scope_changed
        )

        async def hold_summary():
            entered.set()
            await release.wait()
            await original_summary()

        monkeypatch.setattr(
            chat._retrieval,
            "_refresh_active_dictionaries_summary_if_scope_changed",
            hold_summary,
        )
        background = asyncio.create_task(chat._sync_native_console_chat_ui())
        activation = None
        try:
            await asyncio.wait_for(entered.wait(), WAIT_SECONDS)
            activation = asyncio.create_task(
                chat._workspace.activate_character_conversation(target)
            )
            result = await asyncio.wait_for(asyncio.shield(activation), WAIT_SECONDS)
            assert result.kind is ConsoleActivationResultKind.OPENED
            assert store.active_session_id == warm_id
            assert active_console_transcript(chat)._session_identity == warm_id
            assert chat._workspace._character_conversation_target_visible(target)
            assert chat.focused is chat.query_one("#console-native-composer")
            matches = [
                s for s in store.sessions() if s.persisted_conversation_id == "exact"
            ]
            assert len(matches) == 1
        finally:
            release.set()
            tasks = [background] + ([activation] if activation is not None else [])
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True), WAIT_SECONDS
            )
        await pilot.pause()


async def _until_stage(predicate, stage):
    try:
        await _until(predicate)
    except TimeoutError as exc:
        raise AssertionError(f"Switcher did not reach {stage}") from exc


@pytest.mark.asyncio
async def test_native_tab_publishes_current_draft_and_transcript_during_scope_load(
    activation_library,  # noqa: F811
    monkeypatch,
):
    owner, _, db = activation_library
    _seed(owner, db)
    owner.local_chat_conversation_service = ChatConversationService(db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = await _wait_for_production_console_ready(host, pilot)
        store = chat._ensure_console_chat_store()
        prior = store.active_session_id
        assert await chat._workspace._resume_console_workspace_conversation("exact")
        warm_id = store.active_session_id
        await chat._session._activate_native_console_session(prior)
        await _wait_for_production_console_ready(host, pilot)
        composer = chat.query_one("#console-native-composer")
        assert active_console_transcript(chat)._session_identity == prior
        store.set_session_draft(warm_id, "Remembered draft")

        original = chat._retrieval._refresh_console_effective_scope_and_sync
        entered, release = asyncio.Event(), asyncio.Event()

        async def hold_scope(session, **kwargs):
            assert session.id == warm_id
            entered.set()
            await release.wait()
            return await original(session, **kwargs)

        monkeypatch.setattr(
            chat._retrieval, "_refresh_console_effective_scope_and_sync", hold_scope
        )
        activation = asyncio.create_task(
            chat._session._activate_native_console_session(warm_id)
        )
        try:
            await asyncio.wait_for(entered.wait(), WAIT_SECONDS)
            assert store.active_session_id == warm_id
            await _until_stage(
                lambda: (
                    (transcript := active_console_transcript(chat)) is not None
                    and transcript._session_identity == warm_id
                    and any(
                        message.content == "Exact selected content"
                        and message.id in transcript.mounted_message_content_ids()
                        for message in transcript._messages
                    )
                    and chat.focused is composer
                    and composer.draft_text() == "Remembered draft"
                ),
                "mounted native transcript, draft, and focus with scope held",
            )
        finally:
            release.set()
            await asyncio.wait_for(activation, WAIT_SECONDS)


@pytest.mark.asyncio
async def test_active_return_publishes_transcript_during_character_sidebar_read(
    activation_library,  # noqa: F811
    monkeypatch,
):
    owner, _, db = activation_library
    _seed(owner, db)
    owner.local_chat_conversation_service = ChatConversationService(db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = await _wait_for_production_console_ready(host, pilot)
        store = chat._ensure_console_chat_store()
        prior = store.active_session_id
        assert await chat._workspace._resume_console_workspace_conversation("exact")
        warm_id = store.active_session_id
        await chat._session._activate_native_console_session(prior)
        await _wait_for_production_console_ready(host, pilot)
        await _until_stage(
            lambda: (
                not any(
                    worker.node is chat
                    and worker.group == "console-character-context-refresh"
                    and not worker.is_finished
                    for worker in chat.workers
                )
            ),
            "prior Character refresh retirement",
        )
        assert active_console_transcript(chat)._session_identity == prior

        controller = chat._character_context
        original_refresh = controller.refresh_if_scope_changed
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []
        hook_workers = []
        original_run_worker = chat.run_worker

        def observe_worker(*args, **kwargs):
            worker = original_run_worker(*args, **kwargs)
            if worker.group == "console-hook-refresh":
                hook_workers.append(worker)
            return worker

        async def hold_read(*args, **kwargs):
            calls.append(asyncio.current_task())
            entered.set()
            await release.wait()
            return await original_refresh(*args, **kwargs)

        monkeypatch.setattr(controller, "refresh_if_scope_changed", hold_read)
        monkeypatch.setattr(chat, "run_worker", observe_worker)
        background = asyncio.create_task(chat._sync_native_console_chat_ui())
        try:
            await asyncio.wait_for(entered.wait(), WAIT_SECONDS)
            await chat.action_open_console_session_switcher()
            await _until(lambda: isinstance(host.screen, ConsoleSessionSwitcherModal))
            modal = host.screen
            await _until(lambda: modal.query("#console-switcher-query"))
            modal.query_one("#console-switcher-query", Input).value = "Exact"
            await _until_stage(
                lambda: (
                    not modal._query_pending
                    and len(modal._entries) == 1
                    and modal._entries[0].native_session_id == warm_id
                ),
                "exact Active result",
            )
            await host._press_keys(["enter"])
            await _until_stage(
                lambda: host.screen is chat and store.active_session_id == warm_id,
                "exact Active session",
            )
            await _until_stage(
                lambda: (
                    (transcript := active_console_transcript(chat)) is not None
                    and transcript._session_identity == warm_id
                    and any(
                        row.content == "Exact selected content"
                        for row in transcript._messages
                    )
                    and chat.focused is chat.query_one("#console-native-composer")
                ),
                "exact transcript and composer focus with the sidebar read held",
            )
            await asyncio.wait_for(asyncio.shield(background), WAIT_SECONDS)
            assert len(calls) == 1
        finally:
            release.set()
            await asyncio.wait_for(background, WAIT_SECONDS)

        await _until_stage(
            lambda: (
                controller.state.scope_fingerprint is not None
                and controller.state.scope_fingerprint.open_conversation_id == "exact"
            ),
            "current Character sidebar",
        )
        await _until_stage(
            lambda: chat._console_attach_reconciled and hook_workers,
            "Console resume and hook refresh",
        )
        await pilot.pause()
        # The real resume and draft-session change each own a refresh.
        assert len(hook_workers) == 2
        await hook_workers[-1].wait()


def _luminance(rgb):
    channels = [value / 255 for value in rgb]
    linear = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in channels
    ]
    return sum(
        value * weight for value, weight in zip(linear, (0.2126, 0.7152, 0.0722))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("inactive", [False, True], ids=["current", "other-tab"])
@pytest.mark.parametrize(
    "modes",
    [
        (SwitcherMode.CHARACTER_CHATS, SwitcherMode.CHARACTER_CHATS),
        (SwitcherMode.HISTORY, SwitcherMode.HISTORY),
        (SwitcherMode.CHARACTER_CHATS, SwitcherMode.HISTORY),
        (SwitcherMode.HISTORY, SwitcherMode.CHARACTER_CHATS),
    ],
    ids=[
        "character-character",
        "history-history",
        "character-history",
        "history-character",
    ],
)
async def test_reopening_exact_conversation_reuses_runtime(
    activation_library,  # noqa: F811
    modes,
    inactive,
):
    owner, _, db = activation_library
    _seed(owner, db)
    owner.local_chat_conversation_service = ChatConversationService(db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        await _until_stage(lambda: chat.query("#console-native-composer"), "composer")
        store = chat._ensure_console_chat_store()
        prior = store.active_session_id
        first_id = None
        for mode in modes:
            if first_id is not None and inactive:
                await chat._session._activate_native_console_session(prior)
                assert store.active_session_id == prior
            await chat.action_open_console_session_switcher(
                initial_mode=mode,
                initial_character_query="Exact",
            )
            await _until_stage(
                lambda: isinstance(host.screen, ConsoleSessionSwitcherModal),
                f"{mode.value} modal",
            )
            modal = host.screen
            await _until_stage(
                lambda modal=modal: bool(modal.query("#console-switcher-query")),
                f"{mode.value} query",
            )
            if mode is SwitcherMode.HISTORY:
                modal.query_one("#console-switcher-query", Input).value = "Exact"
            await _until_stage(
                lambda modal=modal: (
                    not modal._query_pending
                    and bool(modal._entries)
                    and modal.query_one("#console-switcher-query", Input).value
                    == "Exact"
                ),
                f"{mode.value} Exact results",
            )
            assert modal._entries[0].target.conversation_id == "exact"
            assert modal._mode is mode
            await pilot.press("enter")
            await _until_stage(
                lambda: (
                    host.screen is chat
                    and any(
                        s.id == store.active_session_id
                        and s.persisted_conversation_id == "exact"
                        for s in store.sessions()
                    )
                ),
                f"{mode.value} Console activation",
            )
            await pilot.pause()
            matches = [
                s.id for s in store.sessions() if s.persisted_conversation_id == "exact"
            ]
            assert len(matches) == 1, f"{mode}: duplicate runtimes {matches}"
            assert store.active_session_id == matches[0]
            if first_id is not None:
                assert matches[0] == first_id
            first_id = matches[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(52, 20), (120, 50)])
async def test_current_mode_is_painted_independently_of_focus(size, tmp_path):
    app = _GeometryApp()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        screen = app.screen
        for label in ("Character chats", "Active", "History"):
            await pilot.pause()
            buttons = list(screen.query(".console-switcher-mode").results(Button))
            selected = [
                b for b in buttons if b.has_class("console-switcher-mode-current")
            ]
            assert len(selected) == 1
            inactive = [b for b in buttons if b is not selected[0]]
            for focus in (screen.query_one("#console-switcher-query"), inactive[0]):
                screen.set_focus(focus)
                await pilot.pause()
                app.export_screenshot()
                frame = "\n".join(
                    strip.text for strip in screen._compositor.render_strips()
                )
                assert f"[{label}]" in frame, (
                    screen.query_one("#console-switcher-modal").border_title,
                    frame,
                )
                title_segments = [
                    segment
                    for strip in screen._compositor.render_strips()
                    for segment in strip
                    if f"[{label}]" in segment.text
                ]
                assert title_segments
                for segment in title_segments:
                    foreground = _luminance(segment.style.color.triplet)
                    background = _luminance(segment.style.bgcolor.triplet)
                    contrast = (max(foreground, background) + 0.05) / (
                        min(foreground, background) + 0.05
                    )
                    assert contrast >= 4.5, (
                        "mode text must contrast with its background"
                    )
                assert selected[0].styles.background != inactive[-1].styles.background
                assert screen.focused is focus
            (tmp_path / f"mode-{label.replace(' ', '-')}.svg").write_text(
                app.export_screenshot()
            )
            await pilot.press("shift+f3")
        await pilot.pause()
        await pilot.press("escape")


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["deleted", "native-prefix"])
async def test_history_reuse_preserves_exact_saved_identity(activation_library, fault):  # noqa: F811
    owner, _, db = activation_library
    _seed(owner, db)
    owner.local_chat_conversation_service = ChatConversationService(db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        store = chat._ensure_console_chat_store()
        prior = store.active_session_id
        target = "exact" if fault == "deleted" else f"native:{prior}"
        if fault == "native-prefix":
            db.add_conversation({"id": target, "title": "Prefix identity fixture"})
        assert await chat._workspace._resume_console_workspace_conversation(target)
        warm_id = store.active_session_id
        await chat._session._activate_native_console_session(prior)
        page = await chat._workspace.load_console_session_switcher_history(
            query="", offset=0, limit=50
        )
        entry = next(e for e in page.entries if e.conversation_id == target)
        if fault == "deleted":
            with db.transaction() as connection:
                connection.execute(
                    "UPDATE conversations SET deleted = 1 WHERE id = ?", (target,)
                )
        await chat._session._apply_console_switcher_choice(
            ConsoleSwitcherChoice("activate", entry)
        )
        await pilot.pause()
        assert store.active_session_id == (prior if fault == "deleted" else warm_id)
        assert (
            len([s for s in store.sessions() if s.persisted_conversation_id == target])
            == 1
        )


@pytest.mark.asyncio
async def test_tab_of_a_chat_whose_id_is_not_a_widget_id_activates_and_closes(
    activation_library,  # noqa: F811
):
    """TASK-51157 + TASK-50117: persisted non-identifier ids resume safely and
    tab buttons route back to the exact session id even if a session id itself
    is not a valid Textual widget identifier."""
    owner, _, db = activation_library
    _seed(owner, db)
    owner.local_chat_conversation_service = ChatConversationService(db)
    target = "native:synced/chat"
    db.add_conversation({"id": target, "title": "Synced chat"})
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)):
        chat = host.screen
        store = chat._ensure_console_chat_store()
        prior = store.active_session_id
        assert await chat._workspace._resume_console_workspace_conversation(target)
        resumed = next(s for s in store.sessions() if s.id == store.active_session_id)
        assert resumed.persisted_conversation_id == target

        raw_id = "native:raw/tab"
        store.create_session(session_id=raw_id, title="Raw tab")
        await chat._session._activate_native_console_session(prior)
        token = message_dom_token(raw_id)
        tab, close = f"#console-session-tab-{token}", f"#console-close-session-tab-{token}"
        await _until_stage(lambda: chat.query(tab) and chat.query(close), "saved tab")

        chat.query_one(tab, Button).press()
        await _until_stage(lambda: store.active_session_id == raw_id, "tab press")
        await _until_stage(lambda: chat.query(close), "close button")
        chat.query_one(close, Button).press()
        await _until_stage(
            lambda: raw_id not in {s.id for s in store.sessions()}, "tab close"
        )


@pytest.mark.asyncio
async def test_history_reuse_refreshes_changed_workspace_scope(activation_library):  # noqa: F811
    owner, _, db = activation_library
    _seed(owner, db)
    swap_app_aliases(owner, media_db=_AlwaysExistsMediaDB())
    owner.local_chat_conversation_service = ChatConversationService(db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(240, 64)) as pilot:
        chat = host.screen
        if not chat.query_one("#console-right-rail").display:
            await pilot.press("alt+i")
            await pilot.pause()
        await _open_inspector_and_get_row(chat, pilot)
        store = chat._ensure_console_chat_store()
        prior = store.active_session_id
        assert await chat._workspace._resume_console_workspace_conversation("exact")
        target = next(s for s in store.sessions() if s.id == store.active_session_id)
        registry = owner.workspace_registry_service
        registry.set_workspace_scope(
            target.workspace_id,
            RagScope(
                items=(ScopeItem("media", "old"),), updated_at="2026-09-06T00:00:00Z"
            ),
        )
        await chat._retrieval._resolve_console_effective_scope_state(target)
        assert chat._console_effective_scope_cache["exact"].item_count == 1
        await chat._session._activate_native_console_session(prior)
        registry.set_workspace_scope(
            target.workspace_id,
            RagScope(
                items=(ScopeItem("media", "new-1"), ScopeItem("media", "new-2")),
                updated_at="2026-09-07T00:00:00Z",
            ),
        )
        page = await chat._workspace.load_console_session_switcher_history(
            query="Exact", offset=0, limit=50
        )
        entry = next(e for e in page.entries if e.conversation_id == "exact")
        await chat._session._apply_console_switcher_choice(
            ConsoleSwitcherChoice("activate", entry)
        )
        await pilot.pause()
        assert store.active_session_id == target.id
        assert chat._console_effective_scope_cache["exact"].item_count == 2
        # TASK-35160: the scope chip is the strip line's "scope" segment.
        assert (
            chat.query_one(
                "#console-status-chips", ConsoleStatusChips
            ).segment_text("scope")
            == "Scope: 2"
        )


@pytest.mark.asyncio
async def test_history_reuse_still_presents_chat_when_scope_refresh_fails(
    activation_library,  # noqa: F811
    monkeypatch,
):
    owner, _, db = activation_library
    _seed(owner, db)
    owner.local_chat_conversation_service = ChatConversationService(db)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        store = chat._ensure_console_chat_store()
        prior = store.active_session_id
        assert await chat._workspace._resume_console_workspace_conversation("exact")
        warm_id = store.active_session_id
        await chat._session._activate_native_console_session(prior)

        async def fail_scope(_session):
            raise RuntimeError("synthetic scope-display outage")

        monkeypatch.setattr(
            chat._retrieval, "_refresh_console_effective_scope_and_sync", fail_scope
        )
        await chat.action_open_console_session_switcher(
            initial_mode=SwitcherMode.HISTORY
        )
        await _until(lambda: isinstance(host.screen, ConsoleSessionSwitcherModal))
        modal = host.screen
        await _until(lambda: bool(modal.query("#console-switcher-query")))
        await pilot.pause()
        modal.query_one("#console-switcher-query", Input).value = "Exact"
        await pilot.pause()
        await _until(lambda: not modal._query_pending and bool(modal._entries))
        assert modal._entries[0].target.conversation_id == "exact"
        await pilot.press("enter")
        await pilot.pause()
        assert host.screen is chat
        assert store.active_session_id == warm_id
        assert (
            len([s for s in store.sessions() if s.persisted_conversation_id == "exact"])
            == 1
        )
        assert chat.focused is chat.query_one("#console-native-composer")
