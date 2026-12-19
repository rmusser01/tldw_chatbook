"""TASK-251: gate the Console 0.2s sync tick.

Covers the fixes described in ``Docs/Design/2026-07-16-performance-audit.md``
(P1 B1):

1. TTL/signature-gated persisted conversation-browser rows (no DB query per
   tick when nothing changed).
2. Equality no-op guards on the settings-summary / workspace-context-tray
   sub-syncs (no forced ``Static.update()``/``refresh(recompose=True)`` when
   the built state is unchanged).
3. The run inspector renders a static "Streaming..." excerpt for the
   currently-streaming message instead of re-deriving live content every
   tick, so it stops full-recomposing 5x/second during a stream.

DEVIATION from the task-251 brief (documented in the task-251 report): the
brief's Change 3 additionally asked to skip the inspector-state build
entirely while the right rail is hidden. Measured against the real test
suite, that broke existing, intentional behavior -- Console keeps the
inspector's mounted content fresh in the background regardless of paint
visibility (`Tests/UI/test_console_native_chat_flow_messages.py`'s
``test_console_selected_message_updates_inspector_action_guidance`` and
several workspace-conversation-resume tests assert exactly that). The
audit's actual measured complaint ("streaming-excerpt selection = 5
teardowns/s") is fully addressed by the static-excerpt fix above: the built
state stops changing tick-to-tick while streaming, so
``ConsoleRunInspector.sync_state``'s own equality guard (pre-existing,
mirrored onto the other widgets below) already skips the recompose
regardless of visibility. The hidden-skip was not implemented; see
``test_console_inspector_content_stays_fresh_while_right_rail_hidden`` below
for a regression test protecting that deliberate choice.
"""

import asyncio
from dataclasses import replace
from unittest.mock import patch

import pytest
from textual.widgets import Static

from Tests.UI.console_controller_stubs import context_spend_for_test
from Tests.UI.test_console_cost_chip_screen import _settle_successful_full
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleRunState,
    ConsoleRunStatus,
)
from tldw_chatbook.UI.Screens.chat_screen import (
    CONSOLE_PERSISTED_ROWS_CACHE_TTL_SECONDS,
)
from tldw_chatbook.Widgets.Console import (
    ConsoleRunInspector,
    ConsoleSettingsSummary,
    ConsoleTranscript,
)
from tldw_chatbook.Widgets.Console.console_workspace_context import (
    ConsoleWorkspaceContextTray,
)


class _CountingConversationService:
    """Bare-bones synchronous local conversation-listing seam that counts calls."""

    def __init__(self) -> None:
        self.list_calls: list[dict[str, object]] = []

    def list_conversations(
        self,
        *,
        query: str = "",
        scope_type: str = "",
        workspace_id: str | None = None,
        limit: int = 25,
        offset: int = 0,
        character_scope: str = "generic",
    ) -> dict[str, object]:
        self.list_calls.append(
            {
                "query": query,
                "scope_type": scope_type,
                "workspace_id": workspace_id,
                "character_scope": character_scope,
            }
        )
        return {
            "items": [],
            "pagination": {"total": 0, "limit": limit, "offset": offset},
        }


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_console_persisted_rows_cache_gates_list_conversations_calls():
    """RED-first: repeated ticks must not re-query the DB while nothing changed.

    Drives ``_sync_native_console_chat_ui`` three times back-to-back: the
    persisted-rows query count must rise after the first call only, then stay
    flat. Explicit invalidation and TTL expiry must each force exactly one
    more fresh query.
    """
    app = _build_test_app()
    service = _CountingConversationService()
    app.local_chat_conversation_service = service
    app.chat_conversation_scope_service = None
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(
            console, pilot, "#console-workspace-conversation-search"
        )
        await pilot.pause()

        # Start from a known-clean cache regardless of what mount-time syncs
        # already did.
        console._workspace._invalidate_console_persisted_rows_cache()
        baseline = len(service.list_calls)

        await console._sync_native_console_chat_ui()
        for _ in range(40):
            if console._workspace._console_persisted_rows_cache is not None:
                break
            await pilot.pause(0.05)
        after_first = len(service.list_calls)
        assert after_first > baseline, "first sync after invalidation must query the DB"

        await console._sync_native_console_chat_ui()
        after_second = len(service.list_calls)
        assert after_second == after_first, (
            "second back-to-back sync must be served from the TTL cache, not "
            "re-query the DB"
        )

        await console._sync_native_console_chat_ui()
        after_third = len(service.list_calls)
        assert after_third == after_first, (
            "third back-to-back sync must still be served from the TTL cache"
        )

        # Explicit invalidation forces exactly one more fresh query.
        console._workspace._invalidate_console_persisted_rows_cache()
        await console._sync_native_console_chat_ui()
        for _ in range(40):
            if console._workspace._console_persisted_rows_cache is not None:
                break
            await pilot.pause(0.05)
        after_invalidate = len(service.list_calls)
        assert after_invalidate > after_third, (
            "explicit cache invalidation must force a fresh DB query"
        )

        # TTL expiry (equivalent to letting monotonic() advance past the TTL)
        # forces exactly one more fresh query even without explicit
        # invalidation.
        console._workspace._console_persisted_rows_cache_at -= (
            CONSOLE_PERSISTED_ROWS_CACHE_TTL_SECONDS + 0.5
        )
        await console._sync_native_console_chat_ui()
        # A run tick reuses its predecessor's build once (TASK-36571.1), and a
        # reused build asks for no TTL re-read; the build after it asks. Sync
        # again so the expiry is seen by a build, as the next tick would.
        await console._sync_native_console_chat_ui()
        for _ in range(40):
            if console._workspace._console_persisted_rows_refresh_key is None:
                break
            await pilot.pause(0.05)
        after_ttl = len(service.list_calls)
        assert after_ttl > after_invalidate, (
            "a stale (TTL-expired) cache entry must force a fresh DB query"
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_console_settings_summary_sync_state_is_noop_when_state_unchanged():
    """Settings-summary sub-sync must not touch Static.update() when state is equal."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-settings-summary")

        summary = console.query_one("#console-settings-summary", ConsoleSettingsSummary)
        # Two separately-constructed, value-equal state snapshots (frozen
        # dataclass equality), mirroring how the screen rebuilds state fresh
        # every tick.
        state_a = context_spend_for_test(console)._build_console_settings_summary_state()
        state_b = context_spend_for_test(console)._build_console_settings_summary_state()
        assert state_a == state_b

        update_calls: list[str] = []
        original_update = Static.update

        def counting_update(self, *args, **kwargs):
            update_calls.append(str(self.id))
            return original_update(self, *args, **kwargs)

        with patch.object(Static, "update", counting_update):
            summary.sync_state(state_a)
            first_call_count = len(update_calls)
            summary.sync_state(state_b)
            assert len(update_calls) == first_call_count, (
                "re-syncing an equal-value state must not call Static.update()"
            )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_console_workspace_context_tray_sync_state_always_recomposes():
    """Regression test protecting a second deliberate Change-2 deviation.

    The brief's Change 2 asked `ConsoleWorkspaceContextTray.sync_state` to
    mirror `ConsoleRunInspector`'s `if state == self.state: return` guard.
    Measured against the real test suite, that broke click targeting on
    grouped browser rows: skipping `refresh(recompose=True)` also skips
    rebuilding the row children, and this widget's own scroll/fit-pass
    (`_schedule_recomposed_content_fit`) does not settle correct on-screen
    regions for children that were never rebuilt --
    ``test_console_workspace_conversation_search_selection_keeps_query_active``
    and ``..._invalidates_pending_worker`` both failed with "row not found"
    errors. The guard was not implemented; this locks in the (still real)
    screen-side optimization instead (see the next test) and protects
    against a future reintroduction of the widget-level guard.

    UPDATED BY TASK-15454. The claim this test pinned -- "sync_state must
    ALWAYS recompose" -- was a proxy for the real invariant, which is "an
    equal state is not evidence the DOM shows it". `sync_state` may now skip,
    but ONLY on evidence: `compose()` records the (row id, row key) sequence
    it built, and `_can_skip_recompose` compares it against the rows actually
    mounted, on an instance the rail has already pushed to, with no recompose
    latched. So this case -- a value-equal state pushed into a settled tray --
    is now a proven no-op and correctly skips.
    Every case the revert was actually about still recomposes and is pinned in
    `Tests/UI/test_console_workspace_tray_recompose_guard.py`, including the
    click-targeting one (rows missing from the DOM while `.state` still lists
    them), which fails against the naive full-equality guard. Confirmed by
    mutation while writing that file: replacing `_can_skip_recompose` with
    `return state == self.state` reds it.
    """
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-workspace-context")
        # The guard needs a settled DOM to read; let the boot sync burst end.
        for _ in range(4):
            await pilot.pause()

        tray = console.query_one(
            "#console-workspace-context", ConsoleWorkspaceContextTray
        )

        refresh_calls: list[int] = []
        original_refresh = ConsoleWorkspaceContextTray.refresh

        def counting_refresh(self, *args, **kwargs):
            refresh_calls.append(1)
            return original_refresh(self, *args, **kwargs)

        with patch.object(ConsoleWorkspaceContextTray, "refresh", counting_refresh):
            same_value_state = replace(tray.state)
            assert same_value_state == tray.state
            tray.sync_state(same_value_state)
            assert refresh_calls == [], (
                "a value-equal state pushed into a tray whose mounted rows "
                "still match what compose() built must not rebuild the tray"
            )

            # ... but the skip is evidence-based, not value-based: break the
            # evidence and the same push must rebuild.
            tray._composed_row_signature = (("console-workspace-conversation-0", "x"),)
            tray.sync_state(replace(tray.state))
            assert refresh_calls == [1], (
                "a tray whose DOM no longer matches what compose() built must "
                "still recompose on an equal state -- that DESYNC, not state "
                "equality, is what the TASK-251 revert was about"
            )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_console_workspace_context_legacy_alias_kick_skipped_when_state_unchanged():
    """Screen-side no-op: the legacy-alias worker only kicks off on a real change.

    `_sync_console_workspace_context` compares the freshly-built state
    against the mounted tray's own current `.state` *before* pushing it, and
    only schedules `_sync_console_legacy_workspace_context_aliases` (a
    `run_worker` kick) when that comparison shows a real change -- reading
    off the widget's own state (rather than a screen-level cache) keeps this
    safe across a full-screen recompose, unlike the widget-level guard
    above.
    """
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-workspace-context")

        worker_calls: list[int] = []
        original_run_worker = console.run_worker

        def counting_run_worker(work, *args, **kwargs):
            if kwargs.get("group") == "console-workspace-context-legacy-aliases":
                worker_calls.append(1)
            return original_run_worker(work, *args, **kwargs)

        # Pin the built state to one fixed (but distinct-object-each-call)
        # value so two consecutive syncs are a genuine "state unchanged"
        # comparison rather than incidentally differing mount-time state.
        original_build = console._workspace._build_console_workspace_context_state

        def pinned_build(*args, **kwargs):
            return replace(original_build(*args, **kwargs), heading="Pinned heading")

        with (
            patch.object(console, "run_worker", counting_run_worker),
            patch.object(
                console._workspace,
                "_build_console_workspace_context_state",
                pinned_build,
            ),
        ):
            console._sync_console_workspace_context()
            await pilot.pause()
            assert worker_calls, "the first (changed) sync must kick the worker"
            changed_sync_calls = len(worker_calls)

            console._sync_console_workspace_context()
            await pilot.pause()
            assert len(worker_calls) == changed_sync_calls, (
                "re-syncing with unchanged workspace-context state must not "
                "kick the legacy-alias worker again"
            )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_a_tray_rebuild_no_state_change_kicked_keeps_new_conversation():
    """Phase 8 round 2 finding 8 (02c, 03f, 05c): "New conversation" was gone
    from the left rail at 211x44 after setup completed or after Return to
    Console. The screen mounts it into the Conversations tray from outside
    compose(), so a tray rebuild drops it; only a state change or a width
    relabel put it back, and the relabel's notice went out before the rebuild
    ran. Any rebuild of the tray now puts it back once the rebuild is done."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(211, 44)) as pilot:
        console = host.screen_stack[-1]
        alias = "#console-new-workspace-conversation"
        await _wait_for_selector(console, pilot, alias)
        tray = console.query_one("#console-workspace-context")

        tray.refresh(recompose=True)  # a rebuild with no state change to kick
        for _ in range(40):
            await pilot.pause(0.05)
            if console.query(alias) and not tray._recompose_required:
                break
        assert console.query(alias), "the rebuild dropped New conversation"


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_console_inspector_content_stays_fresh_while_right_rail_hidden():
    """Regression test protecting the deliberate Change-3 deviation.

    The brief's Change 3 asked `_sync_console_control_bar` to skip building
    and pushing inspector state entirely while the right rail is hidden.
    That broke real, tested behavior: Console keeps the inspector's mounted
    content in sync in the background regardless of paint visibility, so a
    later reopen (or a `query_one` assertion, as several existing tests do)
    sees current data instead of stale content from before the rail was
    collapsed. This test locks that in: selecting a message while the right
    rail is closed must still update the mounted inspector's rows.
    """
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-right-rail")

        console._set_console_rail_preference(right_open=False)
        await pilot.pause()
        right_rail = console.query_one("#console-right-rail")
        assert right_rail.styles.display == "none"

        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content="hidden-rail reply"
        )
        # The transcript must render the message as a row before it will
        # accept a selection against it -- sync once first (mirrors
        # `test_console_selected_message_updates_inspector_action_guidance`).
        await _settle_successful_full(console, pilot)
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        transcript.select_message(message.id)
        assert transcript.selected_message_id == message.id
        await pilot.pause()
        await _settle_successful_full(console, pilot)
        await pilot.pause()

        inspector = console.query_one(
            "#console-run-inspector-state", ConsoleRunInspector
        )
        selected_row = next(
            (row for row in inspector.state.rows if row.label == "Selected message"),
            None,
        )
        assert selected_row is not None, (
            "inspector state must still reflect the selected message even "
            "while the right rail is hidden"
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_console_streaming_message_excerpt_is_static_placeholder():
    """A selected streaming message must show a static excerpt, not live content.

    Rendering the live streamed text in the inspector's Excerpt row would
    force a full inspector recompose on every 0.2s tick for the duration of
    the stream (5 teardowns/s); the transcript already shows the live text,
    so the inspector shows a stable placeholder instead.
    """
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")

        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content=""
        )
        store.append_stream_chunk(message.id, "partial streamed response text")
        assert store.get_message(message.id).status == "streaming"

        await console._sync_native_console_chat_ui()
        await _wait_for_selector(console, pilot, f"#console-message-{message.id}")
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        transcript.select_message(message.id)
        # `select_message` schedules its own row refresh via `call_later`;
        # let it flush before asserting so it doesn't race the harness
        # teardown.
        await pilot.pause()

        rows = console._selected_console_message_inspector_rows()
        excerpt_row = next(row for row in rows if row.label == "Excerpt")
        assert excerpt_row.value == "Streaming…"


def _pin_workspace_state(console):
    """Patch the state build to a fixed (distinct-object) value so syncs are
    a genuine "state unchanged" comparison, and count tray recomposes."""
    original_build = console._workspace._build_console_workspace_context_state

    def pinned_build(*args, **kwargs):
        return replace(original_build(*args, **kwargs), heading="Pinned heading")

    recompose_calls: list[int] = []
    original_refresh = ConsoleWorkspaceContextTray.refresh

    def counting_refresh(self, *args, **kwargs):
        if kwargs.get("recompose"):
            recompose_calls.append(1)
        return original_refresh(self, *args, **kwargs)

    return pinned_build, counting_refresh, recompose_calls


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_console_workspace_context_tray_not_recomposed_when_state_unchanged():
    """TASK-344/349: unchanged run-tick syncs must not recompose the tray."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-workspace-context")
        pinned_build, counting_refresh, recompose_calls = _pin_workspace_state(console)

        # The skip applies only while a run is genuinely active (semantic
        # status, not the transcript timer). Set STREAMING deterministically
        # — no real interval that could fire background syncs mid-measure.
        controller = console._ensure_console_chat_controller()
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.STREAMING, "Streaming response.")
        )
        with (
            patch.object(
                console._workspace,
                "_build_console_workspace_context_state",
                pinned_build,
            ),
            patch.object(ConsoleWorkspaceContextTray, "refresh", counting_refresh),
        ):
            # First sync settles the pinned state onto the tray instance.
            console._sync_console_workspace_context()
            await pilot.pause()
            first = len(recompose_calls)
            # Subsequent identical ticks (the streaming-run case) must not
            # recompose the tray again.
            console._sync_console_workspace_context()
            await pilot.pause()
            console._sync_console_workspace_context()
            await pilot.pause()
            assert len(recompose_calls) == first, (
                "unchanged-state ticks must not recompose the workspace "
                "context tray (rail thrash during runs)"
            )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_console_workspace_context_fresh_tray_still_synced_mid_run():
    """Fresh peer context trays still heal after a mid-run recompose.

    TASK-344/349 (PR #745 Qodo #3) introduced the one-time healing push;
    TASK-14810 projects that state into Sessions, Workspaces, and
    Conversations, so all three fresh tray instances must move together.
    """
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-workspace-context")
        pinned_build, counting_refresh, recompose_calls = _pin_workspace_state(console)

        controller = console._ensure_console_chat_controller()
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.STREAMING, "Streaming response.")
        )
        with (
            patch.object(
                console._workspace,
                "_build_console_workspace_context_state",
                pinned_build,
            ),
            patch.object(ConsoleWorkspaceContextTray, "refresh", counting_refresh),
        ):
            console._sync_console_workspace_context()
            await pilot.pause()
            before = len(recompose_calls)

            # Simulate a mid-run full-screen recompose: FRESH tray instances
            # with no per-widget synced marker. They must be recomposed once
            # more despite the unchanged state (their DOM is not yet settled).
            #
            # TASK-15454: the marker is now cleared on ALL THREE projections,
            # not just the Conversations one. A real full-screen recompose
            # constructs brand-new trays, so each is markerless --
            # the previous one-tray simulation only worked because the tray
            # itself recomposed unconditionally, and each tray now checks its
            # own marker before it may skip. The assertion below (one
            # recompose per surviving tray, healing together) is unchanged
            # in kind; only the count moved with TASK-23199.
            # TASK-23199 retired the Sessions tray, so two context
            # projections remain, not three.
            for selector in (
                "#console-workspaces-context",
                "#console-workspace-context",
            ):
                tray = console.query_one(selector, ConsoleWorkspaceContextTray)
                if hasattr(tray, "_console_workspace_context_synced"):
                    del tray._console_workspace_context_synced

            console._sync_console_workspace_context()
            await pilot.pause()
            assert len(recompose_calls) == before + 2, (
                "a fresh (post-recompose) context projection must heal the "
                "Workspaces and Conversations trays together"
            )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_mounted_conversation_rows_stay_stable_during_cache_refresh():
    from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console

    started = asyncio.Event()
    release = asyncio.Event()

    class DelayedConversationService:
        refreshing = False

        async def list_conversations(self, **kwargs):
            if kwargs.get("scope_type") != "global":
                return {"items": [], "pagination": {"total": 0}}
            if self.refreshing:
                started.set()
                await release.wait()
            return {
                "items": [
                    {
                        "id": "saved-stable",
                        "title": "Updated saved chat"
                        if self.refreshing
                        else "Original saved chat",
                        "scope_type": "global",
                    }
                ],
                "pagination": {"total": 1},
            }

    app = _build_test_app()
    _configure_native_ready_console(app)
    service = DelayedConversationService()
    app.local_chat_conversation_service = service
    app.chat_conversation_scope_service = None
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 72)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-workspace-context")
        await console._sync_native_console_chat_ui()
        assert not console._console_setup_modal_blocking()
        for _ in range(12):
            await pilot.pause()
        rows = tuple(console.query(".console-workspace-conversation-row"))
        saved = next(row for row in rows if row.conversation_id == "saved-stable")
        assert "Original saved chat" in " ".join(str(saved.label).split())
        outer = console.query_one("#console-left-rail-body")
        bounded = console.query_one("#console-bounded-section-conversations")
        character_header = console.query_one("#console-rail-section-header-character")
        assert outer.content_region.contains_region(saved.region)
        geometry = (bounded.region, character_header.region, outer.scroll_y)
        service.refreshing = True
        console._workspace._console_persisted_rows_cache_at -= (
            CONSOLE_PERSISTED_ROWS_CACHE_TTL_SECONDS + 1
        )
        try:
            await console._sync_native_console_chat_ui()
            # A run tick reuses its predecessor's build once (TASK-36571.1),
            # and a reused build asks for no TTL re-read (in 7 of 14 probe
            # runs the refresh then never started); the build after it asks.
            await console._sync_native_console_chat_ui()
            await asyncio.wait_for(started.wait(), timeout=3)
            for _ in range(4):
                await pilot.pause()
                assert (
                    tuple(console.query(".console-workspace-conversation-row")) == rows
                )
                assert (
                    bounded.region,
                    character_header.region,
                    outer.scroll_y,
                ) == geometry
                assert "Original saved chat" in " ".join(str(saved.label).split())
        finally:
            release.set()
        for _ in range(20):
            await pilot.pause()
            if console._workspace._console_persisted_rows_refresh_key is None:
                break
        assert console._workspace._console_persisted_rows_refresh_key is None
        for _ in range(4):
            await pilot.pause()
        updated = next(
            row
            for row in console.query(".console-workspace-conversation-row")
            if row.conversation_id == "saved-stable"
        )
        assert "Updated saved chat" in " ".join(str(updated.label).split())
        assert (bounded.region, character_header.region, outer.scroll_y) == geometry
