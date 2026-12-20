from __future__ import annotations

from contextlib import asynccontextmanager
import threading
import time
from types import SimpleNamespace

import pytest
from textual.screen import Screen
from textual.widgets import Static

from Tests.UI.app_factory import drain_created_dirs, drain_created_runtimes
from Tests.UI.test_console_right_rail import make_console_pilot
from tldw_chatbook.Agents.fleet_coordinator import FleetHandle
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import ConsoleRunState, ConsoleRunStatus
from tldw_chatbook.Chat.console_display_state import ConsoleInspectorState
from tldw_chatbook.Chat.console_rail_state import (
    CONSOLE_RAIL_PREFERENCE_DISCLOSURE_IDS,
    CONSOLE_TOOLS_DISCLOSURE_ID,
    ConsoleRailPreferences,
    coerce_console_rail_preferences,
    serialize_console_rail_preferences,
)
from tldw_chatbook.Chat.console_tool_inventory import (
    ConsoleToolGroup,
    ConsoleToolInventorySnapshot,
    ConsoleToolItem,
    ToolLockReason,
)
from tldw_chatbook.Chat.console_tool_overrides import (
    ConsoleSessionToolOverrides,
    ToolOverrideReadStatus,
)
from tldw_chatbook.Constants import TAB_SETTINGS
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.Widgets.Console.console_send_authority_summary import (
    ConsoleSendAuthoritySummary,
    project_console_send_authority,
)
from tldw_chatbook.Widgets.Console.console_tool_details_modal import (
    ConsoleToolDetailsModal,
)
from tldw_chatbook.Widgets.Console.console_tools_inspector_section import (
    ConsoleToolsInspectorSection,
)

# Collection-bound config admission (origin/dev TASK-41633): keep the bootstrap profile.
pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture(autouse=True)
def _reset_console_rail_state():
    """Reset persisted console.rail_state between tests in --noconftest runs."""
    from tldw_chatbook import config

    try:
        config.save_setting_to_cli_config("console", "rail_state", {})
    except Exception:
        pass
    yield
    try:
        config.save_setting_to_cli_config("console", "rail_state", {})
    except Exception:
        pass


def test_tools_open_rail_preference_defaults_false_and_roundtrips():
    assert CONSOLE_TOOLS_DISCLOSURE_ID in CONSOLE_RAIL_PREFERENCE_DISCLOSURE_IDS
    default_prefs = ConsoleRailPreferences()
    assert default_prefs.tools_open is False

    raw = serialize_console_rail_preferences(ConsoleRailPreferences(tools_open=True))
    restored = coerce_console_rail_preferences(raw)
    assert restored.tools_open is True


def test_send_authority_rollup_reports_recovery_required_on_corrupt_tool_overrides():
    state = ConsoleInspectorState(tool_overrides_corrupt=True)
    projection = project_console_send_authority(state)
    assert projection.run == "Recovery required"


async def _until(pilot, predicate, *, max_wait_seconds: float = 5.0, desc: str = "condition") -> None:
    deadline = time.monotonic() + max_wait_seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        await pilot.pause(0.02)
    if predicate():
        return
    pytest.fail(f"Timed out waiting for {desc}")


async def _wait_for_tools_toggle_settled(pilot, screen) -> None:
    def _settled() -> bool:
        toggles = screen.query("#console-tools-section-toggle")
        return bool(toggles) and toggles[0].region.area > 0 and not screen.query_one(
            "#console-right-rail"
        )._outer_reconcile_scheduled

    await _until(
        pilot,
        _settled,
        desc="right rail layout settled before clicking Tools toggle",
    )


async def _scroll_and_click_rail_control(pilot, screen, selector: str) -> None:
    """Reveal a control inside the scrollable right rail before Pilot clicks it."""
    rail_body = screen.query_one("#console-inspector-rail-body")
    control = screen.query_one(selector)

    def _in_viewport() -> bool:
        if control.region.area <= 0:
            return False
        if not rail_body.region.contains_region(control.region):
            control.scroll_visible(animate=False, immediate=True, force=True)
            return False
        return True

    await _until(
        pilot,
        _in_viewport,
        desc=f"control {selector} scrolled into right-rail viewport",
    )
    clicked = await pilot.click(selector)
    assert clicked, f"Pilot click did not hit visible control {selector}"


async def _wait_for_details_modal(pilot, button_id: str) -> ConsoleToolDetailsModal:
    def _ready() -> bool:
        scr = pilot.app.screen
        if not isinstance(scr, ConsoleToolDetailsModal) or not scr.is_mounted:
            return False
        matches = scr.query(button_id)
        return bool(matches) and matches[0].region.area > 0

    await _until(pilot, _ready, desc=f"details modal composed with {button_id}")
    scr = pilot.app.screen
    assert isinstance(scr, ConsoleToolDetailsModal)
    return scr


@asynccontextmanager
async def _console_pilot_with_temp_db(tmp_path, *, size=(160, 45), name: str = "tools_wiring.sqlite"):
    db = CharactersRAGDB(str(tmp_path / name), client_id="t8-wiring-test")
    persistence = ChatPersistenceService(db)
    try:
        async with make_console_pilot(size=size) as pilot:
            screen = pilot.app.screen
            store = screen._ensure_console_chat_store()
            store.persistence = persistence
            pilot.app.chachanotes_db = db
            conv_id = persistence.create_conversation(
                conversation_title="Tools Wiring Chat",
            )
            session_id = store.active_session_id
            assert session_id is not None
            session = next(s for s in store.sessions() if s.id == session_id)
            session.persisted_conversation_id = conv_id
            yield pilot, screen, store, session, db, persistence, conv_id
    finally:
        db.close_connection()
        await drain_created_runtimes()
        drain_created_dirs()


@pytest.mark.asyncio
async def test_right_rail_mounts_collapsed_tools_section_after_agents():
    try:
        async with make_console_pilot(size=(160, 45)) as pilot:
            screen = pilot.app.screen
            screen._set_console_rail_preference(right_open=True)
            await pilot.pause(0.1)

            body = screen.query_one("#console-inspector-rail-body")
            child_ids = [child.id for child in body.children]
            assert "console-agent-section-subagents" in child_ids
            assert "console-tools-section" in child_ids
            agent_idx = child_ids.index("console-agent-section-subagents")
            assert child_ids[agent_idx + 1] == "console-tools-section"

            section = screen.query_one(
                "#console-tools-section", ConsoleToolsInspectorSection
            )
            assert section.open is False
    finally:
        await drain_created_runtimes()
        drain_created_dirs()


@pytest.mark.asyncio
async def test_expanding_tools_persists_tools_open_and_gathers_inventory_off_loop(
    monkeypatch,
):
    from tldw_chatbook.UI.Console_Modules import tools_inspector_wiring

    gather_invocations: list[str | None] = []
    real_gather = tools_inspector_wiring.gather_console_tool_inventory

    async def spy_gather(*, session_id=None, preparation_reads=None, **kwargs):
        gather_invocations.append(session_id)
        return await real_gather(
            session_id=session_id, preparation_reads=preparation_reads, **kwargs
        )

    monkeypatch.setattr(
        tools_inspector_wiring, "gather_console_tool_inventory", spy_gather
    )

    try:
        async with make_console_pilot(size=(160, 45)) as pilot:
            screen = pilot.app.screen
            screen._set_console_rail_preference(right_open=True)
            await _wait_for_tools_toggle_settled(pilot, screen)

            section = screen.query_one(
                "#console-tools-section", ConsoleToolsInspectorSection
            )
            assert gather_invocations == [], "collapsed Tools must stay cold until expanded"
            assert "_console_tools_state" not in screen.__dict__
            assert section.snapshot.status == "pending"

            # Verify off-loop run_preparation_read executes once Tools expands.
            from tldw_chatbook.Chat import console_preparation_reads

            tools_prep_calls: list[str | None] = []
            real_prep = console_preparation_reads.run_preparation_read

            async def spy_tools_prep(fn, *, creator, session_id, reads, **kwargs):
                tools_prep_calls.append(session_id)
                return await real_prep(
                    fn, creator=creator, session_id=session_id, reads=reads, **kwargs
                )

            monkeypatch.setattr(
                console_preparation_reads, "run_preparation_read", spy_tools_prep
            )

            await pilot.click("#console-tools-section-toggle")
            await _until(
                pilot,
                lambda: section.open is True and section.snapshot.status in ("ready", "partial"),
                desc="Tools section expansion and inventory load",
            )
            assert gather_invocations, "Tools gather must dispatch on expand"
            assert tools_prep_calls, "gather must execute off-loop via run_preparation_read"

            pref_key = screen._current_console_rail_state().persistence_key
            stored = screen._console_rail_state_config().get(pref_key)
            assert coerce_console_rail_preferences(stored).tools_open is True

            summary = screen.query_one("#console-tools-section-summary", Static)
            assert "active" in str(summary.content)
            assert tools_inspector_wiring.active_tool_overrides_corrupt(screen) is False

            # Collapse again and confirm persisted preference flips back False
            await pilot.click("#console-tools-section-toggle")
            await _until(pilot, lambda: section.open is False, desc="Tools collapse")
            stored_after = screen._console_rail_state_config().get(pref_key)
            assert coerce_console_rail_preferences(stored_after).tools_open is False
    finally:
        await drain_created_runtimes()
        drain_created_dirs()


@pytest.mark.asyncio
async def test_tool_and_group_toggle_persist_off_loop_coalesce_and_refresh_context_summary(
    tmp_path, monkeypatch
):
    async with _console_pilot_with_temp_db(tmp_path) as (
        pilot,
        screen,
        store,
        session,
        _db,
        persistence,
        conv_id,
    ):
        screen._set_console_rail_preference(right_open=True)
        await _wait_for_tools_toggle_settled(pilot, screen)
        await pilot.click("#console-tools-section-toggle")
        section = screen.query_one("#console-tools-section", ConsoleToolsInspectorSection)
        await _until(
            pilot,
            lambda: section.snapshot.status in ("ready", "partial")
            and any(g.items for g in section.snapshot.groups),
            desc="Tools inventory ready",
        )

        # Confirm builtin:calculator is unlocked and runtime:find_tools is plumbing
        all_items = {
            item.canonical_id: item
            for group in section.snapshot.groups
            for item in group.items
        }
        assert "builtin:calculator" in all_items
        assert all_items["builtin:calculator"].lock_reason is None
        assert "builtin:get_current_datetime" in all_items
        assert all_items["builtin:get_current_datetime"].lock_reason is None
        assert "runtime:find_tools" in all_items
        assert all_items["runtime:find_tools"].is_plumbing is True

        # Attempting to toggle plumbing is ignored
        rev_before_plumbing = store.payload_revision(session.id)
        section.post_message(section.ToolToggleRequested("runtime:find_tools"))
        await pilot.pause(0.05)
        assert "runtime:find_tools" not in session.tool_overrides.disabled_tools
        assert store.payload_revision(session.id) == rev_before_plumbing

        # Spy context summary refresh and verify zero redundant off-loop gathers on local toggles
        summary_refreshes = 0
        orig_sync_summary = screen._sync_console_settings_summary

        def spy_summary():
            nonlocal summary_refreshes
            summary_refreshes += 1
            return orig_sync_summary()

        monkeypatch.setattr(screen, "_sync_console_settings_summary", spy_summary)

        from tldw_chatbook.UI.Console_Modules import tools_inspector_wiring

        toggle_gather_calls: list[str | None] = []
        real_gather = tools_inspector_wiring.gather_console_tool_inventory

        async def spy_toggle_gather(*, session_id=None, **kwargs):
            toggle_gather_calls.append(session_id)
            return await real_gather(session_id=session_id, **kwargs)

        monkeypatch.setattr(
            tools_inspector_wiring, "gather_console_tool_inventory", spy_toggle_gather
        )

        # Single tool toggle updates store synchronously and persists off-loop
        rev_before = store.payload_revision(session.id)
        section.post_message(section.ToolToggleRequested("builtin:calculator"))
        await pilot.pause(0.01)
        assert "builtin:calculator" in session.tool_overrides.disabled_tools
        assert store.payload_revision(session.id) > rev_before
        assert summary_refreshes >= 1

        await _until(
            pilot,
            lambda: session.tool_overrides_durable_revision == 1,
            desc="first tool override durable save",
        )
        persisted = persistence.get_conversation_tool_overrides(conv_id)
        assert persisted.disabled_tools == frozenset({"builtin:calculator"})
        assert persisted.revision == 1

        # Rapid toggles while save is in flight coalesce cleanly
        gate_entered = threading.Event()
        gate_release = threading.Event()
        real_save = persistence.save_conversation_tool_overrides
        save_calls: list[frozenset[str]] = []

        def gated_save(*, conversation_id, expected_revision, value):
            save_calls.append(value.disabled_tools)
            if len(save_calls) == 1:
                gate_entered.set()
                gate_release.wait(timeout=3.0)
            return real_save(
                conversation_id=conversation_id,
                expected_revision=expected_revision,
                value=value,
            )

        monkeypatch.setattr(persistence, "save_conversation_tool_overrides", gated_save)

        section.post_message(
            section.ToolToggleRequested("builtin:get_current_datetime")
        )
        await _until(pilot, gate_entered.is_set, desc="first rapid save in flight")

        # Trigger two more updates while save 1 blocks on thread
        section.post_message(section.ToolToggleRequested("builtin:calculator"))  # re-enable
        await pilot.pause(0.02)
        gate_release.set()

        await _until(
            pilot,
            lambda: (
                persistence.get_conversation_tool_overrides(conv_id).disabled_tools
                == frozenset({"builtin:get_current_datetime"})
            ),
            desc="coalesced final override in SQLite",
        )
        # Only 2 DB writes ran (first + final coalesced), preserving CAS revision
        assert len(save_calls) == 2
        assert session.tool_overrides_durable_revision >= 2

        # Group bulk toggle disables remaining unlocked items in builtin group
        builtin_group = next(
            g for g in section.snapshot.groups if g.group_id == "builtin"
        )
        unlocked_ids = tuple(
            it.canonical_id
            for it in builtin_group.items
            if not it.is_plumbing and it.lock_reason is None
        )
        assert unlocked_ids
        section.post_message(
            section.GroupToggleRequested("builtin", unlocked_ids, True)
        )
        await _until(
            pilot,
            lambda: all(
                tid in persistence.get_conversation_tool_overrides(conv_id).disabled_tools
                for tid in unlocked_ids
            ),
            desc="group toggle persisted to DB",
        )
        assert toggle_gather_calls == [], (
            "local tool/group toggles must not trigger redundant full inventory gathers"
        )


@pytest.mark.asyncio
async def test_corrupt_overrides_surface_recovery_required_collapsed_and_reset_recovers_db(
    tmp_path, monkeypatch
):
    async with _console_pilot_with_temp_db(tmp_path, name="corrupt_wiring.sqlite") as (
        pilot,
        screen,
        store,
        session,
        db,
        persistence,
        conv_id,
    ):
        with db.transaction(immediate=True) as cursor:
            cursor.execute(
                "INSERT INTO console_tool_override_preferences"
                "(conversation_id, schema_version, revision, overrides_json) VALUES (?, 1, 3, ?)",
                (conv_id, "{corrupt json"),
            )
        corrupt = persistence.get_conversation_tool_overrides(conv_id)
        assert corrupt.read_status is ToolOverrideReadStatus.CORRUPT
        store.set_tool_overrides(session.id, corrupt)

        # Open Inspect rail with Tools still COLLAPSED
        screen._set_console_rail_preference(right_open=True)
        screen._sync_console_rail_and_controls()
        await _wait_for_tools_toggle_settled(pilot, screen)

        authority = screen.query_one(
            "#console-send-authority-summary", ConsoleSendAuthoritySummary
        )
        assert authority._projection.run == "Recovery required"
        assert "Recovery required" in str(
            screen.query_one("#console-tools-section-summary", Static).content
        )

        # Expand Tools and click Reset overrides
        await pilot.click("#console-tools-section-toggle")
        section = screen.query_one("#console-tools-section", ConsoleToolsInspectorSection)
        await _until(
            pilot,
            lambda: section.open and section.snapshot.status in ("ready", "partial"),
            desc="Tools loaded with corrupt warning",
        )
        assert section.query_one("#console-tools-recover-reset").display is True

        from tldw_chatbook.UI.Console_Modules import tools_inspector_wiring

        reset_gather_calls: list[str | None] = []
        real_gather = tools_inspector_wiring.gather_console_tool_inventory

        async def spy_reset_gather(*, session_id=None, **kwargs):
            reset_gather_calls.append(session_id)
            return await real_gather(session_id=session_id, **kwargs)

        monkeypatch.setattr(
            tools_inspector_wiring, "gather_console_tool_inventory", spy_reset_gather
        )

        await _scroll_and_click_rail_control(
            pilot, screen, "#console-tools-recover-reset"
        )
        await _until(
            pilot,
            lambda: (
                session.tool_overrides.read_status is ToolOverrideReadStatus.ABSENT
                and persistence.get_conversation_tool_overrides(conv_id).read_status
                is ToolOverrideReadStatus.ABSENT
            ),
            desc="corrupt DB row reset",
        )
        assert authority._projection.run != "Recovery required"
        assert section.query_one("#console-tools-recover-reset").display is False
        assert reset_gather_calls == [], (
            "local reset_overrides must not trigger redundant full inventory gather"
        )


@pytest.mark.asyncio
async def test_corrupt_reset_followed_immediately_by_toggle_persists_new_override(
    tmp_path, monkeypatch
):
    async with _console_pilot_with_temp_db(tmp_path, name="corrupt_race.sqlite") as (
        pilot,
        screen,
        store,
        session,
        db,
        persistence,
        conv_id,
    ):
        with db.transaction(immediate=True) as cursor:
            cursor.execute(
                "INSERT INTO console_tool_override_preferences"
                "(conversation_id, schema_version, revision, overrides_json) VALUES (?, 1, 2, ?)",
                (conv_id, "{bad"),
            )
        corrupt = persistence.get_conversation_tool_overrides(conv_id)
        store.set_tool_overrides(session.id, corrupt)

        screen._set_console_rail_preference(right_open=True)
        await _wait_for_tools_toggle_settled(pilot, screen)
        await pilot.click("#console-tools-section-toggle")
        section = screen.query_one("#console-tools-section", ConsoleToolsInspectorSection)
        await _until(
            pilot,
            lambda: section.snapshot.status in ("ready", "partial"),
            desc="corrupt inventory loaded",
        )

        reset_entered = threading.Event()
        reset_release = threading.Event()
        real_reset = persistence.reset_conversation_tool_overrides

        def gated_reset(conversation_id):
            reset_entered.set()
            reset_release.wait(timeout=3.0)
            return real_reset(conversation_id)

        monkeypatch.setattr(persistence, "reset_conversation_tool_overrides", gated_reset)

        section.post_message(section.ResetOverridesRequested())
        await _until(pilot, reset_entered.is_set, desc="reset DB worker entered")

        # Immediately toggle a tool before DB reset completes
        section.post_message(section.ToolToggleRequested("builtin:calculator"))
        await pilot.pause(0.02)
        reset_release.set()

        ctrl = screen.__dict__["_console_tools_state"].controller
        await _until(
            pilot,
            lambda: (
                ctrl.active_save_token is None
                and session.tool_overrides_durable_revision == 1
                and persistence.get_conversation_tool_overrides(conv_id).disabled_tools
                == frozenset({"builtin:calculator"})
            ),
            desc="reset followed by new valid override persisted and settled",
        )
        persisted = persistence.get_conversation_tool_overrides(conv_id)
        assert persisted.read_status is ToolOverrideReadStatus.VALID
        assert persisted.revision == 1
        assert session.tool_overrides_durable_revision == 1


@pytest.mark.asyncio
async def test_save_failure_retains_stricter_in_memory_override_and_retry_recovers(
    tmp_path, monkeypatch
):
    async with _console_pilot_with_temp_db(tmp_path, name="save_fail.sqlite") as (
        pilot,
        screen,
        store,
        session,
        _db,
        persistence,
        conv_id,
    ):
        screen._set_console_rail_preference(right_open=True)
        await _wait_for_tools_toggle_settled(pilot, screen)
        await pilot.click("#console-tools-section-toggle")
        section = screen.query_one("#console-tools-section", ConsoleToolsInspectorSection)
        await _until(
            pilot,
            lambda: section.snapshot.status in ("ready", "partial"),
            desc="Tools ready for save error test",
        )

        real_save = persistence.save_conversation_tool_overrides
        fail_state = {"fail": True}

        def flaky_save(**kwargs):
            if fail_state["fail"]:
                raise RuntimeError("disk full")
            return real_save(**kwargs)

        monkeypatch.setattr(persistence, "save_conversation_tool_overrides", flaky_save)

        section.post_message(section.ToolToggleRequested("builtin:calculator"))
        await _until(
            pilot,
            lambda: bool(section.snapshot.save_error),
            desc="save error surfaced",
        )
        assert "builtin:calculator" in session.tool_overrides.disabled_tools
        assert section.query_one("#console-tools-retry-save").display is True
        assert persistence.get_conversation_tool_overrides(conv_id).disabled_tools == frozenset()

        # Clear failure and retry
        fail_state["fail"] = False
        await _scroll_and_click_rail_control(
            pilot, screen, "#console-tools-retry-save"
        )
        await _until(
            pilot,
            lambda: (
                section.snapshot.save_error is None
                and persistence.get_conversation_tool_overrides(conv_id).disabled_tools
                == frozenset({"builtin:calculator"})
            ),
            desc="retry save recovered",
        )
        assert section.query_one("#console-tools-retry-save").display is False


@pytest.mark.asyncio
async def test_tool_details_modal_actions_and_active_subagents_and_tokenizer(
    tmp_path, monkeypatch
):
    from tldw_chatbook.UI.Console_Modules import console_spend_projection

    async with _console_pilot_with_temp_db(tmp_path, name="modal_wiring.sqlite") as (
        pilot,
        screen,
        store,
        session,
        _db,
        persistence,
        conv_id,
    ):
        # Provide active non-terminal subagent handle on bridge
        active_handle = FleetHandle(
            handle_id="sub-1",
            run_id="run-sub-1",
            agent="researcher",
            task="Research",
            status="running",
        )
        idle_snap = SimpleNamespace(
            status="idle",
            step=0,
            steps=(),
            subagents=(),
            turn_usage=None,
            run_id=None,
            error=None,
        )
        fake_bridge = SimpleNamespace(
            fleet_snapshot=lambda _cid: [active_handle],
            subagent_counts=lambda _cids: {},
            live_snapshot=lambda _cid: idle_snap,
            subagent_runs=lambda _cid: (),
            subagent_run=lambda _run_id: None,
            live_primary_run_id=lambda _cid: None,
            _db=None,
            _setup_started_at={},
            run_log_target_token=lambda _cid: 0,
            resume_marker_messages=lambda *_a, **_k: (),
        )
        monkeypatch.setattr(
            screen._agent, "_ensure_console_agent_bridge", lambda: fake_bridge
        )

        screen._set_console_rail_preference(right_open=True)
        await _wait_for_tools_toggle_settled(pilot, screen)
        await pilot.click("#console-tools-section-toggle")
        section = screen.query_one("#console-tools-section", ConsoleToolsInspectorSection)
        await _until(
            pilot,
            lambda: section.snapshot.status in ("ready", "partial"),
            desc="Tools ready for modal test",
        )

        # 1. Cold tokenizer -> tokenizer_fn is None; active subagents warning shown
        monkeypatch.setattr(
            console_spend_projection, "console_tokenizer_display_ready", lambda *a: False
        )
        section.post_message(section.ToolDetailsRequested("builtin:calculator"))
        modal = await _wait_for_details_modal(pilot, "#console-tool-details-toggle")
        assert modal._tokenizer_fn is None
        assert modal.query_one("#console-tool-details-subagents-warning").display is True
        await pilot.click("#console-tool-details-toggle")
        await _until(
            pilot,
            lambda: (
                pilot.app.screen is screen
                and persistence.get_conversation_tool_overrides(conv_id).disabled_tools
                == frozenset({"builtin:calculator"})
            ),
            desc="toggle from details modal saved",
        )

        # 2. Warm tokenizer -> tokenizer_fn provided; open_settings emits NavigateToScreen
        monkeypatch.setattr(
            console_spend_projection, "console_tokenizer_display_ready", lambda *a: True
        )
        nav_messages: list[NavigateToScreen] = []
        orig_post = screen.post_message

        def capture_post(msg):
            if isinstance(msg, NavigateToScreen):
                nav_messages.append(msg)
                return True
            return orig_post(msg)

        monkeypatch.setattr(screen, "post_message", capture_post)

        section.post_message(section.ToolDetailsRequested("builtin:calculator"))
        warm_modal = await _wait_for_details_modal(pilot, "#console-tool-details-settings")
        assert callable(warm_modal._tokenizer_fn)
        await pilot.click("#console-tool-details-settings")
        await _until(
            pilot,
            lambda: pilot.app.screen is screen and len(nav_messages) == 1,
            desc="open_settings navigation posted",
        )
        assert nav_messages[0].screen_name == TAB_SETTINGS
        assert nav_messages[0].screen_context == {"category": "tools"}

        # 3. Stale session switch guard: modal dismiss ignored if session switched mid-flight
        section.post_message(section.ToolDetailsRequested("builtin:get_current_datetime"))
        await _wait_for_details_modal(pilot, "#console-tool-details-toggle")
        second = store.create_session(title="Second")
        store.switch_session(second.id)
        await pilot.click("#console-tool-details-toggle")
        await _until(pilot, lambda: pilot.app.screen is screen, desc="modal closed")
        assert "builtin:get_current_datetime" not in second.tool_overrides.disabled_tools

        # 4. Orthogonal locked+disabled clear_override from details modal clears override cleanly
        store.switch_session(session.id)
        store.set_tool_overrides(
            session.id,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"local:fs_write"}),
                revision=session.tool_overrides.revision + 1,
                read_status=ToolOverrideReadStatus.VALID,
            ),
            expected_revision=session.tool_overrides.revision,
        )
        ctrl = screen.__dict__["_console_tools_state"].controller
        ctrl.land_gather(
            ctrl._gather_token,
            ConsoleToolInventorySnapshot(
                status="ready",
                surface_banner="Local: repo (ro) · Full",
                groups=(
                    ConsoleToolGroup(
                        group_id="local",
                        title="Workspace / Local",
                        items=(
                            ConsoleToolItem(
                                canonical_id="local:fs_write",
                                display_name="fs_write",
                                group_id="local",
                                source_label="Local",
                                session_disabled=True,
                                lock_reason=ToolLockReason.READ_ONLY_BINDING,
                                lock_detail="Workspace binding is read-only.",
                            ),
                        ),
                    ),
                ),
            ),
        )
        section.post_message(section.ToolDetailsRequested("local:fs_write"))
        await _wait_for_details_modal(pilot, "#console-tool-details-clear-override")
        await pilot.click("#console-tool-details-clear-override")
        await _until(
            pilot,
            lambda: (
                pilot.app.screen is screen
                and "local:fs_write" not in session.tool_overrides.disabled_tools
            ),
            desc="clear_override cleared session override for locked tool",
        )


@pytest.mark.asyncio
async def test_invalidation_triggers_refresh_turn_completion_and_rail_deferral(
    monkeypatch,
):
    from tldw_chatbook.UI.Console_Modules import tools_inspector_wiring

    gather_reasons: list[str] = []
    sample = ConsoleToolInventorySnapshot(
        status="ready",
        surface_banner="Private scratch · Full",
        groups=(
            ConsoleToolGroup(
                group_id="builtin",
                title="Builtin & App",
                items=(
                    ConsoleToolItem(
                        canonical_id="builtin:calculator",
                        display_name="calculator",
                        group_id="builtin",
                        source_label="Builtin",
                    ),
                ),
            ),
        ),
        active_count=1,
        toggleable_count=1,
    )

    try:
        async with make_console_pilot(size=(160, 45)) as pilot:
            screen = pilot.app.screen
            ctrl = tools_inspector_wiring.ensure_tools_controller(screen)
            orig_req = ctrl.request_refresh

            def spy_req(reason: str = "manual", *, force: bool = False):
                gather_reasons.append(f"{reason}:{force}")
                return orig_req(reason, force=force)

            monkeypatch.setattr(ctrl, "request_refresh", spy_req)

            async def fake_gather(**_kwargs):
                return sample

            monkeypatch.setattr(
                tools_inspector_wiring, "gather_console_tool_inventory", fake_gather
            )

            # Open rail + expand section
            screen._set_console_rail_preference(right_open=True)
            await _wait_for_tools_toggle_settled(pilot, screen)
            await pilot.click("#console-tools-section-toggle")
            await _until(pilot, lambda: ctrl.has_landed, desc="initial tools land")
            assert any(r.startswith("section_opened") for r in gather_reasons)

            # Explicit refresh uses force=True
            gather_reasons.clear()
            await _scroll_and_click_rail_control(
                pilot, screen, "#console-tools-refresh"
            )
            await _until(
                pilot,
                lambda: "explicit_refresh:True" in gather_reasons,
                desc="explicit refresh dispatched",
            )

            # Session switch triggers refresh
            gather_reasons.clear()
            store = screen._ensure_console_chat_store()
            other = store.create_session(title="Other")
            store.switch_session(other.id)
            screen._sync_console_rail_and_controls()
            await _until(
                pilot,
                lambda: any(r.startswith("session_changed") for r in gather_reasons),
                desc="session change refreshed Tools",
            )

            # Config / MCP change triggers refresh
            gather_reasons.clear()
            screen.app_instance.console_mcp_tool_count = 3
            screen._sync_console_rail_and_controls()
            await _until(
                pilot,
                lambda: any(
                    r.startswith("scope_changed") or r.startswith("config_changed")
                    for r in gather_reasons
                ),
                desc="MCP/config change refreshed Tools",
            )

            # Turn completion (STREAMING -> COMPLETED) triggers turn_completed
            gather_reasons.clear()
            chat_ctrl = screen._ensure_console_chat_controller()
            chat_ctrl._set_run_state(
                ConsoleRunState(ConsoleRunStatus.STREAMING, "Streaming")
            )
            screen._sync_console_rail_and_controls()
            chat_ctrl._set_run_state(
                ConsoleRunState(ConsoleRunStatus.COMPLETED, "Completed")
            )
            screen._sync_console_rail_and_controls()
            await _until(
                pilot,
                lambda: any(r.startswith("turn_completed") for r in gather_reasons),
                desc="turn completion refreshed Tools",
            )

            # Right rail collapse -> structural snapshot update defers rebuild until rail reopens
            section = screen.query_one(
                "#console-tools-section", ConsoleToolsInspectorSection
            )
            screen._set_console_rail_preference(right_open=False)
            await pilot.pause(0.05)
            rebuilds_before = section.recompose_count
            different_snap = ConsoleToolInventorySnapshot(
                status="ready",
                surface_banner="Local: ws · Full",
                groups=(
                    ConsoleToolGroup(
                        group_id="local",
                        title="Workspace / Local",
                        items=(
                            ConsoleToolItem(
                                canonical_id="local:fs_read",
                                display_name="fs_read",
                                group_id="local",
                                source_label="Local",
                            ),
                        ),
                    ),
                ),
                active_count=1,
                toggleable_count=1,
            )
            section.sync_state(different_snap)
            assert section._rail_rebuild_deferred is True
            assert section.recompose_count == rebuilds_before

            screen._set_console_rail_preference(right_open=True)
            await pilot.pause(0.05)
            assert section._rail_rebuild_deferred is False
            assert section.recompose_count > rebuilds_before

            # Covered (suspended) screen stays quiet; on_screen_resume refreshes on pop
            gather_reasons.clear()
            await pilot.app.push_screen(Screen())
            await pilot.pause(0.05)
            assert tools_inspector_wiring.is_tools_section_visible(screen) is False
            screen._sync_console_rail_and_controls()
            assert ctrl.request_refresh("suspended_probe") is None
            await pilot.app.pop_screen()
            await _until(
                pilot,
                lambda: any(r.startswith("screen_resume") for r in gather_reasons),
                desc="resume refreshed Tools",
            )
            await pilot.pause(0.05)

            # Out-of-band external override mutation (e.g. async hydration) still refreshes
            gather_reasons.clear()
            store = screen._ensure_console_chat_store()
            active_sess = next(
                s for s in store.sessions() if s.id == store.active_session_id
            )
            store.set_tool_overrides(
                active_sess.id,
                ConsoleSessionToolOverrides(
                    disabled_tools=frozenset({"builtin:calculator"}),
                    revision=active_sess.tool_overrides.revision + 1,
                    read_status=ToolOverrideReadStatus.VALID,
                ),
                expected_revision=active_sess.tool_overrides.revision,
            )
            screen._sync_console_rail_and_controls()
            await _until(
                pilot,
                lambda: any(r.startswith("scope_changed") for r in gather_reasons),
                desc="out-of-band override mutation still refreshes Tools",
            )
    finally:
        await drain_created_runtimes()
        drain_created_dirs()


def test_resolve_service_inputs_unwraps_local_and_remote_workspace_roots(
    tmp_path, monkeypatch
):
    from pathlib import PurePosixPath

    from tldw_chatbook.Agents.local_tool_provider import RunAdmittedWorkspaceRoot
    from tldw_chatbook.Chat import console_chat_controller
    from tldw_chatbook.Tools.remote_root_types import LocalRoot, RemoteRoot
    from tldw_chatbook.UI.Console_Modules import tools_inspector_wiring

    repo_dir = tmp_path / "my_repo"
    repo_dir.mkdir()
    local_auth = RunAdmittedWorkspaceRoot(
        workspace_id="ws-1",
        binding_id="b-local",
        alias="my_repo",
        root=LocalRoot(path=repo_dir),
        locator_fingerprint="fp-local",
        root_identity=(("my_repo", 0, 0, 0),),
        allow_write=True,
        guard=lambda _w: True,
    )
    remote_auth = RunAdmittedWorkspaceRoot(
        workspace_id="ws-1",
        binding_id="b-remote",
        alias="prod-web",
        root=RemoteRoot(
            alias="prod-web",
            canonical_locator="prod:/srv/www",
            root=PurePosixPath("/srv/www"),
            binding_id="b-remote",
        ),
        locator_fingerprint="fp-remote",
        root_identity=(),
        allow_write=False,
        guard=lambda _w: True,
    )

    session_stub = SimpleNamespace(workspace_id="ws-1", project_instruction_state=None)

    # 1. Mixed LocalRoot + RemoteRoot
    monkeypatch.setattr(
        console_chat_controller,
        "capture_run_admitted_workspace_roots",
        lambda **_k: (local_auth, remote_auth),
    )
    mixed = tools_inspector_wiring._resolve_service_inputs(
        app=None,
        session_copy=session_stub,
        registry=None,
        persona_svc=None,
        skills_svc=None,
    )
    assert mixed["admitted_roots"] == (str(repo_dir), "ssh://prod/srv/www")
    assert all("LocalRoot(" not in r and "RemoteRoot(" not in r for r in mixed["admitted_roots"])
    assert mixed["workspace_banner"] == "Local + SSH: 2 folders (rw)"
    assert mixed["any_write_binding"] is True

    # 2. Single LocalRoot
    monkeypatch.setattr(
        console_chat_controller,
        "capture_run_admitted_workspace_roots",
        lambda **_k: (local_auth,),
    )
    local_only = tools_inspector_wiring._resolve_service_inputs(
        app=None,
        session_copy=session_stub,
        registry=None,
        persona_svc=None,
        skills_svc=None,
    )
    assert local_only["admitted_roots"] == (str(repo_dir),)
    assert local_only["workspace_banner"] == "Local: my_repo (rw)"

    # 3. Single RemoteRoot (never mislabeled "Local: ...")
    monkeypatch.setattr(
        console_chat_controller,
        "capture_run_admitted_workspace_roots",
        lambda **_k: (remote_auth,),
    )
    remote_only = tools_inspector_wiring._resolve_service_inputs(
        app=None,
        session_copy=session_stub,
        registry=None,
        persona_svc=None,
        skills_svc=None,
    )
    assert remote_only["admitted_roots"] == ("ssh://prod/srv/www",)
    assert remote_only["workspace_banner"] == "SSH: prod-web (ro)"
    assert not remote_only["workspace_banner"].startswith("Local:")


@pytest.mark.asyncio
async def test_resolve_service_inputs_passes_runtime_flags_and_profile_availability(
    monkeypatch,
):
    from tldw_chatbook.Agents import agent_service as agent_service_module
    from tldw_chatbook.Agents.agent_models import RunBudget
    from tldw_chatbook.Chat import console_agent_bridge, console_chat_controller
    from tldw_chatbook.Chat.console_tool_inventory import (
        ToolLockReason,
        gather_console_tool_inventory,
    )
    from tldw_chatbook.UI.Console_Modules import tools_inspector_wiring

    monkeypatch.setattr(
        console_chat_controller,
        "capture_run_admitted_workspace_roots",
        lambda **_k: (),
    )
    session_stub = SimpleNamespace(
        id="sess-runtime",
        workspace_id="ws-1",
        ephemeral=False,
        project_instruction_state=None,
    )

    # 1. Disabled runtime gates + unavailable Personal Context lock tools accurately
    monkeypatch.setattr(
        console_agent_bridge,
        "console_run_budget",
        lambda: RunBudget(max_subagents=0),
    )
    monkeypatch.setattr(
        agent_service_module,
        "build_run_log_request_plan",
        lambda: SimpleNamespace(requested=False),
    )
    absent_profile_app = SimpleNamespace(
        get_personal_context_service=lambda: SimpleNamespace(
            status=lambda: SimpleNamespace(runtime_enabled=False, state="absent")
        )
    )
    disabled_inputs = tools_inspector_wiring._resolve_service_inputs(
        app=absent_profile_app,
        session_copy=session_stub,
        registry=None,
        persona_svc=None,
        skills_svc=None,
        ephemeral=False,
        library_allowed=False,
        direct_lib=False,
    )
    assert disabled_inputs["profile_provider_available"] is False
    flags_off = disabled_inputs["runtime_flags"]
    assert flags_off["spawn_subagent"] is False
    assert flags_off["fork_chat"] is False
    assert flags_off["search_run_log"] is False
    assert flags_off["report_to_supervisor"] is False
    assert flags_off["list_peer_agents"] is False

    snap_off = await gather_console_tool_inventory(
        app=absent_profile_app,
        session_id=session_stub.id,
        tools_config={"full_agent_tools_enabled": True},
        agent_tools_enabled=True,
        ephemeral=False,
        **disabled_inputs,
    )
    off_items = {
        it.canonical_id: it for g in snap_off.groups for it in g.items
    }
    assert off_items["runtime:spawn_subagent"].lock_reason is ToolLockReason.CONFIG_GATE_OFF
    assert off_items["runtime:fork_chat"].lock_reason is ToolLockReason.CONFIG_GATE_OFF
    assert off_items["runtime:search_run_log"].lock_reason is ToolLockReason.CONFIG_GATE_OFF
    assert off_items["personal-context:profile_get"].lock_reason is ToolLockReason.CONFIG_GATE_OFF

    # 2. Live ready Personal Context + active runtime gates unlock primary runtime/profile tools
    monkeypatch.setattr(
        console_agent_bridge,
        "console_run_budget",
        lambda: RunBudget(max_subagents=3),
    )
    monkeypatch.setattr(agent_service_module, "setting", lambda _k, _d=None: 2)
    monkeypatch.setattr(
        agent_service_module,
        "build_run_log_request_plan",
        lambda: SimpleNamespace(requested=True),
    )
    ready_profile_app = SimpleNamespace(
        get_personal_context_service=lambda: SimpleNamespace(
            status=lambda: SimpleNamespace(runtime_enabled=True, state="ready")
        )
    )
    live_ctrl = SimpleNamespace(
        worktree_confirmation_enabled=True,
        set_pending_chat_create=lambda *_a: None,
        complete_agent_chat_create=lambda *_a: None,
        set_pending_skill_script=lambda *_a: None,
        set_pending_skill_install=lambda *_a: None,
        _library_provider_factory=lambda *_a: None,
        _agent_bridge=None,
    )
    enabled_inputs = tools_inspector_wiring._resolve_service_inputs(
        app=ready_profile_app,
        session_copy=session_stub,
        registry=None,
        persona_svc=None,
        skills_svc=SimpleNamespace(),
        ephemeral=False,
        library_allowed=True,
        direct_lib=True,
        chat_ctrl=live_ctrl,
    )
    assert enabled_inputs["profile_provider_available"] is True
    flags_on = enabled_inputs["runtime_flags"]
    assert flags_on["spawn_subagent"] is True
    assert flags_on["wait_agents"] is True
    assert flags_on["merge_agent_worktree"] is True
    assert flags_on["fork_chat"] is True
    assert flags_on["new_chat"] is True
    assert flags_on["install_skill"] is True
    assert flags_on["prepare_managed_skill_promotion"] is True
    assert flags_on["search_run_log"] is True
    assert flags_on["report_to_supervisor"] is False
    assert flags_on["list_peer_agents"] is False

    snap_on = await gather_console_tool_inventory(
        app=ready_profile_app,
        session_id=session_stub.id,
        tools_config={"full_agent_tools_enabled": True},
        agent_tools_enabled=True,
        ephemeral=False,
        **enabled_inputs,
    )
    on_items = {it.canonical_id: it for g in snap_on.groups for it in g.items}
    assert on_items["personal-context:profile_get"].lock_reason is None
    assert on_items["runtime:spawn_subagent"].lock_reason is None
    assert on_items["runtime:fork_chat"].lock_reason is None
    assert on_items["runtime:search_run_log"].lock_reason is None
    assert on_items["runtime:report_to_supervisor"].lock_reason is ToolLockReason.CONFIG_GATE_OFF


def test_handle_reset_overrides_requested_ignores_stale_revision_conflict():
    from tldw_chatbook.Chat.console_tool_overrides import ToolOverrideConflictError
    from tldw_chatbook.UI.Console_Modules import tools_inspector_wiring

    sess = SimpleNamespace(
        id="s-stale",
        incarnation_id="inc-1",
        conversation_binding_revision=0,
        persisted_conversation_id=None,
        tool_overrides=ConsoleSessionToolOverrides(
            read_status=ToolOverrideReadStatus.CORRUPT,
            revision=2,
            error_detail="bad",
        ),
    )

    def _raise_conflict(*_args, **_kwargs):
        raise ToolOverrideConflictError("tool_override_session_revision_conflict")

    store_stub = SimpleNamespace(
        active_session_id="s-stale",
        sessions=lambda: [sess],
        reset_tool_overrides=_raise_conflict,
        set_tool_overrides=_raise_conflict,
    )

    class _FakeScreen:
        _console_chat_store = store_stub
        app_instance = None

        def query(self, *_args):
            return []

    screen = _FakeScreen()
    tools_inspector_wiring.handle_reset_overrides_requested(screen)
    state = screen.__dict__[tools_inspector_wiring._STATE_ATTR]
    assert state.corrupt_reset_pending == set()


def test_dispatch_save_settles_when_run_worker_unavailable():
    from tldw_chatbook.UI.Console_Modules import tools_inspector_wiring

    sess = SimpleNamespace(
        id="s-noworker",
        incarnation_id="inc-1",
        conversation_binding_revision=0,
        persisted_conversation_id="conv-1",
        tool_overrides=ConsoleSessionToolOverrides(),
        tool_overrides_durable_revision=0,
    )
    store_stub = SimpleNamespace(
        active_session_id="s-noworker",
        sessions=lambda: [sess],
        persistence=SimpleNamespace(
            save_conversation_tool_overrides=lambda **_kw: ConsoleSessionToolOverrides(),
        ),
    )

    class _NoWorkerScreen:
        _console_chat_store = store_stub
        app_instance = None

        def query(self, *_args):
            return []

    screen = _NoWorkerScreen()
    ctrl = tools_inspector_wiring.ensure_tools_controller(screen)
    updated = ConsoleSessionToolOverrides(
        disabled_tools=frozenset({"builtin:calculator"}),
        revision=1,
        read_status=ToolOverrideReadStatus.VALID,
    )
    ctrl.apply_local_override(updated)
    assert ctrl.active_save_token is None
    assert ctrl._last_save_error == "Tool override persistence worker unavailable."


def test_special_tool_session_refusal_ignores_ordinary_tool_names():
    from tldw_chatbook.Agents.agent_models import (
        AgentConfig,
        special_tool_session_refusal,
    )

    cfg = AgentConfig(
        model="test-model",
        system_prompt="test",
        disabled_runtime_tools=frozenset({"calculator", "spawn_subagent"}),
    )
    assert special_tool_session_refusal("calculator", cfg) is None
    refused = special_tool_session_refusal("spawn_subagent", cfg)
    assert refused is not None
    assert refused.ok is False


@pytest.mark.asyncio
async def test_failed_save_banner_survives_session_switch_and_conflict_retry_recovers(
    tmp_path, monkeypatch
):
    async with _console_pilot_with_temp_db(tmp_path, name="conflict_retry.sqlite") as (
        pilot,
        screen,
        store,
        session,
        _db,
        persistence,
        conv_id,
    ):
        screen._set_console_rail_preference(right_open=True)
        await _wait_for_tools_toggle_settled(pilot, screen)
        await pilot.click("#console-tools-section-toggle")
        section = screen.query_one("#console-tools-section", ConsoleToolsInspectorSection)
        await _until(
            pilot,
            lambda: section.snapshot.status in ("ready", "partial"),
            desc="initial inventory loaded",
        )

        # Simulate external writer advancing SQLite revision from 0 -> 1.
        persistence.save_conversation_tool_overrides(
            conversation_id=conv_id,
            expected_revision=0,
            value=ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"builtin:datetime"}),
                revision=1,
                read_status=ToolOverrideReadStatus.VALID,
            ),
        )

        # User toggles calculator while session still thinks durable_revision == 0 -> CAS conflict.
        section.post_message(section.ToolToggleRequested("builtin:calculator"))
        await _until(
            pilot,
            lambda: section.snapshot.save_error is not None,
            desc="CAS conflict surfaces retry banner",
        )
        assert "Retry save" in (section.snapshot.save_error or "")
        assert session.tool_overrides_durable_revision == 1

        # Switch to a second session and back: unsaved retry banner must be restored.
        other = store.create_session(title="Other")
        store.switch_session(other.id)
        screen._sync_console_rail_and_controls()
        await pilot.pause(0.05)

        store.switch_session(session.id)
        screen._sync_console_rail_and_controls()
        await _until(
            pilot,
            lambda: (
                section.snapshot.status in ("ready", "partial")
                and section.snapshot.save_error is not None
            ),
            desc="returning to session restores unsaved retry banner",
        )

        # Clicking Retry save now uses refreshed durable_revision == 1 and succeeds.
        section.post_message(section.RetrySaveRequested())
        ctrl = screen.__dict__["_console_tools_state"].controller
        await _until(
            pilot,
            lambda: (
                ctrl.active_save_token is None
                and section.snapshot.save_error is None
                and session.tool_overrides_durable_revision == 2
            ),
            desc="Retry save succeeds against refreshed revision",
        )
        persisted = persistence.get_conversation_tool_overrides(conv_id)
        assert persisted.revision == 2
        assert persisted.disabled_tools == frozenset({"builtin:calculator"})
        assert session.tool_overrides_persisted_revision == session.tool_overrides.revision
        assert session.tool_overrides_durable_revision == 2

        # Switching away and back AFTER Retry save succeeds must NOT resurrect
        # a phantom unsaved-retry banner even though durable_revision (2) != overrides.revision (1).
        store.switch_session(other.id)
        screen._sync_console_rail_and_controls()
        await pilot.pause(0.05)

        store.switch_session(session.id)
        screen._sync_console_rail_and_controls()
        await _until(
            pilot,
            lambda: section.snapshot.status in ("ready", "partial"),
            desc="returning after retry save settles cleanly",
        )
        assert section.snapshot.save_error is None


@pytest.mark.asyncio
async def test_healthy_reset_uses_cas_and_corrupt_reset_switch_stays_clean(tmp_path):
    async with _console_pilot_with_temp_db(tmp_path, name="reset_cas.sqlite") as (
        pilot,
        screen,
        store,
        session,
        _db,
        persistence,
        conv_id,
    ):
        screen._set_console_rail_preference(right_open=True)
        await _wait_for_tools_toggle_settled(pilot, screen)
        await pilot.click("#console-tools-section-toggle")
        section = screen.query_one("#console-tools-section", ConsoleToolsInspectorSection)
        await _until(
            pilot,
            lambda: section.snapshot.status in ("ready", "partial"),
            desc="initial inventory loaded",
        )

        # Save one disabled tool normally (durable rev 0 -> 1).
        section.post_message(section.ToolToggleRequested("builtin:calculator"))
        ctrl = screen.__dict__["_console_tools_state"].controller
        await _until(
            pilot,
            lambda: (
                ctrl.active_save_token is None
                and session.tool_overrides_durable_revision == 1
            ),
            desc="first toggle persisted",
        )

        # External writer advances SQLite revision 1 -> 2 behind our back.
        persistence.save_conversation_tool_overrides(
            conversation_id=conv_id,
            expected_revision=1,
            value=ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"builtin:datetime"}),
                revision=2,
                read_status=ToolOverrideReadStatus.VALID,
            ),
        )

        # Clicking normal Reset on a healthy VALID session must go through CAS and surface conflict
        # rather than silently deleting the concurrent external update.
        section.post_message(section.ResetOverridesRequested())
        await _until(
            pilot,
            lambda: section.snapshot.save_error is not None,
            desc="healthy reset detects concurrent CAS conflict",
        )
        assert "Retry save" in (section.snapshot.save_error or "")
        assert session.tool_overrides_durable_revision == 2
        external_row = persistence.get_conversation_tool_overrides(conv_id)
        assert external_row.revision == 2
        assert external_row.disabled_tools == frozenset({"builtin:datetime"})

        # Retrying the healthy reset now succeeds via CAS (revision 2 -> 3, empty disabled set).
        section.post_message(section.RetrySaveRequested())
        await _until(
            pilot,
            lambda: (
                ctrl.active_save_token is None
                and section.snapshot.save_error is None
                and session.tool_overrides_durable_revision == 3
            ),
            desc="retried healthy reset saves via CAS",
        )
        after_reset = persistence.get_conversation_tool_overrides(conv_id)
        assert after_reset.revision == 3
        assert after_reset.disabled_tools == frozenset()

        # Switching away and back must show no phantom unsaved banner.
        other = store.create_session(title="Other")
        store.switch_session(other.id)
        screen._sync_console_rail_and_controls()
        await pilot.pause(0.05)

        store.switch_session(session.id)
        screen._sync_console_rail_and_controls()
        await _until(
            pilot,
            lambda: section.snapshot.status in ("ready", "partial"),
            desc="returning after healthy CAS reset stays clean",
        )
        assert section.snapshot.save_error is None


@pytest.mark.asyncio
async def test_session_switch_mid_save_flushes_coalesced_followup_toggle(tmp_path):
    import threading

    async with _console_pilot_with_temp_db(tmp_path, name="mid_save_switch.sqlite") as (
        pilot,
        screen,
        store,
        session,
        _db,
        persistence,
        conv_id,
    ):
        screen._set_console_rail_preference(right_open=True)
        await _wait_for_tools_toggle_settled(pilot, screen)
        await pilot.click("#console-tools-section-toggle")
        section = screen.query_one("#console-tools-section", ConsoleToolsInspectorSection)
        await _until(
            pilot,
            lambda: section.snapshot.status in ("ready", "partial"),
            desc="initial inventory loaded",
        )

        # Hold the first DB save briefly so a second toggle queues and a session switch happens mid-flight.
        first_entered = threading.Event()
        release_first = threading.Event()
        orig_save = persistence.save_conversation_tool_overrides
        call_count = 0

        def _gated_save(*, conversation_id, expected_revision, value):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                first_entered.set()
                release_first.wait(timeout=5.0)
            return orig_save(
                conversation_id=conversation_id,
                expected_revision=expected_revision,
                value=value,
            )

        persistence.save_conversation_tool_overrides = _gated_save

        try:
            # Toggle 1 starts in-flight save; wait until it enters the worker thread.
            section.post_message(section.ToolToggleRequested("builtin:calculator"))
            await _until(pilot, first_entered.is_set, desc="first save in flight")

            # Toggle 2 coalesces while save #1 is in flight.
            section.post_message(section.ToolToggleRequested("builtin:datetime"))
            await _until(
                pilot,
                lambda: session.tool_overrides.disabled_tools
                == frozenset({"builtin:calculator", "builtin:datetime"}),
                desc="second toggle applied in memory",
            )

            # Switch away to another session BEFORE save #1 completes.
            other = store.create_session(title="Other")
            store.switch_session(other.id)
            screen._sync_console_rail_and_controls()
            await pilot.pause(0.05)

            # Release save #1; detached follow-up save must flush Toggle 2 to SQLite.
            release_first.set()
            await _until(
                pilot,
                lambda: (
                    session.tool_overrides_persisted_revision
                    == session.tool_overrides.revision
                    and persistence.get_conversation_tool_overrides(conv_id).disabled_tools
                    == frozenset({"builtin:calculator", "builtin:datetime"})
                ),
                desc="coalesced second toggle persisted after mid-save session switch",
            )
        finally:
            release_first.set()

        # Switch back: no unsaved banner and both toggles remain persisted.
        store.switch_session(session.id)
        screen._sync_console_rail_and_controls()
        await _until(
            pilot,
            lambda: section.snapshot.status in ("ready", "partial"),
            desc="returning to session after detached follow-up stays clean",
        )
        assert section.snapshot.save_error is None
        assert persistence.get_conversation_tool_overrides(conv_id).disabled_tools == frozenset(
            {"builtin:calculator", "builtin:datetime"}
        )


@pytest.mark.asyncio
async def test_switch_back_mid_save_serializes_followup_toggle_without_cas_conflict(
    tmp_path,
):
    import threading

    async with _console_pilot_with_temp_db(tmp_path, name="switch_back_serialize.sqlite") as (
        pilot,
        screen,
        store,
        session,
        _db,
        persistence,
        conv_id,
    ):
        screen._set_console_rail_preference(right_open=True)
        await _wait_for_tools_toggle_settled(pilot, screen)
        await pilot.click("#console-tools-section-toggle")
        section = screen.query_one("#console-tools-section", ConsoleToolsInspectorSection)
        await _until(
            pilot,
            lambda: section.snapshot.status in ("ready", "partial"),
            desc="initial inventory loaded",
        )

        first_entered = threading.Event()
        release_first = threading.Event()
        orig_save = persistence.save_conversation_tool_overrides
        active_calls = 0
        max_concurrent = 0
        lock = threading.Lock()
        calls = 0

        def _serialized_probe(*, conversation_id, expected_revision, value):
            nonlocal active_calls, max_concurrent, calls
            with lock:
                calls += 1
                this_call = calls
                active_calls += 1
                max_concurrent = max(max_concurrent, active_calls)
            try:
                if this_call == 1:
                    first_entered.set()
                    release_first.wait(timeout=5.0)
                return orig_save(
                    conversation_id=conversation_id,
                    expected_revision=expected_revision,
                    value=value,
                )
            finally:
                with lock:
                    active_calls -= 1

        persistence.save_conversation_tool_overrides = _serialized_probe
        try:
            section.post_message(section.ToolToggleRequested("builtin:calculator"))
            await _until(pilot, first_entered.is_set, desc="first save in flight")

            # Switch away and immediately switch back while save #1 is still running.
            other = store.create_session(title="Other")
            store.switch_session(other.id)
            screen._sync_console_rail_and_controls()
            await pilot.pause(0.05)

            store.switch_session(session.id)
            screen._sync_console_rail_and_controls()
            await _until(
                pilot,
                lambda: section.snapshot.status in ("ready", "partial"),
                desc="returned to session while save #1 is still active",
            )

            # Toggle a second tool while save #1 is still in flight; must queue rather than race.
            section.post_message(section.ToolToggleRequested("builtin:datetime"))
            await _until(
                pilot,
                lambda: session.tool_overrides.disabled_tools
                == frozenset({"builtin:calculator", "builtin:datetime"}),
                desc="second toggle applied after return",
            )
            await pilot.pause(0.05)
            assert max_concurrent == 1

            release_first.set()
            await _until(
                pilot,
                lambda: (
                    session.tool_overrides_persisted_revision
                    == session.tool_overrides.revision
                    and persistence.get_conversation_tool_overrides(conv_id).disabled_tools
                    == frozenset({"builtin:calculator", "builtin:datetime"})
                ),
                desc="both toggles persisted sequentially without conflict",
            )
        finally:
            release_first.set()

        assert max_concurrent == 1
        assert section.snapshot.save_error is None


@pytest.mark.asyncio
async def test_detached_save_failure_after_return_and_gather_paints_retry_banner(
    tmp_path,
):
    import threading

    async with _console_pilot_with_temp_db(tmp_path, name="detached_fail_banner.sqlite") as (
        pilot,
        screen,
        store,
        session,
        _db,
        persistence,
        _conv_id,
    ):
        screen._set_console_rail_preference(right_open=True)
        await _wait_for_tools_toggle_settled(pilot, screen)
        await pilot.click("#console-tools-section-toggle")
        section = screen.query_one("#console-tools-section", ConsoleToolsInspectorSection)
        await _until(
            pilot,
            lambda: section.snapshot.status in ("ready", "partial"),
            desc="initial inventory loaded",
        )

        entered = threading.Event()
        release = threading.Event()

        def _failing_save(*, conversation_id, expected_revision, value):
            del conversation_id, expected_revision, value
            entered.set()
            release.wait(timeout=5.0)
            raise RuntimeError("disk temporarily unavailable")

        persistence.save_conversation_tool_overrides = _failing_save
        try:
            section.post_message(section.ToolToggleRequested("builtin:calculator"))
            await _until(pilot, entered.is_set, desc="failing save in flight")

            # Switch away and return so gather lands BEFORE the detached save fails.
            other = store.create_session(title="Other")
            store.switch_session(other.id)
            screen._sync_console_rail_and_controls()
            await pilot.pause(0.05)

            store.switch_session(session.id)
            screen._sync_console_rail_and_controls()
            await _until(
                pilot,
                lambda: section.snapshot.status in ("ready", "partial"),
                desc="gather landed after returning to session",
            )
            assert section.snapshot.save_error is None

            # Now let the detached save fail; Retry banner must paint on the landed snapshot.
            release.set()
            await _until(
                pilot,
                lambda: section.snapshot.save_error is not None,
                desc="detached save failure updates landed snapshot with error banner",
            )
        finally:
            release.set()

        assert "disk temporarily unavailable" in (section.snapshot.save_error or "")


_LIVE = SimpleNamespace(archived=False)
_ARCHIVED_COPY = (
    "This workspace is archived. Restore it in Settings ▸ Workspaces to use "
    "its folders."
)
_MISSING_COPY = "This workspace no longer exists, so it has no folders."
_UNREADABLE_COPY = "Couldn't read this workspace's folders. Try again."


def _lock_registry(workspace, active_id=None):
    def get_workspace(_workspace_id):
        if isinstance(workspace, Exception):
            raise workspace
        return workspace

    active = SimpleNamespace(workspace_id=active_id) if active_id else None
    return SimpleNamespace(
        get_workspace=get_workspace, get_active_workspace=lambda: active
    )


@pytest.mark.parametrize(
    ("lock_reason", "workspace_id", "registry", "context", "notice"),
    [
        (
            ToolLockReason.READ_ONLY_BINDING,
            "ws-a",
            _lock_registry(_LIVE),
            {"category": "workspaces", "workspace_id": "ws-a", "focus": "allow_write"},
            None,
        ),
        (
            ToolLockReason.NO_ADMITTED_ROOTS,
            "ws-a",
            _lock_registry(_LIVE),
            {"category": "workspaces", "workspace_id": "ws-a", "focus": "add_folder"},
            None,
        ),
        (ToolLockReason.KILL_SWITCH, "ws-a", None, {"category": "tools"}, None),
        # The Default workspace takes no folders: land on Create workspace.
        (
            ToolLockReason.NO_ADMITTED_ROOTS,
            "workspace-default",
            _lock_registry(_LIVE),
            {"category": "workspaces", "focus": "create_workspace"},
            None,
        ),
        (
            ToolLockReason.NO_ADMITTED_ROOTS,
            None,
            _lock_registry(_LIVE, active_id="workspace-default"),
            {"category": "workspaces", "focus": "create_workspace"},
            None,
        ),
        # A Console session's own Default spelling is "global" (the store's
        # default), not "workspace-default": still Create workspace, never
        # "no longer exists", even with a named workspace active.
        (
            ToolLockReason.NO_ADMITTED_ROOTS,
            "global",
            _lock_registry(None, active_id="ws-b"),
            {"category": "workspaces", "focus": "create_workspace"},
            None,
        ),
        # No session yet: the chat belongs to the active workspace.
        (
            ToolLockReason.NO_ADMITTED_ROOTS,
            None,
            _lock_registry(_LIVE, active_id="ws-b"),
            {"category": "workspaces", "workspace_id": "ws-b", "focus": "add_folder"},
            None,
        ),
        # Settings cannot add a folder to these: say why and stay put.
        (
            ToolLockReason.NO_ADMITTED_ROOTS,
            "ws-a",
            _lock_registry(SimpleNamespace(archived=True)),
            None,
            _ARCHIVED_COPY,
        ),
        (
            ToolLockReason.READ_ONLY_BINDING,
            "ws-a",
            _lock_registry(None),
            None,
            _MISSING_COPY,
        ),
        (
            ToolLockReason.READ_ONLY_BINDING,
            "ws-a",
            _lock_registry(OSError("disk")),
            None,
            _UNREADABLE_COPY,
        ),
    ],
    ids=[
        "read-only",
        "no-folder",
        "kill-switch",
        "default",
        "no-session-default-active",
        "global-session",
        "no-session-named-active",
        "archived",
        "missing",
        "unreadable",
    ],
)
def test_workspace_folder_lock_settings_button_opens_that_workspace(
    monkeypatch, lock_reason, workspace_id, registry, context, notice
):
    """TASK-47862: a folder lock's Settings button lands on the fixing control,
    and only where Settings can fix it."""
    from tldw_chatbook.Chat.console_tool_inventory import (
        NO_FOLDER_LOCK_DETAIL,
        READ_ONLY_LOCK_DETAIL,
    )
    from tldw_chatbook.UI.Console_Modules import tools_inspector_wiring as wiring
    from tldw_chatbook.Widgets.Console.console_tool_details_modal import (
        ToolDetailsModalResult,
    )

    assert "Allow write" in READ_ONLY_LOCK_DETAIL
    assert "Settings ▸ Workspaces" in READ_ONLY_LOCK_DETAIL
    assert "Settings ▸ Workspaces" in NO_FOLDER_LOCK_DETAIL
    assert "named workspace" in NO_FOLDER_LOCK_DETAIL  # true for Default chats too
    item = ConsoleToolItem(
        canonical_id="local:fs_write",
        display_name="fs_write",
        group_id="local",
        source_label="Local",
        lock_reason=lock_reason,
    )
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession

    session = ConsoleChatSession(workspace_id=workspace_id) if workspace_id else None
    monkeypatch.setattr(
        wiring, "ensure_tools_controller", lambda _s: SimpleNamespace(snapshot=None)
    )
    monkeypatch.setattr(wiring, "_find_tool_item", lambda _snap, _cid: item)
    monkeypatch.setattr(wiring, "_is_active_console_screen", lambda _s: True)
    monkeypatch.setattr(
        wiring, "_active_session_and_store", lambda _s, **_k: (None, session)
    )
    monkeypatch.setattr(wiring, "active_subagents_warning", lambda _s: None)
    monkeypatch.setattr(wiring, "warm_tokenizer_fn", lambda _s: None)
    pushed: list[tuple[object, object]] = []
    posted: list[object] = []
    notices: list[str] = []
    screen = SimpleNamespace(
        app=SimpleNamespace(push_screen=lambda modal, callback: pushed.append((modal, callback))),
        app_instance=SimpleNamespace(
            workspace_registry_service=registry,
            notify=lambda text, **_kw: notices.append(text),
        ),
        post_message=posted.append,
    )

    wiring.handle_tool_details_requested(screen, "local:fs_write")
    _modal, callback = pushed[0]
    callback(ToolDetailsModalResult(action="open_settings", canonical_id="local:fs_write"))

    assert notices == ([notice] if notice else [])
    assert [(m.screen_name, m.screen_context) for m in posted] == (
        [(TAB_SETTINGS, context)] if context else []
    )


@pytest.mark.parametrize(
    ("workspace_id", "context"),
    [
        ("ws-a", None),
        (None, {"category": "workspaces", "focus": "create_workspace"}),
    ],
)
def test_folder_lock_settings_button_without_an_app_instance_does_not_raise(
    monkeypatch, workspace_id, context
):
    """The dismiss callback must not raise when the screen has no app_instance."""
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession
    from tldw_chatbook.UI.Console_Modules import tools_inspector_wiring as wiring
    from tldw_chatbook.Widgets.Console.console_tool_details_modal import (
        ToolDetailsModalResult,
    )

    item = ConsoleToolItem(
        canonical_id="local:fs_write",
        display_name="fs_write",
        group_id="local",
        source_label="Local",
        lock_reason=ToolLockReason.NO_ADMITTED_ROOTS,
    )
    session = ConsoleChatSession(workspace_id=workspace_id) if workspace_id else None
    monkeypatch.setattr(
        wiring, "ensure_tools_controller", lambda _s: SimpleNamespace(snapshot=None)
    )
    monkeypatch.setattr(wiring, "_find_tool_item", lambda _snap, _cid: item)
    monkeypatch.setattr(wiring, "_is_active_console_screen", lambda _s: True)
    monkeypatch.setattr(
        wiring, "_active_session_and_store", lambda _s, **_k: (None, session)
    )
    monkeypatch.setattr(wiring, "active_subagents_warning", lambda _s: None)
    monkeypatch.setattr(wiring, "warm_tokenizer_fn", lambda _s: None)
    pushed: list[tuple[object, object]] = []
    posted: list[object] = []
    screen = SimpleNamespace(
        app=SimpleNamespace(push_screen=lambda modal, callback: pushed.append((modal, callback))),
        post_message=posted.append,
    )

    wiring.handle_tool_details_requested(screen, "local:fs_write")
    _modal, callback = pushed[0]
    callback(ToolDetailsModalResult(action="open_settings", canonical_id="local:fs_write"))

    assert [m.screen_context for m in posted] == ([context] if context else [])
