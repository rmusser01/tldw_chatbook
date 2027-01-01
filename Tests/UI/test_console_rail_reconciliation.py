"""Atomic allocation contracts for the mounted Console Context rail."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from types import MethodType, SimpleNamespace
from typing import ClassVar

import pytest
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.events import Click, MouseDown, MouseScrollDown, MouseScrollUp, MouseUp
from textual.widget import Widget
from textual.widgets import Button, Static

from Tests.UI.console_rail_section_helpers import _wait_for_console_quiet
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from Tests.UI.test_console_native_chat_flow import (
    _configure_native_ready_console,
    _sync_console_control_bar_now,
)
from Tests.UI.test_console_workspace_context_rail import _hold_workspace_state
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Chat.console_display_state import (
    ConsoleDisplayRow,
)
from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch
from tldw_chatbook.Chat.console_rail_state import ConsoleRailState
from tldw_chatbook.Chat.console_session_settings import ConsoleSettingsSummaryState
# The credential poll looks these up at call time (chat_screen.py), so the
# pending-work pin test replaces them on the module.
from tldw_chatbook.LLM_Calls import anthropic_subscription
from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail
from tldw_chatbook.UI.Console_Modules.rail_section_layout import outer_hint_required
from tldw_chatbook.UI.Console_Modules.right_rail import ConsoleInspectorRail
from tldw_chatbook.Widgets.Console.console_bounded_section import (
    ConsoleBoundedSection,
)
from tldw_chatbook.Widgets.Console.console_run_inspector import ConsoleRunInspector
from tldw_chatbook.Widgets.Console.console_settings_summary import (
    ConsoleSettingsSummary,
)
from tldw_chatbook.Widgets.Console.console_workspace_tree import (
    ConsoleWorkspaceTree,
    WorkspaceTreeExpansionChanged,
    WorkspaceTreeFocusRecoveryRequested,
    WorkspaceTreeStarRequested,
)

from tldw_chatbook.Widgets.Console.console_staged_context import (
    ConsoleStagedContextTray,
)
from tldw_chatbook.Widgets.recompose_capture_guard import RecomposeCaptureGuard
from tldw_chatbook.Workspaces.conversation_browser_state import (
    build_console_conversation_browser_state,
    console_rail_section_height_budget,
)
from tldw_chatbook.Workspaces.display_state import ConsoleWorkspaceContextState
from tldw_chatbook.Workspaces.workspace_tree_state import (
    WorkspaceTreeConversation,
    WorkspaceTreeWorkspace,
)

pytestmark = pytest.mark.bootstrap_profile


SECTION_IDS = (
    "workspace",
    "conversations",
    "character",
    "model",
    "agent",
    "details",
)
LOCAL_HINT = "▼ more — scroll"
#: TASK-23195 made the outer hint name the sections below the fold instead
#: of saying only "more sections", so its exact text is now a function of
#: which sections are hidden and how wide the rail is. These tests are about
#: WHEN the hint shows, not what it says, so they assert the marker.
OUTER_HINT_MARKER = "▼"


def _shows_outer_hint(text: object) -> bool:
    """Return whether a rendered outer-hint slot is showing a hint."""
    rendered = str(text).strip()
    return bool(rendered) and rendered.startswith(OUTER_HINT_MARKER)


SCHEDULER_CALLBACK_LIMIT = 4


def _drain_scheduler_callbacks(
    callbacks: list[tuple[Callable[..., None], tuple[object, ...]]],
) -> None:
    """Run one expected scheduler generation without permitting a test hang."""

    for _ in range(SCHEDULER_CALLBACK_LIMIT):
        if not callbacks:
            return
        callback, args = callbacks.pop(0)
        callback(*args)


def _contains_widget_reference(value: object) -> bool:
    """Return whether queued state recursively retains a Textual widget."""

    if isinstance(value, Widget):
        return True
    if isinstance(value, dict):
        return any(
            _contains_widget_reference(item) for pair in value.items() for item in pair
        )
    if isinstance(value, (tuple, list, set)):
        return any(_contains_widget_reference(item) for item in value)
    dataclass_fields = getattr(value, "__dataclass_fields__", None)
    if dataclass_fields is not None:
        return any(
            _contains_widget_reference(getattr(value, name))
            for name in dataclass_fields
        )
    return False


def _workspace_state() -> ConsoleWorkspaceContextState:
    return ConsoleWorkspaceContextState(
        heading="Context",
        workspace_label="Workspace: Default",
        authority_label="Authority: local",
        sync_label="Sync: ready",
        runtime_label="Runtime: local",
        conversation_rows=(),
        conversation_empty_copy="No conversations yet.",
        conversation_browser=build_console_conversation_browser_state(
            rows=(), active_workspace_id=None
        ),
        change_workspace_enabled=False,
        change_workspace_recovery="",
        new_conversation_enabled=False,
        new_conversation_recovery="",
        recovery_copy="",
    )


def _all_open_rail_state() -> ConsoleRailState:
    return ConsoleRailState(
        left_open=True,
        right_open=False,
        preferred_left_open=True,
        preferred_right_open=False,
        workspace_open=True,
        conversations_open=True,
        model_open=True,
        agent_open=True,
        details_open=True,
        character_open=True,
    )


class _RailHarness(ConsolidatedCSSApp):
    CSS_PATH: ClassVar[list[str]] = [str(path) for path in APP_STYLESHEETS]

    CSS = """
    Screen {
        layout: vertical;
    }

    ConsoleLeftRail {
        width: 40;
        height: 100%;
        min-height: 0;
    }

    .console-rail-header {
        height: 1;
        min-height: 1;
    }

    #console-left-rail-body {
        height: 1fr;
        min-height: 0;
        overflow-y: auto;
    }

    .console-rail-section-header {
        height: 2;
        min-height: 2;
    }

    .console-rail-section-body,
    ConsoleBoundedSection,
    .console-bounded-section-viewport {
        height: auto;
        min-height: 0;
    }

    .console-bounded-section-viewport {
        overflow-y: auto;
    }

    .console-bounded-section-hint,
    #console-left-rail-outer-hint {
        display: none;
        height: 1;
        min-height: 1;
    }
    """

    def __init__(
        self,
        *,
        show_character: bool = True,
        workspace_state: ConsoleWorkspaceContextState | None = None,
        workspace_tree_expanded_ids: frozenset[str] | None = None,
        expansion_preferences_changed: Callable[[frozenset[str]], None] | None = None,
    ) -> None:
        super().__init__()
        self.show_character = show_character
        self.workspace_state = workspace_state or _workspace_state()
        self.workspace_tree_expanded_ids = workspace_tree_expanded_ids
        self.expansion_preferences_changed = expansion_preferences_changed
        self.section_toggles: list[str] = []
        self.star_requests: list[WorkspaceTreeStarRequested] = []
        self.expansion_requests: list[WorkspaceTreeExpansionChanged] = []

    def build_rail(self) -> ConsoleLeftRail:
        return ConsoleLeftRail(
            rail_state=_all_open_rail_state(),
            workspace_context_state=self.workspace_state,
            workspace_tree_expanded_ids=self.workspace_tree_expanded_ids,
            workspace_tree_expansion_preferences_changed=(
                self.expansion_preferences_changed
            ),
            settings_summary_state=ConsoleSettingsSummaryState(
                model_row="Model: test",
                context_row="Context: 0",
                sampling_row="T 0.7 · max_tokens 100",
                identity_row="Identity: character",
            ),
            system_line_text="System: none",
            system_line_dim=True,
            fleet_line="2 agents running",
            agent_status_line="Running",
            agent_steps_text="one\ntwo\nthree",
            agent_drilldown_active=False,
            agent_full_log_available=False,
            show_character_section=self.show_character,
            character_avatar_widget_builder=(
                lambda _box=None, **_kwargs: Static("avatar")
            ),
            character_avatar_name="Samira",
        )

    def compose(self) -> ComposeResult:
        yield self.build_rail()

    def on_console_left_rail_section_toggled(
        self, event: ConsoleLeftRail.SectionToggled
    ) -> None:
        self.section_toggles.append(event.section_id)
        self.query_one(ConsoleLeftRail).apply_section_open(
            event.section_id,
            event.opened,
        )

    def on_workspace_tree_star_requested(
        self, event: WorkspaceTreeStarRequested
    ) -> None:
        self.star_requests.append(event)

    def on_workspace_tree_expansion_changed(
        self, event: WorkspaceTreeExpansionChanged
    ) -> None:
        self.expansion_requests.append(event)


class _ProductionConsoleHarness(ConsoleHarness):
    """Real ChatScreen host with the complete production CSS cascade."""

    CSS_PATH = TldwCli.CSS_PATH


def _native_workspace_tree_state() -> ConsoleWorkspaceContextState:
    conversation = WorkspaceTreeConversation(
        conversation_id="conversation-1",
        title="Planning",
        starred=False,
        updated_sort="2026-08-22T00:00:00",
        selected=False,
        run_marker="",
    )
    workspace = WorkspaceTreeWorkspace(
        workspace_id="workspace-1",
        label="Workspace One",
        conversations=(conversation,),
        next_cursor=None,
    )
    return replace(
        _workspace_state(),
        workspace_tree=(workspace,),
        workspace_marks_available=True,
    )


@pytest.mark.asyncio
async def test_native_tree_restores_persisted_disclosure() -> None:
    writes: list[frozenset[str]] = []
    app = _RailHarness(
        workspace_state=_native_workspace_tree_state(),
        workspace_tree_expanded_ids=frozenset(),
        expansion_preferences_changed=writes.append,
    )

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        tree = app.query_one(ConsoleWorkspaceTree)
        workspace = tree.workspace_nodes["workspace-1"]
        bounded = app.query_one(
            "#console-bounded-section-workspace", ConsoleBoundedSection
        )
        assert workspace.is_collapsed

        workspace.expand()
        await _settle(pilot)
        assert writes == [frozenset({"workspace-1"})]
        hidden_demand = bounded.desired_content_lines

        # TASK-25712: the pointer star and its action row are retired; the
        # row menu's trailing asterisk replaces them (covered by the
        # workspace action menu suite), so a cursor move changes no demand.
        tree.move_cursor(tree.conversation_nodes["conversation-1"])
        await _settle(pilot)
        assert bounded.desired_content_lines == hidden_demand

        tree.move_cursor(workspace)
        await _settle(pilot)
        assert bounded.desired_content_lines == hidden_demand

        tree.set_search_active(True, forced_workspace_ids={"workspace-1"})
        workspace.collapse()
        await pilot.pause()
        assert writes == [frozenset({"workspace-1"})]

        tree.set_search_active(False)
        assert workspace.is_expanded
        assert writes == [frozenset({"workspace-1"})]


@pytest.mark.asyncio
async def test_workspace_context_change_survives_transient_relabel_controls() -> None:
    app = _RailHarness(
        workspace_state=_native_workspace_tree_state(),
        workspace_tree_expanded_ids=frozenset({"workspace-1"}),
    )

    async with app.run_test(size=(70, 30)) as pilot:
        await _settle(pilot)
        tree = app.query_one(ConsoleWorkspaceTree)
        tree.move_cursor(tree.conversation_nodes["conversation-1"])
        await _settle(pilot)

        tray = app.query_one("#console-workspaces-context")
        assert tray._workspace_tree_context_data.conversation_id == "conversation-1"

        # TASK-25712: the star action controls are retired; the surviving
        # invariant is that a context change delivered inside a recompose
        # window still lands and survives the rebuild.
        workspace = tree.workspace_nodes["workspace-1"]
        assert tray.sync_workspace_tree_context(workspace.data) is False
        tray.refresh(recompose=True)
        await _settle(pilot)

        assert tray._workspace_tree_context_data is workspace.data
        assert not tray.query("#console-workspace-tree-star")
        assert not tray.query("#console-workspace-tree-selection-context")


@pytest.mark.asyncio
async def test_native_tree_requests_page_zero_for_initial_persisted_expansion() -> None:
    app = _RailHarness(
        workspace_state=_native_workspace_tree_state(),
        workspace_tree_expanded_ids=frozenset({"workspace-1"}),
    )

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)

        assert [
            (event.workspace_id, event.expanded) for event in app.expansion_requests
        ] == [("workspace-1", True)]


@pytest.mark.asyncio
async def test_empty_native_tree_focuses_the_workspace_disclosure_control() -> None:
    app = _RailHarness(
        workspace_state=_native_workspace_tree_state(),
        workspace_tree_expanded_ids=frozenset({"workspace-1"}),
    )

    async with app.run_test(size=(60, 60)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        tree = app.query_one(ConsoleWorkspaceTree)
        tree.move_cursor(tree.conversation_nodes["conversation-1"])
        tree.focus()
        await pilot.pause()
        assert app.focused is tree

        tree.post_message(WorkspaceTreeFocusRecoveryRequested())
        await _settle(pilot)
        disclosure = app.query_one("#console-rail-section-toggle-workspace", Button)
        assert app.focused is disclosure

        tree.focus()
        await pilot.pause()
        assert app.focused is tree

        rail.sync_workspace_context(
            replace(_native_workspace_tree_state(), workspace_tree=())
        )
        await _settle(pilot)

        assert app.focused is disclosure


async def _settle(pilot, passes: int = 5) -> None:
    for _ in range(passes):
        await pilot.pause()


async def _wait_for_inspector_quiet(
    pilot,
    screen,
    rail: ConsoleInspectorRail,
    *,
    owner_passes_after: int | None,
    until: Callable[[], bool] | None = None,
) -> None:
    """Wait until the open Inspect rail and the Console's own syncs are quiet.

    TASK-42474. The Console's startup syncs (a console-sync worker, the
    credential poll's first full pass, a config-rebuild retry) re-sync the
    Inspector owners from the screen's builders. Under load one landed after
    a five-pause settle and counted a second local-then-outer pair. Quiet
    means, on two polls in a row: the rail open with nothing scheduled on it
    or its sections, the owner-pass count unchanged and past
    ``owner_passes_after`` (so the awaited pass has run), and the screen's
    own pending startup work empty (``console_pending_startup_work``,
    TASK-42475: attach, Console syncs, the credential read and poll pass,
    config retries and the screen's workers).

    TASK-42463: ``owner_passes_after=None`` requires no owner pass, for a
    half that asserts none happens. ``until`` is the state the awaited action
    produces, for an action that leaves the quiet state unchanged until its
    deferred work starts (TASK-42415's trap).
    """

    def pending() -> list[str]:
        passes = rail._outer_owner_reconcile_count
        flags = (
            ("rail closed", not rail.display),
            ("outer reconcile scheduled", rail._outer_reconcile_scheduled),
            (
                "owner pass",
                owner_passes_after is not None and passes <= owner_passes_after,
            ),
            ("awaited state", until is not None and not until()),
        )
        return (
            [name for name, busy in flags if busy]
            + [
                f"section {section.section_id}"
                for section in rail.query(ConsoleBoundedSection)
                if section._reconcile_scheduled
            ]
            + list(screen.console_pending_startup_work())
        )

    deadline = time.monotonic() + 15.0
    quiet_polls, previous = 0, rail._outer_owner_reconcile_count
    while quiet_polls < 2:
        passes = rail._outer_owner_reconcile_count
        busy = pending()
        if passes != previous:
            busy.append(f"owner passes still changing ({previous}->{passes})")
        if busy and time.monotonic() > deadline:
            raise AssertionError(f"Inspector still busy: {busy}")
        previous = passes
        quiet_polls = 0 if busy else quiet_polls + 1
        await pilot.pause(0.05)


async def _wait_for_rail_condition(
    pilot,
    rail: ConsoleLeftRail,
    condition,
    *,
    attempts: int = 20,
) -> None:
    """Wait until a mounted rail condition holds across two refresh turns."""

    stable_passes = 0
    for _ in range(attempts):
        await pilot.pause()
        idle = not rail._allocation_reconcile_scheduled and all(
            not section._reconcile_scheduled for section in _sections(rail)
        )
        if idle and condition():
            stable_passes += 1
            if stable_passes == 2:
                return
        else:
            stable_passes = 0
    pytest.fail("Context rail condition did not stabilize within the refresh bound")


async def _wait_for_idle_context_rail(pilot, console, rail: ConsoleLeftRail) -> None:
    """Wait out the Console's own syncs, then the rail reconcile they request.

    TASK-48909: a sync still in flight requests a reconcile when it lands, which
    a check that an idle pause runs none would count.
    """

    await _wait_for_console_quiet(pilot, console)
    await _wait_for_rail_condition(pilot, rail, lambda: True)


@pytest.mark.parametrize("terminal_height", [45, 18], ids=["tall", "short"])
@pytest.mark.asyncio
async def test_all_open_context_sections_keep_their_own_complete_ceiling_and_outer_reachability(
    terminal_height: int,
) -> None:
    app = _RailHarness()

    async with app.run_test(size=(60, terminal_height)) as pilot:
        await _settle(pilot, passes=8)
        rail = app.query_one(ConsoleLeftRail)
        outer = rail.query_one("#console-left-rail-body")
        cue = rail.query_one("#console-left-rail-outer-hint", Static)
        initial_state = rail._rail_state
        # The two peer list sections' ceilings grow to fill the rail (half
        # the measured viewport each, floored at the historical 20-line
        # ceiling); Character gets the viewport minus its header.
        adaptive_budget = console_rail_section_height_budget(
            rail._snapshot_outer_viewport_height()
        )
        ceilings = dict(
            zip(
                SECTION_IDS,
                (
                    adaptive_budget,
                    adaptive_budget,
                    max(
                        35,
                        rail._snapshot_outer_viewport_height()
                        - rail.query_one(
                            "#console-rail-section-header-character"
                        ).outer_size.height,
                    ),
                    15,
                    15,
                    15,
                ),
                strict=True,
            )
        )

        sections = list(_sections(rail))
        assert [section.section_id for section in sections] == list(SECTION_IDS)
        for section in sections:
            ceiling = ceilings[section.section_id]
            assert section.desired_content_lines > 0
            assert section.max_content_lines == ceiling
            assert section.allocation is None
            if section.native_scroll_owner is None:
                assert section.viewport.content_region.height == min(
                    section.desired_content_lines,
                    ceiling,
                )
            else:
                virtual = section.viewport.virtual_size.height
                fixed = section.desired_content_lines - virtual
                assert section.viewport.content_region.height == min(
                    virtual,
                    max(0, ceiling - fixed),
                )

            header = rail.query_one(
                f"#console-rail-section-header-{section.section_id}"
            )
            title = rail.query_one(
                f"#console-rail-section-title-{section.section_id}", Static
            )
            toggle = rail.query_one(
                f"#console-rail-section-toggle-{section.section_id}", Button
            )
            assert header.open is True
            assert str(title.renderable) == header.title
            assert "· no room" not in str(title.renderable)
            assert str(toggle.label) != "[>]"

        assert str(outer.styles.overflow_y) == "auto"
        assert outer.max_scroll_y > 0
        assert outer.can_focus is True
        assert cue.display is True
        outer.scroll_home(animate=False)
        await pilot.pause()
        assert _shows_outer_hint(cue.renderable)

        for section in sections:
            header = rail.query_one(
                f"#console-rail-section-header-{section.section_id}"
            )
            outer.scroll_to(y=header.virtual_region.y, animate=False)
            await pilot.pause()
            assert header.region.overlaps(outer.content_region)
            assert section.viewport.region.overlaps(outer.content_region)

        assert rail._rail_state == initial_state
        assert app.section_toggles == []


@pytest.mark.asyncio
async def test_production_deliberate_context_activation_reveals_the_complete_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deliberate activation reveals an ordinary-outer-scroll section physically."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(120, 30)) as pilot:
        rail = await _open_all_production_context_sections(host, pilot)
        console = host.screen_stack[-1]
        outer = rail.query_one("#console-left-rail-body")
        header = rail.query_one("#console-rail-section-header-character")
        bounded = rail.query_one(
            "#console-bounded-section-character", ConsoleBoundedSection
        )
        persisted: list[tuple[str, dict[str, bool]]] = []
        monkeypatch.setattr(
            console,
            "_save_console_rail_preferences",
            lambda key, serialized, **_kwargs: persisted.append((key, serialized)),
        )

        outer.scroll_home(animate=False, immediate=True)
        await pilot.pause()
        assert not header.region.overlaps(outer.content_region)

        rail.activate_section("character")
        await _wait_for_rail_condition(
            pilot,
            rail,
            lambda: (
                rail._active_section_id == "character"
                and header.region.overlaps(outer.content_region)
                and bounded.viewport.region.overlaps(outer.content_region)
            ),
        )

        outer.scroll_home(animate=False, immediate=True)
        await pilot.pause()
        focus_target = rail.query_one("#console-character-reaction-open", Button)
        focus_target.focus()
        await _wait_for_rail_condition(
            pilot,
            rail,
            lambda: (
                pilot.app.focused is focus_target
                and header.region.overlaps(outer.content_region)
                and bounded.viewport.region.overlaps(outer.content_region)
            ),
        )

        assert persisted == []


@pytest.mark.asyncio
async def test_production_context_outer_and_local_offsets_reconcile_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid outer/local offsets persist; demand shrink clamps only invalid outer."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(120, 30)) as pilot:
        rail = await _open_all_production_context_sections(host, pilot)
        console = host.screen_stack[-1]
        outer = rail.query_one("#console-left-rail-body")
        sections = list(_sections(rail))
        persisted: list[tuple[str, dict[str, bool]]] = []
        monkeypatch.setattr(
            console,
            "_save_console_rail_preferences",
            lambda key, serialized, **_kwargs: persisted.append((key, serialized)),
        )

        fillers: dict[str, Static] = {}
        for section in sections:
            body = section.query_one(f"#console-rail-section-body-{section.section_id}")
            filler = Static(
                "\n".join(
                    f"{section.section_id} {row}"
                    for row in range(section.max_content_lines + 5)
                ),
                id=f"context-offset-filler-{section.section_id}",
            )
            fillers[section.section_id] = filler
            await body.mount(filler)
            section.request_reconcile()
        rail.request_allocation_reconcile()
        await _wait_for_rail_condition(
            pilot,
            rail,
            lambda: True,
        )

        local_section = rail.query_one(
            "#console-bounded-section-details", ConsoleBoundedSection
        )
        local_section.viewport.scroll_to(y=2, animate=False, immediate=True)
        outer.scroll_to(
            y=min(12, outer.max_scroll_y - 1), animate=False, immediate=True
        )
        await pilot.pause()
        local_offset = local_section.viewport.scroll_y
        outer_offset = outer.scroll_y
        assert local_offset == 2
        assert 0 < outer_offset < outer.max_scroll_y

        rail.request_allocation_reconcile()
        await _wait_for_rail_condition(pilot, rail, lambda: True)
        assert outer.scroll_y == outer_offset
        assert local_section.viewport.scroll_y == local_offset

        workspace = rail.query_one(
            "#console-bounded-section-workspace", ConsoleBoundedSection
        )
        fillers["workspace"].update(
            "\n".join(
                f"workspace changed {row}"
                for row in range(workspace.max_content_lines + 6)
            )
        )
        workspace.request_reconcile()
        rail.request_allocation_reconcile()
        await _wait_for_rail_condition(pilot, rail, lambda: True)
        assert outer.scroll_y == outer_offset
        assert local_section.viewport.scroll_y == local_offset

        outer.scroll_end(animate=False, immediate=True)
        await pilot.pause()
        invalid_after_shrink = outer.scroll_y
        for section in sections:
            if section is local_section:
                continue
            await fillers[section.section_id].remove()
            section.request_reconcile()
        rail.request_allocation_reconcile()
        await _wait_for_rail_condition(
            pilot,
            rail,
            lambda: outer.max_scroll_y < invalid_after_shrink,
        )

        assert outer.scroll_y == outer.max_scroll_y
        assert local_section.viewport.scroll_y == local_offset
        assert persisted == []


@pytest.mark.asyncio
async def test_delayed_context_reveal_rejects_stale_generation_focus_and_unmount(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delayed reveal cannot outlive newer intent, focus, or its rail."""

    app = _RailHarness()
    async with app.run_test(size=(60, 18)) as pilot:
        await _settle(pilot, passes=8)
        rail = app.query_one(ConsoleLeftRail)
        outer = rail.query_one("#console-left-rail-body")
        target = rail.query_one("#console-character-reaction-open", Button)
        outside = Button("Outside", id="outside-delayed-context-reveal")
        await app.screen.mount(outside)
        await pilot.pause()

        callbacks: list[tuple[Callable[..., None], tuple[object, ...]]] = []
        monkeypatch.setattr(
            rail,
            "call_after_refresh",
            lambda callback, *args: callbacks.append((callback, args)),
        )

        outer.scroll_home(animate=False, immediate=True)
        rail._queue_active_reveal("character", None)
        rail.activate_section("model", request_reconcile=False)
        callback, args = callbacks.pop(0)
        callback(*args)
        assert outer.scroll_y == 0
        assert callbacks == []

        target.focus()
        await pilot.pause()
        callbacks.clear()
        rail.activate_section("character", request_reconcile=False)
        outer.scroll_home(animate=False, immediate=True)
        rail._queue_active_reveal("character", target)
        outside.focus()
        await pilot.pause()
        callback, args = callbacks.pop(0)
        callback(*args)
        assert outer.scroll_y == 0
        _drain_scheduler_callbacks(callbacks)
        assert callbacks == []

        rail._queue_active_reveal("character", None)
        await rail.remove()
        callback, args = callbacks.pop(0)
        callback(*args)
        assert outer.scroll_y == 0
        assert callbacks == []


def _install_demands(
    monkeypatch: pytest.MonkeyPatch,
    demands: dict[str, int],
) -> None:
    """Drive real body reconciliation from deterministic physical demands."""

    original = ConsoleBoundedSection._measure_content_lines

    def measure(viewport) -> int:
        section = viewport.parent
        if isinstance(section, ConsoleBoundedSection):
            return demands[section.section_id]
        return original(viewport)

    monkeypatch.setattr(
        ConsoleBoundedSection,
        "_measure_content_lines",
        staticmethod(measure),
    )


def _force_geometry(
    rail: ConsoleLeftRail,
    *,
    viewport_height: int,
) -> None:
    rail._snapshot_outer_viewport_height = MethodType(  # type: ignore[attr-defined]
        lambda self: viewport_height,
        rail,
    )


def _sections(rail: ConsoleLeftRail) -> Iterator[ConsoleBoundedSection]:
    return iter(rail.query("#console-left-rail-body ConsoleBoundedSection"))


def _assert_compositor_hit(screen, widget) -> None:
    """Assert one positive physical region is owned at its center hit point."""

    assert widget.region.width > 0 and widget.region.height > 0, (
        widget.id,
        widget.region,
    )
    point = (
        widget.region.x + widget.region.width // 2,
        widget.region.y + (widget.region.height - 1) // 2,
    )
    hit = screen.get_widget_at(*point)[0]
    assert hit is widget or widget in hit.ancestors, (widget.id, point, hit)


async def _assert_context_direct_sections_are_compositor_reachable(
    screen,
    rail: ConsoleLeftRail,
    pilot,
) -> None:
    """Prove ordinary outer scrolling paints every complete direct section."""

    outer = rail.query_one("#console-left-rail-body")
    assert rail.region.contains_region(outer.region)
    headers = [
        rail.query_one(f"#console-rail-section-header-{section_id}")
        for section_id in SECTION_IDS
    ]
    bounded_sections = [
        rail.query_one(f"#console-bounded-section-{section_id}", ConsoleBoundedSection)
        for section_id in SECTION_IDS
    ]

    for index, (header, bounded) in enumerate(zip(headers, bounded_sections)):
        assert header.parent is outer
        assert bounded.parent is outer
        outer.scroll_to(y=header.virtual_region.y, animate=False, immediate=True)
        await pilot.pause()
        assert header.region.overlaps(outer.content_region)
        assert bounded.viewport.region.overlaps(outer.content_region)
        assert rail.region.contains_region(header.region)
        _assert_compositor_hit(screen, header)

        assert not header.region.overlaps(bounded.region)
        assert bounded.region.contains_region(bounded.viewport.region)

        if index + 1 < len(headers):
            following_header = headers[index + 1]
            assert not bounded.region.overlaps(following_header.region)
            if bounded.hint.display:
                assert not bounded.hint.region.overlaps(following_header.region)


async def _open_all_production_context_sections(host, pilot) -> ConsoleLeftRail:
    screen = host.screen_stack[-1]
    await _wait_for_selector(screen, pilot, "#console-left-rail")
    rail = screen.query_one("#console-left-rail", ConsoleLeftRail)
    if rail.display:
        screen.query_one("#console-context-rail-collapse", Button).press()
        await _settle(pilot)
    screen.query_one("#console-context-rail-open", Button).press()
    await _settle(pilot)
    for section_id in SECTION_IDS:
        header = rail.query_one(f"#console-rail-section-header-{section_id}")
        if not header.open:
            rail.query_one(f"#console-rail-section-toggle-{section_id}", Button).press()
            await _settle(pilot, passes=2)
    await _settle(pilot, passes=8)
    return rail


@pytest.mark.asyncio
async def test_production_workspace_pointer_keeps_pressed_key_across_outer_reflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A complete-stylesheet pointer gesture cannot retarget after rail reveal."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)
    workspaces = tuple(
        WorkspaceTreeWorkspace(
            workspace_id=f"workspace-{index}",
            label=f"Workspace {index}",
            conversations=tuple(
                WorkspaceTreeConversation(
                    conversation_id=f"conversation-{index}-{child}",
                    title=f"Conversation {index}-{child}",
                    starred=False,
                    updated_sort=f"{child}",
                    selected=False,
                    run_marker="",
                )
                for child in range(4)
            ),
            next_cursor=None,
        )
        for index in range(8)
    )

    async with host.run_test(size=(120, 30)) as pilot:
        rail = await _open_all_production_context_sections(host, pilot)
        console = host.screen_stack[-1]
        # TASK-48909: a Console sync landing after this push replaced the eight
        # workspaces with the profile's own empty tree, so the screen's builder
        # must publish the test's state too.
        state = _hold_workspace_state(
            console,
            replace(
                _workspace_state(),
                workspace_tree=workspaces,
                workspace_marks_available=True,
            ),
        )
        rail.sync_workspace_context(state)
        await _settle(pilot, passes=8)
        tree = rail.query_one(ConsoleWorkspaceTree)
        bounded = rail.query_one(
            "#console-bounded-section-workspace", ConsoleBoundedSection
        )
        workspace_requests: list[str] = []
        conversation_requests: list[str] = []
        monkeypatch.setattr(
            console._workspace,
            "activate_workspace_id",
            workspace_requests.append,
        )

        async def record_conversation(conversation_id: str, **_kwargs) -> None:
            conversation_requests.append(conversation_id)

        monkeypatch.setattr(
            console._workspace,
            "open_console_workspace_conversation",
            record_conversation,
        )

        assert bounded.max_content_lines == 20
        assert bounded.native_scroll_owner is tree
        assert tree.max_scroll_y > 0
        rail.activate_section("details", deliberate_reveal=False)
        # Keep the tree at its own top. This used to pre-scroll to
        # `workspace_line - 1` to bring a HARDCODED target into view; the
        # search below now picks whichever workspace row satisfies the
        # visibility bounds, and pre-scrolling only shifts the line-to-row
        # mapping out from under it.
        tree.scroll_to(y=0, animate=False, immediate=True)
        outer = rail.query_one("#console-left-rail-body", VerticalScroll)

        # TASK-25708: this used to scroll to `workspace_header_y - 3`, which
        # relied on a section existing ABOVE Workspaces. TASK-23199 retired
        # Sessions, so Workspaces leads the rail, that expression clamps to
        # 0, and the reveal below has nothing to scroll back from.
        #
        # The requirement is really two-sided and was previously satisfied by
        # accident: the outer must be scrolled far enough that revealing
        # Workspaces MOVES it, while the tree stays on screen to press. So
        # scroll away from the top, then derive the press target from the
        # band that is actually visible rather than from a fixed line -- the
        # test now reads the layout instead of assuming one.
        outer.scroll_to(
            # Two rows is enough for the reveal to be a real reflow, and
            # keeps the usable press window wide: each workspace row is
            # followed by four conversation rows, so a large shift can leave
            # no workspace row satisfying both bounds below.
            y=max(1, min(2, outer.max_scroll_y)),
            animate=False,
            immediate=True,
        )
        await _settle(pilot, passes=4)
        assert rail._active_section_id == "details"
        assert outer.scroll_y > 0, "outer did not scroll; the reveal cannot move it"

        # Revealing Workspaces scrolls the outer back to the top, which moves
        # everything DOWN by exactly the current offset. Both the press and
        # the later click must survive that shift, so budget for it here
        # rather than discovering it as a click that silently misses.
        reveal_shift = int(outer.scroll_y)
        visible_top = max(tree.content_region.y, outer.content_region.y)
        visible_bottom = min(tree.content_region.bottom, outer.content_region.bottom)
        assert visible_bottom - visible_top >= 2, (
            "the workspace tree is not on screen to press"
        )
        # Press into the MIDDLE of the visible band, not its top edge. The
        # reveal shifts the tree down by however far the outer was scrolled,
        # and the pointer deliberately stays still through that reflow (that
        # is the property under test), so the coordinate must remain inside
        # the tree afterwards.
        # Choose a WORKSPACE row from the visible band -- the later
        # double-click asserts a workspace activation, so a conversation row
        # would not exercise it. Scanning from the middle outward keeps the
        # press away from the band's edges, which the reveal shifts.
        # The pointer deliberately stays still through the reflow, so the
        # chosen row must be on the tree BOTH before and after the shift:
        #   lower bound -- at least `reveal_shift` rows into the tree, or the
        #     stationary pointer ends up above it once content moves down;
        # The pointer does not move, so the ordinary visible-bottom bound is
        # sufficient; adding the content shift to the pointer coordinate
        # would incorrectly reject the next visible workspace row.
        pressed_node = None
        for candidate_y in range(visible_top + reveal_shift, visible_bottom):
            line = int(tree.scroll_y) + (candidate_y - tree.content_region.y)
            node = tree.get_node_at_line(line)
            if node is not None and str(node.data.key).startswith("workspace:"):
                pressed_node, press_screen_y = node, candidate_y
                break
        assert pressed_node is not None, (
            "no workspace row is visible both before and after the reveal"
        )
        pressed_key = pressed_node.data.key
        pressed_workspace_id = pressed_key.split(":", 1)[1]

        old_tree_y = tree.content_region.y
        old_outer_scroll_y = outer.scroll_y
        pressed_coordinate = (tree.content_region.x + 4, press_screen_y)

        assert await pilot.mouse_down(offset=pressed_coordinate)
        await _settle(pilot, passes=8)

        assert tree._pressed_node_key == pressed_key
        assert rail._active_section_id == "workspace"
        assert outer.scroll_y != old_outer_scroll_y
        assert tree.content_region.y != old_tree_y
        await pilot._post_mouse_events(
            [MouseUp, Click],
            offset=pressed_coordinate,
            button=1,
        )
        await _settle(pilot, passes=4)

        assert tree.cursor_node is not None
        assert tree.cursor_node.data.key == pressed_key
        assert workspace_requests == []
        assert conversation_requests == []

        # Recompute against the CURRENT layout, and make the row genuinely
        # reachable first: the reveal moved the tree, so a row can be inside
        # the tree widget yet clipped by the outer scroll, which is a click
        # `pilot` will refuse. Bring it into both.
        # Mid-viewport, not `scroll_to_line`: that lands the row on the
        # bottom edge, which is one cell outside the outer's clip.
        tree.scroll_to(
            y=max(0, int(pressed_node._line) - max(1, tree.content_region.height // 2)),
            animate=False,
            immediate=True,
        )
        await _settle(pilot, passes=4)
        new_click_y = int(pressed_node._line) - int(tree.scroll_y)
        assert 0 <= new_click_y < tree.content_region.height, (
            f"pressed row is no longer inside the tree: {new_click_y}"
        )
        row_screen_y = tree.content_region.y + new_click_y
        if row_screen_y < outer.content_region.y:
            outer.scroll_to(
                y=max(
                    0,
                    int(outer.scroll_y) - (outer.content_region.y - row_screen_y),
                ),
                animate=False,
                immediate=True,
            )
            await _settle(pilot, passes=4)
        elif row_screen_y >= outer.content_region.bottom:
            outer.scroll_to(
                y=min(
                    int(outer.max_scroll_y),
                    int(outer.scroll_y)
                    + (row_screen_y - outer.content_region.bottom + 1),
                ),
                animate=False,
                immediate=True,
            )
            await _settle(pilot, passes=4)
        new_click_y = int(pressed_node._line) - int(tree.scroll_y)
        row_screen_y = tree.content_region.y + new_click_y
        assert outer.content_region.y <= row_screen_y < outer.content_region.bottom, (
            f"pressed row {row_screen_y} is outside the outer clip"
        )
        assert await pilot.click(
            offset=(tree.content_region.x + 4, row_screen_y),
            times=2,
        )
        await _settle(pilot, passes=4)
        assert workspace_requests == [pressed_workspace_id]
        replacement_coordinate = (
            tree.content_region.x + 4,
            tree.content_region.y + new_click_y,
        )
        assert await pilot.mouse_down(offset=replacement_coordinate)
        await _settle(pilot, passes=2)
        assert tree._pressed_node_key == pressed_key

        replacement = WorkspaceTreeWorkspace(
            workspace_id="replacement",
            label="Replacement",
            conversations=tuple(
                WorkspaceTreeConversation(
                    conversation_id=f"replacement-{index}",
                    title=f"Replacement conversation {index}",
                    starred=False,
                    updated_sort=f"{index}",
                    selected=False,
                    run_marker="",
                )
                for index in range(30)
            ),
            next_cursor=None,
        )
        _hold_workspace_state(console, replace(state, workspace_tree=(replacement,)))
        tree.sync_projection(
            (replacement,),
            expanded_workspace_ids={"replacement"},
        )
        await _settle(pilot, passes=6)
        assert tree._pressed_node_key is None
        assert tree._last_pointer_click_key is None
        assert tree.conversation_nodes, tree.workspace_nodes["replacement"].data
        replacement_node = tree.conversation_nodes["replacement-15"]
        replacement_local_y = replacement_coordinate[1] - tree.content_region.y
        tree.scroll_to(
            y=max(0, int(replacement_node._line) - replacement_local_y),
            animate=False,
            immediate=True,
        )
        await _settle(pilot, passes=2)
        replacement_line = int(tree.scroll_y) + replacement_local_y
        replacement_node = tree.get_node_at_line(replacement_line)
        assert replacement_node is not None
        assert replacement_node.data is not None
        assert replacement_node.data.kind == "conversation"

        await pilot._post_mouse_events(
            [MouseUp, Click],
            offset=replacement_coordinate,
            button=1,
        )
        await _settle(pilot, passes=4)
        assert tree.cursor_node is not replacement_node
        assert conversation_requests == []


@pytest.mark.asyncio
async def test_empty_workspace_tree_press_does_not_request_early_reveal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a row-backed stable key authorizes press-time rail reflow."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(120, 30)) as pilot:
        rail = await _open_all_production_context_sections(host, pilot)
        state = _hold_workspace_state(
            host.screen_stack[-1],
            replace(
                _workspace_state(),
                workspace_tree=(
                    WorkspaceTreeWorkspace(
                        workspace_id="workspace-1",
                        label="Workspace 1",
                        conversations=(),
                        next_cursor=None,
                    ),
                ),
            ),
        )
        rail.sync_workspace_context(state)
        await _settle(pilot, passes=4)
        tree = rail.query_one(ConsoleWorkspaceTree)
        assert tuple(tree.workspace_nodes) == ("workspace-1",)
        calls: list[tuple[str, dict[str, object]]] = []

        def record_activation(section_id: str, **kwargs: object) -> None:
            calls.append((section_id, kwargs))

        monkeypatch.setattr(rail, "activate_section", record_activation)
        tree._pressed_node_key = None
        rail.on_mouse_down(SimpleNamespace(widget=tree))

        assert tree._pressed_node_key is None
        assert calls
        assert all(
            call[1].get("request_reconcile") is False
            and call[1].get("deliberate_reveal") is False
            for call in calls
        )


async def _open_production_inspector(host, pilot) -> ConsoleInspectorRail:
    """Open the mounted Inspector without replacing the production shell."""

    screen = host.screen_stack[-1]
    rail = screen.query_one("#console-right-rail", ConsoleInspectorRail)
    # TASK-42463: wait for the open (laid out, its reconcile run) and for the
    # Console's startup syncs, not a fixed settle, so callers that capture the
    # scheduler or count owner passes start from a quiet rail. An open makes
    # an owner pass only when it changes an owner, so none is required.
    if not rail.display:
        screen.query_one("#console-inspector-rail-open", Button).press()
    await _wait_for_inspector_quiet(
        pilot, screen, rail, owner_passes_after=None, until=lambda: rail.region.width > 0
    )
    assert rail.display
    return rail


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal_size",
    [pytest.param((235, 52), id="235x52"), pytest.param((160, 45), id="160x45")],
)
async def test_bounded_rail_shell_regions_are_compositor_contained(
    terminal_size: tuple[int, int],
) -> None:
    """The real shell paints a 20-row Sources viewport plus its 21st-row cue."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=terminal_size) as pilot:
        context = await _open_all_production_context_sections(host, pilot)
        inspector = await _open_production_inspector(host, pilot)
        screen = host.screen_stack[-1]
        tray = inspector.query_one(
            "#console-staged-context-tray", ConsoleStagedContextTray
        )
        sources = tray.query_one(
            "#console-bounded-section-sources", ConsoleBoundedSection
        )
        await sources.viewport.remove_children()
        content = Static(
            "\n".join(f"source content {row}" for row in range(20)),
            id="production-sources-boundary-content",
        )
        await sources.viewport.mount(content)
        sources.request_reconcile()
        inspector.request_outer_reconcile()
        await _wait_for_rail_condition(
            pilot,
            context,
            lambda: (
                sources.desired_content_lines == 20
                and sources.viewport.content_region.height == 20
                and not sources.hint.display
                and not inspector._outer_reconcile_scheduled
            ),
        )
        assert tray.region.contains_region(sources.region)
        assert sources.region.contains_region(sources.viewport.region)

        content.update("\n".join(f"source content {row}" for row in range(21)))
        sources.request_reconcile()
        inspector.request_outer_reconcile()
        await _wait_for_rail_condition(
            pilot,
            context,
            lambda: (
                sources.desired_content_lines == 21
                and sources.viewport.content_region.height == 20
                and sources.hint.display
                and str(sources.hint.renderable) == LOCAL_HINT
                and not inspector._outer_reconcile_scheduled
            ),
        )

        assert context.display and inspector.display
        assert all(
            context.query_one(f"#console-rail-section-header-{section_id}").open
            for section_id in SECTION_IDS
        )
        await _assert_context_direct_sections_are_compositor_reachable(
            screen,
            context,
            pilot,
        )
        assert tray.region.contains_region(sources.region)
        assert sources.region.contains_region(sources.viewport.region)
        assert sources.region.contains_region(sources.hint.region)
        assert not sources.viewport.region.overlaps(sources.hint.region)
        outer_hint = inspector.query_one("#console-inspector-outer-scroll-hint", Static)
        assert outer_hint.display
        assert _shows_outer_hint(outer_hint.renderable)
        assert not sources.hint.region.overlaps(outer_hint.region)
        assert inspector.region.contains_region(outer_hint.region)

        sources.hint.scroll_visible(animate=False, force=True)
        await pilot.pause()
        local_point = (
            sources.hint.region.x + 1,
            sources.hint.region.y,
        )
        local_hit = screen.get_widget_at(*local_point)[0]
        assert local_hit is sources.hint or sources.hint in local_hit.ancestors
        outer_point = (outer_hint.region.x + 1, outer_hint.region.y)
        outer_hit = screen.get_widget_at(*outer_point)[0]
        assert outer_hit is outer_hint or outer_hint in outer_hit.ancestors
        rendered = "\n".join(
            "".join(segment.text for segment in strip)
            for strip in screen._compositor.render_strips()
        )
        assert LOCAL_HINT in rendered
        assert OUTER_HINT_MARKER in rendered

        hint_region = sources.hint.region
        sources.viewport.scroll_end(animate=False, immediate=True)
        await _wait_for_rail_condition(
            pilot,
            context,
            lambda: (
                sources.viewport.scroll_y == sources.viewport.max_scroll_y
                and str(sources.hint.renderable) == ""
            ),
        )
        assert sources.hint.display
        assert sources.hint.region == hint_region


@pytest.mark.asyncio
async def test_production_content_demand_counts_internal_box_only() -> None:
    """Internal padding and margins count in D; external chrome does not."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        context = await _open_all_production_context_sections(host, pilot)
        inspector = await _open_production_inspector(host, pilot)
        tray = inspector.query_one(
            "#console-staged-context-tray", ConsoleStagedContextTray
        )
        sources = tray.query_one(
            "#console-bounded-section-sources", ConsoleBoundedSection
        )
        await sources.viewport.remove_children()
        content = Static(
            "\n".join(f"controlled content {row}" for row in range(18)),
            id="production-demand-box",
        )
        content.styles.padding = (1, 0)
        content.styles.margin = (1, 0)
        await sources.viewport.mount(content)
        sources.request_reconcile()
        inspector.request_outer_reconcile()
        await _wait_for_rail_condition(
            pilot,
            context,
            lambda: (
                not sources._reconcile_scheduled
                and not inspector._outer_reconcile_scheduled
            ),
        )

        assert content.virtual_region.height == 20
        assert content.virtual_region.bottom == 21
        assert content.virtual_region_with_margin.bottom == 22
        assert sources.desired_content_lines == 22
        assert sources.viewport.content_region.height == 20
        assert sources.hint.display
        header = tray.query_one(".console-staged-context-header")
        assert header not in sources.viewport.children
        assert sources.hint not in sources.viewport.children

        header.styles.margin = (2, 0)
        sources.hint.styles.margin = (3, 0)
        sources.request_reconcile()
        inspector.request_outer_reconcile()
        await _wait_for_rail_condition(
            pilot,
            context,
            lambda: (
                sources.desired_content_lines == 22
                and sources.hint.display
                and not inspector._outer_reconcile_scheduled
            ),
        )
        assert sources.desired_content_lines == 22


@pytest.mark.asyncio
async def test_production_inspector_counterfactual_ten_eleven_ten_reconciles() -> None:
    """The real Inspector adds and removes its pinned slot without feedback."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        inspector = await _open_production_inspector(host, pilot)
        outer = inspector.query_one("#console-inspector-rail-body")
        hint = inspector.query_one("#console-inspector-outer-scroll-hint", Static)
        await outer.remove_children()
        content = Static("counterfactual content", id="production-outer-demand")
        content.styles.height = 10
        await outer.mount(content)
        inspector.request_outer_reconcile()
        await _settle(pilot, passes=8)
        target_rail_height = inspector.region.height - (
            outer.content_region.height - 10
        )
        for _ in range(2):
            inspector.styles.height = target_rail_height
            inspector.styles.min_height = target_rail_height
            inspector.styles.max_height = target_rail_height
            inspector.refresh(layout=True)
            inspector.request_outer_reconcile()
            await _settle(pilot, passes=8)
            correction = outer.content_region.height - 10
            if correction == 0:
                break
            target_rail_height -= correction

        assert outer.content_region.height == 10
        assert outer.virtual_size.height == 10
        assert hint.display is False

        content.styles.height = 11
        content.refresh(layout=True)
        inspector.request_outer_reconcile()
        await _settle(pilot, passes=8)
        assert outer.virtual_size.height == 11
        assert outer.content_region.height == 9
        assert hint.display
        assert hint.region.height == 1
        assert _shows_outer_hint(hint.renderable)
        assert not outer.region.overlaps(hint.region)

        outer.scroll_end(animate=False, immediate=True)
        await _settle(pilot, passes=3)
        assert outer.scroll_y == outer.max_scroll_y
        assert str(hint.renderable) == ""

        content.styles.height = 10
        content.refresh(layout=True)
        inspector.request_outer_reconcile()
        await _settle(pilot, passes=8)
        assert outer.virtual_size.height == 10
        assert outer.content_region.height == 10
        assert hint.display is False
        assert outer.scroll_y == 0


@pytest.mark.asyncio
async def test_inspector_geometry_only_generation_reconciles_without_owner_pass() -> (
    None
):
    """A virtual-size invalidation transitions the fold without an owner pass."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        inspector = await _open_production_inspector(host, pilot)
        outer = inspector.query_one("#console-inspector-rail-body")
        hint = inspector.query_one("#console-inspector-outer-scroll-hint", Static)
        await outer.remove_children()
        content = Static("geometry-only content", id="geometry-only-outer-demand")
        content.styles.height = 10
        await outer.mount(content)
        screen = host.screen_stack[-1]
        requested = inspector._outer_owner_reconcile_count
        inspector.request_outer_reconcile()
        await _wait_for_inspector_quiet(
            pilot, screen, inspector, owner_passes_after=requested
        )
        assert hint.display is False
        assert inspector._outer_reconcile_scheduled is False
        fitting_signature = (
            max(
                child.virtual_region_with_margin.bottom
                for child in outer.children
                if child.display
            ),
            outer.content_region.height,
        )
        assert fitting_signature[0] <= fitting_signature[1]
        logical_owner_count = inspector._outer_owner_reconcile_count

        content.styles.height = fitting_signature[1] + 2
        content.refresh(layout=True)
        # No owner pass may run; the layout's own reconcile shows the hint.
        await _wait_for_inspector_quiet(
            pilot, screen, inspector, owner_passes_after=None, until=lambda: hint.display
        )

        overflow_signature = (
            max(
                child.virtual_region_with_margin.bottom
                for child in outer.children
                if child.display
            ),
            outer.content_region.height + hint.region.height,
        )
        assert overflow_signature != fitting_signature
        assert overflow_signature[0] > overflow_signature[1]
        assert hint.display is True
        assert inspector._outer_reconcile_scheduled is False
        assert inspector._outer_owner_reconcile_count == logical_owner_count
        await _settle(pilot, passes=2)
        assert inspector._outer_reconcile_scheduled is False
        assert inspector._outer_owner_reconcile_count == logical_owner_count


@pytest.mark.asyncio
async def test_inspector_owner_demand_latches_while_geometry_generation_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        inspector = await _open_production_inspector(host, pilot)
        await _settle(pilot, passes=8)
        callbacks: list[tuple[Callable[..., None], tuple[object, ...]]] = []

        def capture_after_refresh(callback, *args) -> None:
            callbacks.append((callback, args))

        monkeypatch.setattr(inspector, "call_after_refresh", capture_after_refresh)
        baseline = inspector._outer_owner_reconcile_count
        inspector._request_outer_geometry_reconcile()
        inspector.request_outer_reconcile()

        assert inspector._outer_reconcile_scheduled is True
        assert inspector._outer_reconcile_dirty is True
        assert inspector._outer_reconcile_owner_demand is True
        assert len(callbacks) == 1
        _drain_scheduler_callbacks(callbacks)

        assert callbacks == [], (
            "owner-demand scheduler did not drain within "
            f"{SCHEDULER_CALLBACK_LIMIT} callbacks; remaining={callbacks!r}"
        )
        assert inspector._outer_reconcile_scheduled is False
        assert inspector._outer_reconcile_dirty is False
        assert inspector._outer_reconcile_owner_demand is False
        assert inspector._outer_owner_reconcile_count == baseline + 1


@pytest.mark.asyncio
async def test_inspector_owner_demand_survives_hint_toggle_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        inspector = await _open_production_inspector(host, pilot)
        await _settle(pilot, passes=8)
        callbacks: list[tuple[Callable[..., None], tuple[object, ...]]] = []
        fold_passes = 0

        def capture_after_refresh(callback, *args) -> None:
            callbacks.append((callback, args))

        def reconcile_with_hint_continuation() -> bool:
            nonlocal fold_passes
            fold_passes += 1
            if fold_passes == 1:
                inspector._request_outer_geometry_reconcile()
                return False
            return True

        monkeypatch.setattr(inspector, "call_after_refresh", capture_after_refresh)
        monkeypatch.setattr(
            inspector,
            "_reconcile_outer_fold",
            reconcile_with_hint_continuation,
        )
        baseline = inspector._outer_owner_reconcile_count
        inspector.request_outer_reconcile()
        _drain_scheduler_callbacks(callbacks)

        assert fold_passes == 2
        assert callbacks == [], (
            "hint-toggle continuation did not drain within "
            f"{SCHEDULER_CALLBACK_LIMIT} callbacks; remaining={callbacks!r}"
        )
        assert inspector._outer_reconcile_scheduled is False
        assert inspector._outer_reconcile_dirty is False
        assert inspector._outer_reconcile_owner_demand is False
        assert inspector._outer_owner_reconcile_count == baseline + 1


@pytest.mark.asyncio
async def test_inspector_unmount_before_callback_clears_pending_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        inspector = await _open_production_inspector(host, pilot)
        await _settle(pilot, passes=8)
        callbacks: list[tuple[Callable[..., None], tuple[object, ...]]] = []

        def capture_after_refresh(callback, *args) -> None:
            callbacks.append((callback, args))

        monkeypatch.setattr(inspector, "call_after_refresh", capture_after_refresh)
        baseline = inspector._outer_owner_reconcile_count
        inspector.request_outer_reconcile()
        inspector._outer_reconcile_dirty = True
        assert len(callbacks) == 1
        await inspector.remove()
        assert inspector._outer_reconcile_scheduled is False
        assert inspector._outer_reconcile_dirty is False
        assert inspector._outer_reconcile_owner_demand is False
        callback, args = callbacks.pop(0)
        callback(*args)

        assert callbacks == []
        assert inspector._outer_reconcile_scheduled is False
        assert inspector._outer_reconcile_dirty is False
        assert inspector._outer_reconcile_owner_demand is False
        assert inspector._outer_owner_reconcile_count == baseline


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_size", [(120, 30), (80, 24)])
async def test_production_css_uses_uncompressed_header_demand_and_reaches_every_section(
    terminal_size: tuple[int, int],
) -> None:
    """Real CSS keeps complete sections reachable through ordinary outer scroll."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)
    async with host.run_test(size=(120, 30)) as pilot:
        rail = await _open_all_production_context_sections(host, pilot)
        if terminal_size != (120, 30):
            await pilot.resize_terminal(*terminal_size)
            await _settle(pilot, passes=10)
        outer = rail.query_one("#console-left-rail-body")
        cue = rail.query_one("#console-left-rail-outer-hint", Static)
        headers = [
            rail.query_one(f"#console-rail-section-header-{section_id}")
            for section_id in SECTION_IDS
        ]

        def assert_stable_sibling_geometry() -> None:
            direct_children = list(outer.children)
            for current, following in zip(direct_children, direct_children[1:]):
                assert not current.virtual_region.overlaps(following.virtual_region), (
                    current.id,
                    current.virtual_region,
                    following.id,
                    following.virtual_region,
                )
            for section_id in SECTION_IDS:
                bounded = rail.query_one(
                    f"#console-bounded-section-{section_id}", ConsoleBoundedSection
                )
                viewport = bounded.viewport
                hint = bounded.hint
                assert hint not in viewport.children
                assert bounded.region.contains_region(viewport.region), (
                    section_id,
                    bounded.region,
                    viewport.region,
                )
                if hint.display:
                    assert bounded.region.contains_region(hint.region)
                next_header_index = SECTION_IDS.index(section_id) + 1
                if next_header_index < len(SECTION_IDS):
                    next_header = headers[next_header_index]
                    assert not viewport.region.overlaps(next_header.region)
                    if hint.display:
                        assert not hint.region.overlaps(next_header.region)

        header_heights = [header.virtual_region.height for header in headers]
        assert all(height >= 2 for height in header_heights), (
            header_heights,
            outer.content_region.height,
            str(outer.styles.overflow_y),
            cue.display,
        )
        assert str(outer.styles.overflow_y) == "auto"
        assert cue.display is True
        assert all(section.allocation is None for section in _sections(rail))
        assert all(
            (
                section.viewport.content_region.height
                == min(section.desired_content_lines, section.max_content_lines)
            )
            if section.native_scroll_owner is None
            else (
                section.viewport.content_region.height
                == min(
                    section.viewport.virtual_size.height,
                    max(
                        0,
                        section.max_content_lines
                        - (
                            section.desired_content_lines
                            - section.viewport.virtual_size.height
                        ),
                    ),
                )
            )
            for section in _sections(rail)
        )
        assert all(
            str(
                rail.query_one(
                    f"#console-rail-section-toggle-{section_id}", Button
                ).label
            )
            != "[>]"
            for section_id in SECTION_IDS
        )

        assert_stable_sibling_geometry()
        outer.scroll_home(animate=False)
        await pilot.pause()
        assert _shows_outer_hint(cue.renderable)
        for section_id, header in zip(SECTION_IDS, headers):
            bounded = rail.query_one(
                f"#console-bounded-section-{section_id}", ConsoleBoundedSection
            )
            outer.scroll_to(y=header.virtual_region.y, animate=False, immediate=True)
            await pilot.pause()
            assert header.region.overlaps(outer.content_region)
            assert bounded.region.overlaps(outer.content_region)
            if bounded.viewport.region.height:
                assert bounded.viewport.region.overlaps(outer.content_region)


@pytest.mark.asyncio
async def test_mounted_context_activation_never_persists_but_toggle_writes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real ChatScreen mutation, focus, and pointer paths keep write scope."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(120, 30)) as pilot:
        console = host.screen_stack[-1]
        rail = await _open_all_production_context_sections(host, pilot)
        ordinary = next(
            rail.query_one(f"#console-rail-section-toggle-{section_id}", Button)
            for section_id in SECTION_IDS
            if str(
                rail.query_one(
                    f"#console-rail-section-toggle-{section_id}", Button
                ).label
            )
            != "[>]"
            and rail.query_one(
                f"#console-bounded-section-{section_id}", ConsoleBoundedSection
            ).desired_content_lines
            > 0
        )
        ordinary_section = ordinary.id.removeprefix("console-rail-section-toggle-")
        ordinary_header = rail.query_one(
            f"#console-rail-section-header-{ordinary_section}"
        )
        ordinary_body = rail.query_one(
            f"#console-bounded-section-{ordinary_section}", ConsoleBoundedSection
        )
        ordinary.press()
        await _wait_for_rail_condition(
            pilot,
            rail,
            lambda: not ordinary_header.open and ordinary_body.allocation is None,
        )

        persisted: list[tuple[str, dict[str, bool]]] = []
        reconcile_runs = 0
        original_save = console._save_console_rail_preferences
        original_reconcile = rail._run_allocation_reconcile

        def save_spy(
            key: str,
            serialized: dict[str, bool],
            *,
            notify_on_failure: bool = False,
        ):
            persisted.append((key, serialized))
            return original_save(
                key,
                serialized,
                notify_on_failure=notify_on_failure,
            )

        def reconcile_spy() -> None:
            nonlocal reconcile_runs
            reconcile_runs += 1
            original_reconcile()

        monkeypatch.setattr(console, "_save_console_rail_preferences", save_spy)
        monkeypatch.setattr(rail, "_run_allocation_reconcile", reconcile_spy)

        assert str(ordinary.label) != "[>]"
        assert await pilot.click(ordinary)
        await _wait_for_rail_condition(
            pilot,
            rail,
            lambda: ordinary_header.open,
        )
        assert len(persisted) == 1
        assert ordinary_body.allocation is None
        assert str(ordinary.label) != "[>]"
        assert "· no room" not in str(
            rail.query_one(
                f"#console-rail-section-title-{ordinary_section}", Static
            ).renderable
        )
        assert reconcile_runs >= 1
        await _wait_for_idle_context_rail(pilot, console, rail)
        stable_runs = reconcile_runs
        await pilot.pause()
        assert reconcile_runs == stable_runs

        model_toggle = rail.query_one("#console-rail-section-toggle-model", Button)
        model_body = rail.query_one(
            "#console-bounded-section-model", ConsoleBoundedSection
        )
        model_toggle.focus()
        await _wait_for_rail_condition(
            pilot,
            rail,
            lambda: rail._active_section_id == "model",
        )
        assert model_body.allocation is None
        assert len(persisted) == 1

        # TASK-23196 removed the Provider/Model rows from this section --
        # the status bar already shows both. Any Model-section value row
        # exercises the same activation path this test is about.
        provider_value = rail.query_one(
            "#console-model-section-temperature .console-model-section-value", Static
        )
        provider_value.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click(provider_value)
        await _wait_for_rail_condition(
            pilot,
            rail,
            lambda: rail._active_section_id == "model",
        )
        assert len(persisted) == 1
        await _wait_for_idle_context_rail(pilot, console, rail)
        stable_runs = reconcile_runs
        await pilot.pause()
        assert reconcile_runs == stable_runs
        assert rail._allocation_reconcile_scheduled is False


@pytest.mark.asyncio
async def test_local_and_outer_hints_use_distinct_counterfactual_predicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        cue = app.query_one("#console-left-rail-outer-hint", Static)
        session = rail.query_one(
            "#console-bounded-section-details", ConsoleBoundedSection
        )
        session.query_one("#console-rail-section-body-details").styles.min_height = 16
        session.request_reconcile()
        rail.request_allocation_reconcile()
        rail.activate_section("agent")
        await _settle(pilot, passes=8)
        outer = app.query_one("#console-left-rail-body")
        outer.scroll_home(animate=False)
        await pilot.pause()

        local = rail.query_one("#console-bounded-section-details-hint", Static)
        assert local.display is True
        assert str(local.renderable) == LOCAL_HINT
        assert cue.display is True
        assert _shows_outer_hint(cue.renderable)
        cue_region = cue.region
        assert cue_region.height == 1
        cue_update = cue.update
        layout_requests = []

        def record_update(content, *, layout=True):
            layout_requests.append(layout)
            return cue_update(content, layout=layout)

        monkeypatch.setattr(cue, "update", record_update)
        outer.scroll_end(animate=False)
        await pilot.pause()
        assert cue.display is True
        assert str(cue.renderable) == ""
        outer.scroll_home(animate=False)
        await pilot.pause()
        assert _shows_outer_hint(cue.renderable)
        assert cue.region == cue_region
        assert layout_requests and not any(layout_requests)

        await pilot.resize_terminal(60, 200)
        await _settle(pilot, passes=8)
        assert cue.display is False
        assert str(cue.renderable) == ""

        await pilot.resize_terminal(60, 18)
        await _settle(pilot, passes=8)
        outer.scroll_home(animate=False)
        await pilot.pause()
        assert cue.display is True
        assert _shows_outer_hint(cue.renderable)


@pytest.mark.asyncio
async def test_focus_and_pointer_activation_are_transient_and_open_close_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demands = dict.fromkeys(SECTION_IDS, 3)
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 36)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        _force_geometry(rail, viewport_height=28)
        rail.request_allocation_reconcile()
        await _settle(pilot)
        assert rail._active_section_id is None

        configure = rail.query_one("#console-model-section-configure", Button)
        configure.focus()
        await _settle(pilot)
        assert rail._active_section_id == "model"
        assert app.section_toggles == []

        reaction = rail.query_one("#console-character-reaction-open", Button)
        reaction.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click(reaction)
        await _settle(pilot)
        assert rail._active_section_id == "character"
        assert app.section_toggles == []

        rail.apply_section_open("workspace", False)
        await _settle(pilot)
        workspace_toggle = rail.query_one(
            "#console-rail-section-toggle-workspace", Button
        )
        workspace_toggle.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click(workspace_toggle)
        await _settle(pilot)
        assert rail._active_section_id == "workspace"
        assert app.section_toggles == ["workspace"]

        workspace_toggle.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click(workspace_toggle)
        await _settle(pilot)
        # TASK-23199 retired Sessions, so Workspaces now LEADS the rail.
        # `fallback_active_section` prefers the closest valid predecessor and
        # falls forward only when there is none -- closing the first section
        # therefore lands on its successor rather than on what used to sit
        # above it.
        assert rail._active_section_id == "conversations"
        assert app.section_toggles == ["workspace", "workspace"]

        conversations_toggle = rail.query_one(
            "#console-rail-section-toggle-conversations", Button
        )
        conversations_toggle.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click(conversations_toggle)
        await _settle(pilot)
        assert rail._active_section_id == "character"


@pytest.mark.parametrize("owner_name", ("sources", "settings", "run"))
@pytest.mark.asyncio
async def test_inspector_descendant_owners_reconcile_local_then_outer(
    monkeypatch: pytest.MonkeyPatch,
    owner_name: str,
) -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        screen = host.screen_stack[-1]
        await _wait_for_selector(screen, pilot, "#console-settings-summary")
        rail = screen.query_one("#console-right-rail", ConsoleInspectorRail)
        closed_passes = rail._outer_owner_reconcile_count
        screen.query_one("#console-inspector-rail-open", Button).press()
        screen._stop_console_transcript_sync_timer()
        await _wait_for_inspector_quiet(
            pilot, screen, rail, owner_passes_after=closed_passes
        )
        events: list[str] = []
        target_section = {
            "sources": "sources",
            "settings": "session-settings",
            "run": "chat-dictionaries",
        }[owner_name]
        original_local = ConsoleBoundedSection.request_reconcile
        original_outer = rail.request_outer_reconcile

        def observe_local(section: ConsoleBoundedSection) -> None:
            if section.section_id == target_section:
                events.append("local")
            original_local(section)

        def observe_outer() -> None:
            events.append("outer")
            original_outer()

        monkeypatch.setattr(ConsoleBoundedSection, "request_reconcile", observe_local)
        monkeypatch.setattr(rail, "request_outer_reconcile", observe_outer)
        baseline = rail._outer_owner_reconcile_count

        if owner_name == "sources":
            owner = screen.query_one(
                "#console-staged-context-tray", ConsoleStagedContextTray
            )
            owner._on_reconcile = observe_outer
            owner.sync_state(
                replace(
                    owner.state,
                    summary="Sources owner probe",
                    rows=(ConsoleDisplayRow("Source", "ready"),),
                )
            )
        elif owner_name == "settings":
            owner = screen.query_one(
                "#console-settings-summary", ConsoleSettingsSummary
            )
            owner._on_reconcile = observe_outer
            state = replace(owner.state, model_row="Model: owner-path-probe")
            # TASK-42474: a later Console sync republishes the screen's own
            # state; hand it the probe so that sync cannot undo it.
            monkeypatch.setattr(
                screen._context_spend,
                "_build_console_settings_summary_state",
                lambda: state,
            )
            owner.sync_state(state)
        else:
            owner = screen.query_one(
                "#console-run-inspector-state", ConsoleRunInspector
            )
            owner._on_reconcile = observe_outer
            state = replace(
                owner.state,
                dictionary_rows=(
                    ConsoleDisplayRow("Dictionary A", "attached"),
                    ConsoleDisplayRow("Dictionary B", "attached"),
                ),
                world_book_rows=(
                    ConsoleDisplayRow("World Book A", "attached"),
                    ConsoleDisplayRow("World Book B", "attached"),
                ),
            )
            monkeypatch.setattr(
                screen, "_build_console_inspector_state", lambda _launch: state
            )
            owner.sync_state(state)
        await _wait_for_inspector_quiet(
            pilot, screen, rail, owner_passes_after=baseline
        )

        assert "local" in events
        assert "outer" in events
        assert events.index("local") < events.index("outer")
        assert events.count("outer") == 1
        assert rail._outer_owner_reconcile_count == baseline + 1
        assert rail._outer_reconcile_scheduled is False
        assert not any(
            section._reconcile_scheduled
            for section in rail.query(ConsoleBoundedSection)
        )

        section = rail.query_one(
            f"#console-bounded-section-{target_section}", ConsoleBoundedSection
        )
        assert section.desired_content_lines > 0
        assert section.viewport.content_region.height == min(
            section.desired_content_lines, 20
        )
        if owner_name == "sources":
            assert (
                str(
                    rail.query_one("#console-staged-context-summary", Static).renderable
                )
                == "Sources owner probe"
            )
        elif owner_name == "settings":
            assert (
                str(rail.query_one("#console-settings-model-row", Static).renderable)
                == "Model: owner-path-probe"
            )
        else:
            assert rail.query_one("#console-inspector-dictionaries-heading", Static)
            assert rail.query_one("#console-inspector-worldbooks-heading", Static)
            assert rail.query_one("#console-bounded-section-world-books")


@pytest.mark.parametrize("mutation_path", ("sources", "settings", "run"))
@pytest.mark.asyncio
async def test_chat_screen_inspector_mutation_paths_delegate_one_owner_request(
    monkeypatch: pytest.MonkeyPatch,
    mutation_path: str,
) -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        screen = host.screen_stack[-1]
        await _wait_for_selector(screen, pilot, "#console-settings-summary")
        rail = screen.query_one("#console-right-rail", ConsoleInspectorRail)
        closed_passes = rail._outer_owner_reconcile_count
        screen.query_one("#console-inspector-rail-open", Button).press()
        screen._stop_console_transcript_sync_timer()
        await _wait_for_inspector_quiet(
            pilot, screen, rail, owner_passes_after=closed_passes
        )
        target_section = {
            "sources": "sources",
            "settings": "session-settings",
            "run": "chat-dictionaries",
        }[mutation_path]
        events: list[str] = []
        original_local = ConsoleBoundedSection.request_reconcile
        original_outer = rail.request_outer_reconcile

        def observe_local(section: ConsoleBoundedSection) -> None:
            if section.section_id == target_section:
                events.append("local")
            original_local(section)

        def observe_outer() -> None:
            events.append("outer")
            original_outer()

        monkeypatch.setattr(ConsoleBoundedSection, "request_reconcile", observe_local)
        monkeypatch.setattr(rail, "request_outer_reconcile", observe_outer)
        baseline = rail._outer_owner_reconcile_count

        if mutation_path == "sources":
            owner = screen.query_one(
                "#console-staged-context-tray", ConsoleStagedContextTray
            )
            owner._on_reconcile = observe_outer
            # Scope the probe to the tray so a later control-bar sync cannot
            # project the same launch into the Run inspector.
            launch = ConsoleLiveWorkLaunch.from_values(
                source="owner-path", title="Sources ChatScreen probe"
            )
            state = screen._build_console_staged_context_state(launch)
            monkeypatch.setattr(
                screen, "_build_console_staged_context_state", lambda _launch: state
            )
            screen._sync_console_staged_context_tray()
        elif mutation_path == "settings":
            owner = screen.query_one(
                "#console-settings-summary", ConsoleSettingsSummary
            )
            owner._on_reconcile = observe_outer
            state = replace(owner.state, model_row="Model: screen-path-probe")
            # 3e618d7119 moved the builder from the screen to its
            # context-spend owner, which the summary refresh calls.
            monkeypatch.setattr(
                screen._context_spend,
                "_build_console_settings_summary_state",
                lambda: state,
            )
            screen._sync_console_settings_summary()
        else:
            owner = screen.query_one(
                "#console-run-inspector-state", ConsoleRunInspector
            )
            owner._on_reconcile = observe_outer
            state = replace(
                owner.state,
                dictionary_rows=(
                    ConsoleDisplayRow("Screen dictionary A", "attached"),
                    ConsoleDisplayRow("Screen dictionary B", "attached"),
                ),
                world_book_rows=(
                    ConsoleDisplayRow("Screen world book A", "attached"),
                    ConsoleDisplayRow("Screen world book B", "attached"),
                ),
            )
            monkeypatch.setattr(
                screen,
                "_build_console_inspector_state",
                lambda _launch: state,
            )
            await _sync_console_control_bar_now(screen, screen._current_console_rail_state())
        await _wait_for_inspector_quiet(
            pilot, screen, rail, owner_passes_after=baseline
        )

        assert "local" in events
        assert events.index("local") < events.index("outer")
        assert events.count("outer") == 1
        assert rail._outer_owner_reconcile_count == baseline + 1
        assert rail._outer_reconcile_scheduled is False
        assert not any(
            section._reconcile_scheduled
            for section in rail.query(ConsoleBoundedSection)
        )

        section = rail.query_one(
            f"#console-bounded-section-{target_section}", ConsoleBoundedSection
        )
        assert section.desired_content_lines > 0
        assert section.viewport.content_region.height == min(
            section.desired_content_lines, 20
        )


@pytest.mark.asyncio
async def test_console_pending_startup_work_names_each_pending_producer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-42475: each producer, driven pending, is named; a quiet Console names none.

    The checks run with no await in between, so no tick sees the patched
    state. A producer renamed or dropped in the product leaves its name out.
    """
    from tldw_chatbook import config as tldw_config
    from tldw_chatbook.UI.Console_Modules import console_spend_projection as spend
    from tldw_chatbook.UI.Console_Modules.config_sync import replay_whole_console_sync

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        rail = await _open_production_inspector(host, pilot)
        screen = host.screen_stack[-1]

        def pending() -> tuple[str, ...]:
            return screen.console_pending_startup_work()

        async def quiet() -> None:
            await _wait_for_inspector_quiet(pilot, screen, rail, owner_passes_after=None)
            assert pending() == ()

        await quiet()
        for attribute, value, name in (
            ("_console_attach_reconciled", False, "attach not reconciled"),
            ("_console_sync_in_progress", True, "sync in progress"),
            ("_console_sync_requested", True, "sync requested"),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(screen, attribute, value)
                assert pending() == (name,)

        screen._request_console_control_bar_sync(delayed=True)
        assert pending() == ("control-bar sync scheduled",)
        await quiet()
        replay_whole_console_sync(screen)
        assert "control-bar replay owed" in pending()
        await quiet()

        # A subscription chat: the accessor reads the gate the poll recorded,
        # never the credential, so it starts no reader thread (review).
        reads: list[bool] = []

        def credential_status(*, background: bool = False) -> str:
            reads.append(background)
            return "pending"

        with monkeypatch.context() as patch:
            patch.setattr(
                anthropic_subscription, "subscription_credential_status", credential_status
            )
            patch.setattr(screen, "_console_subscription_selected", True)
            names = pending()
            assert reads == [], "the accessor read the credential"
            assert names == ()
            screen._poll_console_credential_readiness()
            assert reads == [True]
            assert "credential read" in pending()
            assert reads == [True], "the accessor read the credential"
        await quiet()
        revision = anthropic_subscription.subscription_readiness_revision()
        with monkeypatch.context() as patch:
            patch.setattr(
                anthropic_subscription,
                "subscription_readiness_revision",
                lambda: revision + 1,
            )
            assert pending() == ("credential poll pass",)
            await quiet()  # The real poll commits the gate it reads now.
        await quiet()
        # A gate the poll read but could not commit (here, config-lock
        # contention): the revision matches what it read, the commit lags.
        held, release = threading.Event(), threading.Event()

        def hold_rebuild_lock() -> None:
            with tldw_config._settings_rebuild_lock():
                held.set()
                release.wait(5)

        owner = threading.Thread(target=hold_rebuild_lock)
        with monkeypatch.context() as patch:
            patch.setattr(
                anthropic_subscription,
                "subscription_readiness_revision",
                lambda: revision + 2,
            )
            owner.start()
            try:
                assert held.wait(3)
                screen._poll_console_credential_readiness()
                assert screen._console_credential_pre_gate_seen[1] == revision + 2
                assert pending() == ("credential poll pass",)
            finally:
                release.set()
                owner.join(3)
            await quiet()
        await quiet()
        # Before the poll's first read nothing is recorded or committed.
        with monkeypatch.context() as patch:
            patch.setattr(screen, "_console_credential_pre_gate_seen", None)
            patch.setattr(screen, "_console_credential_pre_gate", None)
            assert pending() == ("credential poll pass",)
        await quiet()

        refreshed = []

        @spend.retry_after_config_rebuild
        def _probe_config_refresh(_screen) -> None:
            refreshed.append(_screen)

        with monkeypatch.context() as patch:
            patch.setattr(tldw_config, "config_read_would_wait", lambda: True)
            _probe_config_refresh(screen)
        assert pending() == ("config retry _probe_config_refresh",)
        await quiet()
        assert refreshed == [screen]

        # TASK-48992: a background config read that a busy lock refused.
        projection = screen._console_readiness_config_projection

        async def refuse_one_read() -> None:
            held.clear()
            release.clear()
            owner = threading.Thread(target=hold_rebuild_lock)
            owner.start()
            try:
                assert held.wait(3)
                projection.run(lambda: None, life=0.0)
                await projection._settled.wait()
                assert "config read retry" in pending()
            finally:
                release.set()
                owner.join(3)

        projection.at -= projection.max_age  # Stale, so the retry must read.
        await refuse_one_read()
        await quiet()
        assert projection._retry_delay == 0.0, "the retry never read again"
        # A retry can start no read (the display is still fresh), so no good
        # read clears the failure; the name must go with the retry itself.
        with monkeypatch.context() as patch:
            patch.setattr(screen, "_request_console_control_bar_sync", lambda **_: None)
            await refuse_one_read()
            async with asyncio.timeout(5):
                while "config read retry" in pending():
                    await pilot.pause(0.01)
            assert projection._retry_delay > 0.0, "a read ran; this proves nothing"
        await quiet()

        release = asyncio.Event()
        screen.run_worker(release.wait(), name="console-probe")
        app_worker = screen.app.run_worker(release.wait(), name="app-probe")
        assert pending() == ("worker console-probe",)  # Not the app's own.
        release.set()
        await app_worker.wait()
        await quiet()


@pytest.mark.asyncio
async def test_pointer_activation_preserves_the_pressed_toggle_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Activation reflow cannot turn a Details press into a neighboring press."""

    demands = dict.fromkeys(SECTION_IDS, 3)
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        rail.apply_section_open("details", False)
        await _settle(pilot)
        details = rail.query_one("#console-rail-section-toggle-details", Button)
        details.scroll_visible(animate=False)
        await pilot.pause()

        assert await pilot.click(details)
        await _settle(pilot)

        assert app.section_toggles == ["details"]
        assert rail._active_section_id == "details"
        assert rail._pointer_activation_pending is None
        assert rail._pointer_activation_waits_for_button is False
        await _settle(pilot)
        assert app.section_toggles == ["details"]
        assert rail._active_section_id == "details"


@pytest.mark.asyncio
@pytest.mark.parametrize("remove_pressed_section", [False, True])
async def test_canceled_header_press_releases_pointer_activation_latch(
    monkeypatch: pytest.MonkeyPatch,
    remove_pressed_section: bool,
) -> None:
    """A drag-away or removed press cannot block later focus reconciliation."""

    demands = dict.fromkeys(SECTION_IDS, 3)
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        requests = 0
        original_request = rail.request_allocation_reconcile

        def request_spy() -> None:
            nonlocal requests
            requests += 1
            original_request()

        monkeypatch.setattr(rail, "request_allocation_reconcile", request_spy)
        pressed = rail.query_one("#console-rail-section-toggle-details", Button)
        release = rail.query_one("#console-rail-section-title-model", Static)
        pressed_offset = pressed.region.offset
        pressed.post_message(
            MouseDown(
                pressed,
                0,
                0,
                0,
                0,
                1,
                False,
                False,
                False,
                screen_x=pressed_offset.x,
                screen_y=pressed_offset.y,
            )
        )
        await pilot.pause()
        assert rail._pointer_activation_pending == "details"
        assert rail._pointer_activation_waits_for_button is True

        if remove_pressed_section:
            await rail.query_one("#console-rail-section-header-details").remove()
            await rail.query_one("#console-bounded-section-details").remove()
        release_offset = release.region.offset
        release.post_message(
            MouseUp(
                release,
                0,
                0,
                0,
                0,
                1,
                False,
                False,
                False,
                screen_x=release_offset.x,
                screen_y=release_offset.y,
            )
        )
        await _settle(pilot)

        assert app.section_toggles == []
        assert rail._pointer_activation_pending is None
        assert rail._pointer_activation_waits_for_button is False
        cleanup_requests = requests
        configure = rail.query_one("#console-model-section-configure", Button)
        configure.focus()
        await _settle(pilot)
        assert requests > cleanup_requests
        assert app.section_toggles == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("removed_section", "expected_fallback"),
    (("character", "conversations"), ("agent", "model")),
)
async def test_absent_active_section_falls_back_in_stable_descriptor_order(
    monkeypatch: pytest.MonkeyPatch,
    removed_section: str,
    expected_fallback: str,
) -> None:
    demands = dict.fromkeys(SECTION_IDS, 4)
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 36)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        rail.activate_section(removed_section)
        await _settle(pilot)
        await rail.query_one(f"#console-rail-section-header-{removed_section}").remove()
        await rail.query_one(f"#console-bounded-section-{removed_section}").remove()
        rail.request_allocation_reconcile()
        await _settle(pilot)

        assert rail._active_section_id == expected_fallback


@pytest.mark.asyncio
async def test_pointer_boundary_owns_header_title_nested_body_and_viewport_but_not_wheel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demands = dict.fromkeys(SECTION_IDS, 0)
    demands["workspace"] = 4
    demands["model"] = 20
    demands["character"] = 4
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        _force_geometry(rail, viewport_height=18)
        rail.request_allocation_reconcile()
        await _settle(pilot)

        model = rail.query_one("#console-bounded-section-model", ConsoleBoundedSection)
        model.query_one("#console-rail-section-body-model").styles.min_height = 20
        rail.request_allocation_reconcile()
        await _settle(pilot)
        viewport = model.viewport
        assert viewport.can_focus is True

        wheel = MouseScrollDown(
            viewport,
            0,
            0,
            0,
            1,
            0,
            False,
            False,
            False,
        )
        viewport.post_message(wheel)
        await pilot.pause()
        assert rail._active_section_id is None

        viewport.post_message(MouseDown(viewport, 0, 0, 0, 0, 1, False, False, False))
        viewport.post_message(MouseUp(viewport, 0, 0, 0, 0, 1, False, False, False))
        await _settle(pilot)
        assert rail._active_section_id == "model"

        title = rail.query_one("#console-rail-section-title-workspace", Static)
        title.scroll_visible(animate=False)
        await pilot.pause()
        title.post_message(MouseDown(title, 0, 0, 0, 0, 1, False, False, False))
        title.post_message(MouseUp(title, 0, 0, 0, 0, 1, False, False, False))
        await _settle(pilot)
        assert rail._active_section_id == "workspace"

        avatar_child = rail.query_one("#console-character-avatar Static", Static)
        assert avatar_child.focusable is False
        avatar_child.post_message(
            MouseDown(avatar_child, 0, 0, 0, 0, 1, False, False, False)
        )
        avatar_child.post_message(
            MouseUp(avatar_child, 0, 0, 0, 0, 1, False, False, False)
        )
        await _settle(pilot)
        assert rail._active_section_id == "character"


@pytest.mark.asyncio
async def test_overflow_focus_order_and_recovery_stay_within_context_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demands = dict.fromkeys(SECTION_IDS, 0)
    demands["model"] = 20
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        _force_geometry(rail, viewport_height=18)
        rail.request_allocation_reconcile()
        await _settle(pilot)

        toggle = rail.query_one("#console-rail-section-toggle-model", Button)
        model = rail.query_one("#console-bounded-section-model")
        model.query_one("#console-rail-section-body-model").styles.min_height = 20
        model.request_reconcile()
        rail.request_allocation_reconcile()
        await _settle(pilot)
        viewport = model.viewport
        configure = rail.query_one("#console-model-section-configure", Button)
        next_toggle = rail.query_one("#console-rail-section-toggle-agent", Button)
        assert viewport.can_focus is True

        toggle.focus()
        await pilot.press("tab")
        assert app.focused is viewport
        title = rail.query_one("#console-rail-section-title-model", Static)
        assert "underline" in str(title.styles.text_style)
        await pilot.press("tab")
        assert app.focused is configure
        await pilot.press("tab")
        assert app.focused is next_toggle
        await pilot.press("shift+tab")
        assert app.focused is configure
        await pilot.press("shift+tab")
        assert app.focused is viewport
        await pilot.press("shift+tab")
        assert app.focused is toggle

        outer = rail.query_one("#console-left-rail-body")
        collapse = rail.query_one("#console-context-rail-collapse", Button)
        outer.can_focus = True
        outer.focus()
        await pilot.pause()
        assert "underline" in str(collapse.styles.text_style)
        assert "underline" not in str(title.styles.text_style)

        body = rail.query_one("#console-rail-section-body-model")
        first = Button("First", id="context-recovery-first", compact=True)
        second = Button("Second", id="context-recovery-second", compact=True)
        await body.mount(second, before=configure)
        await body.mount(first, before=second)
        await _settle(pilot)
        first.focus()
        await pilot.pause()
        await first.remove()
        rail.request_allocation_reconcile()
        await _settle(pilot)
        assert app.focused is second

        viewport.focus()
        await pilot.pause()
        demands["model"] = 1
        rail.request_allocation_reconcile()
        await _settle(pilot)
        assert viewport.can_focus is False
        assert app.focused is second


@pytest.mark.asyncio
async def test_focus_recovery_prefers_next_from_removed_target_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demands = dict.fromkeys(SECTION_IDS, 0)
    demands["model"] = 20
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        body = rail.query_one("#console-rail-section-body-model")
        configure = rail.query_one("#console-model-section-configure", Button)
        first = Button("First", id="context-next-first", compact=True)
        second = Button("Second", id="context-next-second", compact=True)
        third = Button("Third", id="context-next-third", compact=True)
        await body.mount(first, second, third, before=configure)
        await _settle(pilot)

        second.focus()
        await pilot.pause()
        await third.remove()
        await second.remove()
        rail.request_allocation_reconcile()
        await _settle(pilot)

        assert app.focused is configure


@pytest.mark.parametrize(
    "signal_order",
    ["rail_then_bounded", "bounded_then_rail"],
)
@pytest.mark.asyncio
async def test_context_focus_recovery_coalesces_adversarial_signal_order(
    monkeypatch: pytest.MonkeyPatch,
    signal_order: str,
) -> None:
    demands = dict.fromkeys(SECTION_IDS, 0)
    demands["model"] = 20
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        model = rail.query_one("#console-bounded-section-model", ConsoleBoundedSection)
        body = rail.query_one("#console-rail-section-body-model")
        configure = rail.query_one("#console-model-section-configure", Button)
        first = Button("First", id=f"context-order-first-{signal_order}")
        second = Button("Second", id=f"context-order-second-{signal_order}")
        await body.mount(first, second, before=configure)
        await _settle(pilot)
        first.focus()
        await pilot.pause()
        app.screen.set_focus(model.viewport)

        callbacks: list[tuple[Callable[..., None], tuple[object, ...]]] = []
        monkeypatch.setattr(
            rail,
            "call_after_refresh",
            lambda callback, *args: callbacks.append((callback, args)),
        )
        signals = {
            "rail": lambda: rail._ensure_focus_recovery("model"),
            "bounded": lambda: rail.recover_section_focus("model"),
        }
        for signal in signal_order.split("_then_"):
            signals[signal]()

        incident = rail._pending_focus_recoveries["model"]
        recovery_callbacks = [
            (callback, args)
            for callback, args in callbacks
            if callback.__name__ == "_recover_pending_focus"
        ]
        assert len(recovery_callbacks) == 1
        assert recovery_callbacks[0][1] == ("model", incident)

        await first.remove()
        callback, args = recovery_callbacks[0]
        callback(*args)

        assert app.focused is second
        assert rail._pending_focus_recoveries == {}
        assert model._focused_descendant is second
        assert model._focus_recovery_notified is True

        model._recover_removed_focus_target()
        rail.recover_section_focus("model")
        assert app.focused is second
        assert rail._pending_focus_recoveries == {}


@pytest.mark.asyncio
async def test_context_focus_recovery_prefers_same_id_remount_over_ordinal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demands = dict.fromkeys(SECTION_IDS, 0)
    demands["model"] = 20
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        body = rail.query_one("#console-rail-section-body-model")
        configure = rail.query_one("#console-model-section-configure", Button)
        original = Button("Original", id="context-stable-remount")
        ordinal = Button("Ordinal", id="context-stable-ordinal")
        await body.mount(original, ordinal, before=configure)
        await _settle(pilot)
        original.focus()
        await pilot.pause()

        callbacks: list[tuple[Callable[..., None], tuple[object, ...]]] = []
        monkeypatch.setattr(
            rail,
            "call_after_refresh",
            lambda callback, *args: callbacks.append((callback, args)),
        )
        incident = rail._ensure_focus_recovery("model")
        await original.remove()
        replacement = Button("Replacement", id="context-stable-remount")
        await body.mount(replacement)
        await pilot.pause()

        callback, args = next(
            (callback, args)
            for callback, args in callbacks
            if callback.__name__ == "_recover_pending_focus"
        )
        assert args == ("model", incident)
        callback(*args)

        assert app.focused is replacement
        assert app.focused is not ordinal
        assert rail._pending_focus_recoveries == {}


class _SlowUnmount(Static):
    """A row whose teardown takes a while, like a large tray's rebuild."""

    async def on_unmount(self) -> None:
        await asyncio.sleep(0.3)


class _RebuildingRows(RecomposeCaptureGuard, Vertical):
    """A guarded container that rebuilds its rows in place, as the tray does."""

    DEFAULT_CSS = "_RebuildingRows { height: auto; }"

    def compose(self) -> ComposeResult:
        yield Button("Neighbour", id="context-rebuild-neighbour", compact=True)
        yield _SlowUnmount("slow teardown")
        yield Button("Row", id="context-rebuild-row", compact=True)


@pytest.mark.asyncio
async def test_focus_recovery_waits_for_the_focused_rows_own_rebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-33621.12: a container rebuilding the focused row keeps its focus.

    Live, closing Console's Save .md… prompt re-synced the Conversations tray,
    whose recompose removed the focused row control. The rail's focus recovery
    then ran before the replacement row was mounted: nothing matched the row's
    id yet (`controls` was `[]` or held only "New conversation"), so the index
    fallback stranded focus there -- 2 of 6 Escape runs. Recovery must wait for
    the rebuild and land on the replacement with the same id. The slow sibling
    holds the rebuild's teardown open, the window the live tray left open.
    """
    demands = dict.fromkeys(SECTION_IDS, 0)
    demands["model"] = 20
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        body = rail.query_one("#console-rail-section-body-model")
        configure = rail.query_one("#console-model-section-configure", Button)
        rows = _RebuildingRows()
        await body.mount(rows, before=configure)
        await _settle(pilot)
        original = rows.query_one("#context-rebuild-row", Button)
        original.focus()
        await pilot.pause()
        assert app.focused is original

        rows.refresh(recompose=True)
        await pilot.pause(0.8)
        await _settle(pilot)

        focused = app.focused
        assert focused is not original, "the rebuild did not replace the row"
        assert focused is not None and focused.id == "context-rebuild-row", (
            f"focus was stranded on {focused!r}"
        )
        assert focused.is_attached
        assert rail._pending_focus_recoveries == {}


@pytest.mark.asyncio
async def test_focus_moved_while_recovery_waits_for_a_rebuild_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-33621.12 review: waiting for a rebuild must not undo a newer move.

    While the incident waits (up to 2 s) for the rebuilding rows, the user
    moves focus to another control in the SAME section -- Tab, Down, a click.
    Only focus leaving the rail used to cancel the wait, so the recovery
    later snapped focus back onto the rebuilt row.
    """
    demands = dict.fromkeys(SECTION_IDS, 0)
    demands["model"] = 20
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        body = rail.query_one("#console-rail-section-body-model")
        configure = rail.query_one("#console-model-section-configure", Button)
        rows = _RebuildingRows()
        await body.mount(rows, before=configure)
        await _settle(pilot)
        rows.query_one("#context-rebuild-row", Button).focus()
        await pilot.pause()

        rows.refresh(recompose=True)
        # Plain sleeps: `pilot.pause()` waits for the screen to go idle,
        # which is only after the rebuild has finished.
        for _ in range(200):
            if rows.recompose_in_flight and "model" in rail._pending_focus_recoveries:
                break
            await asyncio.sleep(0.005)
        else:
            raise AssertionError("recovery never started waiting for the rebuild")
        configure.focus()
        await pilot.pause(0.8)
        await _settle(pilot)

        assert rows.recompose_in_flight is False
        assert app.focused is configure, f"focus was moved to {app.focused!r}"
        assert rail._pending_focus_recoveries == {}


@pytest.mark.asyncio
async def test_stale_context_focus_recovery_callback_cannot_consume_new_incident(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        body = rail.query_one("#console-rail-section-body-model")
        configure = rail.query_one("#console-model-section-configure", Button)
        first = Button("First", id="context-stale-first")
        second = Button("Second", id="context-stale-second")
        outside = Button("Outside", id="context-stale-outside")
        await body.mount(first, second, before=configure)
        await app.screen.mount(outside)
        await _settle(pilot)

        callbacks: list[tuple[Callable[..., None], tuple[object, ...]]] = []
        monkeypatch.setattr(
            rail,
            "call_after_refresh",
            lambda callback, *args: callbacks.append((callback, args)),
        )
        first.focus()
        rail._record_section_focus("model", first)
        stale_incident = rail._ensure_focus_recovery("model")
        stale_callback, stale_args = next(
            (callback, args)
            for callback, args in callbacks
            if callback.__name__ == "_recover_pending_focus"
        )

        app.screen.set_focus(outside)
        rail._clear_focus_owner_if_focus_left()
        app.screen.set_focus(second)
        rail._record_section_focus("model", second)
        current_incident = rail._ensure_focus_recovery("model")
        assert current_incident is not stale_incident

        stale_callback(*stale_args)

        assert app.focused is second
        assert rail._pending_focus_recoveries == {"model": current_incident}


@pytest.mark.asyncio
async def test_semantic_focus_incident_releases_widget_history_before_unmount(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        target = rail.query_one("#console-model-section-configure", Button)
        target.focus()
        await pilot.pause()

        callbacks: list[tuple[Callable[..., None], tuple[object, ...]]] = []
        monkeypatch.setattr(
            rail,
            "call_after_refresh",
            lambda callback, *args: callbacks.append((callback, args)),
        )
        incident = rail._ensure_focus_recovery("model")

        assert incident is not None
        assert incident.target_id == target.id
        assert "model" not in rail._section_focus_history
        assert rail._pending_focus_recoveries == {"model": incident}
        assert not _contains_widget_reference(rail._pending_focus_recoveries)

        callback, args = next(
            (callback, args)
            for callback, args in callbacks
            if callback.__name__ == "_recover_pending_focus"
        )
        await rail.remove()
        assert not _contains_widget_reference(rail._pending_focus_recoveries)
        callback(*args)

        assert rail._section_focus_history == {}
        assert rail._pending_focus_recoveries == {}


@pytest.mark.asyncio
async def test_active_reveal_queue_retains_only_identity_across_target_and_rail_removal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _RailHarness()

    async with app.run_test(size=(60, 18)) as pilot:
        await _settle(pilot, passes=8)
        rail = app.query_one(ConsoleLeftRail)
        outer = rail.query_one("#console-left-rail-body")
        target = rail.query_one("#console-character-reaction-open", Button)
        target.focus()
        await pilot.pause()

        callbacks: list[tuple[Callable[..., None], tuple[object, ...]]] = []
        monkeypatch.setattr(
            rail,
            "call_after_refresh",
            lambda callback, *args: callbacks.append((callback, args)),
        )
        rail.activate_section(
            "character",
            request_reconcile=False,
            reveal_target=target,
        )
        assert rail._pending_active_reveal is not None
        assert not _contains_widget_reference(rail._pending_active_reveal)

        rail._queue_pending_active_reveal()
        callback, args = callbacks.pop(0)
        assert not _contains_widget_reference(args)
        await target.remove()
        outer.scroll_home(animate=False, immediate=True)
        callback(*args)
        assert outer.scroll_y == 0
        assert rail._pending_active_reveal is None

        rail.activate_section("model", request_reconcile=False)
        rail._queue_pending_active_reveal()
        # TASK-25715 finding 2, resolved 2026-09-01: pop(0) here assumed the
        # reveal callback is first in the capture list, but activate_section
        # can schedule _prepare_allocation_reconcile ahead of it (probe
        # evidence: on failing runs pop(0) returned the reconcile with the
        # reveal still queued behind it). Invoking the reconcile by hand
        # after rail.remove() then crashed on the rail-body query -- a flake
        # whose rate tracked unrelated scheduling changes (~1/60 before the
        # TASK-25888/26836 refresh reshaping, ~1/2 after). Select the reveal
        # by IDENTITY; the schedule order of its neighbours is not this
        # test's contract.
        reveal_index = next(
            index
            for index, (candidate, _args) in enumerate(callbacks)
            if getattr(candidate, "__qualname__", "").endswith(
                "._reveal_active_section"
            )
        )
        callback, args = callbacks.pop(reveal_index)
        assert not _contains_widget_reference(args)
        await rail.remove()
        callback(*args)
        assert rail._pending_active_reveal is None


@pytest.mark.asyncio
async def test_focus_recovery_uses_previous_only_then_header_then_context_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demands = dict.fromkeys(SECTION_IDS, 0)
    demands["model"] = 20
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        _force_geometry(rail, viewport_height=18)
        rail.request_allocation_reconcile()
        await _settle(pilot)
        body = rail.query_one("#console-rail-section-body-model")
        body.styles.min_height = 20
        configure = rail.query_one("#console-model-section-configure", Button)
        first = Button("First", id="context-tier-first", compact=True)
        second = Button("Second", id="context-tier-second", compact=True)
        third = Button("Third", id="context-tier-third", compact=True)
        await body.mount(first, second, third, before=configure)
        await _settle(pilot)

        configure.disabled = True
        second.focus()
        await pilot.pause()
        await third.remove()
        await second.remove()
        rail.request_allocation_reconcile()
        await _settle(pilot)
        assert app.focused is first

        first.focus()
        await pilot.pause()
        await first.remove()
        rail.request_allocation_reconcile()
        await _settle(pilot)
        header_toggle = rail.query_one("#console-rail-section-toggle-model", Button)
        assert app.focused is header_toggle

        model = rail.query_one("#console-bounded-section-model", ConsoleBoundedSection)
        assert model.viewport.can_focus is True
        model.viewport.focus()
        await rail.query_one("#console-rail-section-header-model").remove()
        demands["model"] = 1
        model.request_reconcile()
        await _settle(pilot)
        assert app.focused is rail.query_one("#console-context-rail-collapse", Button)


@pytest.mark.asyncio
async def test_focus_recovery_does_not_steal_valid_outside_focus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demands = dict.fromkeys(SECTION_IDS, 3)
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        body = rail.query_one("#console-rail-section-body-model")
        configure = rail.query_one("#console-model-section-configure", Button)
        intentional = Button(
            "Intentional", id="context-intentional-reentry", compact=True
        )
        target = Button("Target", id="context-owned-before-outside", compact=True)
        outside = Button("Outside", id="outside-context-focus", compact=True)
        await body.mount(intentional, target, before=configure)
        await app.screen.mount(outside)
        await _settle(pilot)
        target.focus()
        await pilot.pause()
        outside.focus()
        await target.remove()
        rail.request_allocation_reconcile()
        await _settle(pilot)

        assert app.focused is outside

        intentional.focus()
        await _settle(pilot)
        assert app.focused is intentional


@pytest.mark.asyncio
async def test_new_rail_remount_resets_active_and_demand_shrink_clamps_local_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demands = dict.fromkeys(SECTION_IDS, 0)
    demands["model"] = 20
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        _force_geometry(rail, viewport_height=18)
        body = rail.query_one("#console-rail-section-body-model")
        body.styles.min_height = 20
        rail.activate_section("model")
        await _settle(pilot)
        model = rail.query_one("#console-bounded-section-model", ConsoleBoundedSection)
        model.viewport.scroll_end(animate=False)
        await pilot.pause()
        assert model.viewport.scroll_y > 0

        demands["model"] = 2
        body.styles.min_height = 2
        rail.request_allocation_reconcile()
        await _settle(pilot)
        assert model.viewport.scroll_y <= model.viewport.max_scroll_y

        await rail.remove()
        replacement = app.build_rail()
        await app.screen.mount(replacement)
        await _settle(pilot)
        assert replacement._active_section_id is None


@pytest.mark.asyncio
async def test_active_section_falls_back_when_content_disappears_and_offsets_survive_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demands = dict.fromkeys(SECTION_IDS, 20)
    _install_demands(monkeypatch, demands)
    app = _RailHarness()

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        _force_geometry(rail, viewport_height=18)
        rail.activate_section("agent")
        await _settle(pilot)
        agent = rail.query_one("#console-bounded-section-agent")
        agent.query_one("#console-rail-section-body-agent").styles.min_height = 20
        agent.request_reconcile()
        rail.request_allocation_reconcile()
        await _settle(pilot)
        agent.viewport.scroll_to(y=2, animate=False, immediate=True)
        await pilot.pause()
        retained_offset = agent.viewport.scroll_y
        assert retained_offset > 0

        rail.sync_workspace_context(_workspace_state())
        await _settle(pilot)
        assert agent.viewport.scroll_y == retained_offset
        assert rail._active_section_id == "agent"

        rail.display = False
        await _settle(pilot)
        rail.display = True
        rail.request_allocation_reconcile()
        await _settle(pilot)
        assert agent.viewport.scroll_y == retained_offset
        assert rail._active_section_id == "agent"

        demands["agent"] = 0
        rail.request_allocation_reconcile()
        await _settle(pilot)
        assert rail._active_section_id == "model"


# --- TASK-21117: the Inspector's pure-scroll path -----------------------------

WHEEL_NOTCH_BOUND = 24


def _post_wheel(body: VerticalScroll, *, down: bool) -> None:
    """Post one real terminal wheel notch at the Inspector's outer body."""

    event_type = MouseScrollDown if down else MouseScrollUp
    body.post_message(event_type(body, 0, 0, 0, 1, 0, False, False, False))


def _arm_rail_layout_probe(
    monkeypatch: pytest.MonkeyPatch,
    rail: ConsoleInspectorRail,
    body: VerticalScroll,
) -> list[str]:
    """Record every whole-rail ``refresh(layout=True)`` with its scroll offset."""

    observed: list[str] = []
    original_refresh = rail.refresh

    def counting_refresh(*regions, **kwargs):
        if kwargs.get("layout"):
            observed.append(f"layout refresh at scroll_y={body.scroll_y}")
        return original_refresh(*regions, **kwargs)

    monkeypatch.setattr(rail, "refresh", counting_refresh)
    return observed


async def _wheel_to_bottom(pilot, body: VerticalScroll) -> int:
    """Wheel down until the body is parked at the bottom; return the notches."""

    notches = 0
    for _ in range(WHEEL_NOTCH_BOUND):
        if body.scroll_y >= body.max_scroll_y:
            return notches
        _post_wheel(body, down=True)
        await _settle(pilot, passes=3)
        notches += 1
    pytest.fail(
        f"outer body never reached the bottom within {WHEEL_NOTCH_BOUND} notches "
        f"(scroll_y={body.scroll_y}, max_scroll_y={body.max_scroll_y})"
    )


@pytest.mark.asyncio
async def test_pure_inspector_scroll_never_relayouts_the_rail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wheel gesture repaints only the outer hint copy, never the rail layout."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        inspector = await _open_production_inspector(host, pilot)
        outer = inspector.query_one("#console-inspector-rail-body", VerticalScroll)
        hint = inspector.query_one("#console-inspector-outer-scroll-hint", Static)
        await outer.remove_children()
        content = Static("pure scroll content", id="pure-scroll-outer-demand")
        content.styles.height = outer.content_region.height + 8
        await outer.mount(content)
        screen = host.screen_stack[-1]
        requested = inspector._outer_owner_reconcile_count
        inspector.request_outer_reconcile()
        await _wait_for_inspector_quiet(
            pilot, screen, inspector, owner_passes_after=requested
        )

        assert hint.display is True
        assert _shows_outer_hint(hint.renderable)
        assert outer.scroll_y == 0
        assert outer.max_scroll_y > 0
        assert inspector._outer_reconcile_scheduled is False

        observed = _arm_rail_layout_probe(monkeypatch, inspector, outer)
        owner_passes = inspector._outer_owner_reconcile_count
        # The copy is repainted without a layout pass, which is only sound
        # while the slot's height is pinned: hold that geometry to account.
        hint_region = hint.region
        assert hint_region.height == 1
        # Record what the scroll path writes to the slot. Both halves of the
        # repaint -- layout=False, and the skip when the copy is unchanged --
        # are measured optimizations, so assert them instead of trusting the
        # source to keep saying so.
        hint_writes: list[tuple[str, object]] = []
        original_hint_update = hint.update

        def recording_update(content: object = "", **kwargs: object):
            hint_writes.append((str(content), kwargs.get("layout", True)))
            return original_hint_update(content, **kwargs)

        monkeypatch.setattr(hint, "update", recording_update)

        notches = await _wheel_to_bottom(pilot, outer)
        assert notches >= 2, "the probe must cover several wheel frames"
        assert outer.scroll_y == outer.max_scroll_y
        # Reaching the bottom is the one thing a pure scroll DOES change.
        assert str(hint.renderable) == ""

        for _ in range(notches):
            _post_wheel(outer, down=False)
            await _settle(pilot, passes=3)
        assert outer.scroll_y == 0
        assert _shows_outer_hint(hint.renderable)
        assert hint.display is True
        assert hint.region == hint_region
        rendered = "\n".join(
            "".join(segment.text for segment in strip)
            for strip in host.screen_stack[-1]._compositor.render_strips()
        )
        assert OUTER_HINT_MARKER in rendered, (
            "the repainted copy must reach the compositor"
        )

        assert observed == [], (
            f"{2 * notches} pure wheel frames forced {len(observed)} whole-rail "
            f"layout refreshes: {observed}"
        )

        # The same gesture delivered as one coalesced burst -- the shape the
        # audit measured (~2-3 layout passes survive the existing coalescing).
        burst = list(observed)
        for _ in range(notches):
            _post_wheel(outer, down=True)
        await _wait_for_inspector_quiet(
            pilot,
            screen,
            inspector,
            owner_passes_after=None,
            until=lambda: outer.scroll_y == outer.max_scroll_y,
        )
        assert outer.scroll_y == outer.max_scroll_y
        assert str(hint.renderable) == ""
        assert observed == burst, (
            f"a coalesced {notches}-notch wheel burst forced "
            f"{len(observed) - len(burst)} whole-rail layout refreshes: "
            f"{observed[len(burst) :]}"
        )

        assert inspector._outer_owner_reconcile_count == owner_passes
        assert inspector._outer_reconcile_scheduled is False

        # The fold copy is the only thing the scroll path writes.
        frames = 3 * notches
        assert hint_writes, "the gesture must repaint the fold copy at least once"
        assert all(layout is False for _copy, layout in hint_writes), (
            "the scroll path must repaint the fold copy without a layout pass "
            f"(the slot's height is pinned): {hint_writes}"
        )
        assert len(hint_writes) <= 4, (
            f"{frames} scroll frames wrote the fold copy {len(hint_writes)} "
            f"times -- the unchanged-copy skip is gone: {hint_writes}"
        )


@pytest.mark.asyncio
async def test_inspector_section_collapse_still_runs_the_full_reconcile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real section demand keeps the layout + refold path the scroll path skips."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        inspector = await _open_production_inspector(host, pilot)
        outer = inspector.query_one("#console-inspector-rail-body", VerticalScroll)
        hint = inspector.query_one("#console-inspector-outer-scroll-hint", Static)
        tray = inspector.query_one(
            "#console-staged-context-tray", ConsoleStagedContextTray
        )
        sources = tray.query_one(
            "#console-bounded-section-sources", ConsoleBoundedSection
        )
        await sources.viewport.remove_children()
        await sources.viewport.mount(
            Static(
                "\n".join(f"source content {row}" for row in range(21)),
                id="collapse-probe-content",
            )
        )
        screen = host.screen_stack[-1]
        requested = inspector._outer_owner_reconcile_count
        sources.request_reconcile()
        inspector.request_outer_reconcile()
        await _wait_for_inspector_quiet(
            pilot, screen, inspector, owner_passes_after=requested
        )
        assert sources.display is True
        assert hint.display is True
        assert inspector._outer_reconcile_scheduled is False

        observed = _arm_rail_layout_probe(monkeypatch, inspector, outer)

        # Collapse the section: a real demand change, not a scroll. No explicit
        # reconcile request -- the collapse must reach the outer fold through
        # the body's own committed-geometry trigger, exactly as production does.
        sources.display = False
        await _wait_for_inspector_quiet(
            pilot, screen, inspector, owner_passes_after=None, until=lambda: bool(observed)
        )
        assert observed, "a section collapse must still take the full reconcile path"
        _assert_outer_fold_contract(inspector, outer, hint)

        collapsed_refreshes = len(observed)
        sources.display = True
        await _wait_for_inspector_quiet(
            pilot,
            screen,
            inspector,
            owner_passes_after=None,
            until=lambda: len(observed) > collapsed_refreshes,
        )
        assert len(observed) > collapsed_refreshes, (
            "re-expanding the section must reconcile the outer fold too"
        )
        assert hint.display is True
        assert _shows_outer_hint(hint.renderable)
        _assert_outer_fold_contract(inspector, outer, hint)


def _assert_outer_fold_contract(
    inspector: ConsoleInspectorRail,
    outer: VerticalScroll,
    hint: Static,
) -> None:
    """Assert the live geometry still satisfies the outer-hint predicate."""

    assert inspector._outer_reconcile_scheduled is False
    desired_rows = max(
        (
            child.virtual_region_with_margin.bottom
            for child in outer.children
            if child.display
        ),
        default=0,
    )
    hint_rows = hint.region.height if hint.display else 0
    viewport_without_hint = outer.content_region.height + hint_rows
    assert viewport_without_hint > 0
    assert hint.display is outer_hint_required(desired_rows, viewport_without_hint)
    assert outer.scroll_y <= max(0, outer.max_scroll_y)
    should_show_copy = (
        hint.display and outer.max_scroll_y > 0 and outer.scroll_y < outer.max_scroll_y
    )
    assert _shows_outer_hint(hint.renderable) is should_show_copy


@pytest.mark.asyncio
async def test_scroll_cost_probe_still_detects_pre_split_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation arm: restore the old routing and the probe must go red.

    Without this arm the zero-refresh assertion above could silently stop
    measuring its subject (a probe that can no longer see the defect passes
    forever). Restoring the pre-split ``watch_scroll_y`` -> geometry reconcile
    routing must make the same gesture cost whole-rail layout passes again.
    """

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ProductionConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        inspector = await _open_production_inspector(host, pilot)
        outer = inspector.query_one("#console-inspector-rail-body", VerticalScroll)
        await outer.remove_children()
        content = Static("pre-split routing", id="pre-split-outer-demand")
        content.styles.height = outer.content_region.height + 8
        await outer.mount(content)
        requested = inspector._outer_owner_reconcile_count
        inspector.request_outer_reconcile()
        await _wait_for_inspector_quiet(
            pilot, host.screen_stack[-1], inspector, owner_passes_after=requested
        )
        assert outer.max_scroll_y > 0
        assert inspector._outer_reconcile_scheduled is False

        def legacy_watch_scroll_y(self, old_value: float, new_value: float) -> None:
            VerticalScroll.watch_scroll_y(self, old_value, new_value)
            if old_value != new_value:
                self._on_geometry_changed()

        monkeypatch.setattr(
            type(outer), "watch_scroll_y", legacy_watch_scroll_y, raising=True
        )
        observed = _arm_rail_layout_probe(monkeypatch, inspector, outer)

        notches = await _wheel_to_bottom(pilot, outer)
        sequential = len(observed)
        outer.scroll_to(y=0, animate=False, immediate=True)
        await _settle(pilot, passes=8)
        burst_baseline = len(observed)
        for _ in range(notches):
            _post_wheel(outer, down=True)
        await _settle(pilot, passes=8)
        burst = len(observed) - burst_baseline

        print(
            f"\n[TASK-21117 probe] pre-split routing over {notches} notches: "
            f"sequential={sequential} coalesced_burst={burst} "
            f"whole-rail refresh(layout=True) calls"
        )
        assert sequential > 0, (
            "the probe no longer observes the pre-split per-frame layout cost"
        )
        assert burst > 0, (
            "the probe no longer observes the pre-split coalesced layout cost"
        )


@pytest.mark.asyncio
async def test_character_header_missing_during_prepare_does_not_latch_reconciliation():
    host = ConsoleHarness(_build_test_app())
    async with host.run_test(size=(180, 72)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-left-rail")
        rail = console.query_one(ConsoleLeftRail)
        await pilot.pause()
        header = rail.query_one("#console-rail-section-header-character")
        parent = header.parent
        bounded = rail.query_one("#console-bounded-section-character")
        await header.remove()
        # The body remains while its header is temporarily absent.
        rail._allocation_reconcile_scheduled = True
        rail._prepare_allocation_reconcile()
        for _ in range(3):
            await pilot.pause()
        assert not rail._allocation_reconcile_scheduled
        await parent.mount(header, before=bounded)
        await pilot.resize_terminal(180, 100)
        for _ in range(4):
            await pilot.pause()
        assert bounded.max_content_lines == max(
            35, rail._snapshot_outer_viewport_height() - header.outer_size.height
        )
        assert not rail._allocation_reconcile_scheduled


@pytest.mark.asyncio
async def test_a_pass_before_a_reopened_rail_has_layout_keeps_the_pending_reveal():
    """Back to Console reopens the rail and reveals the Character search.

    A pass that ran before the rail's first layout took the scroll hint's row for
    a viewport, read empty sections and dropped that reveal: the search had focus
    below the fold.
    """
    app = _RailHarness()
    async with app.run_test(size=(60, 18)) as pilot:
        await _settle(pilot, passes=8)
        rail = app.query_one(ConsoleLeftRail)
        outer = rail.query_one("#console-left-rail-body", VerticalScroll)
        rail.display = False
        await _settle(pilot)
        rail.display = True
        rail.activate_section("character")
        pending = rail._pending_active_reveal

        # No layout yet, and the hint still shown from before.
        assert outer.content_region.height == 0
        assert rail.query_one("#console-left-rail-outer-hint").display
        rail._run_allocation_reconcile()

        assert rail._active_section_id == "character"
        assert rail._pending_active_reveal == pending
        await _settle(pilot, passes=8)
        header = rail.query_one("#console-rail-section-header-character")
        assert app.screen.find_widget(header).clip.contains_region(header.region)


def _fully_shown(app, widget: Widget) -> bool:
    return app.screen.find_widget(widget).clip.contains_region(widget.region)


async def _focus_new_character_control(app, rail) -> Button:
    """Mount and focus a control in the Character section, as a list redraw does."""
    control = Button("Probe", id="console-character-probe")
    await rail.query_one("#console-character-context").mount(control, before=0)
    app.screen.set_focus(control, scroll_visible=False)
    return control


@pytest.mark.asyncio
async def test_a_character_reveal_that_runs_before_layout_still_shows_the_control():
    """A list redraw focuses the new search box before the box has a size."""
    app = _RailHarness()
    async with app.run_test(size=(60, 18)) as pilot:
        await _settle(pilot, passes=8)
        rail = app.query_one(ConsoleLeftRail)
        control = await _focus_new_character_control(app, rail)
        rail._active_section_id = "character"
        assert not control.size
        rail._reveal_active_section(
            rail._active_reveal_generation, "character", control.id, True
        )
        # Only that reveal may answer: drop the one the focus itself asks for.
        rail._finish_focus_activation = lambda *_args: None
        rail.activate_section = lambda *_args, **_kwargs: None
        await _settle(pilot, passes=8)

        assert app.focused is control
        assert _fully_shown(app, control)


async def _revealed_character_control(app, pilot) -> tuple[ConsoleLeftRail, Button]:
    await _settle(pilot, passes=8)
    rail = app.query_one(ConsoleLeftRail)
    control = await _focus_new_character_control(app, rail)
    await _settle(pilot, passes=8)
    assert _fully_shown(app, control)
    return rail, control


@pytest.mark.parametrize("user_scrolls", [None, "rail", "just after a layout"])
@pytest.mark.asyncio
async def test_a_revealed_character_control_stays_in_view_until_the_user_scrolls(
    user_scrolls: str | None,
):
    """Sections above settle taller after the reveal and push the control down."""
    app = _RailHarness()
    async with app.run_test(size=(60, 18)) as pilot:
        rail, control = await _revealed_character_control(app, pilot)
        outer = rail.query_one("#console-left-rail-body", VerticalScroll)

        def scroll_away(_screen: object = None) -> None:
            app.screen.screen_layout_refresh_signal.unsubscribe(outer)
            outer.scroll_to(y=0, animate=False, immediate=True)

        if user_scrolls == "rail":
            scroll_away()
        elif user_scrolls:
            app.screen.screen_layout_refresh_signal.subscribe(
                outer, scroll_away, immediate=True
            )
        header = rail.query_one("#console-rail-section-header-conversations")
        header.styles.min_height = 5
        header.styles.height = 5
        await _settle(pilot, passes=8)

        assert app.focused is control
        assert _fully_shown(app, control) is not bool(user_scrolls)
        assert (outer.scroll_y == 0) is bool(user_scrolls)


@pytest.mark.asyncio
async def test_a_revealed_character_control_lets_the_user_scroll_its_section():
    app = _RailHarness()
    async with app.run_test(size=(60, 18)) as pilot:
        rail, _control = await _revealed_character_control(app, pilot)
        rail.query_one("#console-character-avatar-frame").styles.height = 60
        await _settle(pilot, passes=8)
        viewport = rail.query_one("#console-bounded-section-character-viewport")
        assert viewport.max_scroll_y > 5

        viewport.scroll_to(y=5, animate=False, immediate=True)
        await _settle(pilot, passes=8)

        assert viewport.scroll_y == 5


@pytest.mark.asyncio
async def test_a_tray_refit_does_not_undo_the_reveal_of_a_character_control():
    """The tray restores the rail offset it read before its redraw."""
    app = _RailHarness()
    async with app.run_test(size=(60, 18)) as pilot:
        rail, control = await _revealed_character_control(app, pilot)
        outer = rail.query_one("#console-left-rail-body", VerticalScroll)
        tray = rail.query_one("#console-workspaces-context")
        revealed_at = outer.scroll_y
        assert 0 < revealed_at < outer.max_scroll_y

        for stale in (0, outer.max_scroll_y):
            tray._restore_parent_scroll(stale)
            await _settle(pilot)
            assert outer.scroll_y == revealed_at
            assert _fully_shown(app, control)

        # The same while a taller layout pushes the control down.
        for rows in (3, 4, 8):
            header = rail.query_one("#console-rail-section-header-conversations")
            header.styles.min_height = header.styles.height = rows
            tray._restore_parent_scroll(0)
            await _settle(pilot, passes=8)
            assert _fully_shown(app, control)

        app.screen.set_focus(None)
        tray._restore_parent_scroll(3)
        await _settle(pilot)
        assert outer.scroll_y == 3

        # A scroll made before the restore runs is the newer one.
        tray._restore_parent_scroll(0)
        outer.scroll_to(y=5, animate=False, immediate=True)
        await _settle(pilot)
        assert outer.scroll_y == 5


@pytest.mark.asyncio
async def test_a_tray_refit_that_outlives_its_rail_does_nothing():
    app = _RailHarness()
    async with app.run_test(size=(60, 18)) as pilot:
        await _settle(pilot, passes=8)
        rail = app.query_one(ConsoleLeftRail)
        tray = rail.query_one("#console-workspaces-context")
        queued = []
        tray.call_after_refresh = lambda callback: queued.append(callback)
        tray._restore_parent_scroll(3)
        outer = rail.query_one("#console-left-rail-body", VerticalScroll)
        await rail.remove()
        offset = outer.scroll_y

        assert len(queued) == 1
        queued[0]()
        assert outer.scroll_y == offset != 3
