"""TASK-46328: a character name holding markup must not crash the rail's tooltips.

The Console left rail titles its Character section "Character · <card name> ·
N chats". The title itself is a ``markup=False`` Static, but three tooltips
carried the same text raw: the title's own (written by the Character sync and
again by the allocation reconcile) and the collapse toggle's ("Collapse
<title>"). Textual's tooltip is a markup-enabled Static, so hovering either one
with a card named ``Dungeon [/] Master`` raised ``MarkupError`` and ended the
app. ``run_test`` turns tooltips off unless asked, which is why no test saw it.
The Character body's identity line ("<card name> · Local · No open chat") had
the same raw tooltip and the same crash.

The mounted tests host the real ``ConsoleLeftRail`` with a real
``ConsoleCharacterContextController`` (only its database read is a stand-in),
wired the way the Console wires it: each published snapshot goes to
``sync_character_context``. One test hovers the title, the toggle and the
identity line with tooltips on; the other reads each site's tooltip right
after the code path
that writes it and renders it as markup, so a site left unescaped is named. A
pure test pins the toggle copy for the fixed section titles.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import ClassVar

import pytest
from textual.app import ComposeResult
from textual.content import Content
from textual.markup import MarkupError
from textual.widget import Widget
from textual.widgets import Button, Static, Tooltip

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.Character_Chat.character_conversation_navigation import (
    CharacterConversationGroup,
    CharacterConversationRow,
    CharacterKeywordIndexStatus,
    LocalCharacterConversationTarget,
    ResolvedLocalCharacterKey,
)
from tldw_chatbook.Chat.console_conversation_activation import (
    ConsoleActivationResultKind,
    ConsoleConversationActivationResult,
)
from tldw_chatbook.Chat.console_rail_state import ConsoleRailState
from tldw_chatbook.Chat.console_session_settings import ConsoleSettingsSummaryState
from tldw_chatbook.UI.Console_Modules.character_context import (
    ConsoleCharacterContextController,
    ConsoleCharacterContextState,
    ConsoleCharacterOperationPhase,
)
from tldw_chatbook.UI.Console_Modules.left_rail import (
    CONTEXT_SECTION_DESCRIPTORS,
    ConsoleLeftRail,
)
from tldw_chatbook.Widgets.Console.console_character_context import (
    ConsoleCharacterContext,
)
from tldw_chatbook.Widgets.destination_rail import (
    RAIL_SECTION_TOGGLE_PREFIX,
    DestinationRailSectionHeader,
)
from tldw_chatbook.Workspaces.conversation_browser_state import (
    build_console_conversation_browser_state,
)
from tldw_chatbook.Workspaces.display_state import ConsoleWorkspaceContextState

pytestmark = pytest.mark.bootstrap_profile

_CHARACTER_ID = 7
_NAME = "Dungeon [/] Master"
_TITLE_TEXT = f"Character · {_NAME} · 1 chats"
_TITLE = "#console-rail-section-title-character"
_HEADER = "#console-rail-section-header-character"
_TOGGLE = f"#{RAIL_SECTION_TOGGLE_PREFIX}character"
_IDENTITY = "#console-character-identity"
_IDENTITY_TEXT = f"{_NAME} · Local · No open chat"
_WAIT_SECONDS = 15.0


def _group() -> CharacterConversationGroup:
    key = ResolvedLocalCharacterKey("authority", _CHARACTER_ID)
    row = CharacterConversationRow.resolved(
        LocalCharacterConversationTarget(key, "goblin-ambush"),
        character_label=_NAME,
        title="The goblin ambush",
        last_modified="2026-12-12T10:00:00Z",
        created_at="2026-12-12T09:00:00Z",
    )
    return CharacterConversationGroup(key, _NAME, (row,), 1, True)


class _Service:
    """The navigation read: one current card, named with markup, one chat."""

    def __init__(self, _database, *, current_character=None) -> None:
        self.current_character = current_character

    def recent_groups(self, *, group_limit: int, row_limit: int):
        return (_group(),)[:group_limit]

    def ensure_keyword_index(self):
        return CharacterKeywordIndexStatus.READY


def _controller(
    state_changed: Callable[[ConsoleCharacterContextState], None],
) -> ConsoleCharacterContextController:
    async def activate(request, _cancel):
        return ConsoleConversationActivationResult(
            ConsoleActivationResultKind.OPENED, request.target, True
        )

    database = SimpleNamespace(
        get_local_authority_id=lambda: "authority",
        get_character_conversation_search_revision=lambda: 1,
    )
    return ConsoleCharacterContextController(
        database_accessor=lambda: database,
        current_character_accessor=lambda: (_CHARACTER_ID, _NAME),
        open_conversation_accessor=lambda: None,
        activate_target=activate,
        navigate_roleplay=lambda _link: None,
        navigate_repair=lambda _context: None,
        navigate_inspection=lambda _link: None,
        navigate_unavailable_browse=lambda _link: None,
        navigate_roleplay_home=lambda: None,
        navigate_library_home=lambda: None,
        start_console=lambda _key, _database, _name, _guard: None,
        state_changed=state_changed,
        service_factory=_Service,
    )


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


def _character_only_rail_state() -> ConsoleRailState:
    """Only the Character section open, so its header and body are on screen."""
    return ConsoleRailState(
        left_open=True,
        right_open=False,
        preferred_left_open=True,
        preferred_right_open=False,
        workspace_open=False,
        conversations_open=False,
        model_open=False,
        agent_open=False,
        details_open=False,
        character_open=True,
    )


class _RailHost(ConsolidatedCSSApp):
    """The real left rail, alone, under the app's own stylesheets."""

    CSS_PATH: ClassVar[list[str]] = [str(path) for path in APP_STYLESHEETS]
    CSS = """
    Screen {
        layout: vertical;
    }

    ConsoleLeftRail {
        width: 60;
        height: 100%;
        min-height: 0;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        # The Console's wiring hands every published snapshot to the rail
        # (`wiring._sync_character_context_presentation`); so does this host.
        self.controller = _controller(self._present)

    def _present(self, state: ConsoleCharacterContextState) -> None:
        try:
            rail = self.query_one(ConsoleLeftRail)
        except Exception:  # noqa: BLE001 - a publish before mount has no rail
            return
        rail.sync_character_context(state)

    def compose(self) -> ComposeResult:
        yield ConsoleLeftRail(
            rail_state=_character_only_rail_state(),
            workspace_context_state=_workspace_state(),
            settings_summary_state=ConsoleSettingsSummaryState(
                model_row="Model: test",
                context_row="Context: 0",
                sampling_row="T 0.7 · max_tokens 100",
                identity_row="Identity: character",
            ),
            system_line_text="System: none",
            system_line_dim=True,
            fleet_line="",
            agent_status_line="Idle",
            agent_steps_text="",
            agent_drilldown_active=False,
            agent_full_log_available=False,
            show_character_section=False,
            character_avatar_widget_builder=None,
            character_avatar_name=_NAME,
            character_context_controller=self.controller,
        )


async def _wait_for_loaded_title(app: _RailHost) -> Static:
    """Wait (bounded) until the controller's read reached the painted title."""
    title = app.query_one(_TITLE, Static)
    deadline = time.monotonic() + _WAIT_SECONDS
    while time.monotonic() < deadline and app.is_running:
        state = app.controller.state
        if (
            state.phase is ConsoleCharacterOperationPhase.IDLE
            and not state.loading
            and state.groups
            and str(title.content) == _TITLE_TEXT
        ):
            return title
        await asyncio.sleep(0.05)
    state = app.controller.state
    raise AssertionError(
        f"the Character title never showed the loaded card: "
        f"title={str(title.content)!r} phase={state.phase.value} "
        f"loading={state.loading} error={state.error!r} "
        f"groups={[group.character_label for group in state.groups]}"
    )


async def _shown_tooltip(app: _RailHost, pilot, target: Widget) -> str:
    """Hover ``target`` and return the plain text of the tooltip Textual shows.

    Textual paints a hovered widget's tooltip after ``TOOLTIP_DELAY`` by
    ``Tooltip.update(widget.tooltip)``, which parses markup. A ``MarkupError``
    there ends the app, which ``run_test`` re-raises on exit.
    """
    tip = app.screen.query_one(Tooltip)
    # A tooltip still showing from the previous hover can cover this target
    # (seen in the full Console: the toggle's covered the identity line), and
    # the hover then lands on the tooltip. Hide it first.
    tip.display = False
    assert await pilot.hover(target), f"the hover did not land on {target!r}"
    deadline = time.monotonic() + _WAIT_SECONDS
    while time.monotonic() < deadline and app.is_running:
        if tip.display and tip.content == target.tooltip:
            break
        await asyncio.sleep(0.05)
    assert app.is_running, f"the app stopped while showing {target.id}'s tooltip"
    assert tip.display and tip.content == target.tooltip, (
        f"{target.id}'s tooltip never showed: display={tip.display} "
        f"content={tip.content!r} expected={target.tooltip!r}"
    )
    visual = tip.visual
    assert isinstance(visual, Content), type(visual)
    return visual.plain


def _as_markup(text: object) -> str:
    """Render a tooltip string the way Textual's tooltip does, or name the error."""
    try:
        return Content.from_markup(str(text)).plain
    except MarkupError as error:
        return f"MarkupError: {error}"


@pytest.mark.asyncio
async def test_hovering_each_character_tooltip_shows_a_markup_name_literally():
    app = _RailHost()
    async with app.run_test(size=(80, 30), tooltips=True) as pilot:
        title = await _wait_for_loaded_title(app)
        toggle = app.query_one(_TOGGLE, Button)
        identity = app.query_one(_IDENTITY, Static)

        assert await _shown_tooltip(app, pilot, title) == _TITLE_TEXT
        assert await _shown_tooltip(app, pilot, toggle) == f"Collapse {_TITLE_TEXT}"
        assert await _shown_tooltip(app, pilot, identity) == _IDENTITY_TEXT
        assert app.is_running


@pytest.mark.asyncio
async def test_each_tooltip_site_escapes_the_character_name():
    app = _RailHost()
    async with app.run_test(size=(80, 30)) as pilot:
        title = await _wait_for_loaded_title(app)
        rail = app.query_one(ConsoleLeftRail)
        header = app.query_one(_HEADER, DestinationRailSectionHeader)
        toggle = app.query_one(_TOGGLE, Button)
        identity = app.query_one(_IDENTITY, Static)
        body = app.query_one(ConsoleCharacterContext)
        await pilot.pause()

        written: dict[str, object] = {}
        # Each writer runs alone on a cleared tooltip, so a site that still
        # writes the raw name shows up under its own key.
        title.tooltip = None
        rail.sync_character_context(app.controller.state)
        written["Character sync (title)"] = title.tooltip
        title.tooltip = None
        ConsoleLeftRail._present_header_title(title, base_title=header.title)
        written["allocation reconcile (title)"] = title.tooltip
        header.sync_open(True)
        written["toggle, open"] = toggle.tooltip
        header.sync_open(False)
        written["toggle, closed"] = toggle.tooltip
        header.sync_open(True)
        identity.tooltip = None
        body._sync_identity_line()
        written["identity line"] = identity.tooltip

        assert {site: _as_markup(text) for site, text in written.items()} == {
            "Character sync (title)": _TITLE_TEXT,
            "allocation reconcile (title)": _TITLE_TEXT,
            "toggle, open": f"Collapse {_TITLE_TEXT}",
            "toggle, closed": f"Expand {_TITLE_TEXT}",
            "identity line": _IDENTITY_TEXT,
        }
        # The painted lines were already literal (markup=False Statics).
        assert str(title.content) == _TITLE_TEXT
        assert str(identity.content) == _IDENTITY_TEXT


#: Every fixed section title a destination passes to the shared header today:
#: the Console's descriptors and its Model warning, Home's and Library's
#: Details, Library's Diagnostics and a Home triage title with its count.
_FIXED_TITLES = tuple(
    dict.fromkeys(
        [descriptor.title for descriptor in CONTEXT_SECTION_DESCRIPTORS]
        + ["Model ⚠", "Details", "Diagnostics", "Browse", "Needs Attention (3)"]
    )
)


@pytest.mark.parametrize("title", _FIXED_TITLES)
@pytest.mark.parametrize("open_", [True, False], ids=["open", "closed"])
def test_toggle_tooltip_for_a_fixed_title_reads_as_before(title, open_) -> None:
    header = DestinationRailSectionHeader(title, section_id="probe", open=open_)
    expected = f"Collapse {title}" if open_ else f"Expand {title}"
    assert header._toggle_tooltip() == expected


@pytest.mark.parametrize("open_", [True, False], ids=["open", "closed"])
def test_toggle_tooltip_renders_a_markup_title_literally(open_) -> None:
    header = DestinationRailSectionHeader(_TITLE_TEXT, section_id="probe", open=open_)
    verb = "Collapse" if open_ else "Expand"
    assert _as_markup(header._toggle_tooltip()) == f"{verb} {_TITLE_TEXT}"
