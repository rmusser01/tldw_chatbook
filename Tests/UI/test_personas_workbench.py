# Tests/UI/test_personas_workbench.py
"""Mounted tests for the destination-native Personas workbench."""

import asyncio
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
import inspect
import json
import os
import sqlite3
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, call
from uuid import UUID

import pytest
from textual.app import App
from textual.color import Color
from textual.screen import Screen

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from textual.widgets import Button, Checkbox, Input, ListView, Select, Static, TextArea

from Tests.UI.background_signals import wait_for_background_signal, wait_for_signal

# Roleplay frame B1: the delegating harness apps moved to
# Tests/UI/roleplay_frame_harness.py (spec 5.7.1); these names stay importable
# from here for the modules that import them.
from Tests.UI.roleplay_frame_harness import (
    assert_painted_inside,
    item_at,
    list_state,
    open_styled_roleplay,
    select_roleplay_item,
    start_new,
    styled_tiers,
    visible_item_ids,
    wait_until,
)
from Tests.UI.roleplay_frame_harness import PersonasTestApp, StyledPersonasTestApp
import tldw_chatbook.UI.CCP_Modules.ccp_character_handler as character_handler_module
import tldw_chatbook.UI.Persona_Modules.personas_conversations_controller as conversations_controller_module
import tldw_chatbook.UI.Screens.chat_screen as chat_screen_module
import tldw_chatbook.UI.Screens.personas_screen as personas_screen_module
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Character_Chat.Character_Chat_Lib import (
    CharacterCardImportOutcome,
    CharacterCardTTSInspection,
)
from tldw_chatbook.Character_Chat.character_conversation_navigation import (
    LocalCharacterConversationTarget,
    ResolvedLocalCharacterKey,
)
from tldw_chatbook.Chat.console_conversation_activation import (
    CharacterConversationActivationRequest,
    ConsoleActivationCommit,
    ConsoleActivationResultKind,
    ConsoleConversationActivationResult,
)
from tldw_chatbook.Chat.chat_handoff_models import ChatHandoffPayload
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Constants import (
    CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID,
    LIBRARY_MODE_CONVERSATIONS,
    LIBRARY_NAV_CONTEXT_CONVERSATION_ID,
    LIBRARY_NAV_CONTEXT_MODE,
    TAB_CHAT,
    TAB_LIBRARY,
)
from tldw_chatbook.Persona_Buddy import (
    PersonaBuddyController,
    PersonaBuddyPreferences,
    PersonaBuddySelection,
)
from tldw_chatbook.tldw_api import PersonaProfileCreate
from tldw_chatbook.TTS import (
    AssignedTTSProfileSnapshot,
    CharacterRef,
    CharacterTTSAssignment,
    LoadedCharacterTTSAssignment,
    LoadedTTSProfile,
    PortableProfileAvailabilityObservation,
    PortableProfileImportPlan,
    PortableProfileImportResult,
    ProfileRepositoryError,
    TTSGenerationProfile,
    TTSPlaygroundSelectionPreset,
    TTSProfileAvailability,
    TTSProfileAvailabilitySnapshot,
    TTSProfileDraft,
    TTSProfilePageSnapshot,
)
from tldw_chatbook.TTS.profile_portability import PortableTTSProfile
from tldw_chatbook.TTS.profile_service import TTSProfileDependencyProjection
from tldw_chatbook.tldw_api.character_persona_schemas import (
    LocalPersonaProfileCreate,
    LocalPersonaProfileUpdate,
    PersonaProfileUpdate,
)
from tldw_chatbook.UI.Navigation.shortcut_context import ShortcutAction, ShortcutContext
from tldw_chatbook.UI.Navigation.character_conversation_navigation import (
    RoleplayCharacterConversationLink,
)
from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
from tldw_chatbook.UI.Console_Modules.workspace import ConsoleWorkspaceController
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.UI.Screens.personas_screen import (
    CharacterConversationLinkOutcome,
    PersonasScreen,
)
from tldw_chatbook.UI.tts_profile_recovery import dependency_recovery_actions
from tldw_chatbook.UI.Workbench.workbench_widgets import FittedText
from tldw_chatbook.Widgets.Persona_Widgets.persona_buddy_widget import (
    PersonaBuddyWidget,
)
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.Widgets.Persona_Widgets.personas_messages import (
    PersonaActionRequested,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_inspector_pane import (
    PersonasInspectorPane,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_character_editor_widget import (
    PersonasCharacterEditorWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_character_tts_widget import (
    CharacterTTSProfileOption,
    CharacterTTSPresentationState,
    PersonasCharacterTTSWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
    CharacterTTSActionRequested,
    CharacterImageUploadRequested,
    EditPersonaProfileRequested,
    PersonaProfileSaveRequested,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
    PersonasPreviewPane,
)
from tldw_chatbook.Widgets.Persona_Widgets.roleplay_item_list import RoleplayItemList

pytestmark = pytest.mark.asyncio


def _finite_work(function: Any, args: tuple) -> tuple[Any, tuple]:
    """The callable an offload runs, and its arguments.

    The Roleplay screen's store reads reach ``asyncio.to_thread`` through
    ``run_finite_local_worker`` (TASK-34100.16.1.5), whose first argument is
    the real callable. A fake ``to_thread`` that tells reads apart by their
    callable looks through the wrapper with this.
    """
    if getattr(function, "__name__", None) == "run_finite_local_worker" and args:
        return args[0], tuple(args[1:])
    return function, args

CHARACTERS = [
    {
        "id": 1,
        "name": "Detective Sam",
        "description": "Noir detective",
        "first_message": "The name's {{char}}. Who's asking?",
        "alternate_greetings": ["An alternate opener.", "A third opener."],
        "version": 1,
    },
    {
        "id": 2,
        "name": "Lab Assistant",
        "description": "Helpful scientist",
        "version": 1,
    },
]

PROFILE = {
    "id": "p-1",
    "name": "Archivist",
    "description": "Preserve and retrieve",
    "system_prompt": "You are a meticulous archivist.",
}


def _portable_tts_profile(
    profile: TTSGenerationProfile,
    *,
    profile_id: UUID | None = None,
) -> PortableTTSProfile:
    """Project a stored test profile into the sanitized portable value."""

    return PortableTTSProfile(
        profile_id=profile.profile_id if profile_id is None else profile_id,
        draft=TTSProfileDraft(
            display_name=profile.display_name,
            provider_id=profile.provider_id,
            model_id=profile.model_id,
            voice_id=profile.voice_id,
            response_format=profile.response_format,
            speed=profile.speed,
            options=profile.options,
        ),
    )


@pytest.fixture
def stub_scope_service(mock_app_instance):
    """Replace the MagicMock scope service with explicit AsyncMock methods."""
    service = Mock()
    service.list_persona_profiles = AsyncMock(
        return_value={"items": [dict(PROFILE)], "total": 1}
    )
    service.get_persona_profile = AsyncMock(return_value=dict(PROFILE))
    service.create_persona_profile = AsyncMock(
        return_value={"id": "p-9", "name": "Mentor"}
    )
    service.update_persona_profile = AsyncMock(
        return_value={"id": "p-1", "name": "Archivist 2"}
    )
    service.delete_persona_profile = AsyncMock(
        return_value={"status": "deleted", "persona_id": "p-1"}
    )
    mock_app_instance.character_persona_scope_service = service
    return service


@pytest.fixture
def stub_characters(monkeypatch):
    from Tests.UI.test_personas_dictionaries import patch_character_paging

    monkeypatch.setattr(
        character_handler_module,
        "fetch_all_characters",
        lambda _db: [dict(c) for c in CHARACTERS],
    )
    monkeypatch.setattr(
        character_handler_module,
        "fetch_character_by_id",
        lambda _db, character_id: next(
            dict(c) for c in CHARACTERS if str(c["id"]) == str(character_id)
        ),
    )
    # Task 4: the library pages from the DB seam now; mirror fetch_all_characters
    # (read live so tests that swap it mid-run for create/delete stay consistent).
    patch_character_paging(monkeypatch)


class PersonaBuddyWorkbenchApp(StyledPersonasTestApp):
    """Buddy reconciliation with the production control widths."""

    reconcile_persona_buddy_view = TldwCli.reconcile_persona_buddy_view
    _start_persona_buddy_overlay = TldwCli._start_persona_buddy_overlay
    _schedule_persona_buddy_overlay = TldwCli._schedule_persona_buddy_overlay
    _notify_persona_buddy_changed = TldwCli._notify_persona_buddy_changed
    on_persona_buddy_changed = TldwCli.on_persona_buddy_changed
    on_base_app_screen_contents_rebuilt = TldwCli.on_base_app_screen_contents_rebuilt
    _persona_buddy_authority = staticmethod(TldwCli._persona_buddy_authority)
    is_persona_buddy_confirmed_unavailable = (
        TldwCli.is_persona_buddy_confirmed_unavailable
    )
    confirm_persona_buddy_unavailable = TldwCli.confirm_persona_buddy_unavailable

    def __init__(self, mock_app_instance) -> None:
        super().__init__(mock_app_instance)
        self._persona_buddy_unavailable_authority = None
        self._persona_buddy_overlay = None
        self._persona_buddy_overlay_started = False

    def on_mount(self) -> None:
        self._start_persona_buddy_overlay()


def _row_text(item) -> str:
    """Visible text of a library/conversation row (the ListItem's inner Static)."""
    return str(item.query_one(Static).renderable)


_SHARED_MODE_OWNER_CASES = (
    # The count slot snapshots the pane's border title (B2a, spec 1.5.1).
    pytest.param(
        "dictionaries",
        "dictionary",
        "New Dictionary Owner",
        "2 rules",
        "Chat dictionaries 1 · 1 on",
        id="dictionaries",
    ),
    pytest.param(
        "lore",
        "lore",
        "New Lore Owner",
        "3 entries",
        "Lore books 1 · 1 on",
        id="lore",
    ),
)


def _configure_shared_mode_sources(mock_app_instance, monkeypatch) -> None:
    """Install complete Dictionary/Lore list seams for shared-pane race tests."""
    mock_app_instance.runtime_backend = "local"
    mock_app_instance.chat_dictionary_scope_service = SimpleNamespace(
        list_dictionaries=AsyncMock(
            return_value={
                "dictionaries": [
                    {
                        "id": 91,
                        "name": "New Dictionary Owner",
                        "entry_count": 2,
                        "enabled": True,
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(
        PersonasScreen,
        "_lore_manager",
        lambda self: object(),
    )


def _book_scent(kind: str, count: int) -> str:
    """A book row's line 2 (spec 1.5.2): ``N rules`` or ``N entries`` (count > 1 here)."""
    return f"{count} rules" if kind == "dictionary" else f"{count} entries"


def _shared_pane_publication(screen) -> dict[str, object]:
    """Snapshot the shared row/count/label fields that establish pane ownership."""
    rendered_rows = tuple(
        (item.option_id, (item.name, item.state, item.meta))
        for item in list_state(screen).items
    )
    return {
        "mode": screen.state.active_mode,
        "rows": rendered_rows,
        "count": str(screen.query_one("#personas-library-pane").border_title),
        # Frame slice B2b: the pane gets a sort key and a tag on/off, and the
        # tooltips say what was published whatever the labels' fit (dev
        # stamped "Sort: ..."/"Tag: ..." label text).
        "sort": str(screen.query_one("#personas-library-sort", Button).tooltip),
        "tag": str(screen.query_one("#personas-library-tag", Button).tooltip),
    }


#: The tooltips ``_stamp_owner_labels`` publishes. The stale character renders
#: in these tests publish ``modified_desc`` and an active tag instead.
_OWNER_SORT = "Sort: Recent add. Click to change the order. (s)"
_OWNER_TAG = "Filter characters by tag."


def _stamp_owner_labels(library) -> tuple[str, str]:
    """Publish an owner's sort and tag state that no stale render publishes."""
    library.set_sort_label("created_desc")
    library.set_tag_active(False)
    return _OWNER_SORT, _OWNER_TAG


def _observe_shared_mode_render(
    monkeypatch,
    screen,
    mode: str,
    started,
) -> tuple[str, str]:
    """Mark a real mode renderer as started and stamp owner-distinct labels."""
    library = screen.query_one("#personas-library-pane")
    method_name = (
        "_render_dictionary_rows" if mode == "dictionaries" else "_render_lore_rows"
    )
    original_render = getattr(screen, method_name)

    async def observed_render(*args, **kwargs):
        started.set()
        await original_render(*args, **kwargs)
        _stamp_owner_labels(library)

    monkeypatch.setattr(screen, method_name, observed_render)
    return _OWNER_SORT, _OWNER_TAG


def _right_edge(widget) -> int:
    """Right edge of a mounted widget region."""
    return widget.region.x + widget.region.width


def _relative_luminance(color) -> float:
    """Return WCAG relative luminance for a Rich color."""
    triplet = color.get_truecolor()

    def channel(value: int) -> float:
        srgb = value / 255
        return srgb / 12.92 if srgb <= 0.04045 else ((srgb + 0.055) / 1.055) ** 2.4

    return (
        0.2126 * channel(triplet.red)
        + 0.7152 * channel(triplet.green)
        + 0.0722 * channel(triplet.blue)
    )


def _contrast_ratio(first, second) -> float:
    """Return WCAG contrast for two Rich colors."""
    lighter, darker = sorted(
        (_relative_luminance(first), _relative_luminance(second)), reverse=True
    )
    return (lighter + 0.05) / (darker + 0.05)


def _painted_style_of_text(app: App, region, needle: str):
    """Return the compositor style that actually paints ``needle``."""
    strips = list(app.screen._compositor.render_strips())
    for y in range(region.y, region.bottom):
        if y >= len(strips):
            break
        segments = list(strips[y]._segments)
        row_text = "".join(segment.text for segment in segments)
        index = row_text.find(needle)
        if index == -1:
            continue
        x = 0
        for segment in segments:
            if x + len(segment.text) > index:
                return segment.style
            x += len(segment.text)
    return None


async def _mounted(pilot):
    await pilot.pause()
    return pilot.app.screen


_WORKBENCH_PANE_IDS = (
    "#personas-library-pane",
    "#personas-work-area",
    "#personas-inspector-pane",
)

#: The library's controls and rows that must stay whole inside the pane
#: (TASK-33910.49 AC#1), in Characters mode, where every one shows.
_LIBRARY_CONTROL_IDS = (
    "#personas-library-import",
    "#personas-library-search",
    "#personas-library-sort",
    "#personas-library-tag",
    "#personas-library-new",
    "#personas-library-rows",
)

#: Painted ``(x, width)`` of the library, the work area and the inspector at
#: height 36 under both styled tiers. At or below 90 and from 98 up these are
#: dev 8a55555798's columns, measured there, and TASK-33910.49 keeps
#: them. On that dev 91-97 painted the 2:4:2 split at about twice the screen
#: (library 174-186 columns wide); this PR fixes that, and these rows are the
#: compact split it shows there instead, as at 90 (measured on this branch).
_WORKBENCH_COLUMNS_BY_WIDTH = {
    80: ((1, 16), (17, 40), (57, 22)),
    89: ((1, 16), (17, 49), (66, 22)),
    90: ((1, 16), (17, 50), (67, 22)),
    91: ((1, 16), (17, 51), (68, 22)),
    94: ((1, 17), (18, 53), (71, 22)),
    97: ((1, 18), (19, 55), (74, 22)),
    98: ((2, 24), (26, 40), (66, 30)),
    99: ((2, 24), (26, 41), (67, 30)),
    120: ((2, 28), (30, 58), (88, 30)),
    160: ((2, 39), (41, 78), (119, 39)),
    220: ((2, 54), (56, 108), (164, 54)),
}


def _workbench_columns(screen) -> tuple[tuple[int, int], ...]:
    """Painted ``(x, width)`` of the three workbench panes, left to right."""
    return tuple(
        (screen.query_one(pane_id).region.x, screen.query_one(pane_id).region.width)
        for pane_id in _WORKBENCH_PANE_IDS
    )


def _assert_workbench_panes_fit(screen) -> None:
    """The three panes sit side by side inside the workbench and the screen."""
    width = screen.size.width
    workbench = screen.query_one("#personas-workbench")
    inner = workbench.content_region
    assert workbench.region.right <= width, (
        f"the workbench {workbench.region} overflows {width} columns"
    )
    left = inner.x
    for pane_id in _WORKBENCH_PANE_IDS:
        pane = screen.query_one(pane_id)
        region = pane.region
        assert pane.display and region.width > 0, f"{pane_id} paints nothing"
        assert region.x >= left, f"{pane_id} {region} overlaps its neighbour"
        assert region.right <= inner.right, (
            f"{pane_id} {region} overflows the workbench {inner} at {width} columns"
        )
        left = region.right


def _assert_library_controls_inside(screen) -> None:
    """Every library control and the rows paint whole inside the library pane."""
    library = screen.query_one("#personas-library-pane")
    for control_id in _LIBRARY_CONTROL_IDS:
        assert_painted_inside(screen.query_one(control_id), library)


class TestWorkbenchShell:
    async def test_route_renders_destination_workbench(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            header = screen.query_one("#personas-header")
            assert "ds-destination-header" in header.classes
            title = screen.query_one("#personas-header #workbench-header-title", Static)
            assert "Roleplay" in str(title.renderable)
            assert screen.query_one("#personas-mode-strip")
            assert screen.query_one("#personas-library-pane")
            assert screen.query_one("#personas-work-area")
            assert screen.query_one("#personas-inspector-pane")
            assert (
                screen.query_one("#personas-library-rail-open", Button).tooltip
                == "Open Library rail"
            )
            assert (
                screen.query_one("#personas-inspector-rail-open", Button).tooltip
                == "Open Inspector rail"
            )

    async def test_personas_screen_sets_up_reused_ccp_enhancements(
        self,
        mock_app_instance,
        stub_characters,
    ):
        """Verify PersonasScreen installs loading/decorator support for CCP handlers."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)

            assert hasattr(screen, "loading_manager")
            assert (
                getattr(
                    screen.character_handler.__class__,
                    "_personas_character_enhanced",
                    False,
                )
                is True
            )

    async def test_workbench_columns_fit_80_column_terminal(
        self, mock_app_instance, stub_characters
    ):
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test(size=(80, 40)) as pilot:
            screen = await _mounted(pilot)
            workbench = screen.query_one("#personas-workbench")
            library = screen.query_one("#personas-library-pane")
            work_area = screen.query_one("#personas-work-area")
            inspector = screen.query_one("#personas-inspector-pane")
            readiness = screen.query_one("#personas-readiness-console", Static)

            assert workbench.has_class("personas-workbench-compact")
            assert library.size.width >= 12
            assert work_area.size.width >= 34
            assert inspector.size.width >= 18
            assert _right_edge(inspector) <= _right_edge(workbench)
            # task-440 honesty contract: with no provider configured the
            # readiness line never claims ready (F-031 auto-select means a
            # selection exists, so this is the provider gate talking).
            assert "blocked" in str(readiness.renderable).lower()

    @styled_tiers
    @pytest.mark.parametrize("width", sorted(_WORKBENCH_COLUMNS_BY_WIDTH))
    async def test_workbench_panes_and_library_controls_fit_at_width(
        self, styled_tier, width, mock_app_instance, stub_characters
    ):
        """TASK-33910.49: the panes and the library's controls fit, at dev's columns.

        On dev 8a55555798 the compact cut-off is 90 while the 2:4:2
        minimums need 98 columns, so from 91 to 97 the library pane paints
        174-186 columns wide and its Import… and + New sit off-screen. This
        PR fixes it. Outside 91-97 the columns are dev's, unchanged.
        """
        async with open_styled_roleplay(
            styled_tier, mock_app_instance, size=(width, 36)
        ) as pilot:
            screen = pilot.app.screen
            _assert_workbench_panes_fit(screen)
            _assert_library_controls_inside(screen)
            assert _workbench_columns(screen) == _WORKBENCH_COLUMNS_BY_WIDTH[width]

    async def test_workbench_panes_fit_at_every_width_from_80_to_220(
        self, mock_app_instance, stub_characters
    ):
        """TASK-33910.49: one resize sweep, every column count from 80 to 220.

        On dev 8a55555798 this is red at 91 (the first width past the
        compact cut-off of 90 that the 2:4:2 minimums cannot fill); this PR
        fixes it.
        """
        async with open_styled_roleplay(
            "mock", mock_app_instance, size=(80, 36)
        ) as pilot:
            screen = pilot.app.screen
            for width in range(80, 221):
                await pilot.resize_terminal(width, 36)
                await pilot.pause()
                await pilot.pause()
                assert screen.size.width == width
                _assert_workbench_panes_fit(screen)
                _assert_library_controls_inside(screen)

    async def test_compact_cut_off_is_the_widest_width_the_minimums_cannot_fill(
        self, mock_app_instance, stub_characters
    ):
        """TASK-33910.49: the cut-off is pinned to the CSS minimums it depends on.

        The 2:4:2 split's minimum widths live in the stylesheet and the cut-off
        in ``personas_screen.py``. On dev 8a55555798 they disagree (90
        against the 98 columns the minimums need), which is the 91-97 overflow;
        this PR fixes it. Measured from the mounted panes, so a CSS change to
        a minimum, a margin or the workbench's border or padding fails here
        until the cut-off follows.
        """
        async with open_styled_roleplay(
            "mock", mock_app_instance, size=(120, 36)
        ) as pilot:
            screen = pilot.app.screen
            workbench = screen.query_one("#personas-workbench")
            assert not workbench.has_class("personas-workbench-compact")
            needed = screen.size.width - workbench.content_region.width
            for pane_id in _WORKBENCH_PANE_IDS:
                pane = screen.query_one(pane_id)
                minimum = pane.styles.min_width
                assert minimum is not None, f"{pane_id} has no minimum width"
                needed += int(minimum.resolve(workbench.content_size, screen.size))
                needed += pane.styles.margin.width
            assert (
                personas_screen_module.PERSONAS_COMPACT_WORKBENCH_MAX_WIDTH
                == needed - 1
            )

    async def test_52_by_20_roleplay_shows_exactly_one_workbench_pane(
        self, mock_app_instance, stub_characters
    ):
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test(size=(52, 20)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            panes = (
                screen.query_one("#personas-library-pane"),
                screen.query_one("#personas-work-area"),
                screen.query_one("#personas-inspector-pane"),
            )
            assert sum(bool(pane.display) for pane in panes) == 1

    async def test_header_band_merges_purpose_and_count(
        self, mock_app_instance, stub_characters
    ):
        """F-033: purpose + count share one line; the separate status strip
        and the library pane's duplicate count line are gone."""
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test(size=(170, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            # The five-strip band lost the standalone count strip entirely.
            assert not screen.query("#personas-status-row")
            purpose = screen.query_one("#personas-purpose", Static)
            assert str(purpose.renderable) == "Characters — who the AI plays · 2"
            # Roleplay frame B1: the header is one row, and the purpose line and
            # the mode strip sit right under it (y 6 at 170x50 with today's
            # 3-row nav; asserted relative to the measured header, spec 5.7.2).
            header = screen.query_one("#personas-header")
            assert header.region.height == 1
            assert (
                screen.query_one("#personas-workbench").region.y
                == header.region.bottom + 2
            )
            # B2a: the list's count is its pane's border title, no line under it.
            assert not screen.query("#personas-library-count")

    async def test_header_purpose_count_updates_per_mode(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        """F-033: the merged line carries the live count for each mode."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            purpose = screen.query_one("#personas-purpose", Static)
            assert str(purpose.renderable) == "Characters — who the AI plays · 2"
            await pilot.click("#personas-mode-personas")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert "Personas" in str(purpose.renderable)
            assert "· 1" in str(purpose.renderable)

    async def test_header_purpose_after_a_failed_character_read_claims_no_count(
        self, mock_app_instance, stub_characters, monkeypatch, wait_for_condition
    ):
        """TASK-39101: a failed Characters read is not "Characters · 0".

        The list already read as failed ("Characters (?)" and the load-failed
        guidance), but the purpose line showed the failed window's total, 0,
        as if the library were empty.
        """

        def locked(*_args, **_kwargs):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(personas_screen_module, "count_character_page", locked)
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            pane = screen.query_one("#personas-library-pane")
            # The failed flag and the purpose line change in one step, but the
            # list's title is written last, after `update_rows` awaits its
            # status rows: wait on the title, then read the header.
            await wait_for_condition(
                lambda: str(pane.border_title) == "Characters (?)", timeout=10.0
            )
            assert screen._character_list_failed
            purpose = str(screen.query_one("#personas-purpose", Static).renderable)
            assert purpose == "Characters — who the AI plays · (?)"

    async def test_header_purpose_over_an_empty_library_still_reads_zero(
        self, mock_app_instance, stub_characters, monkeypatch, wait_for_condition
    ):
        """TASK-39101: only a failed read drops the count; an empty library is 0."""
        monkeypatch.setattr(
            character_handler_module, "fetch_all_characters", lambda _db: []
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            pane = screen.query_one("#personas-library-pane")
            # The title reads "Characters 0" only once the empty read lands.
            await wait_for_condition(
                lambda: str(pane.border_title) == "Characters 0", timeout=10.0
            )
            assert not screen._character_list_failed
            purpose = str(screen.query_one("#personas-purpose", Static).renderable)
            assert purpose == "Characters — who the AI plays · 0"

    async def test_library_rail_collapses_and_reopens_from_handle(
        self,
        mock_app_instance,
        stub_characters,
    ):
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)

            await pilot.click("#personas-library-rail-collapse")
            await pilot.pause()

            assert screen.query_one("#personas-library-pane").display is False
            assert screen.query_one("#personas-library-rail-handle").display is True
            assert screen.query_one("#personas-work-area").display is True

            await pilot.click("#personas-library-rail-open")
            await pilot.pause()

            assert screen.query_one("#personas-library-pane").display is True
            assert screen.query_one("#personas-library-rail-handle").display is False

    async def test_inspector_rail_collapses_and_reopens_from_handle(
        self,
        mock_app_instance,
        stub_characters,
    ):
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)

            await pilot.click("#personas-inspector-rail-collapse")
            await pilot.pause()

            assert screen.query_one("#personas-inspector-pane").display is False
            assert screen.query_one("#personas-inspector-rail-handle").display is True
            assert screen.query_one("#personas-work-area").display is True

            await pilot.click("#personas-inspector-rail-open")
            await pilot.pause()

            assert screen.query_one("#personas-inspector-pane").display is True
            assert screen.query_one("#personas-inspector-rail-handle").display is False

    async def test_collapsed_inspector_rail_handle_is_keyboard_reachable(
        self,
        mock_app_instance,
        stub_characters,
    ):
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.click("#personas-inspector-rail-collapse")
            await pilot.pause()

            open_button = screen.query_one("#personas-inspector-rail-open", Button)
            await pilot.press("shift+f6")
            await pilot.pause()
            assert pilot.app.focused is open_button

            await pilot.press("enter")
            await pilot.pause()

            assert screen.query_one("#personas-inspector-pane").display is True
            assert screen.query_one("#personas-inspector-rail-handle").display is False

    @pytest.mark.parametrize("size", [(80, 40), (52, 40)], ids=["compact", "narrow"])
    async def test_resize_sync_skips_work_when_compact_state_is_unchanged(
        self, mock_app_instance, stub_characters, size
    ):
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test(size=size) as pilot:
            screen = await _mounted(pilot)
            workbench = screen.query_one("#personas-workbench")
            assert workbench.has_class("personas-workbench-compact")
            assert workbench.has_class("personas-workbench-narrow") is (size[0] <= 60)

            # Guard the reflow `_sync_responsive_workbench()` skips on an
            # unchanged compact/narrow state: the workbench, its panes and rail
            # handles, and the rail sync. The conversation action rows are laid
            # out on every call (since 07f5138ee5): their narrow heights follow
            # the visible navigation buttons, which change without a resize
            # (the "Back to Console" button), so those queries are expected
            # (TASK-47962).
            reflow = {
                "#personas-workbench",
                "#personas-library-pane",
                "#personas-work-area",
                "#personas-inspector-pane",
                "#personas-library-rail-handle",
                "#personas-inspector-rail-handle",
            }
            original_query_one = screen.query_one

            def fail_query(selector, *args, **kwargs):
                if selector in reflow:
                    raise AssertionError(
                        f"unchanged compact state should not reflow {selector}"
                    )
                return original_query_one(selector, *args, **kwargs)

            def fail_rails():
                raise AssertionError("unchanged compact state should not sync the rails")

            # Patched for this one call only, so unmount teardown runs unpatched.
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(screen, "query_one", fail_query)
                patch.setattr(screen, "_sync_personas_rails", fail_rails)
                screen._sync_responsive_workbench()

    async def test_resize_hook_has_google_style_docstring(self):
        docstring = inspect.getdoc(PersonasScreen.on_resize)

        assert docstring is not None
        assert "Args:" in docstring
        assert "event:" in docstring

    async def test_characters_mode_lists_library_rows(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            rows = list_state(screen).items
            assert [r.name for r in rows] == ["Detective Sam", "Lab Assistant"]

    async def test_footer_shortcut_context_set_and_cleared(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            context = screen._shortcut_context()
            rendered = context.render()
            # Frame slice B3 (spec 4.8): arrival focuses the list, and the
            # footer names that context's keys (F-038's accelerators among
            # them); ctrl+f and ctrl+n are F1 only, and no hint shows a key
            # that does nothing here (task-445).
            assert rendered.startswith(
                "enter open | / search | n new | i import | c/p/d/l [ ] kind | m mark"
            )
            assert "F6 next pane" in rendered
            assert "save" not in rendered.lower()
            assert "attach" not in rendered.lower()
            # Frame slice B3 (G9c): the screen-level ctrl+enter is retired.
            assert "ctrl+enter" not in rendered.lower()
            assert "ctrl+f" not in rendered and "ctrl+n" not in rendered
            # space on/off is for book kinds, so it stays hidden here.
            assert "space" not in rendered.lower()
            assert context.source == "personas"
            # task-264: the registration lands on the SCREEN's own footer,
            # not the harness's default-screen stand-in.
            footer = screen.query_one(AppFooterStatus)
            assert footer.shortcut_text.startswith(rendered)
            await pilot.app.pop_screen()
            await pilot.pause()
            # task-264: the context dies WITH the screen -- its footer is
            # detached from the DOM along with it (Textual's `is_mounted`
            # flag is stale after removal; `parent is None` is the reliable
            # signal), so no stale personas hints can leak to another
            # surface. The default-screen stand-in (never registered
            # against) shows the default shortcuts.
            assert footer.parent is None
            default_footer = pilot.app.query_one(AppFooterStatus)
            assert default_footer.shortcut_text == AppFooterStatus.DEFAULT_SHORTCUT_TEXT

    async def test_footer_advertises_space_toggle_in_dictionaries_mode(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        """F-038: the dictionary row toggle key is disclosed only in its mode,
        and (frame slice B3, B2a's R-040) only while the list it acts on holds
        focus with a row under its cursor."""
        mock_app_instance.chat_dictionary_scope_service = SimpleNamespace(
            list_dictionaries=AsyncMock(
                return_value={
                    "dictionaries": [
                        {"id": 7, "name": "Slang", "entry_count": 1, "enabled": True}
                    ]
                }
            )
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert "space" not in screen._shortcut_context().render().lower()
            await screen._apply_mode("dictionaries")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            item_list = screen.query_one(RoleplayItemList)
            item_list.focus()
            item_list.highlighted = 0
            await pilot.pause()
            rendered = screen._shortcut_context().render().lower()
            assert "space on/off" in rendered
            screen.query_one("#personas-library-search").focus()
            await pilot.pause()
            assert "space" not in screen._shortcut_context().render().lower()
            item_list.focus()
            await screen._apply_mode("characters")
            await pilot.pause()
            assert "space" not in screen._shortcut_context().render().lower()

    async def test_mode_chips_advertise_their_ctrl_shortcut(
        self, mock_app_instance, stub_characters
    ):
        """F-038: each mode chip tooltip carries its Ctrl+N jump key."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            expected = {
                "characters": ("Characters — who the AI plays.", "(c)"),
                "personas": ("Personas — who you play in the chat.", "(p)"),
                "dictionaries": ("Dictionaries — text find/replace rules.", "(d)"),
                "lore": ("Lore — world facts injected on keywords.", "(l)"),
            }
            for mode, (descriptor, hint) in expected.items():
                tooltip = screen.query_one(f"#personas-mode-{mode}", Button).tooltip
                assert descriptor in tooltip, mode
                assert hint in tooltip, mode

    async def test_unmount_clear_does_not_stomp_other_screens_context(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            # task-264: the registration lands on the SCREEN's own footer,
            # not the harness's default-screen stand-in.
            footer = screen.query_one(AppFooterStatus)
            # Another screen registers its context (switch_screen mounts the
            # incoming screen before unmounting the outgoing one).
            footer.set_shortcut_context(
                ShortcutContext(
                    source="console",
                    actions=(ShortcutAction("ctrl+enter", "send"),),
                )
            )
            screen._clear_footer_shortcuts()
            assert "ctrl+enter send" in footer.shortcut_text
            assert footer.shortcut_text != AppFooterStatus.DEFAULT_SHORTCUT_TEXT

    async def test_purpose_line_shows_live_counts_per_mode(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        """F-033: the merged purpose line carries each mode's live count."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            purpose = screen.query_one("#personas-purpose", Static)
            assert "· 2" in str(purpose.renderable)
            assert "Characters" in str(purpose.renderable)
            await pilot.click("#personas-mode-personas")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert "· 1" in str(purpose.renderable)
            assert "Personas" in str(purpose.renderable)
            await pilot.click("#personas-mode-dictionaries")
            await pilot.pause()
            assert "Dictionaries" in str(purpose.renderable)

    async def test_placeholder_modes_show_placeholder_panel(
        self, mock_app_instance, stub_characters
    ):
        """ "prompts" is the one remaining placeholder mode: dictionaries shipped
        in Roleplay P1a and lore shipped in Roleplay P2a (Task 6); prompts is
        retired to the Library (Task 7) and has no chip, so it is reached
        directly via ``_apply_mode`` rather than a chip click."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await screen._apply_mode("prompts")
            await pilot.pause()
            assert screen.state.active_mode == "prompts"
            placeholder = screen.query_one("#personas-mode-placeholder", Static)
            assert placeholder.display is True
            assert "moving to the Library" in str(placeholder.renderable)

    async def test_mode_chips_are_self_explaining_and_mark_coming_soon(
        self, mock_app_instance, stub_characters
    ):
        """All chip modes are live now (Lore shipped in Roleplay P2a Task 6);
        no chip carries the "soon" suffix anymore."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            lore_chip = screen.query_one("#personas-mode-lore", Button)
            # F-038: chip tooltips carry their single-letter mode key.
            assert lore_chip.tooltip == "Lore — world facts injected on keywords. (l)"
            assert "soon" not in str(lore_chip.label).lower()
            char_chip = screen.query_one("#personas-mode-characters", Button)
            assert "soon" not in str(char_chip.label).lower()

    async def test_coming_soon_mode_shows_inviting_copy(
        self, mock_app_instance, stub_characters
    ):
        """ "prompts" is the last mode still rendered as a placeholder (retired
        to the Library, Task 7) - lore now has its own live detail view."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await screen._apply_mode("prompts")
            await pilot.pause()
            body = str(
                screen.query_one("#personas-mode-placeholder", Static).renderable
            )
            assert "moving to the library" in body.lower()
            assert "not available yet" not in body.lower()

    async def test_title_reframed_to_roleplay_keeps_state_suffix(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            title = screen.query_one("#personas-header #workbench-header-title", Static)
            assert str(title.renderable).startswith("Roleplay")
            status = screen.query_one(
                "#personas-header #workbench-header-status", Static
            )
            # Roleplay frame B1: the status word is the data source, never a
            # readiness badge; the provider block is the header's own chip.
            assert str(status.renderable) == "Local"
            assert screen.query_one("#personas-header-blocked").display is True
            # The kind is the subtitle; the item (interim) names a new draft.
            screen._edit_mode = "create"
            screen._update_title()
            await pilot.pause()
            subtitle = screen.query_one(
                "#personas-header #workbench-header-subtitle", Static
            )
            assert str(subtitle.renderable) == "Characters"
            item = screen.query_one("#personas-header-item", FittedText)
            assert item.value == ("New character", True)

    async def test_purpose_shows_active_mode_descriptor_and_updates_on_switch(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            purpose = screen.query_one("#personas-purpose", Static)
            assert "who the AI plays" in str(
                purpose.renderable
            )  # characters is the default mode
            await screen._apply_mode("personas")
            await pilot.pause()
            # F-033: the purpose line also carries the live count.
            assert str(screen.query_one("#personas-purpose", Static).renderable) == (
                "Personas — who you play in the chat · 0"
            )


class TestCharacterSelectionAndEdit:
    async def test_row_selection_shows_card_and_inspector(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            assert screen.state.selected_entity_id == "1"
            assert screen._edit_mode == "view"
            assert "Selected: Detective Sam" in str(
                screen.query_one("#personas-selected-name", Static).renderable
            )

    async def test_card_body_populates_on_selection(
        self, mock_app_instance, stub_characters
    ):
        """The card's BODY must populate: placeholder hidden, fields filled.

        Mirrors the screenshot QA defect where the inspector and preview
        populated but the center card kept its 'No character loaded.'
        placeholder with an empty details area.
        """
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.query_one("#ccp-character-card-view").display is True
            placeholder = screen.query_one("#personas-character-card-empty")
            assert placeholder.display is False
            body = screen.query_one("#personas-character-card-body")
            assert body.display is True
            name = screen.query_one("#personas-character-card-name", Static)
            assert "Detective Sam" in str(name.renderable)

    async def test_new_button_opens_editor_in_create_mode(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            # Select a character first: entering create mode must not leave
            # the previous selection's identity in the inspector.
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            await start_new(pilot)
            await pilot.pause()
            assert screen._edit_mode == "create"
            editor = screen.query_one("#ccp-character-editor-view")
            assert editor.display is True
            assert not list(screen.query("#ccp-persona-editor-view"))
            assert not list(screen.query("#personas-dictionary-detail"))
            assert not list(screen.query("#personas-lore-detail"))
            selected_name = str(
                screen.query_one("#personas-selected-name", Static).renderable
            )
            assert "Detective Sam" not in selected_name
            # Unsaved gating must survive the identity reset: no Console
            # action is offered for a pristine create session (F-031: the
            # readiness line falls back to the no-selection guidance).
            readiness = str(
                screen.query_one("#personas-readiness-console", Static).renderable
            )
            assert readiness == "Pick a character or persona to start chatting."
            assert screen._console_action_allowed() is False

    async def test_ctrl_n_opens_editor_in_create_mode(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await start_new(pilot, via="ctrl+n")
            await pilot.pause()
            assert screen._edit_mode == "create"
            assert screen.query_one("#ccp-character-editor-view").display is True

    async def test_ctrl_f_focuses_library_search(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            await _mounted(pilot)
            await pilot.pause()
            await pilot.press("ctrl+f")
            await pilot.pause()
            focused = pilot.app.focused
            assert focused is not None
            assert focused.id == "personas-library-search"

    async def test_save_with_missing_name_blocks_and_shows_validation(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        """Blocked saves render in the editor footer; the inspector says
        "editing..." while an editor is open (the footer is the single
        in-editor validation surface)."""
        created = []
        monkeypatch.setattr(
            character_handler_module,
            "create_character",
            lambda _db, data: created.append(data) or 99,
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await start_new(pilot)
            await pilot.pause()
            from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
                CharacterSaveRequested,
            )

            screen.post_message(
                CharacterSaveRequested({"name": "", "first_message": "Hi"})
            )
            await pilot.pause()
            editor_validation = screen.query_one(
                "#personas-char-editor-validation", Static
            )
            assert "name: required" in str(editor_validation.renderable)
            summary = screen.query_one("#personas-validation-summary", Static)
            assert "Validation: editing..." in str(summary.renderable)
            assert "OK" not in str(summary.renderable)
        assert created == []

    async def test_character_book_errors_render_in_editor_footer(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        """Screen-side validation (character_book) renders in the editor footer."""
        created = []
        monkeypatch.setattr(
            character_handler_module,
            "create_character",
            lambda _db, data: created.append(data) or 99,
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await start_new(pilot)
            await pilot.pause()
            from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
                CharacterSaveRequested,
            )

            # entries is required (and must be a list) when a book is present.
            screen.post_message(
                CharacterSaveRequested(
                    {"name": "Bookish", "character_book": {"entries": "nope"}}
                )
            )
            await pilot.pause()
            editor_validation = screen.query_one(
                "#personas-char-editor-validation", Static
            )
            assert "character_book" in str(editor_validation.renderable)
            summary = screen.query_one("#personas-validation-summary", Static)
            assert "Validation: editing..." in str(summary.renderable)
        assert created == []

    async def test_inspector_validation_reads_editing_while_editor_open(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        """Editor open -> inspector "editing..."; save success -> back to OK."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            EditCharacterRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            CharacterSaveRequested,
        )

        monkeypatch.setattr(
            character_handler_module, "update_character", lambda _db, cid, data: True
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            summary = screen.query_one("#personas-validation-summary", Static)
            assert "Validation: OK" in str(summary.renderable)
            screen.post_message(EditCharacterRequested("1"))
            await pilot.pause()
            assert "Validation: editing..." in str(summary.renderable)
            screen.post_message(
                CharacterSaveRequested({"name": "Detective Sam", "version": 1})
            )
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert "Validation: OK" in str(summary.renderable)

    async def test_inspector_validation_back_to_ok_on_editor_cancel(
        self, mock_app_instance, stub_characters
    ):
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            EditCharacterRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            CharacterEditorCancelled,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            screen.post_message(EditCharacterRequested("1"))
            await pilot.pause()
            summary = screen.query_one("#personas-validation-summary", Static)
            assert "Validation: editing..." in str(summary.renderable)
            screen.post_message(CharacterEditorCancelled())
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert "Validation: OK" in str(summary.renderable)

    async def test_save_calls_create_and_refreshes(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        created = []
        monkeypatch.setattr(
            character_handler_module,
            "create_character",
            lambda _db, data: created.append(data) or 99,
        )

        def fetch_all_with_created(_db):
            characters = [dict(c) for c in CHARACTERS]
            if created:
                characters.append({"id": 99, "name": "New Hero", "version": 1})
            return characters

        monkeypatch.setattr(
            character_handler_module, "fetch_all_characters", fetch_all_with_created
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await start_new(pilot)
            await pilot.pause()
            from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
                CharacterSaveRequested,
            )

            screen.post_message(
                CharacterSaveRequested({"name": "New Hero", "first_message": "Hi"})
            )
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.state.selected_entity_id == "99"
            assert screen._edit_mode == "view"
        assert created and created[0]["name"] == "New Hero"

    async def test_edit_requested_for_mismatched_character_is_ignored(
        self, mock_app_instance, stub_characters
    ):
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            EditCharacterRequested,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            screen.post_message(EditCharacterRequested(2))
            await pilot.pause()
            assert screen._edit_mode == "view"
            assert not list(screen.query("#ccp-character-editor-view"))

    async def test_mode_switch_during_save_does_not_render_character_into_other_mode(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        import threading

        release = threading.Event()
        created = []

        def blocking_create(_db, data):
            release.wait(timeout=5)
            created.append(data)
            return 99

        monkeypatch.setattr(
            character_handler_module, "create_character", blocking_create
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await start_new(pilot)
            await pilot.pause()
            from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
                CharacterSaveRequested,
            )

            screen.post_message(
                CharacterSaveRequested({"name": "New Hero", "first_message": "Hi"})
            )
            await pilot.pause()  # Save worker is now blocked inside create_character.
            await screen._apply_mode("prompts")
            await pilot.pause()
            release.set()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert created and created[0]["name"] == "New Hero"
            assert screen.state.active_mode == "prompts"
            assert screen.state.selected_entity_id is None
            placeholder = screen.query_one("#personas-mode-placeholder", Static)
            assert placeholder.display is True
            assert screen.query_one("#ccp-character-card-view").display is False
            assert "New Hero" not in str(
                screen.query_one("#personas-selected-name", Static).renderable
            )


class TestPersonasMode:
    async def _enter_personas_mode(self, pilot):
        screen = await _mounted(pilot)
        await pilot.pause()
        await pilot.click("#personas-mode-personas")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        return screen

    async def test_personas_mode_lists_profiles(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)
            rows = list_state(screen).items
            assert [r.name for r in rows] == ["Archivist"]

    async def test_personas_mode_copy_avoids_human_identity_actions(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            chip = screen.query_one("#personas-mode-personas", Button)
            assert str(chip.label) == "Personas"

            await pilot.click("#personas-mode-personas")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            # F-034: the descriptor teaches the genre convention (who YOU
            # play) - and F-033 merged the live count into the same line.
            assert (
                str(screen.query_one("#personas-purpose", Static).renderable)
                == "Personas — who you play in the chat · 1"
            )
            visible_copy = "\n".join(
                [
                    str(widget.label)
                    if isinstance(widget, Button)
                    else str(widget.renderable)
                    for widget in screen.query("Button, Static")
                    if widget.display
                ]
            )
            for forbidden in (
                "User" + " Profiles",
                "Set as my name",
                "Clear my name",
                "Chatting as",
            ):
                assert forbidden not in visible_copy

    async def test_personas_mode_service_failure_shows_recovery_state(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        stub_scope_service.list_persona_profiles.side_effect = RuntimeError(
            "scope offline"
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)

            recovery = screen.query_one("#personas-service-error", Static)
            copy = str(recovery.renderable)
            assert "Personas unavailable" in copy
            assert "Unavailable:" in copy
            assert "Recovery:" in copy
            assert "scope offline" in copy
            assert not list(screen.query("#personas-library-empty"))

    async def test_personas_mode_service_failure_replaces_stale_rows(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)
            assert [r.name for r in list_state(screen).items] == ["Archivist"]

            stub_scope_service.list_persona_profiles.side_effect = RuntimeError(
                "scope offline"
            )
            screen._refresh_profile_rows_worker()
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert screen.query_one("#personas-service-error", Static)
            assert not visible_item_ids(screen)

    async def test_personas_mode_empty_state_copy_offers_new_and_import(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        stub_scope_service.list_persona_profiles.return_value = {
            "items": [],
            "total": 0,
        }

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)

            empty = screen.query_one("#personas-library-empty", Static)
            # Frame slice B2b: Import is offered in Personas too (an Actor
            # Pack can be a persona); dev said "use New".
            assert (
                str(empty.renderable)
                == "No personas yet - use New or Import to add one."
            )
            assert not list(screen.query("#personas-service-error"))

    async def test_profile_selection_shows_card(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)
            await select_roleplay_item(
                pilot, pilot.app.screen, "persona:p-1", via="click"
            )
            await pilot.pause()
            assert screen.state.selected_entity_kind == "persona"
            assert screen.query_one("#ccp-persona-card-view").display is True
            assert "Selected: Archivist" in str(
                screen.query_one("#personas-selected-name", Static).renderable
            )

    async def test_profile_save_calls_scope_service(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)
            await start_new(pilot)
            await pilot.pause()
            assert screen._edit_mode == "create"
            screen.post_message(PersonaProfileSaveRequested({"name": "Mentor"}))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            stub_scope_service.create_persona_profile.assert_awaited_once()
            # Save-in-place: create -> edit, the editor stays open (not the
            # read-only card).
            assert screen._edit_mode == "edit"
            assert screen.query_one("#ccp-persona-editor-view").display is True
            assert not list(screen.query("#ccp-character-editor-view"))
            assert not list(screen.query("#personas-dictionary-detail"))
            assert not list(screen.query("#personas-lore-detail"))

    async def test_profile_save_refresh_failure_updates_purpose_line_and_recovery(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)
            assert "· 1" in str(
                screen.query_one("#personas-purpose", Static).renderable
            )

            stub_scope_service.list_persona_profiles.side_effect = RuntimeError(
                "scope offline"
            )
            await start_new(pilot)
            await pilot.pause()
            screen.post_message(PersonaProfileSaveRequested({"name": "Mentor"}))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert screen.query_one("#personas-service-error", Static)
            assert not visible_item_ids(screen)
            assert "· 0" in str(
                screen.query_one("#personas-purpose", Static).renderable
            )

    async def test_profile_edit_save_calls_update(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)
            await select_roleplay_item(
                pilot, pilot.app.screen, "persona:p-1", via="click"
            )
            await pilot.pause()
            screen.post_message(EditPersonaProfileRequested("p-1"))
            await pilot.pause()
            assert screen._edit_mode == "edit"
            assert screen.query_one("#ccp-persona-editor-view").display is True
            screen.post_message(
                PersonaProfileSaveRequested({"id": "p-1", "name": "Archivist 2"})
            )
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            stub_scope_service.update_persona_profile.assert_awaited_once()
            assert stub_scope_service.update_persona_profile.await_args.args[0] == "p-1"
            # Save-in-place: the editor stays open after an edit save too.
            assert screen._edit_mode == "edit"
            assert screen.query_one("#ccp-persona-editor-view").display is True

    async def test_persona_save_clears_the_unsaved_chip_without_the_poll(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        """Roleplay frame B1: the post-save sync inside ``_after_profile_save``
        runs while the persona save is still flagged in flight, so a chip
        repainted only there would stay "Unsaved" after a successful save until
        some unrelated refresh. With the readiness poll stopped, the save path
        alone must clear it."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._enter_personas_mode(pilot)
            screen._console_readiness_poll_timer.stop()
            await select_roleplay_item(
                pilot, pilot.app.screen, "persona:p-1", via="click"
            )
            await pilot.pause()
            screen.post_message(EditPersonaProfileRequested("p-1"))
            await pilot.pause()
            screen.state.has_unsaved_changes = True
            screen._update_title()
            chip = screen.query_one("#personas-header-unsaved", FittedText)
            assert chip.display is True
            screen.post_message(
                PersonaProfileSaveRequested({"id": "p-1", "name": "Archivist 2"})
            )
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            stub_scope_service.update_persona_profile.assert_awaited_once()
            assert screen._profile_save_operation_inflight is False
            assert chip.display is False

    async def test_local_profile_editor_roundtrip_builds_local_update_schema(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        raw_local_record = {
            **PROFILE,
            "description": "RAW-LOCAL-DESCRIPTION-SENTINEL",
            "personality_traits": "RAW-LOCAL-TRAITS-SENTINEL",
        }
        stub_scope_service.list_persona_profiles.return_value = {
            "items": [dict(raw_local_record)],
            "total": 1,
        }
        stub_scope_service.get_persona_profile.return_value = dict(raw_local_record)
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)
            await select_roleplay_item(
                pilot, pilot.app.screen, "persona:p-1", via="click"
            )
            await pilot.pause()
            screen.post_message(EditPersonaProfileRequested("p-1"))
            await pilot.pause()

            description = screen.query_one("#personas-editor-description", TextArea)
            personality_traits = screen.query_one(
                "#personas-editor-personality-traits", TextArea
            )
            assert description.text == "RAW-LOCAL-DESCRIPTION-SENTINEL"
            assert personality_traits.text == "RAW-LOCAL-TRAITS-SENTINEL"

            screen.query_one("#personas-editor-name", Input).value = "Archivist Revised"
            await pilot.pause()
            await pilot.press("ctrl+s")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            request = stub_scope_service.update_persona_profile.await_args.args[1]
            assert isinstance(request, LocalPersonaProfileUpdate)
            assert request.name == "Archivist Revised"
            assert request.description == "RAW-LOCAL-DESCRIPTION-SENTINEL"
            assert request.personality_traits == "RAW-LOCAL-TRAITS-SENTINEL"

    async def test_profile_save_failure_keeps_editor_open(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        stub_scope_service.create_persona_profile.side_effect = RuntimeError("boom")
        notifications: list[tuple[str, str]] = []
        app = PersonasTestApp(mock_app_instance)
        app.notify = lambda message, severity="information", **kwargs: (
            notifications.append((str(message), severity))
        )
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)
            await start_new(pilot)
            await pilot.pause()
            screen.post_message(PersonaProfileSaveRequested({"name": "Mentor"}))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert any(
                "Save failed" in message and severity == "error"
                for message, severity in notifications
            )
            assert screen._edit_mode == "create"
            assert screen.query_one("#ccp-persona-editor-view").display is True

    async def test_local_profile_save_passes_local_schema_with_local_only_fields(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)
            await start_new(pilot)
            await pilot.pause()
            screen.post_message(
                PersonaProfileSaveRequested(
                    {
                        "name": "Mentor",
                        "description": "Guides new users",
                        "personality_traits": "patient, curious",
                    }
                )
            )
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            stub_scope_service.create_persona_profile.assert_awaited_once()
            request = stub_scope_service.create_persona_profile.await_args.args[0]
            assert isinstance(request, LocalPersonaProfileCreate)
            assert request.name == "Mentor"
            assert request.description == "Guides new users"
            assert request.personality_traits == "patient, curious"

    async def test_server_profile_save_omits_local_only_fields(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)
            await screen.handle_runtime_backend_changed("server")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            await start_new(pilot)
            await pilot.pause()
            screen.post_message(
                PersonaProfileSaveRequested(
                    {
                        "name": "Mentor",
                        "description": "Must remain local",
                        "personality_traits": "must remain local",
                    }
                )
            )
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            request = stub_scope_service.create_persona_profile.await_args.args[0]
            assert isinstance(request, PersonaProfileCreate)
            assert (
                request.model_dump()
                .keys()
                .isdisjoint({"description", "personality_traits"})
            )
            assert stub_scope_service.create_persona_profile.await_args.kwargs[
                "mode"
            ] == ("server")

    async def test_server_profile_edit_blocks_and_omits_local_only_fields(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)
            await screen.handle_runtime_backend_changed("server")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "persona:p-1", via="click"
            )
            await pilot.pause()
            screen.post_message(EditPersonaProfileRequested("p-1"))
            await pilot.pause()

            assert screen.query_one("#personas-editor-description").disabled is True
            assert (
                screen.query_one("#personas-editor-personality-traits").disabled is True
            )
            screen.post_message(
                PersonaProfileSaveRequested(
                    {
                        "id": "p-1",
                        "version": 1,
                        "name": "Archivist 2",
                        "description": "Must remain local",
                        "personality_traits": "must remain local",
                    }
                )
            )
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            request = stub_scope_service.update_persona_profile.await_args.args[1]
            assert isinstance(request, PersonaProfileUpdate)
            assert (
                request.model_dump()
                .keys()
                .isdisjoint({"description", "personality_traits"})
            )
            assert stub_scope_service.update_persona_profile.await_args.kwargs[
                "mode"
            ] == ("server")

    async def test_double_save_creates_once(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)
            await start_new(pilot)
            await pilot.pause()
            screen.post_message(PersonaProfileSaveRequested({"name": "Mentor"}))
            screen.post_message(PersonaProfileSaveRequested({"name": "Mentor"}))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            stub_scope_service.create_persona_profile.assert_awaited_once()

    async def test_character_mode_unaffected(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._enter_personas_mode(pilot)
            await pilot.click("#personas-mode-characters")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.state.active_mode == "characters"
            rows = list_state(screen).items
            assert [r.name for r in rows] == ["Detective Sam", "Lab Assistant"]


PROFILES_FOR_SEARCH = [
    {
        "id": "p-1",
        "name": "Archivist",
        "description": "Preserve and retrieve",
        "system_prompt": "You are a meticulous archivist.",
    },
    {
        "id": "p-2",
        "name": "Navigator",
        "description": "Charts the course",
        "system_prompt": "You guide the user.",
    },
]


class TestSearch:
    async def _wait_for_search_render(self, pilot: Any) -> None:
        await pilot.pause(
            personas_screen_module.PERSONAS_SEARCH_DEBOUNCE_SECONDS + 0.05
        )
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

    async def test_search_input_debounces_rapid_changes(
        self,
        mock_app_instance: Any,
        stub_characters: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Rapid search edits render only the final query after the debounce window."""

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()

            rendered_queries: list[str] = []
            original_render = screen._render_library_rows

            async def observe_render(
                *,
                expected_query: str | None = None,
                expected_mode: str | None = None,
            ) -> None:
                rendered_queries.append(screen.state.search_query)
                await original_render(
                    expected_query=expected_query,
                    expected_mode=expected_mode,
                )

            monkeypatch.setattr(screen, "_render_library_rows", observe_render)

            search_input = screen.query_one("#personas-library-search")
            search_input.value = "s"
            search_input.value = "sa"
            search_input.value = "sam"

            await pilot.pause(0.05)
            assert rendered_queries == []

            await self._wait_for_search_render(pilot)
            assert rendered_queries == ["sam"]
            rows = list_state(screen).items
            assert [r.name for r in rows] == ["Detective Sam"]

    async def test_stale_fts_search_result_does_not_update_library_rows(
        self,
        mock_app_instance: Any,
        stub_characters: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A slower search result is dropped if the query changes while it awaits."""

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()

            screen.LIBRARY_FTS_THRESHOLD = 2
            library = screen.query_one("#personas-library-pane")
            original_update_rows = library.update_rows
            rendered_rows: list[tuple[str, ...]] = []

            async def observe_update_rows(rows: tuple[Any, ...], **kwargs: Any) -> None:
                rendered_rows.append(tuple(row.name for row in rows))
                await original_update_rows(rows, **kwargs)

            async def fake_to_thread(
                function: Any,
                query: str,
                *args: Any,
                **kwargs: Any,
            ) -> list[dict[str, Any]]:
                screen.state.search_query = "lab"
                return [{"id": 1, "name": "Detective Sam"}]

            monkeypatch.setattr(library, "update_rows", observe_update_rows)
            monkeypatch.setattr(
                personas_screen_module.asyncio, "to_thread", fake_to_thread
            )

            screen.state.search_query = "sam"
            await screen._render_search_query(query="sam", mode="characters")
            await pilot.pause()

            assert rendered_rows == []

    async def test_search_filters_loaded_characters_locally(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            # Type into the search input
            search_input = screen.query_one("#personas-library-search")
            search_input.value = "sam"
            await self._wait_for_search_render(pilot)
            rows = list_state(screen).items
            assert [r.name for r in rows] == ["Detective Sam"]
            # B2a (spec 1.5.1): the match count is the pane's border title.
            pane = screen.query_one("#personas-library-pane")
            assert str(pane.border_title) == "Characters 1 of 2"
            assert "· 1" in str(
                screen.query_one("#personas-purpose", Static).renderable
            )

    async def test_clearing_search_restores_all_rows(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            search_input = screen.query_one("#personas-library-search")
            # Filter first
            search_input.value = "sam"
            await self._wait_for_search_render(pilot)
            # Then clear
            search_input.value = ""
            await self._wait_for_search_render(pilot)
            rows = list_state(screen).items
            assert [r.name for r in rows] == ["Detective Sam", "Lab Assistant"]
            pane = screen.query_one("#personas-library-pane")
            assert str(pane.border_title) == "Characters 2"
            assert "· 2" in str(
                screen.query_one("#personas-purpose", Static).renderable
            )

    async def test_search_is_case_insensitive(self, mock_app_instance, stub_characters):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            search_input = screen.query_one("#personas-library-search")
            search_input.value = "LAB"
            await self._wait_for_search_render(pilot)
            rows = list_state(screen).items
            assert [r.name for r in rows] == ["Lab Assistant"]

    async def test_search_filters_profiles_in_personas_mode(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        # Replace the scope service stub with two profiles
        stub_scope_service.list_persona_profiles = AsyncMock(
            return_value={"items": [dict(p) for p in PROFILES_FOR_SEARCH], "total": 2}
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await pilot.click("#personas-mode-personas")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            # Two profiles loaded; now search for "nav"
            search_input = screen.query_one("#personas-library-search")
            search_input.value = "nav"
            await self._wait_for_search_render(pilot)
            rows = list_state(screen).items
            assert [r.name for r in rows] == ["Navigator"]
            pane = screen.query_one("#personas-library-pane")
            assert str(pane.border_title) == "Personas 1 of 2"
            assert "· 2" in str(
                screen.query_one("#personas-purpose", Static).renderable
            )

    async def test_mode_switch_clears_search(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            # Search in characters mode
            search_input = screen.query_one("#personas-library-search")
            search_input.value = "sam"
            await self._wait_for_search_render(pilot)
            assert len(visible_item_ids(screen)) == 1
            # Switch to personas mode and back
            await pilot.click("#personas-mode-personas")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            await pilot.click("#personas-mode-characters")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            # All rows visible after round-trip
            rows = list_state(screen).items
            assert [r.name for r in rows] == ["Detective Sam", "Lab Assistant"]
            # Search input is cleared
            assert screen.query_one("#personas-library-search").value == ""

    # NOTE (P3a Task 4): the old in-memory-vs-FTS hybrid search (gated on
    # LIBRARY_FTS_THRESHOLD, using ccp_character_handler.search_characters_fts and
    # the "Showing N ... from full library" copy) was replaced by a single paged
    # DB search (get_character_page_for_ui / count_character_page). The former
    # tests test_fts_path_used_for_large_libraries,
    # test_fts_search_count_uses_unbounded_full_library_copy, and
    # test_fts_search_runs_off_the_event_loop covered that removed path; the
    # off-thread guarantee for the new path is covered in
    # Tests/UI/test_personas_library_scale.py.

    async def test_concurrent_renders_do_not_duplicate_rows(
        self, mock_app_instance, stub_characters
    ):
        """Two back-to-back renders must serialize instead of double-mounting."""
        import asyncio

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await asyncio.gather(
                screen._render_library_rows(), screen._render_library_rows()
            )
            await pilot.pause()
            rows = list_state(screen).items
            assert [r.name for r in rows] == ["Detective Sam", "Lab Assistant"]


class TestImportExport:
    """Path-based import/export flows; file dialogs are never exercised."""

    @pytest.fixture
    def stub_db(self, monkeypatch):
        sentinel = object()
        monkeypatch.setattr(
            "tldw_chatbook.UI.Screens.personas_screen.PersonasScreen._character_db", lambda _self: sentinel
        )
        return sentinel

    @staticmethod
    def _capture_notifications(app) -> list[tuple[str, str]]:
        """Shadow App.notify with an instance attribute, like _notify resolves it."""
        captured: list[tuple[str, str]] = []
        app.notify = lambda message, severity="information", **kwargs: captured.append(
            (str(message), severity)
        )
        return captured

    async def test_json_export_path_failure_never_logs_sensitive_destination(
        self,
        tmp_path,
    ):
        from loguru import logger as loguru_logger

        secret = "credential-private-origin-message-text"
        hidden_parent = tmp_path / f".{secret}"
        hidden_parent.mkdir()
        target = hidden_parent / "character.json"
        messages: list[str] = []
        sink = loguru_logger.add(
            lambda message: messages.append(str(message)),
            level="DEBUG",
        )
        try:
            with pytest.raises(ValueError):
                PersonasScreen._write_text_file(str(target), "{}")
        finally:
            loguru_logger.remove(sink)

        assert secret not in "".join(messages)

    async def test_import_success_refreshes_selects_and_clears_search(
        self, mock_app_instance, stub_characters, monkeypatch, tmp_path
    ):
        card_bytes = b'{"name":"Imported Hero"}'
        card_path = tmp_path / "card.json"
        card_path.write_bytes(card_bytes)
        imported_sources: list[bytes] = []

        def fake_import(_db, source_bytes):
            imported_sources.append(source_bytes)
            return CharacterCardImportOutcome(3, True, None, None)

        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda _source_bytes: CharacterCardTTSInspection(),
        )
        monkeypatch.setattr(
            character_handler_module, "import_character_card_with_outcome", fake_import
        )

        def fetch_all_with_imported(_db):
            characters = [dict(c) for c in CHARACTERS]
            if imported_sources:
                characters.append({"id": 3, "name": "Imported Hero", "version": 1})
            return characters

        monkeypatch.setattr(
            character_handler_module, "fetch_all_characters", fetch_all_with_imported
        )
        monkeypatch.setattr(
            character_handler_module,
            "fetch_character_by_id",
            lambda _db, character_id: next(
                (
                    dict(c)
                    for c in fetch_all_with_imported(None)
                    if str(c["id"]) == str(character_id)
                ),
                None,
            ),
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            search_input = screen.query_one("#personas-library-search")
            search_input.value = "sam"
            await pilot.pause()
            await screen._import_character_from_path(str(card_path))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert imported_sources == [card_bytes]
            assert screen.state.selected_entity_id == "3"
            assert screen.query_one("#personas-library-search").value == ""
            rows = list_state(screen).items
            assert "Imported Hero" in [r.name for r in rows]

    async def test_import_success_notification_lingers_past_the_app_default(
        self, mock_app_instance, stub_characters, monkeypatch, tmp_path
    ):
        """task-445: the review saw the import-success toast flash by --
        it fired at the same instant the card view/inspector swapped in,
        against the app's plain 5s default. It must now request an explicit
        timeout longer than that default so it reads at normal pace."""
        card_bytes = b'{"name":"Imported Hero"}'
        card_path = tmp_path / "card.json"
        card_path.write_bytes(card_bytes)
        imported_sources: list[bytes] = []

        def fake_import(_db, source_bytes):
            imported_sources.append(source_bytes)
            return CharacterCardImportOutcome(3, True, None, None)

        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda _source_bytes: CharacterCardTTSInspection(),
        )
        monkeypatch.setattr(
            character_handler_module, "import_character_card_with_outcome", fake_import
        )

        def fetch_all_with_imported(_db):
            characters = [dict(c) for c in CHARACTERS]
            if imported_sources:
                characters.append({"id": 3, "name": "Imported Hero", "version": 1})
            return characters

        monkeypatch.setattr(
            character_handler_module, "fetch_all_characters", fetch_all_with_imported
        )
        monkeypatch.setattr(
            character_handler_module,
            "fetch_character_by_id",
            lambda _db, character_id: next(
                (
                    dict(c)
                    for c in fetch_all_with_imported(None)
                    if str(c["id"]) == str(character_id)
                ),
                None,
            ),
        )
        app = PersonasTestApp(mock_app_instance)
        calls: list[tuple[str, str, dict]] = []
        app.notify = lambda message, severity="information", **kwargs: calls.append(
            (str(message), severity, kwargs)
        )
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await screen._import_character_from_path(str(card_path))
            await pilot.pause()
        matches = [c for c in calls if c[0] == "Character imported."]
        assert matches, f"no 'Character imported.' notify call in {calls}"
        message, severity, kwargs = matches[-1]
        assert severity == "information"
        timeout = kwargs.get("timeout")
        assert timeout is not None and timeout > 5, (
            f"import-success notify must linger past the 5s app default, got {timeout!r}"
        )

    async def test_import_markdown_routes_through_character_import_helper(
        self, mock_app_instance, stub_characters, monkeypatch, tmp_path
    ):
        imported_sources: list[bytes] = []
        card_path = tmp_path / "card.md"
        card_path.write_text("# Character Card\n", encoding="utf-8")
        card_bytes = card_path.read_bytes()

        def fake_import(_db, source_bytes):
            imported_sources.append(source_bytes)
            return CharacterCardImportOutcome(3, True, None, None)

        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda _source_bytes: CharacterCardTTSInspection(),
        )
        monkeypatch.setattr(
            character_handler_module, "import_character_card_with_outcome", fake_import
        )

        def fetch_all_with_imported(_db):
            characters = [dict(c) for c in CHARACTERS]
            if imported_sources:
                characters.append({"id": 3, "name": "Markdown Hero", "version": 1})
            return characters

        monkeypatch.setattr(
            character_handler_module, "fetch_all_characters", fetch_all_with_imported
        )
        monkeypatch.setattr(
            character_handler_module,
            "fetch_character_by_id",
            lambda _db, character_id: next(
                (
                    dict(c)
                    for c in fetch_all_with_imported(None)
                    if str(c["id"]) == str(character_id)
                ),
                None,
            ),
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await screen._import_character_from_path(str(card_path))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert imported_sources == [card_bytes]
            assert screen.state.selected_entity_id == "3"

    async def test_import_invalid_markdown_uses_failure_path_without_selection_change(
        self, mock_app_instance, stub_characters, monkeypatch, tmp_path
    ):
        bad_path = tmp_path / "bad.md"
        bad_path.write_text("# Not a character card\n", encoding="utf-8")
        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda _source_bytes: CharacterCardTTSInspection(),
        )
        monkeypatch.setattr(
            character_handler_module,
            "import_character_card_with_outcome",
            lambda _db, _source_bytes: None,
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            await screen._import_character_from_path(str(bad_path))
            await pilot.pause()
            assert screen.state.selected_entity_id == "1"
            assert any(
                "valid character card" in message and severity == "error"
                for message, severity in notifications
            )

    async def test_second_import_request_ignored_while_dialog_active(
        self, mock_app_instance, stub_characters
    ):
        """A queued import action must not start a second dialog worker."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            calls: list[int] = []

            def counting_worker():
                calls.append(1)

                async def _noop():
                    pass

                return _noop()

            # Frame slice B2b: the one Import picker's worker (dev opened
            # Characters' own picker here).
            screen._roleplay_import_worker = counting_worker
            screen._io_dialog_active = True
            screen.post_message(PersonaActionRequested(action="import"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert calls == []
            # Sanity check: with the flag cleared the same wiring does fire.
            screen._io_dialog_active = False
            screen.post_message(PersonaActionRequested(action="import"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert calls == [1]

    async def test_import_existing_character_notifies_already_existed(
        self, mock_app_instance, stub_characters, monkeypatch, tmp_path
    ):
        """A name-conflict import returns an existing id; the copy must say so
        honestly (task-429: re-import does not update the existing character)."""
        card_path = tmp_path / "dupe.json"
        card_path.write_bytes(b'{"name":"Detective Sam"}')
        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda _source_bytes: CharacterCardTTSInspection(),
        )
        monkeypatch.setattr(
            character_handler_module,
            "import_character_card_with_outcome",
            lambda _db, _source_bytes: CharacterCardImportOutcome(1, False, None, None),
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await screen._import_character_from_path(str(card_path))
            await pilot.pause()
            assert screen.state.selected_entity_id == "1"
            assert any(
                "already existed" in message
                and "does not update an existing character" in message
                and severity == "information"
                for message, severity in notifications
            )
            assert not any(
                "Character imported." in message for message, _ in notifications
            )

    async def test_imported_lorebook_note_names_book(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        """The helper turns a saved character's world-book extension into
        readable copy naming the book and its entry count (task-429)."""
        monkeypatch.setattr(
            character_handler_module,
            "fetch_character_by_id",
            lambda _db, character_id: {
                "extensions": {
                    "character_world_books": [
                        {"name": "Second Chance Lore", "entries": [{}, {}]}
                    ]
                }
            },
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            note = await screen._imported_lorebook_note("7")
            assert "Second Chance Lore" in note
            assert "2 entries" in note

    async def test_imported_lorebook_note_coerces_json_string_extensions(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        """Extensions saved/returned as a JSON string must still be readable."""
        monkeypatch.setattr(
            character_handler_module,
            "fetch_character_by_id",
            lambda _db, character_id: {
                "extensions": json.dumps(
                    {"character_world_books": [{"name": "Old Lore"}]}
                )
            },
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            note = await screen._imported_lorebook_note("9")
            assert "Old Lore" in note
            assert "0 entries" in note

    async def test_imported_lorebook_note_empty_without_a_book(
        self, mock_app_instance, stub_characters
    ):
        """No world-book extension on the saved character yields no note."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            # stub_characters' fetch_character_by_id returns bare CHARACTERS
            # records with no `extensions` key at all.
            note = await screen._imported_lorebook_note("1")
            assert note == ""

    async def test_imported_lorebook_note_swallows_fetch_errors(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        """A DB error while re-fetching the character must never raise; the
        toast should simply omit the lorebook note (guard-every-read)."""

        def boom(_db, character_id):
            raise RuntimeError("db offline")

        monkeypatch.setattr(character_handler_module, "fetch_character_by_id", boom)
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            note = await screen._imported_lorebook_note("1")
            assert note == ""

    async def test_import_success_names_lorebook_in_toast(
        self, mock_app_instance, stub_characters, monkeypatch, tmp_path
    ):
        """A freshly imported card carrying an embedded book gets named in
        the success toast, end to end (task-429)."""
        card_path = tmp_path / "card.json"
        card_path.write_bytes(b'{"name":"Imported Hero"}')
        imported_sources: list[bytes] = []

        def fake_import(_db, source_bytes):
            imported_sources.append(source_bytes)
            return CharacterCardImportOutcome(3, True, None, None)

        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda _source_bytes: CharacterCardTTSInspection(),
        )
        monkeypatch.setattr(
            character_handler_module, "import_character_card_with_outcome", fake_import
        )

        def fetch_all_with_imported(_db):
            characters = [dict(c) for c in CHARACTERS]
            if imported_sources:
                characters.append({"id": 3, "name": "Imported Hero", "version": 1})
            return characters

        monkeypatch.setattr(
            character_handler_module, "fetch_all_characters", fetch_all_with_imported
        )

        def fetch_with_book(_db, character_id):
            record = next(
                (
                    dict(c)
                    for c in fetch_all_with_imported(None)
                    if str(c["id"]) == str(character_id)
                ),
                None,
            )
            if record and str(character_id) == "3":
                record["extensions"] = {
                    "character_world_books": [
                        {"name": "Second Chance Lore", "entries": [{}, {}]}
                    ]
                }
            return record

        monkeypatch.setattr(
            character_handler_module, "fetch_character_by_id", fetch_with_book
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await screen._import_character_from_path(str(card_path))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert any(
                message.startswith("Character imported.")
                and "Second Chance Lore" in message
                and "2 entries" in message
                and severity == "information"
                for message, severity in notifications
            )

    async def test_duplicate_copies_character_under_disambiguated_name(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        """Task-443 AC2: characters gained a Duplicate seam (the library-rail
        button now shows in Characters mode too), reusing the same
        ``create_character`` seam a normal Save-as-new already calls -
        mirrors ``test_duplicate_copies_entries_and_strategy`` (dictionaries)
        and the lore equivalent."""
        created_payloads: list[dict] = []
        characters = [dict(c) for c in CHARACTERS]

        def fake_create(_db, data):
            record = dict(data)
            record["id"] = 99
            record["version"] = 1
            characters.append(record)
            created_payloads.append(data)
            return 99

        monkeypatch.setattr(character_handler_module, "create_character", fake_create)
        monkeypatch.setattr(
            character_handler_module, "fetch_all_characters", lambda _db: list(characters)
        )
        monkeypatch.setattr(
            character_handler_module,
            "fetch_character_by_id",
            lambda _db, character_id: next(
                (dict(c) for c in characters if str(c["id"]) == str(character_id)),
                None,
            ),
        )
        app = PersonasTestApp(mock_app_instance)
        # Button-press tests need a real-terminal-sized layout: at the
        # default 80x24 the center panels overlap the library toolbar's
        # coordinates, so a Duplicate click silently lands on the
        # character-dictionaries panel instead (same reason
        # TestConsoleActions runs at 160x50).
        async with app.run_test(size=(200, 60)) as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            # Duplicate applies to characters (task-443); frame slice B2b
            # (spec 5.3) moved it from the library toolbar to the Inspector.
            assert screen.query_one("#personas-duplicate", Button).display
            await pilot.click("#personas-duplicate")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert len(created_payloads) == 1
            payload = created_payloads[0]
            assert payload["name"] == "Detective Sam (copy)"
            assert payload["description"] == "Noir detective"
            assert payload["first_message"] == "The name's {{char}}. Who's asking?"
            assert payload["alternate_greetings"] == [
                "An alternate opener.",
                "A third opener.",
            ]
            assert screen.state.selected_entity_id == "99"
            rows = list_state(screen).items
            assert "Detective Sam (copy)" in [r.name for r in rows]

    async def test_duplicate_name_conflict_notifies_error(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        from tldw_chatbook.DB.ChaChaNotes_DB import ConflictError

        def fake_create(_db, data):
            raise ConflictError(
                "already exists", entity="character_cards", entity_id=data["name"]
            )

        monkeypatch.setattr(character_handler_module, "create_character", fake_create)
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        # 200x60: see test_duplicate_copies_character_under_disambiguated_name.
        async with app.run_test(size=(200, 60)) as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            await pilot.click("#personas-duplicate")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.state.selected_entity_id == "1"
            assert any(
                "already exists" in message and severity == "error"
                for message, severity in notifications
            )

    async def test_stage_character_avatar_from_path_updates_editor_and_dirty_state(
        self, mock_app_instance, stub_characters, tmp_path
    ):
        avatar = tmp_path / "avatar.png"
        avatar.write_bytes(b"\x89PNG staged avatar")
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await start_new(pilot)
            await pilot.pause()

            await screen._stage_character_avatar_from_path(str(avatar))
            await pilot.pause()

            editor = screen.query_one(PersonasCharacterEditorWidget)
            assert editor.get_character_data()["image"] == b"\x89PNG staged avatar"
            assert (
                str(
                    screen.query_one(
                        "#personas-char-editor-avatar-status", Static
                    ).renderable
                )
                == "Avatar: embedded"
            )
            assert screen.state.has_unsaved_changes is True

    async def test_stage_character_avatar_rejects_unsupported_extension_without_mutation(
        self, mock_app_instance, stub_characters, tmp_path
    ):
        bad = tmp_path / "avatar.txt"
        bad.write_text("not an image")
        app = PersonasTestApp(mock_app_instance)
        notifications = TestImportExport._capture_notifications(app)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await start_new(pilot)
            await pilot.pause()

            await screen._stage_character_avatar_from_path(str(bad))
            await pilot.pause()

            editor = screen.query_one(PersonasCharacterEditorWidget)
            assert "image" not in editor.get_character_data()
            assert screen.state.has_unsaved_changes is False
            assert any(
                "Unsupported avatar image type" in msg for msg, _ in notifications
            )

    async def test_stage_character_avatar_rejects_oversize_without_mutation(
        self, mock_app_instance, stub_characters, tmp_path
    ):
        avatar = tmp_path / "avatar.png"
        with avatar.open("wb") as avatar_file:
            avatar_file.truncate(personas_screen_module.PERSONAS_AVATAR_MAX_BYTES + 1)
        app = PersonasTestApp(mock_app_instance)
        notifications = TestImportExport._capture_notifications(app)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await start_new(pilot)
            await pilot.pause()

            await screen._stage_character_avatar_from_path(str(avatar))
            await pilot.pause()

            editor = screen.query_one(PersonasCharacterEditorWidget)
            assert "image" not in editor.get_character_data()
            assert screen.state.has_unsaved_changes is False
            assert any("5 MB or smaller" in msg for msg, _ in notifications)

    async def test_stage_character_avatar_drops_stale_read_after_editor_restarts(
        self, mock_app_instance, stub_characters, monkeypatch, tmp_path
    ):
        avatar = tmp_path / "avatar.png"
        avatar.write_bytes(b"\x89PNG original avatar")
        app = PersonasTestApp(mock_app_instance)
        notifications = TestImportExport._capture_notifications(app)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await start_new(pilot)
            await pilot.pause()

            async def fake_to_thread(function: Any, path: str) -> bytes:
                screen._finish_cancel_edit()
                await screen._begin_create_character()
                return b"\x89PNG stale avatar"

            monkeypatch.setattr(
                personas_screen_module.asyncio, "to_thread", fake_to_thread
            )

            await screen._stage_character_avatar_from_path(str(avatar))
            await pilot.pause()

            editor = screen.query_one(PersonasCharacterEditorWidget)
            assert "image" not in editor.get_character_data()
            assert screen.state.has_unsaved_changes is False
            assert not any("Avatar staged" in msg for msg, _ in notifications)

    async def test_stage_character_avatar_requires_open_editor(
        self, mock_app_instance, stub_characters, tmp_path
    ):
        avatar = tmp_path / "avatar.png"
        avatar.write_bytes(b"\x89PNG staged avatar")
        app = PersonasTestApp(mock_app_instance)
        notifications = TestImportExport._capture_notifications(app)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()

            await screen._stage_character_avatar_from_path(str(avatar))
            await pilot.pause()

            assert screen.state.has_unsaved_changes is False
            assert any("Open a character editor" in msg for msg, _ in notifications)

    @staticmethod
    async def _open_persona_editor(pilot, mode: str):
        screen = await _mounted(pilot)
        await pilot.pause()
        await pilot.click("#personas-mode-personas")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        if mode == "create":
            await start_new(pilot)
            await pilot.pause()
        else:
            await select_roleplay_item(
                pilot, pilot.app.screen, "persona:p-1", via="click"
            )
            await pilot.pause()
            screen.post_message(EditPersonaProfileRequested("p-1"))
            await pilot.pause()
        assert screen._edit_mode == mode
        assert screen.state.has_unsaved_changes is False
        return screen

    @pytest.mark.parametrize("mode", ["create", "edit"])
    async def test_stage_character_avatar_ignores_persona_editor_session(
        self, mock_app_instance, stub_characters, stub_scope_service, tmp_path, mode
    ):
        avatar = tmp_path / f"persona-{mode}.png"
        avatar.write_bytes(b"\x89PNG persona editor avatar")
        app = PersonasTestApp(mock_app_instance)
        notifications = TestImportExport._capture_notifications(app)

        async with app.run_test() as pilot:
            screen = await self._open_persona_editor(pilot, mode)

            await screen._stage_character_avatar_from_path(str(avatar))
            await pilot.pause()

            assert not list(screen.query(PersonasCharacterEditorWidget))
            assert screen.state.has_unsaved_changes is False
            assert any("Open a character editor" in msg for msg, _ in notifications)

    @pytest.mark.parametrize("mode", ["create", "edit"])
    async def test_avatar_upload_request_ignores_persona_editor_session(
        self, mock_app_instance, stub_characters, stub_scope_service, mode
    ):
        calls: list[int] = []
        app = PersonasTestApp(mock_app_instance)
        notifications = TestImportExport._capture_notifications(app)

        async with app.run_test() as pilot:
            screen = await self._open_persona_editor(pilot, mode)

            def worker():
                calls.append(1)

                async def _noop():
                    pass

                return _noop()

            screen._avatar_upload_dialog_worker = worker
            screen.post_message(CharacterImageUploadRequested())
            await pilot.pause()
            await app.workers.wait_for_complete()

            assert calls == []
            assert screen._io_dialog_active is False
            assert screen.state.has_unsaved_changes is False
            assert any("Open a character editor" in msg for msg, _ in notifications)

    async def test_avatar_upload_request_launches_dialog_worker(
        self, mock_app_instance, stub_characters
    ):
        calls: list[int] = []
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await start_new(pilot)
            await pilot.pause()

            def worker():
                calls.append(1)

                async def _noop():
                    pass

                return _noop()

            screen._avatar_upload_dialog_worker = worker
            screen.post_message(CharacterImageUploadRequested())
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert calls == [1]

            screen.post_message(CharacterImageUploadRequested())
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert calls == [1]

    async def test_export_json_writes_file(
        self, mock_app_instance, stub_characters, stub_db, monkeypatch, tmp_path
    ):
        calls: list[tuple] = []

        def fake_export(db, character_id, include_image=True):
            calls.append((db, character_id, include_image))
            return '{"name": "Detective Sam"}'

        monkeypatch.setattr(
            personas_screen_module, "export_character_card_to_json", fake_export
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            target = tmp_path / "detective_sam.json"
            await screen._export_selected_character(str(target), fmt="json")
            await pilot.pause()
            assert calls and calls[0][0] is stub_db and calls[0][1] == 1
            assert target.read_text(encoding="utf-8") == '{"name": "Detective Sam"}'
            assert any(
                "Exported to" in message and severity == "information"
                for message, severity in notifications
            )

    async def test_export_png_delegates(
        self, mock_app_instance, stub_characters, stub_db, monkeypatch, tmp_path
    ):
        captured: dict = {}

        def fake_export_png(db, character_id, output_path, base_directory=None):
            captured.update(
                db=db,
                character_id=character_id,
                output_path=output_path,
                base_directory=base_directory,
            )
            return True

        monkeypatch.setattr(
            personas_screen_module, "export_character_card_to_png", fake_export_png
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            target = tmp_path / "detective_sam.png"
            await screen._export_selected_character(str(target), fmt="png")
            await pilot.pause()
            assert captured["db"] is stub_db
            assert captured["character_id"] == 1
            assert captured["output_path"] == str(target)
            assert any(
                "Exported to" in message and severity == "information"
                for message, severity in notifications
            )

    async def test_character_export_includes_voice_only_after_explicit_opt_in(
        self,
        mock_app_instance,
        stub_characters,
        stub_db,
        monkeypatch,
        tmp_path,
    ):
        exported_profiles: list[PortableTTSProfile | None] = []

        def fake_export(
            db,
            character_id,
            include_image=True,
            portable_tts_profile=None,
        ):
            assert db is stub_db
            assert character_id == 1
            exported_profiles.append(portable_tts_profile)
            return '{"spec": "chara_card_v2"}'

        monkeypatch.setattr(
            personas_screen_module,
            "export_character_card_to_json",
            fake_export,
        )
        profile = _character_tts_profile(1)
        portable = PortableTTSProfile(
            profile_id=profile.profile_id,
            draft=TTSProfileDraft(
                display_name=profile.display_name,
                provider_id=profile.provider_id,
                model_id=profile.model_id,
                voice_id=profile.voice_id,
                response_format=profile.response_format,
                speed=profile.speed,
                options=profile.options,
            ),
        )
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            monkeypatch.setattr(screen, "_queue_character_tts_refresh", lambda: None)
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            inspector = screen.query_one(PersonasInspectorPane)
            checkbox = inspector.query_one("#personas-export-include-tts", Checkbox)
            assert checkbox.value is False
            assert checkbox.disabled is True
            # task-2233: hidden while the character has no assigned profile.
            assert checkbox.display is False

            inspector.set_tts_export_available(True)
            assert checkbox.disabled is False
            # task-2233: an assignment makes it reappear.
            assert checkbox.display is True
            monkeypatch.setattr(
                screen,
                "_portable_tts_profile_for_export",
                lambda: portable,
            )

            await screen._export_selected_character(
                str(tmp_path / "ordinary.json"),
                fmt="json",
            )
            checkbox.value = True
            await screen._export_selected_character(
                str(tmp_path / "portable.json"),
                fmt="json",
            )

        assert exported_profiles == [None, portable]

    async def test_portable_import_preflights_before_character_write_and_commits(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        tmp_path,
    ):
        events: list[str] = []
        profile = _character_tts_profile(1)
        portable = PortableTTSProfile(
            profile_id=profile.profile_id,
            draft=TTSProfileDraft(
                display_name=profile.display_name,
                provider_id=profile.provider_id,
                model_id=profile.model_id,
                voice_id=profile.voice_id,
                response_format=profile.response_format,
                speed=profile.speed,
                options=profile.options,
            ),
        )
        observation = PortableProfileAvailabilityObservation(
            repository_generation=7,
            configuration_revision=3,
            profile=portable,
            availability="available",
        )
        plan = PortableProfileImportPlan(
            observation=observation,
            allowed_choices=("create",),
            reuse_profile=None,
            copy_candidate=portable,
        )
        character_ref = CharacterRef(
            source="local",
            authority_id="local-test-authority",
            character_id="1",
        )

        class _Service:
            async def observe_portable_profile(self, candidate):
                events.append("observe")
                assert candidate == portable
                return observation

            async def inspect_portable_profile_import(self, candidate):
                events.append("collisions")
                assert candidate == observation
                return plan

            async def get_assigned_profile(self, candidate):
                events.append("assignment")
                assert candidate == character_ref
                return LoadedCharacterTTSAssignment(7, None)

            async def commit_portable_profile_import(
                self,
                candidate_plan,
                choice,
                candidate_ref,
                *,
                expected_current,
            ):
                events.append("commit")
                assert (candidate_plan, choice, candidate_ref, expected_current) == (
                    plan,
                    "create",
                    character_ref,
                    None,
                )
                return PortableProfileImportResult(
                    created=True,
                    availability="available",
                    loaded=LoadedTTSProfile(7, profile),
                    assignment=CharacterTTSAssignment(
                        character_ref, profile.profile_id
                    ),
                )

        source = tmp_path / "portable-card.json"
        source.write_bytes(b"same immutable card bytes")
        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda source_bytes: (
                events.append("inspect") or CharacterCardTTSInspection(portable)
            ),
        )
        monkeypatch.setattr(
            character_handler_module,
            "import_character_card_with_outcome",
            lambda _db, source_bytes: (
                events.append("character_write")
                or CharacterCardImportOutcome(1, True, portable, None)
            ),
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            monkeypatch.setattr(screen, "_queue_character_tts_refresh", lambda: None)
            monkeypatch.setattr(
                screen,
                "_character_tts_profile_service",
                AsyncMock(return_value=_Service()),
            )
            monkeypatch.setattr(
                screen,
                "_local_character_ref_for_import",
                AsyncMock(return_value=character_ref),
            )

            await screen._import_character_from_path(str(source))
            await pilot.pause()

        assert events == [
            "inspect",
            "observe",
            "character_write",
            "collisions",
            "assignment",
            "commit",
        ]
        assert any(
            "voice profile applied" in message.casefold()
            for message, _severity in notifications
        )

    async def test_portable_collision_cancellation_writes_no_profile_or_assignment(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        tmp_path,
    ):
        profile = _character_tts_profile(1)
        portable = PortableTTSProfile(
            profile.profile_id,
            TTSProfileDraft(
                display_name=profile.display_name,
                provider_id=profile.provider_id,
                model_id=profile.model_id,
                voice_id=profile.voice_id,
                response_format=profile.response_format,
                speed=profile.speed,
                options=profile.options,
            ),
        )
        observation = PortableProfileAvailabilityObservation(
            7,
            3,
            portable,
            "available",
        )
        plan = PortableProfileImportPlan(
            observation,
            ("reuse", "copy"),
            profile,
            PortableTTSProfile(
                UUID("33333333-3333-4333-8333-333333333333"),
                portable.draft,
            ),
        )
        events: list[str] = []
        commits: list[object] = []
        character_ref = CharacterRef(
            source="local",
            authority_id="local-test-authority",
            character_id="1",
        )

        class _Service:
            async def observe_portable_profile(self, _profile):
                return observation

            async def inspect_portable_profile_import(self, _observation):
                return plan

            async def get_assigned_profile(self, _character_ref):
                events.append("assignment_snapshot")
                return LoadedCharacterTTSAssignment(7, None)

            async def commit_portable_profile_import(self, *args, **kwargs):
                commits.append((args, kwargs))

        source = tmp_path / "collision.json"
        source.write_bytes(b"immutable collision card")
        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda _bytes: CharacterCardTTSInspection(portable),
        )
        monkeypatch.setattr(
            character_handler_module,
            "import_character_card_with_outcome",
            lambda _db, _bytes: CharacterCardImportOutcome(1, True, portable, None),
        )
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            monkeypatch.setattr(screen, "_queue_character_tts_refresh", lambda: None)
            monkeypatch.setattr(
                screen,
                "_character_tts_profile_service",
                AsyncMock(return_value=_Service()),
            )
            monkeypatch.setattr(
                screen,
                "_local_character_ref_for_import",
                AsyncMock(return_value=character_ref),
            )
            monkeypatch.setattr(
                screen,
                "_resolve_import_collision_choice",
                AsyncMock(
                    side_effect=lambda _plan: events.append("collision_choice") or None
                ),
            )

            await screen._import_character_from_path(str(source))

        assert events == ["assignment_snapshot", "collision_choice"]
        assert commits == []

    async def test_reused_character_requires_confirmation_before_profile_work(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        tmp_path,
    ):
        profile = _character_tts_profile(1)
        portable = PortableTTSProfile(
            profile.profile_id,
            TTSProfileDraft(
                display_name=profile.display_name,
                provider_id=profile.provider_id,
                model_id=profile.model_id,
                voice_id=profile.voice_id,
                response_format=profile.response_format,
                speed=profile.speed,
                options=profile.options,
            ),
        )
        observation = PortableProfileAvailabilityObservation(
            7, 3, portable, "available"
        )

        class _Service:
            async def observe_portable_profile(self, _profile):
                return observation

            async def inspect_portable_profile_import(self, _observation):
                raise AssertionError(
                    "declined apply must stop before profile collision reads"
                )

            async def get_assigned_profile(self, _character_ref):
                raise AssertionError("declined apply must preserve current assignment")

            async def commit_portable_profile_import(self, *args, **kwargs):
                raise AssertionError("declined apply must not commit")

        source = tmp_path / "reused.json"
        source.write_bytes(b"immutable reused card")
        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda _bytes: CharacterCardTTSInspection(portable),
        )
        monkeypatch.setattr(
            character_handler_module,
            "import_character_card_with_outcome",
            lambda _db, _bytes: CharacterCardImportOutcome(1, False, portable, None),
        )
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            monkeypatch.setattr(screen, "_queue_character_tts_refresh", lambda: None)
            monkeypatch.setattr(
                screen,
                "_character_tts_profile_service",
                AsyncMock(return_value=_Service()),
            )
            confirmation = AsyncMock(return_value=False)
            monkeypatch.setattr(
                screen,
                "_confirm_reused_character_tts_apply",
                confirmation,
            )

            await screen._import_character_from_path(str(source))

        confirmation.assert_awaited_once()

    async def test_unavailable_imported_voice_is_saved_for_repair_not_assigned(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        tmp_path,
    ):
        profile = _character_tts_profile(1)
        portable = _portable_tts_profile(profile)
        observation = PortableProfileAvailabilityObservation(
            7,
            3,
            portable,
            "unavailable",
        )
        plan = PortableProfileImportPlan(
            observation,
            ("create",),
            None,
            portable,
        )
        character_ref = CharacterRef(
            source="local",
            authority_id="local-test-authority",
            character_id="1",
        )
        commit_calls: list[tuple[object, ...]] = []

        class _Service:
            async def observe_portable_profile(self, _profile):
                return observation

            async def inspect_portable_profile_import(self, _observation):
                return plan

            async def get_assigned_profile(self, _character_ref):
                return LoadedCharacterTTSAssignment(7, None)

            async def commit_portable_profile_import(
                self,
                candidate_plan,
                choice,
                candidate_ref,
                *,
                expected_current,
            ):
                commit_calls.append(
                    (candidate_plan, choice, candidate_ref, expected_current)
                )
                return PortableProfileImportResult(
                    created=True,
                    availability="unavailable",
                    loaded=LoadedTTSProfile(7, profile),
                    assignment=None,
                )

        source = tmp_path / "unavailable.json"
        source.write_bytes(b"one immutable character card")
        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda _bytes: CharacterCardTTSInspection(portable),
        )
        monkeypatch.setattr(
            character_handler_module,
            "import_character_card_with_outcome",
            lambda _db, _bytes: CharacterCardImportOutcome(1, True, portable, None),
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            monkeypatch.setattr(screen, "_queue_character_tts_refresh", lambda: None)
            monkeypatch.setattr(
                screen,
                "_character_tts_profile_service",
                AsyncMock(return_value=_Service()),
            )
            monkeypatch.setattr(
                screen,
                "_local_character_ref_for_import",
                AsyncMock(return_value=character_ref),
            )

            await screen._import_character_from_path(str(source))

        assert commit_calls == [(plan, "create", character_ref, None)]
        assert any(
            "saved for repair" in message.casefold()
            and "not assigned" in message.casefold()
            and severity == "information"
            for message, severity in notifications
        )
        # Task-6c (TASK-2450 AC#9): this copy is only ever reached for a
        # genuinely unavailable profile now (an unverified one auto-applies
        # instead) -- it must say so plainly, not the vaguer "not currently
        # available" that used to also (inaccurately) describe "unverified".
        assert any(
            "unavailable" in message.casefold() for message, _severity in notifications
        )

    async def test_unverified_imported_voice_auto_applies_with_honest_copy(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        tmp_path,
    ):
        """Task-6c (TASK-2450 AC#8/#9): a legacy-provider imported profile is
        always observed as 'unverified' (never 'available') -- it must
        auto-apply, and the resulting toast must read as a success, never
        mention 'unavailable', and never launder the state as verified
        either (it simply reports the ordinary 'applied' outcome, matching
        the honesty convention Gap 2 established: the Voice Profiles
        library and Roleplay status line are where 'Unverified' is shown,
        not a one-shot import toast)."""

        profile = _character_tts_profile(1)
        portable = _portable_tts_profile(profile)
        observation = PortableProfileAvailabilityObservation(
            7,
            3,
            portable,
            "unverified",
        )
        plan = PortableProfileImportPlan(
            observation,
            ("create",),
            None,
            portable,
        )
        character_ref = CharacterRef(
            source="local",
            authority_id="local-test-authority",
            character_id="1",
        )
        commit_calls: list[tuple[object, ...]] = []

        class _Service:
            async def observe_portable_profile(self, _profile):
                return observation

            async def inspect_portable_profile_import(self, _observation):
                return plan

            async def get_assigned_profile(self, _character_ref):
                return LoadedCharacterTTSAssignment(7, None)

            async def commit_portable_profile_import(
                self,
                candidate_plan,
                choice,
                candidate_ref,
                *,
                expected_current,
            ):
                commit_calls.append(
                    (candidate_plan, choice, candidate_ref, expected_current)
                )
                return PortableProfileImportResult(
                    created=True,
                    availability="unverified",
                    loaded=LoadedTTSProfile(7, profile),
                    assignment=CharacterTTSAssignment(
                        candidate_ref, profile.profile_id
                    ),
                )

        source = tmp_path / "unverified.json"
        source.write_bytes(b"one immutable character card")
        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda _bytes: CharacterCardTTSInspection(portable),
        )
        monkeypatch.setattr(
            character_handler_module,
            "import_character_card_with_outcome",
            lambda _db, _bytes: CharacterCardImportOutcome(1, True, portable, None),
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            monkeypatch.setattr(screen, "_queue_character_tts_refresh", lambda: None)
            monkeypatch.setattr(
                screen,
                "_character_tts_profile_service",
                AsyncMock(return_value=_Service()),
            )
            monkeypatch.setattr(
                screen,
                "_local_character_ref_for_import",
                AsyncMock(return_value=character_ref),
            )

            await screen._import_character_from_path(str(source))

        assert commit_calls == [(plan, "create", character_ref, None)]
        assert any(
            "applied successfully" in message.casefold() and severity == "information"
            for message, severity in notifications
        )
        assert all(
            "unavailable" not in message.casefold()
            for message, _severity in notifications
        )

    async def test_unavailable_reused_voice_reports_new_character_is_unassigned(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        tmp_path,
    ):
        profile = _character_tts_profile(1)
        portable = _portable_tts_profile(profile)
        observation = PortableProfileAvailabilityObservation(
            7,
            3,
            portable,
            "unavailable",
        )
        plan = PortableProfileImportPlan(
            observation,
            ("reuse", "copy"),
            profile,
            _portable_tts_profile(
                profile,
                profile_id=UUID("33333333-3333-4333-8333-333333333333"),
            ),
        )
        character_ref = CharacterRef(
            source="local",
            authority_id="local-test-authority",
            character_id="1",
        )

        class _Service:
            async def observe_portable_profile(self, _profile):
                return observation

            async def inspect_portable_profile_import(self, _observation):
                return plan

            async def get_assigned_profile(self, _character_ref):
                return LoadedCharacterTTSAssignment(7, None)

            async def commit_portable_profile_import(self, *args, **kwargs):
                del args, kwargs
                return PortableProfileImportResult(
                    created=False,
                    availability="unavailable",
                    loaded=LoadedTTSProfile(7, profile),
                    assignment=None,
                )

        source = tmp_path / "unavailable-reuse.json"
        source.write_bytes(b"one immutable character card")
        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda _bytes: CharacterCardTTSInspection(portable),
        )
        monkeypatch.setattr(
            character_handler_module,
            "import_character_card_with_outcome",
            lambda _db, _bytes: CharacterCardImportOutcome(1, True, portable, None),
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            monkeypatch.setattr(screen, "_queue_character_tts_refresh", lambda: None)
            monkeypatch.setattr(
                screen,
                "_character_tts_profile_service",
                AsyncMock(return_value=_Service()),
            )
            monkeypatch.setattr(
                screen,
                "_local_character_ref_for_import",
                AsyncMock(return_value=character_ref),
            )
            monkeypatch.setattr(
                screen,
                "_resolve_import_collision_choice",
                AsyncMock(return_value="reuse"),
            )

            await screen._import_character_from_path(str(source))

        matching = [
            message.casefold()
            for message, _severity in notifications
            if "voice" in message.casefold()
        ]
        assert any("remains unassigned" in message for message in matching)
        assert all(
            "existing voice assignment was preserved" not in message
            for message in matching
        )
        # Task-6c (TASK-2450 AC#9): same honesty pin as the saved-for-repair
        # case -- only reachable for a genuinely unavailable profile now.
        assert any("unavailable" in message for message in matching)

    async def test_profile_commit_failure_keeps_character_and_hides_sensitive_detail(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        tmp_path,
    ):
        from loguru import logger as loguru_logger

        secret = "credential-private-origin-message-text"
        profile = _character_tts_profile(1)
        portable = _portable_tts_profile(profile)
        observation = PortableProfileAvailabilityObservation(
            7,
            3,
            portable,
            "available",
        )
        plan = PortableProfileImportPlan(
            observation,
            ("create",),
            None,
            portable,
        )
        character_writes: list[bytes] = []

        class _Service:
            async def observe_portable_profile(self, _profile):
                return observation

            async def inspect_portable_profile_import(self, _observation):
                return plan

            async def get_assigned_profile(self, _character_ref):
                return LoadedCharacterTTSAssignment(7, None)

            async def commit_portable_profile_import(self, *args, **kwargs):
                del args, kwargs
                raise RuntimeError(secret)

        private_dir = tmp_path / secret
        private_dir.mkdir()
        source = private_dir / "card.json"
        source.write_bytes(b"immutable card with private roleplay text")
        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda _bytes: CharacterCardTTSInspection(portable),
        )

        def persist_character(_db, source_bytes):
            character_writes.append(source_bytes)
            return CharacterCardImportOutcome(1, True, portable, None)

        monkeypatch.setattr(
            character_handler_module,
            "import_character_card_with_outcome",
            persist_character,
        )
        mock_app_instance.chat_dictionary_scope_service = SimpleNamespace(
            list_character_dictionaries=AsyncMock(return_value={"dictionaries": []})
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        log_messages: list[str] = []
        sink = loguru_logger.add(
            lambda message: log_messages.append(str(message)),
            level="DEBUG",
        )
        try:
            async with app.run_test() as pilot:
                screen = await _mounted(pilot)
                fetch_calls = 0

                def fetch_after_import(_db, character_id):
                    nonlocal fetch_calls
                    fetch_calls += 1
                    if fetch_calls == 1:
                        raise RuntimeError(secret)
                    return next(
                        dict(character)
                        for character in CHARACTERS
                        if str(character["id"]) == str(character_id)
                    )

                monkeypatch.setattr(
                    character_handler_module,
                    "fetch_character_by_id",
                    fetch_after_import,
                )
                monkeypatch.setattr(
                    screen,
                    "_queue_character_tts_refresh",
                    lambda: None,
                )
                monkeypatch.setattr(
                    screen,
                    "_character_tts_profile_service",
                    AsyncMock(return_value=_Service()),
                )
                monkeypatch.setattr(
                    screen,
                    "_local_character_ref_for_import",
                    AsyncMock(
                        return_value=CharacterRef(
                            source="local",
                            authority_id="local-test-authority",
                            character_id="1",
                        )
                    ),
                )

                await screen._import_character_from_path(str(source))
        finally:
            loguru_logger.remove(sink)

        assert character_writes == [source.read_bytes()]
        assert any(
            "character was kept" in message.casefold()
            and "could not be saved or assigned" in message.casefold()
            and severity == "warning"
            for message, severity in notifications
        )
        observable_copy = " ".join(
            [*(message for message, _severity in notifications), *log_messages]
        )
        assert secret not in observable_copy
        assert str(source) not in observable_copy

    async def test_export_json_rejects_hidden_directory_destination(
        self, mock_app_instance, stub_characters, stub_db, monkeypatch, tmp_path
    ):
        """The JSON write path validates the destination like the PNG path."""
        monkeypatch.setattr(
            personas_screen_module,
            "export_character_card_to_json",
            lambda db, character_id, include_image=True: '{"name": "Detective Sam"}',
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            hidden_dir = tmp_path / ".sneaky"
            hidden_dir.mkdir()
            target = hidden_dir / "out.json"
            await screen._export_selected_character(str(target), fmt="json")
            await pilot.pause()
            assert not target.exists()
            assert any(
                "Export failed" in message and severity == "error"
                for message, severity in notifications
            )

    async def test_export_json_rejects_missing_destination_directory(
        self, mock_app_instance, stub_characters, stub_db, monkeypatch, tmp_path
    ):
        """A destination in a nonexistent directory fails readably."""
        monkeypatch.setattr(
            personas_screen_module,
            "export_character_card_to_json",
            lambda db, character_id, include_image=True: '{"name": "Detective Sam"}',
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            target = tmp_path / "missing" / "out.json"
            await screen._export_selected_character(str(target), fmt="json")
            await pilot.pause()
            assert not target.exists()
            assert any(
                "Export failed" in message and severity == "error"
                for message, severity in notifications
            )

    async def test_export_profile_json(
        self, mock_app_instance, stub_characters, stub_scope_service, tmp_path
    ):
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await pilot.click("#personas-mode-personas")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "persona:p-1", via="click"
            )
            await pilot.pause()
            target = tmp_path / "archivist.json"
            await screen._export_selected_character(str(target), fmt="json")
            await pilot.pause()
            assert "Archivist" in target.read_text(encoding="utf-8")
            assert any(
                "Exported to" in message and severity == "information"
                for message, severity in notifications
            )

    # Frame slice B2b: dev's test_import_requires_characters_mode pinned
    # "Import does nothing in Personas"; the one Import picker opens in every
    # kind, pinned by test_roleplay_import_app.py's
    # test_import_is_offered_in_every_kind.


class _FtsStubDB:
    """Captures the MATCH term handed to search_character_cards.

    TASK-19558: `search_character_cards` used to compute a `safe_search_term`
    and bind the RAW one, so a caller-built prefix expression reached MATCH
    only through the plain-text parameter. The plain-text parameter now
    quotes what it is given, and a caller-built expression travels through
    `fts_match_query` -- which is what `calls` records here, so these tests
    still assert on the expression SQLite actually sees.
    """

    def __init__(self):
        self.calls: list[tuple[str, int]] = []
        self.plain_terms: list[str] = []

    def search_character_cards(self, search_term, limit=10, fts_match_query=None):
        self.plain_terms.append(search_term)
        self.calls.append((fts_match_query, limit))
        return [{"id": 1, "name": "Match"}]


_CURSOR_OMITTED = object()


def _conversation_record(index: int, *, title: str | None = None) -> dict[str, Any]:
    """Return the complete conversation shape the mounted inspector consumes."""
    return {
        "id": f"conv-{index}",
        "title": title or f"Case {index}",
        "last_modified": (
            datetime(2026, 8, 27, 12, tzinfo=UTC) - timedelta(minutes=index)
        ).isoformat(),
    }


class _ConversationPageDB:
    """Cursor-aware character DB double at the screen's production seam."""

    def __init__(self, *pages: object) -> None:
        self.pages = list(pages) or [[]]
        self.calls: list[tuple[int, int, int, dict[str, object]]] = []

    def replace_pages(self, *pages: object) -> None:
        """Replace queued responses; the last response repeats if read again."""
        self.pages = list(pages) or [[]]

    def get_character_card_by_id(self, character_id: int) -> dict[str, Any] | None:
        """Support the mounted inspector's sibling portrait read."""
        return next(
            (deepcopy(row) for row in CHARACTERS if row["id"] == character_id),
            None,
        )

    def get_conversations_for_character(
        self,
        character_id: int,
        limit: int = 50,
        offset: int = 0,
        *,
        before_last_modified: object = _CURSOR_OMITTED,
        before_id: object = _CURSOR_OMITTED,
    ) -> list[dict[str, Any]]:
        cursor: dict[str, object] = {}
        if before_last_modified is not _CURSOR_OMITTED:
            cursor["before_last_modified"] = before_last_modified
        if before_id is not _CURSOR_OMITTED:
            cursor["before_id"] = before_id
        self.calls.append((character_id, limit, offset, cursor))
        response = self.pages.pop(0) if len(self.pages) > 1 else self.pages[0]
        if isinstance(response, BaseException):
            raise response
        if callable(response):
            response = response(
                character_id,
                limit,
                offset,
                **cursor,
            )
        return deepcopy(response)


def _install_conversation_db(
    monkeypatch: pytest.MonkeyPatch, *pages: object
) -> _ConversationPageDB:
    db = _ConversationPageDB(*pages)
    monkeypatch.setattr(PersonasScreen, "_character_db", lambda self: db)
    return db


class TestFtsTermSafety:
    """Unit tests for the MATCH expression built by search_characters_fts."""

    @pytest.fixture
    def stub_db(self, monkeypatch):
        return _FtsStubDB()

    async def test_normal_term_becomes_quoted_prefix_query(self, stub_db):
        results = character_handler_module.search_characters_fts(stub_db, "sam")
        assert [term for term, _ in stub_db.calls] == ['"sam"*']
        assert results and results[0]["name"] == "Match"
        # The raw term is still passed positionally, but when
        # `fts_match_query` is supplied `search_term` is UNUSED by
        # `search_character_cards` -- not even in its error message, which
        # reports the expression that was actually run. Recorded here only so
        # a future change that starts using it is visible.
        assert stub_db.plain_terms == ["sam"]

    async def test_apostrophe_term_is_safe(self, stub_db):
        character_handler_module.search_characters_fts(stub_db, "O'Brien")
        assert [term for term, _ in stub_db.calls] == ['"O\'Brien"*']

    async def test_embedded_double_quote_is_escaped(self, stub_db):
        character_handler_module.search_characters_fts(stub_db, 'sam"')
        assert [term for term, _ in stub_db.calls] == ['"sam"""*']

    async def test_fts_operator_characters_are_quoted(self, stub_db):
        character_handler_module.search_characters_fts(stub_db, "(")
        assert [term for term, _ in stub_db.calls] == ['"("*']
        character_handler_module.search_characters_fts(stub_db, "sam-")
        assert [term for term, _ in stub_db.calls][-1] == '"sam-"*'

    async def test_empty_term_returns_empty_without_db_call(self, stub_db):
        assert character_handler_module.search_characters_fts(stub_db, "") == []
        assert character_handler_module.search_characters_fts(stub_db, "   ") == []
        assert stub_db.calls == []


class _NavCaptureApp(PersonasTestApp):
    """Test app that records NavigateToScreen routes bubbled from the screen."""

    def __init__(self, mock_app_instance):
        super().__init__(mock_app_instance)
        self.nav_routes: list[str] = []
        self.nav_contexts: list[dict[str, object]] = []

    def on_navigate_to_screen(self, message) -> None:
        self.nav_routes.append(message.screen_name)
        self.nav_contexts.append(dict(getattr(message, "screen_context", {}) or {}))


class _StyledNavCaptureApp(_NavCaptureApp):
    """Navigation-capture harness using the production consolidated CSS."""

    CSS_PATH = StyledPersonasTestApp.CSS_PATH


class _RoleplayActivationApp(_StyledNavCaptureApp):
    """Mounted caller harness implementing the production app-owned seam."""

    def __init__(self, mock_app_instance):
        super().__init__(mock_app_instance)
        self.activation_started = asyncio.Event()
        self.activation_release = asyncio.Event()
        self.activation_requests: list[CharacterConversationActivationRequest] = []

    async def activate_character_conversation_from_roleplay(
        self, request, cancellation, phase_changed
    ):
        self.activation_requests.append(request)
        self.activation_started.set()
        await self.activation_release.wait()
        if cancellation.is_set():
            return ConsoleConversationActivationResult(
                ConsoleActivationResultKind.CANCELLED_PRECOMMIT,
                request.target,
                False,
            )
        phase_changed("finishing")
        return ConsoleConversationActivationResult(
            ConsoleActivationResultKind.FAILED, request.target, True
        )


class _RaisingRoleplayActivationApp(_StyledNavCaptureApp):
    """Production-seam harness that raises after source ownership is claimed."""

    async def activate_character_conversation_from_roleplay(
        self, request, cancellation, phase_changed
    ):
        phase_changed("finishing")
        raise RuntimeError("activation failed")


class _CharacterActivationColdHost:
    """Cold-route cache adapter for reduced app orchestration harnesses."""

    def _current_runtime_identity(self):
        return None

    def _reusable_navigation_screen(self, _route, _identity):
        return None

    def _retain_reusable_navigation_screen(self, route, identity, screen):
        TldwCli._retain_reusable_navigation_screen(self, route, identity, screen)


async def test_app_preflight_keeps_roleplay_current_until_caller_cancels() -> None:
    """The production app orchestration does not mount Console before commit."""

    started = asyncio.Event()
    release = asyncio.Event()

    class _Workspace:
        async def preflight_character_conversation_activation(self, _request):
            started.set()
            await release.wait()

        async def activate_character_conversation(self, _request, cancellation):
            raise AssertionError("cancelled preflight must not reach hydration")

    candidate = SimpleNamespace(_workspace=_Workspace())

    class _AppHost(_CharacterActivationColdHost):
        def __init__(self):
            self.pushes = 0
            self.console_runtime = SimpleNamespace(
                character_conversation_activation_lock=asyncio.Lock()
            )

        def _resolve_screen_navigation_target(self, _target):
            return None, None, object

        def _create_navigation_screen(self, _target, _screen_class):
            return candidate

        async def push_screen(self, _screen):
            self.pushes += 1

    host = _AppHost()
    request = CharacterConversationActivationRequest(
        LocalCharacterConversationTarget(
            ResolvedLocalCharacterKey("authority-A", 1), "conversation-X"
        ),
        "authority-A",
        1,
    )
    cancellation = asyncio.Event()
    phases: list[str] = []
    task = asyncio.create_task(
        TldwCli.activate_character_conversation_from_roleplay(
            host, request, cancellation, phases.append
        )
    )
    await started.wait()
    assert host.pushes == 0
    cancellation.set()

    result = await task
    release.set()
    assert result.kind is ConsoleActivationResultKind.CANCELLED_PRECOMMIT
    assert host.pushes == 0
    assert phases == []


async def test_app_escape_cancels_while_global_activation_lane_is_held() -> None:
    """Waiting for the app-wide lane remains caller-visible and cancellable."""

    lane = asyncio.Lock()
    await lane.acquire()

    class _Workspace:
        async def preflight_character_conversation_activation(self, _request):
            return None

    candidate = SimpleNamespace(_workspace=_Workspace())

    class _Runtime:
        character_conversation_activation_lock = lane

    class _Host(_CharacterActivationColdHost):
        console_runtime = _Runtime()
        pushes = 0

        def _resolve_screen_navigation_target(self, _target):
            return None, None, object

        def _create_navigation_screen(self, _target, _screen_class):
            return candidate

        async def push_screen(self, _screen):
            self.pushes += 1

    host = _Host()
    request = CharacterConversationActivationRequest(
        LocalCharacterConversationTarget(
            ResolvedLocalCharacterKey("authority-A", 1), "conversation-X"
        ),
        "authority-A",
        1,
    )
    cancellation = asyncio.Event()
    task = asyncio.create_task(
        TldwCli.activate_character_conversation_from_roleplay(
            host, request, cancellation, lambda _phase: None
        )
    )
    await asyncio.sleep(0)
    cancellation.set()
    result = await task
    lane.release()

    assert result.kind is ConsoleActivationResultKind.CANCELLED_PRECOMMIT
    assert host.pushes == 0


async def test_app_owner_cancellation_while_waiting_for_lane_leaves_it_reusable() -> (
    None
):
    """Cancelling the activation task cannot orphan a later lock acquisition."""

    lane = asyncio.Lock()
    await lane.acquire()

    class _Workspace:
        async def preflight_character_conversation_activation(self, _request):
            return ConsoleActivationResultKind.FAILED

    candidate = SimpleNamespace(_workspace=_Workspace())

    class _Host(_CharacterActivationColdHost):
        def __init__(self):
            self.console_runtime = SimpleNamespace(
                character_conversation_activation_lock=lane
            )

        def _resolve_screen_navigation_target(self, _target):
            return None, None, object

        def _create_navigation_screen(self, _target, _screen_class):
            return candidate

    host = _Host()
    request = CharacterConversationActivationRequest(
        LocalCharacterConversationTarget(
            ResolvedLocalCharacterKey("authority-A", 1), "conversation-X"
        ),
        "authority-A",
        1,
    )
    abandoned = asyncio.create_task(
        TldwCli.activate_character_conversation_from_roleplay(
            host, request, asyncio.Event(), lambda _phase: None
        )
    )
    await asyncio.sleep(0)
    abandoned.cancel()
    with pytest.raises(asyncio.CancelledError):
        await abandoned

    lane.release()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not lane.locked()

    result = await asyncio.wait_for(
        TldwCli.activate_character_conversation_from_roleplay(
            host, request, asyncio.Event(), lambda _phase: None
        ),
        timeout=1,
    )
    assert result.kind is ConsoleActivationResultKind.FAILED
    assert result.commit_started is False
    assert not lane.locked()


@pytest.mark.parametrize("failure_site", ("constructor", "preflight"))
async def test_app_precommit_exceptions_never_claim_commit_started(
    failure_site: str,
) -> None:
    """Constructor and preflight failures remain on the reversible side."""

    class _Workspace:
        async def preflight_character_conversation_activation(self, _request):
            raise RuntimeError("preflight failed")

    class _Host(_CharacterActivationColdHost):
        def __init__(self):
            self.console_runtime = SimpleNamespace(
                character_conversation_activation_lock=asyncio.Lock()
            )

        def _resolve_screen_navigation_target(self, _target):
            return None, None, object

        def _create_navigation_screen(self, _target, _screen_class):
            if failure_site == "constructor":
                raise RuntimeError("constructor failed")
            return SimpleNamespace(_workspace=_Workspace())

    request = CharacterConversationActivationRequest(
        LocalCharacterConversationTarget(
            ResolvedLocalCharacterKey("authority-A", 1), "conversation-X"
        ),
        "authority-A",
        1,
    )

    result = await TldwCli.activate_character_conversation_from_roleplay(
        _Host(), request, asyncio.Event(), lambda _phase: None
    )

    assert result.kind is ConsoleActivationResultKind.FAILED
    assert result.commit_started is False


async def test_app_transfers_proved_console_into_the_only_content_screen_slot() -> None:
    """Successful Resume unmounts Roleplay and retains the proved Console."""

    roleplay_unmounted = asyncio.Event()

    class _RoleplayScreen(Screen):
        def on_unmount(self) -> None:
            roleplay_unmounted.set()

    class _Workspace:
        async def preflight_character_conversation_activation(self, _request):
            return None

        async def activate_character_conversation_after_commit(
            self, request, *, finalize_visible
        ):
            await finalize_visible()
            return ConsoleConversationActivationResult(
                ConsoleActivationResultKind.OPENED, request.target, True
            )

    class _ConsoleScreen(Screen):
        def __init__(self):
            super().__init__()
            self._workspace = _Workspace()

    class _App(_CharacterActivationColdHost, App):
        def __init__(self):
            super().__init__()
            self.console_runtime = SimpleNamespace(
                character_conversation_activation_lock=asyncio.Lock()
            )
            self.roleplay = _RoleplayScreen()
            self.candidate = _ConsoleScreen()
            self.created = 0
            self.current_tab = "personas"

        def on_mount(self) -> None:
            self.push_screen(self.roleplay)

        def _resolve_screen_navigation_target(self, _target):
            return None, None, _ConsoleScreen

        def _create_navigation_screen(self, _target, _screen_class):
            self.created += 1
            return self.candidate

        async def _remove_promoted_screen_caller(self, caller):
            self.candidate_callbacks_before_transfer = tuple(
                self.candidate._result_callbacks
            )
            await TldwCli._remove_promoted_screen_caller(self, caller)

    app = _App()
    request = CharacterConversationActivationRequest(
        LocalCharacterConversationTarget(
            ResolvedLocalCharacterKey("authority-A", 1), "conversation-X"
        ),
        "authority-A",
        1,
    )

    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.screen is app.roleplay
        roleplay_callbacks = tuple(app.roleplay._result_callbacks)

        result = await TldwCli.activate_character_conversation_from_roleplay(
            app, request, asyncio.Event(), lambda _phase: None
        )
        await pilot.pause()

        assert result.kind is ConsoleActivationResultKind.OPENED
        assert app.created == 1
        assert app.screen is app.candidate
        assert app.is_screen_installed(app.candidate)
        assert app._reusable_screen_instances[TAB_CHAT][1] is app.candidate
        assert list(app.screen_stack)[1:] == [app.candidate]
        assert app.roleplay not in app.screen_stack
        assert roleplay_unmounted.is_set()
        # Textual's is_mounted means "has mounted at least once" and is not
        # reset on removal.  DOM detachment plus the Unmount event prove the
        # outgoing Roleplay screen actually left the content slot.
        assert app.roleplay.parent is None
        assert not app.roleplay.is_running
        assert len(roleplay_callbacks) == 1
        assert tuple(app.roleplay._result_callbacks) == roleplay_callbacks[:-1]
        assert len(app.candidate_callbacks_before_transfer) == 1
        assert (
            tuple(app.candidate._result_callbacks)
            == app.candidate_callbacks_before_transfer
        )
        assert (
            app.candidate._result_callbacks[0]
            is app.candidate_callbacks_before_transfer[0]
        )


async def test_app_promotion_fault_restores_exact_roleplay_runtime_and_lane() -> None:
    """A fault after caller removal cannot strand either live screen off-stack."""

    fault_reached = asyncio.Event()
    store = ConsoleChatStore()
    prior = store.create_session(title="Prior")
    controller = ConsoleWorkspaceController.__new__(ConsoleWorkspaceController)
    controller._chat_store_accessor = lambda: store

    async def preflight(_request):
        return None

    async def open_target(_request):
        owned = store.restore_persisted_session(
            title="Target",
            workspace_id=None,
            persisted_conversation_id="conversation-X",
            all_nodes=[],
        )
        return ConsoleActivationCommit(True, owned)

    async def revalidate(_request):
        return None

    async def restore(prior_session_id):
        store.switch_session(prior_session_id)

    controller.preflight_character_conversation_activation = preflight
    controller._open_character_conversation_activation = open_target
    controller._revalidate_character_conversation_target = revalidate
    controller._restore_character_conversation_prior_session = restore
    controller._character_conversation_target_visible = lambda _request: True

    class _RoleplayScreen(Screen):
        pass

    class _ConsoleScreen(Screen):
        def __init__(self):
            super().__init__()
            self._workspace = controller

    class _App(_CharacterActivationColdHost, App):
        def __init__(self):
            super().__init__()
            self.console_runtime = SimpleNamespace(
                character_conversation_activation_lock=asyncio.Lock()
            )
            self.roleplay = _RoleplayScreen()
            self.candidate = _ConsoleScreen()
            self.current_tab = "personas"

        def on_mount(self) -> None:
            self.push_screen(self.roleplay)

        def _resolve_screen_navigation_target(self, _target):
            return None, None, _ConsoleScreen

        def _create_navigation_screen(self, _target, _screen_class):
            return self.candidate

        async def _remove_promoted_screen_caller(self, caller):
            assert caller is self.roleplay
            assert self.screen is self.candidate
            assert self.roleplay not in self.screen_stack
            assert self.candidate in self.screen_stack
            await TldwCli._remove_promoted_screen_caller(self, caller)
            assert not caller.is_running and caller.parent is None
            fault_reached.set()
            raise RuntimeError("fault after Roleplay unmount")

    app = _App()
    request = CharacterConversationActivationRequest(
        LocalCharacterConversationTarget(
            ResolvedLocalCharacterKey("authority-A", 1), "conversation-X"
        ),
        "authority-A",
        1,
    )

    async with app.run_test() as pilot:
        await pilot.pause()
        roleplay_callbacks = tuple(app.roleplay._result_callbacks)
        result = await TldwCli.activate_character_conversation_from_roleplay(
            app, request, asyncio.Event(), lambda _phase: None
        )
        await pilot.pause()

        assert fault_reached.is_set()
        assert result.kind is ConsoleActivationResultKind.FAILED
        assert not app.is_screen_installed(app.candidate)
        assert TAB_CHAT not in getattr(app, "_reusable_screen_instances", {})
        assert app.screen is app.roleplay
        assert list(app.screen_stack)[1:] == [app.roleplay]
        assert app.roleplay.is_running and app.roleplay.parent is app
        assert tuple(app.roleplay._result_callbacks) == roleplay_callbacks
        assert app.candidate not in app.screen_stack
        assert not app.candidate.is_running and app.candidate.parent is None
        assert app.candidate._result_callbacks == []
        assert store.active_session_id == prior.id
        assert all(
            session.persisted_conversation_id != "conversation-X"
            for session in store.sessions()
        )
        lane = app.console_runtime.character_conversation_activation_lock
        assert not lane.locked()
        await asyncio.wait_for(lane.acquire(), timeout=1)
        lane.release()


async def test_named_post_commit_cancellation_restores_exact_screen_and_runtime() -> (
    None
):
    """Cancelling app-owned commit work settles exact UI and store rollback."""

    roleplay_unmounted = asyncio.Event()
    removal_suspended = asyncio.Event()
    store = ConsoleChatStore()
    prior = store.create_session(title="Prior")
    unrelated = store.create_session(title="Unrelated")
    store.switch_session(prior.id)
    controller = ConsoleWorkspaceController.__new__(ConsoleWorkspaceController)
    controller._chat_store_accessor = lambda: store

    async def preflight(_request):
        return None

    async def open_target(_request):
        owned = store.restore_persisted_session(
            title="Target",
            workspace_id=None,
            persisted_conversation_id="conversation-X",
            all_nodes=[],
        )
        return ConsoleActivationCommit(True, owned)

    async def revalidate(_request):
        return None

    async def restore(prior_session_id):
        store.switch_session(prior_session_id)

    controller.preflight_character_conversation_activation = preflight
    controller._open_character_conversation_activation = open_target
    controller._revalidate_character_conversation_target = revalidate
    controller._restore_character_conversation_prior_session = restore
    controller._character_conversation_target_visible = lambda _request: True

    class _RoleplayScreen(Screen):
        def on_unmount(self) -> None:
            roleplay_unmounted.set()

    class _ConsoleScreen(Screen):
        def __init__(self):
            super().__init__()
            self._workspace = controller

    class _App(_CharacterActivationColdHost, App):
        def __init__(self):
            super().__init__()
            self.console_runtime = SimpleNamespace(
                character_conversation_activation_lock=asyncio.Lock()
            )
            self.roleplay = _RoleplayScreen()
            self.candidate = _ConsoleScreen()
            self.current_tab = "personas"

        def on_mount(self) -> None:
            self.push_screen(self.roleplay)

        def _resolve_screen_navigation_target(self, _target):
            return None, None, _ConsoleScreen

        def _create_navigation_screen(self, _target, _screen_class):
            return self.candidate

        async def _remove_promoted_screen_caller(self, caller):
            await TldwCli._remove_promoted_screen_caller(self, caller)
            assert roleplay_unmounted.is_set()
            assert not caller.is_running and caller.parent is None
            removal_suspended.set()
            await asyncio.Future()

    app = _App()
    request = CharacterConversationActivationRequest(
        LocalCharacterConversationTarget(
            ResolvedLocalCharacterKey("authority-A", 1), "conversation-X"
        ),
        "authority-A",
        1,
    )

    async with app.run_test() as pilot:
        await pilot.pause()
        original_stack = tuple(app.screen_stack)
        roleplay_callbacks = tuple(app.roleplay._result_callbacks)
        activation = asyncio.create_task(
            TldwCli.activate_character_conversation_from_roleplay(
                app, request, asyncio.Event(), lambda _phase: None
            )
        )
        await removal_suspended.wait()
        post_commit = next(
            task
            for task in asyncio.all_tasks()
            if task.get_name() == "character_conversation_post_commit"
        )
        post_commit.cancel()
        with pytest.raises(asyncio.CancelledError):
            await activation
        await pilot.pause()

        assert post_commit.cancelled()
        assert activation.cancelled()
        assert tuple(app.screen_stack) == original_stack
        assert app.screen is app.roleplay
        assert app.roleplay.is_running and app.roleplay.parent is app
        assert tuple(app.roleplay._result_callbacks) == roleplay_callbacks
        assert app.candidate not in app.screen_stack
        assert not app.candidate.is_running and app.candidate.parent is None
        assert app.candidate._result_callbacks == []
        assert store.active_session_id == prior.id
        assert {session.id for session in store.sessions()} == {
            prior.id,
            unrelated.id,
        }
        lane = app.console_runtime.character_conversation_activation_lock
        assert not lane.locked()
        await asyncio.wait_for(lane.acquire(), timeout=1)
        lane.release()


async def test_app_partial_console_mount_failure_restores_roleplay() -> None:
    """A push that partially changes current screen remains inside rollback."""

    class _Workspace:
        async def preflight_character_conversation_activation(self, _request):
            return None

    roleplay = object()
    candidate = SimpleNamespace(_workspace=_Workspace())

    class _Runtime:
        character_conversation_activation_lock = asyncio.Lock()

    class _Host(_CharacterActivationColdHost):
        console_runtime = _Runtime()

        def __init__(self):
            self.screen = roleplay
            self.popped = 0

        def _resolve_screen_navigation_target(self, _target):
            return None, None, object

        def _create_navigation_screen(self, _target, _screen_class):
            return candidate

        async def push_screen(self, screen):
            self.screen = screen
            raise RuntimeError("mount failed")

        async def pop_screen(self):
            self.popped += 1
            self.screen = roleplay

    host = _Host()
    request = CharacterConversationActivationRequest(
        LocalCharacterConversationTarget(
            ResolvedLocalCharacterKey("authority-A", 1), "conversation-X"
        ),
        "authority-A",
        1,
    )

    result = await TldwCli.activate_character_conversation_from_roleplay(
        host, request, asyncio.Event(), lambda _phase: None
    )

    assert result.kind is ConsoleActivationResultKind.FAILED
    assert result.commit_started is True
    assert host.screen is roleplay
    assert host.popped == 1
    assert not host.console_runtime.character_conversation_activation_lock.locked()


@pytest.mark.parametrize("held_stage", ("mount", "hydrate", "revalidate", "rollback"))
async def test_app_owner_cancellation_after_commit_waits_for_atomic_settlement(
    held_stage: str,
) -> None:
    """Caller-task cancellation cannot strand any committed activation stage."""

    stage_started = asyncio.Event()
    stage_release = asyncio.Event()
    roleplay = object()
    store = ConsoleChatStore()
    prior = store.create_session(title="Prior")
    controller = ConsoleWorkspaceController.__new__(ConsoleWorkspaceController)
    controller._chat_store_accessor = lambda: store

    async def hold_stage(name: str) -> None:
        if held_stage == name:
            stage_started.set()
            await stage_release.wait()

    async def open_target(_request):
        owned = store.restore_persisted_session(
            title="Target",
            workspace_id=None,
            persisted_conversation_id="conversation-X",
            all_nodes=[],
        )
        await hold_stage("hydrate")
        return ConsoleActivationCommit(True, owned)

    revalidation_calls = 0

    async def revalidate(_request):
        nonlocal revalidation_calls
        revalidation_calls += 1
        if revalidation_calls == 1:
            return None
        await hold_stage("revalidate")
        return ConsoleActivationResultKind.FAILED

    async def rollback(owned):
        await hold_stage("rollback")
        await ConsoleWorkspaceController._rollback_character_conversation_activation(
            controller, owned
        )

    async def restore(prior_session_id):
        store.switch_session(prior_session_id)

    controller._open_character_conversation_activation = open_target
    controller._revalidate_character_conversation_target = revalidate
    controller._rollback_character_conversation_activation = rollback
    controller._restore_character_conversation_prior_session = restore
    candidate = SimpleNamespace(_workspace=controller)

    class _Host(_CharacterActivationColdHost):
        def __init__(self):
            self.console_runtime = SimpleNamespace(
                character_conversation_activation_lock=asyncio.Lock()
            )
            self.stack = [roleplay]

        @property
        def screen(self):
            return self.stack[-1]

        def _resolve_screen_navigation_target(self, _target):
            return None, None, object

        def _create_navigation_screen(self, _target, _screen_class):
            return candidate

        async def push_screen(self, screen):
            self.stack.append(screen)
            await hold_stage("mount")

        async def pop_screen(self):
            assert self.stack[-1] is candidate
            self.stack.pop()

    host = _Host()
    request = CharacterConversationActivationRequest(
        LocalCharacterConversationTarget(
            ResolvedLocalCharacterKey("authority-A", 1), "conversation-X"
        ),
        "authority-A",
        1,
    )
    activation = asyncio.create_task(
        TldwCli.activate_character_conversation_from_roleplay(
            host, request, asyncio.Event(), lambda _phase: None
        )
    )
    await stage_started.wait()

    activation.cancel()
    await asyncio.sleep(0)
    assert not activation.done()
    stage_release.set()
    with pytest.raises(asyncio.CancelledError):
        await activation

    assert host.stack == [roleplay]
    assert store.active_session_id == prior.id
    assert all(
        session.persisted_conversation_id != "conversation-X"
        for session in store.sessions()
    )
    assert not host.console_runtime.character_conversation_activation_lock.locked()


async def test_app_serializes_two_targets_before_touching_screen_stack() -> None:
    """A second target cannot push while the first owns the app transaction."""

    release_first = asyncio.Event()
    first_started = asyncio.Event()

    class _Workspace:
        def __init__(self, conversation_id):
            self.conversation_id = conversation_id

        async def preflight_character_conversation_activation(self, _request):
            return None

        async def activate_character_conversation_after_commit(
            self, request, *, finalize_visible
        ):
            if self.conversation_id == "conversation-X":
                first_started.set()
                await release_first.wait()
            return ConsoleConversationActivationResult(
                ConsoleActivationResultKind.FAILED, request.target, True
            )

    class _Runtime:
        character_conversation_activation_lock = asyncio.Lock()

    class _Host(_CharacterActivationColdHost):
        console_runtime = _Runtime()

        def __init__(self):
            self.pending_ids = ["conversation-X", "conversation-Y"]
            self.roleplay = object()
            self.screen = self.roleplay
            self.stack: list[object] = []
            self.max_depth = 0

        def _resolve_screen_navigation_target(self, _target):
            return None, None, object

        def _create_navigation_screen(self, _target, _screen_class):
            return SimpleNamespace(_workspace=_Workspace(self.pending_ids.pop(0)))

        async def push_screen(self, screen):
            self.stack.append(screen)
            self.screen = screen
            self.max_depth = max(self.max_depth, len(self.stack))

        async def pop_screen(self):
            self.stack.pop()
            self.screen = self.stack[-1] if self.stack else self.roleplay

    host = _Host()
    first_request = CharacterConversationActivationRequest(
        LocalCharacterConversationTarget(
            ResolvedLocalCharacterKey("authority-A", 1), "conversation-X"
        ),
        "authority-A",
        1,
    )
    second_request = CharacterConversationActivationRequest(
        LocalCharacterConversationTarget(
            ResolvedLocalCharacterKey("authority-A", 1), "conversation-Y"
        ),
        "authority-A",
        1,
    )
    first = asyncio.create_task(
        TldwCli.activate_character_conversation_from_roleplay(
            host, first_request, asyncio.Event(), lambda _phase: None
        )
    )
    await first_started.wait()
    second = asyncio.create_task(
        TldwCli.activate_character_conversation_from_roleplay(
            host, second_request, asyncio.Event(), lambda _phase: None
        )
    )
    await asyncio.sleep(0)
    assert len(host.stack) == 1
    release_first.set()
    await asyncio.gather(first, second)
    assert host.max_depth == 1


async def test_aggregate_navigation_reads_real_mounted_attachment_owner(
    mock_app_instance, stub_characters
) -> None:
    """The aggregate snapshot uses the mounted editor's staged avatar owner."""

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test(size=(120, 50)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await screen._ensure_center_view("character-editor")
        editor = screen.query_one(PersonasCharacterEditorWidget)
        editor.load_character({"id": 1, "name": "Ada", "image": b"old"})
        assert not editor.has_unsaved_attachment()
        editor.set_avatar_image(b"new")

        snapshot = screen._aggregate_roleplay_draft_snapshot()

        assert snapshot.attachments_dirty
        assert "attachments" in snapshot.dirty_domains
        editor.discard_unsaved_attachment()
        assert not screen._aggregate_roleplay_draft_snapshot().attachments_dirty


async def test_mounted_partial_save_names_failed_domains_and_offers_retry_stay(
    mock_app_instance, stub_characters, monkeypatch
) -> None:
    """A failed real editor/attachment save keeps navigation recoverable."""

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test(size=(120, 50)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await screen._ensure_center_view("character-editor")
        editor = screen.query_one(PersonasCharacterEditorWidget)
        editor.load_character({"id": 1, "name": "Ada", "image": b"old"})
        editor.set_avatar_image(b"new")
        screen.state.has_unsaved_changes = True
        monkeypatch.setattr(screen, "action_personas_save", lambda: None)

        decision = screen.run_worker(
            screen.confirm_navigation(), group="test-roleplay-draft-recovery"
        )
        await pilot.pause()
        assert app.screen.query_one("#roleplay-draft-navigation-dialog")
        await pilot.click("#roleplay-draft-save-continue")
        await pilot.pause()
        failed = app.screen.query_one("#roleplay-draft-recovery-domains", Static)
        copy = str(failed.renderable)
        assert "character form" in copy and "attachments" in copy
        assert app.screen.query_one("#roleplay-draft-retry", Button)
        await pilot.click("#roleplay-draft-recovery-stay")
        assert await decision.wait() is False
        assert editor.has_unsaved_attachment()


@pytest.mark.parametrize(
    ("selector", "expected"),
    (("#roleplay-draft-discard-continue", True), ("#roleplay-draft-stay", False)),
)
async def test_mounted_aggregate_discard_and_stay(
    mock_app_instance, stub_characters, selector, expected
) -> None:
    """Mounted draft owners honor both non-save decisions."""

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test(size=(120, 50)) as pilot:
        screen = await _mounted(pilot)
        await app.workers.wait_for_complete()
        await screen._ensure_center_view("character-editor")
        editor = screen.query_one(PersonasCharacterEditorWidget)
        editor.load_character({"id": 1, "name": "Ada", "image": b"old"})
        editor.set_avatar_image(b"new")
        editor.query_one("#personas-char-editor-name", Input).value = "Discarded name"
        editor.query_one(
            "#personas-char-editor-description", TextArea
        ).text = "Discarded description"
        screen.state.has_unsaved_changes = True

        decision = screen.run_worker(
            screen.confirm_navigation(), group="test-roleplay-draft-choice"
        )
        await pilot.pause()
        await pilot.click(selector)

        assert await decision.wait() is expected
        assert editor.has_unsaved_attachment() is (not expected)
        await pilot.pause()
        # Reusing the same screen/editor must not resurrect a discarded form,
        # including when a later Save reads its values.
        assert screen.query_one(PersonasCharacterEditorWidget) is editor
        assert editor.get_character_data()["name"] == (
            "Ada" if expected else "Discarded name"
        )
        assert editor.get_character_data()["description"] == (
            "" if expected else "Discarded description"
        )
        assert screen.state.has_unsaved_changes is (not expected)


@pytest.mark.parametrize("kind", ("character", "persona"))
@pytest.mark.parametrize("saved", (False, True))
async def test_discard_restores_form_baseline_across_cached_screen_return(
    mock_app_instance, stub_characters, kind, saved
):
    from tldw_chatbook.Widgets.Persona_Widgets.persona_profile_editor_widget import (
        PersonaProfileEditorWidget,
    )

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test(size=(120, 50)) as pilot:
        screen = await _mounted(pilot)
        await app.workers.wait_for_complete()
        await screen._ensure_center_view(f"{kind}-editor")
        record = (
            {"id": 1, "name": "Saved name", "description": "Saved description"}
            if saved
            else {}
        )
        if kind == "character":
            editor = screen.query_one(PersonasCharacterEditorWidget)
            editor.load_character(record)
            prefix = "personas-char-editor"
            values = editor.get_character_data
        else:
            screen.state.active_mode = "personas"
            editor = screen.query_one(PersonaProfileEditorWidget)
            editor.load_persona(record)
            prefix = "personas-editor"
            values = editor.collect
        before = values()
        editor.query_one(f"#{prefix}-name", Input).value = "Unwanted name"
        editor.query_one(
            f"#{prefix}-description", TextArea
        ).text = "Unwanted description"
        await pilot.pause()
        screen.state.has_unsaved_changes = True
        decision = screen.run_worker(screen.confirm_navigation())
        await pilot.pause()
        await pilot.click("#roleplay-draft-discard-continue")
        assert await decision.wait() is True
        await app.push_screen(Screen())
        await app.pop_screen()
        await pilot.pause()
        assert app.screen is screen
        assert editor.is_mounted
        assert values() == before, "a later Save must never serialize discarded fields"
        assert not screen.state.has_unsaved_changes


async def test_mounted_aggregate_waits_exact_inflight_character_save(
    mock_app_instance, stub_characters, monkeypatch
) -> None:
    """An incumbent real save settles without Resume waiting on itself."""

    from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
        EditCharacterRequested,
    )

    started = threading.Event()
    release = threading.Event()

    def delayed_update(_db, _character_id, _data):
        started.set()
        assert release.wait(5)
        return True

    monkeypatch.setattr(character_handler_module, "update_character", delayed_update)
    app = PersonasTestApp(mock_app_instance)
    async with app.run_test(size=(120, 50)) as pilot:
        screen = await _mounted(pilot)
        await app.workers.wait_for_complete()
        screen.post_message(EditCharacterRequested("1"))
        await pilot.pause()
        screen.state.has_unsaved_changes = True
        screen.action_personas_save()
        assert await asyncio.to_thread(started.wait, 5)

        decision = screen.run_worker(
            screen.confirm_navigation(), group="test-roleplay-inflight-navigation"
        )
        await pilot.pause()
        assert not decision.is_finished
        release.set()

        assert await asyncio.wait_for(decision.wait(), 5) is True
        assert screen.state.has_unsaved_changes is False


async def test_mounted_aggregate_save_and_continue_uses_real_owner_worker(
    mock_app_instance, stub_characters, monkeypatch
) -> None:
    """Save and continue dispatches and awaits the mounted editor's worker."""

    from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
        EditCharacterRequested,
    )

    persisted: list[str] = []
    monkeypatch.setattr(
        character_handler_module,
        "update_character",
        lambda _db, character_id, _data: persisted.append(str(character_id)) or True,
    )
    app = PersonasTestApp(mock_app_instance)
    async with app.run_test(size=(120, 50)) as pilot:
        screen = await _mounted(pilot)
        await app.workers.wait_for_complete()
        screen.post_message(EditCharacterRequested("1"))
        await pilot.pause()
        screen.state.has_unsaved_changes = True

        decision = screen.run_worker(
            screen.confirm_navigation(), group="test-roleplay-save-navigation"
        )
        await pilot.pause()
        await pilot.click("#roleplay-draft-save-continue")

        assert await asyncio.wait_for(decision.wait(), 5) is True
        assert persisted == ["1"]
        assert screen.state.has_unsaved_changes is False


async def test_mounted_aggregate_save_waits_real_persona_owner(
    mock_app_instance, stub_characters, stub_scope_service
) -> None:
    """The same guard awaits the mounted Persona profile save task."""

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test(size=(120, 50)) as pilot:
        screen = await _mounted(pilot)
        await pilot.click("#personas-mode-personas")
        await app.workers.wait_for_complete()
        await select_roleplay_item(pilot, pilot.app.screen, "persona:p-1", via="click")
        screen.post_message(EditPersonaProfileRequested("p-1"))
        await pilot.pause()
        screen.state.has_unsaved_changes = True

        decision = screen.run_worker(
            screen.confirm_navigation(), group="test-persona-save-navigation"
        )
        await pilot.pause()
        domains = str(
            app.screen.query_one(
                "#roleplay-draft-navigation-domains", Static
            ).renderable
        )
        assert "Persona form" in domains
        await pilot.click("#roleplay-draft-save-continue")

        assert await asyncio.wait_for(decision.wait(), 5) is True
        stub_scope_service.update_persona_profile.assert_awaited()
        assert screen.state.has_unsaved_changes is False


class TestConversationsPanel:
    @pytest.fixture
    def stub_conversations(self, monkeypatch):
        """Stub the DB resolver, conversation listing, and message retrieval."""
        monkeypatch.setattr(
            "tldw_chatbook.UI.Screens.personas_screen.PersonasScreen._character_db", lambda _self: object()
        )
        db = _install_conversation_db(
            monkeypatch, [_conversation_record(1, title="First case")]
        )
        monkeypatch.setattr(
            conversations_controller_module,
            "retrieve_conversation_messages_for_ui",
            lambda db, conversation_id, character_name, user_name, **kwargs: [
                ("Hello there", "Greetings, detective."),
            ],
        )
        return db

    async def _select_first_character(self, pilot):
        screen = await _mounted(pilot)
        await pilot.pause()
        # D14 census: at 52x20 the rail is not painted. On dev, pilot.click on
        # the zero-region ListItem hit screen (0,0) and silently did nothing
        # (first-paint auto-select had already loaded character 1); the strict
        # click helper refuses an unpainted row, so this uses the Enter path.
        await select_roleplay_item(pilot, pilot.app.screen, "character:1", via="enter")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        return screen

    async def _open_conversation(self, pilot):
        screen = await self._select_first_character(pilot)
        await pilot.click("#personas-conversation-row-conv-1")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        return screen

    async def test_selecting_character_lists_conversations(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            rows = screen.query(".personas-conversation-row")
            assert [_row_text(r) for r in rows] == ["First case"]

    async def test_first_page_uses_sentinel_without_rendering_it(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        page = [_conversation_record(index) for index in range(1, 22)]
        stub_conversations.replace_pages(page)
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            assert stub_conversations.calls == [(1, 21, 0, {})]
            rows = list(screen.query(".personas-conversation-row"))
            assert [_row_text(row) for row in rows] == [
                f"Case {index}" for index in range(1, 21)
            ]
            assert not screen.query("#personas-conversation-row-conv-21")
            tail = screen.query_one(".personas-conversations-tail")
            assert _row_text(tail) == "Load 20 older conversations"

    async def test_enter_loads_next_page_from_twentieth_visible_cursor(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        first_page = [_conversation_record(index) for index in range(1, 22)]
        second_page = [_conversation_record(index) for index in range(21, 42)]
        stub_conversations.replace_pages(first_page, second_page)
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            conversation_list = screen.query_one(
                "#personas-conversations-list", ListView
            )
            conversation_list.focus()
            conversation_list.index = len(conversation_list.children) - 1
            await pilot.press("enter")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            twentieth = _conversation_record(20)
            assert stub_conversations.calls == [
                (1, 21, 0, {}),
                (
                    1,
                    21,
                    0,
                    {
                        "before_last_modified": twentieth["last_modified"],
                        "before_id": twentieth["id"],
                    },
                ),
            ]
            rows = list(screen.query(".personas-conversation-row"))
            assert [_row_text(row) for row in rows] == [
                f"Case {index}" for index in range(1, 41)
            ]
            assert _row_text(rows[20]) == "Case 21"
            assert not screen.query("#personas-conversation-row-conv-41")

    async def test_appended_row_keeps_preview_and_all_conversation_actions(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        first_page = [_conversation_record(index) for index in range(1, 22)]
        second_page = [_conversation_record(21), _conversation_record(22)]
        stub_conversations.replace_pages(first_page, second_page)
        app = _NavCaptureApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.click("#personas-conversation-row-conv-1")
            await pilot.app.workers.wait_for_complete()
            assert screen.conversations._open_conversation_id == "conv-1"

            conversation_list = screen.query_one(
                "#personas-conversations-list", ListView
            )
            conversation_list.focus()
            conversation_list.index = len(conversation_list.children) - 1
            await pilot.press("enter")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.conversations._open_conversation_id == "conv-1"
            assert screen.query_one("#personas-conversation-transcript-view").display

            oldest = screen.query_one("#personas-conversation-row-conv-22")
            conversation_list.index = list(conversation_list.children).index(oldest)
            await pilot.press("enter")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            assert screen.conversations._open_conversation_id == "conv-22"
            assert (
                str(screen.query_one("#personas-transcript-title", Static).renderable)
                == "Case 22"
            )
            assert (
                str(screen.query_one("#personas-conversation-resume", Button).label)
                == "Resume chat"
            )
            assert (
                str(
                    screen.query_one(
                        "#personas-conversation-continue-console", Button
                    ).label
                )
                == "Send transcript to Console draft"
            )
            assert (
                str(
                    screen.query_one(
                        "#personas-conversation-open-library", Button
                    ).label
                )
                == "Open in Library"
            )

            await pilot.click("#personas-conversation-resume")
            await pilot.click("#personas-conversation-continue-console")
            await pilot.click("#personas-conversation-open-library")
            await pilot.pause()

        assert app.nav_routes == [TAB_CHAT, TAB_LIBRARY]
        assert app.nav_contexts[0] == {
            CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-22"
        }
        assert app.nav_contexts[1] == {
            LIBRARY_NAV_CONTEXT_MODE: LIBRARY_MODE_CONVERSATIONS,
            LIBRARY_NAV_CONTEXT_CONVERSATION_ID: "conv-22",
        }
        app.open_chat_with_handoff.assert_called_once()

    async def test_append_loading_is_single_flight_for_repeated_enter(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        started = asyncio.Event()
        release = threading.Event()
        app = PersonasTestApp(mock_app_instance)

        def gated_page(character_id, limit=50, offset=0, **cursor):
            app.call_from_thread(started.set)
            release.wait(timeout=5)
            return [_conversation_record(21)]

        stub_conversations.replace_pages(
            [_conversation_record(index) for index in range(1, 22)], gated_page
        )
        try:
            async with app.run_test(size=(160, 50)) as pilot:
                screen = await _mounted(pilot)
                await pilot.app.workers.wait_for_complete()
                conversation_list = screen.query_one(
                    "#personas-conversations-list", ListView
                )
                conversation_list.focus()
                conversation_list.index = len(conversation_list.children) - 1
                await pilot.press("enter")
                await wait_for_signal(started, what="the gated older-page read")

                tail = screen.query_one(".personas-conversations-tail")
                assert _row_text(tail) == "Loading older conversations..."
                await pilot.press("enter")
                await pilot.pause()
                assert len(stub_conversations.calls) == 2

                release.set()
                await pilot.app.workers.wait_for_complete()
        finally:
            release.set()

    async def test_initial_loading_render_exception_becomes_keyboard_retry(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
    ):
        stub_conversations.replace_pages([_conversation_record(90)])
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            calls_before = list(stub_conversations.calls)
            inspector = screen.query_one(PersonasInspectorPane)
            original_loading = inspector.show_conversations_loading
            fail_once = True

            async def one_shot_loading_failure(render_attempt=None):
                nonlocal fail_once
                rendered = await original_loading(render_attempt)
                if fail_once:
                    fail_once = False
                    raise RuntimeError("initial loading render failed")
                return rendered

            monkeypatch.setattr(
                inspector, "show_conversations_loading", one_shot_loading_failure
            )

            await select_roleplay_item(
                pilot, pilot.app.screen, "character:2", via="click"
            )
            await pilot.pause()

            assert stub_conversations.calls == calls_before
            assert screen.conversations._conversation_list_attempt is None
            assert screen.conversations._conversation_list_phase == "initial-retry"
            tail = screen.query_one(".personas-conversations-tail")
            assert "Retry conversations" in _row_text(tail)
            assert not tail.disabled

            conversation_list = screen.query_one(
                "#personas-conversations-list", ListView
            )
            conversation_list.focus()
            conversation_list.index = 0
            await pilot.press("enter")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            assert stub_conversations.calls[-1] == (2, 21, 0, {})
            assert [
                _row_text(row) for row in screen.query(".personas-conversation-row")
            ] == ["Case 90"]

    async def test_append_loading_render_exception_preserves_boundary_for_retry(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
    ):
        first_page = [_conversation_record(index) for index in range(1, 22)]
        stub_conversations.replace_pages(first_page, [_conversation_record(21)])
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            inspector = screen.query_one(PersonasInspectorPane)
            original_loading = inspector.show_older_conversations_loading
            fail_once = True

            async def one_shot_loading_failure(render_attempt=None):
                nonlocal fail_once
                rendered = await original_loading(render_attempt)
                if fail_once:
                    fail_once = False
                    raise RuntimeError("append loading render failed")
                return rendered

            monkeypatch.setattr(
                inspector,
                "show_older_conversations_loading",
                one_shot_loading_failure,
            )
            cursor = screen.conversations._next_conversation_cursor
            rows_before = dict(screen.conversations._conversation_rows)
            ids_before = set(screen.conversations._loaded_conversation_ids)
            conversation_list = screen.query_one(
                "#personas-conversations-list", ListView
            )
            conversation_list.focus()
            conversation_list.index = len(conversation_list.children) - 1

            await pilot.press("enter")
            await pilot.pause()

            assert len(stub_conversations.calls) == 1
            assert screen.conversations._conversation_list_attempt is None
            assert screen.conversations._conversation_list_phase == "append-retry"
            assert screen.conversations._conversation_rows == rows_before
            assert screen.conversations._loaded_conversation_ids == ids_before
            assert screen.conversations._next_conversation_cursor == cursor
            tail = screen.query_one(".personas-conversations-tail")
            assert "Retry older conversations" in _row_text(tail)
            assert not tail.disabled

            conversation_list.index = len(conversation_list.children) - 1
            await pilot.press("enter")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            assert stub_conversations.calls[-1] == (
                1,
                21,
                0,
                {
                    "before_last_modified": cursor[0],
                    "before_id": cursor[1],
                },
            )
            assert screen.conversations._next_conversation_cursor != cursor
            assert screen.query_one("#personas-conversation-row-conv-21")

    async def test_append_result_render_exception_rolls_back_dom_and_page_state(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
    ):
        first_page = [_conversation_record(index) for index in range(1, 22)]
        stub_conversations.replace_pages(first_page, [_conversation_record(21)])
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            inspector = screen.query_one(PersonasInspectorPane)
            original_append = inspector.append_conversations
            fail_once = True

            async def one_shot_result_failure(*args, **kwargs):
                nonlocal fail_once
                rendered = await original_append(*args, **kwargs)
                if fail_once:
                    fail_once = False
                    raise RuntimeError("append result render failed")
                return rendered

            monkeypatch.setattr(
                inspector, "append_conversations", one_shot_result_failure
            )
            cursor = screen.conversations._next_conversation_cursor
            rows_before = dict(screen.conversations._conversation_rows)
            ids_before = set(screen.conversations._loaded_conversation_ids)
            conversation_list = screen.query_one(
                "#personas-conversations-list", ListView
            )
            conversation_list.focus()
            conversation_list.index = len(conversation_list.children) - 1

            await pilot.press("enter")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            assert screen.conversations._conversation_list_attempt is None
            assert screen.conversations._conversation_list_phase == "append-retry"
            assert screen.conversations._conversation_rows == rows_before
            assert screen.conversations._loaded_conversation_ids == ids_before
            assert screen.conversations._next_conversation_cursor == cursor
            assert not screen.query("#personas-conversation-row-conv-21")
            assert "Retry older conversations" in _row_text(
                screen.query_one(".personas-conversations-tail")
            )

            conversation_list.index = len(conversation_list.children) - 1
            await pilot.press("enter")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            expected_cursor = {
                "before_last_modified": cursor[0],
                "before_id": cursor[1],
            }
            assert stub_conversations.calls[1:] == [
                (1, 21, 0, expected_cursor),
                (1, 21, 0, expected_cursor),
            ]
            assert list(screen.query("#personas-conversation-row-conv-21"))
            assert "conv-21" in screen.conversations._loaded_conversation_ids

    async def test_db_failure_retries_retry_tail_render_once(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
    ):
        from loguru import logger as loguru_logger

        read_started = asyncio.Event()
        release_read = threading.Event()
        app = PersonasTestApp(mock_app_instance)
        retry_records = []
        sink_id = loguru_logger.add(
            lambda message: retry_records.append(message.record),
            filter=lambda record: (
                record["message"] == "Could not render the conversations retry state."
            ),
        )

        def gated_failure(character_id, limit=50, offset=0, **cursor):
            app.call_from_thread(read_started.set)
            release_read.wait(timeout=5)
            raise RuntimeError("database failed")

        stub_conversations.replace_pages(
            gated_failure, [_conversation_record(91, title="Retry succeeded")]
        )
        try:
            async with app.run_test(size=(160, 50)) as pilot:
                screen = await _mounted(pilot)
                await wait_for_signal(read_started, what="the gated failed DB read")
                inspector = screen.query_one(PersonasInspectorPane)
                original_failure = inspector.show_conversations_failure
                fail_once = True

                async def one_shot_retry_tail_failure(*args, **kwargs):
                    nonlocal fail_once
                    if fail_once:
                        fail_once = False
                        raise RuntimeError("retry tail render failed")
                    return await original_failure(*args, **kwargs)

                monkeypatch.setattr(
                    inspector,
                    "show_conversations_failure",
                    one_shot_retry_tail_failure,
                )
                release_read.set()
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()

                assert screen.conversations._conversation_list_attempt is None
                assert screen.conversations._conversation_list_phase == "initial-retry"
                tail = screen.query_one(".personas-conversations-tail")
                assert "Retry conversations" in _row_text(tail)
                assert not tail.disabled

                conversation_list = screen.query_one(
                    "#personas-conversations-list", ListView
                )
                conversation_list.focus()
                conversation_list.index = 0
                await pilot.press("enter")
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()

                assert stub_conversations.calls == [
                    (1, 21, 0, {}),
                    (1, 21, 0, {}),
                ]
                assert (
                    _row_text(screen.query_one("#personas-conversation-row-conv-91"))
                    == "Retry succeeded"
                )
        finally:
            release_read.set()
            loguru_logger.remove(sink_id)

        assert len(retry_records) == 1
        expected_context = {
            "character_id": "1",
            "cursor": None,
            "phase": "initial-retry",
            "operation": "render-owned-retry",
        }
        assert {
            key: retry_records[0]["extra"][key] for key in expected_context
        } == expected_context

    async def test_initial_and_append_failures_retry_the_identical_boundary(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        first_page = [_conversation_record(index) for index in range(1, 22)]
        stub_conversations.replace_pages(RuntimeError("initial failed"), first_page)
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            conversation_list = screen.query_one(
                "#personas-conversations-list", ListView
            )
            assert list(screen.query(".personas-conversation-row")) == []
            assert "Retry conversations" in _row_text(
                screen.query_one(".personas-conversations-tail")
            )

            conversation_list.focus()
            conversation_list.index = 0
            await pilot.press("enter")
            await pilot.app.workers.wait_for_complete()
            assert stub_conversations.calls[:2] == [
                (1, 21, 0, {}),
                (1, 21, 0, {}),
            ]

            append_cursor = {
                "before_last_modified": _conversation_record(20)["last_modified"],
                "before_id": "conv-20",
            }
            stub_conversations.replace_pages(
                RuntimeError("append failed"), [_conversation_record(21)]
            )
            conversation_list.index = len(conversation_list.children) - 1
            await pilot.press("enter")
            await pilot.app.workers.wait_for_complete()
            rows_before_retry = [
                _row_text(row) for row in screen.query(".personas-conversation-row")
            ]
            assert rows_before_retry == [f"Case {index}" for index in range(1, 21)]
            assert "Retry older conversations" in _row_text(
                screen.query_one(".personas-conversations-tail")
            )

            conversation_list.index = len(conversation_list.children) - 1
            await pilot.press("enter")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            assert stub_conversations.calls[2:] == [
                (1, 21, 0, append_cursor),
                (1, 21, 0, append_cursor),
            ]
            assert [
                _row_text(row) for row in screen.query(".personas-conversation-row")
            ] == [f"Case {index}" for index in range(1, 22)]

    @pytest.mark.parametrize(
        ("page", "expected_rows", "tail_copy"),
        (
            ([], [], "No saved conversations."),
            (
                [_conversation_record(1), _conversation_record(2)],
                ["Case 1", "Case 2"],
                "All conversations shown.",
            ),
        ),
        ids=("empty", "exhausted"),
    )
    async def test_successful_bounded_first_page_has_explicit_terminal_state(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        page,
        expected_rows,
        tail_copy,
    ):
        stub_conversations.replace_pages(page)
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            assert [
                _row_text(row) for row in screen.query(".personas-conversation-row")
            ] == expected_rows
            assert (
                _row_text(screen.query_one(".personas-conversations-tail")) == tail_copy
            )

    async def test_duplicate_shadow_page_auto_advances_to_unseen_rows(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        first_page = [_conversation_record(index) for index in range(1, 22)]
        retained_cursor_time = datetime.fromisoformat(first_page[19]["last_modified"])
        duplicate_shadow = []
        for index in range(1, 21):
            duplicate = _conversation_record(index)
            duplicate["last_modified"] = (
                retained_cursor_time - timedelta(seconds=index)
            ).isoformat()
            duplicate_shadow.append(duplicate)
        duplicate_shadow.append(_conversation_record(21))
        continued_page = [_conversation_record(index) for index in range(21, 42)]
        continued_read_started = asyncio.Event()
        app = PersonasTestApp(mock_app_instance)

        def continued_read(character_id, limit=50, offset=0, **cursor):
            app.call_from_thread(continued_read_started.set)
            return continued_page

        stub_conversations.replace_pages(first_page, duplicate_shadow, continued_read)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            conversation_list = screen.query_one(
                "#personas-conversations-list", ListView
            )
            conversation_list.focus()
            conversation_list.index = len(conversation_list.children) - 1
            await pilot.press("enter")
            await wait_for_signal(
                continued_read_started, what="the duplicate-shadow continuation"
            )
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            original_twentieth = first_page[19]
            raw_shadow_boundary = duplicate_shadow[19]
            assert stub_conversations.calls == [
                (1, 21, 0, {}),
                (
                    1,
                    21,
                    0,
                    {
                        "before_last_modified": original_twentieth["last_modified"],
                        "before_id": original_twentieth["id"],
                    },
                ),
                (
                    1,
                    21,
                    0,
                    {
                        "before_last_modified": raw_shadow_boundary["last_modified"],
                        "before_id": raw_shadow_boundary["id"],
                    },
                ),
            ]
            rows = list(screen.query(".personas-conversation-row"))
            assert [_row_text(row) for row in rows] == [
                f"Case {index}" for index in range(1, 41)
            ]
            assert len({row.id for row in rows}) == 40
            assert (
                _row_text(screen.query_one(".personas-conversations-tail"))
                == "Load 20 older conversations"
            )

    async def test_duplicate_shadow_auto_traversal_yields_at_hop_budget(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        first_page = [_conversation_record(index) for index in range(1, 22)]
        retained_cursor_time = datetime.fromisoformat(first_page[19]["last_modified"])
        expected_auto_hops = (
            conversations_controller_module._CONVERSATIONS_MAX_AUTO_HOPS
        )
        duplicate_reads = 0
        generated_boundaries: list[tuple[str, str]] = []
        unbounded_read_started = asyncio.Event()
        abort_unbounded_read = threading.Event()
        app = PersonasTestApp(mock_app_instance)

        def duplicate_page(read_number: int) -> list[dict[str, Any]]:
            page = []
            for index in range(1, 21):
                duplicate = _conversation_record(index)
                duplicate["last_modified"] = (
                    retained_cursor_time - timedelta(hours=read_number, seconds=index)
                ).isoformat()
                page.append(duplicate)
            page.append(_conversation_record(1))
            generated_boundaries.append((page[19]["last_modified"], page[19]["id"]))
            return page

        def moving_duplicates(character_id, limit=50, offset=0, **cursor):
            nonlocal duplicate_reads
            duplicate_reads += 1
            page = duplicate_page(duplicate_reads)
            if duplicate_reads > expected_auto_hops + 1:
                app.call_from_thread(unbounded_read_started.set)
                abort_unbounded_read.wait()
                raise RuntimeError("test stopped unbounded duplicate traversal")
            return page

        stub_conversations.replace_pages(first_page, moving_duplicates)

        try:
            async with app.run_test(size=(160, 50)) as pilot:
                screen = await _mounted(pilot)
                await pilot.app.workers.wait_for_complete()
                conversation_list = screen.query_one(
                    "#personas-conversations-list", ListView
                )
                conversation_list.focus()
                conversation_list.index = len(conversation_list.children) - 1
                await pilot.press("enter")

                workers_done = asyncio.create_task(
                    pilot.app.workers.wait_for_complete()
                )
                unbounded = asyncio.create_task(unbounded_read_started.wait())
                done, pending = await asyncio.wait(
                    {workers_done, unbounded},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                try:
                    assert workers_done in done, (
                        "duplicate-only traversal scheduled beyond its hop budget"
                    )
                finally:
                    abort_unbounded_read.set()
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()

                latest_safe_boundary = generated_boundaries[-1]
                assert duplicate_reads == expected_auto_hops + 1
                assert screen.conversations._next_conversation_cursor == (
                    latest_safe_boundary
                )
                assert screen.conversations._conversation_list_attempt is None
                assert screen.conversations._conversation_list_phase == "ready"
                assert (
                    _row_text(screen.query_one(".personas-conversations-tail"))
                    == "Load 20 older conversations"
                )
                assert len(list(screen.query(".personas-conversation-row"))) == 20

                next_duplicate_page = duplicate_page(duplicate_reads + 1)
                next_boundary = generated_boundaries[-1]
                progress_row = _conversation_record(21)
                progress_row["last_modified"] = (
                    datetime.fromisoformat(next_boundary[0]) - timedelta(seconds=1)
                ).isoformat()
                stub_conversations.replace_pages(next_duplicate_page, [progress_row])
                calls_before_new_attempt = len(stub_conversations.calls)

                conversation_list.index = len(conversation_list.children) - 1
                await pilot.press("enter")
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()

                assert len(stub_conversations.calls) == calls_before_new_attempt + 2
                assert stub_conversations.calls[-2][3] == {
                    "before_last_modified": latest_safe_boundary[0],
                    "before_id": latest_safe_boundary[1],
                }
                assert stub_conversations.calls[-1][3] == {
                    "before_last_modified": next_boundary[0],
                    "before_id": next_boundary[1],
                }
                assert list(screen.query("#personas-conversation-row-conv-21"))
                assert (
                    _row_text(screen.query_one(".personas-conversations-tail"))
                    == "All conversations shown."
                )
        finally:
            abort_unbounded_read.set()

    async def test_mixed_page_commits_raw_boundary_after_last_accepted_row(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        first_page = [_conversation_record(index) for index in range(1, 22)]
        row_21 = _conversation_record(21)
        row_21_time = datetime.fromisoformat(row_21["last_modified"])
        trailing_duplicates = []
        for index in range(1, 20):
            duplicate = _conversation_record(index)
            duplicate["last_modified"] = (
                row_21_time - timedelta(seconds=index)
            ).isoformat()
            trailing_duplicates.append(duplicate)
        mixed_page = [row_21, *trailing_duplicates, _conversation_record(22)]
        stub_conversations.replace_pages(
            first_page, mixed_page, [_conversation_record(22)]
        )
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            conversation_list = screen.query_one(
                "#personas-conversations-list", ListView
            )
            conversation_list.focus()
            conversation_list.index = len(conversation_list.children) - 1
            await pilot.press("enter")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            raw_boundary = trailing_duplicates[-1]
            assert screen.conversations._next_conversation_cursor == (
                raw_boundary["last_modified"],
                raw_boundary["id"],
            )
            assert list(screen.query("#personas-conversation-row-conv-21"))

            conversation_list.index = len(conversation_list.children) - 1
            await pilot.press("enter")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            assert stub_conversations.calls[-1] == (
                1,
                21,
                0,
                {
                    "before_last_modified": raw_boundary["last_modified"],
                    "before_id": raw_boundary["id"],
                },
            )
            assert list(screen.query("#personas-conversation-row-conv-22"))

    async def test_nonadvancing_duplicate_page_terminates_without_looping(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        first_page = [_conversation_record(index) for index in range(1, 22)]
        duplicate_page = [_conversation_record(index) for index in range(1, 22)]
        stub_conversations.replace_pages(first_page, duplicate_page)
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            conversation_list = screen.query_one(
                "#personas-conversations-list", ListView
            )
            conversation_list.focus()
            conversation_list.index = len(conversation_list.children) - 1
            await pilot.press("enter")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            rows = list(screen.query(".personas-conversation-row"))
            assert len(rows) == 20
            assert len({row.id for row in rows}) == 20
            assert (
                _row_text(screen.query_one(".personas-conversations-tail"))
                == "All conversations shown."
            )
            await pilot.press("enter")
            await pilot.pause()
            assert len(stub_conversations.calls) == 2

    @pytest.mark.parametrize(
        "stale_action",
        ("other-character", "mode-switch", "same-character-reset"),
    )
    async def test_gated_stale_append_is_ignored_after_context_changes(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        stub_scope_service,
        stale_action,
    ):
        started = asyncio.Event()
        release = threading.Event()
        app = PersonasTestApp(mock_app_instance)

        def gated_page(character_id, limit=50, offset=0, **cursor):
            app.call_from_thread(started.set)
            release.wait(timeout=5)
            return [_conversation_record(21, title="Stale older row")]

        newer_page = [_conversation_record(90, title="Current context row")]
        stub_conversations.replace_pages(
            [_conversation_record(index) for index in range(1, 22)],
            gated_page,
            newer_page,
        )
        try:
            async with app.run_test(size=(160, 50)) as pilot:
                screen = await _mounted(pilot)
                await pilot.app.workers.wait_for_complete()
                conversation_list = screen.query_one(
                    "#personas-conversations-list", ListView
                )
                conversation_list.focus()
                conversation_list.index = len(conversation_list.children) - 1
                await pilot.press("enter")
                await wait_for_signal(started, what="the stale older-page read")

                if stale_action == "other-character":
                    await select_roleplay_item(
                        pilot, pilot.app.screen, "character:2", via="click"
                    )
                elif stale_action == "mode-switch":
                    await pilot.click("#personas-mode-personas")
                else:
                    await select_roleplay_item(
                        pilot, pilot.app.screen, "character:1", via="click"
                    )
                release.set()
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()

                visible = [
                    _row_text(row) for row in screen.query(".personas-conversation-row")
                ]
                assert "Stale older row" not in visible
                if stale_action == "mode-switch":
                    assert screen.state.active_mode == "personas"
                    assert visible == []
                else:
                    assert visible == ["Current context row"]
        finally:
            release.set()

    async def test_mode_switch_wins_after_stale_initial_rows_enter_dom_mount(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        stub_scope_service,
        monkeypatch,
    ):
        """A reset during the inspector's mount await owns the final list."""
        stale_page = [_conversation_record(90, title="Stale DOM row")]
        initial_mount_started = asyncio.Event()
        render_invalidated = asyncio.Event()
        release_initial_mount = asyncio.Event()
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            stub_conversations.replace_pages(stale_page)
            inspector = screen.query_one(PersonasInspectorPane)
            conversation_list = screen.query_one(
                "#personas-conversations-list", ListView
            )
            real_extend = conversation_list.extend

            async def gated_extend(items):
                items = tuple(items)
                if any(
                    item.id == "personas-conversation-row-conv-90" for item in items
                ):
                    initial_mount_started.set()
                    await release_initial_mount.wait()
                return await real_extend(items)

            monkeypatch.setattr(conversation_list, "extend", gated_extend)
            real_invalidate = inspector.invalidate_conversation_render

            def observed_invalidate(*args, **kwargs):
                real_invalidate(*args, **kwargs)
                render_invalidated.set()
                release_initial_mount.set()

            monkeypatch.setattr(
                inspector, "invalidate_conversation_render", observed_invalidate
            )

            await select_roleplay_item(
                pilot, pilot.app.screen, "character:2", via="click"
            )
            await wait_for_signal(
                initial_mount_started, what="the stale initial-row DOM mount"
            )

            mode_switch = asyncio.create_task(screen._apply_mode("personas"))
            try:
                await wait_for_signal(
                    render_invalidated, what="the synchronous list-render invalidation"
                )
                await mode_switch
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()

                assert screen.state.active_mode == "personas"
                assert list(screen.query(".personas-conversation-row")) == []
                assert not any(
                    "Retry" in _row_text(tail)
                    for tail in screen.query(".personas-conversations-tail")
                )
            finally:
                release_initial_mount.set()
                if not mode_switch.done():
                    await mode_switch

    async def test_append_completion_preserves_other_focus_and_highlight(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        started = asyncio.Event()
        release = threading.Event()
        app = PersonasTestApp(mock_app_instance)

        def gated_page(character_id, limit=50, offset=0, **cursor):
            app.call_from_thread(started.set)
            release.wait(timeout=5)
            return [_conversation_record(21)]

        stub_conversations.replace_pages(
            [_conversation_record(index) for index in range(1, 22)], gated_page
        )
        try:
            async with app.run_test(size=(160, 50)) as pilot:
                screen = await _mounted(pilot)
                await pilot.app.workers.wait_for_complete()
                conversation_list = screen.query_one(
                    "#personas-conversations-list", ListView
                )
                conversation_list.focus()
                conversation_list.index = len(conversation_list.children) - 1
                await pilot.press("enter")
                await wait_for_signal(started, what="the focus-preservation read")

                conversation_list.index = 4
                search = screen.query_one("#personas-library-search", Input)
                search.focus()
                await pilot.pause()
                release.set()
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()

                assert pilot.app.focused is search
                assert conversation_list.index == 4
                assert _row_text(conversation_list.highlighted_child) == "Case 5"
        finally:
            release.set()

    async def test_conversations_panel_shows_loading_then_rows(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        """While the listing worker runs the panel says it is loading."""
        started = asyncio.Event()
        release = threading.Event()
        app = PersonasTestApp(mock_app_instance)

        def gated_listing(character_id, limit=50, offset=0, **cursor):
            app.call_from_thread(started.set)
            release.wait(timeout=5)
            return [_conversation_record(1, title="First case")]

        stub_conversations.replace_pages(gated_listing)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await wait_for_signal(started, what="the gated conversation listing")
            # F-031: first-paint auto-select already started the (gated)
            # listing during mount - the loading placeholder is up while the
            # worker thread waits on the gate.
            panel = screen.query_one("#personas-conversations-list")
            texts: list[str] = []
            for _ in range(200):
                await pilot.pause(0.05)
                texts = [str(s.renderable) for s in panel.query(Static)]
                if any("Loading conversations..." in text for text in texts):
                    break
            assert any("Loading conversations..." in text for text in texts)
            release.set()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            rows = screen.query(".personas-conversation-row")
            assert [_row_text(r) for r in rows] == ["First case"]
            texts = [str(s.renderable) for s in panel.query(Static)]
            assert not any("Loading" in text for text in texts)

    async def test_conversations_panel_empty_shows_copy(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        stub_conversations.replace_pages([])
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            panel = screen.query_one("#personas-conversations-list")
            texts = [str(s.renderable) for s in panel.query(Static)]
            assert any("No saved conversations." in text for text in texts)
            assert list(screen.query(".personas-conversation-row")) == []

    async def test_open_conversation_shows_loading_placeholder(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        """Clicking a conversation gives instant feedback: the transcript view
        opens immediately with a loading placeholder."""
        import threading

        release = threading.Event()

        def gated_messages(db, conversation_id, character_name, user_name, **kwargs):
            release.wait(timeout=5)
            return [("Hello there", "Greetings, detective.")]

        monkeypatch.setattr(
            conversations_controller_module,
            "retrieve_conversation_messages_for_ui",
            gated_messages,
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            await pilot.click("#personas-conversation-row-conv-1")
            await pilot.pause()
            view = screen.query_one("#personas-conversation-transcript-view")
            assert view.display is True
            texts = [str(s.renderable) for s in view.query(Static)]
            assert any("Loading transcript..." in text for text in texts)
            note = screen.query_one("#personas-transcript-preview-note", Static)
            assert str(note.renderable) == (
                "Preview shows up to 200 messages. Resume opens the saved chat "
                "in Console."
            )
            assert note.parent is view
            resume = screen.query_one("#personas-conversation-resume", Button)
            assert resume.disabled is False
            assert str(resume.label) == "Resume chat"
            release.set()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            texts = [str(s.renderable) for s in view.query(Static)]
            assert not any("Loading transcript..." in text for text in texts)
            assert any("Greetings, detective." in text for text in texts)

    async def test_back_during_preview_success_load_stays_on_card(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        started = threading.Event()
        release = threading.Event()

        def gated_messages(db, conversation_id, character_name, user_name, **kwargs):
            started.set()
            release.wait(timeout=5)
            return [("Delayed question", "Delayed answer")]

        monkeypatch.setattr(
            conversations_controller_module,
            "retrieve_conversation_messages_for_ui",
            gated_messages,
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            completion_seen = asyncio.Event()
            original_show = screen.conversations.show_conversation_view

            async def observed_show(*args, **kwargs):
                await original_show(*args, **kwargs)
                completion_seen.set()

            monkeypatch.setattr(
                screen.conversations, "show_conversation_view", observed_show
            )
            try:
                await pilot.click("#personas-conversation-row-conv-1")
                assert await asyncio.to_thread(started.wait, 2)
                await pilot.click("#personas-conversation-back")
                await pilot.pause()
                release.set()
                await asyncio.wait_for(completion_seen.wait(), 2)
                await pilot.pause()

                assert screen.query_one("#ccp-character-card-view").display is True
                assert (
                    screen.query_one("#personas-conversation-transcript-view").display
                    is False
                )
                assert (
                    screen.query_one("#personas-conversation-actions").display is False
                )
                assert screen.query_one("#personas-inspector-actions").display is True
                assert pilot.app.focused.id == "personas-conversations-list"
            finally:
                release.set()

    async def test_back_during_preview_error_load_stays_on_card(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        started = threading.Event()
        release = threading.Event()

        def gated_failure(db, conversation_id, character_name, user_name, **kwargs):
            started.set()
            release.wait(timeout=5)
            raise RuntimeError("delayed preview failure")

        monkeypatch.setattr(
            conversations_controller_module,
            "retrieve_conversation_messages_for_ui",
            gated_failure,
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            completion_seen = asyncio.Event()
            original_show_error = screen.conversations.show_conversation_error

            async def observed_show_error(*args, **kwargs):
                await original_show_error(*args, **kwargs)
                completion_seen.set()

            monkeypatch.setattr(
                screen.conversations,
                "show_conversation_error",
                observed_show_error,
            )
            try:
                await pilot.click("#personas-conversation-row-conv-1")
                assert await asyncio.to_thread(started.wait, 2)
                await pilot.click("#personas-conversation-back")
                await pilot.pause()
                release.set()
                await asyncio.wait_for(completion_seen.wait(), 2)
                await pilot.pause()

                assert screen.query_one("#ccp-character-card-view").display is True
                assert (
                    screen.query_one("#personas-conversation-transcript-view").display
                    is False
                )
                assert (
                    screen.query_one("#personas-conversation-actions").display is False
                )
                assert screen.query_one("#personas-inspector-actions").display is True
                assert pilot.app.focused.id == "personas-conversations-list"
            finally:
                release.set()

    async def test_stale_same_row_completion_cannot_replace_newer_preview(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        first_started = threading.Event()
        first_release = threading.Event()
        calls = 0

        def gated_first_load(db, conversation_id, character_name, user_name, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                first_started.set()
                first_release.wait(timeout=5)
                return [("Old question", "Stale completion")]
            return [("New question", "Current preview")]

        monkeypatch.setattr(
            conversations_controller_module,
            "retrieve_conversation_messages_for_ui",
            gated_first_load,
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            stale_completion_seen = asyncio.Event()
            original_show = screen.conversations.show_conversation_view

            async def observed_show(*args, **kwargs):
                await original_show(*args, **kwargs)
                if "Stale completion" in args[2]:
                    stale_completion_seen.set()

            monkeypatch.setattr(
                screen.conversations, "show_conversation_view", observed_show
            )
            try:
                await pilot.click("#personas-conversation-row-conv-1")
                assert await asyncio.to_thread(first_started.wait, 2)

                await pilot.click("#personas-conversation-row-conv-1")
                for _ in range(200):
                    await pilot.pause(0.01)
                    text = "\n".join(
                        str(line.renderable)
                        for line in screen.query(".personas-transcript-line")
                    )
                    if "Current preview" in text:
                        break
                assert "Current preview" in text

                first_release.set()
                await asyncio.wait_for(stale_completion_seen.wait(), 2)
                await pilot.pause()
                text = "\n".join(
                    str(line.renderable)
                    for line in screen.query(".personas-transcript-line")
                )
                assert "Current preview" in text
                assert "Stale completion" not in text
                assert (
                    screen.query_one("#personas-conversation-transcript-view").display
                    is True
                )
                assert screen.query_one("#ccp-character-card-view").display is False
                assert pilot.app.focused.id == "personas-conversations-list"
            finally:
                first_release.set()

    async def test_character_switch_invalidates_preview_before_detail_load_finishes(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            prior_attempt = screen.conversations._preview_attempt
            detail_started = asyncio.Event()
            release_detail = asyncio.Event()
            original_load_character = screen.character_handler.load_character

            async def gated_load_character(character_id):
                if str(character_id) == "2":
                    detail_started.set()
                    await release_detail.wait()
                await original_load_character(character_id)

            monkeypatch.setattr(
                screen.character_handler, "load_character", gated_load_character
            )
            selection = asyncio.create_task(
                screen._select_character("2", "Lab Assistant")
            )
            try:
                await asyncio.wait_for(detail_started.wait(), 2)
                assert screen.state.selected_entity_id == "2"
                assert screen.conversations._preview_attempt is None

                await screen.conversations.show_conversation_view(
                    "conv-1",
                    [{"role": "assistant", "content": "Stale character preview"}],
                    "Stale character preview",
                    False,
                    prior_attempt,
                )
                rendered = "\n".join(
                    str(line.renderable)
                    for line in screen.query(".personas-transcript-line")
                )
                assert "Stale character preview" not in rendered
            finally:
                release_detail.set()
                await selection

    async def test_stale_transcript_mount_cannot_replace_newer_loading_state(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            controller = screen.conversations
            prior_attempt = controller._preview_attempt
            controller._conversation_rows["conv-2"] = "Second case"
            monkeypatch.setattr(
                controller, "load_conversation_messages", lambda *args, **kwargs: None
            )

            view = screen.query_one("#personas-conversation-transcript-view")
            scroll = screen.query_one("#personas-transcript-scroll")
            stale_mount_started = asyncio.Event()
            release_stale_mount = asyncio.Event()
            loading_complete = asyncio.Event()
            original_mount_all = scroll.mount_all
            original_show_loading = view.show_loading
            mount_calls = 0

            async def gated_mount_all(widgets, *args, **kwargs):
                nonlocal mount_calls
                mount_calls += 1
                if mount_calls == 1:
                    stale_mount_started.set()
                    await release_stale_mount.wait()
                return await original_mount_all(widgets, *args, **kwargs)

            async def observed_show_loading(*args, **kwargs):
                result = await original_show_loading(*args, **kwargs)
                loading_complete.set()
                return result

            monkeypatch.setattr(scroll, "mount_all", gated_mount_all)
            monkeypatch.setattr(view, "show_loading", observed_show_loading)

            stale_render = asyncio.create_task(
                controller.show_conversation_view(
                    "conv-1",
                    [{"role": "assistant", "content": "Stale completion"}],
                    "Stale completion",
                    False,
                    prior_attempt,
                )
            )
            await asyncio.wait_for(stale_mount_started.wait(), 2)
            current_open = asyncio.create_task(controller.open_conversation("conv-2"))
            try:
                for _ in range(100):
                    if controller._preview_attempt is not prior_attempt:
                        break
                    await pilot.pause(0.01)
                assert controller._preview_attempt is not prior_attempt
                try:
                    await asyncio.wait_for(loading_complete.wait(), 0.2)
                except TimeoutError:
                    pass
                release_stale_mount.set()
                await asyncio.gather(stale_render, current_open)
                await pilot.pause()

                assert screen.query_one("#personas-transcript-loading", Static)
                rendered = "\n".join(
                    str(line.renderable)
                    for line in screen.query(".personas-transcript-line")
                )
                assert "Stale completion" not in rendered
            finally:
                release_stale_mount.set()
                await asyncio.gather(stale_render, current_open, return_exceptions=True)

    async def test_empty_conversation_is_distinct_and_can_resume(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        monkeypatch.setattr(
            conversations_controller_module,
            "retrieve_conversation_messages_for_ui",
            lambda *args, **kwargs: [],
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            assert (
                str(screen.query_one("#personas-transcript-empty", Static).renderable)
                == "No messages to display."
            )
            assert (
                screen.query_one("#personas-conversation-resume", Button).disabled
                is False
            )

    async def test_conversation_load_failure_is_distinct_and_does_not_stage(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        def fail(*args, **kwargs):
            raise RuntimeError("preview unavailable")

        monkeypatch.setattr(
            conversations_controller_module,
            "retrieve_conversation_messages_for_ui",
            fail,
        )
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            error = screen.query_one("#personas-transcript-error", Static)
            assert str(error.renderable) == (
                "Couldn't load this preview. You can still resume the saved chat."
            )
            assert screen.conversations._loaded_conversation_id is None
            assert screen.conversations._failed_conversation_id == "conv-1"
            assert (
                screen.query_one("#personas-conversation-resume", Button).disabled
                is False
            )
            await pilot.click("#personas-conversation-continue-console")
            await pilot.pause()
        app.open_chat_with_handoff.assert_not_called()

    async def test_transcript_lines_use_speaker_names(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """The read-only transcript uses You/<character name>, not user/assistant."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            view = screen.query_one("#personas-conversation-transcript-view")
            texts = [
                str(line.renderable) for line in view.query(".personas-transcript-line")
            ]
            assert texts == [
                "You: Hello there",
                "Detective Sam: Greetings, detective.",
            ]

    async def test_conversation_listing_failure_is_tolerant(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        stub_conversations.replace_pages(RuntimeError("listing failed"))
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            assert list(screen.query(".personas-conversation-row")) == []
            # Selection itself still succeeded.
            assert screen.state.selected_entity_id == "1"
            assert screen.query_one("#ccp-character-card-view").display is True

    async def test_conversation_row_opens_readonly_view(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            assert (
                screen.query_one("#personas-conversation-transcript-view").display
                is True
            )
            assert screen.query_one("#ccp-character-card-view").display is False

    async def test_back_returns_to_card(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            await pilot.click("#personas-conversation-back")
            await pilot.pause()
            assert screen.query_one("#ccp-character-card-view").display is True
            assert (
                screen.query_one("#personas-conversation-transcript-view").display
                is False
            )

    async def test_conversation_preview_hides_card_actions_shortcut_and_footer_then_back_restores(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            inspector_actions = screen.query_one("#personas-inspector-actions")
            assert inspector_actions.display is False
            # Frame slice B3 (G9c): no screen-level ctrl+enter to advertise.
            assert "ctrl+enter" not in screen._shortcut_context().render().lower()

            await pilot.click("#personas-conversation-back")
            await pilot.pause()
            assert inspector_actions.display is True
            assert "ctrl+enter" not in screen._shortcut_context().render().lower()
            app.open_chat_with_handoff.assert_not_called()

    async def test_conversation_actions_have_three_row_hierarchy(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            actions = screen.query_one("#personas-conversation-actions")
            assert [child.id for child in actions.children] == [
                "personas-conversation-resume",
                "personas-conversation-continue-console",
                "personas-conversation-navigation-actions",
            ]
            navigation = screen.query_one("#personas-conversation-navigation-actions")
            assert [child.id for child in navigation.children] == [
                "personas-conversation-back",
                "personas-conversation-open-library",
            ]
            resume = screen.query_one("#personas-conversation-resume", Button)
            send = screen.query_one("#personas-conversation-continue-console", Button)
            back = screen.query_one("#personas-conversation-back", Button)
            library = screen.query_one("#personas-conversation-open-library", Button)
            assert resume.has_class("console-action-primary")
            assert send.has_class("console-action-secondary")
            assert back.has_class("console-action-subdued")
            assert library.has_class("console-action-subdued")
            assert str(resume.label) == "Resume chat"
            assert str(send.label) == "Send transcript to Console draft"
            assert str(back.label) == "Back to conversations"
            assert str(library.label) == "Open in Library"
            assert actions.region.height == 9
            assert resume.region.width == actions.content_region.width
            assert send.region.width == actions.content_region.width
            assert back.region.width == library.region.width
            assert resume.region.y < send.region.y < back.region.y

    @pytest.fixture
    def late_link_database(self, tmp_path):
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

        db = CharactersRAGDB(tmp_path / "late-link.sqlite", client_id="late-link")
        try:
            character_id = db.add_character_card({"name": "Lab Assistant"})
            db.add_conversation(
                {
                    "id": "conv-1",
                    "title": "First case",
                    "character_id": character_id,
                    "assistant_kind": "character",
                    "assistant_id": str(character_id),
                    "assistant_authority_id": db.get_local_authority_id(),
                }
            )
            db.add_message(
                {
                    "id": "message-1",
                    "conversation_id": "conv-1",
                    "sender": "User",
                    "role": "user",
                    "content": "Hello there",
                }
            )
            db.set_conversation_active_leaf("conv-1", "message-1")
            yield db, character_id
        finally:
            with db.quiesce_connections(timeout_seconds=2.0):
                pass
            assert db.registered_connection_count() == 0

    @pytest.mark.parametrize("mutation", ("stale", "deleted", "moved"))
    async def test_exact_deep_link_rejects_changed_snapshot_before_selection(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
        late_link_database,
        mutation,
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(120, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            await app.workers.wait_for_complete()
            db, character_id = late_link_database
            monkeypatch.setattr(screen, "_character_db", lambda: db)
            link = RoleplayCharacterConversationLink(
                ResolvedLocalCharacterKey(db.get_local_authority_id(), character_id),
                conversation_id="conv-1",
                data_revision=db.get_character_conversation_search_revision(),
            )
            if mutation == "stale":
                db.add_character_card({"name": "Unrelated new card"})
            else:
                with db.transaction() as connection:
                    if mutation == "deleted":
                        connection.execute(
                            "UPDATE conversations SET deleted = 1 WHERE id = ?",
                            ("conv-1",),
                        )
                    else:
                        connection.execute(
                            "UPDATE conversations SET assistant_authority_id = ? WHERE id = ?",
                            ("other-authority", "conv-1"),
                        )
            before = replace(screen.state)
            rows = dict(screen.conversations._conversation_rows)
            screen._pending_character_conversation_link = link
            screen.conversations.request_conversation_focus("conv-1")
            assert (
                await screen._apply_pending_character_conversation_link()
                is CharacterConversationLinkOutcome.REJECTED
            )
            assert screen.state == before
            assert screen.conversations._conversation_rows == rows
            assert screen.conversations._requested_conversation_id is None
            assert screen._pending_character_conversation_link is link
            assert screen.query_one("#personas-character-link-recovery").display
            await pilot.pause()
            assert await pilot.click("#personas-character-link-retry")
            await app.workers.wait_for_complete()
            await pilot.pause()
            if mutation == "stale":
                assert screen._pending_character_conversation_link is None
                assert "conv-1" in screen.conversations._conversation_rows
            else:
                assert (
                    screen._pending_character_conversation_link.conversation_id
                    == "conv-1"
                )
                assert screen.conversations._requested_conversation_id is None
                assert screen.query_one("#personas-character-link-recovery").display

    @pytest.mark.parametrize("size", ((52, 20), (120, 50)))
    @pytest.mark.parametrize("missing_from_query", (False, True))
    async def test_exact_deep_link_keeps_ownership_until_later_page_or_missing_recovery(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
        late_link_database,
        missing_from_query,
        size,
    ):
        app = _StyledNavCaptureApp(mock_app_instance)
        async with app.run_test(size=size) as pilot:
            screen = await self._select_first_character(pilot)
            await app.workers.wait_for_complete()
            db, character_id = late_link_database
            authority = db.get_local_authority_id()
            for index in range(21):
                db.add_conversation(
                    {
                        "id": f"newer-{index}",
                        "title": f"Newer {index}",
                        "character_id": character_id,
                        "assistant_kind": "character",
                        "assistant_id": str(character_id),
                        "assistant_authority_id": authority,
                    }
                )
            monkeypatch.setattr(screen, "_character_db", lambda: db)
            pending_pages = []
            controller = screen.conversations

            def schedule(*, initial, attempt):
                pending_pages.append(
                    (
                        str(character_id),
                        controller._next_conversation_cursor,
                        initial,
                        attempt,
                    )
                )

            monkeypatch.setattr(controller, "_schedule_conversation_page", schedule)
            link = RoleplayCharacterConversationLink(
                ResolvedLocalCharacterKey(authority, character_id),
                conversation_id="conv-1",
                query="nonexistentneedle" if missing_from_query else "",
                data_revision=db.get_character_conversation_search_revision(),
            )
            screen._pending_character_conversation_link = link
            await screen._apply_pending_character_conversation_link()
            assert screen._pending_character_conversation_link is link
            assert pending_pages
            pages = 0
            while pending_pages:
                await asyncio.to_thread(
                    controller._load_conversations_sync, *pending_pages.pop(0)
                )
                pages += 1
                assert pages <= 3
            await pilot.pause()
            assert controller._requested_conversation_id is None
            if missing_from_query:
                assert screen._pending_character_conversation_link is link
                assert screen.query_one("#personas-character-link-recovery").display
                copy = str(
                    screen.query_one(
                        "#personas-character-link-recovery-copy", Static
                    ).renderable
                )
                assert "not in" in copy.lower()
                painted = "\n".join(
                    strip.text for strip in screen._compositor.render_strips()
                )
                assert "not in" in painted, painted
                retry = screen.query_one("#personas-character-link-retry", Button)
                assert screen.get_widget_at(*retry.region.center)[0] is retry
                await controller.search_conversations("")
                assert screen._pending_character_conversation_link is None
                assert controller._requested_conversation_id is None
                while pending_pages:
                    await asyncio.to_thread(
                        controller._load_conversations_sync, *pending_pages.pop(0)
                    )
                assert len(controller._conversation_rows) == 20
            else:
                assert pages == 2
                assert screen._pending_character_conversation_link is None
                assert (
                    await screen._apply_pending_character_conversation_link()
                    is CharacterConversationLinkOutcome.ABSENT
                )
                listing = screen.query_one("#personas-conversations-list", ListView)
                inspector = screen.query_one(PersonasInspectorPane)
                assert (
                    inspector._conversation_lookup[listing.highlighted_child.id]
                    == "conv-1"
                )

    @pytest.mark.parametrize("mutation", ("deleted", "revision"))
    async def test_exact_link_refences_after_owned_page_render(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
        late_link_database,
        mutation,
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(120, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            await app.workers.wait_for_complete()
            db, character_id = late_link_database
            monkeypatch.setattr(screen, "_character_db", lambda: db)
            inspector = screen.query_one(PersonasInspectorPane)
            original = inspector.show_conversations

            async def change_after_render(*args, **kwargs):
                rendered = await original(*args, **kwargs)
                if mutation == "deleted":
                    with db.transaction() as connection:
                        connection.execute(
                            "UPDATE conversations SET deleted = 1 WHERE id = ?",
                            ("conv-1",),
                        )
                else:
                    db.add_character_card({"name": "Concurrent mutation"})
                return rendered

            monkeypatch.setattr(inspector, "show_conversations", change_after_render)
            link = RoleplayCharacterConversationLink(
                ResolvedLocalCharacterKey(db.get_local_authority_id(), character_id),
                conversation_id="conv-1",
                data_revision=db.get_character_conversation_search_revision(),
            )
            screen._pending_character_conversation_link = link
            await screen._apply_pending_character_conversation_link()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert screen._pending_character_conversation_link is link
            assert screen.conversations._requested_conversation_id is None
            assert screen.query_one("#personas-character-link-recovery").display

    async def test_fast_exact_link_completion_keeps_compact_focused_list_visible(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
        late_link_database,
    ):
        app = _StyledNavCaptureApp(mock_app_instance)
        async with app.run_test(size=(52, 20)) as pilot:
            screen = await self._select_first_character(pilot)
            await app.workers.wait_for_complete()
            db, character_id = late_link_database
            monkeypatch.setattr(screen, "_character_db", lambda: db)
            original = screen._select_character

            async def finish_page_before_selection_returns(*args):
                await original(*args)
                await app.workers.wait_for_complete()

            monkeypatch.setattr(
                screen, "_select_character", finish_page_before_selection_returns
            )
            screen._pending_character_conversation_link = (
                RoleplayCharacterConversationLink(
                    ResolvedLocalCharacterKey(
                        db.get_local_authority_id(), character_id
                    ),
                    conversation_id="conv-1",
                    data_revision=db.get_character_conversation_search_revision(),
                )
            )
            await screen._apply_pending_character_conversation_link()
            await pilot.pause()
            assert screen._pending_character_conversation_link is None
            assert screen._compact_active_pane == "inspector"
            listing = screen.query_one("#personas-conversations-list", ListView)
            assert listing.has_focus
            row = listing.highlighted_child
            painted = "\n".join(
                strip.text for strip in screen._compositor.render_strips()
            )
            assert screen.get_widget_at(*row.region.center)[0] in (
                row,
                *row.walk_children(),
            ), painted

    @pytest.mark.parametrize("input_kind", ("pointer", "keyboard"))
    async def test_late_compact_deep_link_allocates_back_to_console(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
        input_kind,
        late_link_database,
    ):
        from tldw_chatbook.Constants import (
            CHARACTER_NAV_CONTEXT_RETURN_FOCUS,
            ROLEPLAY_NAV_CONTEXT_CHARACTER_CONVERSATION,
        )
        from tldw_chatbook.UI.Navigation.character_conversation_navigation import (
            RoleplayReturnTarget,
            serialize_roleplay_character_conversation_link,
        )

        app = _StyledNavCaptureApp(mock_app_instance)
        async with app.run_test(size=(52, 20)) as pilot:
            screen = await _mounted(pilot)
            await app.workers.wait_for_complete()
            db, character_id = late_link_database
            monkeypatch.setattr(screen, "_character_db", lambda: db)
            link = RoleplayCharacterConversationLink(
                ResolvedLocalCharacterKey(db.get_local_authority_id(), character_id),
                conversation_id="conv-1",
                data_revision=db.get_character_conversation_search_revision(),
                return_target=RoleplayReturnTarget.console_context_character(),
            )
            screen.apply_navigation_context(
                {
                    ROLEPLAY_NAV_CONTEXT_CHARACTER_CONVERSATION: serialize_roleplay_character_conversation_link(
                        link
                    )
                }
            )
            assert (
                await screen._apply_pending_character_conversation_link()
                is CharacterConversationLinkOutcome.APPLIED
            )
            await app.workers.wait_for_complete()
            conversation_list = screen.query_one(
                "#personas-conversations-list", ListView
            )
            conversation_list.focus()
            conversation_list.index = 0
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            await pilot.pause()
            painted = "\n".join(
                strip.text for strip in screen._compositor.render_strips()
            )
            assert "Back to Console" in painted, painted
            for label in (
                "Resume chat",
                "Send transcript to Console draft",
                "Back to conversations",
                "Open in Library",
                "Hello there",
            ):
                assert label in painted, painted
            back = screen.query_one("#personas-conversation-back-source", Button)
            hit, _ = screen.get_widget_at(*back.content_region.center)
            assert hit is back
            if input_kind == "pointer":
                if qa_root := os.environ.get("TASK_31243_QA_DIR"):
                    app.save_screenshot(
                        filename="roleplay-preview-return-52x20.svg", path=qa_root
                    )
                assert await pilot.click(back)
            else:
                screen.query_one("#personas-conversation-open-library", Button).focus()
                await pilot.press("tab")
                assert app.focused is back
                await pilot.press("enter")
            await pilot.pause()
            assert app.nav_routes == [TAB_CHAT]
            assert app.nav_contexts == [
                {CHARACTER_NAV_CONTEXT_RETURN_FOCUS: "console-context-character"}
            ]

    @pytest.mark.parametrize("side", ("library", "inspector"))
    async def test_compact_side_pane_resize_restores_wide_workspace(
        self, mock_app_instance, stub_characters, stub_conversations, side
    ):
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test(size=(52, 20)) as pilot:
            screen = await _mounted(pilot)
            await app.workers.wait_for_complete()
            screen.query_one(f"#personas-{side}-rail-open", Button).press()
            await pilot.pause()
            assert not screen.query_one("#personas-work-area").display
            await pilot.resize_terminal(120, 50)
            await pilot.pause()
            work = screen.query_one("#personas-work-area")
            assert work.display
            for name in ("library", "inspector"):
                pane = screen.query_one(f"#personas-{name}-pane")
                assert not pane.styles._inline_styles.has_rule("width")
                assert not pane.styles._inline_styles.has_rule("min_width")
                handle = screen.query_one(f"#personas-{name}-rail-handle")
                for rule in ("width", "min_width", "max_width"):
                    assert not handle.styles._inline_styles.has_rule(rule)
            action = screen.query_one("#personas-card-conversations", Button)
            action.scroll_visible(immediate=True)
            await pilot.pause()
            hit, _ = screen.get_widget_at(*action.content_region.center)
            assert hit is action
            assert await pilot.click(action)
            await pilot.pause()
            await screen.conversations.open_conversation("conv-1")
            await app.workers.wait_for_complete()
            await pilot.pause()
            back = screen.query_one("#personas-conversation-back", Button)
            hit, _ = screen.get_widget_at(*back.content_region.center)
            assert hit is back

    @pytest.mark.parametrize("size", ((52, 20), (120, 50)))
    async def test_task_31243_real_pilot_preview_back_and_focus_evidence(
        self, mock_app_instance, stub_characters, stub_conversations, size
    ):
        """Exercise production widgets at the two task-mandated terminal sizes."""

        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test(size=size) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            if size[0] <= 60:
                card_action = screen.query_one("#personas-card-conversations", Button)
                assert str(card_action.label) == "Conversations (1)"
                screen.query_one("#personas-library-rows").focus()
                for _ in range(40):
                    if pilot.app.focused is card_action:
                        break
                    await pilot.press("tab")
                assert pilot.app.focused is card_action
                await pilot.press("enter")
                conversation_list = screen.query_one(
                    "#personas-conversations-list", ListView
                )
                await pilot.pause()
                assert pilot.app.focused is conversation_list
                conversation_list.index = 0
                await pilot.press("enter")
            else:
                await pilot.click("#personas-conversation-row-conv-1")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.query_one("#personas-conversation-transcript-view").display

            painted = "\n".join(
                strip.text for strip in screen._compositor.render_strips()
            )
            assert "Back to conversations" in painted, painted
            assert "Hello there" in painted, painted
            assert "Send transcript to Console draft" in painted, painted
            assert "Open in Library" in painted, painted
            if size[0] <= 60:
                send = screen.query_one(
                    "#personas-conversation-continue-console", Button
                )
                send_line = painted.splitlines()[send.content_region.y]
                fragment_x = send_line.find(" In")
                if fragment_x >= 0:
                    owner, _ = screen.get_widget_at(
                        fragment_x + 1, send.content_region.y
                    )
                    pytest.fail(
                        f"Orphaned compact paint: {owner!r}; ancestors={list(owner.ancestors)!r}; line={send_line!r}"
                    )
                assert (
                    sum(
                        screen.query_one(selector).display
                        for selector in (
                            "#personas-library-pane",
                            "#personas-work-area",
                            "#personas-inspector-pane",
                        )
                    )
                    == 1
                )
            back = screen.query_one("#personas-conversation-back", Button)
            assert back.content_region.width >= len(str(back.label))
            hit, _ = screen.get_widget_at(*back.content_region.center)
            assert hit is back

            qa_root = os.environ.get("TASK_31243_QA_DIR")
            if qa_root:
                pilot.app.save_screenshot(
                    filename=f"roleplay-preview-{size[0]}x{size[1]}.svg",
                    path=qa_root,
                )

            await pilot.click("#personas-conversation-back")
            await pilot.pause()
            conversation_list = screen.query_one(
                "#personas-conversations-list", ListView
            )
            assert pilot.app.focused is conversation_list, (
                conversation_list.display,
                conversation_list.region,
                conversation_list.can_focus,
                screen._compact_active_pane,
            )

    @pytest.mark.parametrize("size", ((80, 24), (160, 50)), ids=("compact", "standard"))
    async def test_conversation_actions_fit_production_css(
        self, mock_app_instance, stub_characters, stub_conversations, size
    ):
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test(size=size) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await screen.conversations.open_conversation("conv-1")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            actions = screen.query_one("#personas-conversation-actions")
            for button in actions.query(Button):
                assert button.region.x >= actions.content_region.x
                assert button.region.right <= actions.content_region.right
                assert button.region.y >= actions.content_region.y
                assert button.region.bottom <= actions.content_region.bottom
            assert screen.query_one("#personas-transcript-scroll").region.height > 0

            resume = screen.query_one("#personas-conversation-resume", Button)
            send = screen.query_one("#personas-conversation-continue-console", Button)
            navigation = screen.query_one("#personas-conversation-navigation-actions")
            back = screen.query_one("#personas-conversation-back", Button)
            library = screen.query_one("#personas-conversation-open-library", Button)
            assert [
                resume.region.height,
                send.region.height,
                navigation.region.height,
                back.region.height,
                library.region.height,
            ] == [3, 3, 3, 3, 3]
            assert send.region.y - resume.region.y == 3
            assert navigation.region.y - send.region.y == 3
            assert back.region.y == navigation.region.y == library.region.y

    async def test_conversation_preview_f6_lands_on_the_transcript_and_tab_reaches_its_actions(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Frame slice B3 (spec I2, R12): F6 never lands on Resume chat, whose
        Enter leaves Roleplay (dev's F6 did); the transcript's scroll is the
        work pane's stop, and Shift+Tab still reaches every transcript action
        in order."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            screen.query_one("#personas-library-rows").focus()
            await pilot.press("f6")
            await pilot.pause()
            assert pilot.app.focused.id == "personas-transcript-scroll"
            expected = (
                "personas-conversation-open-library",
                "personas-conversation-back",
                "personas-conversation-continue-console",
                "personas-conversation-resume",
            )
            for focus_id in expected:
                await pilot.press("shift+tab")
                await pilot.pause()
                assert pilot.app.focused.id == focus_id

    async def test_conversation_resume_posts_normalized_id_only(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        callbacks = []
        app = _NavCaptureApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            screen.conversations._open_conversation_id = "  conv-1  "
            monkeypatch.setattr(
                screen,
                "set_timer",
                lambda _delay, callback, **_kwargs: callbacks.append(callback),
            )
            screen.conversations.resume_in_console()
            await pilot.pause()
            resume = screen.query_one("#personas-conversation-resume", Button)
            assert resume.disabled is True
            assert str(resume.label) == "Opening Console…"
            assert app.nav_routes == [TAB_CHAT]
            assert app.nav_contexts == [
                {CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-1"}
            ]
            app.open_chat_with_handoff.assert_not_called()

            assert len(callbacks) == 1
            callbacks[0]()
            assert resume.disabled is False
            assert str(resume.label) == "Resume chat"

    async def test_deep_link_query_synchronizes_visible_search_without_event(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(120, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            searched = AsyncMock()
            monkeypatch.setattr(screen.conversations, "search_conversations", searched)

            screen.conversations.synchronize_deep_link_query("case file")
            await pilot.pause()

            assert (
                screen.query_one("#personas-conversations-search", Input).value
                == "case file"
            )
            searched.assert_not_awaited()

    def test_conversation_search_handler_debounces_rapid_changes(self):
        """A burst of conversation-search messages dispatches exactly one search.

        Hermetic twin of the library-search debounce test: it drives the REAL
        screen handler bodies (handler, cancel, dispatch) against a minimal
        receiver -- the same fake-receiver shape the Library media tests use
        for controller handlers -- because the mounted personas harness is
        environmentally unavailable on this branch (the suite-ordering
        RecoveryRequired setup artifact fails every mounted
        TestConversationsPanel test identically on the base commit).
        """
        from types import MethodType

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            ConversationSearchChanged,
        )

        PersonasScreen = personas_screen_module.PersonasScreen

        class _FakeTimer:
            def __init__(self, delay: float, callback) -> None:
                self.delay = delay
                self.callback = callback
                self.active = True

            def stop(self) -> None:
                self.active = False

            def fire(self) -> None:
                if self.active:
                    self.callback()

        class _ConversationSearchScreenFake:
            def __init__(self) -> None:
                self.state = SimpleNamespace(
                    active_mode="characters",
                    runtime_source="local",
                    selected_entity_kind="character",
                )
                self.conversations = SimpleNamespace(
                    search_conversations=AsyncMock()
                )
                self.timers: list = []
                self._conversation_search_debounce_timer = None
                self._cancel_conversation_search_debounce = MethodType(
                    PersonasScreen._cancel_conversation_search_debounce, self
                )
                self._start_debounced_conversation_search = MethodType(
                    PersonasScreen._start_debounced_conversation_search, self
                )

            def set_timer(self, delay: float, callback) -> _FakeTimer:
                timer = _FakeTimer(delay, callback)
                self.timers.append(timer)
                return timer

            def run_worker(self, coro, **_kwargs) -> None:
                asyncio.run(coro)

        fake = _ConversationSearchScreenFake()

        def _deliver(query: str) -> None:
            message = ConversationSearchChanged(query)
            result = PersonasScreen._handle_conversation_search_changed(
                fake, message
            )
            if asyncio.iscoroutine(result):
                # Pre-debounce shape: the handler dispatched inline.
                asyncio.run(result)

        for value in ("c", "ca", "cas", "case", "case file"):
            _deliver(value)

        # The burst itself dispatches nothing.
        fake.conversations.search_conversations.assert_not_awaited()

        # Five keystrokes re-armed five timers at the debounce delay; the
        # first four were stopped in favour of the newest (last value wins).
        expected_delay = (
            personas_screen_module.PERSONAS_CONVERSATION_SEARCH_DEBOUNCE_SECONDS
        )
        assert [timer.delay for timer in fake.timers] == [expected_delay] * 5
        assert [timer.active for timer in fake.timers] == [
            False,
            False,
            False,
            False,
            True,
        ]

        # Firing the whole burst -- stale timers included -- dispatches
        # exactly one search, for the final query.
        for timer in fake.timers:
            timer.fire()
        fake.conversations.search_conversations.assert_awaited_once_with(
            "case file"
        )

        # The dispatch guard still applies when the timer fires outside the
        # characters/local/character state.
        fake.state.active_mode = "personas"
        _deliver("ignored")
        fake.timers[-1].fire()
        fake.conversations.search_conversations.assert_awaited_once_with(
            "case file"
        )

        # Unmount cleanup: cancel stops a pending timer dead.
        fake._conversation_search_debounce_timer = fake.timers[-1]
        fake._cancel_conversation_search_debounce()
        assert fake.timers[-1].active is False
        assert fake._conversation_search_debounce_timer is None

    @pytest.mark.parametrize("size", ((52, 20), (120, 50)))
    async def test_rejected_deep_link_is_visible_and_retries_same_immutable_link(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
        size,
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=size) as pilot:
            screen = await self._select_first_character(pilot)
            authority = {"value": "other"}
            db = SimpleNamespace(
                get_local_authority_id=lambda: authority["value"],
                get_character_card_by_id=lambda _character_id: {
                    "id": 1,
                    "name": "Detective Sam",
                },
            )
            monkeypatch.setattr(screen, "_character_db", lambda: db)
            link = RoleplayCharacterConversationLink(
                ResolvedLocalCharacterKey("wanted", 1), query="case"
            )
            screen._pending_character_conversation_link = link

            outcome = await screen._apply_pending_character_conversation_link()
            await pilot.pause()

            assert outcome is CharacterConversationLinkOutcome.REJECTED
            assert screen._pending_character_conversation_link is link
            assert screen.query_one("#personas-character-link-recovery").display
            retry = screen.query_one("#personas-character-link-retry", Button)
            assert retry.region.height > 0
            authority["value"] = "wanted"
            assert (
                await screen._apply_pending_character_conversation_link()
                is CharacterConversationLinkOutcome.APPLIED
            )
            assert screen._pending_character_conversation_link is None
            assert screen.conversations._conversation_query == "case"

    async def test_deferred_deep_link_rolls_back_staged_selection_and_can_retry(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(120, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            before = replace(screen.state)
            db = SimpleNamespace(
                get_local_authority_id=lambda: "wanted",
                get_character_card_by_id=lambda _character_id: {
                    "id": 2,
                    "name": "Lab Assistant",
                },
            )
            monkeypatch.setattr(screen, "_character_db", lambda: db)
            original_select = screen._select_character

            async def staged_failure(character_id, name):
                screen.state.select_entity(
                    entity_kind="character",
                    entity_id=character_id,
                    entity_name=name,
                )
                raise RuntimeError("render failed")

            monkeypatch.setattr(screen, "_select_character", staged_failure)
            link = RoleplayCharacterConversationLink(
                ResolvedLocalCharacterKey("wanted", 2), query="case"
            )
            screen._pending_character_conversation_link = link

            outcome = await screen._apply_pending_character_conversation_link()

            assert outcome is CharacterConversationLinkOutcome.DEFERRED
            assert screen._pending_character_conversation_link is link
            assert asdict(screen.state) == asdict(before)
            assert screen.query_one("#personas-character-link-recovery").display
            assert screen.query_one("#personas-character-link-retry", Button)
            monkeypatch.setattr(screen, "_select_character", original_select)
            assert (
                await screen._apply_pending_character_conversation_link()
                is CharacterConversationLinkOutcome.APPLIED
            )
            assert screen._pending_character_conversation_link is None

    async def test_mounted_roleplay_escape_cancels_before_console_commit(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = _RoleplayActivationApp(mock_app_instance)
        async with app.run_test(size=(120, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            target = LocalCharacterConversationTarget(
                ResolvedLocalCharacterKey("authority", 1), "conv-1"
            )
            request = CharacterConversationActivationRequest(target, "authority", 4)
            screen.conversations._conversation_activation_requests["conv-1"] = request

            await pilot.click("#personas-conversation-resume")
            await app.activation_started.wait()
            resume = screen.query_one("#personas-conversation-resume", Button)
            assert str(resume.label) == "Opening…"
            assert app.screen is screen
            await pilot.press("escape")
            app.activation_release.set()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert app.screen is screen
            assert str(resume.label) == "Retry"
            assert app.activation_requests == [request]

    @staticmethod
    def _bind_resume_request(screen) -> CharacterConversationActivationRequest:
        """Give conv-1's row the typed request the stub database cannot build."""
        request = CharacterConversationActivationRequest(
            LocalCharacterConversationTarget(
                ResolvedLocalCharacterKey("authority", 1), "conv-1"
            ),
            "authority",
            4,
        )
        screen.conversations._conversation_activation_requests["conv-1"] = request
        return request

    @pytest.mark.parametrize("layout", ("wide", "inspector_collapsed", "compact"))
    async def test_resume_failed_after_finishing_returns_to_a_list_that_can_retry(
        self, mock_app_instance, stub_characters, stub_conversations, layout
    ):
        """An open rolled back after commit must not strand "Finishing…"."""
        app = _RoleplayActivationApp(mock_app_instance)
        app.activation_release.set()
        size = (52, 20) if layout == "compact" else (120, 50)
        async with app.run_test(size=size) as pilot:
            screen = await self._select_first_character(pilot)
            resume = screen.query_one("#personas-conversation-resume", Button)
            listing = screen.query_one("#personas-conversations-list", ListView)
            if layout == "compact":
                screen._compact_active_pane = "inspector"
                screen._sync_personas_rails()
            listing.focus()
            listing.index = 0
            await pilot.pause()

            for attempts in (1, 2):
                await pilot.press("enter")
                await wait_until(pilot, lambda: resume.region)
                assert str(resume.label) == "Resume chat"
                request = self._bind_resume_request(screen)
                if layout == "inspector_collapsed":
                    screen.query_one("#personas-inspector-rail-collapse").press()
                    await wait_until(pilot, lambda: not listing.region)

                # Pressed, not clicked: the pane may still be moving.
                resume.press()
                await wait_until(
                    pilot,
                    lambda: (
                        len(app.activation_requests) == attempts
                        and not resume.region
                        and listing.region
                        and screen.conversations._conversation_list_phase == "ready"
                        and listing.highlighted_child is not None
                    ),
                )

                assert app.activation_requests == [request] * attempts
                assert listing.has_focus
                assert (
                    listing.highlighted_child.id == "personas-conversation-row-conv-1"
                )

    @pytest.mark.parametrize(
        "moved_to",
        (
            "new_character",
            "edit_character",
            "other_chat",
            "library_search",
            "conversation_list",
        ),
    )
    async def test_resume_failure_leaves_what_the_user_moved_on_to(
        self, mock_app_instance, stub_characters, stub_conversations, moved_to
    ):
        """A late failure must not take the screen or focus from the user."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            ConversationRowSelected,
            EditCharacterRequested,
        )

        stub_conversations.replace_pages(
            [_conversation_record(1), _conversation_record(2)]
        )
        app = _RoleplayActivationApp(mock_app_instance)
        async with app.run_test(size=(120, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            resume = screen.query_one("#personas-conversation-resume", Button)
            await wait_until(pilot, lambda: resume.region)
            self._bind_resume_request(screen)
            resume.press()
            await app.activation_started.wait()

            toasts: list[str] = []
            app.notify = lambda message, **_kwargs: toasts.append(str(message))
            if moved_to == "new_character":
                await screen._begin_create_character()
            elif moved_to == "edit_character":
                screen.query_one("#personas-conversation-back", Button).press()
                await wait_until(pilot, lambda: not resume.region)
                screen.post_message(EditCharacterRequested("1"))
                await wait_until(pilot, lambda: screen._edit_mode == "edit")
                editor = screen.query_one("#ccp-character-editor-view")
                editor.query(Input).first().focus()
                await wait_until(pilot, lambda: editor.has_focus_within)
            elif moved_to == "library_search":
                search = screen.query_one("#personas-library-search", Input)
                search.focus()
                await wait_until(pilot, lambda: search.has_focus)
            elif moved_to == "conversation_list":
                screen.query_one("#personas-conversation-back", Button).press()
                await wait_until(pilot, lambda: not resume.region)
            else:
                screen.post_message(ConversationRowSelected("conv-2"))
                await wait_until(
                    pilot,
                    lambda: screen.conversations._loaded_conversation_id == "conv-2",
                )
            app.activation_release.set()
            await wait_until(
                pilot,
                lambda: (
                    toasts and screen.conversations._conversation_list_phase == "ready"
                ),
            )
            await pilot.pause()

            # Neither other_chat nor new_character has conv-1's list to return to.
            refreshed = moved_to not in ("other_chat", "new_character")
            assert toasts == [
                "Case 1: The conversation could not be opened. "
                + (
                    "The list was refreshed; open it again to retry."
                    if refreshed
                    else "Retry."
                )
            ]
            if moved_to == "edit_character":
                assert editor.region
                assert editor.has_focus_within
            elif moved_to == "library_search":
                assert not resume.region
                assert search.has_focus
            elif moved_to == "conversation_list":
                listing = screen.query_one("#personas-conversations-list", ListView)
                await wait_until(pilot, lambda: listing.highlighted_child is not None)
                assert listing.has_focus
                assert (
                    listing.highlighted_child.id == "personas-conversation-row-conv-1"
                )
            elif moved_to == "new_character":
                assert screen.query_one("#ccp-character-editor-view").region
            else:
                assert screen.conversations._open_conversation_id == "conv-2"
                assert resume.region
                assert str(resume.label) == "Resume chat"
                assert resume.disabled is False

    @pytest.mark.parametrize("leave_by", ("back", "failed_open", "other_character"))
    async def test_opening_a_chat_drops_a_search_still_waiting_to_start(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
        leave_by,
    ):
        """The debounced search must not close the chat, and runs on leaving it."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            ConversationRowSelected,
        )

        monkeypatch.setattr(
            "tldw_chatbook.UI.Screens.personas_screen."
            "PERSONAS_CONVERSATION_SEARCH_DEBOUNCE_SECONDS",
            60,
        )
        app = _RoleplayActivationApp(mock_app_instance)
        app.activation_release.set()
        async with app.run_test(size=(120, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.query_one("#personas-conversations-search", Input).value = "case"
            await wait_until(
                pilot, lambda: screen._conversation_search_debounce_timer is not None
            )

            with monkeypatch.context() as refused:
                refused.setattr(
                    screen,
                    "_character_db",
                    lambda: SimpleNamespace(get_local_authority_id=lambda: "authority"),
                )
                await screen.conversations.open_conversation("conv-1")
            assert screen.conversations._open_conversation_id is None
            assert screen._conversation_search_debounce_timer is not None

            screen.post_message(ConversationRowSelected("conv-1"))
            resume = screen.query_one("#personas-conversation-resume", Button)
            await wait_until(pilot, lambda: resume.region)

            assert screen._conversation_search_debounce_timer is None

            if leave_by == "back":
                screen.query_one("#personas-conversation-back", Button).press()
            elif leave_by == "failed_open":
                self._bind_resume_request(screen)
                resume.press()
            else:
                await select_roleplay_item(pilot, screen, "character:2", via="enter")
            await wait_until(
                pilot,
                lambda: (
                    screen.conversations._conversation_query == "case"
                    and screen.conversations._conversation_list_phase == "ready"
                ),
            )
            if leave_by == "failed_open":
                listing = screen.query_one("#personas-conversations-list", ListView)
                await wait_until(pilot, lambda: listing.highlighted_child is not None)

    async def test_searching_conversations_closes_the_open_preview(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """New results close the open chat, so its buttons must go with it."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(120, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            resume = screen.query_one("#personas-conversation-resume", Button)
            assert resume.region
            search = screen.query_one("#personas-conversations-search", Input)
            search.focus()

            await screen.conversations.search_conversations("case")
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert not resume.region
            assert screen.query_one("#ccp-character-card-view").region
            assert search.has_focus

    async def test_resume_exception_releases_exact_attempt_and_offers_retry(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = _RaisingRoleplayActivationApp(mock_app_instance)
        async with app.run_test(size=(120, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            request = CharacterConversationActivationRequest(
                LocalCharacterConversationTarget(
                    ResolvedLocalCharacterKey("authority", 1), "conv-1"
                ),
                "authority",
                4,
            )
            screen.conversations._conversation_activation_requests["conv-1"] = request

            await pilot.click("#personas-conversation-resume")
            await app.workers.wait_for_complete()
            await pilot.pause()

            resume = screen.query_one("#personas-conversation-resume", Button)
            assert str(resume.label) == "Retry"
            assert resume.disabled is False
            assert screen.conversations._resume_cancellation is None
            assert screen.conversations._resume_in_flight_attempts == {}

    async def test_conversation_resume_reselection_keeps_same_target_single_flight(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        stub_conversations.replace_pages(
            [
                _conversation_record(1, title="First case"),
                _conversation_record(2, title="Second case"),
            ]
        )
        callbacks = []
        app = _StyledNavCaptureApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            monkeypatch.setattr(
                screen,
                "set_timer",
                lambda _delay, callback, **_kwargs: callbacks.append(callback),
            )

            await pilot.click("#personas-conversation-row-conv-1")
            await pilot.app.workers.wait_for_complete()
            await pilot.click("#personas-conversation-resume")
            await pilot.pause()
            assert app.nav_contexts == [
                {CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-1"}
            ]

            await pilot.click("#personas-conversation-row-conv-1")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            resume = screen.query_one("#personas-conversation-resume", Button)
            assert resume.disabled is True
            assert str(resume.label) == "Opening Console…"
            await pilot.click("#personas-conversation-resume")
            await pilot.pause()
            assert app.nav_contexts == [
                {CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-1"}
            ]

            await pilot.click("#personas-conversation-row-conv-2")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert resume.disabled is False
            await pilot.click("#personas-conversation-resume")
            await pilot.pause()
            assert app.nav_contexts == [
                {CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-1"},
                {CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-2"},
            ]

            assert len(callbacks) == 2
            callbacks[0]()
            assert resume.disabled is True
            assert str(resume.label) == "Opening Console…"
            callbacks[1]()
            assert resume.disabled is False
            assert str(resume.label) == "Resume chat"

    async def test_conversation_resume_single_flight_survives_browsing_away_and_back(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        stub_conversations.replace_pages(
            [
                _conversation_record(1, title="First case"),
                _conversation_record(2, title="Second case"),
            ]
        )
        callbacks = []
        app = _StyledNavCaptureApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            monkeypatch.setattr(
                screen,
                "set_timer",
                lambda _delay, callback, **_kwargs: callbacks.append(callback),
            )

            await pilot.click("#personas-conversation-row-conv-1")
            await pilot.app.workers.wait_for_complete()
            await pilot.click("#personas-conversation-resume")
            await pilot.pause()

            await pilot.click("#personas-conversation-row-conv-2")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            resume = screen.query_one("#personas-conversation-resume", Button)
            assert resume.disabled is False

            await pilot.click("#personas-conversation-row-conv-1")
            await pilot.app.workers.wait_for_complete()
            await pilot.click("#personas-conversation-resume")
            await pilot.pause()
            assert app.nav_contexts == [
                {CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-1"}
            ]
            assert len(callbacks) == 1
            assert resume.disabled is True
            assert str(resume.label) == "Opening Console…"

    async def test_conversation_stale_same_target_fallback_keeps_new_attempt_busy(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        callbacks = []
        app = _StyledNavCaptureApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            monkeypatch.setattr(
                screen,
                "set_timer",
                lambda _delay, callback, **_kwargs: callbacks.append(callback),
            )
            resume = screen.query_one("#personas-conversation-resume", Button)

            resume.press()
            await pilot.pause()
            assert len(callbacks) == 1
            callbacks[0]()
            assert resume.disabled is False
            await pilot.pause()

            resume.press()
            await pilot.pause()
            assert len(callbacks) == 2
            callbacks[0]()
            assert resume.disabled is True
            assert str(resume.label) == "Opening Console…"
            callbacks[1]()
            assert resume.disabled is False
            assert str(resume.label) == "Resume chat"

    async def test_conversation_resume_stale_row_stays_in_roleplay_with_exact_copy(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        notifications: list[str] = []
        app = _NavCaptureApp(mock_app_instance)
        app.notify = lambda message, **kwargs: notifications.append(str(message))
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            screen.conversations._conversation_rows = {}
            screen.conversations.resume_in_console()
            await pilot.pause()
        assert app.nav_routes == []
        assert notifications == [
            "This conversation is no longer available. Refresh conversations and "
            "try again."
        ]

    async def test_conversation_disabled_resume_busy_label_meets_contrast_floor(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test(size=(80, 24)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await screen.conversations.open_conversation("conv-1")
            await pilot.app.workers.wait_for_complete()
            resume = screen.query_one("#personas-conversation-resume", Button)
            resume.label = "Opening Console…"
            resume.disabled = True
            await pilot.pause()
            assert resume.styles.opacity == 1.0
            style = _painted_style_of_text(app, resume.region, "Opening Console…")
            assert style is not None
            assert style.color is not None and style.bgcolor is not None
            assert _contrast_ratio(style.color, style.bgcolor) >= 3.0

    async def test_continue_in_console_stages_payload(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        async with app.run_test(size=(160, 50)) as pilot:
            await self._open_conversation(pilot)
            await pilot.click("#personas-conversation-continue-console")
            await pilot.pause()
        app.open_chat_with_handoff.assert_called_once()
        payload = app.open_chat_with_handoff.call_args.args[0]
        assert payload.source == "personas"
        assert payload.item_type == "character-conversation"
        assert payload.metadata["conversation_id"] == "conv-1"
        assert payload.metadata["selected_kind"] == "character"
        assert payload.metadata["selected_record_id"] == "1"
        assert "Detective Sam" in payload.title
        assert "First case" in payload.title
        assert "Greetings, detective." in payload.body

    async def test_open_in_library_navigates(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = _NavCaptureApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            await self._open_conversation(pilot)
            await pilot.click("#personas-conversation-open-library")
            await pilot.pause()
            assert app.nav_routes == [TAB_LIBRARY]
            assert app.nav_contexts == [
                {
                    LIBRARY_NAV_CONTEXT_MODE: LIBRARY_MODE_CONVERSATIONS,
                    LIBRARY_NAV_CONTEXT_CONVERSATION_ID: "conv-1",
                }
            ]

    async def test_open_in_library_requires_open_conversation(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        notifications: list[tuple[str, str]] = []
        app = _NavCaptureApp(mock_app_instance)
        app.notify = lambda message, severity="information", **kwargs: (
            notifications.append((str(message), severity))
        )
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            screen.conversations.open_in_library()
            await pilot.pause()

        assert app.nav_routes == []
        assert any(
            "Open a conversation" in message and severity == "warning"
            for message, severity in notifications
        )

    async def test_stale_conversation_view_is_skipped(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """A view continuation for a superseded conversation id is dropped."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            assert screen.conversations._open_conversation_id == "conv-1"
            await screen.conversations.show_conversation_view(
                "conv-stale",
                [{"role": "user", "content": "stale"}],
                "stale",
                False,
                object(),
            )
            await pilot.pause()
            assert screen.conversations._loaded_conversation_id == "conv-1"
            assert screen.conversations._open_conversation_transcript != "stale"

    async def test_long_transcript_sets_body_truncated(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        monkeypatch.setattr(
            conversations_controller_module,
            "retrieve_conversation_messages_for_ui",
            lambda db, conversation_id, character_name, user_name, **kwargs: [
                ("u" * 500, "b" * 500) for _ in range(20)
            ],
        )
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        async with app.run_test(size=(160, 50)) as pilot:
            await self._open_conversation(pilot)
            await pilot.click("#personas-conversation-continue-console")
            await pilot.pause()
        app.open_chat_with_handoff.assert_called_once()
        payload = app.open_chat_with_handoff.call_args.args[0]
        assert payload.body_truncated is True
        assert (
            len(payload.body)
            <= conversations_controller_module._HANDOFF_TRANSCRIPT_CHAR_LIMIT
        )
        assert payload.source_id == "conv-1"

    async def test_continue_blocked_while_loading(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Send to Console draft refuses to stage a transcript still in flight."""
        notifications: list[tuple[str, str]] = []
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        app.notify = lambda message, severity="information", **kwargs: (
            notifications.append((str(message), severity))
        )
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            screen.conversations._open_conversation_id = "conv-2"
            screen.conversations._loaded_conversation_id = "conv-1"
            await pilot.click("#personas-conversation-continue-console")
            await pilot.pause()
        app.open_chat_with_handoff.assert_not_called()
        assert any(
            "still loading" in message and severity == "warning"
            for message, severity in notifications
        )

    async def test_continue_blocked_during_same_conversation_reload(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        """Re-selecting the same conversation clears loaded state so Continue is blocked
        until the reload worker delivers its results.

        Regression: open_conversation() previously only reset _open_conversation_transcript
        but left _loaded_conversation_id and _open_conversation_truncated intact.  That meant
        the guard in continue_in_console() saw _loaded_conversation_id ==
        _open_conversation_id immediately after the reload started and would stage an empty
        body with a stale truncation flag.
        """
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            ConversationRowSelected as _CRS,
        )

        notifications: list[tuple[str, str]] = []
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        app.notify = lambda message, severity="information", **kwargs: (
            notifications.append((str(message), severity))
        )

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._open_conversation(pilot)
            # conv-1 is fully loaded at this point.
            assert screen.conversations._loaded_conversation_id == "conv-1"
            assert screen.conversations._open_conversation_transcript != ""

            # Stub the worker entry so it never calls show_conversation_view,
            # thus simulating an in-flight reload whose result hasn't arrived
            # yet. We patch on the controller instance so subsequent calls
            # within this test are bypassed.
            screen.conversations.load_conversation_messages = lambda *args, **kwargs: (
                None
            )

            # Re-select the same conversation by posting the message directly to the
            # screen — this exercises _handle_conversation_row_selected →
            # open_conversation() without relying on the inspector-pane button being
            # click-reachable while the conversation view is displayed on top.
            screen.post_message(_CRS("conv-1"))
            await pilot.pause()

            # open_conversation() should have cleared _loaded_conversation_id.
            assert screen.conversations._loaded_conversation_id is None, (
                "open_conversation() must reset _loaded_conversation_id so that "
                "re-selecting the same conversation doesn't bypass the "
                "still-loading guard"
            )

            # Try to continue — the reload is in flight so it must be blocked.
            await pilot.click("#personas-conversation-continue-console")
            await pilot.pause()

        app.open_chat_with_handoff.assert_not_called()
        assert any(
            "still loading" in message and severity == "warning"
            for message, severity in notifications
        ), f"Expected 'still loading' warning; got: {notifications}"

    async def test_profile_selection_shows_no_conversations(
        self, mock_app_instance, stub_characters, stub_conversations, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            assert len(screen.query(".personas-conversation-row")) == 1
            await pilot.click("#personas-mode-personas")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "persona:p-1", via="click"
            )
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.state.selected_entity_kind == "persona"
            assert list(screen.query(".personas-conversation-row")) == []


class TestConsoleActions:
    """Send to Console draft and Chat now from the inspector (Task 12, F-032)."""

    @pytest.fixture
    def stub_conversations(self, monkeypatch):
        monkeypatch.setattr(
            "tldw_chatbook.UI.Screens.personas_screen.PersonasScreen._character_db", lambda _self: object()
        )
        _install_conversation_db(
            monkeypatch, [_conversation_record(1, title="First case")]
        )
        monkeypatch.setattr(
            conversations_controller_module,
            "retrieve_conversation_messages_for_ui",
            lambda db, conversation_id, character_name, user_name, **kwargs: [
                ("Hello there", "Greetings, detective."),
            ],
        )

    async def _select_first_character(self, pilot):
        screen = await _mounted(pilot)
        await pilot.pause()
        await select_roleplay_item(pilot, pilot.app.screen, "character:1", via="click")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        return screen

    async def _select_profile(self, pilot):
        screen = await _mounted(pilot)
        await pilot.pause()
        await pilot.click("#personas-mode-personas")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await select_roleplay_item(pilot, pilot.app.screen, "persona:p-1", via="click")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        return screen

    async def test_attach_stages_selected_character_payload(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.query_one("#personas-attach-to-console", Button).press()
            await pilot.pause()
        app.open_chat_with_handoff.assert_called_once()
        payload = app.open_chat_with_handoff.call_args.args[0]
        assert payload.source == "personas"
        assert payload.runtime_backend == "local"
        assert payload.source_owner == "local"
        assert payload.source_selector_state == "local"
        assert payload.metadata["selected_kind"] == "character"
        assert payload.metadata["selected_record_id"] == "1"
        assert payload.metadata["selected_target_id"] == "local:character:1"
        assert payload.metadata["backend"] == "local"
        assert "Detective Sam" in payload.title
        assert "Noir detective" in payload.body
        assert "Detective Sam" in payload.suggested_prompt

    async def test_attach_blocked_without_selection(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        # No-selection requires an empty library now: F-031 auto-selects the
        # first row on a fresh mount when rows exist.
        monkeypatch.setattr(
            character_handler_module, "fetch_all_characters", lambda _db: []
        )
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            # The Send-to-Console-draft button's own path (frame slice B3
            # retired the screen-level ctrl+enter that used to reach it).
            await screen._attach_selection_to_console(intent="attach")
            await pilot.pause()
        app.open_chat_with_handoff.assert_not_called()

    async def test_screen_gate_controls_visible_console_actions_after_selection(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            assert (
                screen.query_one("#personas-attach-to-console", Button).disabled
                is False
            )

            screen._console_action_allowed = lambda: False
            screen._console_action_block_reason = lambda: "prompts are not attachable"
            screen._sync_title_and_console_actions()
            await pilot.pause()

            assert (
                screen.query_one("#personas-attach-to-console", Button).disabled is True
            )
            assert screen.query_one("#personas-start-chat", Button).disabled is True
            assert (
                "Chat now and Send to Console draft blocked: prompts are not attachable"
                in str(
                    screen.query_one("#personas-readiness-console", Static).renderable
                )
            )

    async def test_readiness_surfaces_reflect_unready_character_provider(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Task-440: honest readiness copy when the handoff provider is unready.

        The configured chat_defaults provider (which a fresh Chat-now
        Console session resolves - the native Console never reads
        character_defaults) has no API key - the handoff send would fail, so
        neither readiness surface may claim things are ready. Per-intent gating
        (task-523): Chat now is DISABLED (it needs an immediate reply) while
        Send to Console draft stays enabled (it stages context; the reply is
        deferred).
        """
        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
        }
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)

            readiness_text = str(
                screen.query_one("#personas-readiness-console", Static).renderable
            )
            assert readiness_text != "Ready to chat in Console."
            assert readiness_text.startswith("Chat now blocked:")
            assert "anthropic" in readiness_text.lower()
            assert (
                "api key" in readiness_text.lower()
                or "api_settings" in readiness_text.lower()
            )
            # Per-intent gating (task-523): an unready handoff provider blocks
            # Chat now (it needs an immediate reply) but NOT Send to Console
            # draft (it only stages context; the reply is deferred). The user
            # can still stage the card and fix the provider before sending.
            assert screen.query_one("#personas-start-chat", Button).disabled is True
            assert (
                screen.query_one("#personas-attach-to-console", Button).disabled
                is False
            )

            header_status = str(
                screen.query_one(
                    "#personas-header #workbench-header-status", Static
                ).renderable
            )
            assert header_status == "Local"  # never "Ready" (B1, RP-067)
            assert screen.query_one("#personas-header-blocked").display is True

    async def test_readiness_surfaces_stay_ready_with_a_configured_provider(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Provider ready -> "Ready to chat in Console."; the header shows no
        block chip and its status stays the data source (B1: never "Ready")."""
        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "api_settings": {"anthropic": {"api_key": "unit-test-placeholder-key"}},
        }
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)

            assert "Ready to chat in Console." in str(
                screen.query_one("#personas-readiness-console", Static).renderable
            )
            assert (
                str(
                    screen.query_one(
                        "#personas-header #workbench-header-status", Static
                    ).renderable
                )
                == "Local"
            )
            assert screen.query_one("#personas-header-blocked").display is False
            assert (
                screen.query_one("#personas-attach-to-console", Button).disabled
                is False
            )
            assert screen.query_one("#personas-start-chat", Button).disabled is False

    async def test_readiness_blocked_when_handoff_provider_unready_despite_ready_character_provider(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Task-440 review: readiness mirrors the Chat-now HANDOFF resolution.

        Send to Console draft/Chat now create a fresh native-Console session
        resolved from
        chat_defaults (chat_screen._start_character_console_session ->
        _default_console_session_settings); the native Console never reads
        character_defaults. Shipped-defaults failure shape: only an Anthropic
        key configured (character_defaults=anthropic READY) while
        chat_defaults points at OpenAI (UNREADY) - the real handoff send
        would fail, so neither surface may claim ready. A
        character_defaults-first readiness short-circuits ready here, which
        is exactly the dishonesty under review.
        """
        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "openai", "model": "gpt-4o"},
            "api_settings": {"anthropic": {"api_key": "unit-test-placeholder-key"}},
        }
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)

            readiness_text = str(
                screen.query_one("#personas-readiness-console", Static).renderable
            )
            assert readiness_text != "Ready to chat in Console."
            assert readiness_text.startswith("Chat now blocked:")
            assert "openai" in readiness_text.lower()
            assert (
                str(
                    screen.query_one(
                        "#personas-header #workbench-header-status", Static
                    ).renderable
                )
                == "Local"
            )
            assert screen.query_one("#personas-header-blocked").display is True
            # Per-intent gating (task-523): Chat now disabled, Send to Console
            # draft enabled.
            assert screen.query_one("#personas-start-chat", Button).disabled is True
            assert (
                screen.query_one("#personas-attach-to-console", Button).disabled
                is False
            )

    async def test_readiness_ready_when_handoff_provider_ready_despite_unready_character_provider(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Handoff provider ready => ready surfaces, whatever character_defaults says."""
        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "openai", "model": "gpt-4o"},
            "api_settings": {"openai": {"api_key": "unit-test-placeholder-key"}},
        }
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)

            assert "Ready to chat in Console." in str(
                screen.query_one("#personas-readiness-console", Static).renderable
            )
            assert screen.query_one("#personas-header-blocked").display is False

    async def test_action_gate_precedes_provider_readiness_on_both_surfaces(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Qodo #824-2, re-scoped by Roleplay frame B1 (spec 1.3): the
        inspector speaks for the STAGED item, so with its action gate closed
        (unsaved edits) it shows the ACTION reason and never provider copy.
        The header now speaks for the DESTINATION: its block chip says no chat
        provider is ready whatever is selected, beside the unsaved chip. The
        two no longer conflict -- they answer different questions -- and the
        header never claims "Ready"."""
        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "openai", "model": "gpt-4o"},
        }
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.state.has_unsaved_changes = True
            screen._sync_title_and_console_actions()
            await pilot.pause()

            readiness_text = str(
                screen.query_one("#personas-readiness-console", Static).renderable
            )
            assert readiness_text == "Save or discard your edits to chat in Console."
            assert "openai" not in readiness_text.lower()  # no provider copy
            header_status = str(
                screen.query_one(
                    "#personas-header #workbench-header-status", Static
                ).renderable
            )
            assert header_status == "Local"
            assert screen.query_one("#personas-header-blocked").display is True
            assert screen.query_one("#personas-header-unsaved").display is True

    async def test_selection_pushes_console_gate_before_async_followup(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        """Selection should not render as blocked before follow-up work completes."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            inspector = screen.query_one(PersonasInspectorPane)

            observed_enabled: list[bool] = []
            original_loading = inspector.show_conversations_loading

            async def assert_gate_synced_before_loading(render_attempt=None):
                observed_enabled.append(
                    not screen.query_one("#personas-attach-to-console", Button).disabled
                )
                return await original_loading(render_attempt)

            monkeypatch.setattr(
                inspector,
                "show_conversations_loading",
                assert_gate_synced_before_loading,
            )

            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

        assert observed_enabled == [True]

    async def test_character_save_updates_console_gate_without_detached_reload(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        """Save completion owns presentation without an unfenced reload worker."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()

            load_character = AsyncMock()
            monkeypatch.setattr(
                screen.character_handler, "load_character", load_character
            )

            await screen._ensure_center_view("character-editor")
            await screen._after_character_save("1", "Detective Sam")
            await pilot.pause()

            assert not screen.query_one("#personas-attach-to-console", Button).disabled
            load_character.assert_not_awaited()

    async def test_profile_save_pushes_console_gate_before_row_render(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        stub_scope_service,
        monkeypatch,
    ):
        """Profile save completion should not wait for row rendering to sync gates."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await pilot.click("#personas-mode-personas")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            observed_enabled: list[bool] = []

            async def observe_render_rows():
                observed_enabled.append(
                    not screen.query_one("#personas-attach-to-console", Button).disabled
                )

            monkeypatch.setattr(screen, "_render_profile_rows", observe_render_rows)

            await screen._ensure_center_view("persona-editor")
            await screen._after_profile_save({"id": "p-1", "name": "Archivist"})
            await pilot.pause()

        assert observed_enabled == [True]

    async def test_attach_blocked_with_unsaved_edits(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            EditCharacterRequested,
        )

        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.post_message(EditCharacterRequested("1"))
            await pilot.pause()
            assert screen._edit_mode == "edit"
            # Change-based dirty tracking: make a real edit first.
            from textual.widgets import TextArea

            screen.query_one(
                "#personas-char-editor-description", TextArea
            ).text = "edited"
            await pilot.pause()
            assert screen.state.has_unsaved_changes is True
            # The Send-to-Console-draft button's own path (frame slice B3
            # retired the screen-level ctrl+enter that used to reach it).
            await screen._attach_selection_to_console(intent="attach")
            await pilot.pause()
        app.open_chat_with_handoff.assert_not_called()

    async def test_start_chat_uses_real_mechanism(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Chat now stages a handoff with start_chat intent metadata.

        The legacy CCP route launched a blank tab directly via the main chat
        tab container (`#chat-window` lookup), which is not mounted while a
        destination screen is active; the workbench therefore uses the
        app-level ``open_chat_with_handoff`` API with an intent marker.
        """
        # Chat now needs a ready handoff provider (task-523 per-intent);
        # give a keyless local provider so the button is enabled and the guard
        # passes.
        mock_app_instance.app_config = {
            "chat_defaults": {"provider": "llama_cpp", "model": "local.gguf"},
            "api_settings": {"llama_cpp": {"api_url": "http://127.0.0.1:8181"}},
        }
        mock_app_instance.runtime_backend = "local"
        mock_app_instance.active_server_id = "configured-but-not-selected"
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.query_one("#personas-start-chat", Button).press()
            await pilot.pause()
        app.open_chat_with_handoff.assert_called_once()
        payload = app.open_chat_with_handoff.call_args.args[0]
        assert payload.source == "personas"
        assert payload.runtime_backend == "local"
        assert payload.source_owner == "local"
        assert payload.source_selector_state == "local"
        assert payload.active_server_profile_id is None
        assert payload.metadata["intent"] == "start_chat"
        assert payload.metadata["selected_target_id"] == "local:character:1"
        assert payload.metadata["backend"] == "local"
        assert payload.suggested_prompt == "Respond as Detective Sam."

    async def test_server_start_chat_carries_exact_source_and_active_target(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
    ):
        """Server browsing, detail, preview, and handoff share one proven card."""
        local_card = {
            "id": 1,
            "name": "Local collision",
            "description": "Local-only description",
            "first_message": "Local-only greeting",
        }
        server_row = {
            "id": 1,
            "name": "Remote Elara",
            "description": "Server summary",
        }
        server_card = {
            "id": 1,
            "name": "Remote Elara",
            "description": "Remote authoritative description",
            "first_message": "Remote hello from {{char}}.",
            "system_prompt": "Use the server card.",
        }
        local_list = Mock(return_value=[dict(local_card)])
        local_detail = Mock(return_value=dict(local_card))
        local_page = Mock(return_value=[dict(local_card)])
        local_count = Mock(return_value=1)
        local_conversations = _install_conversation_db(monkeypatch, [])
        local_dictionaries = AsyncMock(return_value={"dictionaries": []})
        local_worldbooks = Mock(return_value=[])
        local_avatar = AsyncMock()
        monkeypatch.setattr(
            character_handler_module,
            "fetch_all_characters",
            local_list,
        )
        monkeypatch.setattr(
            character_handler_module,
            "fetch_character_by_id",
            local_detail,
        )
        monkeypatch.setattr(
            personas_screen_module,
            "get_character_page_for_ui",
            local_page,
        )
        monkeypatch.setattr(
            personas_screen_module,
            "count_character_page",
            local_count,
        )
        monkeypatch.setattr(
            PersonasScreen,
            "_render_inspector_avatar",
            local_avatar,
        )
        monkeypatch.setattr(
            PersonasScreen,
            "_lore_manager",
            lambda self: SimpleNamespace(
                get_world_books_for_character=local_worldbooks
            ),
        )

        row_dto = SimpleNamespace(model_dump=Mock(return_value=dict(server_row)))
        detail_dto = SimpleNamespace(model_dump=Mock(return_value=dict(server_card)))
        scope_service = SimpleNamespace(
            list_characters=AsyncMock(return_value=[row_dto]),
            search_characters=AsyncMock(return_value={"items": [row_dto], "total": 1}),
            get_character=AsyncMock(return_value=detail_dto),
        )
        mock_app_instance.app_config = {
            "chat_defaults": {"provider": "llama_cpp", "model": "local.gguf"},
            "api_settings": {"llama_cpp": {"api_url": "http://127.0.0.1:8181"}},
        }
        mock_app_instance.runtime_backend = "server"
        mock_app_instance.active_server_id = "configured-target-7"
        mock_app_instance.character_persona_scope_service = scope_service
        mock_app_instance.chat_dictionary_scope_service = SimpleNamespace(
            list_character_dictionaries=local_dictionaries
        )
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            # F-031: first-paint auto-select already fetched the mounted row
            # (server detail + card render) once; reset those provenance
            # mocks so the strict assertions below pin only the click-driven
            # selection path they were written for.
            scope_service.get_character.reset_mock()
            detail_dto.model_dump.reset_mock()
            row = item_at(screen, "character:1")
            assert "Remote Elara" in row.name
            assert "Local collision" not in row.name

            screen.state.search_query = "remote"
            await screen._reload_character_page()
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            assert "Remote Elara" in str(
                screen.query_one("#personas-character-card-name", Static).renderable
            )
            assert "Remote authoritative description" in str(
                screen.query_one(
                    "#personas-character-card-description", Static
                ).renderable
            )
            assert "Remote Elara: Remote hello from Remote Elara." in (
                screen.query_one(PersonasPreviewPane).transcript_text()
            )
            assert screen.query_one("#personas-character-attachments").display is False
            assert (
                screen.query_one("#personas-card-edit-character", Button).disabled
                is True
            )
            screen.query_one("#personas-start-chat", Button).press()
            await pilot.pause()

        # B2a (spec 1.5.6 "Server"): windows of 100.
        scope_service.list_characters.assert_awaited_once_with(
            mode="server",
            limit=100,
            offset=0,
        )
        scope_service.search_characters.assert_awaited_once_with(
            "remote",
            mode="server",
            limit=100,
        )
        scope_service.get_character.assert_awaited_once_with(1, mode="server")
        row_dto.model_dump.assert_called_with(mode="json")
        detail_dto.model_dump.assert_called_once_with(mode="json")
        local_list.assert_not_called()
        local_page.assert_not_called()
        local_count.assert_not_called()
        local_detail.assert_not_called()
        local_avatar.assert_not_awaited()
        assert local_conversations.calls == []
        local_dictionaries.assert_not_awaited()
        local_worldbooks.assert_not_called()
        app.open_chat_with_handoff.assert_called_once()
        payload = app.open_chat_with_handoff.call_args.args[0]
        assert payload.source == "personas"
        assert payload.runtime_backend == "server"
        assert payload.source_owner == "server"
        assert payload.source_selector_state == "server"
        assert payload.active_server_profile_id == "configured-target-7"
        assert payload.metadata["intent"] == "start_chat"
        assert payload.metadata["selected_target_id"] == "server:character:1"
        assert payload.metadata["backend"] == "server"
        assert "Remote authoritative description" in payload.body
        assert "Local-only description" not in payload.body

    async def test_start_chat_action_guard_blocks_unready_provider(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Task-523: the Start-Chat action path refuses to stage a handoff
        while the resolved provider is unready. The visible button is disabled,
        so this defends against a press racing a config change - invoked via the
        action path directly since ``.press()`` on a disabled button is a no-op.
        """
        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
        }
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        captured: list[tuple[str, str]] = []
        app.notify = lambda message, severity="information", **kwargs: captured.append(
            (str(message), severity)
        )
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            await screen._attach_selection_to_console(intent="start_chat")
            await pilot.pause()
        app.open_chat_with_handoff.assert_not_called()
        assert any(
            msg.startswith("Chat now blocked:") and severity == "warning"
            for msg, severity in captured
        )

    async def test_attach_action_not_gated_on_provider_readiness(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Task-523: the per-intent guard is Start-Chat-only. Attach still
        stages the card with an unready provider (its reply is deferred), so
        no ``intent=start_chat`` marker and a real handoff is created."""
        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
        }
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.query_one("#personas-attach-to-console", Button).press()
            await pilot.pause()
        app.open_chat_with_handoff.assert_called_once()
        payload = app.open_chat_with_handoff.call_args.args[0]
        assert payload.metadata.get("intent") != "start_chat"

    async def test_header_blocked_chip_follows_the_handoff_provider(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Roleplay frame B1 (replaces task-523's ``status-blocked`` class): the
        header's block chip shows while the chat provider is unready and goes
        once it is ready; the header never takes the ``status-blocked`` class."""
        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
        }
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            header = screen.query_one("#personas-header")
            chip = screen.query_one("#personas-header-blocked")
            assert chip.display is True
            assert header.has_class("status-blocked") is False

            mock_app_instance.app_config["api_settings"] = {
                "anthropic": {"api_key": "unit-test-placeholder-key"}
            }
            screen._sync_title_and_console_actions()
            await pilot.pause()
            assert chip.display is False

    async def test_blocked_chip_renders_red_under_the_lazy_sheet(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Roleplay frame B1 (replaces the task-523 red badge): the block chip
        is coloured by the lazy Roleplay sheet, which only a styled tier loads
        (``StyledPersonasTestApp`` = the boot bundle plus every split sheet),
        in the readable error hue ($text-error via $ds-status-error-readable).
        The neutral status word must NOT turn red: it is the data source."""
        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
        }
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            status = screen.query_one(
                "#personas-header #workbench-header-status", Static
            )
            chip = screen.query_one("#personas-header-blocked")
            assert chip.display is True
            error = pilot.app.get_css_variables()["text-error"]
            assert chip.styles.color.rgb == Color.parse(error).rgb
            assert status.styles.color != chip.styles.color

            mock_app_instance.app_config["api_settings"] = {
                "anthropic": {"api_key": "unit-test-placeholder-key"}
            }
            screen._sync_title_and_console_actions()
            await pilot.pause()
            assert chip.display is False

    async def test_attach_stages_profile_payload(
        self, mock_app_instance, stub_characters, stub_conversations, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_profile(pilot)
            screen.query_one("#personas-attach-to-console", Button).press()
            await pilot.pause()
        app.open_chat_with_handoff.assert_called_once()
        payload = app.open_chat_with_handoff.call_args.args[0]
        assert payload.metadata["selected_kind"] == "persona"
        assert payload.metadata["selected_target_id"] == "local:persona:p-1"
        assert "Archivist" in payload.title
        assert "You are a meticulous archivist." in payload.body

    async def test_attach_aborts_when_profile_fetch_degraded(
        self, mock_app_instance, stub_characters, stub_conversations, stub_scope_service
    ):
        """A fallback (list-row) profile record must not stage silently."""
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        captured: list[tuple[str, str]] = []
        app.notify = lambda message, severity="information", **kwargs: captured.append(
            (str(message), severity)
        )
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_profile(pilot)
            # The service degrades after listing/selection succeeded.
            stub_scope_service.get_persona_profile = AsyncMock(
                side_effect=RuntimeError("service down")
            )
            screen.query_one("#personas-attach-to-console", Button).press()
            await pilot.pause()
        app.open_chat_with_handoff.assert_not_called()
        assert (
            "Persona is not fully loaded; try reselecting it.",
            "warning",
        ) in captured
        assert not any(severity == "information" for _msg, severity in captured)

    async def test_attach_warns_when_handoff_unavailable(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """A missing app handoff API warns instead of toasting success."""
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = None
        captured: list[tuple[str, str]] = []
        app.notify = lambda message, severity="information", **kwargs: captured.append(
            (str(message), severity)
        )
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.query_one("#personas-attach-to-console", Button).press()
            await pilot.pause()
        assert ("Console handoff is unavailable.", "warning") in captured
        assert not any(severity == "information" for _msg, severity in captured)

    async def test_conversation_continue_still_works(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """The refactored shared seam preserves the Continue-in-Console contract."""
        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        async with app.run_test(size=(160, 50)) as pilot:
            await self._select_first_character(pilot)
            await pilot.click("#personas-conversation-row-conv-1")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            await pilot.click("#personas-conversation-continue-console")
            await pilot.pause()
        app.open_chat_with_handoff.assert_called_once()
        payload = app.open_chat_with_handoff.call_args.args[0]
        assert payload.source == "personas"
        assert payload.item_type == "character-conversation"
        assert payload.source_id == "conv-1"
        assert payload.metadata["conversation_id"] == "conv-1"
        assert payload.metadata["selected_kind"] == "character"
        assert payload.metadata["selected_record_id"] == "1"
        assert payload.metadata["selected_target_id"] == "local:character:1"
        assert payload.metadata["backend"] == "local"
        assert "Greetings, detective." in payload.body

    async def test_footer_shortcut_attach_available(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """The attach action is truthful: allowed only with a saved, clean selection."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            # F-031: first paint auto-selects the first row, so attach is
            # allowed from the start...
            screen = await self._select_first_character(pilot)
            assert screen._console_action_allowed() is True
            # ...but the gate still closes the moment the selection is dirty.
            screen.state.has_unsaved_changes = True
            assert screen._console_action_allowed() is False


class TestServerCharacterSourceIsolation:
    """Server Characters never exposes or crosses into local character seams."""

    @staticmethod
    def _server_service(
        *,
        rows: list[dict] | None = None,
        detail: dict | None = None,
    ) -> SimpleNamespace:
        records = rows if rows is not None else [{"id": 7, "name": "Remote Elara"}]
        card = (
            detail
            if detail is not None
            else {
                "id": 7,
                "name": "Remote Elara",
                "description": "Server-owned card",
                "first_message": "Hello from the server.",
            }
        )
        return SimpleNamespace(
            list_characters=AsyncMock(
                return_value={
                    "items": [dict(row) for row in records],
                    "total": len(records),
                }
            ),
            search_characters=AsyncMock(
                return_value={
                    "items": [dict(row) for row in records],
                    "total": len(records),
                }
            ),
            get_character=AsyncMock(return_value=dict(card)),
        )

    async def test_source_switch_clears_local_rows_before_server_load_and_gates_actions(
        self, mock_app_instance, stub_characters
    ):
        """A blocked server fetch cannot leave the local page or local controls live."""
        import asyncio

        started = asyncio.Event()
        release = asyncio.Event()
        service = self._server_service()

        async def blocked_list(*, mode, limit, offset):
            assert mode == "server"
            started.set()
            await release.wait()
            return {"items": [{"id": 7, "name": "Remote Elara"}], "total": 1}

        service.list_characters.side_effect = blocked_list
        mock_app_instance.runtime_backend = "local"
        mock_app_instance.active_server_id = "server-a"
        mock_app_instance.character_persona_scope_service = service
        mock_app_instance.app_config = {
            "chat_defaults": {"provider": "llama_cpp", "model": "local.gguf"},
            "api_settings": {"llama_cpp": {"api_url": "http://127.0.0.1:8181"}},
        }
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            assert "character:1" in visible_item_ids(screen)

            switch = asyncio.create_task(
                screen.handle_runtime_backend_changed("server")
            )
            await wait_for_background_signal(
                started, switch, what="the runtime-backend switch"
            )
            await pilot.pause()

            assert screen._characters == []
            assert screen._character_total == 0
            assert "character:1" not in visible_item_ids(screen)

            release.set()
            await switch
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:7", via="click"
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            # Import stays offered while browsing server characters (frame
            # slice B2b, OQ14): a card is refused when picked, a lore book or
            # a chat dictionary goes to the local store.
            for control_id in (
                "#personas-library-new",
                "#personas-library-tag",
                "#personas-card-edit-character",
                "#personas-export-json",
                "#personas-export-png",
                "#personas-duplicate",
                "#personas-delete",
            ):
                control = screen.query_one(control_id, Button)
                assert control.disabled or not control.display
            assert (
                screen.query_one("#personas-attach-to-console", Button).disabled
                is False
            )
            assert screen.query_one("#personas-start-chat", Button).disabled is False

    async def test_server_browsing_disables_actions_with_reason_tooltips(
        self, mock_app_instance, stub_characters
    ):
        """F-037: every action disabled by server browsing says why."""
        mock_app_instance.runtime_backend = "server"
        mock_app_instance.active_server_id = "server-a"
        mock_app_instance.character_persona_scope_service = self._server_service()
        mock_app_instance.chat_dictionary_scope_service = None
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            # F-031 auto-selects the first server row; the local-only actions
            # must be disabled AND explained.
            assert screen.state.selected_entity_id == "7"
            for control_id in (
                "#personas-card-edit-character",
                "#personas-export-json",
                "#personas-export-png",
                "#personas-duplicate",
                "#personas-delete",
            ):
                control = screen.query_one(control_id, Button)
                assert control.disabled is True, control_id
                assert control.tooltip == ("Server characters are read-only here."), (
                    control_id
                )

    async def test_server_footer_does_not_advertise_local_character_creation(
        self, mock_app_instance, stub_characters
    ):
        """Server Characters never advertise local character creation (frame
        slice B3, spec 4.6: Ctrl+N is F1 only, in either source)."""
        mock_app_instance.runtime_backend = "local"
        mock_app_instance.active_server_id = "server-a"
        mock_app_instance.character_persona_scope_service = self._server_service()
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            footer = screen.query_one(AppFooterStatus)
            assert "ctrl+n" not in footer.shortcut_text.lower()

            await screen.handle_runtime_backend_changed("server")
            await pilot.pause()
            rendered = screen._shortcut_context().render().lower()
            footer_copy = footer.shortcut_text.lower()

            assert "new" not in rendered
            assert "ctrl+n" not in footer_copy

    async def test_server_tag_request_does_not_schedule_local_worker(
        self, mock_app_instance
    ):
        """A queued Tag event cannot start local tag discovery on the server."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_messages import (
            PersonaTagFilterRequested,
        )

        screen = PersonasScreen(mock_app_instance)
        screen.state.runtime_source = "server"
        screen.state.active_mode = "characters"
        screen.run_worker = Mock()

        await screen._handle_tag_filter(PersonaTagFilterRequested())

        screen.run_worker.assert_not_called()
        assert screen._io_dialog_active is False

    async def test_server_action_dispatch_and_direct_local_seams_fail_closed(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        """Queued events and worker continuations are harmless after a source flip."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            CharacterSaveRequested,
            EditCharacterRequested,
        )

        service = self._server_service()
        mock_app_instance.runtime_backend = "server"
        mock_app_instance.active_server_id = "server-a"
        mock_app_instance.character_persona_scope_service = service
        app = PersonasTestApp(mock_app_instance)

        local_fetch = Mock(return_value=dict(CHARACTERS[0]))
        local_create = Mock(return_value=99)
        local_update = Mock(return_value=True)
        local_inspect = Mock(return_value=CharacterCardTTSInspection())
        local_import = Mock(
            return_value=CharacterCardImportOutcome(99, True, None, None)
        )
        local_delete = Mock(return_value=True)
        monkeypatch.setattr(
            character_handler_module, "fetch_character_by_id", local_fetch
        )
        monkeypatch.setattr(character_handler_module, "create_character", local_create)
        monkeypatch.setattr(character_handler_module, "update_character", local_update)
        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            local_inspect,
        )
        monkeypatch.setattr(
            character_handler_module,
            "import_character_card_with_outcome",
            local_import,
        )
        monkeypatch.setattr(character_handler_module, "delete_character", local_delete)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:7", via="click"
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            begin_create_impl = screen._begin_create_character
            duplicate_impl = screen._duplicate_selected_character
            begin_create = AsyncMock()
            duplicate = AsyncMock()
            screen._begin_create_character = begin_create
            screen._duplicate_selected_character = duplicate
            # Frame slice B2b (OQ14): Import is no longer refused here; the
            # one picker opens and a picked card is refused (pinned by
            # test_roleplay_import_app.py). The card import seam itself
            # still fails closed (below).
            for action in ("create", "duplicate"):
                await screen._handle_action_requested(
                    PersonaActionRequested(action=action)
                )
            begin_create.assert_not_awaited()
            duplicate.assert_not_awaited()
            screen._begin_create_character = begin_create_impl
            screen._duplicate_selected_character = duplicate_impl

            run_worker = Mock()
            screen.run_worker = run_worker
            await begin_create_impl()
            assert screen._start_character_import("/tmp/remote-card.json") is None
            await duplicate_impl()
            assert screen._edit_mode == "view"
            run_worker.assert_not_called()

            full_record = Mock(return_value=dict(CHARACTERS[0]))
            save_worker = Mock()
            screen._full_character_record = full_record
            screen._save_character_worker = save_worker
            await screen._handle_edit_requested(EditCharacterRequested("7"))
            screen._handle_save_requested(
                CharacterSaveRequested({"name": "Must stay remote"})
            )
            full_record.assert_not_called()
            save_worker.assert_not_called()

            await PersonasScreen._save_character_worker.__wrapped__(
                screen,
                {"name": "Must stay remote"},
                "7",
                "edit",
            )
            await screen._import_character_from_path("/tmp/remote-card.json")
            await screen._export_selected_character("/tmp/remote-card.json", fmt="json")
            await screen._export_selected_character("/tmp/remote-card.png", fmt="png")
            await screen._delete_entity("character", "7", 1)

        local_fetch.assert_not_called()
        local_create.assert_not_called()
        local_update.assert_not_called()
        local_inspect.assert_not_called()
        local_import.assert_not_called()
        local_delete.assert_not_called()

    async def test_server_source_blocks_attachment_and_editor_mutation_messages(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        """Hidden card/editor controls also fail closed when their messages race."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_character_dictionaries import (
            CharacterDictionaryAttachRequested,
            CharacterDictionaryDetachRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_character_world_books import (
            CharacterWorldBookAttachRequested,
            CharacterWorldBookDetachRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            CharacterAvatarGenerateRequested,
            CharacterExpressionClearRequested,
            CharacterExpressionGenerateAllRequested,
            CharacterExpressionGenerateRequested,
            CharacterExpressionSetExportRequested,
            CharacterExpressionSetImportRequested,
            CharacterExpressionStylePickRequested,
            CharacterExpressionUploadRequested,
            CharacterImageRemoveRequested,
            CharacterImageUploadRequested,
        )

        dictionary_service = SimpleNamespace(
            attach_to_character=AsyncMock(),
            detach_from_character=AsyncMock(),
        )
        lore_manager = SimpleNamespace(
            attach_world_book_to_character=Mock(),
            detach_world_book_from_character=Mock(),
        )
        mock_app_instance.runtime_backend = "server"
        mock_app_instance.active_server_id = "server-a"
        mock_app_instance.character_persona_scope_service = self._server_service()
        mock_app_instance.chat_dictionary_scope_service = dictionary_service
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:7", via="click"
            )
            await pilot.pause()
            screen.run_worker = Mock()
            monkeypatch.setattr(
                PersonasScreen, "_lore_manager", lambda self: lore_manager
            )

            await screen._handle_character_dictionary_attach(
                CharacterDictionaryAttachRequested()
            )
            await screen._handle_character_dictionary_detach(
                CharacterDictionaryDetachRequested("facts")
            )
            await screen._handle_character_worldbook_attach(
                CharacterWorldBookAttachRequested()
            )
            await screen._handle_character_worldbook_detach(
                CharacterWorldBookDetachRequested("setting")
            )
            for message, handler in (
                (
                    CharacterImageUploadRequested(),
                    screen._handle_character_image_upload_requested,
                ),
                (
                    CharacterImageRemoveRequested(),
                    screen._handle_character_image_remove,
                ),
                (
                    CharacterExpressionUploadRequested("thinking"),
                    screen._handle_character_expression_upload_requested,
                ),
                (
                    CharacterExpressionGenerateRequested("thinking"),
                    screen._handle_character_expression_generate_requested,
                ),
                (
                    CharacterAvatarGenerateRequested(),
                    screen._handle_character_avatar_generate_requested,
                ),
                (
                    CharacterExpressionGenerateAllRequested(),
                    screen._handle_character_expression_generate_all_requested,
                ),
                (
                    CharacterExpressionStylePickRequested(),
                    screen._handle_expression_style_pick_requested,
                ),
                (
                    CharacterExpressionClearRequested("thinking"),
                    screen._handle_character_expression_clear_requested,
                ),
                (
                    CharacterExpressionSetImportRequested(),
                    screen._handle_expression_set_import_requested,
                ),
                (
                    CharacterExpressionSetExportRequested(),
                    screen._handle_expression_set_export_requested,
                ),
            ):
                handler(message)

            screen.run_worker.assert_not_called()
            dictionary_service.attach_to_character.assert_not_awaited()
            dictionary_service.detach_from_character.assert_not_awaited()
            lore_manager.attach_world_book_to_character.assert_not_called()
            lore_manager.detach_world_book_from_character.assert_not_called()

    async def test_local_page_result_is_dropped_after_source_switch(
        self, mock_app_instance, monkeypatch
    ):
        """A local DB read already in flight cannot publish into server mode."""
        import asyncio

        screen = PersonasScreen(mock_app_instance)
        screen.state.runtime_source = "local"
        screen._character_db = lambda: object()
        started = asyncio.Event()
        release = asyncio.Event()

        async def blocked_to_thread(function, *args, **kwargs):
            function, args = _finite_work(function, args)
            if function is personas_screen_module.count_character_page:
                started.set()
                await release.wait()
                return 1
            return [{"id": 1, "name": "Late local row"}]

        monkeypatch.setattr(
            personas_screen_module.asyncio, "to_thread", blocked_to_thread
        )
        display = AsyncMock()
        screen._apply_character_window = display

        load = asyncio.create_task(screen._reload_character_page())
        await wait_for_background_signal(
            started, load, what="the character page reload"
        )
        screen.state.runtime_source = "server"
        release.set()
        await load

        display.assert_not_awaited()

    async def test_local_page_failure_is_silent_after_source_switch(
        self, mock_app_instance, monkeypatch
    ):
        """A stale local failure cannot notify or restore rows after server switch."""
        import asyncio

        screen = PersonasScreen(mock_app_instance)
        screen.state.runtime_source = "local"
        screen._character_db = lambda: object()
        screen._characters = [{"id": 1, "name": "Old local row"}]
        screen._character_total = 1
        started = asyncio.Event()
        release = asyncio.Event()

        async def failing_to_thread(function, *args, **kwargs):
            started.set()
            await release.wait()
            raise RuntimeError("stale local failure")

        monkeypatch.setattr(
            personas_screen_module.asyncio, "to_thread", failing_to_thread
        )
        notify = Mock()
        screen._notify = notify

        load = asyncio.create_task(screen._reload_character_page())
        await wait_for_background_signal(
            started, load, what="the character page reload"
        )
        await screen.handle_runtime_backend_changed("server")
        assert screen._characters == []
        assert screen._character_total == 0

        release.set()
        await load

        notify.assert_not_called()
        assert screen._characters == []
        assert screen._character_total == 0

    async def test_local_query_aba_drops_older_success(
        self, mock_app_instance, monkeypatch
    ):
        """Local X→Y→X keeps the newer X page when the older X returns last."""
        import asyncio

        screen = PersonasScreen(mock_app_instance)
        screen.state.runtime_source = "local"
        screen._character_db = lambda: object()
        started = asyncio.Event()
        release = asyncio.Event()
        count_calls = 0
        x_fetch_calls = 0

        async def interleaved_to_thread(function, *args, **kwargs):
            nonlocal count_calls, x_fetch_calls
            function, args = _finite_work(function, args)
            if function is personas_screen_module.count_character_page:
                count_calls += 1
                if count_calls == 1:
                    started.set()
                    await release.wait()
                return 1
            if kwargs["search_term"] is not None:
                return [{"id": 2, "name": "Y page"}]
            x_fetch_calls += 1
            if x_fetch_calls == 1:
                return [{"id": 3, "name": "Newer X winner"}]
            return [{"id": 1, "name": "Older X result"}]

        monkeypatch.setattr(
            personas_screen_module.asyncio, "to_thread", interleaved_to_thread
        )

        older_x = asyncio.create_task(screen._reload_character_page())
        await wait_for_background_signal(
            started, older_x, what="the older character page reload"
        )
        screen.state.search_query = "y"
        await screen._reload_character_page()
        screen.state.search_query = ""
        await screen._reload_character_page()
        assert screen._characters == [{"id": 3, "name": "Newer X winner"}]

        release.set()
        await older_x

        assert screen._characters == [{"id": 3, "name": "Newer X winner"}]

    async def test_mid_render_invalidation_clears_partial_stale_character_page(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        """A newer failed reload leaves no older page published after its await."""
        import asyncio

        mock_app_instance.runtime_backend = "local"
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            library = screen.query_one("#personas-library-pane")
            original_update_rows = library.update_rows
            stale_render_started = asyncio.Event()
            release_stale_render = asyncio.Event()
            count_calls = 0

            async def interleaved_to_thread(function, *args, **kwargs):
                nonlocal count_calls
                function, args = _finite_work(function, args)
                if function is personas_screen_module.count_character_page:
                    count_calls += 1
                    if count_calls == 1:
                        return 1
                    raise RuntimeError("newer page failed")
                return [{"id": 7, "name": "Older X"}]

            async def block_after_row_publication(rows, **kwargs):
                await original_update_rows(rows, **kwargs)
                if tuple(row.name for row in rows) == ("Older X",):
                    stale_render_started.set()
                    await release_stale_render.wait()

            monkeypatch.setattr(
                personas_screen_module.asyncio,
                "to_thread",
                interleaved_to_thread,
            )
            monkeypatch.setattr(library, "update_rows", block_after_row_publication)
            screen._character_db = lambda: object()
            screen._count_cache_key = None
            screen._notify = Mock()
            screen.state.sort_key = "modified_desc"
            screen.state.tag_filter = "older-tag"

            stale = asyncio.create_task(screen._reload_character_page())
            await wait_for_background_signal(
                stale_render_started, stale, what="the stale character page render"
            )

            screen.state.sort_key = "name_asc"
            screen.state.tag_filter = None
            await screen._reload_character_page()

            release_stale_render.set()
            await stale
            await pilot.pause()

            assert screen._characters == []
            assert screen._character_total == 0
            assert not visible_item_ids(screen)
            # B2a: the newer reload failed, so the title says so (spec 1.4.2).
            pane = screen.query_one("#personas-library-pane")
            assert str(pane.border_title) == "Characters (?)"
            # TASK-39101: and so does the header (dev read "· 0").
            assert str(screen.query_one("#personas-purpose", Static).renderable) == (
                "Characters — who the AI plays · (?)"
            )
            # B2b: the button names the sort ("Name"; dev "Sort: Name") and no
            # tag is on (dev's label "Tag: All").
            assert (
                str(screen.query_one("#personas-library-sort", Button).label) == "Name"
            )
            assert (
                str(screen.query_one("#personas-library-tag", Button).tooltip)
                == "Filter characters by tag."
            )

    @pytest.mark.parametrize(
        (
            "new_mode",
            "new_kind",
            "new_name",
            "new_meta",
            "new_count",
        ),
        (
            # F-033: the count slot snapshots the pane's count line, which is
            # empty for unfiltered lists (the total moved to the merged
            # header purpose line).
            (
                "dictionaries",
                "dictionary",
                "New Dictionary Owner",
                "2 rules",
                "Chat dictionaries 1 · 1 on",
            ),
            (
                "lore",
                "lore",
                "New Lore Owner",
                "3 entries",
                "Lore books 1 · 1 on",
            ),
        ),
    )
    async def test_stale_character_render_preserves_newer_shared_mode_publication(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        new_mode,
        new_kind,
        new_name,
        new_meta,
        new_count,
    ):
        """A mode renderer started after Characters publishes must finish last."""
        import asyncio

        _configure_shared_mode_sources(mock_app_instance, monkeypatch)
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            library = screen.query_one("#personas-library-pane")
            original_update_rows = library.update_rows
            stale_render_started = asyncio.Event()
            release_stale_render = asyncio.Event()
            mode_render_started = asyncio.Event()
            owner_sort, owner_tag = _observe_shared_mode_render(
                monkeypatch,
                screen,
                new_mode,
                mode_render_started,
            )

            async def interleaved_to_thread(function, *args, **kwargs):
                function, args = _finite_work(function, args)
                if function is personas_screen_module.count_character_page:
                    return 1
                if function is personas_screen_module.get_character_page_for_ui:
                    return [{"id": 7, "name": "Older Character Publication"}]
                if function is PersonasScreen._list_world_books_with_counts:
                    return [
                        {
                            "id": 91,
                            "name": "New Lore Owner",
                            "entry_count": 3,
                            "enabled": True,
                        }
                    ]
                raise AssertionError(f"Unexpected to_thread function: {function!r}")

            async def block_after_character_publication(rows, **kwargs):
                await original_update_rows(rows, **kwargs)
                if tuple(row.name for row in rows) == ("Older Character Publication",):
                    stale_render_started.set()
                    await release_stale_render.wait()

            monkeypatch.setattr(
                personas_screen_module.asyncio,
                "to_thread",
                interleaved_to_thread,
            )
            monkeypatch.setattr(
                library,
                "update_rows",
                block_after_character_publication,
            )
            screen._character_db = lambda: object()
            screen._count_cache_key = None
            screen.state.sort_key = "modified_desc"
            screen.state.tag_filter = "older-tag"

            stale = asyncio.create_task(screen._reload_character_page())
            await wait_for_background_signal(
                stale_render_started, stale, what="the stale character page render"
            )

            newer_mode = asyncio.create_task(screen._apply_mode(new_mode))
            await wait_for_background_signal(
                mode_render_started, newer_mode, what="the newer mode render"
            )
            await pilot.pause()

            release_stale_render.set()
            await stale
            await newer_mode
            await pilot.pause()

            assert _shared_pane_publication(screen) == {
                "mode": new_mode,
                "rows": (
                    (
                        f"{new_kind}:91",
                        (new_name, "on", new_meta),
                    ),
                ),
                "count": new_count,
                "sort": owner_sort,
                "tag": owner_tag,
            }
            assert screen._characters == []
            assert screen._character_total == 0
            assert screen._count_cache_key is None

    @pytest.mark.parametrize(
        ("new_mode", "new_kind", "new_name", "new_meta", "new_count"),
        _SHARED_MODE_OWNER_CASES,
    )
    async def test_new_mode_wins_when_stale_character_waits_before_publication(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        new_mode,
        new_kind,
        new_name,
        new_meta,
        new_count,
    ):
        """A mode renderer started behind Characters must publish last."""
        import asyncio

        _configure_shared_mode_sources(mock_app_instance, monkeypatch)
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            library = screen.query_one("#personas-library-pane")
            original_update_rows = library.update_rows
            character_writer_entered = asyncio.Event()
            release_character_writer = asyncio.Event()
            mode_render_started = asyncio.Event()
            owner_sort, owner_tag = _observe_shared_mode_render(
                monkeypatch,
                screen,
                new_mode,
                mode_render_started,
            )

            async def interleaved_to_thread(function, *args, **kwargs):
                function, args = _finite_work(function, args)
                if function is personas_screen_module.count_character_page:
                    return 1
                if function is personas_screen_module.get_character_page_for_ui:
                    return [{"id": 7, "name": "Older Character Publication"}]
                if function is PersonasScreen._list_world_books_with_counts:
                    return [
                        {
                            "id": 91,
                            "name": "New Lore Owner",
                            "entry_count": 3,
                            "enabled": True,
                        }
                    ]
                raise AssertionError(f"Unexpected to_thread function: {function!r}")

            async def block_before_character_publication(rows, **kwargs):
                if tuple(row.name for row in rows) == ("Older Character Publication",):
                    character_writer_entered.set()
                    await release_character_writer.wait()
                await original_update_rows(rows, **kwargs)

            monkeypatch.setattr(
                personas_screen_module.asyncio,
                "to_thread",
                interleaved_to_thread,
            )
            monkeypatch.setattr(
                library,
                "update_rows",
                block_before_character_publication,
            )
            screen._character_db = lambda: object()
            screen._count_cache_key = None

            stale_character = asyncio.create_task(screen._reload_character_page())
            await wait_for_background_signal(
                character_writer_entered,
                stale_character,
                what="the stale character page reload",
            )

            newer_mode = asyncio.create_task(screen._apply_mode(new_mode))
            await wait_for_background_signal(
                mode_render_started, newer_mode, what="the newer mode render"
            )
            await pilot.pause()

            release_character_writer.set()
            await stale_character
            await newer_mode
            await pilot.pause()

            assert _shared_pane_publication(screen) == {
                "mode": new_mode,
                "rows": (
                    (
                        f"{new_kind}:91",
                        (new_name, "on", new_meta),
                    ),
                ),
                "count": new_count,
                "sort": owner_sort,
                "tag": owner_tag,
            }
            assert screen._characters == []
            assert screen._character_total == 0

    @pytest.mark.parametrize(
        ("new_mode", "new_kind", "new_name", "new_meta", "new_count"),
        _SHARED_MODE_OWNER_CASES,
    )
    async def test_new_mode_wins_when_stale_character_cleanup_is_suspended(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        new_mode,
        new_kind,
        new_name,
        new_meta,
        new_count,
    ):
        """A mode renderer started inside a suspended characters cleanup must publish last.

        B2a (spec 1.5.6) re-pin: on dev the newer reload's failure only
        notified, and the cleanup that emptied the list was the stale reload's
        own after-paint rollback. Since B2a a failed reload empties the list
        itself (no rows of an older tag stay on screen), under the render lock,
        and starting it stops the stale window run (one window worker at a
        time). So the suspended empty-characters writer is now the failed
        reload's, and the newer reload runs as a task: awaiting it inline would
        wait on the very writer this test suspends.
        """
        import asyncio

        _configure_shared_mode_sources(mock_app_instance, monkeypatch)
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            library = screen.query_one("#personas-library-pane")
            original_update_rows = library.update_rows
            initial_character_published = asyncio.Event()
            release_initial_character = asyncio.Event()
            cleanup_writer_entered = asyncio.Event()
            release_cleanup_writer = asyncio.Event()
            mode_render_started = asyncio.Event()
            owner_sort, owner_tag = _observe_shared_mode_render(
                monkeypatch,
                screen,
                new_mode,
                mode_render_started,
            )
            count_calls = 0

            async def interleaved_to_thread(function, *args, **kwargs):
                nonlocal count_calls
                function, args = _finite_work(function, args)
                if function is personas_screen_module.count_character_page:
                    count_calls += 1
                    if count_calls == 1:
                        return 1
                    raise RuntimeError("newer character page failed")
                if function is personas_screen_module.get_character_page_for_ui:
                    return [{"id": 7, "name": "Older Character Publication"}]
                if function is PersonasScreen._list_world_books_with_counts:
                    return [
                        {
                            "id": 91,
                            "name": "New Lore Owner",
                            "entry_count": 3,
                            "enabled": True,
                        }
                    ]
                raise AssertionError(f"Unexpected to_thread function: {function!r}")

            async def suspend_character_writers(rows, **kwargs):
                row_names = tuple(row.name for row in rows)
                if row_names == ("Older Character Publication",):
                    await original_update_rows(rows, **kwargs)
                    initial_character_published.set()
                    await release_initial_character.wait()
                    return
                if not rows and str(kwargs.get("title", "")).startswith("Characters"):
                    cleanup_writer_entered.set()
                    await release_cleanup_writer.wait()
                await original_update_rows(rows, **kwargs)

            monkeypatch.setattr(
                personas_screen_module.asyncio,
                "to_thread",
                interleaved_to_thread,
            )
            monkeypatch.setattr(
                library,
                "update_rows",
                suspend_character_writers,
            )
            screen._character_db = lambda: object()
            screen._count_cache_key = None
            screen.state.tag_filter = "older-tag"

            stale_character = asyncio.create_task(screen._reload_character_page())
            await wait_for_background_signal(
                initial_character_published,
                stale_character,
                what="the initial character publication",
            )

            screen.state.tag_filter = None
            failed_character = asyncio.create_task(screen._reload_character_page())
            release_initial_character.set()
            await wait_for_background_signal(
                cleanup_writer_entered,
                failed_character,
                what="the failed reload's empty-list writer",
            )
            await stale_character

            newer_mode = asyncio.create_task(screen._apply_mode(new_mode))
            await wait_for_background_signal(
                mode_render_started, newer_mode, what="the newer mode render"
            )
            await pilot.pause()

            release_cleanup_writer.set()
            await failed_character
            await newer_mode
            await pilot.pause()

            assert _shared_pane_publication(screen) == {
                "mode": new_mode,
                "rows": (
                    (
                        f"{new_kind}:91",
                        (new_name, "on", new_meta),
                    ),
                ),
                "count": new_count,
                "sort": owner_sort,
                "tag": owner_tag,
            }
            assert screen._characters == []
            assert screen._character_total == 0
            assert screen._count_cache_key is None

    @pytest.mark.parametrize(
        ("new_mode", "new_kind", "new_name", "new_meta", "new_count"),
        _SHARED_MODE_OWNER_CASES,
    )
    async def test_a_stale_character_read_that_lands_after_the_newer_mode_publishes_nothing(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        new_mode,
        new_kind,
        new_name,
        new_meta,
        new_count,
    ):
        """The ordering where the stale character render lands last (TASK-33910.43).

        The three tests above hold the stale character render inside its row
        publication, under the render lock, so the newer mode's render can
        only run after it: the owner's sort and tag stamp always lands last,
        and the ``sort`` and ``tag`` legs could not see a stale publication
        (B2b's finding M7-H; on dev too). Here the stale READ is held in its
        thread instead: the newer mode publishes its rows and stamps its sort
        and tag while the read waits, and the stale window then arrives last.
        The list fence drops it before it publishes rows, sort or tag (spec
        1.5.6 "Window fence", as on dev), so every leg of the publication
        discriminates: a mutation that lets the stale window stamp its sort
        and tag ahead of the fence turns exactly those two legs red.
        """
        import asyncio

        _configure_shared_mode_sources(mock_app_instance, monkeypatch)
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            stale_read_entered = asyncio.Event()
            release_stale_read = asyncio.Event()
            mode_render_started = asyncio.Event()
            owner_sort, owner_tag = _observe_shared_mode_render(
                monkeypatch,
                screen,
                new_mode,
                mode_render_started,
            )

            async def interleaved_to_thread(function, *args, **kwargs):
                function, args = _finite_work(function, args)
                if function is personas_screen_module.count_character_page:
                    return 1
                if function is personas_screen_module.get_character_page_for_ui:
                    stale_read_entered.set()
                    await release_stale_read.wait()
                    return [{"id": 7, "name": "Older Character Publication"}]
                if function is PersonasScreen._list_world_books_with_counts:
                    return [
                        {
                            "id": 91,
                            "name": "New Lore Owner",
                            "entry_count": 3,
                            "enabled": True,
                        }
                    ]
                raise AssertionError(f"Unexpected to_thread function: {function!r}")

            monkeypatch.setattr(
                personas_screen_module.asyncio,
                "to_thread",
                interleaved_to_thread,
            )
            screen._character_db = lambda: object()
            screen._count_cache_key = None
            screen.state.sort_key = "modified_desc"
            screen.state.tag_filter = "older-tag"
            # The arrival's character rows: a mode switch keeps them, and the
            # stale window would replace them with "Older Character Publication".
            kept = (list(screen._characters), screen._character_total)
            assert kept[1] == len(kept[0]) > 0

            stale = asyncio.create_task(screen._reload_character_page())
            await wait_for_background_signal(
                stale_read_entered, stale, what="the stale character read"
            )

            await screen._apply_mode(new_mode)
            await pilot.pause()
            assert mode_render_started.is_set()
            owner = {
                "mode": new_mode,
                "rows": ((f"{new_kind}:91", (new_name, "on", new_meta)),),
                "count": new_count,
                "sort": owner_sort,
                "tag": owner_tag,
            }
            assert _shared_pane_publication(screen) == owner

            release_stale_read.set()
            await stale
            await pilot.pause()

            # The stale window landed last and published nothing.
            assert _shared_pane_publication(screen) == owner
            assert (list(screen._characters), screen._character_total) == kept

    @pytest.mark.parametrize(
        ("source_mode", "owner_change"),
        (
            pytest.param("dictionaries", "query", id="dictionaries-query"),
            pytest.param("dictionaries", "mode", id="dictionaries-mode"),
            pytest.param("lore", "query", id="lore-query"),
            pytest.param("lore", "mode", id="lore-mode"),
        ),
    )
    async def test_slow_shared_mode_fetch_cannot_overwrite_changed_owner(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        source_mode,
        owner_change,
    ):
        """Dictionary/Lore results publish only for their captured mode/query."""
        import asyncio

        fetch_started = asyncio.Event()
        release_fetch = asyncio.Event()
        dictionary_calls = 0

        async def list_dictionaries(*, mode, include_inactive, **page):
            nonlocal dictionary_calls
            assert (mode, include_inactive) == ("local", True)
            dictionary_calls += 1
            if source_mode == "dictionaries" and dictionary_calls == 1:
                fetch_started.set()
                await release_fetch.wait()
                name = "Old Dictionary Result"
            else:
                name = "new Dictionary Owner"
            return {
                "dictionaries": [
                    {
                        "id": 91,
                        "name": name,
                        "entry_count": 2,
                        "enabled": True,
                    }
                ]
            }

        mock_app_instance.runtime_backend = "local"
        mock_app_instance.chat_dictionary_scope_service = SimpleNamespace(
            list_dictionaries=list_dictionaries
        )
        monkeypatch.setattr(
            PersonasScreen,
            "_lore_manager",
            lambda self: object(),
        )
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            lore_calls = 0

            async def interleaved_to_thread(function, *args, **kwargs):
                nonlocal lore_calls
                function, args = _finite_work(function, args)
                if function is PersonasScreen._list_world_books_with_counts:
                    lore_calls += 1
                    if source_mode == "lore" and lore_calls == 1:
                        fetch_started.set()
                        await release_fetch.wait()
                        name = "Old Lore Result"
                    else:
                        name = "new Lore Owner"
                    return [
                        {
                            "id": 91,
                            "name": name,
                            "entry_count": 3,
                            "enabled": True,
                        }
                    ]
                raise AssertionError(f"Unexpected to_thread function: {function!r}")

            monkeypatch.setattr(
                personas_screen_module.asyncio,
                "to_thread",
                interleaved_to_thread,
            )

            stale_fetch = asyncio.create_task(screen._apply_mode(source_mode))
            await wait_for_background_signal(
                fetch_started, stale_fetch, what="the stale shared-mode fetch"
            )

            library = screen.query_one("#personas-library-pane")
            if owner_change == "query":
                screen.state.search_query = "new"
                if source_mode == "dictionaries":
                    await screen._render_dictionary_rows(query="new")
                    expected_rows = (
                        (
                            "dictionary:91",
                            ("new Dictionary Owner", "on", "2 rules"),
                        ),
                    )
                    expected_count = "Chat dictionaries 1 of 1 · 1 on"
                else:
                    await screen._render_lore_rows(query="new")
                    expected_rows = (
                        (
                            "lore:91",
                            ("new Lore Owner", "on", "3 entries"),
                        ),
                    )
                    expected_count = "Lore books 1 of 1 · 1 on"
                expected_mode = source_mode
            else:
                await screen._apply_mode("prompts")
                expected_mode = "prompts"
                expected_rows = ()
                # A mode with no items list leaves the title blank (B2a).
                expected_count = ""

            owner_sort, owner_tag = _stamp_owner_labels(library)
            await pilot.pause()
            current_publication = _shared_pane_publication(screen)

            release_fetch.set()
            await stale_fetch
            await pilot.pause()

            assert current_publication == {
                "mode": expected_mode,
                "rows": expected_rows,
                "count": expected_count,
                "sort": owner_sort,
                "tag": owner_tag,
            }
            assert _shared_pane_publication(screen) == current_publication

    @pytest.mark.parametrize("source_mode", ("dictionaries", "lore"))
    @pytest.mark.parametrize("older_outcome", ("success", "failure"))
    async def test_shared_mode_query_aba_drops_older_completion(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        source_mode,
        older_outcome,
    ):
        """Dictionary/Lore X→Y→X keeps the newer X rows and cache."""
        import asyncio

        fetch_started = asyncio.Event()
        release_fetch = asyncio.Event()
        call_count = 0
        kind = "dictionary" if source_mode == "dictionaries" else "lore"
        cache_name = (
            "_dictionaries_cache"
            if source_mode == "dictionaries"
            else "_lore_books_cache"
        )
        entry_count = 2 if source_mode == "dictionaries" else 3

        def record(item_id: int, name: str) -> dict:
            return {
                "id": item_id,
                "name": name,
                "entry_count": entry_count,
                "enabled": True,
            }

        old_x = record(71, "X older result")
        y_result = record(72, "Y intermediate result")
        newer_x = record(73, "X newer winner")

        async def fetch_records() -> list[dict]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                fetch_started.set()
                await release_fetch.wait()
                if older_outcome == "failure":
                    raise RuntimeError("older X failed")
                return [old_x]
            if call_count == 2:
                return [y_result]
            if call_count == 3:
                return [newer_x]
            raise AssertionError(f"Unexpected fetch call: {call_count}")

        async def list_dictionaries(*, mode, include_inactive, **page):
            assert (mode, include_inactive) == ("local", True)
            return {"dictionaries": await fetch_records()}

        _configure_shared_mode_sources(mock_app_instance, monkeypatch)
        mock_app_instance.chat_dictionary_scope_service.list_dictionaries = (
            list_dictionaries
        )
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)

            async def interleaved_to_thread(function, *args, **kwargs):
                function, args = _finite_work(function, args)
                if function is PersonasScreen._list_world_books_with_counts:
                    return await fetch_records()
                raise AssertionError(f"Unexpected to_thread function: {function!r}")

            monkeypatch.setattr(
                personas_screen_module.asyncio,
                "to_thread",
                interleaved_to_thread,
            )
            library = screen.query_one("#personas-library-pane")
            screen.state.switch_mode(source_mode)
            screen.state.search_query = "x"
            library.set_mode(source_mode)
            render = (
                screen._render_dictionary_rows
                if source_mode == "dictionaries"
                else screen._render_lore_rows
            )

            older_x_request = asyncio.create_task(render(query="x"))
            await wait_for_background_signal(
                fetch_started, older_x_request, what="the older render request"
            )

            screen.state.search_query = "y"
            await render(query="y")
            screen.state.search_query = "x"
            await render(query="x")
            await pilot.pause()

            newer_publication = _shared_pane_publication(screen)
            newer_cache = deepcopy(getattr(screen, cache_name))
            assert newer_publication["rows"] == (
                (
                    f"{kind}:73",
                    ("X newer winner", "on", _book_scent(kind, entry_count)),
                ),
            )
            assert newer_cache == [newer_x]

            release_fetch.set()
            await older_x_request
            await pilot.pause()

            assert _shared_pane_publication(screen) == newer_publication
            assert getattr(screen, cache_name) == newer_cache

    @pytest.mark.parametrize("source_mode", ("dictionaries", "lore"))
    async def test_shared_mode_away_and_back_drops_older_completion(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        source_mode,
    ):
        """Dictionary/Lore mode-away→back keeps the newer request owner."""
        import asyncio

        fetch_started = asyncio.Event()
        release_fetch = asyncio.Event()
        call_count = 0
        kind = "dictionary" if source_mode == "dictionaries" else "lore"
        cache_name = (
            "_dictionaries_cache"
            if source_mode == "dictionaries"
            else "_lore_books_cache"
        )
        entry_count = 2 if source_mode == "dictionaries" else 3

        def record(item_id: int, name: str) -> dict:
            return {
                "id": item_id,
                "name": name,
                "entry_count": entry_count,
                "enabled": True,
            }

        older_result = record(81, "Older before mode return")
        newer_result = record(82, "Newer after mode return")

        async def fetch_records() -> list[dict]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                fetch_started.set()
                await release_fetch.wait()
                return [older_result]
            if call_count == 2:
                return [newer_result]
            raise AssertionError(f"Unexpected fetch call: {call_count}")

        async def list_dictionaries(*, mode, include_inactive, **page):
            assert (mode, include_inactive) == ("local", True)
            return {"dictionaries": await fetch_records()}

        _configure_shared_mode_sources(mock_app_instance, monkeypatch)
        mock_app_instance.chat_dictionary_scope_service.list_dictionaries = (
            list_dictionaries
        )
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)

            async def interleaved_to_thread(function, *args, **kwargs):
                function, args = _finite_work(function, args)
                if function is PersonasScreen._list_world_books_with_counts:
                    return await fetch_records()
                raise AssertionError(f"Unexpected to_thread function: {function!r}")

            monkeypatch.setattr(
                personas_screen_module.asyncio,
                "to_thread",
                interleaved_to_thread,
            )
            library = screen.query_one("#personas-library-pane")
            screen.state.switch_mode(source_mode)
            screen.state.search_query = ""
            library.set_mode(source_mode)
            render = (
                screen._render_dictionary_rows
                if source_mode == "dictionaries"
                else screen._render_lore_rows
            )

            older_request = asyncio.create_task(render())
            await wait_for_background_signal(
                fetch_started, older_request, what="the older render request"
            )

            await screen._apply_mode("prompts")
            await screen._apply_mode(source_mode)
            await pilot.pause()

            newer_publication = _shared_pane_publication(screen)
            newer_cache = deepcopy(getattr(screen, cache_name))
            assert newer_publication["rows"] == (
                (
                    f"{kind}:82",
                    (
                        "Newer after mode return",
                        "on",
                        _book_scent(kind, entry_count),
                    ),
                ),
            )
            assert newer_cache == [newer_result]

            release_fetch.set()
            await older_request
            await pilot.pause()

            assert _shared_pane_publication(screen) == newer_publication
            assert getattr(screen, cache_name) == newer_cache

    @pytest.mark.parametrize("valid_mode", ("dictionaries", "lore"))
    @pytest.mark.parametrize(
        "stale_callback",
        ("wrong-mode", "wrong-query"),
    )
    @pytest.mark.parametrize("valid_outcome", ("success", "failure"))
    async def test_invalid_shared_mode_callback_does_not_supersede_valid_owner(
        self,
        mock_app_instance,
        stub_characters,
        monkeypatch,
        valid_mode,
        stale_callback,
        valid_outcome,
    ):
        """Rejected callbacks cannot invalidate an accepted suspended owner."""
        import asyncio

        fetch_started = asyncio.Event()
        release_fetch = asyncio.Event()
        fetch_calls = 0
        kind = "dictionary" if valid_mode == "dictionaries" else "lore"
        cache_name = (
            "_dictionaries_cache"
            if valid_mode == "dictionaries"
            else "_lore_books_cache"
        )
        entry_count = 2 if valid_mode == "dictionaries" else 3
        owner_record = {
            "id": 93,
            "name": f"Owner {kind.title()} Result",
            "entry_count": entry_count,
            "enabled": True,
        }
        prior_cache = [
            {
                "id": 90,
                "name": f"Prior {kind.title()} Cache",
                "entry_count": 1,
                "enabled": True,
            }
        ]

        async def fetch_records() -> list[dict]:
            nonlocal fetch_calls
            fetch_calls += 1
            if fetch_calls != 1:
                raise AssertionError(f"Unexpected fetch call: {fetch_calls}")
            fetch_started.set()
            await release_fetch.wait()
            if valid_outcome == "failure":
                raise RuntimeError("accepted owner failed")
            return [owner_record]

        async def list_dictionaries(*, mode, include_inactive, **page):
            assert (mode, include_inactive) == ("local", True)
            return {"dictionaries": await fetch_records()}

        _configure_shared_mode_sources(mock_app_instance, monkeypatch)
        mock_app_instance.chat_dictionary_scope_service.list_dictionaries = (
            list_dictionaries
        )
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)

            async def interleaved_to_thread(function, *args, **kwargs):
                function, args = _finite_work(function, args)
                if function is PersonasScreen._list_world_books_with_counts:
                    return await fetch_records()
                raise AssertionError(f"Unexpected to_thread function: {function!r}")

            monkeypatch.setattr(
                personas_screen_module.asyncio,
                "to_thread",
                interleaved_to_thread,
            )
            library = screen.query_one("#personas-library-pane")
            screen.state.switch_mode(valid_mode)
            screen.state.search_query = "owner"
            library.set_mode(valid_mode)
            setattr(screen, cache_name, deepcopy(prior_cache))

            valid_render = (
                screen._render_dictionary_rows
                if valid_mode == "dictionaries"
                else screen._render_lore_rows
            )
            generation_before = screen._dictionary_lore_request_generation
            valid_request = asyncio.create_task(valid_render(query="owner"))
            await wait_for_background_signal(
                fetch_started, valid_request, what="the valid render request"
            )
            accepted_generation = screen._dictionary_lore_request_generation

            if stale_callback == "wrong-mode":
                invalid_render = (
                    screen._render_lore_rows
                    if valid_mode == "dictionaries"
                    else screen._render_dictionary_rows
                )
                await invalid_render(query="owner")
            else:
                await valid_render(query="stale")
            generation_after_invalid = screen._dictionary_lore_request_generation

            release_fetch.set()
            await valid_request
            await pilot.pause()

            publication = _shared_pane_publication(screen)
            state = list_state(screen)
            recovery_copy = state.text if state.state == "recovery" else None
            if valid_outcome == "success":
                expected_rows = (
                    (
                        f"{kind}:93",
                        (
                            f"Owner {kind.title()} Result",
                            "on",
                            _book_scent(kind, entry_count),
                        ),
                    ),
                )
                expected_count = (
                    "Chat dictionaries 1 of 1 · 1 on"
                    if valid_mode == "dictionaries"
                    else "Lore books 1 of 1 · 1 on"
                )
                expected_cache = [owner_record]
                expected_recovery = None
            else:
                expected_rows = ()
                expected_count = (
                    "Chat dictionaries (?)"
                    if valid_mode == "dictionaries"
                    else "Lore books (?)"
                )
                expected_cache = prior_cache
                # Frame slice B2b: the recovery row has Retry (spec 1.5.4);
                # dev's copy added "Switch modes and back to retry."
                expected_recovery = (
                    "Dictionaries could not be loaded."
                    if valid_mode == "dictionaries"
                    else "Lore books could not be loaded."
                )

            assert (
                accepted_generation,
                generation_after_invalid,
                fetch_calls,
                publication["rows"],
                publication["count"],
                getattr(screen, cache_name),
                recovery_copy,
            ) == (
                generation_before + 1,
                accepted_generation,
                1,
                expected_rows,
                expected_count,
                expected_cache,
                expected_recovery,
            )

    @pytest.mark.parametrize("older_outcome", ("success", "failure"))
    async def test_server_target_aba_drops_older_request(
        self, mock_app_instance, older_outcome
    ):
        """Server X→Y→X keeps newer X rows and ignores older X completion."""
        import asyncio

        started = asyncio.Event()
        release = asyncio.Event()
        call_count = 0

        async def list_characters(*, mode, limit, offset):
            nonlocal call_count
            assert mode == "server"
            call_count += 1
            if call_count == 1:
                started.set()
                await release.wait()
                if older_outcome == "failure":
                    raise RuntimeError("older X failed")
                return {"items": [{"id": 1, "name": "Older X"}], "total": 1}
            if mock_app_instance.active_server_id == "target-y":
                return {"items": [{"id": 2, "name": "Y page"}], "total": 1}
            return {"items": [{"id": 3, "name": "Newer X winner"}], "total": 1}

        mock_app_instance.runtime_backend = "server"
        mock_app_instance.active_server_id = "target-x"
        mock_app_instance.character_persona_scope_service = SimpleNamespace(
            list_characters=AsyncMock(side_effect=list_characters)
        )
        screen = PersonasScreen(mock_app_instance)
        notify = Mock()
        screen._notify = notify

        older_x = asyncio.create_task(screen._reload_server_character_page())
        await wait_for_background_signal(
            started, older_x, what="the older server character page load"
        )
        mock_app_instance.active_server_id = "target-y"
        await screen._reload_server_character_page()
        mock_app_instance.active_server_id = "target-x"
        await screen._reload_server_character_page()
        assert screen._characters == [{"id": 3, "name": "Newer X winner"}]

        release.set()
        await older_x

        assert screen._characters == [{"id": 3, "name": "Newer X winner"}]
        assert screen._character_total == 1
        notify.assert_not_called()

    @pytest.mark.parametrize(
        "changed_dimension",
        ("source", "target", "mode", "query", "sort", "tag", "generation"),
    )
    async def test_server_page_result_is_dropped_after_request_snapshot_changes(
        self, mock_app_instance, changed_dimension
    ):
        """Every source/target/view facet fences an in-flight server result."""
        import asyncio

        started = asyncio.Event()
        release = asyncio.Event()

        async def blocked_list(*, mode, limit, offset):
            assert mode == "server"
            started.set()
            await release.wait()
            return {"items": [{"id": 9, "name": "Late server row"}], "total": 1}

        mock_app_instance.runtime_backend = "server"
        mock_app_instance.active_server_id = "target-a"
        mock_app_instance.character_persona_scope_service = SimpleNamespace(
            list_characters=AsyncMock(side_effect=blocked_list)
        )
        screen = PersonasScreen(mock_app_instance)
        screen._characters = [{"id": 1, "name": "Old row"}]
        screen._character_total = 1

        load = asyncio.create_task(screen._reload_server_character_page())
        await wait_for_background_signal(
            started, load, what="the server character page load"
        )
        if changed_dimension == "source":
            screen.state.runtime_source = "local"
        elif changed_dimension == "target":
            mock_app_instance.active_server_id = "target-b"
        elif changed_dimension == "mode":
            screen.state.active_mode = "personas"
        elif changed_dimension == "query":
            screen.state.search_query = "new query"
        elif changed_dimension == "sort":
            screen.state.sort_key = "date"
        elif changed_dimension == "tag":
            screen.state.tag_filter = "new-tag"
        else:
            # A newer reload bumps the list generation (spec 1.5.6 fence).
            screen._window_state.reload_started()
        release.set()
        await load

        assert screen._characters == []
        assert screen._character_total == 0

    async def test_target_b_winner_survives_stale_target_a_failure(
        self, mock_app_instance
    ):
        """A failed A request cannot clear the newer B page."""
        import asyncio

        started_a = asyncio.Event()
        release_a = asyncio.Event()

        async def list_characters(*, mode, limit, offset):
            assert mode == "server"
            if mock_app_instance.active_server_id == "target-a":
                started_a.set()
                await release_a.wait()
                raise RuntimeError("target A went away")
            return {"items": [{"id": 2, "name": "Target B"}], "total": 1}

        mock_app_instance.runtime_backend = "server"
        mock_app_instance.active_server_id = "target-a"
        mock_app_instance.character_persona_scope_service = SimpleNamespace(
            list_characters=AsyncMock(side_effect=list_characters)
        )
        screen = PersonasScreen(mock_app_instance)
        screen._characters = [{"id": 1, "name": "Old A"}]
        screen._character_total = 1

        load_a = asyncio.create_task(screen._reload_server_character_page())
        await wait_for_background_signal(
            started_a, load_a, what="the target-A server character page load"
        )
        mock_app_instance.active_server_id = "target-b"
        await screen._reload_server_character_page()
        assert screen._characters == [{"id": 2, "name": "Target B"}]

        release_a.set()
        await load_a
        assert screen._characters == [{"id": 2, "name": "Target B"}]
        assert screen._character_total == 1

    @pytest.mark.parametrize(
        "failure",
        ("missing-target", "missing-service", "network"),
    )
    async def test_server_load_failures_replace_old_rows_with_empty_page(
        self, mock_app_instance, failure
    ):
        mock_app_instance.runtime_backend = "server"
        mock_app_instance.active_server_id = (
            None if failure == "missing-target" else "target-a"
        )
        if failure == "missing-service":
            service = SimpleNamespace()
        elif failure == "network":
            service = SimpleNamespace(
                list_characters=AsyncMock(side_effect=RuntimeError("offline"))
            )
        else:
            service = SimpleNamespace(
                list_characters=AsyncMock(return_value={"items": [], "total": 0})
            )
        mock_app_instance.character_persona_scope_service = service
        screen = PersonasScreen(mock_app_instance)
        screen._characters = [{"id": 1, "name": "Stale row"}]
        screen._character_total = 1
        screen._count_cache_key = ("stale", None)

        await screen._reload_server_character_page()

        assert screen._characters == []
        assert screen._character_total == 0
        assert screen._count_cache_key is None

    async def test_a_full_server_search_reads_one_window_and_asks_for_no_more(
        self, mock_app_instance
    ):
        """Spec 1.5.6 "Server": windows of 100; the search call takes no offset
        (on dev too), so a full search is one window of 100 whose total is not
        known (the title reads 100+, Task 6) and the list asks for no more."""
        rows = [{"id": index, "name": f"Remote {index:03d}"} for index in range(1, 121)]

        async def search_characters(query, *, mode, limit):
            assert query == "remote"
            assert mode == "server"
            return {"items": rows[:limit]}

        service = self._server_service(rows=[])
        service.search_characters.side_effect = search_characters
        mock_app_instance.runtime_backend = "server"
        mock_app_instance.active_server_id = "target-a"
        mock_app_instance.character_persona_scope_service = service
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            screen.state.search_query = "remote"
            await screen._reload_character_page()
            assert [row["id"] for row in screen._characters] == list(range(1, 101))
            assert screen._character_total == 100
            assert screen._character_total_known is False
            pane = screen.query_one("#personas-library-pane")
            assert str(pane.border_title) == "Characters 100+"
            item_list = screen.query_one("#personas-library-rows")
            assert item_list.more_available is False
            item_list.focus()
            await pilot.press("end")
            await pilot.pause()

        assert [
            call.kwargs["limit"] for call in service.search_characters.await_args_list
        ] == [100]


class _FakePreviewGateway:
    """In-memory gateway double: ready resolution + scripted stream.

    ``gate`` holds the stream BEFORE the first chunk; ``mid_gate`` holds it
    between the first chunk and the rest; ``error`` raises before any chunk
    unless ``error_after_first`` is set, in which case the first chunk is
    yielded and the error raised on the next pull. ``stream_failures`` makes
    that many stream_chat calls raise before any chunk, then later calls
    succeed (exercises the non-streaming retry). ``selections`` records every
    selection passed to resolve_for_send so tests can assert the retry's
    ``streaming`` flag.
    """

    def __init__(
        self,
        chunks=("Hello, ", "world."),
        gate=None,
        mid_gate=None,
        error=None,
        resolve_error=None,
        error_after_first=False,
        stream_failures=0,
    ):
        self.chunks = chunks
        self.gate = gate
        self.mid_gate = mid_gate
        self.error = error
        self.resolve_error = resolve_error
        self.error_after_first = error_after_first
        self.stream_failures = stream_failures
        self.requests: list[list[dict]] = []
        self.selections: list = []
        self.closed = False

    async def resolve_for_send(self, selection):
        from tldw_chatbook.Chat.console_provider_gateway import (
            ConsoleProviderResolution,
        )

        self.selections.append(selection)
        if self.resolve_error is not None:
            raise self.resolve_error
        return ConsoleProviderResolution(
            provider="openai", base_url="", model="test-model", ready=True
        )

    async def stream_chat(self, resolution, messages, **_kwargs):
        self.requests.append([dict(m) for m in messages])
        if self.gate is not None:
            await self.gate.wait()
        if self.stream_failures > 0:
            self.stream_failures -= 1
            raise RuntimeError("stream transport failed")
        if self.error is not None and not self.error_after_first:
            raise self.error
        for index, chunk in enumerate(self.chunks):
            if index == 1 and self.mid_gate is not None:
                await self.mid_gate.wait()
            yield chunk
            if index == 0 and self.error is not None and self.error_after_first:
                raise self.error

    async def aclose(self):
        self.closed = True


class ReadinessMapPreviewGateway(_FakePreviewGateway):
    """Fake gateway whose readiness depends on the selection's provider.

    Providers in ``ready_providers`` resolve ready; anything else resolves
    blocked with Console-style visible copy, so tests can drive the
    character-defaults -> chat_defaults fallback (task-425).
    """

    def __init__(self, ready_providers, resolve_error_providers=None, **kwargs):
        super().__init__(**kwargs)
        self.ready_providers = {p.lower() for p in ready_providers}
        self.resolve_error_providers = {
            p.lower() for p in (resolve_error_providers or set())
        }

    async def resolve_for_send(self, selection):
        from tldw_chatbook.Chat.console_provider_gateway import (
            ConsoleProviderResolution,
        )

        self.selections.append(selection)
        provider = (selection.provider or "").lower()
        if provider in self.resolve_error_providers:
            raise RuntimeError(f"{provider} resolution exploded")
        if provider in self.ready_providers:
            return ConsoleProviderResolution(
                provider=provider,
                base_url="",
                model=selection.explicit_model or "test-model",
                ready=True,
            )
        return ConsoleProviderResolution(
            provider=provider,
            base_url="",
            model=selection.explicit_model or "",
            ready=False,
            visible_copy=f"{provider or 'provider'} is not ready: Missing API key.",
        )


class TestPreviewIntegration:
    """Ephemeral preview-conversation pane wiring on the screen (Task 13)."""

    async def test_preview_pane_anchors_top_of_center_canvas(
        self, mock_app_instance, stub_characters
    ):
        """F-039: the preview affordance is attached to the canvas it previews -
        the toggle sits immediately above the center detail stack, not stranded
        at the bottom of the work area. (Moved verbatim from the deleted
        test_personas_library_toolbar_layout.py, frame slice B2b.)"""
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test(size=(170, 50)) as pilot:
            screen = await _mounted(pilot)
            work_area = screen.query_one("#personas-work-area")
            preview = screen.query_one("#personas-preview-pane")
            stack = screen.query_one("#personas-detail-stack")
            # Inside the center column...
            assert preview.region.x >= work_area.region.x
            assert preview.region.x + preview.region.width <= (
                work_area.region.x + work_area.region.width
            )
            # ...and flush against the top of the detail stack (adjacent edges).
            assert preview.region.y + preview.region.height == stack.region.y
            # The toggle reads as an expand/collapse section header, and
            # (task-2234) its label states the payoff, not the feature name.
            toggle = screen.query_one("#personas-preview-toggle", Button)
            assert str(toggle.label) == "▸ Try a test chat (nothing saved)"
            await pilot.click("#personas-preview-toggle")
            await pilot.pause()
            assert str(toggle.label) == "▾ Try a test chat (nothing saved)"
            assert screen.query_one("#personas-preview-body").display is True

    @pytest.fixture
    def stub_conversations(self, monkeypatch):
        monkeypatch.setattr(
            "tldw_chatbook.UI.Screens.personas_screen.PersonasScreen._character_db", lambda _self: object()
        )
        _install_conversation_db(monkeypatch, [])

    async def _select_first_character(self, pilot):
        screen = await _mounted(pilot)
        await pilot.pause()
        await select_roleplay_item(pilot, pilot.app.screen, "character:1", via="click")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        return screen

    async def test_preview_logic_is_owned_by_controller(
        self, mock_app_instance, stub_characters
    ):
        from tldw_chatbook.UI.Persona_Modules.personas_preview_controller import (
            PersonasPreviewController,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            assert isinstance(screen.preview, PersonasPreviewController)
            assert screen.preview.screen is screen

    async def test_preview_pane_is_mounted_in_work_area(
        self, mock_app_instance, stub_characters
    ):
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            pane = screen.query_one("#personas-preview-pane", PersonasPreviewPane)
            work_area = screen.query_one("#personas-work-area")
            assert pane in work_area.children

    async def test_mode_switch_resets_stale_character_speaker_label(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        # task-437: after selecting a character then leaving Characters mode,
        # the preview must not keep the previous character's speaker label
        # (else a persona Test Reply would render under the stale name).
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            pane = screen.query_one("#personas-preview-pane", PersonasPreviewPane)
            assert pane._character_label == "Detective Sam"
            await screen._apply_mode("personas")
            await pilot.pause()
            assert pane._character_label == "character"

    async def test_delete_selected_character_resets_speaker_label(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        # task-437 review: deleting the selected character drops its speaker
        # label so a later Test Reply isn't labelled with the deleted name (the
        # preview stays live/visible in Characters mode).
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            pane = screen.query_one("#personas-preview-pane", PersonasPreviewPane)
            assert pane._character_label == "Detective Sam"
            await screen._after_delete("character")
            await pilot.pause()
            assert pane._character_label == "character"

    async def test_greeting_seeds_after_character_load(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """The greeting seeds once the load worker delivers the full card.

        ``load_character`` only schedules a thread worker, so the full record
        (with ``first_message``) is not available synchronously at selection
        time; the screen must seed from the load-completion message instead.
        """
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            await pilot.pause()
            pane = screen.query_one(PersonasPreviewPane)
            assert (
                "Detective Sam: The name's Detective Sam. Who's asking?"
                in pane.transcript_text()
            )

    async def test_reselect_does_not_duplicate_greeting(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Re-selecting a character seeds exactly one greeting line."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        async def _select(pilot, row_id):
            await select_roleplay_item(pilot, pilot.app.screen, row_id, via="click")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            await pilot.pause()

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            await pilot.pause()
            await _select(pilot, "character:2")
            await _select(pilot, "character:1")
            pane = screen.query_one(PersonasPreviewPane)
            greeting_line = "Detective Sam: The name's Detective Sam. Who's asking?"
            lines = [line for line in pane.transcript_text().splitlines() if line]
            assert lines == [greeting_line]

    async def test_reset_after_character_reload_uses_updated_greeting(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """A same-character reload refreshes Reset's stored greeting seed.

        Args:
            mock_app_instance: Fixture providing the app object used by the
                mounted Personas test app.
            stub_characters: Fixture stubbing local character list/load data.
            stub_conversations: Fixture stubbing character conversation data.
        """
        from tldw_chatbook.UI.CCP_Modules.ccp_messages import CharacterMessage
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            pane = screen.query_one(PersonasPreviewPane)
            assert (
                "Detective Sam: The name's Detective Sam. Who's asking?"
                in pane.transcript_text()
            )

            screen.post_message(
                CharacterMessage.Loaded(
                    "1",
                    {
                        "id": 1,
                        "name": "Detective Sam",
                        "first_message": "Edited opener from {{char}} to {{user}}.",
                        "version": 2,
                    },
                )
            )
            await pilot.pause()
            assert pane.transcript_text() == (
                "Detective Sam: The name's Detective Sam. Who's asking?"
            )
            screen.query_one("#personas-preview-reset", Button).press()
            await pilot.pause()

            assert pane.transcript_text() == (
                "Detective Sam: Edited opener from Detective Sam to User."
            )

    async def test_alternate_greeting_selector_seeds_and_reset_returns_to_choice(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """TASK-438: picking an alternate greeting re-seeds the preview, and
        Reset returns to the CHOSEN greeting, not the primary."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            pane = screen.query_one("#personas-preview-pane", PersonasPreviewPane)
            assert screen.query_one("#personas-preview-greeting-row").display is True
            # choose alternate index 1
            await screen.preview.handle_greeting_selected(1)
            await pilot.pause()
            assert "An alternate opener." in pane.transcript_text()
            # send a turn, then Reset -> returns to the CHOSEN alternate, not primary
            pane.append_user("hi")
            pane.append_reply("hello")
            await pilot.pause()
            await pane.reset()
            await pilot.pause()
            assert "An alternate opener." in pane.transcript_text()
            assert "hi" not in pane.transcript_text()

    async def test_reload_preserves_chosen_alternate_greeting(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """TASK-438 review: a same-character reload (edit+save) that preserves the
        in-progress transcript keeps the CHOSEN alternate greeting, so Reset still
        returns to it rather than silently reverting to the primary."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            pane = screen.query_one("#personas-preview-pane", PersonasPreviewPane)
            await screen.preview.handle_greeting_selected(1)  # choose alternate
            await pilot.pause()
            pane.append_user("hi")
            pane.append_reply("hello")
            await pilot.pause()
            # Same-character reload (the task-437 preserve path): CharacterMessage.Loaded
            await screen.preview.handle_character_loaded(
                character_id="1",
                card_data={
                    "name": "Detective Sam",
                    "first_message": "The name's {{char}}. Who's asking?",
                    "alternate_greetings": ["An alternate opener.", "A third opener."],
                },
            )
            await pilot.pause()
            # the chosen index is preserved (selector + Reset seed), not reset to 0
            assert screen.preview._current_greeting_index == 1
            await pane.reset()
            await pilot.pause()
            assert "An alternate opener." in pane.transcript_text()
            assert "Who's asking" not in pane.transcript_text()

    async def test_reload_via_real_select_does_not_wipe_transcript(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """TASK-438 review: choosing an alternate through the REAL Select widget
        then a same-character reload must NOT wipe the in-progress transcript —
        the programmatic set_options() must not fire a spurious re-seed."""
        from textual.widgets import Select
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            pane = screen.query_one("#personas-preview-pane", PersonasPreviewPane)
            # pick alternate index 1 via the real widget (fires Select.Changed)
            pane.query_one("#personas-preview-greeting-select", Select).value = 1
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            pane.append_user("hi")
            pane.append_reply("hello")
            await pilot.pause()
            # same-character reload (edit+save path)
            await screen.preview.handle_character_loaded(
                character_id="1",
                card_data={
                    "name": "Detective Sam",
                    "first_message": "The name's {{char}}. Who's asking?",
                    "alternate_greetings": ["An alternate opener.", "A third opener."],
                },
            )
            await pilot.pause()
            text = pane.transcript_text()
            assert "hi" in text and "hello" in text  # conversation survived
            assert screen.preview._current_greeting_index == 1

    async def test_greeting_selector_hidden_without_alternates(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """A character without ``alternate_greetings`` keeps the row hidden."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:2", via="click"
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            screen.query_one("#personas-preview-pane", PersonasPreviewPane)
            assert screen.query_one("#personas-preview-greeting-row").display is False

    async def _readout_text(self, screen):
        from textual.widgets import Static as _Static

        return str(screen.query_one("#personas-preview-provider", _Static).renderable)

    async def test_provider_readout_shows_character_and_fallback(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """The readout names the character provider/model and fallback target
        (task-426)."""
        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "llama_cpp", "model": "local.gguf"},
        }
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            text = await self._readout_text(screen)
            assert "Anthropic" in text
            assert "claude-3-haiku" in text
            # The Console-default fallback target is named too.
            assert "llama.cpp" in text

    async def test_provider_readout_no_fallback_note_when_same_provider(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """No fallback note when chat_defaults matches character_defaults."""
        mock_app_instance.app_config = {
            "character_defaults": {"provider": "openai", "model": "gpt-4o"},
            "chat_defaults": {"provider": "openai", "model": "gpt-4o"},
        }
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            text = await self._readout_text(screen)
            assert "OpenAI" in text
            assert "gpt-4o" in text
            assert "Console default" not in text

    async def test_provider_readout_falls_to_chat_when_no_character_provider(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """With no character provider, the chat default is what answers."""
        mock_app_instance.app_config = {
            "character_defaults": {},
            "chat_defaults": {"provider": "llama_cpp", "model": "local.gguf"},
        }
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            text = await self._readout_text(screen)
            assert "llama.cpp" in text
            assert "local.gguf" in text
            assert "Console default" in text

    async def test_provider_readout_uses_effective_provider_model(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """The readout and send share the model inherited from provider config."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )

        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic"},
            "api_settings": {
                "anthropic": {"model": "claude-3-5-haiku-latest"},
            },
        }
        fake = ReadinessMapPreviewGateway(ready_providers={"anthropic"})
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            text = await self._readout_text(screen)
            assert text == "Provider: Anthropic / claude-3-5-haiku-latest"

            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert fake.selections[0].provider == "anthropic"
            assert fake.selections[0].explicit_model is None
            assert fake.selections[0].configured_model == "claude-3-5-haiku-latest"

    async def test_provider_readout_normalizes_whitespace_defaults(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Readout and send normalize whitespace before Console resolution."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )

        mock_app_instance.app_config = {
            "character_defaults": {"provider": "   ", "model": " ignored "},
            "chat_defaults": {
                "provider": "  llama_cpp  ",
                "model": "  local.gguf  ",
            },
        }
        fake = ReadinessMapPreviewGateway(ready_providers={"llama_cpp"})
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            text = await self._readout_text(screen)
            assert text == "Provider: llama.cpp / local.gguf (Console default)"
            assert screen.preview._readout_nav_provider == "llama_cpp"

            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert [selection.provider for selection in fake.selections] == [
                "",
                "llama_cpp",
            ]
            fallback = fake.selections[-1]
            assert fallback.explicit_model == "local.gguf"
            assert fake.requests, "Normalized fallback selection should answer"

    async def test_configure_button_navigates_to_settings_providers(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """The Configure affordance deep-links to Settings > Providers & Models
        with the character provider preselected (task-426)."""
        from textual.widgets import Button

        from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
        from tldw_chatbook.state.settings_config_models import (
            SettingsCategoryId,
        )

        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "llama_cpp", "model": "local.gguf"},
        }
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            posted: list[NavigateToScreen] = []
            original = screen.post_message

            def _record(message):
                if isinstance(message, NavigateToScreen):
                    posted.append(message)
                return original(message)

            screen.post_message = _record
            screen.query_one("#personas-preview-configure", Button).press()
            await pilot.pause()
            assert posted, "Configure should post a navigation message"
            nav = posted[-1]
            assert nav.screen_name == "settings"
            category = nav.screen_context.get("category")
            category_value = getattr(category, "value", category)
            assert category_value == SettingsCategoryId.PROVIDERS_MODELS.value
            assert nav.screen_context.get("provider") == "anthropic"

    async def test_post_send_readout_reflects_resolved_fallback_provider(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """After a fallback reply, the readout reflects the provider that
        actually answered (task-425/426)."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )

        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "llama_cpp", "model": "local.gguf"},
        }
        fake = ReadinessMapPreviewGateway(ready_providers={"llama_cpp"})
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            text = await self._readout_text(screen)
            assert "llama.cpp" in text
            assert "Console default" in text
            # Configure still targets the character-configured provider (the
            # one to make ready), not the fallback that happened to answer.
            assert screen.preview._readout_nav_provider == "anthropic"

    async def test_blocked_provider_shows_readable_status(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """An unconfigured provider yields readable copy, never a traceback."""
        from textual.widgets import Static as _Static

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )

        # No character_defaults in config -> empty provider -> blocked.
        mock_app_instance.app_config = {}
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            status = str(
                screen.query_one("#personas-preview-status", _Static).renderable
            )
            assert status.strip()
            assert "Traceback" not in status

    async def test_reply_flow_appends_reply_and_history(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        fake = _FakePreviewGateway()
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            screen.post_message(PreviewReplyRequested("Hi there"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            pane = screen.query_one(PersonasPreviewPane)
            assert "Detective Sam: Hello, world." in pane.transcript_text()
            assert screen.preview.history == [
                {"role": "user", "content": "Hi there"},
                {"role": "assistant", "content": "Hello, world."},
            ]
            from textual.widgets import Static as _Static

            assert (
                str(screen.query_one("#personas-preview-status", _Static).renderable)
                == "Ready"
            )
            # The provider saw the system prompt followed by the history.
            assert fake.requests and fake.requests[0][0]["role"] == "system"
            assert fake.requests[0][1] == {"role": "user", "content": "Hi there"}

    async def test_reply_streams_progressively_into_one_line(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Chunks render as they arrive, updating ONE growing character line."""
        import asyncio

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        mid_gate = asyncio.Event()
        fake = _FakePreviewGateway(mid_gate=mid_gate)
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            pane = screen.query_one(PersonasPreviewPane)
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            # The first chunk must be visible WHILE the stream is held open.
            for _ in range(50):
                if "Detective Sam: Hello, " in pane.transcript_text():
                    break
                await pilot.pause()
            assert "Detective Sam: Hello, " in pane.transcript_text()
            # History gets the consolidated entry only at the end.
            assert not any(
                entry["role"] == "assistant" for entry in screen.preview.history
            )
            mid_gate.set()
            await app.workers.wait_for_complete()
            await pilot.pause()
            lines = pane.transcript_text().splitlines()
            assert lines.count("Detective Sam: Hello, world.") == 1
            assert "Detective Sam: Hello, " not in [
                line for line in lines if line != "Detective Sam: Hello, world."
            ]
            assert screen.preview.history[-1] == {
                "role": "assistant",
                "content": "Hello, world.",
            }

    async def test_reset_mid_stream_removes_partial_line(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Reset after the first chunk landed must drop the partial line."""
        import asyncio

        from textual.widgets import Button as _Button

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        mid_gate = asyncio.Event()
        fake = _FakePreviewGateway(mid_gate=mid_gate)
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            pane = screen.query_one(PersonasPreviewPane)
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            for _ in range(50):
                if "Detective Sam: Hello, " in pane.transcript_text():
                    break
                await pilot.pause()
            assert "Detective Sam: Hello, " in pane.transcript_text()
            screen.query_one("#personas-preview-reset", _Button).press()
            await pilot.pause()
            mid_gate.set()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert "Hello" not in pane.transcript_text()
            assert pane.transcript_text() == (
                "Detective Sam: The name's Detective Sam. Who's asking?"
            )
            assert not any(
                entry["role"] == "assistant" for entry in screen.preview.history
            )

    async def test_selection_change_mid_stream_removes_partial_line(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """A selection move after the first chunk must drop the partial line."""
        import asyncio

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        mid_gate = asyncio.Event()
        fake = _FakePreviewGateway(mid_gate=mid_gate)
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            pane = screen.query_one(PersonasPreviewPane)
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            for _ in range(50):
                if "Detective Sam: Hello, " in pane.transcript_text():
                    break
                await pilot.pause()
            assert "Detective Sam: Hello, " in pane.transcript_text()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:2", via="click"
            )
            await pilot.pause()
            mid_gate.set()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert "Hello" not in pane.transcript_text()
            assert not any(
                entry["role"] == "assistant" for entry in screen.preview.history
            )

    async def test_error_mid_stream_removes_partial_line(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """A provider error after the first chunk must not leave a dangling
        partial line; status shows the recovery copy and the orphaned user
        history entry is popped."""
        from textual.widgets import Static as _Static

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        fake = _FakePreviewGateway(
            error=RuntimeError("provider exploded"), error_after_first=True
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            pane = screen.query_one(PersonasPreviewPane)
            assert "Hello" not in pane.transcript_text()
            assert screen.preview.history == []
            status = str(
                screen.query_one("#personas-preview-status", _Static).renderable
            )
            assert "Provider error" in status

    async def test_provider_failure_logs_native_exception_with_preview_context(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Provider failures include Loguru-native exceptions and safe context."""
        from loguru import logger as loguru_logger

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )

        records: list[dict[str, Any]] = []
        sink_id = loguru_logger.add(
            lambda message: records.append(message.record), level="ERROR"
        )
        mock_app_instance.app_config = {
            "character_defaults": {
                "provider": "openai",
                "model": "gpt-4o-mini",
            }
        }
        fake = _FakePreviewGateway(error=RuntimeError("provider exploded"))
        app = PersonasTestApp(mock_app_instance)
        try:
            async with app.run_test(size=(160, 50)) as pilot:
                screen = await self._select_first_character(pilot)
                screen.preview.ensure_gateway = lambda: fake
                screen.post_message(PreviewReplyRequested("Hi"))
                await pilot.pause()
                await app.workers.wait_for_complete()
                await pilot.pause()
        finally:
            loguru_logger.remove(sink_id)

        stream_failure = next(
            record
            for record in records
            if record["message"]
            == "Preview provider call failed; retrying without streaming."
        )
        retry_failure = next(
            record
            for record in records
            if record["message"] == "Preview non-streaming retry failed."
        )
        assert stream_failure["exception"] is not None
        assert retry_failure["exception"] is not None
        extra = stream_failure["extra"]
        assert extra["attempt"] == "streaming"
        assert extra["streaming"] is True
        assert retry_failure["extra"]["attempt"] == "non_streaming"
        assert retry_failure["extra"]["streaming"] is False
        assert extra["provider"] == "openai"
        assert extra["model"] == "gpt-4o-mini"
        assert extra["selection_kind"] == "character"
        assert extra["selection_id"] == "1"
        assert extra["resolved_provider"] == "openai"
        assert extra["resolved_model"] == "test-model"
        assert isinstance(extra["generation"], int)

    async def test_resolution_failure_logs_safe_preview_context(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Resolution exceptions retain the standard structured preview context."""
        from loguru import logger as loguru_logger

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )

        records: list[dict[str, Any]] = []
        sink_id = loguru_logger.add(
            lambda message: records.append(message.record), level="ERROR"
        )
        mock_app_instance.app_config = {
            "character_defaults": {
                "provider": "anthropic",
                "model": "claude-3-haiku",
            },
            "chat_defaults": {
                "provider": "llama_cpp",
                "model": "local.gguf",
                "streaming": False,
            },
        }
        fake = ReadinessMapPreviewGateway(
            ready_providers=set(),
            resolve_error_providers={"llama_cpp"},
        )
        app = PersonasTestApp(mock_app_instance)
        try:
            async with app.run_test(size=(160, 50)) as pilot:
                screen = await self._select_first_character(pilot)
                screen.preview.ensure_gateway = lambda: fake
                screen.post_message(PreviewReplyRequested("Hi"))
                await pilot.pause()
                await app.workers.wait_for_complete()
                await pilot.pause()
        finally:
            loguru_logger.remove(sink_id)

        failure = next(
            record
            for record in records
            if record["message"] == "Preview provider resolution failed."
        )
        assert failure["exception"] is not None
        extra = failure["extra"]
        assert extra["operation"] == "personas_preview_reply"
        assert extra["provider"] == "llama_cpp"
        assert extra["model"] == "local.gguf"
        assert extra["selection_kind"] == "character"
        assert extra["selection_id"] == "1"
        assert extra["streaming"] is False
        assert extra["attempt"] == "resolve"
        assert isinstance(extra["generation"], int)

    async def test_unready_character_provider_falls_back_to_chat_defaults(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """The preview falls back to a ready chat_defaults provider (task-425).

        First-run configs carry the shipped ``[character_defaults]`` template
        (Anthropic) verbatim, so the fallback keys on readiness, not on the
        section's presence.
        """
        from textual.widgets import Static as _Static

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {
                "provider": "llama_cpp",
                "model": "local.gguf",
                "streaming": False,
                "temperature": 0.42,
                "top_p": 0.77,
                "max_tokens": 321,
            },
            "api_settings": {
                "llama_cpp": {"api_url": "http://127.0.0.1:8181/v1/chat/completions"}
            },
        }
        fake = ReadinessMapPreviewGateway(ready_providers={"llama_cpp"})
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            pane = screen.query_one(PersonasPreviewPane)
            assert "Detective Sam: Hello, world." in pane.transcript_text()
            assert [s.provider for s in fake.selections] == ["anthropic", "llama_cpp"]
            fallback = fake.selections[-1]
            assert fallback.explicit_model == "local.gguf"
            assert fallback.base_url == "http://127.0.0.1:8181"
            assert fallback.streaming is False
            assert fallback.temperature == 0.42
            assert fallback.top_p == 0.77
            assert fallback.max_tokens == 321
            status = str(
                screen.query_one("#personas-preview-status", _Static).renderable
            )
            assert "via Console default" in status
            assert "llama_cpp" in status

    async def test_ready_character_provider_wins_over_chat_defaults(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """A usable character_defaults provider is used without fallback."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        mock_app_instance.app_config = {
            "character_defaults": {
                "provider": "anthropic",
                "model": "claude-3-haiku",
                "streaming": False,
                "temperature": 0.81,
                "top_p": 0.88,
                "max_tokens": 2048,
            },
            "chat_defaults": {
                "provider": "llama_cpp",
                "model": "local.gguf",
                "streaming": True,
                "temperature": 0.2,
            },
        }
        fake = ReadinessMapPreviewGateway(ready_providers={"anthropic", "llama_cpp"})
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            pane = screen.query_one(PersonasPreviewPane)
            assert "Detective Sam: Hello, world." in pane.transcript_text()
            assert [s.provider for s in fake.selections] == ["anthropic"]
            character_selection = fake.selections[0]
            assert character_selection.streaming is False
            assert character_selection.temperature == 0.81
            assert character_selection.top_p == 0.88
            assert character_selection.max_tokens == 2048

    async def test_both_providers_unready_names_settings_remedy(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """When neither provider is ready the status points at Settings."""
        from textual.widgets import Static as _Static

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )

        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "llama_cpp", "model": "local.gguf"},
        }
        fake = ReadinessMapPreviewGateway(ready_providers=set())
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            status = str(
                screen.query_one("#personas-preview-status", _Static).renderable
            )
            assert "Settings" in status
            assert "Traceback" not in status
            # Both providers were attempted before giving up.
            assert [s.provider for s in fake.selections] == ["anthropic", "llama_cpp"]
            # The surfaced blocker is the chat_defaults provider the user
            # actually configured, not the shipped character default.
            assert "llama_cpp" in status
            assert "anthropic" not in status

    async def test_fallback_provider_survives_non_streaming_retry(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """A streaming failure re-resolves the fallback provider, not the
        character default (task-425)."""
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        mock_app_instance.app_config = {
            "character_defaults": {"provider": "anthropic", "model": "claude-3-haiku"},
            "chat_defaults": {"provider": "llama_cpp", "model": "local.gguf"},
        }
        # First stream_chat raises -> non-streaming retry re-resolves.
        fake = ReadinessMapPreviewGateway(
            ready_providers={"llama_cpp"}, stream_failures=1
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            pane = screen.query_one(PersonasPreviewPane)
            assert "Detective Sam: Hello, world." in pane.transcript_text()
            # anthropic (unready) -> llama_cpp (ready, streaming) ->
            # llama_cpp (non-streaming retry re-resolve).
            assert [s.provider for s in fake.selections] == [
                "anthropic",
                "llama_cpp",
                "llama_cpp",
            ]
            assert fake.selections[-1].streaming is False

    async def test_draft_aware_system_prompt_uses_editor_data(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        from textual.widgets import TextArea as _TextArea

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            EditCharacterRequested,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.post_message(EditCharacterRequested("1"))
            await pilot.pause()
            assert screen._edit_mode == "edit"
            editor = screen.query_one(PersonasCharacterEditorWidget)
            editor.query_one(
                "#personas-char-editor-description", _TextArea
            ).text = "Draft noir vibes, unsaved."
            await pilot.pause()
            prompt = screen.preview.system_prompt()
            assert "Draft noir vibes, unsaved." in prompt

    @pytest.mark.bootstrap_profile
    async def test_open_in_console_stages_preview_transcript(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        from textual.widgets import Button as _Button

        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        app = PersonasTestApp(mock_app_instance)
        app.open_chat_with_handoff = Mock()
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            pane = screen.query_one(PersonasPreviewPane)
            pane.append_user("Hi")
            pane.append_reply("Hello.")
            await pilot.pause()
            screen.query_one("#personas-preview-open-console", _Button).press()
            await pilot.pause()
        app.open_chat_with_handoff.assert_called_once()
        payload = app.open_chat_with_handoff.call_args.args[0]
        assert payload.source == "personas"
        assert payload.item_type == "preview-conversation"
        assert payload.title == "Personas preview conversation"
        assert "User: Hi" in payload.body
        assert "Detective Sam: Hello." in payload.body
        assert payload.suggested_prompt == "Continue this conversation in character."

    async def test_stale_reply_is_dropped_after_selection_change(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        import asyncio

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        gate = asyncio.Event()
        fake = _FakePreviewGateway(gate=gate)
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            # Let the worker reach the gated stream deterministically.
            for _ in range(50):
                if fake.requests:
                    break
                await pilot.pause()
            assert fake.requests
            # Selection changes while the stream is in flight. The gated
            # preview worker is still running, so release the gate BEFORE
            # waiting for workers (waiting first deadlocks the test).
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:2", via="click"
            )
            await pilot.pause()
            gate.set()
            await app.workers.wait_for_complete()
            await pilot.pause()
            pane = screen.query_one(PersonasPreviewPane)
            assert "Detective Sam: Hello, world." not in pane.transcript_text()
            assert not any(
                entry["role"] == "assistant" for entry in screen.preview.history
            )
            from textual.widgets import Static as _Static

            assert (
                str(screen.query_one("#personas-preview-status", _Static).renderable)
                != "Ready"
            )

    async def test_reset_and_mode_switch_clear_history(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewResetRequested,
        )

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.history.append({"role": "user", "content": "Hi"})
            screen.post_message(PreviewResetRequested())
            await pilot.pause()
            assert screen.preview.history == []
            screen.preview.history.append({"role": "user", "content": "Hi again"})
            await screen._apply_mode("prompts")
            await pilot.pause()
            assert screen.preview.history == []

    async def test_reset_mid_stream_drops_late_reply(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Reset while a reply streams must invalidate the in-flight worker.

        The selection key alone cannot catch this: Reset keeps the same
        (kind, id), so without a generation bump (and group cancel) the late
        reply would land in the freshly cleared history/transcript.
        """
        import asyncio

        from textual.widgets import Button as _Button

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        gate = asyncio.Event()
        fake = _FakePreviewGateway(gate=gate)
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            # Let the worker reach the gated stream deterministically.
            for _ in range(50):
                if fake.requests:
                    break
                await pilot.pause()
            assert fake.requests
            # Reset while the stream is held at the gate.
            screen.query_one("#personas-preview-reset", _Button).press()
            await pilot.pause()
            gate.set()
            await app.workers.wait_for_complete()
            await pilot.pause()
            pane = screen.query_one(PersonasPreviewPane)
            assert "Detective Sam: Hello, world." not in pane.transcript_text()
            assert not any(
                entry["role"] == "assistant" for entry in screen.preview.history
            )

    async def test_error_pops_orphaned_user_history_entry(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """A provider error must not leave an unanswered user turn in history.

        The transcript keeps the user's line (they did say it), but the
        history entry is popped so a retry does not send [user, user].
        """
        from textual.widgets import Button as _Button, Static as _Static

        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        fake = _FakePreviewGateway(error=RuntimeError("provider exploded"))
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            pane = screen.query_one(PersonasPreviewPane)
            pane.expand()
            await pilot.pause()
            screen.query_one("#personas-preview-input", Input).value = "Hi"
            screen.query_one("#personas-preview-test-reply", _Button).press()
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            # History: no trailing unanswered user entry.
            assert not any(entry["role"] == "user" for entry in screen.preview.history)
            # Transcript: the user line stays visible.
            assert "User: Hi" in pane.transcript_text()
            status = str(
                screen.query_one("#personas-preview-status", _Static).renderable
            )
            assert status.strip()
            assert "Traceback" not in status

    async def test_stream_failure_falls_back_to_non_streaming_once(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """A failed stream retries exactly once with streaming disabled."""
        from textual.widgets import Static as _Static

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        fake = _FakePreviewGateway(stream_failures=1)
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            # Both attempts resolved; the retry disabled streaming.
            assert [s.streaming for s in fake.selections] == [True, False]
            assert len(fake.requests) == 2
            pane = screen.query_one(PersonasPreviewPane)
            assert "Detective Sam: Hello, world." in pane.transcript_text()
            assert screen.preview.history[-1] == {
                "role": "assistant",
                "content": "Hello, world.",
            }
            assert (
                str(screen.query_one("#personas-preview-status", _Static).renderable)
                == "Ready"
            )

    async def test_both_attempts_failing_keeps_error_semantics(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """When the non-streaming retry also fails the existing error
        semantics apply: orphan user turn popped, readable error status."""
        from textual.widgets import Static as _Static

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        fake = _FakePreviewGateway(error=RuntimeError("provider exploded"))
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            # Streaming attempt + one non-streaming retry, no more.
            assert [s.streaming for s in fake.selections] == [True, False]
            assert len(fake.requests) == 2
            assert screen.preview.history == []
            pane = screen.query_one(PersonasPreviewPane)
            assert "Hello" not in pane.transcript_text()
            status = str(
                screen.query_one("#personas-preview-status", _Static).renderable
            )
            assert "Provider error" in status

    async def test_empty_reply_sets_status_without_bare_line(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """An empty stream must not append a bare transcript line or history entry."""
        from textual.widgets import Static as _Static

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_preview_pane import (
            PersonasPreviewPane,
        )

        fake = _FakePreviewGateway(chunks=())
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            pane = screen.query_one(PersonasPreviewPane)
            assert all(
                line.strip() != "character:"
                for line in pane.transcript_text().splitlines()
            )
            assert not any(
                entry["role"] == "assistant" for entry in screen.preview.history
            )
            assert (
                str(screen.query_one("#personas-preview-status", _Static).renderable)
                == "No reply received"
            )

    async def test_unmount_closes_gateway(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Leaving the screen releases the preview gateway's HTTP client."""
        fake = _FakePreviewGateway()
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.gateway = fake
        assert fake.closed is True

    async def test_double_fire_coalesces_user_turns(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """An exclusive-cancelled predecessor leaves back-to-back user turns;
        the replacement worker must coalesce them so strict providers never
        see [user, user]."""
        import asyncio

        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            PreviewReplyRequested,
        )

        gate = asyncio.Event()
        fake = _FakePreviewGateway(gate=gate)
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            screen.preview.ensure_gateway = lambda: fake
            screen.post_message(PreviewReplyRequested("Hi"))
            await pilot.pause()
            for _ in range(50):
                if fake.requests:
                    break
                await pilot.pause()
            assert len(fake.requests) == 1
            # Second request while the first is gated: exclusive=True cancels
            # the first worker, and the second sees history [user, user].
            screen.post_message(PreviewReplyRequested("Again"))
            await pilot.pause()
            for _ in range(50):
                if len(fake.requests) >= 2:
                    break
                await pilot.pause()
            assert len(fake.requests) == 2
            gate.set()
            await app.workers.wait_for_complete()
            await pilot.pause()
            user_messages = [m for m in fake.requests[1] if m["role"] == "user"]
            assert user_messages == [{"role": "user", "content": "Hi\nAgain"}]


def _stub_persona_deletes(service, count=3, on_reload=None) -> list[str]:
    """Serve the first ``count`` of three personas; deleted ids land in the list returned.

    A list read after a delete first awaits ``on_reload`` when given: the
    TASK-47523 tests hold or supersede the post-delete reload there.
    """
    profiles = [
        dict(PROFILE),
        {"id": "p-2", "name": "Mentor", "description": "Guides"},
        {"id": "p-3", "name": "Scout", "description": "Explores"},
    ][:count]
    deleted: list[str] = []

    async def _list(**_kwargs):
        if deleted and on_reload is not None:
            await on_reload()
        live = [dict(p) for p in profiles if p["id"] not in deleted]
        return {"items": live, "total": len(live)}

    async def _get(persona_id, **_kwargs):
        return next(dict(p) for p in profiles if p["id"] == persona_id)

    async def _delete(persona_id, **_kwargs):
        deleted.append(str(persona_id))
        return {"status": "deleted", "persona_id": persona_id}

    service.list_persona_profiles = AsyncMock(side_effect=_list)
    service.get_persona_profile = AsyncMock(side_effect=_get)
    service.delete_persona_profile = AsyncMock(side_effect=_delete)
    return deleted


class TestDelete:
    """Confirmed delete for characters and persona profiles (Task 14).

    The confirmation dialog itself is bypassed by replacing the screen's
    ``_confirm_delete`` helper, the same way the import/export tests bypass
    the file dialogs by calling the path-based methods directly.
    """

    @pytest.fixture
    def stub_conversations(self, monkeypatch):
        monkeypatch.setattr(
            "tldw_chatbook.UI.Screens.personas_screen.PersonasScreen._character_db", lambda _self: object()
        )
        _install_conversation_db(
            monkeypatch, [_conversation_record(1, title="First case")]
        )

    @staticmethod
    def _capture_notifications(app) -> list[tuple[str, str]]:
        captured: list[tuple[str, str]] = []
        app.notify = lambda message, severity="information", **kwargs: captured.append(
            (str(message), severity)
        )
        return captured

    @staticmethod
    def _bypass_confirm(screen, result: bool) -> None:
        async def _confirm(name: str) -> bool:
            return result

        screen._confirm_delete = _confirm

    async def _select_first_character(self, pilot):
        screen = await _mounted(pilot)
        await pilot.pause()
        await select_roleplay_item(pilot, pilot.app.screen, "character:1", via="click")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        return screen

    async def _select_profile(self, pilot):
        screen = await _mounted(pilot)
        await pilot.pause()
        await pilot.click("#personas-mode-personas")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await select_roleplay_item(pilot, pilot.app.screen, "persona:p-1", via="click")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        return screen

    @staticmethod
    async def _press_delete(pilot, screen):
        screen.query_one("#personas-delete", Button).press()
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

    async def test_delete_character_soft_deletes_and_clears(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        deleted: list[tuple] = []

        def fake_delete(_db, character_id, expected_version):
            deleted.append((character_id, expected_version))
            return True

        monkeypatch.setattr(character_handler_module, "delete_character", fake_delete)

        def fetch_all_post_delete(_db):
            characters = [dict(c) for c in CHARACTERS]
            if deleted:
                characters = [c for c in characters if str(c["id"]) != "1"]
            return characters

        monkeypatch.setattr(
            character_handler_module, "fetch_all_characters", fetch_all_post_delete
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            # Sanity: the conversations panel has rows before the delete.
            assert screen.query_one("#personas-conversations-list").children
            self._bypass_confirm(screen, True)
            await self._press_delete(pilot, screen)
            # delete_character received the id and the FULL record's version.
            assert deleted == [("1", 1)]
            # Selection cleared, view mode, center pane empty.
            assert screen.state.selected_entity_id is None
            assert screen.state.selected_entity_kind is None
            assert screen._edit_mode == "view"
            assert screen.query_one("#ccp-character-card-view").display is False
            assert "Selected: none" in str(
                screen.query_one("#personas-selected-name", Static).renderable
            )
            # Conversations panel emptied.
            assert not screen.query_one("#personas-conversations-list").children
            # Library refreshed without the deleted record.
            rows = list_state(screen).items
            assert [r.name for r in rows] == ["Lab Assistant"]
        assert ("Deleted.", "information") in notifications

    async def test_delete_conflict_shows_recovery_copy(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        monkeypatch.setattr(
            character_handler_module,
            "delete_character",
            lambda _db, character_id, expected_version: False,
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            self._bypass_confirm(screen, True)
            await self._press_delete(pilot, screen)
            assert any(
                "changed since it was loaded" in message and severity == "error"
                for message, severity in notifications
            )
            # The selection is retained so the user can reselect/retry.
            assert screen.state.selected_entity_id == "1"
            assert not any(message == "Deleted." for message, _ in notifications)

    async def test_delete_cancelled_is_noop(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        deleted: list[tuple] = []
        monkeypatch.setattr(
            character_handler_module,
            "delete_character",
            lambda _db, character_id, expected_version: (
                deleted.append((character_id, expected_version)) or True
            ),
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            self._bypass_confirm(screen, False)
            await self._press_delete(pilot, screen)
            assert deleted == []
            assert screen.state.selected_entity_id == "1"
            assert screen.query_one("#ccp-character-card-view").display is True
            assert not any(message == "Deleted." for message, _ in notifications)

    async def test_delete_profile_calls_scope_service(
        self, mock_app_instance, stub_characters, stub_conversations, stub_scope_service
    ):
        # The full record (with version) comes from get_persona_profile.
        stub_scope_service.get_persona_profile = AsyncMock(
            return_value={**PROFILE, "version": 3}
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_profile(pilot)
            self._bypass_confirm(screen, True)
            await self._press_delete(pilot, screen)
            stub_scope_service.delete_persona_profile.assert_awaited_once()
            await_args = stub_scope_service.delete_persona_profile.await_args
            assert await_args.args[0] == "p-1"
            assert await_args.kwargs == {"expected_version": 3, "mode": "local"}
            assert screen.state.selected_entity_id is None
            assert screen.query_one("#ccp-persona-card-view").display is False
        assert ("Deleted.", "information") in notifications

    async def test_single_persona_delete_toasts_after_the_list_redraw(
        self, mock_app_instance, stub_characters, stub_conversations, stub_scope_service
    ):
        """TASK-47523 review r3: the open persona's Delete posted "Deleted."
        right after starting the list reload, with the deleted row still
        listed. It now waits for the reload, as the bulk path and characters do."""
        deleted = _stub_persona_deletes(stub_scope_service, count=2)
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        record = app.notify
        rows_at_toast: list[tuple[str, ...]] = []

        def _notify(message, severity="information", **kwargs):
            if str(message) == "Deleted.":
                rows_at_toast.append(visible_item_ids(app.screen))
            record(message, severity, **kwargs)

        app.notify = _notify
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_profile(pilot)
            self._bypass_confirm(screen, True)
            await self._press_delete(pilot, screen)
            assert pilot.app.return_code is None
            assert deleted == ["p-1"]
            assert visible_item_ids(screen) == ("persona:p-2",)
        assert notifications.count(("Deleted.", "information")) == 1
        assert rows_at_toast == [("persona:p-2",)]

    async def test_leaving_personas_mid_reload_cancels_the_single_delete_tail(
        self, mock_app_instance, stub_characters, stub_conversations, stub_scope_service
    ):
        """TASK-47523 review r4: the open persona's Delete waits for its list
        reload. Leaving Personas then removes the screen and cancels the delete
        worker: the delete has landed, its app-level "Deleted." toast comes
        once (TASK-47123: the outcome toast is posted on a leave too), and the
        delete latch is released."""
        from textual.worker import WorkerState

        reloading = asyncio.Event()
        delete_workers: list = []

        async def _hold():
            delete_workers.extend(w for w in app.workers if w.group == "personas-io")
            reloading.set()
            await asyncio.Event().wait()  # until the screen goes

        deleted = _stub_persona_deletes(stub_scope_service, count=2, on_reload=_hold)
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_profile(pilot)
            self._bypass_confirm(screen, True)
            screen.query_one("#personas-delete", Button).press()
            await asyncio.wait_for(reloading.wait(), timeout=30)
            await pilot.app.switch_screen(Screen())
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert pilot.app.return_code is None
            assert deleted == ["p-1"]
            toasts = [m for m, _ in notifications if m.startswith("Deleted")]
            outcome = ([w.state for w in delete_workers], toasts)
            assert outcome == ([WorkerState.CANCELLED], ["Deleted."])
            assert screen._delete_dialog_active is False

    async def test_delete_blocked_when_full_record_missing(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        deleted: list[tuple] = []
        monkeypatch.setattr(
            character_handler_module,
            "delete_character",
            lambda _db, character_id, expected_version: (
                deleted.append((character_id, expected_version)) or True
            ),
        )
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            # Simulate a stale handler: the loaded record is another character,
            # so the optimistic-lock version cannot be sourced.
            screen.character_handler.current_character_id = "999"
            self._bypass_confirm(screen, True)
            await self._press_delete(pilot, screen)
            assert deleted == []
            assert screen.state.selected_entity_id == "1"
            assert any(
                "not loaded" in message and severity == "warning"
                for message, severity in notifications
            )

    @staticmethod
    async def _leave_while_deleting(app, screen, leave, started, release, done):
        """Leave Personas while the confirmed delete is held, then release it.

        ``inside_the_removal`` releases it with the screen half removed
        (children dropped, not yet unmounted), ``after_the_removal`` once the
        removal has finished (Unmount cancels the screen's workers).

        Args:
            app: The running app.
            screen: The Personas screen.
            leave: ``inside_the_removal`` or ``after_the_removal``.
            started: Awaited until the held delete has begun.
            release: Lets the held delete return.
            done: Read the moment the worker finishes.

        Returns:
            The finished worker, and ``done()`` read as it finished.
        """
        from Tests.UI.removal_window import hold_exit, until

        hold = asyncio.Event()
        # From here the delete may be parked: every exit releases it.
        try:
            await started()
            (worker,) = [
                w for w in app.workers if "_delete_dialog_worker" in w.description
            ]
            if leave == "inside_the_removal":
                hold_exit(screen.query_one(AppFooterStatus), hold)
            app.pop_screen()
            if leave == "inside_the_removal":
                await until(
                    lambda: not screen.query(PersonasInspectorPane),
                    "the inspector never left",
                )
            else:
                await until(lambda: not screen.is_attached, "Personas never left")
            release()
            await until(lambda: worker.is_finished, "the delete never finished")
            # No wait: the worker may end only once the delete has run.
            outcome = done()
        finally:
            release()
            hold.set()
        await until(lambda: not screen.is_attached, "Personas never unmounted")
        return worker, outcome

    @pytest.mark.parametrize(
        ("kind", "leave"),
        [
            ("character", "inside_the_removal"),
            ("character", "after_the_removal"),
            ("character", "inside_the_repaint"),
            ("persona", "inside_the_removal"),
            ("persona", "after_the_removal"),
        ],
    )
    async def test_leaving_mid_delete_applies_and_reports_it(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
        request,
        kind,
        leave,
    ):
        """TASK-47123: the user leaves Personas while a confirmed character or
        persona delete runs. A delete that returned while the screen was being removed
        repainted the dropped panes (``is_mounted`` never resets, so the
        repaint was not skipped), and the worker's ``NoMatches`` ended the app;
        so did a removal that began during the repaint's own preview reset
        (``inside_the_repaint``). Once the removal had finished, Unmount
        cancelled the worker: a character's delete landed, but "Deleted." never
        came, and a persona's never ran. The persona case holds its delete in an
        async service call, which models an async backend (server mode); today's
        local persona delete is synchronous once called, so a cancel can only
        land before it starts. A delete that returns after the leave repaints
        nothing at all."""
        from textual.worker import WorkerState

        from Tests.UI.removal_window import until

        entered, release = threading.Event(), threading.Event()
        parked, gate = asyncio.Event(), asyncio.Event()
        deleted: list[str] = []

        def _delete(_db, character_id, expected_version):
            if leave != "inside_the_repaint":
                entered.set()
                release.wait(5)
            deleted.append(str(character_id))
            return True

        monkeypatch.setattr(character_handler_module, "delete_character", _delete)
        if kind == "persona":  # Held after the profile read, inside the service.
            service = request.getfixturevalue("stub_scope_service")
            service.get_persona_profile = AsyncMock(
                return_value={**PROFILE, "version": 3}
            )
            delete_profile = service.delete_persona_profile

            async def held_delete(persona_id, **kwargs):
                entered.set()
                await asyncio.to_thread(release.wait, 5)
                deleted.append(str(persona_id))
                return await delete_profile(persona_id, **kwargs)

            service.delete_persona_profile = held_delete

        async def started() -> None:
            if leave == "inside_the_repaint":
                await until(parked.is_set, "the repaint never began")
            else:
                assert await asyncio.to_thread(entered.wait, 5)

        def released() -> None:
            release.set()
            gate.set()

        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            if kind == "character":
                screen = await self._select_first_character(pilot)
            else:
                screen = await self._select_profile(pilot)
            reset, late_resets = screen.preview.reset, []

            async def held_reset(*args, **kwargs):
                if screen._pruning or screen._closing:  # A repaint after the leave.
                    late_resets.append(args)
                await reset(*args, **kwargs)
                if deleted and leave == "inside_the_repaint":  # The repaint's.
                    parked.set()
                    await gate.wait()

            monkeypatch.setattr(screen.preview, "reset", held_reset)
            self._bypass_confirm(screen, True)
            screen.query_one("#personas-delete", Button).press()
            worker, done = await self._leave_while_deleting(
                app,
                screen,
                "after_the_removal" if leave == "after_the_removal" else "inside_the_removal",
                started,
                released,
                lambda: list(deleted),
            )
            assert done == (["1"] if kind == "character" else ["p-1"])
            # Inside the window the worker returns; after it, Unmount's cancel
            # waits for the delete, then is re-raised. Only ERROR ends the app.
            expected = (
                WorkerState.CANCELLED
                if leave == "after_the_removal"
                else WorkerState.SUCCESS
            )
            assert worker.state is expected, repr(worker.error)
            assert notifications.count(("Deleted.", "information")) == 1
            assert late_resets == []
            assert app.is_running

    async def test_a_delete_failing_after_personas_is_left_reports_it_once(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        stub_scope_service,
        monkeypatch,
    ):
        """TASK-47508 review r2: a confirmed persona delete held in its service
        until Personas is removed (Unmount's cancel then waits for it), which
        lands, and then its Buddy follow-up fails. The error replaced the
        cancellation, so the delete worker ended in ERROR and its default
        ``exit_on_error`` ended the app; it now ends CANCELLED and says so once."""
        from textual.worker import WorkerState

        entered, release = threading.Event(), threading.Event()
        deleted: list[str] = []
        stub_scope_service.get_persona_profile = AsyncMock(
            return_value={**PROFILE, "version": 3}
        )
        delete_profile = stub_scope_service.delete_persona_profile

        async def held_delete(persona_id, **kwargs):
            entered.set()
            await asyncio.to_thread(release.wait, 5)
            deleted.append(str(persona_id))
            return await delete_profile(persona_id, **kwargs)

        stub_scope_service.delete_persona_profile = held_delete

        def failing_snapshot():
            raise RuntimeError("Buddy store unavailable")

        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_profile(pilot)
            self._bypass_confirm(screen, True)
            screen.query_one("#personas-delete", Button).press()

            async def started() -> None:
                assert await asyncio.to_thread(entered.wait, 5)

            def released() -> None:  # The Buddy store fails from here on.
                app.persona_buddy_controller = SimpleNamespace(
                    snapshot=failing_snapshot
                )
                release.set()

            worker, done = await self._leave_while_deleting(
                app, screen, "after_the_removal", started, released, lambda: list(deleted)
            )
            assert done == ["p-1"]
            assert worker.state is WorkerState.CANCELLED, repr(worker.error)
            assert [n for n in notifications if n[1] == "error"] == [
                ("Delete may not have finished: Buddy store unavailable", "error")
            ]
            assert ("Deleted.", "information") not in notifications
            assert app.is_running

    @pytest.mark.parametrize(
        ("kind", "leave"),
        [
            ("dictionary", "inside_the_removal"),
            ("dictionary", "after_the_removal"),
            # A lore delete runs in a thread, which Unmount's cancel never
            # stopped: it landed on dev too, so only the window case is pinned.
            ("lore", "inside_the_removal"),
        ],
    )
    async def test_leaving_mid_book_delete_applies_it_quietly(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
        tmp_path,
        kind,
        leave,
    ):
        """TASK-47123: the same leave during a chat dictionary's or a lore
        book's delete. Each branch cleared its dropped detail, Try-It and
        Inspector panes (``NoMatches``, the app ended); after the removal,
        Unmount's cancel landed inside the delete, which a dictionary's async
        service then never ran. A book delete has no success toast, and a leave
        adds none."""
        from textual.worker import WorkerState

        from Tests.UI.removal_window import until
        from Tests.UI.test_personas_dictionaries import (
            FakeDictScopeService,
            make_dict_record,
        )
        from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

        entered, gate = threading.Event(), threading.Event()
        if kind == "dictionary":
            service = FakeDictScopeService([make_dict_record(1)])
            mock_app_instance.chat_dictionary_scope_service = service
            delete = service.delete_dictionary

            async def held_delete(*args, **kwargs):
                entered.set()
                await asyncio.to_thread(gate.wait, 5)
                return await delete(*args, **kwargs)

            service.delete_dictionary = held_delete
            book_id, mode = "1", "dictionaries"

            def books() -> list[str]:
                return sorted(str(record_id) for record_id in service.records)

        else:
            db = CharactersRAGDB(tmp_path / "lore.sqlite", client_id="lore-delete")
            book_id = str(WorldBookManager(db).create_world_book("Blackreach"))
            mock_app_instance.chachanotes_db = db
            delete = WorldBookManager.delete_world_book

            def held_delete(manager, *args, **kwargs):  # Runs off the loop.
                entered.set()
                gate.wait(5)
                return delete(manager, *args, **kwargs)

            monkeypatch.setattr(WorldBookManager, "delete_world_book", held_delete)
            mode = "lore"

            def books() -> list[str]:
                return [
                    str(book["id"])
                    for book in WorldBookManager(db).list_world_books(True)
                ]

        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)

        async def started() -> None:
            await until(entered.is_set, "the delete never started")
            notifications.clear()

        try:
            async with app.run_test(size=(160, 50)) as pilot:
                screen = await _mounted(pilot)
                await pilot.app.workers.wait_for_complete()
                await screen._switch_mode(mode)
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()
                await select_roleplay_item(pilot, screen, f"{kind}:{book_id}")
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()
                assert screen.state.selected_entity_id == book_id
                self._bypass_confirm(screen, True)
                screen.query_one("#personas-delete", Button).press()
                worker, done = await self._leave_while_deleting(
                    app, screen, leave, started, gate.set, books
                )
                assert done == []  # Deleted before the worker ended.
                expected = (
                    WorkerState.SUCCESS
                    if leave == "inside_the_removal"
                    else WorkerState.CANCELLED
                )
                assert worker.state is expected, repr(worker.error)
                assert notifications == []
                assert app.is_running
        finally:
            gate.set()
            if kind == "lore":
                db.close_connection()

@pytest.fixture
def legacy_human_config(monkeypatch):
    """Seed and snapshot a retired human-pointer value without mutating it."""
    legacy_key = "active_user_profile"
    serialized = (
        "[character_defaults]\n"
        f'{legacy_key} = "Archivist"\n'
        'provider = "anthropic"\n'
        'model = "claude-3-haiku"\n'
        "\n[chat_defaults]\n"
        'provider = "anthropic"\n'
        'model = "claude-3-haiku"\n'
        "\n[api_settings.anthropic]\n"
        'api_key = "unit-test-placeholder-key"\n'
    ).encode()

    from tldw_chatbook import config as config_module

    # TASK-33910.36: seed the config path that is ALREADY selected (the
    # bootstrap profile's). Re-pointing TLDW_CONFIG_PATH mid-process made the
    # config raw participant refuse the new selection with
    # RecoveryRequired("raw_source_selection_changed") at every setup. The
    # class is marked ``bootstrap_profile``, and Tests/conftest.py restores
    # these bytes after each test (_restore_bootstrap_profile_config).
    config_path = config_module.get_cli_config_path()
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_bytes(serialized)
    mapping = config_module.load_cli_config_and_ensure_existence(force_reload=True)
    assert mapping["character_defaults"][legacy_key] == "Archivist"
    mapping_snapshot = deepcopy(mapping)
    bytes_snapshot = config_path.read_bytes()
    mutation_calls: list[str] = []

    def _forbid_mutation(label):
        def _callback(*args, **kwargs):
            mutation_calls.append(label)
            raise AssertionError(f"legacy config mutation callback ran: {label}")

        return _callback

    for label, callback_name in (
        ("save", "save_setting_to_cli_config"),
        ("save-or-clear", "save_settings_to_cli_config"),
        ("clear", "delete_settings_from_cli_config"),
        ("repair", "replace_cli_config"),
    ):
        monkeypatch.setattr(
            config_module,
            callback_name,
            _forbid_mutation(label),
        )
    # chat_screen imports only these two writers (TASK-33910.36: it has no
    # ``save_settings_to_cli_config``, so patching that name raised
    # AttributeError at setup on dev today; this change removes it).
    for callback_name in (
        "save_setting_to_cli_config",
        "delete_settings_from_cli_config",
    ):
        monkeypatch.setattr(
            chat_screen_module,
            callback_name,
            _forbid_mutation(f"chat-screen.{callback_name}"),
        )

    def _assert_unchanged() -> None:
        assert config_module.get_cli_config_path() == config_path
        assert mapping == mapping_snapshot
        assert config_path.read_bytes() == bytes_snapshot
        assert mutation_calls == []

    try:
        yield SimpleNamespace(
            mapping=mapping,
            path=config_path,
            assert_unchanged=_assert_unchanged,
        )
    finally:
        # Bytes and caches are handed back by the conftest restore.
        pass


class TestBulkLibraryActions:
    """F-040: the library pane's mark set drives bulk delete/export.

    Re-pinned for B2a (TASK-33910.3, spec 1.5.5, 3.6, 3.7): on dev the marks
    retargeted the Inspector's Delete and Export JSON at the marked rows; since
    B2a those act on the open item only, and the marks bar under the list
    carries bulk Export and Delete, through the one delete modal (R32).
    """

    @pytest.fixture
    def stub_conversations(self, monkeypatch):
        monkeypatch.setattr(
            "tldw_chatbook.UI.Screens.personas_screen.PersonasScreen._character_db", lambda _self: object()
        )
        _install_conversation_db(
            monkeypatch, [_conversation_record(1, title="First case")]
        )

    @staticmethod
    def _capture_notifications(app) -> list[tuple[str, str]]:
        captured: list[tuple[str, str]] = []
        app.notify = lambda message, severity="information", **kwargs: captured.append(
            (str(message), severity)
        )
        return captured

    async def _mount_with_marks(self, pilot, row_indexes=(0, 1)):
        """Mount and mark rows through the pane's m key, like a user."""
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        screen.query_one("#personas-library-rows").focus()
        await pilot.pause()
        for index in row_indexes:
            await select_roleplay_item(pilot, screen, index=index, load=False)
            await pilot.press("m")
            await pilot.pause()
        return screen

    async def test_marks_show_bulk_actions_in_the_marks_bar_not_the_inspector(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Was test_marks_retarget_delete_and_export_affordances (dev's F-040
        retargeting, which B2a retires): marks change none of the Inspector's
        gates, and the marks bar shows the count, Export and Delete."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._mount_with_marks(pilot, (0, 1))
            inspector = screen.query_one(PersonasInspectorPane)
            delete = inspector.query_one("#personas-delete", Button)
            export_json = inspector.query_one("#personas-export-json", Button)
            export_png = inspector.query_one("#personas-export-png", Button)
            # F-031 auto-selected row 1: the Inspector keeps its selection gates.
            assert screen.state.selected_entity_id == "1"
            assert delete.disabled is False
            assert delete.tooltip is None
            assert export_json.disabled is False
            assert export_png.disabled is False
            bar = screen.query_one("#personas-library-marks")
            assert bar.display is True
            count = screen.query_one("#personas-library-marks-count", Static)
            assert "2 marked" in str(count.render())
            assert screen.query_one("#personas-library-marks-export", Button).display
            assert screen.query_one("#personas-library-marks-delete", Button).display
            # Clearing the marks hides the bar; the Inspector is unchanged.
            screen.query_one("#personas-library-pane").clear_marks()
            await pilot.pause()
            assert bar.display is False
            assert export_png.disabled is False
            assert delete.tooltip is None

    async def test_bulk_delete_marked_characters(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        deleted: list[tuple[str, int]] = []

        def _delete(_db, character_id, expected_version):
            deleted.append((str(character_id), expected_version))
            return True

        monkeypatch.setattr(character_handler_module, "delete_character", _delete)
        # The live read shrinks as deletes land, so the refresh renders empty.
        monkeypatch.setattr(
            character_handler_module,
            "fetch_all_characters",
            lambda _db: [
                dict(c)
                for c in CHARACTERS
                if str(c["id"]) not in {did for did, _ in deleted}
            ],
        )
        confirm_calls: list[str] = []

        async def _confirm(copy) -> bool:
            confirm_calls.append(copy.title)
            return True

        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._mount_with_marks(pilot, (0, 1))
            screen._confirm_delete = _confirm
            screen.query_one("#personas-library-marks-delete", Button).press()
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            # One confirm for the whole batch; each item deleted once.
            assert confirm_calls == ["Delete 2 marked"]
            assert sorted(deleted) == [("1", 1), ("2", 1)]
            assert not visible_item_ids(screen)
            assert screen.state.selected_entity_id is None
            assert screen._marked_rows == ()
        assert ("Deleted 2 characters.", "information") in notifications

    async def test_bulk_delete_keeps_unmarked_selection(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        deleted: list[str] = []

        def _delete(_db, character_id, expected_version):
            deleted.append(str(character_id))
            return True

        monkeypatch.setattr(character_handler_module, "delete_character", _delete)
        monkeypatch.setattr(
            character_handler_module,
            "fetch_all_characters",
            lambda _db: [dict(c) for c in CHARACTERS if str(c["id"]) not in set(deleted)],
        )

        async def _confirm(copy) -> bool:
            return True

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            # F-031 auto-selected row 1; only row 2 is marked for deletion.
            screen = await self._mount_with_marks(pilot, (1,))
            screen._confirm_delete = _confirm
            screen.query_one("#personas-library-marks-delete", Button).press()
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert deleted == ["2"]
            assert screen.state.selected_entity_id == "1"

    async def _leave_mid_bulk_delete(
        self, app, pilot, monkeypatch, leave, *, second_deletes=True
    ):
        """Bulk-delete rows 1 and 2 and leave Personas while row 1's delete is
        held: ``inside_the_removal`` releases it with the screen half removed
        (children dropped, not yet unmounted), ``after_the_removal`` once the
        removal has finished. With ``second_deletes`` False, row 2's delete
        conflicts and the row stays.

        Returns:
            The finished worker, and the ids deleted when it finished.
        """
        from Tests.UI.removal_window import hold_exit, until

        entered, release, hold = threading.Event(), threading.Event(), asyncio.Event()
        deleted: list[str] = []

        def _delete(_db, character_id, expected_version):
            if str(character_id) == "1":  # Waits for the user to leave.
                entered.set()
                release.wait(5)
            elif not second_deletes:
                return False
            deleted.append(str(character_id))
            return True

        monkeypatch.setattr(character_handler_module, "delete_character", _delete)

        async def _confirm(copy) -> bool:
            return True

        screen = await self._mount_with_marks(pilot, (0, 1))
        screen._confirm_delete = _confirm
        screen.query_one("#personas-library-marks-delete", Button).press()
        # From here the delete thread may be parked: every exit releases it.
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            (worker,) = [
                w for w in app.workers if "_delete_marked_worker" in w.description
            ]
            if leave == "inside_the_removal":
                hold_exit(screen.query_one(AppFooterStatus), hold)
            app.pop_screen()
            if leave == "inside_the_removal":
                await until(
                    lambda: not screen.query(PersonasInspectorPane),
                    "the inspector never left",
                )
            else:
                await until(lambda: not screen.is_attached, "Personas never left")
            release.set()
            await until(lambda: worker.is_finished, "the delete never finished")
            # No wait: the worker may end only once every delete has run.
            done = sorted(deleted)
        finally:
            release.set()
            hold.set()
        await until(lambda: not screen.is_attached, "Personas never unmounted")
        return worker, done

    @pytest.mark.parametrize("leave", ["inside_the_removal", "after_the_removal"])
    async def test_leaving_mid_bulk_delete_applies_every_delete_and_keeps_the_app(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch, leave
    ):
        """TASK-47109: the user leaves Personas while a confirmed bulk delete
        runs (Personas is not a reusable route, so leaving removes it). A delete
        that returned while the screen was being removed repainted into the
        dropped children, and the worker's ``NoMatches`` ended the app. Once
        the removal finished, Unmount had cancelled the worker, so the marks
        not yet deleted never were."""
        from textual.worker import WorkerState

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            worker, deleted = await self._leave_mid_bulk_delete(
                app, pilot, monkeypatch, leave
            )
            assert deleted == ["1", "2"]
            # Inside the window the worker returns; after it, Unmount's cancel
            # is drained, then re-raised. Only ERROR ends the app.
            expected = (
                WorkerState.SUCCESS
                if leave == "inside_the_removal"
                else WorkerState.CANCELLED
            )
            assert worker.state is expected, repr(worker.error)
            assert app.is_running

    @pytest.mark.parametrize("leave", ["inside_the_removal", "after_the_removal"])
    async def test_a_bulk_delete_failing_after_personas_is_left_still_says_so(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch, leave
    ):
        """TASK-47109 review: the result toast went with the repaint, so once
        the user had left Personas a mark that failed to delete failed
        silently. ``_notify`` is app-level and outlives the screen."""
        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            _worker, deleted = await self._leave_mid_bulk_delete(
                app, pilot, monkeypatch, leave, second_deletes=False
            )
            assert deleted == ["1"]  # Lab Assistant's delete conflicted: it stays.
            report = ("Deleted 1 of 2 characters; failed: Lab Assistant.", "error")
            assert notifications.count(report) == 1  # Once, whichever way it left.
            assert app.is_running

    async def test_leaving_while_the_rows_refresh_still_reports_the_bulk_delete(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        """TASK-47109 review r4: both deletes are done and the user leaves
        Personas while the row refresh reads the list. Unmount cancelled the
        worker inside the refresh, and the result toast, posted only after the
        refresh, was lost (a failure toast would have been lost the same way)."""
        from textual.worker import WorkerState

        from Tests.UI.removal_window import until

        deleted: list[str] = []
        entered, release = threading.Event(), threading.Event()

        def _delete(_db, character_id, expected_version):
            deleted.append(str(character_id))
            return True

        def _fetch_all(_db):
            if len(deleted) == 2 and not entered.is_set():  # The refresh's read.
                entered.set()
                release.wait(5)
            return [dict(c) for c in CHARACTERS if str(c["id"]) not in deleted]

        monkeypatch.setattr(character_handler_module, "delete_character", _delete)

        async def _confirm(copy) -> bool:
            return True

        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._mount_with_marks(pilot, (0, 1))
            monkeypatch.setattr(
                character_handler_module, "fetch_all_characters", _fetch_all
            )
            screen._confirm_delete = _confirm
            screen.query_one("#personas-library-marks-delete", Button).press()
            # From here the refresh's read may be parked: every exit releases it.
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                (worker,) = [
                    w for w in app.workers if "_delete_marked_worker" in w.description
                ]
                app.pop_screen()
                await until(lambda: not screen.is_attached, "Personas never left")
                release.set()
                await until(lambda: worker.is_finished, "the delete never finished")
            finally:
                release.set()
            assert sorted(deleted) == ["1", "2"]
            assert worker.state is WorkerState.CANCELLED, repr(worker.error)
            report = ("Deleted 2 characters.", "information")
            assert notifications.count(report) == 1
            assert app.is_running

    async def test_quitting_mid_bulk_delete_posts_no_undercounted_toast(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        """TASK-47109 review r5: quitting cancels the worker twice (all workers,
        then Personas' Unmount), and the second cancel lands on the drain and
        cancels the delete task (whether quit should wait is TASK-47124). The
        result toast then counted only what had finished ("Deleted 0
        characters.") while the held delete still landed and the second mark was
        never tried. No toast is better than a wrong one."""
        from textual.worker import WorkerState

        from Tests.UI.removal_window import until

        entered, release = threading.Event(), threading.Event()
        deleted: list[str] = []

        def _delete(_db, character_id, expected_version):
            if not entered.is_set():  # The first delete waits for the quit.
                entered.set()
                release.wait(5)
            deleted.append(str(character_id))
            return True

        monkeypatch.setattr(character_handler_module, "delete_character", _delete)

        async def _confirm(copy) -> bool:
            return True

        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        # From the press on, the delete thread may be parked: every exit releases it.
        try:
            async with app.run_test(size=(160, 50)) as pilot:
                screen = await self._mount_with_marks(pilot, (0, 1))
                screen._confirm_delete = _confirm
                screen.query_one("#personas-library-marks-delete", Button).press()
                assert await asyncio.to_thread(entered.wait, 5)
                (worker,) = [
                    w for w in app.workers if "_delete_marked_worker" in w.description
                ]
                # The quit: the loop ends (cancel_all, the first cancel), then
                # leaving run_test runs the app's _shutdown, whose screen prune
                # cancels again on Personas' Unmount, as a real quit does.
                app.exit()
        finally:
            release.set()
        await until(lambda: worker.is_finished, "the delete never finished")
        assert worker.state is WorkerState.CANCELLED, repr(worker.error)
        assert "2" not in deleted  # Never tried: the quit stopped the loop.
        assert not [m for m, _ in notifications if m.startswith("Deleted")]

    async def test_a_bulk_delete_with_a_failure_reports_it_once_after_the_repaint(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        """TASK-47109 review r5: a user who stays, with one of two deletes
        failing, gets one error toast naming the failure, after the rows are
        refreshed; the failed row stays listed and marked."""
        deleted: list[str] = []

        def _delete(_db, character_id, expected_version):
            if str(character_id) == "2":
                return False  # A conflict: Lab Assistant stays.
            deleted.append(str(character_id))
            return True

        monkeypatch.setattr(character_handler_module, "delete_character", _delete)
        monkeypatch.setattr(
            character_handler_module,
            "fetch_all_characters",
            lambda _db: [dict(c) for c in CHARACTERS if str(c["id"]) not in deleted],
        )

        async def _confirm(copy) -> bool:
            return True

        app = PersonasTestApp(mock_app_instance)
        order: list[str] = []
        app.notify = lambda message, *_args, **_kwargs: order.append(str(message))
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._mount_with_marks(pilot, (0, 1))
            screen._confirm_delete = _confirm
            refresh = screen._refresh_rows_after_delete

            async def traced_refresh(kind):
                await refresh(kind)
                order.append("<rows refreshed>")

            monkeypatch.setattr(screen, "_refresh_rows_after_delete", traced_refresh)
            screen.query_one("#personas-library-marks-delete", Button).press()
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert tuple(visible_item_ids(screen)) == ("character:2",)
            assert screen._marked_rows == (("character", "2", "Lab Assistant"),)
        failure = "Deleted 1 of 2 characters; failed: Lab Assistant."
        assert order.count(failure) == 1
        assert order[order.index("<rows refreshed>") :] == ["<rows refreshed>", failure]

    async def test_a_bulk_delete_reports_only_after_its_rows_are_repainted(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        """TASK-47109 review r3: for a user who stays, the result toast comes
        after the rows are refreshed, as on dev. Round 2 posted it from the
        delete task, before the selection cleanup and the refresh, so "Deleted 2
        characters." showed while the rows were still painted."""
        deleted: list[str] = []

        def _delete(_db, character_id, expected_version):
            deleted.append(str(character_id))
            return True

        monkeypatch.setattr(character_handler_module, "delete_character", _delete)
        monkeypatch.setattr(
            character_handler_module,
            "fetch_all_characters",
            lambda _db: [dict(c) for c in CHARACTERS if str(c["id"]) not in deleted],
        )

        async def _confirm(copy) -> bool:
            return True

        app = PersonasTestApp(mock_app_instance)
        order: list[str] = []
        app.notify = lambda message, *_args, **_kwargs: order.append(str(message))
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._mount_with_marks(pilot, (0, 1))
            screen._confirm_delete = _confirm
            refresh = screen._refresh_rows_after_delete

            async def traced_refresh(kind):
                await refresh(kind)
                order.append("<rows refreshed>")

            monkeypatch.setattr(screen, "_refresh_rows_after_delete", traced_refresh)
            screen.query_one("#personas-library-marks-delete", Button).press()
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert not visible_item_ids(screen)
        tail = order[order.index("<rows refreshed>") :]
        assert tail == ["<rows refreshed>", "Deleted 2 characters."]

    async def test_a_removal_starting_mid_repaint_keeps_the_app(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        """TASK-47123: both deletes are done and the repaint has begun when the
        user leaves Personas. The repaint resumed from the Inspector's clear
        (the deleted selection's cleanup) with the screen half removed
        (children dropped, not yet unmounted), and the row refresh's loading
        overlay looked up its dropped ``.loading-text``: ``NoMatches``, and the
        app ended. (A removal that starts later, inside the refresh's own read,
        passed already: the read comes after that lookup.)"""
        from textual.worker import WorkerState

        from Tests.UI.removal_window import hold_exit, until

        deleted: list[str] = []
        parked, gate, hold = asyncio.Event(), asyncio.Event(), asyncio.Event()

        def _delete(_db, character_id, expected_version):
            deleted.append(str(character_id))
            return True

        monkeypatch.setattr(character_handler_module, "delete_character", _delete)
        monkeypatch.setattr(
            character_handler_module,
            "fetch_all_characters",
            lambda _db: [dict(c) for c in CHARACTERS if str(c["id"]) not in deleted],
        )

        async def _confirm(copy) -> bool:
            return True

        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._mount_with_marks(pilot, (0, 1))
            assert screen.state.selected_entity_id == "1"  # Among the deleted.
            inspector = screen.query_one(PersonasInspectorPane)
            clear = inspector.clear_selection

            async def held_clear(*args, **kwargs):
                await clear(*args, **kwargs)
                if len(deleted) == 2:  # The repaint's selection cleanup.
                    parked.set()
                    await gate.wait()

            monkeypatch.setattr(inspector, "clear_selection", held_clear)
            screen._confirm_delete = _confirm
            screen.query_one("#personas-library-marks-delete", Button).press()
            try:
                await until(parked.is_set, "the repaint never began")
                (worker,) = [
                    w for w in app.workers if "_delete_marked_worker" in w.description
                ]
                hold_exit(screen.query_one(AppFooterStatus), hold)
                app.pop_screen()
                await until(
                    lambda: not screen.query(".loading-text"),
                    "the loading text never left",
                )
                gate.set()
                await until(lambda: worker.is_finished, "the repaint never finished")
            finally:
                gate.set()
                hold.set()
            await until(lambda: not screen.is_attached, "Personas never unmounted")
            assert sorted(deleted) == ["1", "2"]
            assert worker.state is WorkerState.SUCCESS, repr(worker.error)
            assert notifications.count(("Deleted 2 characters.", "information")) == 1
            assert app.is_running

    async def test_a_removal_starting_mid_dictionary_row_read_keeps_the_app(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """TASK-47123: the same leave, with two chat dictionaries deleted, from
        inside their row refresh's list read. The refresh's currency check
        asked only ``is_mounted`` (it never resets), so the rows were painted
        into the dropped library pane: ``NoMatches``, and the app ended."""
        from textual.worker import WorkerState

        from Tests.UI.removal_window import hold_exit, until
        from Tests.UI.test_personas_dictionaries import (
            FakeDictScopeService,
            make_dict_record,
        )
        from tldw_chatbook.Widgets.Persona_Widgets.personas_library_pane import (
            PersonasLibraryPane,
        )

        service = FakeDictScopeService(
            [make_dict_record(1), make_dict_record(2, "Chat-Speak")]
        )
        mock_app_instance.chat_dictionary_scope_service = service
        parked, gate, hold = asyncio.Event(), asyncio.Event(), asyncio.Event()
        list_dictionaries = service.list_dictionaries

        async def held_list(*args, **kwargs):
            result = await list_dictionaries(*args, **kwargs)
            if not service.records:  # The refresh after both deletes.
                parked.set()
                await gate.wait()
            return result

        service.list_dictionaries = held_list

        async def _confirm(copy) -> bool:
            return True

        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await screen._switch_mode("dictionaries")
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            screen.query_one("#personas-library-rows").focus()
            for index in (0, 1):
                await select_roleplay_item(pilot, screen, index=index, load=False)
                await pilot.press("m")
                await pilot.pause()
            assert len(screen._marked_rows) == 2
            screen._confirm_delete = _confirm
            screen.query_one("#personas-library-marks-delete", Button).press()
            try:
                await until(parked.is_set, "the row refresh never read")
                (worker,) = [
                    w for w in app.workers if "_delete_marked_worker" in w.description
                ]
                hold_exit(screen.query_one(AppFooterStatus), hold)
                app.pop_screen()
                await until(
                    lambda: not screen.query(PersonasLibraryPane),
                    "the library pane never left",
                )
                gate.set()
                await until(lambda: worker.is_finished, "the refresh never finished")
            finally:
                gate.set()
                hold.set()
            await until(lambda: not screen.is_attached, "Personas never unmounted")
            assert service.records == {}
            assert worker.state is WorkerState.SUCCESS, repr(worker.error)
            report = ("Deleted 2 chat dictionaries.", "information")
            assert notifications.count(report) == 1
            assert app.is_running

    async def test_bulk_export_marked_characters_writes_one_file_per_card(
        self, mock_app_instance, stub_characters, stub_conversations, tmp_path
    ):
        exports: list[tuple[int, str]] = []

        def _fake_export(character_id, target_path, portable_profile):
            exports.append((character_id, target_path))

        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._mount_with_marks(pilot, (0, 1))
            screen._export_character_json_sync = _fake_export
            pilot.app.push_screen_wait = AsyncMock(return_value=str(tmp_path))
            screen.query_one("#personas-library-marks-export", Button).press()
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert [character_id for character_id, _ in exports] == [1, 2]
            paths = sorted(target for _, target in exports)
            assert paths[0].endswith("Detective Sam.json")
            assert paths[1].endswith("Lab Assistant.json")
        assert any(
            message.startswith("Exported 2 items") and severity == "information"
            for message, severity in notifications
        )

    async def test_bulk_export_marked_pushes_enhanced_directory_picker(
        self, mock_app_instance, stub_characters, stub_conversations, tmp_path
    ):
        """The marked-rows JSON export must use the enhanced picker family
        (TASK-16477): same chrome as every other Roleplay dialog, and it
        remembers its start directory per context."""
        from tldw_chatbook.Widgets.enhanced_file_picker import (
            EnhancedSelectDirectory,
        )

        pushed: list[object] = []

        async def _fake_push_screen_wait(picker):
            pushed.append(picker)
            return tmp_path

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._mount_with_marks(pilot, (0, 1))
            pilot.app.push_screen_wait = AsyncMock(side_effect=_fake_push_screen_wait)
            screen.query_one("#personas-library-marks-export", Button).press()
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

        assert len(pushed) == 1
        picker = pushed[0]
        assert isinstance(picker, EnhancedSelectDirectory)
        assert picker._title == "Export 2 items as JSON"
        assert picker.context == "character_export_dir"

    async def test_footer_discloses_sort_key_in_sortable_modes(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            # Frame slice B3 (B2a's R-040): s acts on the focused list only.
            screen.query_one(RoleplayItemList).focus()
            await pilot.pause()
            assert "s sort" in screen._shortcut_context().render().lower()
            await screen._apply_mode("dictionaries")
            await pilot.pause()
            assert "s sort" not in screen._shortcut_context().render().lower()

    async def test_bulk_delete_marked_personas_keeps_the_app_running(
        self, mock_app_instance, stub_characters, stub_conversations, stub_scope_service
    ):
        """TASK-47523: the reload after a persona bulk delete awaited the list
        worker, a Worker and not awaitable: TypeError, WorkerFailed, app exit.
        The real reload runs here; only the confirm modal is bypassed."""
        deleted = _stub_persona_deletes(stub_scope_service)

        async def _confirm(copy) -> bool:
            return True

        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        record = app.notify
        rows_at_toast: list[tuple[str, ...]] = []

        def _notify(message, severity="information", **kwargs):
            # The summary toast follows the redraw, as for characters.
            if str(message).startswith("Deleted"):
                rows_at_toast.append(visible_item_ids(app.screen))
            record(message, severity, **kwargs)

        app.notify = _notify
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._mount_personas_and_mark(pilot, (1, 2))
            screen._confirm_delete = _confirm
            screen.query_one("#personas-library-marks-delete", Button).press()
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert pilot.app.return_code is None
            assert sorted(deleted) == ["p-2", "p-3"]
            assert visible_item_ids(screen) == ("persona:p-1",)
        assert notifications.count(("Deleted 2 personas.", "information")) == 1
        assert rows_at_toast == [("persona:p-1",)]

    async def test_bulk_delete_survives_a_newer_reload_superseding_its_wait(
        self, mock_app_instance, stub_characters, stub_conversations, stub_scope_service
    ):
        """TASK-47523: the bulk path waits for its persona reload. A newer
        exclusive reload cancels that worker, and the wait must take that as
        done: a bare ``wait()`` raises WorkerCancelled and the app exits."""
        superseded = False
        screen = None

        async def _supersede():
            nonlocal superseded
            if not superseded:
                superseded = True
                # A newer exclusive reload cancels this one mid-read.
                screen._refresh_profile_rows_worker()
                await asyncio.Event().wait()

        deleted = _stub_persona_deletes(stub_scope_service, on_reload=_supersede)

        async def _confirm(copy) -> bool:
            return True

        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._mount_personas_and_mark(pilot, (1, 2))
            screen._confirm_delete = _confirm
            screen.query_one("#personas-library-marks-delete", Button).press()
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert pilot.app.return_code is None
            assert superseded
            assert sorted(deleted) == ["p-2", "p-3"]
            assert visible_item_ids(screen) == ("persona:p-1",)
        assert notifications.count(("Deleted 2 personas.", "information")) == 1

    async def test_leaving_personas_mid_reload_cancels_the_bulk_delete_tail(
        self, mock_app_instance, stub_characters, stub_conversations, stub_scope_service
    ):
        """TASK-47523: leaving the screen while the bulk delete waits for its
        reload removes the screen and cancels its workers. Textual's
        ``Worker.wait()`` reports the waiter's own cancellation as
        WorkerCancelled, so suppressing that let the cancelled delete worker
        sync the title on the removed screen. The outcome toast is app-level
        and still comes once (TASK-47109 review r4: one report on every path)."""
        from textual.worker import WorkerState

        reloading = asyncio.Event()
        delete_workers: list = []

        async def _hold():
            delete_workers.extend(w for w in app.workers if w.group == "personas-io")
            reloading.set()
            await asyncio.Event().wait()  # until the screen goes

        deleted = _stub_persona_deletes(stub_scope_service, on_reload=_hold)

        async def _confirm(copy) -> bool:
            return True

        app = PersonasTestApp(mock_app_instance)
        notifications = self._capture_notifications(app)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._mount_personas_and_mark(pilot, (1, 2))
            screen._confirm_delete = _confirm
            screen.query_one("#personas-library-marks-delete", Button).press()
            await asyncio.wait_for(reloading.wait(), timeout=30)
            title_syncs: list[str] = []
            screen._sync_title_and_console_actions = lambda: title_syncs.append("x")
            await pilot.app.switch_screen(Screen())
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert pilot.app.return_code is None
            assert sorted(deleted) == ["p-2", "p-3"]
            # The deletes landed; the cancelled worker skips its repaint tail
            # and still reports them once.
            toasts = [m for m, _ in notifications if m.startswith("Deleted")]
            assert ([w.state for w in delete_workers], title_syncs, toasts) == (
                [WorkerState.CANCELLED],
                [],
                ["Deleted 2 personas."],
            )

    async def test_delete_pressed_while_a_delete_finishes_warns_and_starts_none(
        self, mock_app_instance, stub_characters, stub_conversations, stub_scope_service
    ):
        """TASK-47523 review r3: the bulk delete holds its latch through the
        persona reload. A Delete pressed in that window (marks bar or
        Inspector) was dropped with only a debug log line; it now says so."""
        confirms: list[str] = []
        reloading = asyncio.Event()
        release = asyncio.Event()
        warned = asyncio.Event()

        async def _hold():
            reloading.set()
            await release.wait()

        deleted = _stub_persona_deletes(stub_scope_service, on_reload=_hold)

        async def _confirm(copy) -> bool:
            confirms.append(copy.title)
            return True

        app = PersonasTestApp(mock_app_instance)
        notifications: list[tuple[str, str]] = []

        def _notify(message, severity="information", **kwargs):
            notifications.append((str(message), severity))
            if severity == "warning":
                warned.set()

        app.notify = _notify
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._mount_personas_and_mark(
                pilot, (1, 2), open_id="persona:p-1"
            )
            screen._confirm_delete = _confirm
            screen.query_one("#personas-library-marks-delete", Button).press()
            await asyncio.wait_for(reloading.wait(), timeout=30)
            # The first delete is finishing; p-1 stays open, and is marked now.
            await select_roleplay_item(pilot, screen, "persona:p-1", load=False)
            await pilot.press("m")
            await pilot.pause()
            inspector_delete = screen.query_one("#personas-delete", Button)
            assert screen.state.selected_entity_id == "p-1"
            assert inspector_delete.disabled is False
            for button in (
                screen.query_one("#personas-library-marks-delete", Button),
                inspector_delete,
            ):
                warned.clear()
                button.press()
                await asyncio.wait_for(warned.wait(), timeout=30)
            release.set()
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert pilot.app.return_code is None
            assert visible_item_ids(screen) == ("persona:p-1",)
        warnings = [n for n in notifications if n[1] == "warning"]
        assert warnings == [("A delete is still finishing.", "warning")] * 2
        # One confirm: neither press started a second delete worker.
        assert len(confirms) == 1
        assert deleted == ["p-2", "p-3"]
        assert notifications.count(("Deleted 2 personas.", "information")) == 1

    async def test_delete_pressed_while_one_finishes_keeps_unsaved_edits(
        self, mock_app_instance, stub_characters, stub_conversations, stub_scope_service
    ):
        """TASK-47523 review r4: with unsaved edits, a Delete pressed while a
        delete finishes went through the unsaved guard first. Confirming its
        discard dialog dropped the edits, and only then came the warning. The
        latch now answers first: no dialog, the edits stay, no import intent."""
        reloading = asyncio.Event()
        release = asyncio.Event()
        warned = asyncio.Event()
        discards: list[str] = []

        async def _hold():
            reloading.set()
            await release.wait()

        deleted = _stub_persona_deletes(stub_scope_service, on_reload=_hold)

        async def _confirm(copy) -> bool:
            return True

        async def _discard() -> bool:
            discards.append("asked")
            return True  # the user confirms the discard

        app = PersonasTestApp(mock_app_instance)
        notifications: list[tuple[str, str]] = []

        def _notify(message, severity="information", **kwargs):
            notifications.append((str(message), severity))
            if severity == "warning":
                warned.set()

        app.notify = _notify
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._mount_personas_and_mark(
                pilot, (1, 2), open_id="persona:p-1"
            )
            screen._confirm_delete = _confirm
            screen.query_one("#personas-library-marks-delete", Button).press()
            await asyncio.wait_for(reloading.wait(), timeout=30)
            # The first delete is finishing: mark and edit the open persona, p-1.
            await select_roleplay_item(pilot, screen, "persona:p-1", load=False)
            await pilot.press("m")
            await pilot.pause()
            screen.post_message(EditPersonaProfileRequested("p-1"))
            await pilot.pause()
            description = screen.query_one("#personas-editor-description", TextArea)
            description.focus()
            await pilot.pause()
            await pilot.press("x")
            await pilot.pause()
            assert screen.state.has_unsaved_changes is True
            edited = description.text
            intent = screen._import_intent
            screen._confirm_discard_unsaved = _discard
            for button in (
                screen.query_one("#personas-library-marks-delete", Button),
                screen.query_one("#personas-delete", Button),
            ):
                warned.clear()
                button.press()
                await asyncio.wait_for(warned.wait(), timeout=30)
            outcome = (
                discards,
                screen.state.has_unsaved_changes,
                description.text,
                screen._import_intent,
            )
            assert outcome == ([], True, edited, intent)
            release.set()
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert pilot.app.return_code is None
            assert screen.state.has_unsaved_changes is True
        assert deleted == ["p-2", "p-3"]
        warnings = [n for n in notifications if n[1] == "warning"]
        assert warnings == [("A delete is still finishing.", "warning")] * 2

    async def _mount_personas_and_mark(self, pilot, row_indexes, *, open_id=None):
        """Open Personas mode (three personas listed), optionally open one item
        in the Inspector by clicking it, and mark rows with m."""
        screen = await _mounted(pilot)
        await pilot.click("#personas-mode-personas")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert visible_item_ids(screen) == (
            "persona:p-1",
            "persona:p-2",
            "persona:p-3",
        )
        if open_id is not None:
            await select_roleplay_item(pilot, screen, open_id, via="click")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
        screen.query_one("#personas-library-rows").focus()
        await pilot.pause()
        for index in row_indexes:
            await select_roleplay_item(pilot, screen, index=index, load=False)
            await pilot.press("m")
            await pilot.pause()
        return screen


class TestActorPackActivationRefresh:
    """TASK-47523: a persona Actor Pack activated in Personas mode."""

    async def test_persona_activation_in_personas_mode_reports_no_failed_refresh(
        self,
        mock_app_instance,
        stub_characters,
        stub_scope_service,
        monkeypatch,
        tmp_path,
    ):
        """The refresh awaited the list worker (not awaitable); its TypeError
        was caught as a failed refresh, so every such activation said "Some
        views could not refresh." The import controller and the review dialog
        are faked; the screen's refresh, worker and toast are real."""
        from tldw_chatbook.Actor_Packs.import_controller import (
            ActorPackImportOutcome,
        )

        imported = {"id": "local-persona-imported", "name": "Imported"}
        activated = False

        async def _list(**_kwargs):
            items = [dict(PROFILE)] + ([dict(imported)] if activated else [])
            return {"items": items, "total": len(items)}

        stub_scope_service.list_persona_profiles = AsyncMock(side_effect=_list)

        class _Review:
            pass

        review = _Review()

        class _Controller:
            def create_request(self, path):
                return object()

            def start_inspection(self, request):
                return 1

            def start_activation(self, review, action):
                return 2

            async def wait(self, operation):
                nonlocal activated
                if operation == 1:
                    return ActorPackImportOutcome(1, review=review)
                activated = True
                return ActorPackImportOutcome(
                    2,
                    result=SimpleNamespace(
                        actor_kind="persona",
                        local_actor_id=imported["id"],
                        sections=("shared-visual-identity",),
                    ),
                )

            def discard_review(self, review):
                return True

        class _Importer:
            def read_portrait_preview(self, review):
                return None

        monkeypatch.setattr(personas_screen_module, "ActorPackImportReview", _Review)
        monkeypatch.setattr(
            personas_screen_module,
            "ActorPackImportReviewDialog",
            lambda review, preview: object(),
        )
        app = PersonasTestApp(mock_app_instance)
        notifications: list[tuple[str, str]] = []
        rows_at_toast: list[tuple[str, ...]] = []

        def _notify(message, severity="information", **kwargs):
            notifications.append((str(message), severity))
            if str(message).startswith("Actor Pack"):
                rows_at_toast.append(visible_item_ids(app.screen))

        app.notify = _notify
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.click("#personas-mode-personas")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert visible_item_ids(screen) == ("persona:p-1",)
            pilot.app.push_screen_wait = AsyncMock(return_value="create_new")
            await screen._import_actor_pack_from_path(
                tmp_path / "incoming.tldw-actor-pack", _Controller(), _Importer()
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert notifications[-1] == ("Actor Pack activated.", "information")
            # The toast follows the redraw, as a character pack's does.
            assert rows_at_toast == [("persona:p-1", "persona:local-persona-imported")]


@pytest.mark.bootstrap_profile
class TestPersonaHumanIdentityRemoval:
    """Personas never identify the human user (F-034: "who you play" copy
    teaches the play-identity convention without reviving that framing)."""

    async def _select_profile(self, pilot):
        screen = await _mounted(pilot)
        await pilot.pause()
        await pilot.click("#personas-mode-personas")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await select_roleplay_item(pilot, pilot.app.screen, "persona:p-1", via="click")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        return screen

    async def test_preview_ignores_seeded_legacy_human_value(
        self,
        mock_app_instance,
        stub_characters,
        legacy_human_config,
    ):
        profile_lister = Mock()
        profile_lister.list_persona_profiles.return_value = [dict(PROFILE)]
        mock_app_instance.app_config = legacy_human_config.mapping
        mock_app_instance.local_character_persona_service = profile_lister
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            pane = screen.query_one(PersonasPreviewPane)
            greeting = screen.preview._load_greetings(
                {"first_message": "Hello {{user}}, I am {{char}}."},
                "Elara",
            )
            await pane.seed_greeting(greeting)
            pane.append_user("Hi")
            await pilot.pause()

            assert greeting == "Hello User, I am Elara."
            assert pane._user_label == "User"
            assert pane.transcript_text().endswith("User: Hi")
            profile_lister.list_persona_profiles.assert_not_called()

        legacy_human_config.assert_unchanged()

    async def test_workbench_exposes_no_human_identity_controls_or_marker(
        self,
        mock_app_instance,
        stub_characters,
        stub_scope_service,
        legacy_human_config,
    ):
        mock_app_instance.app_config = legacy_human_config.mapping
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test() as pilot:
            screen = await self._select_profile(pilot)
            row = item_at(screen, "persona:p-1")
            exposed = {
                "active summary": bool(
                    list(screen.query("#personas-active-profile-summary"))
                ),
                "set/clear button": bool(list(screen.query("#personas-set-my-name"))),
                # The painted prompt, gutter included, in both glyph forms
                # (frame slice B2b): B2a read the row's data (``row.name``),
                # which a marker the list paints never reaches, so the check
                # could not fail.
                "active marker": any(marker in row.painted for marker in ("●", "[*]")),
                "pointer toggle handler": hasattr(
                    PersonasScreen, "_handle_set_my_name"
                ),
            }
            assert exposed == {
                "active summary": False,
                "set/clear button": False,
                "active marker": False,
                "pointer toggle handler": False,
            }

        legacy_human_config.assert_unchanged()

    @pytest.mark.parametrize("runtime_source", ("local", "server"))
    async def test_character_handoff_uses_user_without_profile_override(
        self,
        monkeypatch,
        legacy_human_config,
        runtime_source,
    ):
        local_profile_service = Mock()
        local_profile_service.list_persona_profiles.return_value = [dict(PROFILE)]
        server_profile_service = Mock()
        server_profile_service.list_persona_profiles = AsyncMock(
            return_value={"items": [dict(PROFILE)], "total": 1}
        )
        server_profile_service.get_character = AsyncMock(
            return_value={
                "id": 7,
                "name": "Elara",
                "first_message": "Hello {{user}}, I am {{char}}.",
                "system_prompt": "Stay curious.",
            }
        )
        db = SimpleNamespace(
            get_local_authority_id=Mock(return_value="local-authority"),
            get_character_card_by_id=Mock(
                side_effect=AssertionError(
                    "Chat now must use the source-aware scope service"
                )
            ),
        )
        server_target_id = "configured-target-7"
        server_authority_id = "server-user-v1:" + ("d" * 64)
        authority_resolver = AsyncMock(return_value=server_authority_id)
        authority_capture = object()

        async def resolve_authority_for_capture(
            *,
            expected_server_id,
            context_capture,
        ):
            assert context_capture is authority_capture
            return await authority_resolver(expected_server_id=expected_server_id)

        class _CapturingStore(ConsoleChatStore):
            """Real in-memory Console store that records what was appended.

            task-14920: this was a hand-rolled stub implementing only
            ``create_session``/``append_message``. Once the handoff started
            seeding the greeting through
            ``ConsoleChatStore.seed_character_roleplay`` (commit a6cc05d8b),
            the stub no longer had the method production calls, and the
            handoff's ``except Exception`` swallowed the ``AttributeError``
            -- so this test silently asserted "no greeting" instead of
            failing on a stale double. Subclassing the real store keeps the
            greeting expansion under production's control.
            """

            def __init__(self):
                super().__init__()
                self.session = None
                self.messages = []

            def create_session(self, **kwargs):
                self.session = super().create_session(**kwargs)
                return self.session

            def append_message(
                self, session_id, *, role, content, persist=False, **kwargs
            ):
                self.messages.append(
                    {
                        "session_id": session_id,
                        "role": role,
                        "content": content,
                        "persist": persist,
                    }
                )
                return super().append_message(
                    session_id,
                    role=role,
                    content=content,
                    persist=persist,
                    **kwargs,
                )

        runtime_app = SimpleNamespace(
            app_config=legacy_human_config.mapping,
            active_server_id=(server_target_id if runtime_source == "server" else None),
            chachanotes_db=db,
            character_persona_scope_service=server_profile_service,
            local_character_persona_service=local_profile_service,
            server_context_provider=SimpleNamespace(
                capture_character_authority_context=Mock(
                    return_value=authority_capture
                ),
                is_character_authority_context_current=Mock(
                    side_effect=lambda capture: capture is authority_capture
                ),
                resolve_character_authority_id=resolve_authority_for_capture,
            ),
        )
        from tldw_chatbook.Chat.console_runtime import ensure_console_runtime

        store = _CapturingStore()
        ensure_console_runtime(runtime_app).set_chat_store(store)
        screen = ChatScreen(runtime_app)
        baseline = ConsoleSessionSettings(
            provider="anthropic",
            model="claude-3-haiku",
        )

        monkeypatch.setattr(
            ConsoleSessionController,
            "_default_console_session_settings",
            lambda self: baseline,
        )
        monkeypatch.setattr(
            ChatScreen,
            "_sync_native_console_chat_ui",
            AsyncMock(),
        )
        monkeypatch.setattr(
            ChatScreen,
            "_focus_console_composer_if_needed",
            lambda self, **kwargs: None,
        )
        payload = ChatHandoffPayload(
            source="personas",
            item_type="character-card",
            title="Elara",
            body="Character summary",
            runtime_backend=runtime_source,
            source_owner=runtime_source,
            source_selector_state=runtime_source,
            active_server_profile_id=(
                server_target_id if runtime_source == "server" else None
            ),
            metadata={
                "intent": "start_chat",
                "selected_kind": "character",
                "selected_record_id": "7",
                "selected_name": "Elara",
                "selected_target_id": f"{runtime_source}:character:7",
                "backend": runtime_source,
            },
        )

        assert await screen._session._start_character_console_session(payload) is True
        assert store.session is not None
        assert not hasattr(store.session.settings, "user_profile_label")
        assert [message["content"] for message in store.messages] == [
            "Hello User, I am Elara."
        ]
        local_profile_service.list_persona_profiles.assert_not_called()
        server_profile_service.list_persona_profiles.assert_not_awaited()
        server_profile_service.get_character.assert_awaited_once_with(
            7, mode=runtime_source
        )
        db.get_character_card_by_id.assert_not_called()
        if runtime_source == "local":
            db.get_local_authority_id.assert_called_once_with()
            authority_resolver.assert_not_awaited()
            assert store.session.assistant_authority_id == "local-authority"
        else:
            db.get_local_authority_id.assert_not_called()
            authority_resolver.assert_awaited_once_with(
                expected_server_id=server_target_id
            )
            assert store.session.assistant_authority_id == server_authority_id
        legacy_human_config.assert_unchanged()

    async def test_profile_rename_does_not_follow_legacy_pointer(
        self,
        mock_app_instance,
        stub_characters,
        stub_scope_service,
        legacy_human_config,
    ):
        mock_app_instance.app_config = legacy_human_config.mapping
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test() as pilot:
            screen = await self._select_profile(pilot)
            renamed = {**PROFILE, "name": "Chronicler"}
            stub_scope_service.list_persona_profiles = AsyncMock(
                return_value={"items": [renamed], "total": 1}
            )
            await screen._ensure_center_view("persona-editor")
            await screen._after_profile_save({"id": "p-1", "name": "Chronicler"})
            await pilot.pause()
            assert screen.state.selected_entity_name == "Chronicler"

        legacy_human_config.assert_unchanged()

    async def test_profile_delete_does_not_clear_legacy_pointer(
        self,
        mock_app_instance,
        stub_characters,
        stub_scope_service,
        legacy_human_config,
    ):
        mock_app_instance.app_config = legacy_human_config.mapping
        stub_scope_service.get_persona_profile = AsyncMock(
            return_value={**PROFILE, "version": 1}
        )
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test() as pilot:
            screen = await self._select_profile(pilot)
            await screen._delete_entity("persona", "p-1", 1)
            await pilot.pause()
            stub_scope_service.delete_persona_profile.assert_awaited_once()

        legacy_human_config.assert_unchanged()


class TestCharactersEmptyStateGuidance:
    """task-436: Characters mode shows onboarding guidance when nothing is
    selected, instead of a blank center pane that reads as broken.

    F-031 (task-2082) layers first-paint auto-select on top: a non-empty
    library mounts with its first row already selected (guidance hidden,
    card shown), so the guidance state is only reachable with an empty
    library, after a delete, or after a mode round-trip.
    """

    @pytest.fixture
    def stub_conversations(self, monkeypatch):
        """Mirrors TestDelete.stub_conversations: stub the DB resolver and
        conversation listing so a real character selection/delete round-trip
        doesn't hit an unstubbed DB."""
        monkeypatch.setattr(
            "tldw_chatbook.UI.Screens.personas_screen.PersonasScreen._character_db", lambda _self: object()
        )
        _install_conversation_db(
            monkeypatch, [_conversation_record(1, title="First case")]
        )

    @staticmethod
    def _bypass_confirm(screen, result: bool) -> None:
        async def _confirm(name: str) -> bool:
            return result

        screen._confirm_delete = _confirm

    async def _select_first_character(self, pilot):
        screen = await _mounted(pilot)
        await pilot.pause()
        await select_roleplay_item(pilot, pilot.app.screen, "character:1", via="click")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        return screen

    async def test_first_paint_auto_selects_first_library_row(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """F-031: a non-empty library mounts with its first row selected -
        card loaded, inspector awake - instead of a void center."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.state.selected_entity_id == "1"
            assert screen.state.selected_entity_kind == "character"
            assert screen.state.selected_entity_name == "Detective Sam"
            assert screen.query_one("#ccp-character-card-view").display is True
            assert (
                screen.query_one("#personas-characters-empty", Static).display is False
            )
            assert "Selected: Detective Sam" in str(
                screen.query_one("#personas-selected-name", Static).renderable
            )
            # Auto-select must not move focus (focus-steal guards, F-031).
            search = screen.query_one("#personas-library-search", Input)
            assert not search.has_focus

    async def test_first_paint_auto_select_leaves_a_dialog_on_top_alone(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """TASK-47842: the initial load can finish after the user opened a
        dialog from Personas (Import's buddy review). The first row is then
        not selected behind it; with nothing on top it still is."""
        from textual.screen import ModalScreen

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            screen.state.clear_selection()
            await app.push_screen(ModalScreen())
            await pilot.pause()
            await screen._auto_select_first_library_row()
            assert screen.state.selected_entity_id is None
            app.pop_screen()
            await pilot.pause()
            # Control: the same call with Personas on top selects the row.
            await screen._auto_select_first_library_row()
            assert screen.state.selected_entity_id == "1"

    async def test_first_paint_auto_select_keeps_unsaved_guards_quiet(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """F-031: the auto-selected row is a clean selection - no unsaved
        state, no guard dialog on a follow-up selection."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.state.selected_entity_id == "1"
            assert screen.state.has_unsaved_changes is False
            # A second selection runs the clean fast path (no confirm).
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:2", via="click"
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.state.selected_entity_id == "2"

    async def test_guidance_shown_when_library_empty(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        """With no rows there is nothing to auto-select: the no-selection
        guidance paints (the state first-time users with no card see until
        they New/Import one)."""
        monkeypatch.setattr(
            character_handler_module, "fetch_all_characters", lambda _db: []
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.state.active_mode == "characters"
            assert not screen.state.selected_entity_id
            guidance = screen.query_one("#personas-characters-empty", Static)
            assert guidance.display is True
            body = str(guidance.renderable)
            # F-035: the truly-empty copy names the creation actions (and no
            # longer claims there is a list to pick from).
            assert "No characters yet" in body
            assert "New" in body and "Import" in body
            assert "Pick one from the list" not in body
            assert screen.query_one("#ccp-character-card-view").display is False

    async def test_guidance_adapts_when_library_has_items(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """F-035: with characters in the library, a cleared selection asks
        for a pick - the New/Import onboarding copy would be wrong here."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            # F-031 auto-selected row 1; a mode round-trip clears the
            # selection while the non-empty library stays.
            await screen._apply_mode("lore")
            await pilot.pause()
            await screen._apply_mode("characters")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert not screen.state.selected_entity_id
            assert screen._character_total > 0
            guidance = screen.query_one("#personas-characters-empty", Static)
            assert guidance.display is True
            body = str(guidance.renderable)
            assert body == "Pick a character from the list to see it here."
            assert "Import" not in body

    async def test_guidance_uses_left_aligned_empty_state_convention(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        """F-035: empty copy aligns like the app's other empty states
        (left/top, cf. .chat-empty-state), not centered in a void."""
        monkeypatch.setattr(
            character_handler_module, "fetch_all_characters", lambda _db: []
        )
        app = StyledPersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            guidance = screen.query_one("#personas-characters-empty", Static)
            assert guidance.display is True
            assert str(guidance.styles.text_align) == "left"
            assert guidance.styles.content_align_horizontal == "left"
            assert guidance.styles.content_align_vertical == "top"

    async def test_guidance_hidden_after_selection(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            # First paint already auto-selected row 1 (F-031), so the
            # guidance is hidden from the start...
            assert screen.state.selected_entity_id == "1"
            assert (
                screen.query_one("#personas-characters-empty", Static).display is False
            )
            # ...and stays hidden when the selection moves to another row.
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:2", via="click"
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.state.selected_entity_id == "2"
            assert (
                screen.query_one("#personas-characters-empty", Static).display is False
            )
            assert screen.query_one("#ccp-character-card-view").display is True

    async def test_guidance_hidden_in_other_modes(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await screen._apply_mode("lore")
            await pilot.pause()
            assert (
                screen.query_one("#personas-characters-empty", Static).display is False
            )
            await screen._apply_mode("characters")
            await pilot.pause()
            assert (
                screen.query_one("#personas-characters-empty", Static).display is True
            )

    async def test_guidance_returns_after_delete(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        monkeypatch.setattr(
            character_handler_module,
            "delete_character",
            lambda _db, character_id, expected_version: True,
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._select_first_character(pilot)
            assert (
                screen.query_one("#personas-characters-empty", Static).display is False
            )
            self._bypass_confirm(screen, True)
            screen.query_one("#personas-delete", Button).press()
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert not screen.state.selected_entity_id
            assert (
                screen.query_one("#personas-characters-empty", Static).display is True
            )


class TestKeyboardInteraction:
    """UX-E2: context-sensitive Escape, real Ctrl+S, mode keys, managed focus."""

    @pytest.fixture
    def stub_conversations(self, monkeypatch):
        """Stub the DB resolver, conversation listing, and message retrieval."""
        monkeypatch.setattr(
            "tldw_chatbook.UI.Screens.personas_screen.PersonasScreen._character_db", lambda _self: object()
        )
        _install_conversation_db(
            monkeypatch, [_conversation_record(1, title="First case")]
        )
        monkeypatch.setattr(
            conversations_controller_module,
            "retrieve_conversation_messages_for_ui",
            lambda db, conversation_id, character_name, user_name, **kwargs: [
                ("Hello there", "Greetings, detective."),
            ],
        )

    @staticmethod
    def _bypass_confirm(screen, answer: bool) -> list[bool]:
        """Stub the unsaved-changes confirm; returns a call log."""
        calls: list[bool] = []

        async def fake_confirm() -> bool:
            calls.append(answer)
            return answer

        screen._confirm_discard_unsaved = fake_confirm
        return calls

    async def _open_create_editor(self, pilot):
        screen = await _mounted(pilot)
        await pilot.pause()
        await start_new(pilot, via="ctrl+n")
        await pilot.pause()
        assert screen._edit_mode == "create"
        return screen

    async def test_escape_cancels_editor_via_guard(
        self, mock_app_instance, stub_characters
    ):
        """Esc in the editor takes the SAME guarded cancel path as the button."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._open_create_editor(pilot)
            # Type into the focused Name input first: dirty tracking is
            # change-based, so a pristine editor would cancel dialog-free.
            await pilot.press("x")
            await pilot.pause()
            confirms = self._bypass_confirm(screen, True)
            # Frame slice B3 (spec 4.5): the first Escape leaves the field for
            # the editor's Cancel (rung 3), the second cancels (rung 5).
            await pilot.press("escape", "escape")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            # The guard was consulted (real edit present), not bypassed.
            assert confirms == [True]
            assert screen._edit_mode == "view"
            assert screen.query_one("#ccp-character-editor-view").display is False

    async def test_escape_keeps_editor_when_guard_declined(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._open_create_editor(pilot)
            await pilot.press("x")  # real edit; the guard must fire
            await pilot.pause()
            confirms = self._bypass_confirm(screen, False)
            # Frame slice B3 (spec 4.5): the first Escape leaves the field for
            # the editor's Cancel (rung 3), the second cancels (rung 5).
            await pilot.press("escape", "escape")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert confirms == [False]
            assert screen._edit_mode == "create"
            assert screen.query_one("#ccp-character-editor-view").display is True

    async def test_escape_in_conversation_transcript_returns_to_card(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:1", via="click"
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            await pilot.click("#personas-conversation-row-conv-1")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            transcript = screen.query_one("#personas-conversation-transcript-view")
            assert transcript.display is True
            # Selection and asynchronous preview completion keep arrow-key
            # browsing anchored in the conversations list.
            focused = pilot.app.focused
            assert focused is not None and focused.id == "personas-conversations-list"
            await pilot.press("escape")
            await pilot.pause()
            assert transcript.display is False
            assert screen.query_one("#ccp-character-card-view").display is True
            # Back returns focus to the conversations list in the inspector.
            focused = pilot.app.focused
            assert focused is not None and focused.id == "personas-conversations-list"

    @pytest.mark.parametrize("closing", ["editor", "transcript"])
    async def test_focus_after_editor_cancel_and_transcript_back_is_never_none(
        self, mock_app_instance, stub_characters, stub_conversations, closing
    ):
        """Spec I1: Escape closing the editor (two presses: leave the field,
        then cancel the clean draft) or the transcript from inside it (rung 4)
        hides the widget that held focus; focus then sits on a displayed
        control inside the screen's content, never on None or a hidden
        sibling."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            if closing == "editor":
                screen = await self._open_create_editor(pilot)
                presses = 2
            else:
                screen = await _mounted(pilot)
                await select_roleplay_item(pilot, screen, "character:1", via="click")
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()
                await pilot.click("#personas-conversation-row-conv-1")
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()
                # Focus inside the transcript, which Back hides (rung 4).
                screen.query_one("#personas-transcript-scroll").focus()
                await pilot.pause()
                presses = 1
            for _ in range(presses):
                await pilot.press("escape")
                await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen._edit_mode == "view"
            transcript = screen.query_one("#personas-conversation-transcript-view")
            assert transcript.display is False
            focused = screen.focused
            assert focused is not None and focused in screen.focus_chain, focused
            assert any(node.id == "screen-content" for node in focused.ancestors)
            for node in focused.ancestors_with_self:
                if node is screen:
                    break
                assert node.display, node

    async def test_escape_blurs_search_input(self, mock_app_instance, stub_characters):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await pilot.press("ctrl+f")
            await pilot.pause()
            assert pilot.app.focused.id == "personas-library-search"
            await pilot.press("escape")
            await pilot.pause()
            focused = pilot.app.focused
            assert focused is not None and focused.id == "personas-library-rows"
            # Still in view mode; nothing else changed.
            assert screen._edit_mode == "view"

    async def test_ctrl_s_saves_from_editor(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        created = []
        monkeypatch.setattr(
            character_handler_module,
            "create_character",
            lambda _db, data: created.append(data) or 99,
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._open_create_editor(pilot)
            screen.query_one("#personas-char-editor-name", Input).value = "New Hero"
            await pilot.press("ctrl+s")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen._edit_mode == "view"
        assert created and created[0]["name"] == "New Hero"

    async def test_save_persists_staged_avatar_bytes(
        self, mock_app_instance, stub_characters, monkeypatch, tmp_path
    ):
        avatar = tmp_path / "avatar.png"
        avatar.write_bytes(b"\x89PNG staged avatar")
        created: list[dict[str, Any]] = []
        monkeypatch.setattr(
            character_handler_module,
            "create_character",
            lambda _db, data: created.append(dict(data)) or 99,
        )
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await start_new(pilot)
            await pilot.pause()
            screen.query_one("#personas-char-editor-name", Input).value = "Avatar Hero"
            await screen._stage_character_avatar_from_path(str(avatar))
            await pilot.pause()
            await pilot.press("ctrl+s")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

        assert created
        assert created[0]["name"] == "Avatar Hero"
        assert created[0]["image"] == b"\x89PNG staged avatar"

    async def test_ctrl_s_noop_in_view_mode(
        self, mock_app_instance, stub_characters, monkeypatch
    ):
        created = []
        monkeypatch.setattr(
            character_handler_module,
            "create_character",
            lambda _db, data: created.append(data) or 99,
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await pilot.press("ctrl+s")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen._edit_mode == "view"
            # Frame slice B3 (owner decision O1, spec 4.8 L6): a stray press
            # says so at the head of the footer.
            footer = screen.query_one(AppFooterStatus)
            assert footer.shortcut_text.startswith("ctrl+s: nothing to save here | ")
        assert created == []

    async def test_footer_save_hint_flips_with_edit_mode(
        self, mock_app_instance, stub_characters
    ):
        # ctrl+s stays hidden in the native Footer; edit-mode transitions still
        # gate whether saving is meaningful (no-op in view mode).
        bindings_by_key = {binding.key: binding for binding in PersonasScreen.BINDINGS}
        assert bindings_by_key["ctrl+s"].show is False
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            assert screen._edit_mode == "view"

            def _save_shown(context):
                # Frame slice B3 (spec 4.8): the footer lists only what it shows.
                return "ctrl+s save" in context.render()

            assert _save_shown(screen._shortcut_context()) is False
            await start_new(pilot, via="ctrl+n")
            await pilot.pause()
            assert screen._edit_mode == "create"
            assert _save_shown(screen._shortcut_context()) is True
            # The footer was re-registered on the transition.
            # task-264: the registration lands on the SCREEN's own footer,
            # not the harness's default-screen stand-in.
            footer = screen.query_one(AppFooterStatus)
            assert "ctrl+s save unavailable" not in footer.shortcut_text
            assert "ctrl+s save" in footer.shortcut_text
            # Frame slice B3 (owner decision O1): Ctrl+S saves, and the hint
            # shows, only while the editor holds focus.
            name = screen.query_one("#personas-char-editor-name")
            screen.query_one("#personas-library-rows").focus()
            await pilot.pause()
            assert _save_shown(screen._shortcut_context()) is False
            assert "ctrl+s" not in footer.shortcut_text
            name.focus()
            await pilot.pause()
            assert _save_shown(screen._shortcut_context()) is True
            confirms = self._bypass_confirm(screen, True)
            # Frame slice B3 (spec 4.5): the first Escape leaves the field for
            # the editor's Cancel (rung 3), the second cancels (rung 5).
            await pilot.press("escape", "escape")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            # A pristine create session cancels without the discard dialog
            # (change-based dirty tracking).
            assert confirms == []
            assert screen._edit_mode == "view"
            assert _save_shown(screen._shortcut_context()) is False
            # task-445: unavailable hints are dropped entirely rather than
            # rendered with a literal "unavailable" suffix.
            assert "ctrl+s save" not in footer.shortcut_text

    async def test_mode_keys_switch_modes(
        self, mock_app_instance, stub_characters, stub_scope_service
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            # Single-letter mode keys (ADR-152): p = Personas. Since frame
            # slice B3 they act only on navigation surfaces (check_action), so
            # the keys are pressed from the items list.
            screen.query_one("#personas-library-rows").focus()
            await pilot.pause()
            await pilot.press("p")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.state.active_mode == "personas"
            # ]/[ cycle through the strip order from the active mode.
            # "prompts" is retired from the strip (Task 7), so "dictionaries"
            # is next after "personas".
            await pilot.press("right_square_bracket")
            await pilot.pause()
            assert screen.state.active_mode == "dictionaries"
            await pilot.press("left_square_bracket")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.state.active_mode == "personas"

    async def test_focus_lands_in_editor_name_on_create(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            await self._open_create_editor(pilot)
            await pilot.pause()
            focused = pilot.app.focused
            assert focused is not None
            assert focused.id == "personas-char-editor-name"

    async def test_focus_returns_to_library_after_cancel(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await self._open_create_editor(pilot)
            self._bypass_confirm(screen, True)
            # Frame slice B3 (spec 4.5): the first Escape leaves the field for
            # the editor's Cancel (rung 3), the second cancels (rung 5).
            await pilot.press("escape", "escape")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            focused = pilot.app.focused
            assert focused is not None
            assert focused.id == "personas-library-rows"


class TestDirtyTracking:
    """UX-E3: change-based dirty tracking, live header state, row badges."""

    @pytest.fixture
    def stub_conversations(self, monkeypatch):
        monkeypatch.setattr(
            "tldw_chatbook.UI.Screens.personas_screen.PersonasScreen._character_db", lambda _self: object()
        )
        _install_conversation_db(monkeypatch, [])

    @staticmethod
    def _bypass_confirm(screen, answer: bool) -> list[bool]:
        """Stub the unsaved-changes confirm; returns a call log."""
        calls: list[bool] = []

        async def fake_confirm() -> bool:
            calls.append(answer)
            return answer

        screen._confirm_discard_unsaved = fake_confirm
        return calls

    async def _edit_first_character(self, pilot):
        from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
            EditCharacterRequested,
        )

        screen = await _mounted(pilot)
        await pilot.pause()
        await select_roleplay_item(pilot, pilot.app.screen, "character:1", via="click")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        screen.post_message(EditCharacterRequested("1"))
        await pilot.pause()
        assert screen._edit_mode == "edit"
        return screen

    @staticmethod
    async def _type_in_description(pilot, screen):
        from textual.widgets import TextArea

        screen.query_one("#personas-char-editor-description", TextArea).focus()
        await pilot.pause()
        await pilot.press("x")
        await pilot.pause()

    async def test_edit_without_changes_switches_without_dialog(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Edit then click away with zero keystrokes: no discard dialog."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._edit_first_character(pilot)
            assert screen.state.has_unsaved_changes is False
            confirms = self._bypass_confirm(screen, True)
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:2", via="click"
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert confirms == []
            assert screen.state.selected_entity_id == "2"
            assert screen._edit_mode == "view"

    async def test_typing_marks_dirty_and_guard_fires(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._edit_first_character(pilot)
            await self._type_in_description(pilot, screen)
            assert screen.state.has_unsaved_changes is True
            confirms = self._bypass_confirm(screen, True)
            await select_roleplay_item(
                pilot, pilot.app.screen, "character:2", via="click"
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert confirms == [True]
            assert screen.state.selected_entity_id == "2"

    async def test_persona_editor_typing_marks_dirty_and_guard_fires(
        self, mock_app_instance, stub_characters, stub_conversations, stub_scope_service
    ):
        """Carryover: PersonaProfileEditorWidget._field_changed parity with the
        character editor — typing posts EditorContentChanged exactly once, the
        screen marks the session unsaved, and leaving consults the guard."""
        from textual.widgets import TextArea

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await pilot.click("#personas-mode-personas")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            await select_roleplay_item(
                pilot, pilot.app.screen, "persona:p-1", via="click"
            )
            await pilot.pause()
            screen.post_message(EditPersonaProfileRequested("p-1"))
            await pilot.pause()
            assert screen._edit_mode == "edit"
            # Programmatic population must not have marked the session dirty.
            assert screen.state.has_unsaved_changes is False
            screen.query_one("#personas-editor-description", TextArea).focus()
            await pilot.pause()
            await pilot.press("x")
            await pilot.pause()
            assert screen.state.has_unsaved_changes is True
            readiness = str(
                screen.query_one("#personas-readiness-console", Static).renderable
            )
            # F-032 intent copy for the unsaved gate.
            assert readiness == "Save or discard your edits to chat in Console."
            confirms = self._bypass_confirm(screen, True)
            await pilot.click("#personas-mode-characters")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert confirms == [True]
            assert screen.state.active_mode == "characters"

    async def test_programmatic_load_does_not_mark_dirty(
        self, mock_app_instance, stub_characters, stub_conversations
    ):
        """Populating the editor (load/new) must not count as a user change."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._edit_first_character(pilot)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.state.has_unsaved_changes is False
            # Same for a fresh create session (new_character population).
            await start_new(pilot, via="ctrl+n")
            await pilot.pause()
            await pilot.pause()
            assert screen._edit_mode == "create"
            assert screen.state.has_unsaved_changes is False

    async def test_title_reflects_editing_state(
        self, mock_app_instance, stub_characters, stub_conversations, monkeypatch
    ):
        monkeypatch.setattr(
            character_handler_module, "update_character", lambda _db, cid, data: True
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await self._edit_first_character(pilot)
            subtitle = screen.query_one(
                "#personas-header #workbench-header-subtitle", Static
            )
            item = screen.query_one("#personas-header-item", FittedText)
            chip = screen.query_one("#personas-header-unsaved", FittedText)
            assert str(subtitle.renderable) == "Characters"
            assert item.value == ("Detective Sam", True)
            assert chip.display is False
            await self._type_in_description(pilot, screen)
            assert chip.display is True
            assert chip.value == "Unsaved changes"
            await pilot.press("ctrl+s")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            # Save-in-place: the editor stays open, so the item still reads
            # "editing", and the save cleared the aggregate, so the chip goes.
            assert item.value == ("Detective Sam", True)
            assert chip.display is False
            title = screen.query_one("#personas-header #workbench-header-title", Static)
            # F-034: the screen's one public name matches the nav label.
            assert str(title.renderable) == "Roleplay"

    async def test_import_refreshes_attach_action(
        self,
        mock_app_instance,
        stub_characters,
        stub_conversations,
        monkeypatch,
        tmp_path,
    ):
        """UX-E2 carryover: import-selection must enable the attach action."""
        source = tmp_path / "card.json"
        source.write_bytes(b'{"name":"Detective Sam"}')
        # F-031 auto-selects the first row on a fresh mount when rows exist;
        # the "no prior selection" baseline this test pins needs an empty
        # library.
        monkeypatch.setattr(
            character_handler_module, "fetch_all_characters", lambda _db: []
        )
        monkeypatch.setattr(
            character_handler_module,
            "inspect_character_card_tts_attachment",
            lambda _source_bytes: CharacterCardTTSInspection(),
        )
        monkeypatch.setattr(
            character_handler_module,
            "import_character_card_with_outcome",
            lambda _db, _source_bytes: CharacterCardImportOutcome(1, False, None, None),
        )
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            assert screen._console_action_allowed() is False  # no prior selection
            await screen._import_character_from_path(str(source))
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen._console_action_allowed() is True


class TestCharacterTTSPortabilityDialogs:
    """Mounted contracts for the two explicit imported-voice decisions."""

    @staticmethod
    def _collision_plan(
        allowed_choices: tuple[str, ...],
    ) -> PortableProfileImportPlan:
        profile = _character_tts_profile(1)
        portable = _portable_tts_profile(profile)
        return PortableProfileImportPlan(
            observation=PortableProfileAvailabilityObservation(
                7,
                3,
                portable,
                "available",
            ),
            allowed_choices=allowed_choices,
            reuse_profile=profile if "reuse" in allowed_choices else None,
            copy_candidate=_portable_tts_profile(
                profile,
                profile_id=UUID("33333333-3333-4333-8333-333333333333"),
            ),
        )

    async def test_collision_dialog_returns_explicit_reuse_choice(self):
        from tldw_chatbook.Widgets.Persona_Widgets.character_tts_portability_dialogs import (
            CharacterTTSProfileCollisionDialog,
        )

        app = App()
        results: list[str | None] = []
        plan = self._collision_plan(("reuse", "copy"))
        async with app.run_test(size=(100, 35)) as pilot:
            dialog = CharacterTTSProfileCollisionDialog(plan)
            await app.push_screen(dialog, callback=results.append)
            await pilot.pause()

            assert dialog.query_one("#character-tts-collision-reuse", Button)
            assert dialog.query_one("#character-tts-collision-copy-profile", Button)
            await pilot.click("#character-tts-collision-reuse")
            await pilot.pause()

        assert results == ["reuse"]

    async def test_collision_dialog_returns_copy_when_reuse_is_unsafe(self):
        from tldw_chatbook.Widgets.Persona_Widgets.character_tts_portability_dialogs import (
            CharacterTTSProfileCollisionDialog,
        )

        app = App()
        results: list[str | None] = []
        plan = self._collision_plan(("copy",))
        async with app.run_test(size=(100, 35)) as pilot:
            dialog = CharacterTTSProfileCollisionDialog(plan)
            await app.push_screen(dialog, callback=results.append)
            await pilot.pause()

            assert not dialog.query("#character-tts-collision-reuse")
            await pilot.click("#character-tts-collision-copy-profile")
            await pilot.pause()

        assert results == ["copy"]

    async def test_existing_character_dialog_requires_explicit_apply(self):
        from tldw_chatbook.Widgets.Persona_Widgets.character_tts_portability_dialogs import (
            CharacterTTSExistingAssignmentDialog,
        )

        app = App()
        results: list[bool] = []
        async with app.run_test(size=(100, 35)) as pilot:
            dialog = CharacterTTSExistingAssignmentDialog()
            await app.push_screen(dialog, callback=results.append)
            await pilot.pause()

            assert dialog.query_one("#character-tts-existing-cancel", Button)
            await pilot.click("#character-tts-existing-confirm")
            await pilot.pause()

        assert results == [True]


class TestConfirmationDialogEscape:
    """Keyboard users must be able to dismiss the shared confirm dialog."""

    async def test_confirmation_dialog_escape_cancels(self):
        from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

        results: list[bool] = []

        class DialogApp(ConsolidatedCSSApp):
            def on_mount(self) -> None:
                self.push_screen(ConfirmationDialog(), callback=results.append)

        app = DialogApp()
        async with app.run_test() as pilot:
            await pilot.pause()
            assert isinstance(pilot.app.screen, ConfirmationDialog)
            await pilot.press("escape")
            await pilot.pause()
            assert results == [False]
            assert not isinstance(pilot.app.screen, ConfirmationDialog)


class TestImportExportFilters:
    """The file-picker filters must use callable testers, not glob strings.

    Regression guard for the P0 crash: ``Filter.__call__`` does
    ``self.tester(path)``; a glob STRING tester ("*.json") raises
    ``TypeError: 'str' object is not callable`` and tears down the session
    when Import / Export JSON / Export PNG is pressed. We drive the real
    import/export workers, capture the picker actually built, and assert
    every filter is callable and returns a bool without raising.
    """

    @staticmethod
    def _assert_filters_callable(filters) -> None:
        from pathlib import Path

        # ``selections`` enumerates every registered filter; each must be a
        # callable tester that survives being invoked on a Path.
        assert bool(filters)
        for _name, filter_id in filters.selections:
            entry = filters[filter_id]
            for sample in (Path("x.json"), Path("x.png"), Path("x.txt")):
                result = entry(sample)
                assert isinstance(result, bool)

    async def _capture_picker(self, pilot, screen, launch):
        from unittest.mock import AsyncMock

        captured: dict = {}

        async def _fake_push_screen_wait(picker):
            captured["picker"] = picker
            return None  # user cancels; the worker returns cleanly

        pilot.app.push_screen_wait = AsyncMock(side_effect=_fake_push_screen_wait)
        await launch()
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert "picker" in captured, "picker was never pushed"
        return captured["picker"]

    async def test_import_filters_are_callable(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            picker = await self._capture_picker(
                pilot, screen, screen._roleplay_import_worker
            )
            self._assert_filters_callable(picker.filters)

    async def test_import_filters_include_markdown(
        self, mock_app_instance, stub_characters
    ):
        from pathlib import Path

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            picker = await self._capture_picker(
                pilot, screen, screen._roleplay_import_worker
            )
            filter_by_name = {
                name: picker.filters[filter_id]
                for name, filter_id in picker.filters.selections
            }

            # Markdown stays importable via its own dedicated sub-filter, but
            # is NOT part of the broad default (task-431 AC#1): a plain docs
            # folder full of .md files should not read as a folder of
            # character cards. Frame slice B2b: one picker for every kind,
            # "Roleplay files" by default (owner decision D3).
            assert list(filter_by_name) == ["Roleplay files", "Markdown", "All Files"]
            assert filter_by_name["Roleplay files"](Path("character.md")) is False
            assert filter_by_name["Roleplay files"](Path("character.markdown")) is False
            assert filter_by_name["Markdown"](Path("character.md")) is True
            assert filter_by_name["Markdown"](Path("character.markdown")) is True
            assert filter_by_name["Markdown"](Path("character.json")) is False

    async def test_import_filters_character_cards_accepts_webp_not_md(
        self, mock_app_instance, stub_characters
    ):
        """task-431 AC#1: the default filter accepts .webp, drops .md as a card.

        Frame slice B2b: it also lists both pack formats (owner decision D3);
        dev's "Card Images (PNG/WebP)" sub-filter is gone with the one picker.
        """
        from pathlib import Path

        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            picker = await self._capture_picker(
                pilot, screen, screen._roleplay_import_worker
            )
            filter_by_name = {
                name: picker.filters[filter_id]
                for name, filter_id in picker.filters.selections
            }

            roleplay_files = filter_by_name["Roleplay files"]
            assert roleplay_files(Path("x.webp")) is True
            assert roleplay_files(Path("x.png")) is True
            assert roleplay_files(Path("x.json")) is True
            assert roleplay_files(Path("x.tldw-actor-pack")) is True
            assert roleplay_files(Path("x.tldw-persona-vpack")) is True
            assert roleplay_files(Path("README.md")) is False
            assert roleplay_files(Path("x.markdown")) is False
            assert roleplay_files(Path("x.txt")) is False

    async def test_export_json_filters_are_callable(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            picker = await self._capture_picker(
                pilot, screen, lambda: screen._export_dialog_worker("json")
            )
            self._assert_filters_callable(picker.filters)

    async def test_export_png_filters_are_callable(
        self, mock_app_instance, stub_characters
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            picker = await self._capture_picker(
                pilot, screen, lambda: screen._export_dialog_worker("png")
            )
            self._assert_filters_callable(picker.filters)

    @pytest.mark.parametrize("outcome", ["cancel", "error", "selection"])
    async def test_avatar_upload_worker_resets_flag_and_uses_avatar_context(
        self, mock_app_instance, stub_characters, tmp_path, outcome
    ):
        avatar = tmp_path / "avatar.png"
        avatar.write_bytes(b"\x89PNG selected avatar")
        app = PersonasTestApp(mock_app_instance)

        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.pause()
            await start_new(pilot)
            await pilot.pause()
            captured: dict = {}

            async def _fake_push_screen_wait(picker):
                captured["picker"] = picker
                if outcome == "error":
                    raise RuntimeError("dialog failed")
                if outcome == "selection":
                    return avatar
                return None

            pilot.app.push_screen_wait = AsyncMock(side_effect=_fake_push_screen_wait)
            screen._io_dialog_active = True

            await screen._avatar_upload_dialog_worker()
            await pilot.pause()

            assert screen._io_dialog_active is False
            picker = captured["picker"]
            assert picker.context == "character_avatar_upload"
            self._assert_filters_callable(picker.filters)
            editor = screen.query_one(PersonasCharacterEditorWidget)
            if outcome == "selection":
                assert (
                    editor.get_character_data()["image"] == b"\x89PNG selected avatar"
                )
            else:
                assert "image" not in editor.get_character_data()


async def test_roleplay_import_filters_helper_accepts_webp_not_md():
    """Unit-level guard on the module-level filter helper itself (task-431 AC#1).

    Exercises ``_roleplay_import_filters`` directly (no screen mount) so the
    primary "Roleplay files" tester's behavior is pinned independently of
    the dialog-worker integration test in ``TestImportExportFilters``. Marked
    ``async`` (with no ``await``) only to match this module's file-wide
    ``pytestmark = pytest.mark.asyncio`` and avoid its inapplicable-mark
    warning on sync functions.
    """
    from pathlib import Path

    filters = personas_screen_module._roleplay_import_filters()
    filter_by_name = {
        name: filters[filter_id] for name, filter_id in filters.selections
    }
    roleplay_files = filter_by_name["Roleplay files"]

    assert roleplay_files(Path("x.webp")) is True
    assert roleplay_files(Path("x.png")) is True
    assert roleplay_files(Path("x.json")) is True
    assert roleplay_files(Path("README.md")) is False
    assert roleplay_files(Path("x.markdown")) is False


# --- Roleplay UAT: character rows were identified only by a date ---
# Live repro (origin/dev @ f384a2807): every character row carried a
# YYYY-MM-DD last-modified line and nothing else. Both characters in the
# library showed the SAME date, so the only secondary information on the row
# discriminated nothing. In a roleplay library that grows to dozens of
# characters, a one-line description is what makes a row recognizable.


async def test_character_row_meta_prefers_a_description_snippet_over_the_date() -> None:
    """A character row should say who the character is, not when it was touched.

    B2a: line 2 is the v1 scent, ``<age> · <first tag> · <snippet>`` (spec 1.5.2).
    """
    rows = personas_screen_module.PersonasScreen._build_library_rows(
        [
            {
                "id": 2,
                "name": "Seraphina",
                "last_modified": "2026-07-26T10:00:00",
                "description": (
                    "Seraphina is the last archivist of a drowned library. "
                    "She is guarded, dryly funny, and speaks in careful, "
                    "deliberate sentences."
                ),
            }
        ],
        "character",
        now=datetime(2026, 7, 29, 10, 0, tzinfo=UTC),
    )

    assert len(rows) == 1
    assert rows[0].meta.startswith("3d · Seraphina is the last archivist")


async def test_character_row_meta_falls_back_to_the_date_without_a_description() -> (
    None
):
    """Characters with no description keep an age as their line 2 (RP-070: not raw UTC)."""
    rows = personas_screen_module.PersonasScreen._build_library_rows(
        [{"id": 3, "name": "Blank", "last_modified": "2026-07-26T10:00:00"}],
        "character",
        now=datetime(2026, 7, 29, 10, 0, tzinfo=UTC),
    )

    assert rows[0].meta == "3d"


async def test_character_row_meta_is_a_single_bounded_line() -> None:
    """A long description must not blow the row height out."""
    rows = personas_screen_module.PersonasScreen._build_library_rows(
        [{"id": 4, "name": "Verbose", "description": "word " * 200}],
        "character",
    )

    assert "\n" not in rows[0].meta
    assert len(rows[0].meta) <= 80


# --- Roleplay UAT: the inspector never showed the character's portrait ---
# Selecting a character surfaced its name, type, validation, conversations and
# actions, but no picture -- for a roleplay user the portrait is a primary
# identifying attribute, and the machinery to render one already existed for
# the editor thumbnail.


async def test_inspector_pane_exposes_an_avatar_thumbnail_holder() -> None:
    """The inspector must have somewhere to render the selected portrait."""
    from textual.containers import Container

    from tldw_chatbook.Widgets.Persona_Widgets.personas_inspector_pane import (
        PersonasInspectorPane,
    )

    class _Host(ConsolidatedCSSApp):
        def compose(self):
            yield PersonasInspectorPane()

    app = _Host()
    async with app.run_test(size=(80, 40)) as pilot:
        await pilot.pause()
        holder = app.query_one("#personas-inspector-avatar-thumb", Container)
        assert holder is not None


async def test_inspector_avatar_thumbnail_mounts_and_clears() -> None:
    """A prepared renderable mounts; None clears it back to empty."""
    from textual.containers import Container
    from textual.widgets import Static as _S

    from tldw_chatbook.Widgets.Persona_Widgets.personas_inspector_pane import (
        PersonasInspectorPane,
    )

    class _Host(ConsolidatedCSSApp):
        def compose(self):
            yield PersonasInspectorPane()

    app = _Host()
    async with app.run_test(size=(80, 40)) as pilot:
        await pilot.pause()
        pane = app.query_one(PersonasInspectorPane)

        pane.set_avatar_thumbnail(_S("portrait"))
        await pilot.pause()
        holder = app.query_one("#personas-inspector-avatar-thumb", Container)
        assert len(holder.children) == 1

        pane.set_avatar_thumbnail(None)
        await pilot.pause()
        assert len(holder.children) == 0


async def test_debounced_validation_does_not_erase_a_blocked_save_message(
    mock_app_instance, stub_characters, monkeypatch
):
    """A gated re-validation must not wipe the footer the save path wrote.

    `_run_validation` is debounced and, on an untouched form, rendered nothing
    by calling `show_validation(())` -- which CLEARS. A blocked save writes
    "name: required" into that same footer, so any later field/validation churn
    made the blocker silently vanish while the save stayed blocked. The
    freshly-opened case is already handled by `load_character`, which clears
    the footer explicitly.
    """
    from textual.widgets import Static

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.pause()
        await start_new(pilot)
        await pilot.pause()
        editor = screen.query_one(PersonasCharacterEditorWidget)
        editor.show_validation(("name: required",))
        await pilot.pause()

        # An untouched form re-validating (the debounced path) must leave it be.
        editor._user_touched = False
        editor._run_validation()
        await pilot.pause()

        footer = screen.query_one("#personas-char-editor-validation", Static)
        assert "name: required" in str(footer.renderable)


# --- Character Voice & Speech assignment controls (TASK-617.5) ---


def _character_tts_profile(index: int) -> TTSGenerationProfile:
    timestamp = datetime(2026, 7, 31, tzinfo=UTC)
    display_name = f"Roleplay Voice {index}"
    return TTSGenerationProfile(
        profile_id=UUID(int=index),
        display_name=display_name,
        normalized_name=display_name.casefold(),
        provider_id="audio_cpp",
        model_id=f"model-{index}",
        voice_id=f"voice-{index}",
        response_format="wav",
        speed=1.0,
        options={},
        revision=1,
        created_at=timestamp,
        updated_at=timestamp,
    )


def _character_tts_availability(
    page: TTSProfilePageSnapshot,
    *,
    state: str = "available",
    configuration_revision: int = 4,
    catalog_revision: int | None = 8,
    dependency: TTSProfileDependencyProjection | None = None,
) -> TTSProfileAvailabilitySnapshot:
    recovery = {
        "available": "none",
        "unavailable": "edit",
        "unverified": "refresh",
    }[state]
    return TTSProfileAvailabilitySnapshot(
        repository_generation=page.repository_generation,
        configuration_revision=configuration_revision,
        catalog_revision=catalog_revision,
        profiles=tuple(
            TTSProfileAvailability(
                profile_id=profile.profile_id,
                state=state,  # type: ignore[arg-type]
                recovery_action=recovery,  # type: ignore[arg-type]
                dependency=dependency or TTSProfileDependencyProjection(),
            )
            for profile in page.profiles
        ),
    )


class _CharacterTTSProfileService:
    def __init__(
        self,
        *,
        page: TTSProfilePageSnapshot,
        assigned: LoadedCharacterTTSAssignment,
        availability_state: str = "available",
        dependency: TTSProfileDependencyProjection | None = None,
    ) -> None:
        self.page = page
        self.assigned = assigned
        self.availability_state = availability_state
        self.dependency = dependency
        self.assignment_count_value = 1
        self.get_calls: list[CharacterRef] = []
        self.availability_calls: list[TTSProfilePageSnapshot] = []
        self.set_calls: list[
            tuple[CharacterRef, LoadedTTSProfile, CharacterTTSAssignment | None]
        ] = []
        self.detach_calls: list[tuple[CharacterTTSAssignment, int]] = []
        self.update_calls: list[tuple[LoadedTTSProfile, TTSProfileDraft]] = []
        self.set_error: BaseException | None = None
        self.extra_profiles: dict[UUID, LoadedTTSProfile] = {}
        self.get_profile_calls: list[UUID] = []

    async def get_assigned_profile(
        self, character_ref: CharacterRef
    ) -> LoadedCharacterTTSAssignment:
        self.get_calls.append(character_ref)
        return self.assigned

    async def list_profiles(
        self, *, search: str | None = None, offset: int = 0
    ) -> TTSProfilePageSnapshot:
        assert search is None
        assert offset == 0
        return self.page

    async def get_profile(self, profile_id: UUID) -> LoadedTTSProfile:
        self.get_profile_calls.append(profile_id)
        loaded = self.extra_profiles.get(profile_id)
        if loaded is None:
            raise ProfileRepositoryError("missing")
        return loaded

    async def observe_availability(
        self, page: TTSProfilePageSnapshot
    ) -> TTSProfileAvailabilitySnapshot:
        self.availability_calls.append(page)
        return _character_tts_availability(
            page,
            state=self.availability_state,
            dependency=self.dependency,
        )

    async def assignment_count(self, loaded: LoadedTTSProfile) -> int:
        return self.assignment_count_value

    async def set_assignment(
        self,
        character_ref: CharacterRef,
        loaded: LoadedTTSProfile,
        expected_current: CharacterTTSAssignment | None,
    ) -> CharacterTTSAssignment:
        self.set_calls.append((character_ref, loaded, expected_current))
        if self.set_error is not None:
            raise self.set_error
        return CharacterTTSAssignment(
            character_ref=character_ref,
            profile_id=loaded.profile.profile_id,
        )

    async def detach_assignment(
        self,
        assignment: CharacterTTSAssignment,
        repository_generation: int,
    ) -> None:
        self.detach_calls.append((assignment, repository_generation))

    async def update_profile(
        self,
        loaded: LoadedTTSProfile,
        draft: TTSProfileDraft,
    ) -> LoadedTTSProfile:
        self.update_calls.append((loaded, draft))
        return loaded

    def preview_preset(
        self,
        loaded: LoadedTTSProfile,
        availability: TTSProfileAvailability,
    ) -> TTSPlaygroundSelectionPreset:
        profile = loaded.profile
        return TTSPlaygroundSelectionPreset(
            provider_id=profile.provider_id,
            model_id=profile.model_id,
            voice_id=profile.voice_id,
            response_format=profile.response_format,
            speed=profile.speed,
            options=profile.options,
            availability=availability.state,
        )


class _CharacterTTSWidgetHost(ConsolidatedCSSApp):
    def __init__(self) -> None:
        super().__init__()
        self.actions: list[CharacterTTSActionRequested] = []

    def compose(self):
        yield PersonasCharacterTTSWidget(context="card")

    def on_character_ttsaction_requested(
        self, message: CharacterTTSActionRequested
    ) -> None:
        self.actions.append(message)


async def test_character_tts_widget_renders_disabled_global_and_broken_assignment() -> (
    None
):
    profile = _character_tts_profile(1)
    available = CharacterTTSProfileOption(
        profile_id=profile.profile_id,
        display_name=profile.display_name,
        availability="available",
    )
    unavailable = CharacterTTSProfileOption(
        profile_id=profile.profile_id,
        display_name=profile.display_name,
        availability="unavailable",
    )
    app = _CharacterTTSWidgetHost()
    async with app.run_test() as pilot:
        widget = app.query_one(PersonasCharacterTTSWidget)
        selector = widget.query_one(Select)

        widget.apply_state(CharacterTTSPresentationState.disabled())
        await pilot.pause()
        assert selector.disabled is True
        assert "Save/reopen before assigning" in str(
            widget.query_one(".personas-character-tts-status", Static).renderable
        )

        widget.apply_state(
            CharacterTTSPresentationState(
                profiles=(available,),
                selected_profile_id=None,
                status="Using the global speech default.",
                controls_enabled=True,
            )
        )
        await pilot.pause()
        assert selector.value == "__global__"
        assert selector.disabled is False

        widget.apply_state(
            CharacterTTSPresentationState(
                profiles=(unavailable,),
                selected_profile_id=profile.profile_id,
                status="Unavailable · repair the profile or remove this assignment.",
                controls_enabled=True,
                assignment_count=3,
            )
        )
        await pilot.pause()
        assert selector.value == str(profile.profile_id)
        assert profile.display_name in str(
            selector.query_one("#label", Static).renderable
        )
        assert "Unavailable" in str(
            widget.query_one(".personas-character-tts-status", Static).renderable
        )
        assert (
            widget.query_one(".personas-character-tts-remove", Button).disabled is False
        )
        assert (
            str(widget.query_one(".personas-character-tts-edit", Button).label)
            == "Repair"
        )


async def test_character_tts_widget_emits_id_only_intents_for_available_profiles() -> (
    None
):
    available = _character_tts_profile(1)
    unavailable = _character_tts_profile(2)
    app = _CharacterTTSWidgetHost()
    async with app.run_test() as pilot:
        widget = app.query_one(PersonasCharacterTTSWidget)
        widget.apply_state(
            CharacterTTSPresentationState(
                profiles=(
                    CharacterTTSProfileOption(
                        available.profile_id,
                        available.display_name,
                        "available",
                    ),
                    CharacterTTSProfileOption(
                        unavailable.profile_id,
                        unavailable.display_name,
                        "unavailable",
                    ),
                ),
                selected_profile_id=None,
                status="Using the global speech default.",
                controls_enabled=True,
            )
        )
        await pilot.pause()
        selector = widget.query_one(Select)

        selector.value = str(unavailable.profile_id)
        await pilot.pause()
        assert app.actions == []
        assert selector.value == "__global__"

        selector.value = str(available.profile_id)
        await pilot.pause()
        assert len(app.actions) == 1
        assert app.actions[0].action == "assign"
        assert app.actions[0].profile_id == available.profile_id
        assert vars(app.actions[0]).keys() >= {"action", "profile_id"}
        assert "authority" not in vars(app.actions[0])


async def test_character_tts_widget_refuses_dependency_blocked_inactive_profile() -> (
    None
):
    profile = _character_tts_profile(1)
    blocked = CharacterTTSProfileOption(
        profile.profile_id,
        profile.display_name,
        "available",
        dependency=TTSProfileDependencyProjection(
            reason="recipe_missing",
            display="Needs compatible model",
            action="open_audio_cpp_settings",
        ),
    )
    app = _CharacterTTSWidgetHost()
    async with app.run_test(size=(80, 24)) as pilot:
        widget = app.query_one(PersonasCharacterTTSWidget)
        widget.apply_state(
            CharacterTTSPresentationState(
                profiles=(blocked,),
                selected_profile_id=None,
                status="Using the global speech default.",
                controls_enabled=True,
            )
        )
        await pilot.pause()
        selector = widget.query_one(Select)

        assert "Needs compatible model" in next(
            str(label)
            for label, value in selector._options
            if value == str(profile.profile_id)
        )
        selector.value = str(profile.profile_id)
        await pilot.pause()

        assert app.actions == []
        assert selector.value == "__global__"


async def test_character_tts_widget_renders_and_dispatches_shared_recovery_truth() -> (
    None
):
    profile = _character_tts_profile(1)
    dependency = TTSProfileDependencyProjection(
        reason="recipe_mismatch",
        display="Needs compatible model",
        action="open_audio_cpp_settings",
        advisory="recipe_provenance_unavailable",
        advisory_display="Recipe provenance unavailable",
        advisory_action="generate_new_profile",
    )
    option = CharacterTTSProfileOption(
        profile.profile_id,
        profile.display_name,
        "available",
        dependency=dependency,
    )
    app = _CharacterTTSWidgetHost()

    async with app.run_test(size=(40, 24)) as pilot:
        widget = app.query_one(PersonasCharacterTTSWidget)
        widget.apply_state(
            CharacterTTSPresentationState(
                profiles=(option,),
                selected_profile_id=profile.profile_id,
                status="Needs compatible model. Recipe provenance unavailable.",
                controls_enabled=True,
            )
        )
        await pilot.pause()
        actions = dependency_recovery_actions(dependency)
        blocker = widget.query_one(".personas-character-tts-dependency-primary", Button)
        advisory = widget.query_one(
            ".personas-character-tts-dependency-advisory", Button
        )
        assert (str(blocker.label), blocker.tooltip) == (
            actions[0].label,
            actions[0].tooltip,
        )
        assert (str(advisory.label), advisory.tooltip) == (
            actions[1].label,
            actions[1].tooltip,
        )
        action_area = widget.query_one(".personas-character-tts-actions")
        assert widget.region.width == 40
        for button in (blocker, advisory):
            assert button.region.width == action_area.region.width
            assert action_area.region.contains_region(button.region), str(button.label)

        selector = widget.query_one(Select)
        selector.focus()
        focused_recovery: list[str] = []
        for _ in range(5):
            await pilot.press("tab")
            focused = app.focused
            if focused in (blocker, advisory):
                assert isinstance(focused, Button)
                focused_recovery.append(str(focused.label))
                await pilot.press("enter")

        await pilot.pause()

        assert focused_recovery == [actions[0].label, actions[1].label]
        assert [(message.action, message.profile_id) for message in app.actions] == [
            ("open_audio_cpp_settings", profile.profile_id),
            ("generate_new_profile", profile.profile_id),
        ]


async def test_character_tts_suggestion_is_guidance_not_assignment() -> None:
    profile = _character_tts_profile(1)
    option = CharacterTTSProfileOption(
        profile.profile_id,
        profile.display_name,
        "available",
    )
    app = _CharacterTTSWidgetHost()
    async with app.run_test() as pilot:
        widget = app.query_one(PersonasCharacterTTSWidget)
        widget.apply_state(
            CharacterTTSPresentationState(
                profiles=(option,),
                selected_profile_id=None,
                suggested_profile_id=profile.profile_id,
                status="Using the global speech default.",
                controls_enabled=True,
            )
        )
        await pilot.pause()
        selector = widget.query_one(Select)

        assert selector.value == "__global__"
        assert app.actions == []
        assert "Suggested" in next(
            str(label)
            for label, value in selector._options
            if value == str(profile.profile_id)
        )

        selector.value = str(profile.profile_id)
        await pilot.pause()

        assert [(message.action, message.profile_id) for message in app.actions] == [
            ("assign", profile.profile_id)
        ]


async def test_character_tts_widget_accepts_unverified_profile_assignment_without_laundering_it() -> (
    None
):
    """A legacy-provider profile is always classified 'unverified' this slice
    (task-2450 amendment). Refusing to assign it made no legacy profile ever
    assignable through this UI (task-2453) -- it must be assignable, but the
    option row and the post-assignment Edit/Repair label must keep saying so
    honestly rather than presenting it as a confirmed-working 'available'
    profile."""

    unverified = _character_tts_profile(1)
    unavailable = _character_tts_profile(2)
    app = _CharacterTTSWidgetHost()
    async with app.run_test() as pilot:
        widget = app.query_one(PersonasCharacterTTSWidget)
        widget.apply_state(
            CharacterTTSPresentationState(
                profiles=(
                    CharacterTTSProfileOption(
                        unverified.profile_id,
                        unverified.display_name,
                        "unverified",
                        recovery_action="none",
                    ),
                    CharacterTTSProfileOption(
                        unavailable.profile_id,
                        unavailable.display_name,
                        "unavailable",
                    ),
                ),
                selected_profile_id=None,
                status="Using the global speech default.",
                controls_enabled=True,
            )
        )
        await pilot.pause()
        selector = widget.query_one(Select)

        # This profile's provider has no catalog to preflight
        # (recovery_action == "none"), so the option row must say so
        # honestly -- selecting it must never present it as a
        # confirmed-working "available" profile.
        option_labels = [str(prompt) for prompt, _value in selector._options]
        unverified_label = next(
            label for label in option_labels if unverified.display_name in label
        )
        assert "no catalog check" in unverified_label
        assert "available" not in unverified_label

        # Still refused: genuinely unavailable stays refused, unchanged.
        selector.value = str(unavailable.profile_id)
        await pilot.pause()
        assert app.actions == []
        assert selector.value == "__global__"

        # Newly accepted: unverified must be assignable.
        selector.value = str(unverified.profile_id)
        await pilot.pause()
        assert len(app.actions) == 1
        assert app.actions[0].action == "assign"
        assert app.actions[0].profile_id == unverified.profile_id
        assert selector.value == str(unverified.profile_id)

        # The assignment must render honestly, not as a verified/available
        # one: the Edit button stays "Edit" (not "Repair" -- that copy is
        # reserved for a genuinely unavailable profile), and the status text
        # passed in by the caller (asserted separately in
        # personas_screen.py's own tests) is rendered verbatim.
        widget.apply_state(
            CharacterTTSPresentationState(
                profiles=(
                    CharacterTTSProfileOption(
                        unverified.profile_id,
                        unverified.display_name,
                        "unverified",
                        recovery_action="none",
                    ),
                ),
                selected_profile_id=unverified.profile_id,
                status=(
                    f"{unverified.display_name} · No catalog check · Used by 1 "
                    "character. The exact selection is used as-is; the "
                    "assignment is preserved."
                ),
                controls_enabled=True,
                assignment_count=1,
            )
        )
        await pilot.pause()
        assert (
            str(widget.query_one(".personas-character-tts-edit", Button).label)
            == "Edit"
        )
        status_text = str(
            widget.query_one(".personas-character-tts-status", Static).renderable
        )
        assert "No catalog check" in status_text
        assert "unverified" not in status_text.casefold()


def _configure_character_tts_app(
    mock_app_instance: Any,
    service: _CharacterTTSProfileService,
) -> None:
    mock_app_instance.runtime_backend = "local"
    mock_app_instance.chachanotes_db = SimpleNamespace(
        get_local_authority_id=lambda: "local-test-authority",
        get_character_card_by_id=lambda _character_id: {
            **CHARACTERS[0],
            "extensions": {},
        },
    )
    mock_app_instance._ensure_tts_profile_service = AsyncMock(return_value=service)


async def test_character_tts_population_requires_one_generation_and_observes_off_page_assignment(
    mock_app_instance,
    stub_characters,
    monkeypatch,
) -> None:
    # F-031: an empty library keeps first-paint auto-select from consuming
    # this state machine's exact-call seams before the explicit select below.
    monkeypatch.setattr(character_handler_module, "fetch_all_characters", lambda _db: [])
    first_page_profile = _character_tts_profile(1)
    assigned_profile = _character_tts_profile(51)
    character_ref = CharacterRef(
        source="local",
        authority_id="local-test-authority",
        character_id="1",
    )
    assignment = CharacterTTSAssignment(
        character_ref=character_ref,
        profile_id=assigned_profile.profile_id,
    )
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(first_page_profile,),
            total=51,
        ),
        assigned=LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=AssignedTTSProfileSnapshot(
                assignment=assignment,
                profile=assigned_profile,
            ),
        ),
        availability_state="unavailable",
    )
    service.assignment_count_value = 4
    _configure_character_tts_app(mock_app_instance, service)

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()

        assert [len(call.profiles) for call in service.availability_calls] == [1, 1]
        assert service.availability_calls[1].profiles == (assigned_profile,)
        assert screen._character_tts_snapshot is not None
        assert screen._character_tts_snapshot.repository_generation == 7
        card_control = screen.query_one("#personas-character-card-tts")
        assert not list(screen.query("#personas-character-editor-tts"))
        await screen._ensure_center_view("character-editor")
        editor_control = screen.query_one("#personas-character-editor-tts")
        assert card_control.presentation_state.selected_profile_id == (
            assigned_profile.profile_id
        )
        assert card_control.presentation_state is editor_control.presentation_state
        assert card_control.display is True
        assert editor_control.display is True
        assert screen.query_one("#ccp-character-card-view").display is True
        assert screen.query_one("#ccp-character-editor-view").display is False
        assert card_control.presentation_state.assignment_count == 4
        assert "Unavailable" in card_control.presentation_state.status
        actions = card_control.query_one(".personas-character-tts-actions")
        for button in actions.query(Button):
            if button.display:
                assert actions.region.contains_region(button.region), str(button.label)


async def test_roleplay_profile_suggestion_requires_character_choice_and_exact_fresh_revision(
    mock_app_instance,
    stub_characters,
) -> None:
    profile = replace(_character_tts_profile(1), revision=2)
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(profile,),
            total=1,
        ),
        assigned=LoadedCharacterTTSAssignment(7, None),
    )
    _configure_character_tts_app(mock_app_instance, service)
    suggestion = personas_screen_module.CharacterTTSProfileSuggestion(
        profile_id=profile.profile_id,
        repository_generation=7,
        profile_revision=2,
    )
    app = PersonasTestApp(mock_app_instance)
    screen = PersonasScreen(mock_app_instance)
    screen.apply_navigation_context(
        {"view": "characters", "voice_profile_suggestion": suggestion}
    )

    async with app.run_test() as pilot:
        await app.push_screen(screen)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        assert screen.state.selected_entity_id is None
        assert service.set_calls == []

        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        state = screen._character_tts_presentation
        assert state.selected_profile_id is None
        assert state.suggested_profile_id == profile.profile_id
        assert service.set_calls == []
        selector = screen.query_one(
            "#personas-character-card-tts .personas-character-tts-profile",
            Select,
        )
        assert selector.value == "__global__"
        assert app.focused is selector
        actions = screen.query_one(
            "#personas-character-card-tts .personas-character-tts-actions"
        )
        for button in actions.query(Button):
            if button.display:
                assert actions.region.contains_region(button.region), str(button.label)

        selector.value = str(profile.profile_id)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()

        assert service.set_calls == [
            (
                screen._character_tts_snapshot.character_ref,
                LoadedTTSProfile(7, profile),
                None,
            )
        ]
        assert screen._character_tts_profile_suggestion is None


@pytest.mark.parametrize("move", ["key", "typing"])
async def test_the_tts_selector_never_steals_focus_after_a_key(
    mock_app_instance, stub_characters, monkeypatch, move
) -> None:
    """Frame slice B3 (R3): the Voice Profile hand-off focuses the card's
    profile selector after a refresh, but stands down when a key or click
    came after it was scheduled, or while the user is typing in a field
    outside the editors (``_focus_steal_blocked``). On dev it focused the
    selector regardless; B3 fixes it."""
    profile = replace(_character_tts_profile(1), revision=2)
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(profile,),
            total=1,
        ),
        assigned=LoadedCharacterTTSAssignment(7, None),
    )
    _configure_character_tts_app(mock_app_instance, service)
    suggestion = personas_screen_module.CharacterTTSProfileSuggestion(
        profile_id=profile.profile_id,
        repository_generation=7,
        profile_revision=2,
    )
    app = PersonasTestApp(mock_app_instance)
    screen = PersonasScreen(mock_app_instance)
    screen.apply_navigation_context(
        {"view": "characters", "voice_profile_suggestion": suggestion}
    )

    async with app.run_test() as pilot:
        await app.push_screen(screen)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        held = []
        original = screen.call_after_refresh

        def hold(callback, *args, **kwargs):
            name = getattr(callback, "__name__", "")
            if name == "_focus_character_tts_profile_selector":
                held.append((callback, args, kwargs))
                return True
            return original(callback, *args, **kwargs)

        monkeypatch.setattr(screen, "call_after_refresh", hold)
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert len(held) == 1
        if move == "key":
            screen.query_one("#personas-library-rows").focus()
            await pilot.pause()
            await pilot.press("down")
        else:
            screen.query_one("#personas-library-search").focus()
        await pilot.pause()
        chosen = app.focused
        callback, args, kwargs = held[0]
        callback(*args, **kwargs)
        await pilot.pause()
        assert app.focused is chosen
        selector = screen.query_one(
            "#personas-character-card-tts .personas-character-tts-profile",
            Select,
        )
        assert app.focused is not selector


async def test_roleplay_profile_suggestion_clears_when_generation_or_revision_is_stale(
    mock_app_instance,
    stub_characters,
) -> None:
    profile = replace(_character_tts_profile(1), revision=3)
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(7, (profile,), 1),
        assigned=LoadedCharacterTTSAssignment(7, None),
    )
    _configure_character_tts_app(mock_app_instance, service)
    suggestion = personas_screen_module.CharacterTTSProfileSuggestion(
        profile_id=profile.profile_id,
        repository_generation=7,
        profile_revision=2,
    )
    app = PersonasTestApp(mock_app_instance)
    screen = PersonasScreen(mock_app_instance)
    screen.apply_navigation_context(
        {"view": "characters", "voice_profile_suggestion": suggestion}
    )

    async with app.run_test() as pilot:
        await app.push_screen(screen)
        await pilot.app.workers.wait_for_complete()
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()

        assert screen._character_tts_profile_suggestion is None
        assert screen._character_tts_presentation.suggested_profile_id is None
        assert service.set_calls == []


async def test_roleplay_profile_suggestion_resolves_exact_profile_beyond_first_page(
    mock_app_instance,
    stub_characters,
) -> None:
    first_page = _character_tts_profile(1)
    suggested_profile = replace(_character_tts_profile(51), revision=2)
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(7, (first_page,), 51),
        assigned=LoadedCharacterTTSAssignment(7, None),
    )
    service.extra_profiles[suggested_profile.profile_id] = LoadedTTSProfile(
        7,
        suggested_profile,
    )
    _configure_character_tts_app(mock_app_instance, service)
    suggestion = personas_screen_module.CharacterTTSProfileSuggestion(
        profile_id=suggested_profile.profile_id,
        repository_generation=7,
        profile_revision=2,
    )
    app = PersonasTestApp(mock_app_instance)
    screen = PersonasScreen(mock_app_instance)
    screen.apply_navigation_context(
        {"view": "characters", "voice_profile_suggestion": suggestion}
    )

    async with app.run_test() as pilot:
        await app.push_screen(screen)
        await pilot.app.workers.wait_for_complete()
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()

        assert service.get_profile_calls == [suggested_profile.profile_id]
        assert (
            screen._character_tts_presentation.suggested_profile_id
            == suggested_profile.profile_id
        )
        assert screen._character_tts_presentation.selected_profile_id is None
        assert service.set_calls == []


@pytest.mark.parametrize("held_at", ["show_loading", "preview_reset"])
async def test_a_mode_switch_resuming_after_personas_is_left_paints_nothing(
    mock_app_instance, stub_characters, monkeypatch, held_at
) -> None:
    """TASK-47109: the voice-profile handoff switches to Characters in a
    worker. Resumed from either DOM await after the user left Personas (the
    screen being removed: children dropped, not yet unmounted), it looked up
    the dropped preview and Inspector, and the worker logged ``NoMatches``."""
    from textual.worker import WorkerState

    from Tests.UI.removal_window import hold_exit, until
    from tldw_chatbook.Widgets.Persona_Widgets.personas_library_pane import (
        PersonasLibraryPane,
    )

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test(size=(160, 50)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await screen._switch_mode("lore")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert screen.state.active_mode == "lore"
        parked, gate, hold = asyncio.Event(), asyncio.Event(), asyncio.Event()
        if held_at == "show_loading":
            owner, name = screen.query_one(PersonasLibraryPane), "show_loading"
        else:
            owner, name = screen.preview, "reset"
        native = getattr(owner, name)

        async def held(*args, **kwargs):
            await native(*args, **kwargs)
            parked.set()
            await gate.wait()

        monkeypatch.setattr(owner, name, held)
        painted: list[object] = []
        show_center = screen._show_center

        def record(visible_id):
            if screen._pruning:
                painted.append(visible_id)
            show_center(visible_id)

        monkeypatch.setattr(screen, "_show_center", record)
        screen.apply_navigation_context(
            {
                "view": "characters",
                "voice_profile_suggestion": (
                    personas_screen_module.CharacterTTSProfileSuggestion(
                        profile_id=UUID(int=1),
                        repository_generation=7,
                        profile_revision=2,
                    )
                ),
            }
        )
        try:
            await until(parked.is_set, "the switch never reached its await")
            (worker,) = [
                w for w in app.workers if w.group == "personas_voice_profile_handoff"
            ]
            hold_exit(screen.query_one(AppFooterStatus), hold)
            app.pop_screen()
            await until(
                lambda: not screen.query(PersonasPreviewPane), "the preview never left"
            )
            gate.set()
            await until(lambda: worker.is_finished, "the switch never finished")
        finally:
            gate.set()
            hold.set()
        await until(lambda: not screen.is_attached, "Personas never unmounted")
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert painted == []
        assert app.is_running


async def test_leaving_during_the_discard_drains_starts_no_kind_switch(
    mock_app_instance, stub_characters, monkeypatch
) -> None:
    """TASK-47109 review: a kind switch over a typed draft, Discard, then the
    user leaves Personas while the guard drains the draft's visual-identity
    work. The switch then ran against the removed screen: its lookups before
    its first await raised ``NoMatches`` under the guard's worker (default
    ``exit_on_error``) and ended the app."""
    from textual.worker import WorkerState

    from Tests.UI.removal_window import hold_exit, until
    from tldw_chatbook.Widgets.confirmation_dialog import UnsavedChangesDialog

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test(size=(160, 50)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await start_new(pilot, "character:blank")
        await pilot.press("N", "e", "w")
        await until(lambda: screen.state.has_unsaved_changes, "the typed draft")
        parked, gate, hold = asyncio.Event(), asyncio.Event(), asyncio.Event()
        drain = screen._drain_visual_identity_authoring

        async def held_drain():
            await drain()
            parked.set()
            await gate.wait()

        monkeypatch.setattr(screen, "_drain_visual_identity_authoring", held_drain)
        await screen._switch_mode("lore")
        await until(
            lambda: isinstance(app.screen, UnsavedChangesDialog)
            and bool(app.screen.query("#confirm-button")),
            "the unsaved-changes guard",
        )
        app.screen.query_one("#confirm-button", Button).press()  # Discard.
        try:
            await until(parked.is_set, "the guard never reached its drain")
            (worker,) = [w for w in app.workers if w.group == "personas-guard"]
            hold_exit(screen.query_one(AppFooterStatus), hold)
            app.pop_screen()
            await until(
                lambda: not screen.query(PersonasInspectorPane),
                "the inspector never left",
            )
            gate.set()
            await until(lambda: worker.is_finished, "the guard never finished")
        finally:
            gate.set()
            hold.set()
        await until(lambda: not screen.is_attached, "Personas never unmounted")
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert screen.state.active_mode == "characters"  # The switch never began.
        assert app.is_running


@pytest.mark.parametrize(
    ("mode", "choice", "begin", "held"),
    [
        pytest.param(
            "characters",
            "character:blank",
            "_begin_create_character",
            "_render_all_character_editor_thumbnails",
            id="character",
        ),
        pytest.param(
            "personas",
            "persona:blank",
            "_begin_create_profile",
            "_discard_persona_visual_authoring_async",
            id="persona",
        ),
        pytest.param(
            "personas",
            "character:blank",
            "_begin_create_character",
            "#personas-character-editor-slot",
            id="character_editor_first_mount",
        ),
    ],
)
async def test_leaving_while_a_blank_starts_after_discard_keeps_the_app(
    mock_app_instance, stub_characters, stub_scope_service, monkeypatch, mode, choice, begin, held
) -> None:
    """TASK-47123: a typed draft, New > Blank, Discard, then the user leaves
    Personas while the blank create awaits one of its own steps (the
    character's editor thumbnails, the persona's visual-draft cleanup, or,
    from another kind, the character editor's first mount). It resumed with
    the screen half removed (children dropped, not yet unmounted) and filled
    the editor (``is_mounted`` never resets) and the dropped Inspector:
    ``NoMatches`` under the guard's worker (default ``exit_on_error``) ended
    the app."""
    from textual.worker import WorkerState

    from Tests.UI.removal_window import hold_exit, until
    from tldw_chatbook.Widgets.confirmation_dialog import UnsavedChangesDialog

    app = PersonasTestApp(mock_app_instance)
    notifications: list[str] = []
    app.notify = lambda message, *_args, **_kwargs: notifications.append(str(message))
    async with app.run_test(size=(160, 50)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        if screen.state.active_mode != mode:
            await screen._switch_mode(mode)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
        await start_new(pilot, f"{mode[:-1]}:blank")
        await pilot.press("N", "e", "w")
        await until(lambda: screen.state.has_unsaved_changes, "the typed draft")
        began, parked = asyncio.Event(), asyncio.Event()
        gate, hold = asyncio.Event(), asyncio.Event()
        if held.startswith("#"):  # A slot's mount, not a screen step.
            owner, held = screen.query_one(held), "mount"
            assert not owner.children  # The editor was never mounted here.
        else:
            owner = screen
        native_begin, native_step = getattr(screen, begin), getattr(owner, held)

        async def traced_begin(*args, **kwargs):
            began.set()
            await native_begin(*args, **kwargs)

        async def held_step(*args, **kwargs):
            await native_step(*args, **kwargs)
            if began.is_set() and not parked.is_set():  # The create's own step.
                parked.set()
                await gate.wait()

        monkeypatch.setattr(screen, begin, traced_begin)
        monkeypatch.setattr(owner, held, held_step)
        await start_new(pilot, choice)
        await until(
            lambda: isinstance(app.screen, UnsavedChangesDialog)
            and bool(app.screen.query("#confirm-button")),
            "the unsaved-changes guard",
        )
        app.screen.query_one("#confirm-button", Button).press()  # Discard.
        try:
            await until(parked.is_set, "the create never reached its own await")
            (worker,) = [w for w in app.workers if w.group == "personas-guard"]
            hold_exit(screen.query_one(AppFooterStatus), hold)
            app.pop_screen()
            await until(
                lambda: not screen.query(PersonasInspectorPane),
                "the inspector never left",
            )
            notifications.clear()
            gate.set()
            await until(lambda: worker.is_finished, "the create never finished")
        finally:
            gate.set()
            hold.set()
        await until(lambda: not screen.is_attached, "Personas never unmounted")
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert notifications == []
        assert app.is_running


async def test_leaving_during_a_clean_new_drain_starts_nothing(
    mock_app_instance, stub_characters, monkeypatch
) -> None:
    """TASK-47123: New > Character Blank over a clean draft joins any Actor
    Pack operation first (``_run_guarded``'s clean path), and the user leaves
    Personas during that join. The create then ran against the half-removed
    screen, and the New chooser's worker showed a stray toast for a create
    the user had walked away from."""
    from textual.worker import WorkerState

    from Tests.UI.removal_window import hold_exit, until

    app = PersonasTestApp(mock_app_instance)
    notifications: list[str] = []
    app.notify = lambda message, *_args, **_kwargs: notifications.append(str(message))
    async with app.run_test(size=(160, 50)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        parked, gate, hold = asyncio.Event(), asyncio.Event(), asyncio.Event()
        drain = screen._drain_actor_pack_creation

        async def held_drain():
            await drain()
            if not parked.is_set():  # The New's join; Unmount's own passes.
                parked.set()
                await gate.wait()

        monkeypatch.setattr(screen, "_drain_actor_pack_creation", held_drain)
        await start_new(pilot, "character:blank", until=parked.is_set)
        try:
            (worker,) = [
                w for w in app.workers if "_new_chooser_worker" in w.description
            ]
            hold_exit(screen.query_one(AppFooterStatus), hold)
            app.pop_screen()
            await until(
                lambda: not screen.query(PersonasInspectorPane),
                "the inspector never left",
            )
            notifications.clear()
            gate.set()
            await until(lambda: worker.is_finished, "the New never finished")
        finally:
            gate.set()
            hold.set()
        await until(lambda: not screen.is_attached, "Personas never unmounted")
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert notifications == []
        assert screen._edit_mode != "create"  # Nothing began.
        assert app.is_running


async def _duplicate_over_an_edit(pilot, screen) -> None:
    """Edit Detective Sam, type, click the Inspector's Duplicate, then Discard.

    The click pins that Duplicate stays reachable over unsaved edits (it is
    painted and enabled, and the unsaved guard asks first).
    """
    from Tests.UI.removal_window import until
    from tldw_chatbook.Widgets.confirmation_dialog import UnsavedChangesDialog

    app = pilot.app
    await select_roleplay_item(pilot, screen, "character:1")
    await app.workers.wait_for_complete()
    screen.query_one("#personas-card-edit-character", Button).press()
    await until(lambda: screen._edit_mode == "edit", "the edit never opened")
    screen.query_one("#personas-char-editor-name", Input).focus()
    await pilot.press("end", "!")
    await until(lambda: screen.state.has_unsaved_changes, "the typed draft")
    await pilot.click("#personas-duplicate")
    await until(
        lambda: isinstance(app.screen, UnsavedChangesDialog)
        and bool(app.screen.query("#confirm-button")),
        "the unsaved-changes guard",
    )
    app.screen.query_one("#confirm-button", Button).press()  # Discard.


async def test_leaving_while_a_duplicate_is_created_after_discard_keeps_the_copy(
    mock_app_instance, stub_characters, monkeypatch
) -> None:
    """TASK-47508: an edited character, Duplicate, Discard, then the user
    leaves Personas while the copy is created. The copy landed with the screen
    half removed (children dropped, not yet unmounted), and the list refresh's
    loading overlay looked up its dropped ``.loading-text``: ``NoMatches``
    under the guard's worker (default ``exit_on_error``), and the app ended."""
    from textual.worker import WorkerState

    from Tests.UI.removal_window import hold_exit, until

    created: list[str] = []
    started, release, hold = threading.Event(), threading.Event(), asyncio.Event()

    def held_create(_db, data):
        started.set()
        release.wait(timeout=10)
        created.append(str(data["name"]))
        return 99

    monkeypatch.setattr(character_handler_module, "create_character", held_create)
    app = PersonasTestApp(mock_app_instance)
    notifications: list[str] = []
    app.notify = lambda message, *_args, **_kwargs: notifications.append(str(message))
    async with app.run_test(size=(200, 60)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await _duplicate_over_an_edit(pilot, screen)
        try:
            await until(started.is_set, "the copy's create never began")
            (worker,) = [w for w in app.workers if w.group == "personas-guard"]
            hold_exit(screen.query_one(AppFooterStatus), hold)
            app.pop_screen()
            await until(
                lambda: not screen.query(".loading-text")
                and not screen.query(PersonasPreviewPane),
                "the loading text and the preview never left",
            )
            notifications.clear()
            release.set()
            await until(lambda: worker.is_finished, "the duplicate never finished")
        finally:
            release.set()
            hold.set()
        await until(lambda: not screen.is_attached, "Personas never unmounted")
        assert created == ["Detective Sam (copy)"]
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert notifications == []
        assert app.is_running


@pytest.mark.parametrize("late_error", [False, True], ids=["copies", "late_error"])
async def test_a_duplicate_left_during_its_source_read_still_makes_the_copy(
    mock_app_instance, stub_characters, monkeypatch, late_error
) -> None:
    """TASK-47508 review r1: an edited character, Duplicate, Discard, then the
    user leaves Personas while the source card is read, and the removal ends
    first. Unmount cancelled the guard's worker inside that read, so the
    create never started: no copy, although the Duplicate was confirmed.

    Review r2 (``late_error``): the copy lands, then its list refresh fails
    with Personas gone. The error replaced Unmount's cancellation, so the
    guard's worker ended in ERROR and its default ``exit_on_error`` ended the
    app; it now ends CANCELLED and says so once."""
    from textual.worker import WorkerState

    from Tests.UI.removal_window import until

    created: list[str] = []
    armed, started, release = threading.Event(), threading.Event(), threading.Event()
    read = character_handler_module.fetch_character_by_id

    def held_read(db, character_id):
        if armed.is_set():  # The Duplicate's own read, not the editor's.
            started.set()
            release.wait(timeout=10)
        return read(db, character_id)

    def create(_db, data):
        created.append(str(data["name"]))
        return 99

    monkeypatch.setattr(character_handler_module, "fetch_character_by_id", held_read)
    monkeypatch.setattr(character_handler_module, "create_character", create)
    app = PersonasTestApp(mock_app_instance)
    notifications: list[str] = []
    app.notify = lambda message, *_args, **_kwargs: notifications.append(str(message))
    async with app.run_test(size=(200, 60)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        duplicate = screen._duplicate_selected_character
        refresh = screen.character_handler.refresh_character_list

        async def traced_duplicate():
            armed.set()
            await duplicate()

        async def failing_refresh():
            if late_error and screen._pruning:  # The copy's, after the leave.
                raise RuntimeError("character list unavailable")
            await refresh()

        monkeypatch.setattr(screen, "_duplicate_selected_character", traced_duplicate)
        monkeypatch.setattr(
            screen.character_handler, "refresh_character_list", failing_refresh
        )
        await _duplicate_over_an_edit(pilot, screen)
        try:
            await until(started.is_set, "the source read never began")
            (worker,) = [w for w in app.workers if w.group == "personas-guard"]
            app.pop_screen()
            await until(lambda: not screen.is_attached, "Personas never unmounted")
            notifications.clear()
            release.set()
            await until(lambda: worker.is_finished, "the duplicate never finished")
        finally:
            release.set()
        assert created == ["Detective Sam (copy)"]
        # Unmount's cancel, re-raised after the copy.
        assert worker.state is WorkerState.CANCELLED, repr(worker.error)
        assert notifications == (
            ["Duplicate may not have finished: character list unavailable"]
            if late_error
            else []
        )
        assert app.is_running


async def test_a_shielded_body_error_propagates_when_its_caller_was_not_cancelled() -> None:
    """TASK-47508 review r2: only a caller cancelled first turns a body error
    into one report plus its cancellation (the two late-error tests above);
    otherwise the error propagates as it did before, and nothing is reported."""
    from tldw_chatbook.UI.Persona_Modules.character_avatar_helpers import (
        _finish_shielded,
    )

    reports: list[tuple[str, str]] = []

    async def failing() -> None:
        raise RuntimeError("store unavailable")

    with pytest.raises(RuntimeError, match="store unavailable"):
        await _finish_shielded(
            failing(), lambda *report: reports.append(report), "Copy"
        )
    assert reports == []


async def test_the_loading_overlay_shows_updates_and_hides_on_a_staying_screen(
    mock_app_instance, stub_characters, monkeypatch
) -> None:
    """TASK-47508: the overlay's removal check leaves a screen that stays
    alone. A character-list refresh shows its text over another operation's,
    the text goes back to that operation's when the refresh ends, and the
    overlay hides once no operation is left."""
    from Tests.UI.removal_window import until
    from tldw_chatbook.UI.CCP_Modules.ccp_loading_indicators import CCPLoadingWidget

    started, release = threading.Event(), threading.Event()
    read = character_handler_module.fetch_all_characters

    def held_read(db):
        started.set()
        release.wait(timeout=10)
        return read(db)

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test(size=(160, 50)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        overlay = screen.query_one(CCPLoadingWidget)
        label = overlay.query_one(".loading-text", Static)
        assert not overlay.has_class("visible")
        await screen.loading_manager.start_loading("Importing...", "other", notify=False)
        assert overlay.has_class("visible")
        assert str(label.content) == "Importing..."
        monkeypatch.setattr(character_handler_module, "fetch_all_characters", held_read)
        refresh = asyncio.create_task(screen.character_handler.refresh_character_list())
        try:
            await until(started.is_set, "the refresh never read")
            assert str(label.content) == "Refreshing character list..."
            release.set()
            await refresh
        finally:
            release.set()
        assert overlay.has_class("visible")  # "other" still runs.
        assert str(label.content) == "Importing..."
        await screen.loading_manager.stop_loading("other")
        assert not overlay.has_class("visible")
        assert app.is_running


async def test_character_tts_population_rejects_mixed_repository_generations(
    mock_app_instance,
    stub_characters,
) -> None:
    profile = _character_tts_profile(1)
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=8,
            profiles=(profile,),
            total=1,
        ),
        assigned=LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=None,
        ),
    )
    _configure_character_tts_app(mock_app_instance, service)

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()

        assert screen._character_tts_snapshot is None
        assert (
            screen.query_one(
                "#personas-character-card-tts"
            ).presentation_state.controls_enabled
            is False
        )


async def test_character_tts_off_page_assignment_requires_matching_capability_revisions(
    mock_app_instance,
    stub_characters,
    monkeypatch,
) -> None:
    # F-031: empty library - see the population-generation test above.
    monkeypatch.setattr(character_handler_module, "fetch_all_characters", lambda _db: [])
    first_page_profile = _character_tts_profile(1)
    assigned_profile = _character_tts_profile(51)
    character_ref = CharacterRef(
        source="local",
        authority_id="local-test-authority",
        character_id="1",
    )

    class _RevisionChangingService(_CharacterTTSProfileService):
        async def observe_availability(
            self, page: TTSProfilePageSnapshot
        ) -> TTSProfileAvailabilitySnapshot:
            self.availability_calls.append(page)
            return _character_tts_availability(
                page,
                configuration_revision=3 + len(self.availability_calls),
                catalog_revision=8,
            )

    service = _RevisionChangingService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(first_page_profile,),
            total=51,
        ),
        assigned=LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=AssignedTTSProfileSnapshot(
                assignment=CharacterTTSAssignment(
                    character_ref=character_ref,
                    profile_id=assigned_profile.profile_id,
                ),
                profile=assigned_profile,
            ),
        ),
    )
    _configure_character_tts_app(mock_app_instance, service)

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()

        assert len(service.availability_calls) == 4
        assert screen._character_tts_snapshot is None
        assert screen._character_tts_presentation.controls_enabled is False


@pytest.mark.parametrize("final_authority_check", ["changed", "error"])
async def test_character_tts_server_principal_change_rejects_late_population(
    mock_app_instance,
    stub_characters,
    final_authority_check: str,
) -> None:
    profile = _character_tts_profile(1)
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(profile,),
            total=1,
        ),
        assigned=LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=None,
        ),
    )
    started = asyncio.Event()
    release = asyncio.Event()

    class _ServerAuthorityProvider:
        def __init__(self) -> None:
            self.capture = object()
            self.current = True
            self.raise_on_check = False

        def capture_character_authority_context(
            self, *, expected_server_id: str
        ) -> object:
            assert expected_server_id == "server-a"
            return self.capture

        def is_character_authority_context_current(self, capture: object) -> bool:
            if self.raise_on_check:
                raise RuntimeError("sensitive authority detail")
            return capture is self.capture and self.current

        async def resolve_character_authority_id(
            self,
            *,
            expected_server_id: str,
            context_capture: object,
        ) -> str:
            assert expected_server_id == "server-a"
            assert context_capture is self.capture
            started.set()
            await release.wait()
            return "server-user-v1:" + ("a" * 64)

    provider = _ServerAuthorityProvider()
    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    mock_app_instance.server_context_provider = provider
    mock_app_instance._ensure_tts_profile_service = AsyncMock(return_value=service)

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        screen.state.select_entity(
            entity_kind="character",
            entity_id="1",
            entity_name="Detective Sam",
        )
        screen._selected_server_character = (
            "server-a",
            dict(CHARACTERS[0]),
        )
        screen._character_tts_request_generation += 1
        request_generation = screen._character_tts_request_generation
        task = asyncio.create_task(
            screen._character_tts_refresh_worker(
                request_generation,
                "1",
                "server",
            )
        )
        await wait_for_background_signal(
            started, task, what="the character TTS refresh worker"
        )
        if final_authority_check == "error":
            provider.raise_on_check = True
        else:
            provider.current = False
            mock_app_instance.active_server_id = "server-b"
        release.set()
        await task

        assert service.get_calls == []
        assert screen._character_tts_snapshot is None
        assert screen._character_tts_presentation.controls_enabled is False
        assert (
            screen._character_tts_presentation.status == "Save/reopen before assigning."
        )


async def test_character_tts_local_authority_change_rejects_late_population(
    mock_app_instance,
    stub_characters,
    monkeypatch,
) -> None:
    # F-031: empty library - see the population-generation test above.
    monkeypatch.setattr(character_handler_module, "fetch_all_characters", lambda _db: [])
    profile = _character_tts_profile(1)
    original_ref = CharacterRef(
        source="local",
        authority_id="local-authority-before-restore",
        character_id="1",
    )
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(profile,),
            total=1,
        ),
        assigned=LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=AssignedTTSProfileSnapshot(
                assignment=CharacterTTSAssignment(
                    character_ref=original_ref,
                    profile_id=profile.profile_id,
                ),
                profile=profile,
            ),
        ),
    )
    authority_reader = Mock(
        side_effect=(
            "local-authority-before-restore",
            "local-authority-after-restore",
        )
    )
    mock_app_instance.runtime_backend = "local"
    mock_app_instance.chachanotes_db = SimpleNamespace(
        get_local_authority_id=authority_reader,
        get_character_card_by_id=lambda _character_id: {
            **CHARACTERS[0],
            "extensions": {},
        },
    )
    mock_app_instance._ensure_tts_profile_service = AsyncMock(return_value=service)
    app = PersonasTestApp(mock_app_instance)

    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        screen.state.select_entity(
            entity_kind="character",
            entity_id="1",
            entity_name="Detective Sam",
        )
        screen._character_tts_request_generation += 1
        await screen._character_tts_refresh_worker(
            screen._character_tts_request_generation,
            "1",
            "local",
        )

        assert authority_reader.call_count == 2
        assert service.get_calls == [original_ref]
        assert screen._character_tts_snapshot is None
        assert screen._character_tts_presentation.controls_enabled is False


async def test_character_tts_missing_local_authority_disables_without_profile_reads(
    mock_app_instance,
    stub_characters,
) -> None:
    profile = _character_tts_profile(1)
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(profile,),
            total=1,
        ),
        assigned=LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=None,
        ),
    )
    mock_app_instance.runtime_backend = "local"
    mock_app_instance.chachanotes_db = object()
    mock_app_instance._ensure_tts_profile_service = AsyncMock(return_value=service)
    app = PersonasTestApp(mock_app_instance)

    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        screen.state.select_entity(
            entity_kind="character",
            entity_id="1",
            entity_name="Detective Sam",
        )
        screen._character_tts_request_generation += 1
        await screen._character_tts_refresh_worker(
            screen._character_tts_request_generation,
            "1",
            "local",
        )

        assert service.get_calls == []
        assert screen._character_tts_snapshot is None
        assert screen._character_tts_presentation.controls_enabled is False
        assert "Save/reopen before assigning" in (
            screen._character_tts_presentation.status
        )


async def test_character_tts_assign_and_detach_use_exact_observed_tokens(
    mock_app_instance,
    stub_characters,
) -> None:
    profile = _character_tts_profile(1)
    character_ref = CharacterRef(
        source="local",
        authority_id="local-test-authority",
        character_id="1",
    )
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(profile,),
            total=1,
        ),
        assigned=LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=None,
        ),
    )
    _configure_character_tts_app(mock_app_instance, service)

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()

        screen.post_message(CharacterTTSActionRequested("assign", profile.profile_id))
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        assert service.set_calls == [
            (
                character_ref,
                LoadedTTSProfile(
                    repository_generation=7,
                    profile=profile,
                ),
                None,
            )
        ]

        assignment = CharacterTTSAssignment(
            character_ref=character_ref,
            profile_id=profile.profile_id,
        )
        service.assigned = LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=AssignedTTSProfileSnapshot(
                assignment=assignment,
                profile=profile,
            ),
        )
        screen._queue_character_tts_refresh()
        await pilot.app.workers.wait_for_complete()
        screen.post_message(CharacterTTSActionRequested("assign", None))
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        assert service.detach_calls == [(assignment, 7)]


async def test_character_tts_assignment_worker_accepts_unverified_profile(
    mock_app_instance,
    stub_characters,
) -> None:
    """The screen-side assignment worker has its OWN availability gate,
    independent of the widget's (`personas_character_tts_widget.py`). Fixing
    only the widget still silently drops the assignment here -- this pins the
    worker actually calling `set_assignment` for a legacy-provider profile
    classified 'unverified' (task-2450 amendment), not just letting the
    widget's own message through."""

    profile = _character_tts_profile(1)
    character_ref = CharacterRef(
        source="local",
        authority_id="local-test-authority",
        character_id="1",
    )
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(profile,),
            total=1,
        ),
        assigned=LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=None,
        ),
        availability_state="unverified",
    )
    _configure_character_tts_app(mock_app_instance, service)

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()

        screen.post_message(CharacterTTSActionRequested("assign", profile.profile_id))
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        assert service.set_calls == [
            (
                character_ref,
                LoadedTTSProfile(
                    repository_generation=7,
                    profile=profile,
                ),
                None,
            )
        ]


@pytest.mark.parametrize(
    ("recovery_action", "expected_status", "forbidden"),
    [
        (
            "refresh",
            (
                "{name} · Unverified · Used by 1 character. Refresh or repair "
                "the profile; the assignment is preserved."
            ),
            (),
        ),
        (
            "none",
            (
                "{name} · No catalog check · Used by 1 character. The exact "
                "selection is used as-is; the assignment is preserved."
            ),
            ("refresh", "retry", "unverified"),
        ),
    ],
)
async def test_character_tts_unverified_status_never_promises_an_impossible_refresh(
    recovery_action: str,
    expected_status: str,
    forbidden: tuple[str, ...],
) -> None:
    """The Roleplay status line must follow the availability's own recovery.

    A legacy-provider profile is permanently "unverified" (no catalog to
    preflight), so telling the user to Refresh names a control that can
    never change the state -- ADR-299. audio.cpp keeps its refresh copy.
    """

    profile = _character_tts_profile(1)
    loaded = LoadedTTSProfile(repository_generation=7, profile=profile)
    assignment = CharacterTTSAssignment(
        character_ref=CharacterRef(
            source="local",
            authority_id="local-test-authority",
            character_id="1",
        ),
        profile_id=profile.profile_id,
    )
    availability = TTSProfileAvailability(
        profile_id=profile.profile_id,
        state="unverified",
        recovery_action=recovery_action,  # type: ignore[arg-type]
    )
    snapshot = personas_screen_module._CharacterTTSControlSnapshot(
        request_generation=1,
        runtime_source="local",
        character_id="1",
        character_ref=assignment.character_ref,
        repository_generation=7,
        loaded_profiles=(loaded,),
        availability=(availability,),
        current=AssignedTTSProfileSnapshot(
            assignment=assignment,
            profile=profile,
        ),
        assignment_count=1,
        configuration_revision=4,
        catalog_revision=None,
        expected_server_id=None,
        server_context_capture=None,
    )

    state = PersonasScreen._character_tts_presentation_from_snapshot(snapshot)

    assert state.status == expected_status.format(name=profile.display_name)
    for word in forbidden:
        assert word not in state.status.casefold()
    # Pin the threading, not just its downstream effect: the status line
    # above is derived from `current_availability.recovery_action`, a local
    # read off `snapshot.availability` -- it says nothing about whether the
    # *option row* for this same profile (`state.profiles[0]`) carries the
    # real value too. personas_screen.py:1753-1756 is the only call site
    # that threads it into `CharacterTTSProfileOption`; the dataclass
    # default ("refresh") would silently paper over a dropped argument
    # there, leaving the Select option reading "· unverified" beside a
    # status line that correctly says "· No catalog check" -- with every
    # other test in this suite (which construct options directly) still
    # green.
    assert state.profiles[0].recovery_action == recovery_action


async def test_character_tts_assignment_worker_still_refuses_unavailable_profile(
    mock_app_instance,
    stub_characters,
) -> None:
    """The complementary pin: a genuinely unavailable profile stays refused
    at the worker layer, unchanged."""

    profile = _character_tts_profile(1)
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(profile,),
            total=1,
        ),
        assigned=LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=None,
        ),
        availability_state="unavailable",
    )
    _configure_character_tts_app(mock_app_instance, service)

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()

        screen.post_message(CharacterTTSActionRequested("assign", profile.profile_id))
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        assert service.set_calls == []


async def test_character_tts_preview_create_and_edit_reuse_existing_speech_surfaces(
    mock_app_instance,
    stub_characters,
) -> None:
    profile = _character_tts_profile(1)
    character_ref = CharacterRef(
        source="local",
        authority_id="local-test-authority",
        character_id="1",
    )
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(profile,),
            total=1,
        ),
        assigned=LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=AssignedTTSProfileSnapshot(
                assignment=CharacterTTSAssignment(
                    character_ref=character_ref,
                    profile_id=profile.profile_id,
                ),
                profile=profile,
            ),
        ),
        dependency=TTSProfileDependencyProjection(
            reason="recipe_missing",
            display="Needs compatible model",
            action="open_audio_cpp_settings",
            advisory="recipe_provenance_unavailable",
            advisory_display="Recipe provenance unavailable",
            advisory_action="generate_new_profile",
        ),
    )
    _configure_character_tts_app(mock_app_instance, service)
    app = _NavCaptureApp(mock_app_instance)

    async with app.run_test(size=(80, 24)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()

        character_tts = screen.query_one(
            "#personas-character-card-tts", PersonasCharacterTTSWidget
        )
        action_area = character_tts.query_one(".personas-character-tts-actions")
        blocker = character_tts.query_one(
            ".personas-character-tts-dependency-primary", Button
        )
        advisory = character_tts.query_one(
            ".personas-character-tts-dependency-advisory", Button
        )
        character_tts.query_one(
            ".personas-character-tts-recovery-actions"
        ).scroll_visible()
        await pilot.pause()
        assert character_tts.region.width <= 40
        for button in (blocker, advisory):
            assert button.display is True
            assert button.region.width == action_area.region.width
            assert action_area.region.contains_region(button.region), str(button.label)

        screen.post_message(CharacterTTSActionRequested("preview", profile.profile_id))
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert app.nav_routes[-1] == "stts"
        preset = app.nav_contexts[-1]["profile_preset"]
        assert type(preset) is TTSPlaygroundSelectionPreset
        assert preset.model_id == profile.model_id
        assert preset.voice_id == profile.voice_id

        blocker.press()
        await pilot.pause()
        assert app.nav_routes[-1] == "settings"
        assert app.nav_contexts[-1]["category"] == "speech-tts"

        advisory.press()
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        assert app.nav_routes[-1] == "stts"
        recovery_preset = app.nav_contexts[-1]["profile_preset"]
        assert type(recovery_preset) is TTSPlaygroundSelectionPreset
        assert recovery_preset.model_id == profile.model_id

        snapshot = screen._character_tts_snapshot
        assert snapshot is not None
        pending = TTSProfileDependencyProjection(
            reason="recipe_pending_apply",
            display="Compatible model saved; apply settings",
            action="open_speech_lab_apply",
        )
        screen._character_tts_snapshot = replace(
            snapshot,
            availability=tuple(
                replace(item, dependency=pending) for item in snapshot.availability
            ),
        )
        for operation in ("open_speech_lab_apply",):
            screen.post_message(
                CharacterTTSActionRequested(operation, profile.profile_id)
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            assert app.nav_routes[-1] == "stts"
            recovery_preset = app.nav_contexts[-1]["profile_preset"]
            assert type(recovery_preset) is TTSPlaygroundSelectionPreset
            assert recovery_preset.model_id == profile.model_id
            assert recovery_preset.voice_id == profile.voice_id
        assert service.set_calls == []
        assert service.detach_calls == []

        screen.post_message(CharacterTTSActionRequested("create", None))
        await pilot.pause()
        assert app.nav_contexts[-1] == {"view": "playground"}

        draft = TTSProfileDraft(
            display_name="Edited roleplay voice",
            provider_id=profile.provider_id,
            model_id=profile.model_id,
            voice_id=profile.voice_id,
            response_format=profile.response_format,
            speed=profile.speed,
            options=profile.options,
        )
        pilot.app.push_screen_wait = AsyncMock(return_value=draft)
        screen.post_message(CharacterTTSActionRequested("edit", profile.profile_id))
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        assert service.update_calls == [
            (
                LoadedTTSProfile(
                    repository_generation=7,
                    profile=profile,
                ),
                draft,
            )
        ]


async def test_character_tts_preview_rechecks_local_authority(
    mock_app_instance,
    stub_characters,
) -> None:
    profile = _character_tts_profile(1)
    character_ref = CharacterRef(
        source="local",
        authority_id="local-test-authority",
        character_id="1",
    )
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(profile,),
            total=1,
        ),
        assigned=LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=AssignedTTSProfileSnapshot(
                assignment=CharacterTTSAssignment(
                    character_ref=character_ref,
                    profile_id=profile.profile_id,
                ),
                profile=profile,
            ),
        ),
    )
    _configure_character_tts_app(mock_app_instance, service)
    authority_reader = Mock(return_value="local-test-authority")
    mock_app_instance.chachanotes_db.get_local_authority_id = authority_reader
    app = _NavCaptureApp(mock_app_instance)

    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()
        assert screen._character_tts_snapshot is not None

        authority_reader.return_value = "different-local-authority"
        screen.post_message(CharacterTTSActionRequested("preview", profile.profile_id))
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()

        assert app.nav_contexts == []


async def test_character_tts_conflict_refreshes_and_stale_selection_cannot_publish(
    mock_app_instance,
    stub_characters,
) -> None:
    profile = _character_tts_profile(1)
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(profile,),
            total=1,
        ),
        assigned=LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=None,
        ),
    )
    service.set_error = ProfileRepositoryError("conflict")
    _configure_character_tts_app(mock_app_instance, service)

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()
        reads_before = len(service.get_calls)

        screen.post_message(CharacterTTSActionRequested("assign", profile.profile_id))
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        assert len(service.get_calls) > reads_before

        request_generation = screen._character_tts_request_generation
        screen.state.select_entity(
            entity_kind="character",
            entity_id="2",
            entity_name="Lab Assistant",
        )
        assert (
            screen._character_tts_request_is_current(
                request_generation,
                "1",
                "local",
            )
            is False
        )


async def test_character_soft_delete_never_detaches_tts_assignment(
    mock_app_instance,
    stub_characters,
    monkeypatch,
) -> None:
    profile = _character_tts_profile(1)
    character_ref = CharacterRef(
        source="local",
        authority_id="local-test-authority",
        character_id="1",
    )
    assignment = CharacterTTSAssignment(
        character_ref=character_ref,
        profile_id=profile.profile_id,
    )
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7,
            profiles=(profile,),
            total=1,
        ),
        assigned=LoadedCharacterTTSAssignment(
            repository_generation=7,
            snapshot=AssignedTTSProfileSnapshot(
                assignment=assignment,
                profile=profile,
            ),
        ),
        availability_state="unverified",
    )
    _configure_character_tts_app(mock_app_instance, service)
    monkeypatch.setattr(character_handler_module, "delete_character", lambda *_: True)

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()
        await screen._delete_entity("character", "1", 1)
        await pilot.app.workers.wait_for_complete()

        assert service.detach_calls == []


def _configure_persona_buddy(
    mock_app_instance,
    records: dict[str, dict],
    *,
    preferences: PersonaBuddyPreferences | None = None,
) -> PersonaBuddyController:
    def local_record(persona_id: str):
        record = records.get(str(persona_id))
        return dict(record) if record is not None else None

    async def scoped_record(persona_id: str, *, mode: str):
        assert mode == "local"
        record = local_record(persona_id)
        if record is None:
            raise ValueError("persona missing")
        return record

    scope = SimpleNamespace(
        local_service=SimpleNamespace(get_persona_profile=local_record),
        list_persona_profiles=AsyncMock(
            return_value={
                "items": [dict(item) for item in records.values()],
                "total": len(records),
            }
        ),
        get_persona_profile=AsyncMock(side_effect=scoped_record),
        delete_persona_profile=AsyncMock(
            return_value={"status": "deleted", "persona_id": "p-1"}
        ),
    )
    controller = PersonaBuddyController(
        preferences=preferences,
        local_persona_service=scope.local_service,
        preference_writer=lambda _preferences: True,
    )
    mock_app_instance.runtime_backend = "local"
    mock_app_instance.character_persona_scope_service = scope
    mock_app_instance.persona_buddy_controller = controller
    mock_app_instance.reconcile_persona_buddy_view = AsyncMock(return_value=True)
    return controller


async def test_workbench_highlight_never_retargets_buddy(
    mock_app_instance,
    stub_characters,
) -> None:
    records = {
        "p-1": {**PROFILE, "version": 2, "is_active": True, "deleted": False},
        "p-2": {
            **PROFILE,
            "id": "p-2",
            "name": "Navigator",
            "version": 5,
            "is_active": True,
            "deleted": False,
        },
    }
    controller = _configure_persona_buddy(
        mock_app_instance,
        records,
        preferences=PersonaBuddyPreferences(
            enabled=True,
            selection=PersonaBuddySelection("local", "p-1"),
        ),
    )
    app = PersonasTestApp(mock_app_instance)

    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await screen._apply_mode("personas")
        await screen._select_profile("p-2", "Navigator")
        await pilot.pause()

        assert controller.snapshot().selection == PersonaBuddySelection("local", "p-1")
        mock_app_instance.reconcile_persona_buddy_view.assert_not_awaited()


async def test_a_persona_bulk_delete_left_mid_way_still_reconciles_the_buddy(
    mock_app_instance, stub_characters
) -> None:
    """TASK-47109 review: the Buddy's persona is bulk-deleted and the user
    leaves Personas while the delete runs. After the delete, the Buddy refresh
    repainted the Inspector, which was still attached while its rows were
    already gone (its probe row outlived them). The ``NoMatches`` was logged
    as "Bulk delete failed" for a row that was deleted, and the app-level
    Buddy reconcile was skipped."""
    from textual.worker import WorkerState

    from Tests.UI.removal_window import hold_exit, until

    _configure_persona_buddy(
        mock_app_instance,
        {"p-1": {**PROFILE, "version": 2, "is_active": True, "deleted": False}},
        preferences=PersonaBuddyPreferences(
            enabled=True, selection=PersonaBuddySelection("local", "p-1")
        ),
    )
    entered, gate, hold = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def held_delete(persona_id, *, expected_version, mode):
        entered.set()
        await gate.wait()
        return {"status": "deleted", "persona_id": persona_id}

    mock_app_instance.character_persona_scope_service.delete_persona_profile = (
        held_delete
    )

    async def _confirm(copy) -> bool:
        return True

    app = PersonasTestApp(mock_app_instance)
    notifications: list[tuple[str, str]] = []
    app.notify = lambda message, severity="information", **_: notifications.append(
        (str(message), severity)
    )
    async with app.run_test(size=(160, 50)) as pilot:
        screen = await _mounted(pilot)
        await screen._apply_mode("personas")
        await pilot.app.workers.wait_for_complete()
        screen.query_one("#personas-library-rows").focus()
        await select_roleplay_item(pilot, screen, "persona:p-1", load=False)
        await pilot.press("m")
        await pilot.pause()
        screen._confirm_delete = _confirm
        screen.query_one("#personas-library-marks-delete", Button).press()
        try:
            await until(entered.is_set, "the delete never started")
            (worker,) = [
                w for w in app.workers if "_delete_marked_worker" in w.description
            ]
            # The Inspector's probe row stays while the rows it repaints
            # leave (its probe passes, its next lookup does not).
            hold_exit(screen.query_one("#personas-validation-summary"), hold)
            app.pop_screen()
            await until(
                lambda: not screen.query("#personas-readiness-header"),
                "the Inspector's rows never left",
            )
            gate.set()
            await until(lambda: worker.is_finished, "the delete never finished")
        finally:
            gate.set()
            hold.set()
        await until(lambda: not screen.is_attached, "Personas never unmounted")
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert ("Deleted 1 persona.", "information") in notifications  # Singular for 1.
        mock_app_instance.reconcile_persona_buddy_view.assert_awaited_once()
        assert app.is_running


@pytest.mark.parametrize("close_cell", (0, 1, 2), ids=("left", "center", "right"))
async def test_floating_buddy_close_refreshes_active_personas_inspector(
    mock_app_instance,
    stub_characters,
    close_cell,
) -> None:
    records = {"p-1": {**PROFILE, "version": 2, "is_active": True, "deleted": False}}
    controller = _configure_persona_buddy(
        mock_app_instance,
        records,
        preferences=PersonaBuddyPreferences(
            enabled=True,
            open=True,
            selection=PersonaBuddySelection("local", "p-1"),
        ),
    )
    persisted: list[PersonaBuddyPreferences] = []
    controller._preference_writer = lambda preferences: (
        persisted.append(preferences) or True
    )

    async def unresolved_until_closed(*, cols: int, lines: int):
        return None

    controller.resolve_current_visual = unresolved_until_closed
    app = PersonaBuddyWorkbenchApp(mock_app_instance)

    async with app.run_test(size=(100, 30)) as pilot:
        screen = await _mounted(pilot)
        await screen._apply_mode("personas")
        await screen._select_profile("p-1", "Archivist")
        await app.reconcile_persona_buddy_view()
        await pilot.pause()

        assert screen.query_one(PersonaBuddyWidget).is_attached
        assert screen.query_one("#personas-buddy-close", Button).disabled is False
        assert screen.query_one("#personas-buddy-show", Button).disabled is True

        floating_close = screen.query_one("#persona-buddy-close", Button)
        assert floating_close.region.width == 3
        await pilot.click("#persona-buddy-close", offset=(close_cell, 0))
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        assert controller.current_preferences().open is False
        assert persisted[-1].open is False
        assert not list(screen.query(PersonaBuddyWidget))
        show = screen.query_one("#personas-buddy-show", Button)
        close = screen.query_one("#personas-buddy-close", Button)
        assert show.disabled is False
        assert close.disabled is True
        assert close.tooltip == "Controls the current independent Buddy."


async def test_stale_personas_screen_reconcile_skips_screen_local_buddy_hook(
    mock_app_instance,
    stub_characters,
) -> None:
    _configure_persona_buddy(
        mock_app_instance,
        {},
        preferences=PersonaBuddyPreferences(open=False),
    )
    app = PersonaBuddyWorkbenchApp(mock_app_instance)

    async with app.run_test(size=(100, 30)) as pilot:
        stale = await _mounted(pilot)
        await app.switch_screen(PersonasScreen(app))
        hook = Mock(wraps=stale.sync_persona_buddy_reconciled_state)
        stale.sync_persona_buddy_reconciled_state = hook

        await app.reconcile_persona_buddy_view()

        hook.assert_not_called()


async def test_disabled_deleted_missing_persona_hides_but_preserves_enabled_selection(
    mock_app_instance,
    stub_characters,
) -> None:
    record = {**PROFILE, "version": 2, "is_active": True, "deleted": False}
    records = {"p-1": record}
    controller = _configure_persona_buddy(
        mock_app_instance,
        records,
        preferences=PersonaBuddyPreferences(
            enabled=True,
            selection=PersonaBuddySelection("local", "p-1"),
        ),
    )
    resolved = []

    async def reconcile():
        resolved.append(await controller.resolve_current_visual(cols=80, lines=24))
        return True

    mock_app_instance.reconcile_persona_buddy_view.side_effect = reconcile
    app = PersonasTestApp(mock_app_instance)

    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        before = controller.snapshot().profile_generation

        for unavailable_record in (
            {**record, "is_active": False},
            {**record, "deleted": True},
            None,
        ):
            if unavailable_record is None:
                records.pop("p-1")
            else:
                records["p-1"] = unavailable_record
            await screen._refresh_persona_buddy_lifecycle("p-1")

        snapshot = controller.snapshot()
        assert snapshot.profile_generation == before + 3
        assert snapshot.enabled is True
        assert snapshot.selection == PersonaBuddySelection("local", "p-1")
        assert mock_app_instance.reconcile_persona_buddy_view.await_count == 3
        assert [visual.available for visual in resolved] == [False, False, False]
        assert {visual.reason for visual in resolved} == {
            "persona_buddy_persona_unavailable"
        }


async def test_restore_reresolves_same_selection(
    mock_app_instance,
    stub_characters,
) -> None:
    record = {**PROFILE, "version": 3, "is_active": False, "deleted": False}
    records = {"p-1": record}
    controller = _configure_persona_buddy(
        mock_app_instance,
        records,
        preferences=PersonaBuddyPreferences(
            enabled=True,
            open=True,
            collapsed=True,
            selection=PersonaBuddySelection("local", "p-1"),
        ),
    )
    resolved = []

    async def reconcile():
        resolved.append(await controller.resolve_current_visual(cols=80, lines=24))
        return True

    mock_app_instance.reconcile_persona_buddy_view.side_effect = reconcile
    app = PersonasTestApp(mock_app_instance)

    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        before = controller.snapshot().profile_generation
        await screen._refresh_persona_buddy_lifecycle("p-1")
        records["p-1"] = {
            **record,
            "version": 4,
            "is_active": True,
            "deleted": False,
        }
        await screen._refresh_persona_buddy_lifecycle("p-1")

        preferences = controller.current_preferences()
        assert preferences.selection == PersonaBuddySelection("local", "p-1")
        assert preferences.enabled is True
        assert preferences.open is True
        assert preferences.collapsed is True
        assert controller.snapshot().profile_generation == before + 2
        assert [visual.reason for visual in resolved] == [
            "persona_buddy_persona_unavailable",
            "persona_buddy_binding_unavailable",
        ]


async def test_local_save_and_delete_refresh_only_the_same_buddy_selection(
    monkeypatch,
    mock_app_instance,
    stub_characters,
) -> None:
    app = PersonasTestApp(mock_app_instance)

    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        mock_app_instance.character_persona_scope_service.delete_persona_profile = (
            AsyncMock()
        )
        refresh = AsyncMock()
        monkeypatch.setattr(screen, "_refresh_persona_buddy_lifecycle", refresh)
        monkeypatch.setattr(screen, "_after_delete", AsyncMock())
        monkeypatch.setattr(
            screen.persona_handler,
            "refresh_persona_list",
            AsyncMock(return_value=[]),
        )

        screen.state.active_mode = "characters"
        await screen._after_profile_save(
            {**PROFILE, "id": "p-1", "version": 3}, source="local"
        )
        await screen._delete_entity("persona", "p-1", 3)

        assert refresh.await_args_list == [call("p-1"), call("p-1")]


async def test_server_profile_durable_changes_never_refresh_local_buddy(
    monkeypatch,
    mock_app_instance,
    stub_characters,
) -> None:
    app = PersonasTestApp(mock_app_instance)

    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        mock_app_instance.character_persona_scope_service.delete_persona_profile = (
            AsyncMock()
        )
        refresh = AsyncMock()
        monkeypatch.setattr(screen, "_refresh_persona_buddy_lifecycle", refresh)
        monkeypatch.setattr(screen, "_after_delete", AsyncMock())
        monkeypatch.setattr(
            screen.persona_handler,
            "refresh_persona_list",
            AsyncMock(return_value=[]),
        )
        monkeypatch.setattr(screen.persona_handler, "current_mode", lambda: "server")

        screen.state.active_mode = "characters"
        await screen._after_profile_save(
            {**PROFILE, "id": "p-1", "version": 3}, source="server"
        )
        await screen._delete_entity("persona", "p-1", 3)

        refresh.assert_not_awaited()


async def test_persona_json_export_excludes_buddy_preferences(
    mock_app_instance,
    stub_characters,
    tmp_path,
) -> None:
    record = {**PROFILE, "version": 2, "is_active": True, "deleted": False}
    _configure_persona_buddy(mock_app_instance, {"p-1": record})
    mock_app_instance.app_config = {
        "persona_buddy": {
            "enabled": True,
            "source": "local",
            "local_persona_id": "p-1",
            "open": False,
            "collapsed": True,
            "x": 17,
            "y": 9,
            "width": 42,
            "height": 14,
        }
    }
    app = PersonasTestApp(mock_app_instance)
    target = tmp_path / "persona.json"

    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await screen._apply_mode("personas")
        await screen._select_profile("p-1", "Archivist")
        await screen._export_selected_character(str(target), fmt="json")

    exported = json.loads(target.read_text(encoding="utf-8"))
    assert exported == record
    assert "persona_buddy" not in exported


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_independent_buddy_actions_use_shared_coordinator_without_persona_selection(
    mock_app_instance, stub_characters, size
):
    from tldw_chatbook.Persona_Buddy.preferences import BuddySelection
    from tldw_chatbook.UI.Navigation.buddy_management import BuddyManagementCoordinator

    controller = _configure_persona_buddy(
        mock_app_instance,
        {},
        preferences=PersonaBuddyPreferences(
            enabled=True, open=True, selection=BuddySelection("independent")
        ),
    )
    mock_app_instance.app_config = {}
    mock_app_instance.console_runtime = None
    app = PersonasTestApp(mock_app_instance)
    app._buddy_management = BuddyManagementCoordinator(app, controller=controller)
    async with app.run_test(size=size) as pilot:
        screen = await _mounted(pilot)
        await screen._apply_mode("personas")
        inspector = screen.query_one("#personas-inspector-pane")
        screen._sync_inspector_buddy_status()
        for selector, enabled, opened in (
            ("#personas-buddy-close", True, False),
            ("#personas-buddy-show", True, True),
            ("#personas-buddy-disable", False, True),
        ):
            button = screen.query_one(selector, Button)
            assert not button.disabled
            button.focus(scroll_visible=True)
            await pilot.pause(0.2)
            await pilot.wait_for_scheduled_animations()
            assert button.has_focus
            assert button.region.bottom <= min(size[1], inspector.content_region.bottom)
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            screen._sync_inspector_buddy_status()
            assert controller.current_preferences().selection == BuddySelection(
                "independent"
            )
            assert controller.current_preferences().enabled is enabled
            assert controller.current_preferences().open is opened
        assert (
            str(screen.query_one("#personas-buddy-use", Button).label) == "Manage Buddy"
        )


def test_list_world_books_with_counts_reads_entries_once_for_all_books():
    """Task 19c (perf): lore listing counts entries with one batched query.

    The lore render used to call ``get_world_book_entries`` once per book per
    render (N+1 reads of full entry rows just to take ``len()``). The helper
    must instead make exactly ONE ``count_entries_for_books`` call covering
    every listed book and never read per-book entries.
    """

    class SpyLoreManager:
        def __init__(self, books: list[dict]) -> None:
            self.books = books
            self.count_calls: list[tuple[int, ...]] = []
            self.entries_calls: list[int] = []

        def list_world_books(self, include_disabled: bool) -> list[dict]:
            assert include_disabled is True
            return self.books

        def get_world_book_entries(self, book_id: int) -> list[dict]:
            self.entries_calls.append(book_id)
            return [{"id": index} for index in range(3)]

        def count_entries_for_books(self, book_ids) -> dict[str, int]:
            self.count_calls.append(tuple(book_ids))
            return {str(book_id): 3 for book_id in book_ids}

    books = [{"id": index, "name": f"Book {index}", "enabled": True} for index in range(1, 11)]
    spy = SpyLoreManager(books)

    result = PersonasScreen._list_world_books_with_counts(spy)

    assert len(spy.count_calls) == 1
    assert spy.count_calls[0] == tuple(range(1, 11))
    assert spy.entries_calls == []
    assert [book["entry_count"] for book in result] == [3] * 10
