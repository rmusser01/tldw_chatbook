"""DestinationHeader identity coverage for folded/orphan shell screens.

Every screen folded under a shell destination (or seated in Lab/Settings)
mounts the shared DestinationHeader component with its own identity: plain
screen-name title, short purpose subtitle, and a text-labeled status badge.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from textual.app import App

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from textual.widgets import Static

from tldw_chatbook.UI.Navigation.pending_handoff_store import PendingHandoffStore
from tldw_chatbook.UI.Workbench.workbench_widgets import DestinationHeader
from Tests.UI.app_factory import _build_test_app

# TASK-45970: tests here build the real app, whose config reads fail closed
# under the per-test TLDW_CONFIG_PATH redirect (RecoveryRequired:
# raw_source_selection_changed). None selects a config of its own, so they
# keep the collection-time profile.
pytestmark = pytest.mark.bootstrap_profile


# route -> (screen import path pieces resolved lazily in the test), title
#
# "evals" is deliberately absent (PR3a Task 3): it moved from the flat
# compose_content() pattern this list assumes -- DestinationHeader as
# widgets[0], callable via list(screen.compose_content()) with no running
# app -- to the three-pane workbench shell, which wraps everything in
# with Vertical(id="evals-shell"): ..., and entering that context manager
# requires an active Textual app. This mirrors why skills/mcp/personas/
# watchlists_collections (already on the workbench shell pattern) were
# never in this list either. See
# test_evals_screen_composes_destination_header_in_the_workbench_shell
# below for the equivalent header-identity coverage through a real
# running app.
#
# "llm" is absent for the same reason as of the Lab-frame PR2 adoption
# (Task 6): LLMScreen now extends LabScreen, whose compose_content() enters
# `with Horizontal(id="lab-status-row"): ...` whenever lab_status_chips() is
# non-empty -- and Models' running-server chip always is -- which also needs
# an active Textual app. See
# test_llm_screen_composes_destination_header_in_the_lab_frame below.
_SIMPLE_SCREEN_ROUTES = (
    ("writing", "Writing"),
    # "stts" removed with the Speech Lab-frame adoption: STTSScreen extends
    # LabScreen, whose compose_content() enters
    # `with Horizontal(id="lab-header-row"): ...`, and entering that context
    # manager without a running app raises NoActiveAppError -- the same
    # reason "evals" was never in this list. Covered instead by
    # test_stts_screen_composes_destination_header_in_the_lab_frame below.
    ("logs", "Logs"),
    ("stats", "Stats"),
)


def _screen_for_route(route: str, app):
    if route == "writing":
        from tldw_chatbook.UI.Screens.writing_screen import WritingScreen

        return WritingScreen(app)
    if route == "stts":
        from tldw_chatbook.UI.Screens.stts_screen import STTSScreen

        return STTSScreen(app)
    if route == "logs":
        from tldw_chatbook.UI.Screens.logs_screen import LogsScreen

        return LogsScreen(app)
    if route == "stats":
        from tldw_chatbook.UI.Screens.stats_screen import StatsScreen

        return StatsScreen(app)
    raise AssertionError(f"unmapped route: {route}")


@pytest.mark.parametrize(("route", "expected_title"), _SIMPLE_SCREEN_ROUTES)
def test_folded_screen_composes_destination_header_first(route, expected_title):
    app = _build_test_app()
    screen = _screen_for_route(route, app)

    widgets = list(screen.compose_content())

    header = widgets[0]
    assert isinstance(header, DestinationHeader), route
    assert header.id == f"{route}-destination-header"
    assert header.has_class("workbench-header")
    assert header.has_class("ds-destination-header")
    assert header.state.title == expected_title
    # Plain purpose copy, kept short, with no em dashes.
    assert header.state.subtitle
    assert len(header.state.subtitle) <= 60
    assert "—" not in header.state.subtitle
    assert "--" not in header.state.subtitle
    # States are text-labeled, never color-only. Lab's chip is honest about
    # having no model server running yet; the other folded screens are ready.
    assert header.state.status == ("empty" if route == "llm" else "ready")


@pytest.mark.asyncio
async def test_evals_screen_composes_destination_header_in_the_workbench_shell():
    """Equivalent of test_folded_screen_composes_destination_header_first
    for Evals, which no longer fits that test's flat-compose_content()
    assumption (see the comment on _SIMPLE_SCREEN_ROUTES above) -- driven
    through a real running app instead, mirroring
    test_study_screen_mounts_destination_header_and_clears_nav_highlight
    below.
    """
    from tldw_chatbook.UI.Screens.evals_screen import EvalsScreen

    class _EvalsHarness(ConsolidatedCSSApp):
        def __init__(self, app_instance):
            super().__init__()
            self._app_instance = app_instance

        async def on_mount(self) -> None:
            await self.push_screen(EvalsScreen(self._app_instance))

    app_instance = SimpleNamespace(
        evaluation_orchestrator=None,
        notify=lambda *args, **kwargs: None,
    )
    app = _EvalsHarness(app_instance)

    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause(0.1)
        screen = app.screen_stack[-1]

        header = screen.query_one("#lab-destination-header", DestinationHeader)
        assert header.has_class("workbench-header")
        assert header.has_class("ds-destination-header")
        title = screen.query_one(
            "#lab-destination-header #workbench-header-title", Static
        )
        assert str(title.renderable) == "Evals"
        subtitle = screen.query_one(
            "#lab-destination-header #workbench-header-subtitle", Static
        )
        subtitle_text = str(subtitle.renderable)
        # Plain purpose copy, kept short, with no em dashes.
        assert subtitle_text
        assert len(subtitle_text) <= 60
        assert "—" not in subtitle_text
        assert "--" not in subtitle_text
        # States are text-labeled, never color-only.
        status = screen.query_one(
            "#lab-destination-header #workbench-header-status", Static
        )
        assert str(status.renderable) == "Ready"


@pytest.mark.asyncio
async def test_llm_screen_composes_destination_header_in_the_lab_frame():
    """Equivalent of test_folded_screen_composes_destination_header_first
    for Models (llm), which no longer fits that test's flat-compose_content()
    assumption (see the comment on _SIMPLE_SCREEN_ROUTES above) -- driven
    through a real running app instead. Unlike Evals, the header id is the
    Lab frame's shared "lab-destination-header", not a route-specific one."""
    from tldw_chatbook.UI.Screens.llm_screen import LLMScreen

    class _LLMHarness(ConsolidatedCSSApp):
        def __init__(self, app_instance):
            super().__init__()
            self._app_instance = app_instance

        async def on_mount(self) -> None:
            await self.push_screen(LLMScreen(self._app_instance))

    app = _LLMHarness(_build_test_app())

    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause(0.1)
        screen = app.screen_stack[-1]

        header = screen.query_one("#lab-destination-header", DestinationHeader)
        assert header.has_class("workbench-header")
        assert header.has_class("ds-destination-header")
        title = screen.query_one(
            "#lab-destination-header #workbench-header-title", Static
        )
        assert str(title.renderable) == "Models"
        subtitle = screen.query_one(
            "#lab-destination-header #workbench-header-subtitle", Static
        )
        subtitle_text = str(subtitle.renderable)
        # Plain purpose copy, kept short, with no em dashes.
        assert subtitle_text
        assert len(subtitle_text) <= 60
        assert "—" not in subtitle_text
        assert "--" not in subtitle_text
        # States are text-labeled, never color-only.
        status = screen.query_one(
            "#lab-destination-header #workbench-header-status", Static
        )
        assert str(status.renderable) == "Ready"


class _StudyHarness(ConsolidatedCSSApp):
    def __init__(self, app_instance):
        super().__init__()
        self._screen = self._build_screen(app_instance)

    @staticmethod
    def _build_screen(app_instance):
        from tldw_chatbook.UI.Screens.study_screen import StudyScreen

        return StudyScreen(app_instance=app_instance)

    async def on_mount(self) -> None:
        await self.push_screen(self._screen)


@pytest.mark.asyncio
async def test_study_screen_mounts_destination_header_and_clears_nav_highlight():
    """task-2854: unlike the other folded screens above (Media, Writing,
    Speech, Evals, ...), whose nav bar boxes their owning destination while
    a bare route-name header names the specific screen, Study renders NONE
    of Library's chrome (no rail, no Library canvas) -- so boxing "Library"
    here would falsely claim Library is still on screen (this is exactly
    what UAT 2026-08-06 flagged). The nav bar shows no highlighted
    destination instead, and the header carries a full "Library ▸ Study"
    breadcrumb plus an Escape back-hint to compensate.
    """
    app_instance = SimpleNamespace(
        current_runtime_backend="local",
        runtime_backend=None,
        app_config={},
        notify=lambda *args, **kwargs: None,
        # StudyScreen.on_mount -> _apply_pending_scope_handoff reads this
        # unconditionally (study_screen.py:1172, :1196), as artifacts_screen
        # and chat_screen do. The real app always has one
        # (app.py:3667), so a fake without it is the fake being wrong, not
        # the screen being unguarded -- give it a real, empty store.
        pending_handoffs=PendingHandoffStore(),
    )
    app = _StudyHarness(app_instance)

    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause(0.3)
        screen = app.screen_stack[-1]

        header = screen.query_one("#study-destination-header", DestinationHeader)
        assert header.has_class("ds-destination-header")
        title = screen.query_one(
            "#study-destination-header #workbench-header-title", Static
        )
        assert str(title.renderable) == "Library ▸ Study"
        subtitle = screen.query_one(
            "#study-destination-header #workbench-header-subtitle", Static
        )
        subtitle_text = str(subtitle.renderable)
        assert "Esc" in subtitle_text
        assert "Library" in subtitle_text
        status = screen.query_one(
            "#study-destination-header #workbench-header-status", Static
        )
        assert str(status.renderable) == "Ready"

        # No destination is boxed: Study is a completely separate screen,
        # not a canvas Library renders, so nothing in the nav bar should
        # claim to still be current.
        library_button = screen.query_one("#nav-library")
        assert not library_button.has_class("is-active")
        assert not any(
            button.has_class("is-active") for button in screen.query(".nav-button")
        )


@pytest.mark.asyncio
async def test_folded_screens_box_owning_destination_in_nav():
    from tldw_chatbook.UI.Navigation.main_navigation import MainNavigationBar

    class _Harness(ConsolidatedCSSApp):
        def __init__(self, route):
            super().__init__()
            self._route = route

        def compose(self):
            yield MainNavigationBar(active=self._route, active_route=self._route)

    expectations = {
        "search": "nav-library",
        "media": "nav-library",
        "writing": "nav-library",
        # TASK-45973: f9184ed33b (2026-08-24) moved the "research" route out
        # of Library into its own Research destination (related_routes).
        "research": "nav-research",
        "llm": "nav-lab",
        "stts": "nav-lab",
        "evals": "nav-lab",
        "logs": "nav-logs",
        "stats": "nav-settings",
        "coding": "nav-console",
    }

    for route, expected_button_id in expectations.items():
        app = _Harness(route)
        async with app.run_test(size=(180, 20)) as pilot:
            await pilot.pause(0.1)
            assert app.query_one(f"#{expected_button_id}").has_class("is-active"), route


@pytest.mark.asyncio
async def test_stts_screen_composes_destination_header_in_the_lab_frame():
    """Equivalent of test_folded_screen_composes_destination_header_first for
    Speech, which left that test's flat-compose_content() assumption when it
    adopted the Lab frame (see the comment on _SIMPLE_SCREEN_ROUTES above).

    Like Models, the header id is the frame's shared
    "lab-destination-header", not a route-specific one -- the old
    "stts-destination-header" is gone with the screen's own compose_content.
    """
    from tldw_chatbook.UI.Screens.stts_screen import STTSScreen

    class _STTSHarness(ConsolidatedCSSApp):
        def __init__(self, app_instance):
            super().__init__()
            self._app_instance = app_instance

        async def on_mount(self) -> None:
            await self.push_screen(STTSScreen(self._app_instance))

    app = _STTSHarness(_build_test_app())

    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause(0.1)
        screen = app.screen_stack[-1]

        header = screen.query_one("#lab-destination-header", DestinationHeader)
        assert header.has_class("workbench-header")
        assert header.has_class("ds-destination-header")
        title = screen.query_one(
            "#lab-destination-header #workbench-header-title", Static
        )
        assert str(title.renderable) == "Speech"
        subtitle = screen.query_one(
            "#lab-destination-header #workbench-header-subtitle", Static
        )
        subtitle_text = str(subtitle.renderable)
        assert subtitle_text
        assert len(subtitle_text) <= 60
        assert "—" not in subtitle_text
        assert "--" not in subtitle_text
        # Readiness is derived from local speech dependencies, so this is
        # whichever of Ready/Blocked matches this machine -- but never blank,
        # and never color-only.
        status = screen.query_one(
            "#lab-destination-header #workbench-header-status", Static
        )
        assert str(status.renderable) in {"Ready", "Blocked"}
