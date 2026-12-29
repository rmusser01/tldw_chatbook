# test_command_palette_providers.py
#
# Comprehensive tests for command palette providers
#
# Test Dependencies:
# - textual: Required for Provider and Hit classes
# - Core tldw_chatbook app must be importable
# - All command palette provider classes must be defined in app.py
#
# Imports
import asyncio
import time
import warnings
from types import SimpleNamespace

from Tests.private_profile import private_profile_test

import pytest
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock
from typing import List

# 3rd-party Libraries
from textual.app import App
from textual.command import Hit

from Tests.app_module_patches import patch_app_global

# Local Imports
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

try:
    # First try to import the base Provider class from textual
    from textual.command import Provider

    # Then try to import from the app
    from tldw_chatbook.app import (
        ThemeProvider,
        TabNavigationProvider,
        QuickActionsProvider,
        SettingsProvider,
        CharacterProvider,
        MediaProvider,
        DeveloperProvider,
        LibraryIngestProvider,
        TldwCli,
    )
    from tldw_chatbook.Constants import (
        ALL_TABS,
        TAB_CHAT,
        TAB_CCP,
        TAB_MEDIA,
        TAB_SEARCH,
        TAB_INGEST,
        TAB_TOOLS_SETTINGS,
        TAB_LLM,
        TAB_LOGS,
        TAB_STATS,
        TAB_EVALS,
        TAB_CODING,
        TAB_STTS,
        TAB_MCP,
        TAB_SETTINGS,
        TAB_STUDY,
        TAB_WATCHLISTS_COLLECTIONS,
        TAB_LIBRARY,
        LIBRARY_NAV_CONTEXT_NOTES_CREATE,
        LIBRARY_NAV_CONTEXT_INGEST,
        get_tab_display_label,
    )
    from tldw_chatbook.UI.console_command_provider import ConsoleCommandProvider
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    IMPORTS_AVAILABLE = True

    ALL_PROVIDERS = [
        cmd
        for cmd in TldwCli.COMMANDS
        if isinstance(cmd, type)
        and issubclass(cmd, Provider)
        and cmd is not ConsoleCommandProvider
    ]
except ImportError as e:
    print(f"Import error: {e}")
    IMPORTS_AVAILABLE = False

    # Create dummy classes for testing
    class DummyProvider:
        def __init__(self):
            self.app = None
            self.matcher = None

        async def search(self, query):
            return []

        async def discover(self):
            return []

    ThemeProvider = DummyProvider
    TabNavigationProvider = DummyProvider
    QuickActionsProvider = DummyProvider
    SettingsProvider = DummyProvider
    CharacterProvider = DummyProvider
    MediaProvider = DummyProvider
    DeveloperProvider = DummyProvider
    LibraryIngestProvider = DummyProvider
    ALL_PROVIDERS = []

    # Constants
    TAB_CHAT = "chat"
    TAB_CCP = "conversations_characters_prompts"
    TAB_MEDIA = "media"
    TAB_SEARCH = "search"
    TAB_INGEST = "ingest"
    TAB_TOOLS_SETTINGS = "tools_settings"
    TAB_LLM = "llm_management"
    TAB_LOGS = "logs"
    TAB_STATS = "stats"
    TAB_EVALS = "evals"
    TAB_CODING = "coding"
    TAB_STTS = "stts"
    TAB_MCP = "mcp"
    TAB_SETTINGS = "settings"
    TAB_STUDY = "study"
    TAB_WATCHLISTS_COLLECTIONS = "watchlists_collections"
    TAB_LIBRARY = "library"
    LIBRARY_NAV_CONTEXT_NOTES_CREATE = "notes_create"
    ALL_TABS = [
        TAB_CHAT,
        TAB_CCP,
        TAB_MEDIA,
        TAB_SEARCH,
        TAB_INGEST,
        TAB_EVALS,
        TAB_LLM,
        TAB_STTS,
        TAB_TOOLS_SETTINGS,
        TAB_LOGS,
        TAB_CODING,
        TAB_STATS,
    ]

    def get_tab_display_label(tab_id):
        return tab_id.replace("_", " ").title()

    class NavigateToScreen:
        def __init__(self, screen_name):
            self.screen_name = screen_name

#######################################################################################################################
#
# --- Skip marker for tests requiring imports ---

requires_imports = pytest.mark.skipif(
    not IMPORTS_AVAILABLE,
    reason="Command palette providers not available due to import errors",
)

#######################################################################################################################
#
# --- Fixtures ---


@pytest.fixture
def mock_app():
    """Create a mock app instance for testing providers."""
    app = MagicMock(spec=App)
    app.current_tab = "chat"
    app.theme = "textual-dark"
    app.notify = MagicMock()
    return app


@pytest.fixture
def mock_matcher():
    """Create a mock matcher for search testing."""
    matcher = MagicMock()
    matcher.match = MagicMock(return_value=1.0)
    matcher.highlight = MagicMock(side_effect=lambda x: x)
    return matcher


#######################################################################################################################
#
# --- ThemeProvider Tests ---


@requires_imports
class TestThemeProvider:
    """Test suite for ThemeProvider functionality."""

    @pytest.fixture
    def theme_provider(self, mock_app):
        """Create a ThemeProvider instance with mock app."""
        mock_screen = MagicMock()
        mock_screen.app = mock_app
        provider = ThemeProvider(screen=mock_screen)
        # Create a mock matcher object
        mock_matcher = MagicMock()
        mock_matcher.match = MagicMock(return_value=1.0)
        mock_matcher.highlight = MagicMock(side_effect=lambda x: x)
        # Set provider.matcher as a callable that returns the matcher object
        provider.matcher = MagicMock(return_value=mock_matcher)
        return provider

    @pytest.mark.asyncio
    async def test_discover_shows_single_change_theme_command(self, theme_provider):
        """Test that discover() shows only one 'Change Theme' command."""
        hits = []
        async for hit in theme_provider.discover():
            hits.append(hit)

        assert len(hits) == 1
        assert hits[0].text == "Theme: Change Theme"
        assert "Open theme selection menu" in hits[0].help

    @pytest.mark.asyncio
    async def test_search_shows_change_theme_command(self, theme_provider):
        """Test that search shows 'Change Theme' command for general queries."""
        hits = []
        async for hit in theme_provider.search("change"):
            hits.append(hit)

        # Should show at least the main command
        assert len(hits) >= 1
        change_theme_hits = [h for h in hits if "Theme: Change Theme" in h.text]
        assert len(change_theme_hits) == 1

    @pytest.mark.asyncio
    async def test_search_shows_specific_themes_for_theme_keywords(
        self, theme_provider
    ):
        """Test that search shows specific themes when theme keywords are used."""
        with patch_app_global("ALL_THEMES", []):  # Mock empty themes list
            hits = []
            async for hit in theme_provider.search("theme dark"):
                hits.append(hit)

            # Should show both main command and specific theme commands
            theme_specific_hits = [h for h in hits if "Switch to" in h.text]
            change_theme_hits = [h for h in hits if "Theme: Change Theme" in h.text]

            assert len(change_theme_hits) == 1
            # Should show built-in themes
            assert len(theme_specific_hits) >= 1

    @pytest.mark.asyncio
    async def test_search_bare_theme_name_shows_switch_command(self, theme_provider):
        """A registered theme is discoverable by typing just its name (PR #2374)."""
        hits = []
        async for hit in theme_provider.search("camono"):
            hits.append(hit)

        assert any("Switch to Camono" in str(h.text) for h in hits)

    @pytest.mark.asyncio
    async def test_search_filters_themes_correctly(self, theme_provider):
        """Test that theme search filters work correctly."""
        test_keywords = ["dark", "light", "gruvbox", "solarized", "dracula"]

        for keyword in test_keywords:
            hits = []
            async for hit in theme_provider.search(keyword):
                hits.append(hit)

            # Should show both main command and filtered themes
            assert len(hits) >= 1
            change_theme_hits = [h for h in hits if "Theme: Change Theme" in h.text]
            assert len(change_theme_hits) == 1

    def test_show_theme_submenu(self, theme_provider):
        """Test that show_theme_submenu provides helpful instruction."""
        theme_provider.show_theme_submenu()

        theme_provider.app.notify.assert_called_once()
        call_args = theme_provider.app.notify.call_args[0]
        assert "Type 'theme'" in call_args[0]
        assert "command palette" in call_args[0]

    @pytest.mark.asyncio
    async def test_switch_theme_success(self, theme_provider):
        """Test successful theme switching."""
        with (
            patch(
                "tldw_chatbook.css.Themes.theme_catalog._apply_config_mutation"
            ) as mock_apply,
            patch(
                "tldw_chatbook.css.Themes.theme_catalog.current_launch_default",
                return_value="textual-dark",
            ),
        ):
            mock_apply.return_value = SimpleNamespace(
                file_replaced=True, caches_reloaded=True
            )
            # TASK-33243: the launch-default write is queued and awaited off
            # the UI thread via run_worker; capture the coroutine and await
            # it here the way the app's worker loop would.
            captured = {}
            theme_provider.app.run_worker = MagicMock(
                side_effect=lambda coro, **kw: captured.setdefault("coro", coro)
            )
            theme_provider.switch_theme("test-theme")

            assert theme_provider.app.theme == "test-theme"
            await captured["coro"]

            theme_provider.app.notify.assert_called_once_with(
                "Test Theme is now your theme (was: Textual Dark)",
                severity="information",
            )
            mock_apply.assert_called_once_with(
                {"general": {"default_theme": "test-theme"}}
            )

    @pytest.mark.asyncio
    async def test_switch_theme_persisted_but_cache_reload_failed(self, theme_provider):
        """Palette toast parity (TASK-32948): a failed cache refresh after a
        persisted switch gets its own warning, same wording as elsewhere in
        Settings ("configuration refresh failed -- reopen Settings...")."""
        with (
            patch(
                "tldw_chatbook.css.Themes.theme_catalog._apply_config_mutation"
            ) as mock_apply,
            patch(
                "tldw_chatbook.css.Themes.theme_catalog.current_launch_default",
                return_value="textual-dark",
            ),
        ):
            mock_apply.return_value = SimpleNamespace(
                file_replaced=True, caches_reloaded=False
            )
            captured = {}
            theme_provider.app.run_worker = MagicMock(
                side_effect=lambda coro, **kw: captured.setdefault("coro", coro)
            )
            theme_provider.switch_theme("test-theme")

            assert theme_provider.app.theme == "test-theme"
            await captured["coro"]

            theme_provider.app.notify.assert_called_once_with(
                "Test Theme is now your theme (was: Textual Dark); configuration "
                "refresh failed — reopen Settings to refresh",
                severity="warning",
            )

    def test_switch_theme_failure(self, theme_provider):
        """Test theme switching with error handling."""
        # Mock the theme property to raise an exception when set
        type(theme_provider.app).theme = PropertyMock(
            side_effect=Exception("Theme error")
        )

        theme_provider.switch_theme("invalid-theme")

        theme_provider.app.notify.assert_called_once()
        call_args = theme_provider.app.notify.call_args
        # Check that the error message contains the expected text (partial match)
        assert "Failed to apply theme" in call_args[0][0]
        assert "Theme error" in call_args[0][0]  # The exception message is included
        assert call_args[1]["severity"] == "error"


#######################################################################################################################
#
# --- TabNavigationProvider Tests ---


@requires_imports
class TestTabNavigationProvider:
    """Test suite for TabNavigationProvider functionality."""

    @pytest.fixture
    def tab_provider(self, mock_app):
        """Create a TabNavigationProvider instance with mock app."""
        mock_screen = MagicMock()
        mock_screen.app = mock_app
        provider = TabNavigationProvider(screen=mock_screen)
        # Create a mock matcher object
        mock_matcher = MagicMock()
        mock_matcher.match = MagicMock(return_value=1.0)
        mock_matcher.highlight = MagicMock(side_effect=lambda x: x)
        # Set provider.matcher as a callable that returns the matcher object
        provider.matcher = MagicMock(return_value=mock_matcher)
        return provider

    @pytest.mark.asyncio
    async def test_discover_shows_popular_tabs(self, tab_provider):
        """Test that discover() shows popular tab navigation commands."""
        hits = []
        async for hit in tab_provider.discover():
            hits.append(hit)

        assert len(hits) == 6  # Popular tabs defined in discover method
        tab_names = [hit.text for hit in hits]
        assert any("Console" in name for name in tab_names)
        assert any("Library" in name for name in tab_names)
        assert any("Artifacts" in name for name in tab_names)
        # task-35152 / ADR-240: the retired MCP destination's popular slot
        # is a labeled "Tools & MCP" deep-link, so the row carries exactly
        # one "Switch to Settings" (the Settings destination's own) and one
        # "Switch to Tools & MCP" -- not a duplicate Settings entry.
        assert sum("Switch to Settings" in name for name in tab_names) == 1
        assert sum("Switch to Tools & MCP" in name for name in tab_names) == 1
        assert any("Home" in name for name in tab_names)

    @pytest.mark.asyncio
    async def test_search_shows_one_command_per_shell_destination(self, tab_provider):
        """Palette search yields exactly one labeled command per destination."""
        hits = []
        async for hit in tab_provider.search("tab"):
            hits.append(hit)

        # One command per current destination plus the labeled folded-route
        # deep links (Library — Artifacts, Library — Skills, Tools & MCP).
        expected = len(TabNavigationProvider.command_palette_tab_ids()) + len(
            TabNavigationProvider.FOLDED_ROUTE_COMMANDS
        )
        assert len(hits) == expected
        tab_texts = [hit.text for hit in hits]
        assert any("Console" in text for text in tab_texts)
        assert any("Library" in text for text in tab_texts)
        assert any("Settings" in text for text in tab_texts)
        assert any("Lab" in text for text in tab_texts)
        # Folded screens are aliases, not separate labeled commands.
        assert not any("Models" in text for text in tab_texts)
        assert not any("Speech" in text for text in tab_texts)
        assert not any("Coding" in text for text in tab_texts)
        # task-423: Skills is folded into Library but gets a labeled
        # DEEP-LINK command (lands on the Skills rail row) -- still no
        # standalone Skills destination.
        assert any("Library — Skills" in text for text in tab_texts)
        # task-35152: the retired MCP route's deep-link is a labeled
        # command distinct from the Settings destination's own.
        assert any("Switch to Tools & MCP" in text for text in tab_texts)

    @pytest.mark.asyncio
    @private_profile_test
    async def test_palette_library_skills_command_opens_hidden_starter_route(
        self,
        request,
    ):
        """The mounted Skills palette command bypasses Starter rail filtering."""
        from Tests.UI.app_factory import _build_test_app
        from tldw_chatbook.Library.library_rail_state import LibraryLifecycle
        from tldw_chatbook.Library.library_shell_state import (
            LIBRARY_ROW_BROWSE_SKILLS,
        )
        from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

        # task-31263: the app boots the real splash screen (7s wall-clock)
        # in this factory, and a bare pause loop can spin through all its
        # iterations in less wall time than that under host load -- the
        # setup then flakes with "did not finish initial navigation".
        # Disable the splash for this test and bound the waits by time.
        app = _build_test_app(
            config_overrides={"splash_screen": {"enabled": False}},
        )
        # This checks mounted navigation, not the nonessential boot fleet.
        # Deferred backfills/reconciliation can outlive a short route test
        # and must not start native storage work this factory does not own.
        app._schedule_deferred_startup_work = lambda: None
        # The scheduler starts outside deferred startup and can still be
        # acquiring Windows storage admission after the route workers finish.
        app.scheduler_loop.run = AsyncMock()
        app.app_config["_first_run"] = False
        app.app_config.setdefault("splash_screen", {})["enabled"] = False
        app.app_config.setdefault("library", {}).setdefault("rail_state", {})[
            "lifecycle"
        ] = "starter"
        async with app.run_test(size=(170, 48)) as pilot:
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                await pilot.pause()
                if getattr(app, "_initial_screen_pushed", False):
                    break
            else:
                pytest.fail("test app did not finish initial navigation")
            provider = TabNavigationProvider(screen=app.screen)
            matcher = MagicMock()
            matcher.match.return_value = 1.0
            matcher.highlight.side_effect = lambda text: text
            provider.matcher = MagicMock(return_value=matcher)
            hits = []
            async for hit in provider.search("Library — Skills"):
                hits.append(hit)
            command = next(
                hit for hit in hits if hit.text == "Tab Navigation: Library — Skills"
            )

            command.command()
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                await pilot.pause()
                if isinstance(app.screen, LibraryScreen) and app.screen.query(
                    "#library-skills-canvas"
                ):
                    break
            else:
                pytest.fail("palette command did not mount the Library Skills route")

            screen = app.screen
            assert isinstance(screen, LibraryScreen)
            assert screen._library_lifecycle is LibraryLifecycle.STARTER
            assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_SKILLS
            assert screen.query_one("#library-skills-canvas")
            assert not screen.query(f"#library-row-{LIBRARY_ROW_BROWSE_SKILLS}")
            # The canvas mounts before its finite local-Skills reads finish.
            # Await those owners before run_test cancels their waiters; a cold
            # native storage admission can still be initializing in the thread.
            unfinished = [
                worker
                for worker in app.workers
                if screen in worker.node.ancestors_with_self and not worker.is_finished
            ]
            if unfinished:
                await app.workers.wait_for_complete(unfinished)

        # Cancellation stops Textual waiters before their native callbacks
        # finish. Join this cold-start app's callbacks before profile teardown.
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            await asyncio.get_running_loop().shutdown_default_executor(timeout=30)

    @pytest.mark.asyncio
    @private_profile_test
    async def test_search_uses_destination_labels_without_duplicates(
        self, tab_provider, request
    ):
        """Command palette labels match shell destinations exactly once each."""
        hits = []
        async for hit in tab_provider.search("tab"):
            hits.append(hit)

        texts = [hit.text for hit in hits]

        for label in (
            "Console",
            "Library",
            # F-034: one public name everywhere - the palette command uses
            # the same "Roleplay" label as the nav rail and screen header.
            "Roleplay",
            "Watchlists",
            "Schedules",
            "Workflows",
            # ADR-240: the MCP destination retired into Settings > Tools &
            # MCP; "mcp" rides the labeled Tools & MCP deep-link command
            # plus Settings' alias terms, not a duplicate Settings command.
            "ACP",
            "Lab",
            "Settings",
            "Home",
        ):
            expected_text = f"Tab Navigation: Switch to {label}"
            assert texts.count(expected_text) == 1, expected_text

        assert texts.count("Tab Navigation: Library — Artifacts") == 1
        assert texts.count("Tab Navigation: Switch to Tools & MCP") == 1
        joined_text = "\n".join(texts)
        assert "Tab Navigation: Switch to Chat" not in joined_text
        assert "Tab Navigation: Switch to Skills" not in joined_text
        assert "Character Chat" not in joined_text
        assert "LLM Management" not in joined_text
        assert "Tools & Settings" not in joined_text

    def test_tab_navigation_provider_uses_watchlists_label(self, tab_provider):
        command_text, tab_id, help_text = tab_provider._tab_command(
            TAB_WATCHLISTS_COLLECTIONS
        )

        assert tab_id == TAB_WATCHLISTS_COLLECTIONS
        assert "Watchlists" in command_text
        assert "Watchlists" in help_text
        assert "W+C" not in command_text
        assert "Watchlists+Collections" not in command_text
        assert "Watchlists+Collections" not in help_text

    @pytest.mark.asyncio
    async def test_search_finds_watchlists_by_visible_label(self, tab_provider):
        hits = []
        async for hit in tab_provider.search("Watchlists"):
            hits.append(hit)

        assert any("Watchlists" in hit.text for hit in hits)
        assert all("Watchlists+Collections" not in hit.text for hit in hits)
        assert all("Watchlists+Collections" not in (hit.help or "") for hit in hits)

    @pytest.mark.asyncio
    async def test_search_matches_destination_help_keywords(self, tab_provider):
        class QueryMatcher:
            def __init__(self, query: str):
                self.query = query.lower()

            def match(self, text: str) -> float:
                return 1.0 if self.query in text.lower() else 0.0

            def highlight(self, text: str) -> str:
                return text

        cases = [
            ("Workspaces", "Library"),
            ("flashcards", "Library"),
            ("quizzes", "Library"),
        ]

        for query, expected_label in cases:
            tab_provider.matcher = lambda query_text, _query=query: QueryMatcher(_query)
            hits = []
            async for hit in tab_provider.search(query):
                hits.append(hit)

            assert any(expected_label in hit.text for hit in hits), query

    @pytest.mark.asyncio
    async def test_search_resolves_legacy_alias_to_owning_destination(
        self, tab_provider
    ):
        class QueryMatcher:
            def __init__(self, query: str):
                self.query = query.lower()

            def match(self, text: str) -> float:
                return 1.0 if self.query in text.lower() else 0.0

            def highlight(self, text: str) -> str:
                return text

        # Legacy route names are searchable and land on the destination.
        cases = [
            ("coding", "Tab Navigation: Switch to Console"),
            ("evals", "Tab Navigation: Switch to Lab"),
            ("stts", "Tab Navigation: Switch to Lab"),
            ("models", "Tab Navigation: Switch to Lab"),
            ("logs", "Tab Navigation: Switch to Logs"),
            ("stats", "Tab Navigation: Switch to Settings"),
            ("media", "Tab Navigation: Switch to Library"),
            # ADR-240 / task-35152: the retired MCP routes surface the
            # labeled "Tools & MCP" deep-link command (which lands on
            # Settings' Tools category) alongside the Settings
            # destination's own command (still matched via its alias
            # terms); asserting the deep-link keeps the search truthful
            # about where "tools"/"mcp" actually land.
            ("tools", "Tab Navigation: Switch to Tools & MCP"),
            ("mcp", "Tab Navigation: Switch to Tools & MCP"),
        ]

        for query, expected_text in cases:
            tab_provider.matcher = lambda query_text, _query=query: QueryMatcher(_query)
            hits = []
            async for hit in tab_provider.search(query):
                hits.append(hit)

            assert any(hit.text == expected_text for hit in hits), query

    def test_switch_tab_success(self, tab_provider):
        """Test successful tab switching."""
        tab_provider.switch_tab(TAB_MEDIA)

        tab_provider.app.post_message.assert_called_once()
        message = tab_provider.app.post_message.call_args.args[0]
        assert message.screen_name == TabNavigationProvider.route_for_tab(TAB_MEDIA)
        tab_provider.app.notify.assert_called_once()
        assert "Switched to" in tab_provider.app.notify.call_args.args[0]

    def test_switch_tab_failure(self, tab_provider):
        """Test tab switching with error handling."""
        tab_provider.app.post_message.side_effect = Exception("Tab error")

        tab_provider.switch_tab(TAB_CHAT)

        tab_provider.app.notify.assert_called_once()
        call_args = tab_provider.app.notify.call_args
        # Check that the error message contains the expected text (partial match)
        assert "Failed to switch tab" in call_args[0][0]
        assert "Tab error" in call_args[0][0]  # The exception message is included
        assert call_args[1]["severity"] == "error"

    def test_all_command_palette_tabs_are_navigable(self, tab_provider):
        """Test that all command palette tabs can be routed."""
        assert "notes" not in TabNavigationProvider.command_palette_tab_ids()
        for tab_id in TabNavigationProvider.command_palette_tab_ids():
            tab_provider.app.post_message.reset_mock()
            tab_provider.app.notify.reset_mock()
            tab_provider.switch_tab(tab_id)
            message = tab_provider.app.post_message.call_args.args[0]
            assert message.screen_name == TabNavigationProvider.route_for_tab(tab_id)

    @pytest.mark.parametrize(
        "tab_id",
        [
            TAB_CHAT,
            TAB_CCP,
            TAB_MEDIA,
            TAB_SEARCH,
            TAB_INGEST,
            TAB_TOOLS_SETTINGS,
            TAB_LLM,
            TAB_LOGS,
            TAB_STATS,
            TAB_EVALS,
            TAB_CODING,
        ],
    )
    def test_all_legacy_tabs_switchable(self, tab_provider, tab_id):
        """Test that legacy tabs remain switchable through route aliases."""
        tab_provider.switch_tab(tab_id)
        message = tab_provider.app.post_message.call_args.args[0]
        assert message.screen_name == TabNavigationProvider.route_for_tab(tab_id)


#######################################################################################################################
#
# --- QuickActionsProvider Tests ---


@requires_imports
class TestQuickActionsProvider:
    """Test suite for QuickActionsProvider functionality."""

    @pytest.fixture
    def quick_actions_provider(self, mock_app):
        """Create a QuickActionsProvider instance with mock app."""
        mock_screen = MagicMock()
        mock_screen.app = mock_app
        provider = QuickActionsProvider(screen=mock_screen)
        # Create a mock matcher object
        mock_matcher = MagicMock()
        mock_matcher.match = MagicMock(return_value=1.0)
        mock_matcher.highlight = MagicMock(side_effect=lambda x: x)
        # Set provider.matcher as a callable that returns the matcher object
        provider.matcher = MagicMock(return_value=mock_matcher)
        return provider

    @pytest.mark.asyncio
    async def test_discover_shows_popular_actions(self, quick_actions_provider):
        """Test that discover() shows popular quick actions."""
        hits = []
        async for hit in quick_actions_provider.discover():
            hits.append(hit)

        assert len(hits) == 6  # Includes Report a bug.
        action_names = [hit.text for hit in hits]
        assert any("New Chat" in name for name in action_names)
        assert any("New Note" in name for name in action_names)
        assert any("Search All" in name for name in action_names)
        assert any("Toggle Focus Mode" in name for name in action_names)

    @pytest.mark.asyncio
    async def test_search_shows_all_actions(self, quick_actions_provider):
        """Test that search shows all available quick actions."""
        hits = []
        async for hit in quick_actions_provider.search("quick"):
            hits.append(hit)

        # Seven Quick Actions (Report a bug included) plus the Lab tasks.
        assert len([hit for hit in hits if hit.text.startswith("Lab: ")]) == 7
        assert len(hits) == 14
        action_texts = [hit.text for hit in hits]
        assert any("New Chat Conversation" in text for text in action_texts)
        assert any("Import Media" in text for text in action_texts)
        assert any("Toggle Focus Mode" in text for text in action_texts)

    @pytest.mark.parametrize(
        ("action_id", "route", "context"),
        [
            ("lab_provider", "settings", {"category": "providers-models"}),
            ("lab_endpoint", "llm_management", {"lab_action": "connect"}),
            ("lab_install", "llm_management", {"lab_action": "install"}),
            ("lab_transcribe", "library", None),
            ("lab_dictate", "stts", {"view": "dictation"}),
            ("lab_generate", "stts", {"view": "playground"}),
            ("lab_evals", "evals", {}),
        ],
    )
    def test_lab_actions_only_navigate(
        self, quick_actions_provider, action_id, route, context
    ):
        """No Lab entry may start a download, a recording or a model request."""
        quick_actions_provider.execute_quick_action(action_id)

        app = quick_actions_provider.app
        app.post_message.assert_called_once()
        message = app.post_message.call_args.args[0]
        assert isinstance(message, NavigateToScreen)
        assert message.screen_name == route
        if context is not None:
            assert message.screen_context == context
        app.run_worker.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_excludes_unwired_actions(self, quick_actions_provider):
        """Placebo actions (clear/export chat, refresh db) were removed, not half-wired."""
        hits = []
        async for hit in quick_actions_provider.search("quick"):
            hits.append(hit)

        action_texts = [hit.text for hit in hits]
        assert not any("Clear Current Chat" in text for text in action_texts)
        assert not any("Export Chat" in text for text in action_texts)
        assert not any("Refresh Database" in text for text in action_texts)

    def test_execute_new_chat_action(self, quick_actions_provider):
        """Test new chat action execution."""
        quick_actions_provider.execute_quick_action("new_chat")

        quick_actions_provider.app.post_message.assert_called_once()
        message = quick_actions_provider.app.post_message.call_args.args[0]
        assert isinstance(message, NavigateToScreen)
        assert message.screen_name == TAB_CHAT
        # Said only once Console is open (TASK-48530).
        quick_actions_provider.app.notify.assert_not_called()
        message.report_completion(True)
        quick_actions_provider.app.notify.assert_called_once()
        call_args = quick_actions_provider.app.notify.call_args[0]
        assert "Console" in call_args[0]

    def test_execute_new_note_action(self, quick_actions_provider):
        """Test new note action execution.

        Notes is retired as a standalone tab: "new note" now re-points into
        Library with a notes_create navigation context that lands on the
        in-canvas Create > New note view.
        """
        quick_actions_provider.execute_quick_action("new_note")

        message = quick_actions_provider.app.post_message.call_args.args[0]
        assert message.screen_name == TAB_LIBRARY
        assert message.screen_context == {LIBRARY_NAV_CONTEXT_NOTES_CREATE: True}
        quick_actions_provider.app.notify.assert_called_once()

    def test_execute_search_all_action(self, quick_actions_provider):
        """Search All Content dispatches through the "search" alias (RAG UX
        v2 PR-1, Task 1) into Library's Search/RAG canvas, so the toast must
        say so honestly instead of the retired "Opened Search/RAG" copy.
        """
        quick_actions_provider.execute_quick_action("search_all")

        quick_actions_provider.app.post_message.assert_called_once()
        message = quick_actions_provider.app.post_message.call_args.args[0]
        assert isinstance(message, NavigateToScreen)
        assert message.screen_name == TAB_SEARCH
        quick_actions_provider.app.notify.assert_called_once()
        call_args = quick_actions_provider.app.notify.call_args[0]
        assert call_args[0] == "Opened Library Search/RAG"

    def test_execute_action_failure(self, quick_actions_provider):
        """Test quick action execution with error handling."""
        quick_actions_provider.app.post_message.side_effect = Exception("Action error")

        quick_actions_provider.execute_quick_action("new_chat")

        quick_actions_provider.app.notify.assert_called_once()
        call_args = quick_actions_provider.app.notify.call_args
        # Check that the error message contains the expected text (partial match)
        assert "Failed to execute quick action" in call_args[0][0]
        assert "Action error" in call_args[0][0]  # The exception message is included
        assert call_args[1]["severity"] == "error"


#######################################################################################################################
#
# --- SettingsProvider Tests ---


@requires_imports
class TestSettingsProvider:
    """Test suite for SettingsProvider functionality."""

    @pytest.fixture
    def settings_provider(self, mock_app):
        """Create a SettingsProvider instance with mock app."""
        mock_screen = MagicMock()
        mock_screen.app = mock_app
        provider = SettingsProvider(screen=mock_screen)
        # Create a mock matcher object
        mock_matcher = MagicMock()
        mock_matcher.match = MagicMock(return_value=1.0)
        mock_matcher.highlight = MagicMock(side_effect=lambda x: x)
        # Set provider.matcher as a callable that returns the matcher object
        provider.matcher = MagicMock(return_value=mock_matcher)
        return provider

    @pytest.mark.asyncio
    async def test_discover_shows_popular_settings(self, settings_provider):
        """Test that discover() shows popular settings commands."""
        hits = []
        async for hit in settings_provider.discover():
            hits.append(hit)

        assert {hit.text for hit in hits} == {
            "Settings & Preferences: Backup & Restore",
            "Settings & Preferences: Open Settings Tab",
            "Settings & Preferences: Open Config File",
            "Settings & Preferences: Show Database Stats",
        }

    def test_open_settings_tab(self, settings_provider):
        """Test opening settings tab."""
        settings_provider.handle_setting("open_settings")

        settings_provider.app.post_message.assert_called_once()
        message = settings_provider.app.post_message.call_args.args[0]
        assert isinstance(message, NavigateToScreen)
        assert message.screen_name == TAB_SETTINGS
        settings_provider.app.notify.assert_called_once()

    def test_show_config_path(self, settings_provider):
        """Test showing config file path."""
        with patch("tldw_chatbook.config.DEFAULT_CONFIG_PATH", "/test/config.toml"):
            settings_provider.handle_setting("open_config")

            settings_provider.app.notify.assert_called_once()
            call_args = settings_provider.app.notify.call_args[0]
            assert "Config file location" in call_args[0]

    def test_db_stats_navigates_to_stats_screen(self, settings_provider):
        """Show Database Stats routes to the live statistics screen."""
        settings_provider.handle_setting("db_stats")

        settings_provider.app.post_message.assert_called_once()
        message = settings_provider.app.post_message.call_args.args[0]
        assert isinstance(message, NavigateToScreen)
        assert message.screen_name == TAB_STATS
        settings_provider.app.notify.assert_called_once()

    @pytest.mark.asyncio
    async def test_search_excludes_unwired_settings(self, settings_provider):
        """Notify-only settings commands (temperature, streaming, reload, reset) were removed."""
        hits = []
        async for hit in settings_provider.search("settings"):
            hits.append(hit)

        setting_texts = [hit.text for hit in hits]
        assert not any("Temperature" in text for text in setting_texts)
        assert not any("Streaming" in text for text in setting_texts)
        assert not any("Reload" in text for text in setting_texts)
        assert not any("Reset" in text for text in setting_texts)


#######################################################################################################################
#
# --- MediaProvider / CharacterProvider / DeveloperProvider Tests ---


@requires_imports
class TestMediaProvider:
    """Test suite for MediaProvider functionality."""

    @pytest.fixture
    def media_provider(self, mock_app):
        """Create a MediaProvider instance with mock app."""
        mock_screen = MagicMock()
        mock_screen.app = mock_app
        provider = MediaProvider(screen=mock_screen)
        mock_matcher = MagicMock()
        mock_matcher.match = MagicMock(return_value=1.0)
        mock_matcher.highlight = MagicMock(side_effect=lambda x: x)
        provider.matcher = MagicMock(return_value=mock_matcher)
        return provider

    @pytest.mark.asyncio
    async def test_search_shows_only_wired_actions(self, media_provider):
        """Media palette only lists commands that navigate somewhere real."""
        hits = []
        async for hit in media_provider.search("media"):
            hits.append(hit)

        assert len(hits) == 3
        media_texts = [hit.text for hit in hits]
        assert any("Open Media Library" in text for text in media_texts)
        assert any("Import New Media" in text for text in media_texts)
        assert any("Search Transcripts" in text for text in media_texts)
        # Placebo commands were deleted rather than half-wired.
        assert not any("Recent Media" in text for text in media_texts)
        assert not any("Refresh" in text for text in media_texts)
        assert not any("Export" in text for text in media_texts)

    def test_open_media_navigates(self, media_provider):
        media_provider.handle_media_action("open_media")

        message = media_provider.app.post_message.call_args.args[0]
        assert isinstance(message, NavigateToScreen)
        assert message.screen_name == TAB_MEDIA

    @pytest.mark.asyncio
    async def test_import_new_media_hit_opens_library_import(self, media_provider):
        hits = [hit async for hit in media_provider.search("Import New Media")]
        command = next(hit for hit in hits if "Import New Media" in hit.text)
        command.command()

        message = media_provider.app.post_message.call_args.args[0]
        assert message.screen_name == TAB_LIBRARY
        assert message.screen_context == {LIBRARY_NAV_CONTEXT_INGEST: True}

    def test_search_transcripts_navigates(self, media_provider):
        """Search Transcripts dispatches through the "search" alias (RAG UX
        v2 PR-1, Task 1) into Library's Search/RAG canvas, matching Search
        All Content's honest toast copy.
        """
        media_provider.handle_media_action("search_transcripts")

        message = media_provider.app.post_message.call_args.args[0]
        assert isinstance(message, NavigateToScreen)
        assert message.screen_name == TAB_SEARCH
        media_provider.app.notify.assert_called_once()
        call_args = media_provider.app.notify.call_args[0]
        assert call_args[0] == "Opened Library Search/RAG for transcript search"


@requires_imports
class TestLibraryIngestProvider:
    """Test suite for the Library ingest command palette provider."""

    @pytest.fixture
    def library_ingest_provider(self, mock_app):
        """Create a LibraryIngestProvider instance with a mock app."""
        mock_screen = MagicMock()
        mock_screen.app = mock_app
        provider = LibraryIngestProvider(screen=mock_screen)
        mock_matcher = MagicMock()
        mock_matcher.match = MagicMock(return_value=1.0)
        mock_matcher.highlight = MagicMock(side_effect=lambda text: text)
        provider.matcher = MagicMock(return_value=mock_matcher)
        return provider

    @pytest.mark.asyncio
    async def test_search_yields_each_matching_library_command(
        self, library_ingest_provider
    ):
        """The all-matching test matcher exposes Import and Chunking Lab once."""
        hits = []
        async for hit in library_ingest_provider.search("ingest"):
            hits.append(hit)

        assert [hit.text for hit in hits] == [
            "Library: Chunking Lab",
            "Library: Import…",
        ]
        assert "Open Library" in hits[1].help
        assert hits[0].command.args == ("open_chunking_lab",)
        assert hits[1].command.args == ("open_library_ingest",)

    @pytest.mark.asyncio
    async def test_discover_includes_library_ingest(self, library_ingest_provider):
        """discover() includes the Library ingest command."""
        hits = []
        async for hit in library_ingest_provider.discover():
            hits.append(hit)

        assert [hit.text for hit in hits] == [
            "Library: Chunking Lab",
            "Library: Import…",
        ]

    @pytest.mark.asyncio
    async def test_search_unmatched_query_returns_no_hits(
        self, library_ingest_provider
    ):
        """A query that does not match the command returns no hits."""
        library_ingest_provider.matcher = MagicMock(
            return_value=MagicMock(
                match=MagicMock(return_value=0.0), highlight=lambda text: text
            )
        )
        hits = []
        async for hit in library_ingest_provider.search("xyz"):
            hits.append(hit)

        assert len(hits) == 0

    def test_open_library_ingest_navigates_to_library_with_context(
        self, library_ingest_provider
    ):
        """The callback routes to the Library screen with the ingest context."""
        library_ingest_provider.handle_library_ingest_action("open_library_ingest")

        message = library_ingest_provider.app.post_message.call_args.args[0]
        assert isinstance(message, NavigateToScreen)
        assert message.screen_name == TAB_LIBRARY
        assert message.screen_context == {LIBRARY_NAV_CONTEXT_INGEST: True}
        library_ingest_provider.app.notify.assert_called_once()

    def test_unknown_action_id_does_not_post_navigation(self, library_ingest_provider):
        """An unknown action id is handled safely and posts no navigation."""
        library_ingest_provider.handle_library_ingest_action("unknown_action")

        library_ingest_provider.app.post_message.assert_not_called()
        library_ingest_provider.app.notify.assert_not_called()

    def test_handle_action_failure_notifies_error(self, library_ingest_provider):
        """A navigation failure is surfaced as an error notification."""
        library_ingest_provider.app.post_message.side_effect = Exception("nav error")

        library_ingest_provider.handle_library_ingest_action("open_library_ingest")

        library_ingest_provider.app.notify.assert_called_once()
        call_args = library_ingest_provider.app.notify.call_args
        assert call_args[1]["severity"] == "error"
        assert "Failed to open Library import" in call_args[0][0]
        assert "nav error" in call_args[0][0]


@requires_imports
class TestCharacterProvider:
    """Test suite for CharacterProvider functionality."""

    @pytest.fixture
    def character_provider(self, mock_app):
        """Create a CharacterProvider instance with mock app."""
        mock_screen = MagicMock()
        mock_screen.app = mock_app
        provider = CharacterProvider(screen=mock_screen)
        mock_matcher = MagicMock()
        mock_matcher.match = MagicMock(return_value=1.0)
        mock_matcher.highlight = MagicMock(side_effect=lambda x: x)
        provider.matcher = MagicMock(return_value=mock_matcher)
        return provider

    @pytest.mark.asyncio
    async def test_search_excludes_unwired_character_actions(self, character_provider):
        """Character commands needing in-screen state (edit/delete/import/export) were removed."""
        hits = []
        async for hit in character_provider.search("character"):
            hits.append(hit)

        assert len(hits) == 3
        character_texts = [hit.text for hit in hits]
        assert not any("Edit" in text for text in character_texts)
        assert not any("Delete" in text for text in character_texts)
        assert not any("Import" in text for text in character_texts)
        assert not any("Export" in text for text in character_texts)
        assert not any("Switch Character" in text for text in character_texts)


@requires_imports
class TestDeveloperProvider:
    """Test suite for DeveloperProvider functionality."""

    @pytest.fixture
    def developer_provider(self, mock_app):
        """Create a DeveloperProvider instance with mock app."""
        mock_screen = MagicMock()
        mock_screen.app = mock_app
        provider = DeveloperProvider(screen=mock_screen)
        mock_matcher = MagicMock()
        mock_matcher.match = MagicMock(return_value=1.0)
        mock_matcher.highlight = MagicMock(side_effect=lambda x: x)
        provider.matcher = MagicMock(return_value=mock_matcher)
        return provider

    @pytest.mark.asyncio
    async def test_search_shows_only_wired_actions(self, developer_provider):
        """Developer palette only lists live commands."""
        hits = []
        async for hit in developer_provider.search("debug"):
            hits.append(hit)

        assert len(hits) == 3
        dev_texts = [hit.text for hit in hits]
        assert not any("Clear Cache" in text for text in dev_texts)
        assert not any("Debug Mode" in text for text in dev_texts)
        assert not any("Memory Usage" in text for text in dev_texts)
        assert not any("Integrity" in text for text in dev_texts)
        assert not any("Export Debug" in text for text in dev_texts)

    def test_show_keybindings_pushes_generated_panel(self, developer_provider):
        """Show Keybindings opens a panel generated from the app's BINDINGS."""
        from textual.binding import Binding
        from tldw_chatbook.UI.Workbench.help import WorkbenchHelpPanel

        developer_provider.app.BINDINGS = [
            Binding("ctrl+q", "quit", "Quit App", show=True),
            Binding("ctrl+p", "command_palette", "Palette Menu", show=True),
        ]
        developer_provider.handle_dev_action("show_keys")

        developer_provider.app.push_screen.assert_called_once()
        panel = developer_provider.app.push_screen.call_args.args[0]
        assert isinstance(panel, WorkbenchHelpPanel)
        assert panel.state.title == "App Keybindings"
        assert ("ctrl+q", "Quit App") in panel.state.shortcuts
        assert ("ctrl+p", "Palette Menu") in panel.state.shortcuts
        rendered = panel.state.render_text()
        assert "ctrl+q" in rendered
        assert "Quit App" in rendered


#######################################################################################################################
#
# --- Integration Tests ---


@requires_imports
class TestCommandPaletteIntegration:
    """Integration tests for command palette providers."""

    def test_all_providers_have_required_methods(self):
        """Test that all providers implement required methods."""
        providers = ALL_PROVIDERS

        # Create mock screen for provider initialization
        mock_screen = MagicMock()
        mock_screen.app = MagicMock()

        for provider_class in providers:
            provider = provider_class(screen=mock_screen)

            # Check required async methods
            assert hasattr(provider, "search")
            assert hasattr(provider, "discover")

            # Check methods are callable
            # Check if the provider has the correct methods
            assert callable(
                provider.search
            ), f"{provider_class.__name__}.search is not callable"
            assert callable(
                provider.discover
            ), f"{provider_class.__name__}.discover is not callable"

    @pytest.mark.asyncio
    async def test_provider_discovery_matches_textual_contract(self, mock_app):
        """Providers either return Hits or inherit optional discovery."""
        mock_screen = MagicMock()
        mock_screen.app = mock_app

        providers = [
            ProviderClass(screen=mock_screen) for ProviderClass in ALL_PROVIDERS
        ]

        for provider in providers:
            # provider.app is accessed via provider.screen.app, no need to set directly
            # Create a mock matcher object
            mock_matcher = MagicMock()
            mock_matcher.match = MagicMock(return_value=1.0)
            mock_matcher.highlight = MagicMock(side_effect=lambda x: x)
            # Set provider.matcher as a callable that returns the matcher object
            provider.matcher = MagicMock(return_value=mock_matcher)

            hits = []
            async for hit in provider.discover():
                hits.append(hit)

            if type(provider).discover is Provider.discover:
                assert hits == [NotImplemented]
                continue

            assert (
                len(hits) > 0
            ), f"{provider.__class__.__name__} should return at least one hit"

            for hit in hits:
                assert isinstance(hit, Hit), "All items should be Hit objects"
                assert hasattr(hit, "text"), "Hit should have text attribute"
                assert hasattr(hit, "help"), "Hit should have help attribute"

    @pytest.mark.asyncio
    async def test_palette_offers_no_llm_provider_management_entries(self, mock_app):
        """TASK-33001.6: providers are switched in the model picker, not here."""
        mock_screen = MagicMock()
        mock_screen.app = mock_app
        texts = []
        for provider_class in ALL_PROVIDERS:
            provider = provider_class(screen=mock_screen)
            matcher = MagicMock()
            matcher.match = MagicMock(return_value=1.0)
            matcher.highlight = MagicMock(side_effect=lambda x: x)
            provider.matcher = MagicMock(return_value=matcher)
            texts += [
                str(hit.text)
                async for hit in provider.discover()
                if isinstance(hit, Hit)
            ]
            for query in ("llm provider", "switch to", "current provider"):
                texts += [str(hit.text) async for hit in provider.search(query)]

        assert [text for text in texts if "LLM Provider Management" in text] == []

    @pytest.mark.asyncio
    async def test_search_consistency_across_providers(self, mock_app):
        """Test that search behaves consistently across providers."""
        mock_screen = MagicMock()
        mock_screen.app = mock_app

        providers = [
            ProviderClass(screen=mock_screen) for ProviderClass in ALL_PROVIDERS
        ]

        test_queries = ["test", "switch", "open", "new"]

        for provider in providers:
            # provider.app is accessed via provider.screen.app, no need to set directly
            # Create a mock matcher object
            mock_matcher = MagicMock()
            mock_matcher.match = MagicMock(return_value=1.0)
            mock_matcher.highlight = MagicMock(side_effect=lambda x: x)
            # Set provider.matcher as a callable that returns the matcher object
            provider.matcher = MagicMock(return_value=mock_matcher)

            for query in test_queries:
                hits = []
                async for hit in provider.search(query):
                    hits.append(hit)

                # Each provider should handle search gracefully
                # (may return 0 or more hits, but shouldn't error)
                assert isinstance(
                    hits, list
                ), f"{provider.__class__.__name__} search should return list-like results"

    def test_provider_error_handling(self, mock_app):
        """Test that providers handle errors gracefully."""
        mock_screen = MagicMock()
        mock_screen.app = mock_app

        providers = [
            (ThemeProvider(screen=mock_screen), "switch_theme", ["test-theme"]),
            (TabNavigationProvider(screen=mock_screen), "switch_tab", [TAB_CHAT]),
            (
                QuickActionsProvider(screen=mock_screen),
                "execute_quick_action",
                ["new_chat"],
            ),
            (SettingsProvider(screen=mock_screen), "handle_setting", ["open_settings"]),
            (
                LibraryIngestProvider(screen=mock_screen),
                "handle_library_ingest_action",
                ["open_library_ingest"],
            ),
        ]

        for provider, method_name, args in providers:
            # Access app through provider.app property (which comes from screen.app)
            # Don't try to set provider.app as it's a read-only property

            # Mock app to raise exception based on the method being tested
            if method_name in (
                "switch_tab",
                "execute_quick_action",
                "handle_library_ingest_action",
            ):
                provider.app.post_message.side_effect = Exception("Test error")
            elif method_name == "switch_theme":
                # This method sets theme
                type(provider.app).theme = PropertyMock(
                    side_effect=Exception("Test error")
                )

            # Method should not raise exception
            method = getattr(provider, method_name)
            try:
                method(*args)
            except Exception as e:
                pytest.fail(
                    f"{provider.__class__.__name__}.{method_name} should handle errors gracefully, but raised: {e}"
                )

            # Should call notify with error
            provider.app.notify.assert_called()
            call_args = provider.app.notify.call_args
            assert (
                call_args[1].get("severity") == "error"
            ), f"Expected error severity for {provider.__class__.__name__}.{method_name}"
            assert "Failed" in call_args[0][0] or "error" in call_args[0][0].lower()


#######################################################################################################################
#
# --- Performance Tests ---


@requires_imports
class TestCommandPalettePerformance:
    """Performance-related tests for command palette providers."""

    @pytest.mark.asyncio
    async def test_discover_performance(self, mock_app):
        """Test that discover() methods complete quickly."""
        import time

        mock_screen = MagicMock()
        mock_screen.app = mock_app

        providers = [
            ProviderClass(screen=mock_screen) for ProviderClass in ALL_PROVIDERS
        ]

        for provider in providers:
            # provider.app is accessed via provider.screen.app, no need to set directly
            # Create a mock matcher object
            mock_matcher = MagicMock()
            mock_matcher.match = MagicMock(return_value=1.0)
            mock_matcher.highlight = MagicMock(side_effect=lambda x: x)
            # Set provider.matcher as a callable that returns the matcher object
            provider.matcher = MagicMock(return_value=mock_matcher)

            start_time = time.time()
            hits = []
            async for hit in provider.discover():
                hits.append(hit)
            end_time = time.time()

            # Discover should complete in under 100ms
            assert (
                end_time - start_time
            ) < 0.1, f"{provider.__class__.__name__}.discover() took too long"

    @pytest.mark.asyncio
    async def test_search_performance(self, mock_app):
        """Test that search() methods complete quickly."""
        import time

        mock_screen = MagicMock()
        mock_screen.app = mock_app

        providers = [
            ProviderClass(screen=mock_screen) for ProviderClass in ALL_PROVIDERS
        ]

        for provider in providers:
            # provider.app is accessed via provider.screen.app, no need to set directly
            # Create a mock matcher object
            mock_matcher = MagicMock()
            mock_matcher.match = MagicMock(return_value=1.0)
            mock_matcher.highlight = MagicMock(side_effect=lambda x: x)
            # Set provider.matcher as a callable that returns the matcher object
            provider.matcher = MagicMock(return_value=mock_matcher)

            start_time = time.time()
            hits = []
            async for hit in provider.search("test query"):
                hits.append(hit)
            end_time = time.time()

            # Search should complete in under 100ms
            assert (
                end_time - start_time
            ) < 0.1, f"{provider.__class__.__name__}.search() took too long"


#######################################################################################################################
#
# --- Helper Functions for Testing ---


def extract_hit_texts(hits: List[Hit]) -> List[str]:
    """Helper function to extract text from Hit objects."""
    return [hit.text for hit in hits]


def assert_hit_contains_text(hits: List[Hit], expected_text: str):
    """Helper function to assert that hits contain expected text."""
    hit_texts = extract_hit_texts(hits)
    assert any(
        expected_text in text for text in hit_texts
    ), f"Expected '{expected_text}' in hits: {hit_texts}"


# End of test_command_palette_providers.py


@requires_imports
@pytest.mark.asyncio
async def test_palette_theme_hit_shows_a_markup_name_literally():
    """R28: a saved theme named ``x[/]`` must not raise MarkupError in the
    palette (its display and help both parse markup)."""
    from textual.content import Content
    from textual.fuzzy import Matcher

    app = MagicMock()
    app.available_themes = {"x[/]": object()}
    screen = MagicMock()
    screen.app = app
    provider = ThemeProvider(screen=screen)
    provider.matcher = lambda query: Matcher(query)
    hits = [hit async for hit in provider.search("theme")]
    shown = [
        hit
        for hit in hits
        if "X[/]" in str(getattr(hit.match_display, "plain", hit.match_display))
    ]
    assert shown
    for hit in shown:
        assert Content.from_markup(hit.help).plain == "Change theme to x[/]"
