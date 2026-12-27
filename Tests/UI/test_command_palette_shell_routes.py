from Tests.private_profile import private_profile_test
from tldw_chatbook.app import TabNavigationProvider
from tldw_chatbook.Constants import (
    ALL_TABS,
    TAB_CCP,
    TAB_CHATBOOKS,
    TAB_CODING,
    TAB_EVALS,
    TAB_INGEST,
    TAB_LLM,
    TAB_LOGS,
    TAB_MCP,
    TAB_MEDIA,
    TAB_RESEARCH,
    TAB_SEARCH,
    TAB_SETTINGS,
    TAB_STATS,
    TAB_STTS,
    TAB_STUDY,
    TAB_SUBSCRIPTIONS,
    TAB_TOOLS_SETTINGS,
    TAB_WRITING,
)


def test_chunking_lab_is_a_separate_library_tool_command():
    from tldw_chatbook.app import LibraryIngestProvider

    assert any(
        command[1] == "open_chunking_lab" for command in LibraryIngestProvider.COMMANDS
    )
    assert "chunking_lab" not in TabNavigationProvider.command_palette_tab_ids()


def test_tab_navigation_provider_routes_settings_and_mcp_separately():
    assert TabNavigationProvider.route_for_tab(TAB_SETTINGS) == "settings"
    assert TabNavigationProvider.route_for_tab(TAB_MCP) == "mcp"
    assert TabNavigationProvider.route_for_tab(TAB_TOOLS_SETTINGS) == "mcp"
    assert TabNavigationProvider.route_for_tab("llm") == TAB_LLM


def test_tab_navigation_provider_includes_settings_and_mcp_shell_commands():
    tab_ids = TabNavigationProvider.navigation_tab_ids()

    assert TAB_SETTINGS in tab_ids
    # ADR-240: the MCP destination retired into Settings > Tools & MCP; the
    # legacy route ids are no longer navigation tabs.
    assert TAB_MCP not in tab_ids
    assert TAB_TOOLS_SETTINGS not in tab_ids


@private_profile_test
def test_command_palette_has_one_entry_per_shell_destination(request):
    from tldw_chatbook.UI.Navigation.shell_destinations import SHELL_DESTINATION_ORDER

    command_tab_ids = TabNavigationProvider.command_palette_tab_ids()

    # One labeled palette command per destination; nothing else.
    assert command_tab_ids == TabNavigationProvider.navigation_tab_ids()
    # Plugins, Kanban, Writing (ADR-376), and Calendar (ADR-386) append destinations after ADR-240 retired MCP.
    assert len(command_tab_ids) == len(SHELL_DESTINATION_ORDER) == 17

    # Legacy route ids are aliases, not separate labeled commands.
    legacy_tab_ids = set(ALL_TABS) - set(command_tab_ids)
    assert legacy_tab_ids
    assert not (legacy_tab_ids & set(command_tab_ids))
    assert "notes" not in command_tab_ids


@private_profile_test
def test_legacy_routes_are_searchable_alias_terms_on_their_destination(request):
    from tldw_chatbook.UI.Navigation.shell_destinations import get_shell_destination

    alias_terms = {
        destination_id: set(
            TabNavigationProvider._destination_alias_terms(
                get_shell_destination(destination_id)
            )
        )
        for destination_id in (
            "console",
            "library",
            "research",
            "personas",
            "watchlists_collections",
            "lab",
            "settings",
            "writing",
        )
    }

    assert {"coding", "Coding"} <= alias_terms["console"]
    assert {"media", "Media", "search", "Search", "study", "Study"} <= alias_terms[
        "library"
    ]
    assert {"ingest", "Ingest"} <= alias_terms["library"]
    assert "writing" not in alias_terms["library"]
    assert {
        "writing",
        "Writing",
        "manuscript",
        "chapters",
        "scenes",
        "prose",
    } <= alias_terms["writing"]
    assert "research" not in alias_terms["library"]
    assert {
        "research",
        "Research",
        "research_workspace",
        "research workspace",
        "research runs",
        "research sessions",
        "deep research",
        "notebook",
    } <= alias_terms["research"]
    # Upstream retirements adopted on rebase: prompts and skills fold into Library.
    assert {"prompts", "skills"} <= alias_terms["library"]
    assert {
        "ccp",
        "conversations_characters_prompts",
        "characters",
        "roleplay",
        "assistant profiles",
        "AI personas",
    } <= alias_terms["personas"]
    assert (
        "Roleplay" in alias_terms["personas"]
    )  # TAB_CCP display label, deduped to one command
    # F-034: "Roleplay" is the one public name; the retired long form no
    # longer rents a search term either.
    assert "Roleplay & Chat Dictionaries" not in alias_terms["personas"]
    assert (
        "personas" in alias_terms["personas"]
    )  # still searchable via id/primary_route
    assert {"subscriptions", "subscription", "Subscriptions"} <= alias_terms[
        "watchlists_collections"
    ]
    # ADR-240: the MCP destination's route identity moved onto Settings as
    # palette alias terms.
    assert {"tools", "mcp", "tool settings"} <= alias_terms["settings"]
    assert {"chatbooks", "Chatbooks"} <= alias_terms["library"]
    assert {
        "llm_management",
        "Models",
        "stts",
        "Speech",
        "evals",
        "Evals",
    } <= alias_terms["lab"]
    # "logs" is a top-level destination again, so it is no longer a Settings alias.
    assert {"stats", "Stats"} <= alias_terms["settings"]
    assert "logs" not in alias_terms["settings"]


def test_legacy_tab_ids_still_switch_through_route_aliases():
    # switch_tab()/route_for_tab() keeps legacy tab ids navigable even though
    # they no longer appear as separate palette commands.
    representative_direct_tabs = [
        TAB_CCP,
        TAB_LLM,
        TAB_MEDIA,
        TAB_SEARCH,
        TAB_INGEST,
        TAB_SUBSCRIPTIONS,
        TAB_CHATBOOKS,
        TAB_STTS,
        TAB_EVALS,
        TAB_STUDY,
        TAB_CODING,
        TAB_LOGS,
        TAB_STATS,
        TAB_WRITING,
        TAB_RESEARCH,
    ]

    for tab_id in representative_direct_tabs:
        assert TabNavigationProvider.route_for_tab(tab_id) == tab_id
    assert TabNavigationProvider.route_for_tab(TAB_TOOLS_SETTINGS) == "mcp"
    assert TabNavigationProvider.route_for_tab("llm") == TAB_LLM


def test_tab_navigation_provider_copy_uses_shell_vocabulary():
    assert "global preferences" in TabNavigationProvider.TAB_HELP_TEXT[TAB_SETTINGS]
    # task-35152: the retired MCP routes describe their real landing
    # (Settings > Tools & MCP), not a standalone MCP destination.
    assert "Tools & MCP" in TabNavigationProvider.TAB_HELP_TEXT[TAB_MCP]
    assert "Tools & MCP" in TabNavigationProvider.TAB_HELP_TEXT[TAB_TOOLS_SETTINGS]
    # RAG UX v2 PR-1, Task 2: the retired standalone Search screen means this
    # copy must say where "search" actually lands now.
    assert "Library" in TabNavigationProvider.TAB_HELP_TEXT[TAB_SEARCH]


def test_palette_offers_tools_and_mcp_deeplink_command():
    """task-35152 / ADR-240: the retired MCP destination keeps its
    popular-row slot, but under its own label -- a second "Switch to
    Settings" beside the Settings destination's own helped nobody. The
    entry posts the legacy "mcp" route, which
    ``LEGACY_ROUTE_NAV_CONTEXTS`` lands on Settings' Tools category."""
    commands = TabNavigationProvider.FOLDED_ROUTE_COMMANDS
    routes = [route for route, _, _ in commands]
    assert TAB_MCP in routes
    mcp_command = next(item for item in commands if item[0] == TAB_MCP)
    assert mcp_command[1] == "Tab Navigation: Switch to Tools & MCP"
    assert "Tools & MCP" in mcp_command[2]
    # Routing is unchanged: the route must pass through unaliased so the
    # legacy deep-link map ({"category": "tools"}) handles it.
    assert TabNavigationProvider.route_for_tab(TAB_MCP) == "mcp"


def test_palette_offers_library_skills_deeplink_command():
    """task-423: typing "skills" only fuzzy-matched the generic Library
    command, which lands on generic Library. A labeled deep-link command
    posts the legacy "skills" route, which
    ``_LEGACY_ROUTE_LIBRARY_NAV_CONTEXT`` already lands on the Skills rail
    row (covered by ``test_screen_navigation``'s deep-link test)."""
    commands = TabNavigationProvider.FOLDED_ROUTE_COMMANDS
    routes = [route for route, _, _ in commands]
    assert "skills" in routes
    skills_command = next(item for item in commands if item[0] == "skills")
    assert "Skills" in skills_command[1]
    # The route must pass through unaliased so the legacy deep-link map
    # (and not a generic Library navigation) handles it.
    assert TabNavigationProvider.route_for_tab("skills") == "skills"


def test_library_and_skills_palette_entries_are_distinguishable():
    from tldw_chatbook.app import TabNavigationProvider

    subroutes = TabNavigationProvider.FOLDED_ROUTE_COMMANDS
    skills = next(item for item in subroutes if item[0] == "skills")
    # The skills deep-link command text must be distinct from the generic
    # "Library" destination command so a first-time user can tell them apart.
    assert "Skills" in skills[1]
    assert skills[1] != "Library"
