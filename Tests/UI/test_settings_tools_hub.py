"""Settings hosts the MCP workbench as the Tools & MCP category."""

import re
import time
from typing import ClassVar

import pytest
from textual.widgets import Button

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from Tests.private_profile import private_profile_test
from Tests.UI.test_mcp_workbench import PermissionsHubService
from Tests.UI.test_settings_configuration_hub import (
    DestinationHarness,
    _active_destination_screen,
    _build_test_app,
    _open_settings_category,
)
from Tests.UI.test_settings_tool_profiles import _profile
from tldw_chatbook.Agents import builtin_tool_gate
from tldw_chatbook.MCP.permission_store import MCPPermissionStore
from tldw_chatbook.Tool_Packs.service import ToolProfileListing
from tldw_chatbook.UI.MCP_Modules.mcp_workbench import MCPWorkbench
from tldw_chatbook.UI.Navigation.screen_registry import (
    registered_screen_aliases,
    resolve_screen_route,
)
from tldw_chatbook.state.settings_config_models import SettingsCategoryId
from tldw_chatbook.UI.Screens.settings_screen import (
    SETTINGS_OVERVIEW_BOUNDARY_ROWS,
    SettingsScreen,
)
from tldw_chatbook.UI.Screens.settings_tools_hub import (
    TOOLS_HUB_CATEGORY_SUMMARY,
    ToolsHubPanel,
)
from tldw_chatbook.Widgets.Settings_Widgets.tool_profiles_panel import (
    ToolProfilesPanel,
)


class _PanelHarnessApp(ConsolidatedCSSApp):
    """Mounts one ToolsHubPanel the way DestinationHarness mounts screens."""

    def __init__(self, initial_view_state=None):
        super().__init__()
        self.app_instance = type("AppInstanceStub", (), {"unified_mcp_service": None})()
        self._initial_view_state = initial_view_state

    def compose(self):
        yield ToolsHubPanel(
            self.app_instance,
            initial_view_state=self._initial_view_state,
            id="settings-tools-hub",
        )


class _ToolProfilesHarness(ConsolidatedCSSApp):
    def __init__(self, panel: ToolProfilesPanel) -> None:
        super().__init__()
        self.panel = panel

    def compose(self):
        yield self.panel


def test_tools_category_id_exists_and_mcp_defaults_retired():
    assert SettingsCategoryId.TOOLS.value == "tools"
    with pytest.raises(AttributeError):
        _ = SettingsCategoryId.MCP_DEFAULTS


_SETTINGS_PLACE = re.compile(r"Settings [▸>] ")
#: A title ends the text, meets punctuation, or leads to a place inside it
#: ("Settings ▸ Tools & MCP ▸ Servers"): "Tools & MCP Servers" is not the
#: category "Tools & MCP".
_TITLE_END = r"(?=$|[.,;:)!?]| ▸ )"
_NAMED_SCREEN = re.compile(r"\bthe ([A-Z][\w&]*(?: [A-Z][\w&]*)*) screen\b")


def _unregistered_destinations(text: str, category_titles: list[str]) -> list[str]:
    """The places ``text`` sends a user that the app cannot open.

    "Settings ▸ <X>" (or "Settings > <X>") needs a Settings category whose
    whole title is X. "the <X> screen"
    needs a route ``resolve_screen_route`` finds, reached other than through
    ``_SCREEN_ALIASES``: an alias is a retired screen's redirect ("mcp"
    has been one since ADR-240), so a name only an alias resolves names a
    screen that is gone.
    """
    missing = []
    for match in _SETTINGS_PLACE.finditer(text):
        rest = text[match.end() :]
        if not any(
            re.match(re.escape(title) + _TITLE_END, rest) for title in category_titles
        ):
            missing.append(match.group(0) + rest)
    aliases = registered_screen_aliases()
    for name in _NAMED_SCREEN.findall(text):
        route_id = name.lower().replace(" ", "_")
        if route_id in aliases or resolve_screen_route(route_id) is None:
            missing.append(f"the {name} screen")
    return missing


@pytest.mark.bootstrap_profile
def test_overview_rows_and_tools_badge_name_only_registered_destinations():
    """TASK-35647: task-35150 retired the MCP screen into Settings ▸ Tools &
    MCP, but the Overview still sent users to "the MCP screen", and the Tools
    & MCP State banner said "Read-only here" beside a category list that
    says "Immediate actions"."""
    screen = SettingsScreen(_build_test_app())
    titles = [summary.title for summary in screen._category_summaries()]
    # The scan catches what this task replaced, so it cannot pass vacuously.
    assert _unregistered_destinations(
        "MCP: tool servers are managed on the MCP screen", titles
    ) == ["the MCP screen"]
    for made_up in ("open Settings ▸ MCP Servers", "Settings ▸ Tools & MCP Servers"):
        assert _unregistered_destinations(made_up, titles) == [
            made_up.removeprefix("open ")
        ]
    assert _unregistered_destinations("in Settings > Workspace; then", titles) == [
        "Settings > Workspace; then"
    ]

    badge = screen._persistence_badge(SettingsCategoryId.TOOLS)
    # Every row the Overview renders: the boundary rows with the Recovery row
    # (its card and help), and the Scope Inspector's rows (review of #35647).
    rows = [
        *screen._overview_ownership_rows(),
        *screen._inspector_guidance(SettingsCategoryId.OVERVIEW),
    ]
    assert {label for label, _value in rows} >= {"Recovery", "Boundary"}
    for label, value in rows:
        row = f"{label}: {value}"
        assert _unregistered_destinations(row, titles) == [], row
    assert _unregistered_destinations(badge, titles) == [], badge
    assert "Settings ▸ Tools & MCP" in dict(SETTINGS_OVERVIEW_BOUNDARY_ROWS)["MCP"]
    boundary = dict(screen._inspector_guidance(SettingsCategoryId.OVERVIEW))["Boundary"]
    assert "Settings ▸ Tools & MCP" in boundary, boundary

    # One definition: the category list's summary IS the shared record, and
    # the banner's badge reads its save model from it.
    assert TOOLS_HUB_CATEGORY_SUMMARY in screen._category_summaries()
    assert badge == TOOLS_HUB_CATEGORY_SUMMARY.status
    # The banner's scope half is Tools & MCP's own, not Overview's line, and
    # claims only what saves at once: a server form holds its edits until its
    # own Save (review round 2).
    assert screen._category_state_banner_text(SettingsCategoryId.TOOLS) == (
        "State: Immediate actions | Gates and permissions save at once; a server "
        "form has its own Save."
    )


@pytest.mark.bootstrap_profile
def test_state_badge_names_the_save_model_the_category_list_names():
    """TASK-36387: Workspaces, Dreams and Guardian were listed "Immediate
    actions" but badged "Applies immediately", Tool Profiles badged "Reviewed
    actions", and six "Read-only" categories badged "Read-only here"."""
    screen = SettingsScreen(_build_test_app())
    summaries = screen._category_summaries()
    badges = {s.category: screen._persistence_badge(s.category) for s in summaries}
    # A list status names a save model when it is a save-model list word or
    # any badge's words ("Guided", "Local", "Console" name none).
    save_models = {"Immediate actions", "Read-only", *badges.values()}
    listed = {s.category: s.status for s in summaries if s.status in save_models}
    assert set(listed) >= {
        SettingsCategoryId.WORKSPACES,
        SettingsCategoryId.TOOL_PROFILES,
        SettingsCategoryId.TOOLS,
        SettingsCategoryId.DREAMS,
        SettingsCategoryId.GUARDIAN,
        SettingsCategoryId.ARTIFACTS,
        SettingsCategoryId.PERSONAS,
        SettingsCategoryId.SKILLS,
        SettingsCategoryId.WATCHLISTS,
        SettingsCategoryId.WORKFLOWS,
        SettingsCategoryId.ACP_DEFAULTS,
    }
    assert {category: badges[category] for category in listed} == listed


@pytest.mark.bootstrap_profile
async def test_tool_profiles_copy_sends_policy_editing_to_tools_and_mcp(monkeypatch):
    """TASK-36387: Tool Profiles still said "MCP owns policy editing" and "MCP
    Permissions", and the tool-gate breadcrumb (the Permissions legend and the
    Tools-mode empty state) said "MCP ▸ Servers ▸ …", after task-35150 folded
    the MCP screen into Settings."""
    screen = SettingsScreen(_build_test_app())
    titles = [summary.title for summary in screen._category_summaries()]
    category = SettingsCategoryId.TOOL_PROFILES
    texts = [
        screen._category_state_scope_text(category),
        screen._guided_action_message(category),
        screen._ownership_record(category).boundary_copy,
        *(f"{label}: {value}" for label, value in screen._inspector_guidance(category)),
    ]
    for local_master_off in (False, True):  # both breadcrumb sentences
        monkeypatch.setattr(
            builtin_tool_gate, "_off_tool_gate_status", lambda: (2, local_master_off)
        )
        texts.append(builtin_tool_gate.tool_gate_breadcrumb())
    panel = ToolProfilesPanel(ToolProfileListing(profiles=(_profile("research"),)))
    async with _ToolProfilesHarness(panel).run_test(size=(120, 30)):
        tooltips = [str(b.tooltip) for b in panel.query(Button) if b.tooltip]
    assert any("Tools & MCP" in tooltip for tooltip in tooltips), tooltips
    texts.extend(tooltips)
    for text in texts:
        # "MCP" alone named the retired screen; the place is "Tools & MCP".
        assert not re.search(r"(?<!Tools & )\bMCP\b", text), text
        assert _unregistered_destinations(text, titles) == [], text
    assert any("Tools & MCP" in text for text in texts)


# task-35597: every test that mounts a harness app or a _build_test_app
# product keeps the collection-time bootstrap profile. The workbench and
# its reload workers read config through the guarded loader; under
# isolate_test_environment's per-test TLDW_CONFIG_PATH redirect the bound
# config participant no longer matches and admission fails closed with
# RecoveryRequired("raw_source_selection_changed") -- the same ADR-126
# signature the censused settings suites (test_settings_configuration_hub)
# already opt out of with this marker.
@pytest.mark.bootstrap_profile
async def test_panel_mounts_workbench_and_mode_chips():
    host = _PanelHarnessApp()
    async with host.run_test() as pilot:
        panel = host.query_one("#settings-tools-hub", ToolsHubPanel)
        workbench = panel.query_one(MCPWorkbench)
        assert workbench.active_mode == "servers"
        chips = panel.query("#mcp-mode-strip Button")
        assert [c.id for c in chips] == [
            "mcp-mode-servers",
            "mcp-mode-tools",
            "mcp-mode-permissions",
            "mcp-mode-audit",
        ]
        await pilot.click("#mcp-mode-permissions")
        assert workbench.active_mode == "permissions"
        assert "is-active" in panel.query_one("#mcp-mode-permissions").classes


@private_profile_test
async def test_panel_view_state_round_trip(request):
    # task-35597: this one case rides the private-profile child runner on
    # top of the bootstrap marker. In a shared lane process any earlier
    # app-mounting test warms the in-process config cache, the workbench's
    # initial reload then completes while the rail's Mount is still pending,
    # and MCPRail.sync_state's recompose races that mount (Textual Select
    # NoMatches on '#label'). A fresh child interpreter starts cold, which
    # is the only timing this harness reliably survives; the assertions are
    # unchanged.
    host = _PanelHarnessApp(initial_view_state={"mode": "audit"})
    async with host.run_test() as pilot:
        panel = host.query_one("#settings-tools-hub", ToolsHubPanel)
        workbench = panel.query_one(MCPWorkbench)

        # Wait on the chip, not just on `active_mode`. The stashed initial
        # view state is applied at the END of the workbench's initial reload
        # worker (mcp_workbench.py, TASK-1320 moved that load off mount), so
        # asserting the mode right after run_test() entry races the worker.
        # The chip highlight is synced by this panel's ModeChanged handler,
        # one pump cycle after the mode itself -- polling it and then
        # asserting everything follows the poll-then-assert precedent in
        # test_destination_shells.py
        # (`test_mcp_destination_mode_chip_syncs_to_restored_mode`). The end
        # state asserted is unchanged: this still fails
        # if the restore never applies or the chip never syncs.
        audit_chip = panel.query_one("#mcp-mode-audit")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not audit_chip.has_class("is-active"):
            await pilot.pause(0.01)

        assert workbench.active_mode == "audit"
        assert audit_chip.has_class("is-active")
        state = panel.get_view_state()
        assert isinstance(state, dict)
        assert state["mode"] == "audit"


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_settings_registers_tools_category_and_mounts_pane(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        settings = _active_destination_screen(host)
        summaries = {s.category: s.title for s in settings._category_summaries()}
        assert summaries.get(SettingsCategoryId.TOOLS) == "Tools & MCP"
        # The retired MCP-defaults category must stay retired: the enum
        # member itself is gone (pinned by
        # test_tools_category_id_exists_and_mcp_defaults_retired), so pin the
        # retirement by VALUE here -- a resurrected "mcp-defaults" id would
        # reappear in the summaries even under a different member name.
        assert "mcp-defaults" not in {c.value for c in summaries}
        await _open_settings_category(pilot, "#settings-category-tools")
        await pilot.pause()

        assert settings.active_category == SettingsCategoryId.TOOLS.value
        assert settings.query_one("#settings-tools-hub", ToolsHubPanel)
        assert settings.query_one(MCPWorkbench)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_mode_keys_and_verb_keys_dispatch_only_in_tools_category():
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        settings = _active_destination_screen(host)
        # Outside TOOLS: the a/r/t actions keep their existing no-op/toast
        # behavior and never touch a pane (none mounted).
        settings.action_settings_test_category()  # must not raise
        settings._select_category(SettingsCategoryId.TOOLS.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        pane = settings.query_one("#settings-tools-hub", ToolsHubPanel)
        called: list[str] = []
        pane.activate_mode = lambda mode: called.append(mode)  # type: ignore[assignment]
        pane.test_selected_tool = lambda: called.append("test")  # type: ignore[assignment]
        # The 1-4 keys are pane-held BINDINGS only (ADR-240 ratchet offset;
        # rail-focus digits stay the sanctioned edge). a/r/t are pane-held
        # first, with screen-level TOOLS branches behind them so the
        # advertised keys also work with focus OUTSIDE the pane (pinned in
        # the verb-dispatch proof test below).
        pane.action_tools_mode("audit")
        assert called == ["audit"]
        pane.action_tools_test_tool()
        assert called == ["audit", "test"]


@pytest.mark.asyncio
@private_profile_test
async def test_screen_verb_actions_reach_pane_with_focus_outside(request, tmp_path):
    """PR #3140 pre-merge review, finding 1: with the TOOLS category active
    but focus OUTSIDE the pane (e.g. on the category rail), the screen-level
    s/r/t actions must still reach the hub pane -- `t` must never fall
    through to the "No test action is available" stub toast. This is the
    proof the footer-hints drift guard
    (test_settings_footer_hints.py::test_advertised_capabilities_match_real_
    action_branches) asserts for TOOLS; that file is locally env-blocked
    (RecoveryRequired), so the proof is pinned here on the private-profile
    runner instead."""
    app = _build_test_app()
    # A real (fake-seam) hub service: the workbench's initial load worker
    # reads app_instance.unified_mcp_service, and the real service raises
    # RecoveryRequired in this sandbox (pre-existing env block, see
    # baseline-failures.txt) -- the handoff test stubs the same seam.
    app.unified_mcp_service = PermissionsHubService(
        tmp_path / "mcp_permissions.json"
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        settings = _active_destination_screen(host)
        settings._select_category(SettingsCategoryId.TOOLS.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        pane = settings.query_one("#settings-tools-hub", ToolsHubPanel)
        toasts: list[str] = []
        host.notify = lambda message, **kwargs: toasts.append(message)  # type: ignore[assignment]
        called: list[str] = []
        pane.test_selected_tool = lambda: called.append("test")  # type: ignore[assignment]
        pane.refresh_now = lambda: called.append("refresh")  # type: ignore[assignment]
        pane.add_server = lambda: called.append("add")  # type: ignore[assignment]
        # Direct (stub-free) calls stand in for keypresses arriving while
        # focus sits outside the pane -- the pane-held bindings do not fire
        # from there, so the screen-level TOOLS branches must.
        settings.action_settings_test_category()
        settings.action_settings_revert_category()
        settings.action_settings_rag_set_active()
        assert called == ["test", "refresh", "add"], called
        assert not any("No test action is available" in t for t in toasts), toasts


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_footer_shortcuts_follow_active_mode():
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        settings = _active_destination_screen(host)
        settings._select_category(SettingsCategoryId.TOOLS.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        base = settings._category_footer_shortcuts(SettingsCategoryId.TOOLS)
        assert ("1-4", "mode") in base
        pane = settings.query_one("#settings-tools-hub", ToolsHubPanel)
        pane.activate_mode("tools")
        # The tools canvas mounts deferred (task-2901): a mode request that
        # lands in the pre-mount window is stashed and replayed by the
        # initial load worker, so poll for the mode instead of assuming one
        # pause settled it (same precedent as
        # test_panel_view_state_round_trip above).
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pane.active_mode != "tools":
            await pilot.pause(0.01)
        in_tools_mode = settings._category_footer_shortcuts(SettingsCategoryId.TOOLS)
        assert ("t", "test tool") in in_tools_mode


def _valid_profile_context() -> dict[str, object]:
    return {
        "category": "tools",
        "mode": "permissions",
        "tool_policy_profile_id": "research",
        "profile_revision": 3,
        "profile_policy_digest": "a" * 64,
    }


def test_parse_tools_navigation_context_accepts_mode_and_profile_links():
    from tldw_chatbook.UI.Screens.settings_tools_hub import (
        parse_tools_navigation_context,
    )

    assert parse_tools_navigation_context({}) == {}
    assert parse_tools_navigation_context({"category": "tools"}) == {}
    assert parse_tools_navigation_context({"category": "tools", "mode": "audit"}) == {
        "mode": "audit"
    }
    assert parse_tools_navigation_context(_valid_profile_context()) == {
        "mode": "permissions",
        "tool_policy_profile_id": "research",
        "profile_revision": 3,
        "profile_policy_digest": "a" * 64,
    }


def test_parse_tools_navigation_context_rejects_unsafe_or_malformed_payloads():
    from tldw_chatbook.UI.Screens.settings_tools_hub import (
        parse_tools_navigation_context,
    )

    # Retired MCP-destination bounds, re-pinned on the extracted helper.
    assert parse_tools_navigation_context({"extra": True}) is None
    assert parse_tools_navigation_context({"mode": "nope"}) is None
    bad_digest = _valid_profile_context()
    bad_digest["profile_policy_digest"] = "zz"
    assert parse_tools_navigation_context(bad_digest) is None
    missing_digest = _valid_profile_context()
    missing_digest["profile_policy_digest"] = None
    assert parse_tools_navigation_context(missing_digest) is None
    long_id = _valid_profile_context()
    long_id["tool_policy_profile_id"] = "x" * 129
    assert parse_tools_navigation_context(long_id) is None
    bad_revision = _valid_profile_context()
    bad_revision["profile_revision"] = 0
    assert parse_tools_navigation_context(bad_revision) is None


@pytest.mark.asyncio
@private_profile_test
async def test_apply_navigation_context_accepts_bounded_tools_context(request, tmp_path):
    app = _build_test_app()
    # A real (fake-seam) hub service: the workbench's initial load worker
    # reads app_instance.unified_mcp_service, and the real service raises
    # RecoveryRequired in this sandbox (pre-existing env block, see
    # baseline-failures.txt) -- the handoff test stubs the same seam.
    app.unified_mcp_service = PermissionsHubService(
        tmp_path / "mcp_permissions.json"
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        settings = _active_destination_screen(host)
        settings.apply_navigation_context(_valid_profile_context())
        await pilot.pause()
        assert settings.active_category == SettingsCategoryId.TOOLS.value
        pane = settings.query_one("#settings-tools-hub", ToolsHubPanel)
        # The stashed initial view state is applied at the END of the
        # workbench's initial reload worker (see
        # test_panel_view_state_round_trip above) -- poll for the mode
        # instead of assuming one pause settled it.
        deadline = time.monotonic() + 2.0
        while (
            time.monotonic() < deadline
            and pane.workbench.active_mode != "permissions"
        ):
            await pilot.pause(0.01)
        assert pane.workbench.active_mode == "permissions"


@pytest.mark.asyncio
@private_profile_test
async def test_apply_navigation_context_rejects_malformed_tools_context(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        settings = _active_destination_screen(host)
        settings._select_category(SettingsCategoryId.APPEARANCE.value)
        await pilot.pause()
        # Retired MCP-destination bounds, re-pinned on the Settings TOOLS branch:
        # a bad digest, an unexpected extra key, and a profile id without
        # its digest triple are all rejected (category stays where it was).
        bad_digest = _valid_profile_context()
        bad_digest["profile_policy_digest"] = "zz"  # not 64 hex chars
        settings.apply_navigation_context(bad_digest)
        await pilot.pause()
        assert settings.active_category != SettingsCategoryId.TOOLS.value

        extra_key = _valid_profile_context()
        extra_key["extra"] = True
        settings.apply_navigation_context(extra_key)
        await pilot.pause()
        assert settings.active_category != SettingsCategoryId.TOOLS.value

        missing_digest = _valid_profile_context()
        missing_digest["tool_policy_profile_id"] = "digest-missing"
        missing_digest["profile_revision"] = None
        missing_digest["profile_policy_digest"] = None
        settings.apply_navigation_context(missing_digest)
        await pilot.pause()
        assert settings.active_category != SettingsCategoryId.TOOLS.value


class _AppStylesheetsHarness(DestinationHarness):
    """Settings under the app's own stylesheets, so its panes size as in the app.

    TASK-47118: Settings' own layout rules live in the app stylesheets, not in
    widget defaults, so the bare harness gives the workbench 3 rows at 120x30,
    6 at 120x50 and 6 at 170x48, where the app gives it 15, 35 and 31. The
    panes show one at a time below 12 rows (30 where they would stack), so the
    bare harness reaches neither the stacked layout nor three columns.
    """

    CSS_PATH: ClassVar[list[str]] = [str(path) for path in APP_STYLESHEETS]


@pytest.mark.asyncio
@private_profile_test
async def test_bare_harness_shows_one_workbench_pane_whole(request, tmp_path):
    """TASK-47118 review M1: MCPWorkbench.BUNDLED_CSS copies the app's
    one-pane hiding, so a host without the app stylesheets (3 workbench rows
    at 120x30 here) shows one pane, whole, rather than three squeezed ones."""
    app = _build_test_app()
    app.unified_mcp_service = PermissionsHubService(tmp_path / "mcp_perms.json")
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 30)) as pilot:
        settings = _active_destination_screen(host)
        settings._select_category(SettingsCategoryId.TOOLS.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()

        assert settings.query_one("#mcp-hub-grid").has_class("mcp-one-pane")
        painted = host.screen._compositor.visible_widgets
        shown = [
            pane
            for pane in ("rail", "canvas", "inspector")
            if settings.query_one(f"#mcp-hub-{pane}") in painted
        ]
        assert shown == ["canvas"]
        region, clip = painted[settings.query_one("#mcp-hub-canvas")]
        assert region.intersection(clip) == region, (region, clip)


@pytest.mark.asyncio
@private_profile_test
async def test_tools_triad_fits_settings_detail_pane_at_120_columns(request, tmp_path):
    """task-35151 AC: Tools & MCP is usable at 120 terminal columns.

    TASK-47118 (ADR-240 amendment): below 30 workbench rows the stacked panes
    show one at a time instead (pinned in test_settings_tools_one_pane.py), so
    the stacked layout is checked at 120x50, where the app gives it 35 rows.

    The detail pane gives the workbench ~56 columns there -- below the
    compact triad's minimum rail+canvas+inspector width (66), where
    Textual's fr resolution degenerates and every pane takes fraction x
    pane width (measured: rail 112, canvas 392, inspector 112 -- the
    canvas fully offscreen). ADR-148's stacked triad (inspector band
    under a rail+canvas row, keyed on the workbench's OWN width, not the
    terminal's) must take over and keep every pane inside the pane."""
    app = _build_test_app()
    # A real (fake-seam) hub service: the workbench's initial load worker
    # reads app_instance.unified_mcp_service, and the real service raises
    # RecoveryRequired in this sandbox (pre-existing env block, see
    # baseline-failures.txt) -- same seam stub as the tests above.
    app.unified_mcp_service = PermissionsHubService(tmp_path / "mcp_perms.json")
    host = _AppStylesheetsHarness(app, "settings")

    async with host.run_test(size=(120, 50)) as pilot:
        settings = _active_destination_screen(host)
        settings._select_category(SettingsCategoryId.TOOLS.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()

        grid = settings.query_one("#mcp-hub-grid")
        assert grid.has_class("mcp-compact"), "56-col pane must be compact"
        assert grid.has_class("mcp-stacked"), (
            "below the compact triad minimums (66 cols) the ADR-148 stacked "
            "layout must take over"
        )
        compositor = host.screen._compositor
        for pane_id in ("#mcp-hub-rail", "#mcp-hub-canvas", "#mcp-hub-inspector"):
            pane = settings.query_one(pane_id)
            assert pane.outer_size.width > 0, f"{pane_id} must render"
            region, clip = compositor.visible_widgets[pane]
            assert region.intersection(clip) == region, (
                f"{pane_id} escapes the Settings detail pane at 120 columns "
                f"(region={region}, clip={clip})"
            )
        # The stacked contract: rail+canvas share one row; the inspector is
        # the bounded band BELOW it (ADR-148 decision 2).
        rail = settings.query_one("#mcp-hub-rail")
        canvas = settings.query_one("#mcp-hub-canvas")
        inspector = settings.query_one("#mcp-hub-inspector")
        assert rail.region.y == canvas.region.y
        assert inspector.region.y > rail.region.y
        assert inspector.region.width >= rail.region.width


@pytest.mark.asyncio
@private_profile_test
async def test_suspending_settings_invalidates_in_flight_recovery_review(request):
    """ADR-240 port check: leaving Settings mid-review must invalidate an
    accepted recovery review's UI receipt AND clear the TOOLS footer hints --
    both halves of the retired MCP shell's on_screen_suspend, driven through
    the REAL SettingsScreen handler (not an inlined copy)."""
    from textual.screen import Screen as TextualScreen

    from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus

    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        settings = _active_destination_screen(host)
        settings._select_category(SettingsCategoryId.TOOLS.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        pane = settings.query_one("#settings-tools-hub", ToolsHubPanel)

        # Busy guard: an idle workbench keeps its (synthetic) receipt -- the
        # retired screen only invalidated an ACCEPTED review.
        idle_token = object()
        pane.workbench._mcp_recovery_token = idle_token
        await host.push_screen(TextualScreen())
        await pilot.pause()
        assert pane.workbench._mcp_recovery_token is idle_token
        # First half of the port: the footer hints cleared under the overlay.
        footer = settings.query_one(AppFooterStatus)
        assert footer.shortcut_text == AppFooterStatus.DEFAULT_SHORTCUT_TEXT
        await host.pop_screen()
        await pilot.pause()

        # Second half: an accepted (busy) review is invalidated by leaving.
        busy_token = object()
        pane.workbench._mcp_recovery_busy = True
        pane.workbench._mcp_recovery_token = busy_token
        await host.push_screen(TextualScreen())
        await pilot.pause()
        assert pane.workbench._mcp_recovery_token is None
        pane.workbench._mcp_recovery_busy = False


@pytest.mark.asyncio
@private_profile_test
async def test_permission_toggle_keeps_tools_category_undrafted(request, tmp_path):
    """Spec amendment A3: the workbench writes permission changes immediately,
    so the Settings draft machinery must stay empty for TOOLS -- no phantom
    "unsaved changes" marker and no save/revert keys that would lie about
    staged edits that do not exist."""
    from tldw_chatbook.UI.MCP_Modules.mcp_permissions_mode import MCPPermissionsMode

    app = _build_test_app()
    app.unified_mcp_service = PermissionsHubService(
        tmp_path / "mcp_permissions.json"
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        settings = _active_destination_screen(host)
        settings._select_category(SettingsCategoryId.TOOLS.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        pane = settings.query_one("#settings-tools-hub", ToolsHubPanel)
        pane.activate_mode("permissions")
        deadline = time.monotonic() + 2.0
        while (
            time.monotonic() < deadline
            and pane.workbench.active_mode != "permissions"
        ):
            await pilot.pause(0.01)
        assert pane.workbench.active_mode == "permissions"
        # The Space-cycle handler needs the captured tool-policy context the
        # permissions sync builds (same step the recovery journeys drive).
        await pane.workbench._sync_children()
        await pilot.pause()
        assert pane.workbench._tool_policy_profile_context is not None

        await pane.workbench.on_mcp_permissions_mode_state_cycle_requested(
            MCPPermissionsMode.StateCycleRequested(
                row_kind="global",
                server_key="",
                tool_name=None,
                # Store vocabulary is allow/ask/deny (the UI's "off" rung).
                new_state="deny",
                # The real canvas sends the workbench's captured context with
                # every Space-cycle; the handler validates the EVENT's copy.
                profile_context=pane.workbench._tool_policy_profile_context,
            )
        )
        await host.workers.wait_for_complete()
        await pilot.pause()

        # The toggle took effect on the store (immediate write)...
        assert (
            app.unified_mcp_service.permission_store.get_global_default() == "deny"
        )
        # ...and the category still reports NO staged Settings draft.
        assert not settings._category_has_unsaved_changes(SettingsCategoryId.TOOLS)
        assert SettingsCategoryId.TOOLS not in settings._settings_drafts


@pytest.mark.asyncio
@private_profile_test
async def test_runtime_backend_change_forces_pane_reload(request, tmp_path):
    app = _build_test_app()
    # A real (fake-seam) hub service: the workbench's initial load worker
    # reads app_instance.unified_mcp_service, and the real service raises
    # RecoveryRequired in this sandbox (pre-existing env block, see
    # baseline-failures.txt) -- the handoff test stubs the same seam.
    app.unified_mcp_service = PermissionsHubService(
        tmp_path / "mcp_permissions.json"
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        settings = _active_destination_screen(host)
        # Pre-mount (no pane in another category): the forward must no-op,
        # not raise.
        await settings.handle_runtime_backend_changed("local")
        settings._select_category(SettingsCategoryId.TOOLS.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        pane = settings.query_one("#settings-tools-hub", ToolsHubPanel)
        reloaded: list[bool] = []
        pane.handle_runtime_backend_change = lambda backend: reloaded.append(True)  # type: ignore[assignment]
        await settings.handle_runtime_backend_changed("local")
        assert reloaded == [True]


@pytest.mark.asyncio
@private_profile_test
async def test_category_switch_away_and_back_restores_hub_view_state(
    request, tmp_path
):
    """Final-review fix (task-35150): an intra-Settings category switch swaps
    panes and DESTROYS the hub pane -- the leave path must snapshot its live
    view state so switching back remounts the workbench in the mode the user
    left, instead of resetting to Servers."""
    app = _build_test_app()
    # A real (fake-seam) hub service: the restore is applied at the END of
    # the workbench's initial reload worker, which reads
    # app_instance.unified_mcp_service -- the real service raises
    # RecoveryRequired in this sandbox (pre-existing env block, see
    # baseline-failures.txt), same seam stub as the tests above.
    app.unified_mcp_service = PermissionsHubService(
        tmp_path / "mcp_permissions.json"
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        settings = _active_destination_screen(host)
        settings._select_category(SettingsCategoryId.TOOLS.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        pane = settings.query_one("#settings-tools-hub", ToolsHubPanel)
        pane.activate_mode("audit")
        # A mode request landing before the deferred audit canvas mounts is
        # stashed and replayed by the initial load worker -- poll for the
        # mode instead of assuming one pause settled it (same precedent as
        # test_footer_shortcuts_follow_active_mode above).
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pane.workbench.active_mode != "audit":
            await pilot.pause(0.01)
        assert pane.workbench.active_mode == "audit"

        # Leave TOOLS: the pane swap destroys the pane, so the leave path
        # must have captured its live view state first.
        settings._select_category(SettingsCategoryId.APPEARANCE.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        captured = settings._tools_hub_initial_view_state
        assert isinstance(captured, dict)
        assert captured.get("mode") == "audit"

        # Come back: the fresh pane consumes the captured state at the end
        # of its initial reload worker (see test_panel_view_state_round_trip
        # above) -- poll for the synced chip, then assert the full state.
        settings._select_category(SettingsCategoryId.TOOLS.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        remounted = settings.query_one("#settings-tools-hub", ToolsHubPanel)
        audit_chip = remounted.query_one("#mcp-mode-audit")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not audit_chip.has_class("is-active"):
            await pilot.pause(0.01)
        assert remounted.workbench.active_mode == "audit"
        assert audit_chip.has_class("is-active")
        assert remounted.get_view_state()["mode"] == "audit"


@pytest.mark.asyncio
@private_profile_test
async def test_tools_category_gate_rows_carry_the_shared_effect_scope_suffix(
    request, tmp_path
):
    """task-35153: the Settings ▸ Tools & MCP category's Servers ▸ built-in
    detail renders the per-gate effect-scope suffixes from the shared
    `ToolGate.effect_scope` field -- the same field the hub pane and the
    first-run wizard render -- with `web_deep_search` the one restart gate.
    """
    from tldw_chatbook.Agents.local_tool_provider import WEB_DEEP_SEARCH_GATE_KEY

    app = _build_test_app()
    # A real (fake-seam) hub service: the workbench's initial load worker
    # reads app_instance.unified_mcp_service, and the real service raises
    # RecoveryRequired in this sandbox (pre-existing env block, see
    # baseline-failures.txt) -- the handoff test stubs the same seam.
    app.unified_mcp_service = PermissionsHubService(
        tmp_path / "mcp_permissions.json"
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(150, 45)) as pilot:
        settings = _active_destination_screen(host)
        settings._select_category(SettingsCategoryId.TOOLS.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        pane = settings.query_one("#settings-tools-hub", ToolsHubPanel)

        # Wait for the initial snapshot collection, then open the built-in
        # server's detail (the only source whose pane carries gate rows).
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not pane.workbench._snapshots:
            await pilot.pause(0.01)
        await pane.workbench._select_server_key("builtin:tldw_chatbook")
        await pilot.pause(0.2)

        labels = [
            str(button.label)
            for button in pane.query("#mcp-detail-tool-gates Button")
        ]
        assert labels, "the built-in detail must render one Button per gate"
        assert any("(next chat)" in label for label in labels), labels
        deep = [
            label
            for label in labels
            if label.startswith("Deep web research (web_deep_search)")
        ]
        assert deep and "(restart to apply)" in deep[0], labels


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size", ((120, 30), (100, 30), (80, 30)), ids=("120x30", "100x30", "80x30")
)
@private_profile_test
async def test_scrolled_mcp_rail_rows_paint_inside_their_rows(size, request, tmp_path):
    """TASK-38952 AC#2: with the rail's scrollbar showing, the built-in row's
    text (glyph, name, count: 10 cells) was cut to its 10-cell box and then
    given Button's line-pad, so it painted 12 cells and pushed the pane's
    right border over the scrollbar."""
    from rich.cells import cell_len

    from Tests.UI.test_settings_category_sweep import (
        _BundledSettingsHarness,
        _click_settings_category,
        _settle_settings,
    )
    from tldw_chatbook.UI.MCP_Modules.mcp_rail import MCPRail

    app = _build_test_app()
    app.unified_mcp_service = PermissionsHubService(tmp_path / "mcp_permissions.json")
    host = _BundledSettingsHarness(app, "settings")

    async with host.run_test(size=size) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, SettingsCategoryId.TOOLS.value)
        pane = host.screen.query_one("#settings-tools-hub", ToolsHubPanel)
        # TASK-47118: 120x30 shows the workbench's panes one at a time, so show
        # the rail there; the other sizes keep three columns.
        pane.show_pane("rail")
        rail = pane.query_one(MCPRail)
        # The built-in source's row arrives with the first snapshot load.
        deadline = time.monotonic() + 20.0
        while (
            time.monotonic() < deadline
            and len(rail.query("Button.mcp-rail-row")) < 2
        ):
            await pilot.pause(0.05)
        await pilot.pause()
        rows = list(rail.query("Button.mcp-rail-row"))
        assert len(rows) >= 2, rows
        for row in rows:
            rail.scroll_to_widget(row, animate=False, immediate=True)
            await pilot.pause()
            lines = [line.text for line in row.render_lines(row.region.reset_offset)]
            assert max(cell_len(line) for line in lines) <= row.region.width, (
                row.id,
                row.region.width,
                lines,
            )
            screen_line = host.screen._compositor.render_strips()[row.region.y].text
            assert cell_len(screen_line) == size[0], (row.id, screen_line)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("store", ["unbound", "bound"])
async def test_mcp_rail_warns_when_console_cannot_use_the_mcp_store(store):
    """TASK-41630: the hub says what the Console Inspector row says.

    A bootstrap test app keeps its MCP store outside the profile's data folder,
    so it stays unbound (TASK-41308); one built at that folder binds.
    """
    from tldw_chatbook import config as config_module
    from tldw_chatbook.MCP.console_snapshot import (
        UNBOUND_MCP_STORE_REASON,
        unbound_console_sources,
    )
    from tldw_chatbook.UI.MCP_Modules.mcp_rail import MCPRail

    if store == "bound":
        app = _build_test_app(user_data_dir=config_module.get_user_data_dir())
    else:
        app = _build_test_app()
    assert unbound_console_sources(app.unified_mcp_service) is (store == "unbound")
    # TASK-47118: the bare harness gives the workbench under 12 rows, so it shows
    # one pane (the canvas); the app's stylesheets give it three columns.
    host = _AppStylesheetsHarness(app, "settings")

    async with host.run_test(size=(160, 45)) as pilot:
        await _open_settings_category(pilot, "#settings-category-tools")
        rail = host.screen.query_one(MCPRail)
        # The built-in server's row arrives with the first snapshot load.
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and len(rail.query("Button.mcp-rail-row")) < 2:
            await pilot.pause(0.05)
        await pilot.pause()
        assert len(rail.query("Button.mcp-rail-row")) >= 2
        warnings = list(rail.query("#mcp-rail-console-warning"))
        texts = [str(w.render()) for w in warnings]
        painted = [w.region.height > 0 for w in warnings]

    if store == "bound":
        assert texts == []
    else:
        assert texts == [UNBOUND_MCP_STORE_REASON]
        assert painted == [True]
