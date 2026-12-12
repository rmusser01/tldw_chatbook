"""Product maturity Phase 1.5 visual broken-state audit contract."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from textual.widgets import Button, Static

from Tests.app_module_patches import patch_app_global
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.UI.Navigation.main_navigation import (
    MainNavigationBar,
    NavigateToScreen,
)
from tldw_chatbook.UI.Navigation.shell_destinations import SHELL_DESTINATION_ORDER

# TASK-45970: tests here build the real app, whose config reads fail closed
# under the per-test TLDW_CONFIG_PATH redirect (RecoveryRequired:
# raw_source_selection_changed). None selects a config of its own, so they
# keep the collection-time profile.
pytestmark = pytest.mark.bootstrap_profile

if TYPE_CHECKING:
    from textual.pilot import Pilot

    from tldw_chatbook.app import TldwCli


REPO_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path(
    "Docs/superpowers/qa/product-maturity/phase-1/2026-05-05-phase-1-5-visual-broken-state-audit.md"
)
TRACKER = Path("Docs/superpowers/trackers/product-maturity-roadmap.md")
PHASE_1_README = Path("Docs/superpowers/qa/product-maturity/phase-1/README.md")
TASK = Path(
    "backlog/tasks/task-8.5 - Product-Maturity-Phase-1.5-Visual-Broken-State-Audit.md"
)
TOP_LEVEL_DESTINATION_IDS = tuple(
    destination.destination_id for destination in SHELL_DESTINATION_ORDER
)
DESTINATION_BODY_SELECTORS: dict[str, tuple[str, ...]] = {
    "home": ("#home-triage-grid",),
    # The live-work readiness card only mounts while a launch is pending and
    # the legacy #chat-window surface is no longer composed; pin the
    # always-present control bar + native session surface instead.
    "console": ("#console-control-bar", "#console-session-surface"),
    "library": ("#library-shell-grid",),
    "research": ("#research-workspace-shell",),
    # TASK-45973: the destination set moved on purpose. Artifacts left the
    # nav in 01917fee3a (2026-09-20) and MCP folded into Settings in
    # 42a5106c41 (task-35150); Meetings (bc99ffb68a), Plugins (177a2936c7)
    # and Kanban (04233174e6, TASK-18934) joined it. Workflows' authoring
    # restore (c7fe03ab08, 2026-09-14) replaced #workflows-shell with
    # #workflow-authoring.
    "personas": ("#personas-shell",),
    "watchlists_collections": ("#watchlists-collections-shell",),
    "schedules": ("#schedules-shell",),
    "workflows": ("#workflow-authoring",),
    "acp": ("#acp-shell",),
    "lab": ("#lab-destination-header", "#llm-main-content"),
    "logs": ("#logs-destination-header",),
    "settings": ("#settings-shell",),
    "meetings": ("#meetings-shell",),
    "plugins": ("#plugins-shell",),
    "kanban": ("#kanban-board-root",),
}
TERMINAL_SIZE_MATRIX = (
    ("compact", (100, 32)),
    ("laptop", (140, 40)),
    ("large", (180, 50)),
)
MIN_VALID_SVG_LENGTH = 1_000
BROKEN_TEXT_PATTERNS = (
    "Traceback",
    "Unhandled exception",
    "No screens installed",
    "Unable to mount",
)
RAW_OBJECT_REPR = re.compile(r"<[\w.]+ object at 0x[0-9a-fA-F]+>")
LOCAL_PATH_PREFIXES = (
    "/Users/",
    "/home/",
    "/var/home/",
    "/private/var/folders/",
    "C:\\Users\\",
    "C:/Users/",
)


def _text(path: Path) -> str:
    return (REPO_ROOT / path).read_text(encoding="utf-8")


def _assert_no_local_path_prefixes(text: str) -> None:
    leaked_prefixes = [prefix for prefix in LOCAL_PATH_PREFIXES if prefix in text]
    assert not leaked_prefixes, (
        f"evidence contains local filesystem prefix(es): {leaked_prefixes}"
    )


def _test_cli_setting(section: str, key: str, default=None):
    if section == "splash_screen" and key == "enabled":
        return False
    return default


def _prepare_clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for env_var, path_name in (
        ("HOME", "home"),
        ("XDG_CONFIG_HOME", "xdg-config"),
        ("XDG_DATA_HOME", "xdg-data"),
        ("XDG_CACHE_HOME", "xdg-cache"),
    ):
        path = tmp_path / path_name
        path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(env_var, str(path))


def _build_clean_visual_audit_app(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> "TldwCli":
    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app()
    app.app_config["_first_run"] = True
    app._initial_tab_value = "chat"
    return app


def _screen_text(app: "TldwCli") -> str:
    content = app.screen.query_one("#screen-content")
    pieces: list[str] = []
    for widget in content.query(Static):
        pieces.append(str(widget.renderable))
    for widget in content.query(Button):
        pieces.append(str(widget.label).strip())
    return "\n".join(piece for piece in pieces if piece.strip())


def _assert_destination_body_mounted(
    app: "TldwCli", destination_id: str, size_label: str
) -> None:
    selectors = DESTINATION_BODY_SELECTORS[destination_id]
    content = app.screen.query_one("#screen-content")
    missing_selectors = [
        selector for selector in selectors if not list(content.query(selector))
    ]
    assert not missing_selectors, (
        f"{destination_id} missing primary body selector(s) at {size_label}: "
        f"{', '.join(missing_selectors)}"
    )


def _has_visual_chrome(app: "TldwCli") -> bool:
    nav_bars = list(app.screen.query(MainNavigationBar))
    if not nav_bars or not list(app.screen.query("#screen-content")):
        return False
    nav_buttons = tuple(button.id for button in nav_bars[0].query(".nav-button"))
    # The docked overflow hint mounts a tick after the nav strip; treat the
    # chrome as incomplete until it is present too.
    if len(app.screen.query("#nav-overflow-hint")) != 1:
        return False
    return nav_buttons == tuple(
        f"nav-{destination_id}" for destination_id in TOP_LEVEL_DESTINATION_IDS
    )


def _destination_body_ready(app: "TldwCli", destination_id: str) -> bool:
    """Whether every one of a destination's body selectors is mounted.

    Chrome (nav bar, overflow hint) can be ready before a screen's own body
    is: Lab defers its body past first paint by design (LabScreen mounts it
    from ``call_after_refresh`` so a ~500-700 ms compose never blocks first
    paint), so a destination's body is not guaranteed to exist the instant
    ``_has_visual_chrome`` turns true. Generic over every destination -- not
    just "lab" -- so a future lazily-mounted screen is covered too.

    Args:
        app: The running application.
        destination_id: The destination whose selectors to check.

    Returns:
        True once every selector in ``DESTINATION_BODY_SELECTORS[destination_id]``
        matches at least one node under ``#screen-content``.
    """
    screen_content = list(app.screen.query("#screen-content"))
    if not screen_content:
        return False
    content = screen_content[0]
    return all(
        list(content.query(selector))
        for selector in DESTINATION_BODY_SELECTORS[destination_id]
    )


async def _wait_until(
    pilot: "Pilot",
    condition: Callable[[], bool],
    *,
    timeout_seconds: float = 10.0,
    interval_seconds: float = 0.05,
    context: str | None = None,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if condition():
            return
        await pilot.pause(interval_seconds)
    if condition():
        return
    context_suffix = f" for {context}" if context else ""
    raise AssertionError(
        f"condition was not met within {timeout_seconds:.1f}s{context_suffix}"
    )


async def _assert_visual_snapshot_is_healthy(
    app: "TldwCli", destination_id: str, size_label: str, pilot
) -> None:
    nav_bar = app.screen.query_one(MainNavigationBar)
    nav_ids = tuple(
        button.id.removeprefix("nav-") for button in nav_bar.query(".nav-button")
    )
    assert nav_ids == TOP_LEVEL_DESTINATION_IDS
    assert nav_bar.query_one(f"#nav-{destination_id}", Button).has_class("is-active")
    overflow_hint = app.screen.query_one("#nav-overflow-hint", Button)
    assert str(overflow_hint.label).strip() == "More ▾"
    _assert_destination_body_mounted(app, destination_id, size_label)

    text = _screen_text(app)
    svg = app.export_screenshot(
        title=f"Phase 1.5 {size_label} {destination_id}", simplify=True
    )

    assert text.strip(), f"{destination_id} rendered empty content at {size_label}"
    assert "<svg" in svg
    assert "</svg>" in svg
    assert len(svg) > MIN_VALID_SVG_LENGTH
    for broken_text in BROKEN_TEXT_PATTERNS:
        assert broken_text not in text
        assert broken_text not in svg
    assert RAW_OBJECT_REPR.search(text) is None
    assert RAW_OBJECT_REPR.search(svg) is None


@pytest.mark.parametrize(("size_label", "size"), TERMINAL_SIZE_MATRIX)
@pytest.mark.asyncio
async def test_clean_run_top_level_visual_snapshots_survive_terminal_size(
    size_label: str,
    size: tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    app = _build_clean_visual_audit_app(monkeypatch, tmp_path)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=size) as pilot:
            _initial_screen_name, initial_tab, initial_screen_class = (
                app._resolve_screen_navigation_target("home")
            )
            assert initial_screen_class is not None
            await _wait_until(
                pilot,
                lambda: (
                    app.current_tab == initial_tab
                    and isinstance(app.screen, initial_screen_class)
                ),
                context=f"{size_label}:home:initial",
            )

            for destination in SHELL_DESTINATION_ORDER:
                _screen_name, expected_tab, expected_screen_class = (
                    app._resolve_screen_navigation_target(destination.primary_route)
                )
                assert expected_screen_class is not None, destination.primary_route

                if app.current_tab != expected_tab:
                    await app.handle_screen_navigation(
                        NavigateToScreen(destination.primary_route)
                    )
                    await _wait_until(
                        pilot,
                        lambda expected_tab=expected_tab, expected_screen_class=expected_screen_class: (
                            app.current_tab == expected_tab
                            and isinstance(app.screen, expected_screen_class)
                        ),
                        context=f"{size_label}:{destination.destination_id}:navigation",
                    )
                await _wait_until(
                    pilot,
                    lambda: _has_visual_chrome(app),
                    context=f"{size_label}:{destination.destination_id}:chrome",
                )
                await _wait_until(
                    pilot,
                    lambda destination_id=destination.destination_id: (
                        _destination_body_ready(app, destination_id)
                    ),
                    context=f"{size_label}:{destination.destination_id}:body",
                )

                await _assert_visual_snapshot_is_healthy(
                    app, destination.destination_id, size_label, pilot
                )


def test_visual_audit_destination_body_selectors_cover_top_level_destinations() -> None:
    assert set(DESTINATION_BODY_SELECTORS) == set(TOP_LEVEL_DESTINATION_IDS)


def test_first_run_css_defines_distinct_semantic_visual_states() -> None:
    css = _text(Path("tldw_chatbook/css/features/_wizards.tcss"))

    assert ".setup-progress-item.-active" in css
    assert ".setup-progress-item.-complete" in css
    assert ".setup-progress-item.-upcoming" in css
    assert ".setup-choice-list:focus" in css
    assert ".setup-choice-list SetupRadioButton.-on" in css
    # TASK-45973: TASK-34100.6 (c7417cc518) raised the error band from 15%
    # to 25% (with $text on top) to clear 4.5:1 in test_theme_contrast.py.
    assert ".setup-step-error" in css and "background: $error 25%" in css
    assert "border: solid $ds-focus-accent" in css

    complete_number = re.search(
        r"\.setup-progress-item\.-complete \.step-number\s*\{([^}]*)\}",
        css,
        re.DOTALL,
    )
    complete_title = re.search(
        r"\.setup-progress-item\.-complete \.step-title\s*\{([^}]*)\}",
        css,
        re.DOTALL,
    )
    assert complete_number is not None and complete_title is not None
    number_style = complete_number.group(1)
    title_style = complete_title.group(1)
    assert "background: $ds-surface-raised" in number_style
    assert "color: $ds-text-primary" in number_style
    assert "border: solid $success" in number_style
    assert "background: $success" not in number_style
    assert "color: $background" not in number_style
    assert "color: $ds-text-primary" in title_style
    assert "color: $success" not in title_style


def test_first_run_css_stabilizes_provider_list_and_footer_dimensions() -> None:
    css = _text(Path("tldw_chatbook/css/features/_wizards.tcss"))

    assert ".setup-choice-list" in css
    # TASK-45973: ADR-161's zero-literal migration (6f720199b7, 2026-09-14)
    # moved these dimensions onto the size tokens; the tokens keep 5 and 7.
    assert "min-height: $ds-size-5" in css
    assert "max-height: $ds-size-7" in css
    tokens = _text(Path("tldw_chatbook/css/core/_variables.tcss"))
    assert "$ds-size-5: 5;" in tokens
    assert "$ds-size-7: 7;" in tokens
    assert "FirstRunSetupWizard SetupWizardContainer .wizard-navigation" in css
    assert "FirstRunSetupWizard .setup-key-hints" in css
    assert "FirstRunSetupWizard SetupWizardContainer .wizard-steps-container" in css
