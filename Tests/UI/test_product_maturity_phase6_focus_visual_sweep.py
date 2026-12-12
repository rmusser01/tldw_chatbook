"""Product maturity Phase 6.4 keyboard/focus/accessibility and visual sweep."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from textual.css.query import NoMatches, QueryError, TooManyMatches
from textual.widgets import Button, Static

from Tests.app_module_patches import patch_app_global
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.UI.Navigation.main_navigation import (
    MainNavigationBar,
    NavigateToScreen,
)
from tldw_chatbook.UI.Navigation.shell_destinations import SHELL_DESTINATION_ORDER
from tldw_chatbook.app import TldwCli

# TASK-45970: tests here build the real app, whose config reads fail closed
# under the per-test TLDW_CONFIG_PATH redirect (RecoveryRequired:
# raw_source_selection_changed). None selects a config of its own, so they
# keep the collection-time profile.
pytestmark = pytest.mark.bootstrap_profile

if TYPE_CHECKING:
    from textual.pilot import Pilot


REPO_ROOT = Path(__file__).resolve().parents[2]
TRACKER = Path("Docs/superpowers/trackers/product-maturity-roadmap.md")
PHASE_6_README = Path("Docs/superpowers/qa/product-maturity/phase-6/README.md")
EVIDENCE = Path(
    "Docs/superpowers/qa/product-maturity/phase-6/2026-05-16-phase-6-4-keyboard-focus-accessibility-visual-sweep.md"
)
TASK_13 = Path(
    "backlog/tasks/task-13 - Product-Maturity-Phase-6-Release-Hardening-And-Documentation.md"
)
TASK_13_4 = Path(
    "backlog/tasks/task-13.4 - Phase-6.4-Keyboard-focus-accessibility-and-visual-sweep.md"
)

TOP_LEVEL_DESTINATION_IDS = tuple(
    destination.destination_id for destination in SHELL_DESTINATION_ORDER
)
TERMINAL_SIZE_MATRIX = (
    ("compact", (100, 32)),
    ("default", (140, 42)),
    ("wide", (180, 50)),
)
DESTINATION_BODY_SELECTORS: dict[str, tuple[str, ...]] = {
    "home": ("#home-triage-grid",),
    "console": ("#console-shell", "#console-transcript-region"),
    "library": ("#library-shell-grid",),
    # TASK-45973: same destination drift as the Phase 1.5 audit's table:
    # Artifacts (01917fee3a) and MCP (42a5106c41) left the nav; Meetings
    # (bc99ffb68a), Plugins (177a2936c7) and Kanban (04233174e6) joined it;
    # c7fe03ab08 replaced #workflows-shell with #workflow-authoring.
    "personas": ("#personas-shell",),
    "watchlists_collections": ("#watchlists-collections-shell",),
    "schedules": ("#schedules-shell",),
    "workflows": ("#workflow-authoring",),
    "acp": ("#acp-shell",),
    "lab": ("#lab-destination-header",),
    "logs": ("#logs-destination-header",),
    "research": ("#research-workspace-shell",),
    "settings": ("#settings-shell",),
    "meetings": ("#meetings-shell",),
    "plugins": ("#plugins-shell",),
    "kanban": ("#kanban-board-root",),
}
BROKEN_TEXT_PATTERNS = (
    "Traceback",
    "Unhandled exception",
    "No screens installed",
    "Unable to mount",
    "Internal Error",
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


def _build_release_sweep_app() -> TldwCli:
    app = _build_test_app()
    app.app_config["_first_run"] = False
    app._initial_tab_value = "home"
    return app


def _screen_text(app: TldwCli) -> str:
    content = app.screen.query_one("#screen-content")
    pieces: list[str] = []
    for widget in content.query(Static):
        pieces.append(str(widget.renderable))
    for widget in content.query(Button):
        pieces.append(str(widget.label).strip())
    return "\n".join(piece for piece in pieces if piece.strip())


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
    suffix = f" for {context}" if context else ""
    raise AssertionError(f"condition was not met within {timeout_seconds:.1f}s{suffix}")


def _assert_destination_body_mounted(
    app: TldwCli, destination_id: str, size_label: str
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


def _visual_chrome_ready(app: TldwCli, destination_id: str) -> bool:
    try:
        nav_bar = app.screen.query_one(MainNavigationBar)
        nav_ids = tuple(
            button.id.removeprefix("nav-") for button in nav_bar.query(".nav-button")
        )
        if nav_ids != TOP_LEVEL_DESTINATION_IDS:
            return False
        # The docked overflow hint mounts a tick after the nav strip; treat
        # the chrome as incomplete until it is present too.
        if len(app.screen.query("#nav-overflow-hint")) != 1:
            return False
        if not nav_bar.query_one(f"#nav-{destination_id}", Button).has_class(
            "is-active"
        ):
            return False
        content = app.screen.query_one("#screen-content")
        # `all`, not `any`: chrome (nav bar, overflow hint) can be ready
        # before a screen's own body is -- Lab defers its body past first
        # paint by design (LabScreen mounts it from `call_after_refresh` so
        # a ~500-700 ms compose never blocks first paint) -- so every one of
        # the destination's body selectors must be present, not just one of
        # them, before the sweep proceeds to snapshot it. Generic over every
        # destination, not just "lab", so a future lazily-mounted screen is
        # covered too.
        return all(
            list(content.query(selector))
            for selector in DESTINATION_BODY_SELECTORS[destination_id]
        )
    except (NoMatches, QueryError, TooManyMatches):
        # During async recomposition, expected query misses mean the chrome is not ready yet.
        return False


async def _assert_visual_snapshot_is_healthy(
    app: TldwCli, destination_id: str, size_label: str, pilot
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
        title=f"Phase 6.4 {size_label} {destination_id}", simplify=True
    )

    assert text.strip(), f"{destination_id} rendered empty content at {size_label}"
    assert "<svg" in svg
    assert "</svg>" in svg
    assert len(svg) > 1_000
    for broken_text in BROKEN_TEXT_PATTERNS:
        assert broken_text not in text
        assert broken_text not in svg
    assert RAW_OBJECT_REPR.search(text) is None
    assert RAW_OBJECT_REPR.search(svg) is None


def _metadata(text: str) -> dict:
    match = re.search(
        r"<!-- PHASE_6_4_FOCUS_VISUAL_METADATA:BEGIN -->\s*```json\s*(.*?)\s*```\s*"
        r"<!-- PHASE_6_4_FOCUS_VISUAL_METADATA:END -->",
        text,
        re.DOTALL,
    )
    assert match is not None
    return json.loads(match.group(1))


def _markdown_table_row(markdown: str, first_cell_text: str) -> list[str]:
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line.startswith("|") or first_cell_text not in line:
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells and cells[0] == first_cell_text:
            return cells
    raise AssertionError(f"Missing markdown table row for {first_cell_text!r}")


@pytest.mark.parametrize(("size_label", "size"), TERMINAL_SIZE_MATRIX)
@pytest.mark.asyncio
async def test_phase6_visual_chrome_survives_release_terminal_size_matrix(
    size_label: str,
    size: tuple[int, int],
) -> None:
    app = _build_release_sweep_app()

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=size) as pilot:
            await _wait_until(
                pilot,
                lambda: (
                    app.current_tab == "home"
                    and app.screen.__class__.__name__ == "HomeScreen"
                ),
                context=f"{size_label}:home",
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
                    lambda destination_id=destination.destination_id: (
                        _visual_chrome_ready(app, destination_id)
                    ),
                    context=f"{size_label}:{destination.destination_id}:visual-chrome",
                )

                await _assert_visual_snapshot_is_healthy(
                    app, destination.destination_id, size_label, pilot
                )


def test_phase6_visual_body_selectors_cover_top_level_destinations() -> None:
    assert set(DESTINATION_BODY_SELECTORS) == set(TOP_LEVEL_DESTINATION_IDS)


@pytest.mark.asyncio
async def test_phase6_home_keyboard_focus_reaches_navigation_and_primary_action() -> (
    None
):
    app = _build_release_sweep_app()

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 42)) as pilot:
            await _wait_until(
                pilot,
                lambda: (
                    app.current_tab == "home"
                    and app.screen.__class__.__name__ == "HomeScreen"
                ),
            )

            for _ in range(24):
                if isinstance(app.focused, Button) and app.focused.id == "nav-home":
                    break
                await pilot.press("tab")
            await _wait_until(
                pilot,
                lambda: (
                    isinstance(app.focused, Button) and app.focused.id == "nav-home"
                ),
                context="focus:nav-home",
            )

            expected_focus_ids = [
                *(
                    f"nav-{destination_id}"
                    for destination_id in TOP_LEVEL_DESTINATION_IDS
                ),
            ]
            observed_focus_ids: list[str] = []
            for _ in range(24):
                focused = app.focused
                assert isinstance(focused, Button)
                assert focused.id is not None
                if focused.id == "home-primary-action":
                    break
                if focused.id.startswith("nav-") and focused.id != "nav-overflow-hint":
                    assert not focused.has_class("nav-button-clip-ghost")
                    observed_focus_ids.append(focused.id)
                await pilot.press("tab")

            for _ in range(24):
                if (
                    isinstance(app.focused, Button)
                    and app.focused.id == "home-primary-action"
                ):
                    break
                await pilot.press("tab")
            await _wait_until(
                pilot,
                lambda: (
                    isinstance(app.focused, Button)
                    and app.focused.id == "home-primary-action"
                ),
                context="focus:home-primary-action",
            )
            focused = app.focused
            assert isinstance(focused, Button)
            assert str(focused.label).strip()

            assert observed_focus_ids
            assert observed_focus_ids[0] == "nav-home"
            assert len(observed_focus_ids) == len(set(observed_focus_ids))
            assert [
                expected_focus_ids.index(focus_id) for focus_id in observed_focus_ids
            ] == sorted(
                expected_focus_ids.index(focus_id) for focus_id in observed_focus_ids
            )

            overflow_hint = app.screen.query_one("#nav-overflow-hint", Button)
            overflow_hint.focus()
            await pilot.press("enter")
            await _wait_until(
                pilot,
                lambda: app.screen.__class__.__name__ == "NavOverflowMenu",
                context="navigation overflow menu",
            )
            assert [
                button.id
                for button in app.screen.query(".nav-overflow-destination")
                if isinstance(button, Button)
            ] == [
                f"nav-overflow-{destination_id}"
                for destination_id in TOP_LEVEL_DESTINATION_IDS
            ]
            assert any(binding.key == "ctrl+p" for binding in TldwCli.BINDINGS)
