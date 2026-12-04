"""TASK-34000.33 (L-30a): the Import footer's Enter chip and the Start label are honest, at 160x45.

Owner ruling 2026-12-03 (folders two-step, amending TASK-34000.20's AC#3 for
folders; extended to Start by ruling Q4): a single file keeps arm-and-fire
with the chip "check, then import"; a folder's first press -- Enter or Start
-- only checks and shows its file count ("import N files" / "Import N
files"), and the second imports; a blank field has no Enter chip. The review
saw "enter check this path" while Enter imported a 60-file folder.

The last two tests (fix round 1, I1) click Start with the real mouse; they
lived in ``test_library_ingest_enter_chip_click.py`` until the final review
(I-2a) merged them here, so the PR's changed test files fit PR CI's light
lane (20 files) -- same feature, same harness.
"""

from __future__ import annotations

import time

import pytest
from textual.widgets import Button

from Tests.UI.test_library_ingest_tilde_path_and_enter_waits import (
    EXISTING,
    _gate_precheck,
    _home_with_fixture,
    _import_canvas,
    _painted,
    _type_path,
    _wait_for_precheck,
)
from Tests.UI.test_library_shell import (
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.UI.Screens import library_screen as library_screen_module
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SIZE = (160, 45)


def _enter_chip(screen) -> str | None:
    """The footer's Enter description, or None when no Enter chip is shown."""
    for part in screen.query_one(AppFooterStatus).shortcut_text.split(" | "):
        if part.startswith("enter "):
            return part[len("enter "):]
    return None


def _start_label(screen) -> str:
    return str(screen.query_one("#library-ingest-start", Button).label)


def _open(tmp_path, monkeypatch, *, gated: bool):
    submitted: list = []
    toasts: list[str] = []
    gate = _gate_precheck(monkeypatch) if gated else None
    app, screen, host = _import_canvas(tmp_path, submitted, monkeypatch, toasts)
    return submitted, toasts, gate, host


def _bulk3(tmp_path, monkeypatch):
    """A three-file folder under a ``~`` path, so ``_gate_precheck`` can hold its check."""
    _home_with_fixture(tmp_path, monkeypatch)
    folder = tmp_path / "fixtures" / "bulk3"
    folder.mkdir()
    for n in range(3):
        (folder / f"note-{n}.md").write_text(f"# Note {n}\n\nBody {n}.\n", encoding="utf-8")
    return folder


async def test_a_blank_path_has_no_enter_chip(tmp_path, monkeypatch):
    """RED on dev: "enter check this path" with nothing to check."""
    submitted, toasts, _gate, host = _open(tmp_path, monkeypatch, gated=False)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _wait_for_condition(
            pilot,
            lambda: "esc back" in screen.query_one(AppFooterStatus).shortcut_text,
            timeout=10.0,
            message="the Import footer never registered",
        )
        assert _enter_chip(screen) is None


async def test_the_enter_chip_follows_each_keystroke_before_any_check(tmp_path, monkeypatch):
    """RED on dev: the chip still named the blank field's action (stale until the check)."""
    _home_with_fixture(tmp_path, monkeypatch)
    submitted, toasts, gate, host = _open(tmp_path, monkeypatch, gated=True)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        path_input = await _wait_for_selector(screen, pilot, "#library-ingest-path")

        await _type_path(screen, pilot, EXISTING)

        # The check is held, so only the keystroke itself can have moved it.
        assert screen._ingest_state.form.preflight is None
        assert screen.focused is path_input
        assert _enter_chip(screen) == "check, then import"

        gate.set()
        await _wait_for_precheck(screen, pilot)
        await _wait_for_condition(
            pilot,
            lambda: _enter_chip(screen) == "start import",
            timeout=10.0,
            message=lambda: f"chip after the check: {_enter_chip(screen)!r}",
        )
        assert submitted == []


async def test_enter_imports_only_when_its_chip_promised_an_import(tmp_path, monkeypatch):
    """AC#4. RED on dev: Enter imported while the chip read "check this path"."""
    handbook = _home_with_fixture(tmp_path, monkeypatch)
    submitted, toasts, gate, host = _open(tmp_path, monkeypatch, gated=True)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _type_path(screen, pilot, EXISTING)

        chip_at_press = _enter_chip(screen)
        await pilot.press("enter")
        gate.set()
        await _wait_for_condition(
            pilot, lambda: submitted, timeout=10.0,
            message="Enter on an existing file never imported (arm-and-fire)",
        )

        assert chip_at_press is not None and "import" in chip_at_press, (
            f"Enter imported while its chip said {chip_at_press!r}"
        )
        assert submitted[0]["source_path"] == str(handbook)
        assert toasts == []


async def test_a_folder_shows_its_file_count_and_the_second_enter_imports(tmp_path, monkeypatch):
    """AC#4, owner ruling. RED on dev: the first Enter imported the folder."""
    folder = _bulk3(tmp_path, monkeypatch)
    submitted, toasts, gate, host = _open(tmp_path, monkeypatch, gated=True)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _type_path(screen, pilot, "~/fixtures/bulk3")

        await pilot.press("enter")
        gate.set()
        await _wait_for_precheck(screen, pilot)
        await pilot.pause(0.5)
        assert submitted == [], "the first Enter imported a folder before its file count was on screen"

        assert screen._ingest_state.form.preflight.source_is_folder is True
        await _wait_for_condition(
            pilot,
            lambda: _enter_chip(screen) == "import 3 files",
            timeout=10.0,
            message=lambda: f"chip after the folder check: {_enter_chip(screen)!r}",
        )
        assert "3 files ·" in _painted(host), "the folder's file count is not on screen"

        await pilot.press("enter")
        await _wait_for_condition(
            pilot, lambda: submitted, timeout=10.0,
            message="the second Enter did not import the folder",
        )
        await pilot.pause(0.3)
        assert len(submitted) == 1
        assert submitted[0]["source_path"] == str(folder)
        assert toasts == []


async def test_an_armed_start_press_on_a_folder_shows_the_count_and_the_next_press_imports(
    tmp_path, monkeypatch
):
    """Ruling Q4: the folder two-step covers an armed Start press too.

    RED on dev: the armed Start press imported the folder when its check landed.
    """
    folder = _bulk3(tmp_path, monkeypatch)
    submitted, toasts, gate, host = _open(tmp_path, monkeypatch, gated=True)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _type_path(screen, pilot, "~/fixtures/bulk3")
        assert _start_label(screen) == "Start import"

        screen.query_one("#library-ingest-start", Button).press()
        await pilot.pause()
        gate.set()
        await _wait_for_precheck(screen, pilot)
        await pilot.pause(0.5)
        assert submitted == [], "the armed Start press imported a folder before its count was shown"

        await _wait_for_condition(
            pilot,
            lambda: _start_label(screen) == "Import 3 files",
            timeout=10.0,
            message=lambda: f"Start label after the folder check: {_start_label(screen)!r}",
        )
        assert "3 files ·" in _painted(host)

        screen.query_one("#library-ingest-start", Button).press()
        await _wait_for_condition(
            pilot, lambda: submitted, timeout=10.0,
            message="the second Start press did not import the folder",
        )
        await pilot.pause(0.3)
        assert len(submitted) == 1
        assert submitted[0]["source_path"] == str(folder)
        assert toasts == []


# ---------------------------------------------------------------------------
# Fix round 1, I1: a real click on "Import N files" imports.
#
# Mouse-down moves focus from the path field to Start, and the blur re-checks
# the same text; the click's press then waits on that re-check. The folder
# two-step (owner ruling 2026-12-03) must not swallow it: the user clicked a
# button that already showed the count, so the press imports when the re-check
# finds the same folder -- and shows the new count when the folder changed.
# The scan is slowed (0.6 s, a 60-file folder on a slow disk) so the press
# always lands while the re-check runs; a ``Button.press()`` never moves focus
# and could not see this (the review's probe, 2026-12-03). The slowed scan
# also delays the readiness check a submit runs before it reaches the job
# seam, so every wait on ``submitted`` is a deadline, never a fixed pause.
# ---------------------------------------------------------------------------


def _slow_rechecks(monkeypatch) -> list[str]:
    """Let the first (debounced) check run at once; hold every later one 0.6 s."""
    calls: list[str] = []
    real_analyze = library_screen_module.analyze_path

    def slow_analyze(path, **kwargs):
        calls.append(str(path))
        if len(calls) > 1:
            time.sleep(0.6)
        return real_analyze(path, **kwargs)

    monkeypatch.setattr(library_screen_module, "analyze_path", slow_analyze)
    return calls


async def _counted(screen, pilot, folder, count: int) -> None:
    """Type the folder, let its debounced count land, caret still in the field."""
    path_input = await _wait_for_selector(screen, pilot, "#library-ingest-path")
    await _type_path(screen, pilot, str(folder))
    await _wait_for_condition(
        pilot,
        lambda: _start_label(screen) == f"Import {count} files",
        timeout=10.0,
        message=lambda: f"Start label before the click: {_start_label(screen)!r}",
    )
    assert screen.focused is path_input


async def test_a_click_on_a_counted_folder_imports_it(tmp_path, monkeypatch):
    """RED on 337983554d: the blur re-check armed the click and the folder
    rule dropped it -- "Import 3 files" was clicked and nothing imported."""
    folder = _bulk3(tmp_path, monkeypatch)
    calls = _slow_rechecks(monkeypatch)
    submitted, toasts, _gate, host = _open(tmp_path, monkeypatch, gated=False)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _counted(screen, pilot, folder, 3)
        checks_before = len(calls)

        await pilot.click("#library-ingest-start")
        await _wait_for_condition(
            pilot, lambda: submitted, timeout=10.0,
            message="a click on 'Import 3 files' did not import the folder",
        )
        await pilot.pause(0.3)

        assert len(calls) > checks_before, "the click never re-checked the folder"
        assert len(submitted) == 1
        assert submitted[0]["source_path"] == str(folder)
        assert toasts == []


async def test_a_click_after_the_folder_changed_shows_the_new_count(tmp_path, monkeypatch):
    """The count on the button is the one the press imports: a file added
    after the count was shown makes the click show "Import 4 files" instead,
    and the next click imports."""
    folder = _bulk3(tmp_path, monkeypatch)
    calls = _slow_rechecks(monkeypatch)
    submitted, toasts, _gate, host = _open(tmp_path, monkeypatch, gated=False)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _counted(screen, pilot, folder, 3)
        (folder / "note-3.md").write_text("# Note 3\n\nBody 3.\n", encoding="utf-8")
        checks_before = len(calls)

        await pilot.click("#library-ingest-start")
        await _wait_for_condition(
            pilot,
            lambda: submitted or _start_label(screen) == "Import 4 files",
            timeout=10.0,
            message=lambda: f"Start label after the click: {_start_label(screen)!r}",
        )
        # Longer than the slowed readiness check, so a submit this press
        # started would have reached the seam by now.
        await pilot.pause(1.5)
        assert len(calls) > checks_before
        assert submitted == [], "the click imported a folder that changed after its count was shown"

        await pilot.click("#library-ingest-start")
        await _wait_for_condition(
            pilot, lambda: submitted, timeout=10.0,
            message="the second click did not import the folder",
        )
        await pilot.pause(0.3)
        assert len(submitted) == 1
        assert submitted[0]["source_path"] == str(folder)
        assert toasts == []
