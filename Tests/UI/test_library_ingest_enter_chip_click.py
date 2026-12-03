"""TASK-34000.33 (L-30a) fix round 1, I1: a real click on "Import N files" imports.

Mouse-down moves focus from the path field to Start, and the blur re-checks
the same text; the click's press then waits on that re-check. The folder
two-step (owner ruling 2026-12-03) must not swallow it: the user clicked a
button that already showed the count, so the press imports when the re-check
finds the same folder -- and shows the new count when the folder changed.
The scan is slowed (0.6 s, a 60-file folder on a slow disk) so the press
always lands while the re-check runs; a ``Button.press()`` never moves focus
and could not see this (the review's probe, 2026-12-03). The slowed scan
also delays the readiness check a submit runs before it reaches the job
seam, so every wait on ``submitted`` is a deadline, never a fixed pause.
"""

from __future__ import annotations

import time

import pytest

from Tests.UI.test_library_ingest_enter_chip import _bulk3, _open, _start_label
from Tests.UI.test_library_ingest_tilde_path_and_enter_waits import _type_path
from Tests.UI.test_library_shell import (
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.UI.Screens import library_screen as library_screen_module

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SIZE = (160, 45)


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
