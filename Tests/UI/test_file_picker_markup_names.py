"""Filesystem and stored text in the shared file picker paints literally (TASK-34401).

``EnhancedFileDialog`` (every screen's import/export picker) used to pass
directory names, typed paths, bookmark and recent names, error text and the
caller's title to surfaces that parse Rich markup: Button labels, tooltips,
``Label``/``Static`` text, ``notify()`` toasts and the border title. A name
holding ``[/]`` raised ``MarkupError`` while painting (which exits the app);
``[b]x`` painted as a bold ``x``; ``[@click=app.quit]x`` painted a clickable
action. Each test below drives the real picker against real files under
``tmp_path`` and reads what was painted.

Directory and file names here are legal on Windows and POSIX. ``/`` cannot
be part of one name, so ``[/]`` reaches the picker through stored text
(bookmarks, recents) and titles; on POSIX a path whose components are
``x[`` and ``]y`` also carries it.
"""

from __future__ import annotations

import sys

import pytest
from textual.app import App
from textual.content import Content
from textual.widgets import Button, Input, ListView, Static
from textual.widgets._toast import Toast

from Tests.UI.roleplay_frame_harness import click_meta_cells, painted_rows
from tldw_chatbook.Widgets import enhanced_file_picker as efp
from tldw_chatbook.Widgets.enhanced_file_picker import (
    EnhancedFileOpen,
    EnhancedSelectDirectory,
    SearchableDirectoryNavigation,
)

# Legal as a file or directory name on every platform the app ships on.
DIR_NAMES = ("[b]x", "[x=y]z", "[@click=app.quit]x")
# Stored names (config text) can hold anything, a stray close tag included.
STORED_NAMES = ("[/]", *DIR_NAMES)
CONTEXT = "markup_names"
SIZE = (160, 50)


@pytest.fixture
def stored(monkeypatch):
    """Serve the picker's ``[filepicker]`` config from a dict; record writes."""
    values: dict[tuple[str, str], object] = {}

    def get_setting(section, key, default=None):
        return values.get((section, key), default)

    monkeypatch.setattr(efp, "get_cli_setting", get_setting)
    monkeypatch.setattr(efp, "save_setting_to_cli_config", lambda *a, **k: True)
    monkeypatch.setattr(efp, "save_settings_to_cli_config", lambda *a, **k: True)
    return values


class _Host(App[None]):
    def __init__(self, dialog) -> None:
        super().__init__()
        self._dialog = dialog

    async def on_mount(self) -> None:
        await self.push_screen(self._dialog)


async def _settle(pilot) -> None:
    await pilot.pause()
    await pilot.pause()


def _painted(app) -> str:
    return "\n".join(painted_rows(app.screen))


def _toasts(app) -> list[str]:
    return [str(toast.render()) for toast in app.screen.query(Toast)]


async def _render_like_a_tooltip(app, pilot, tooltip) -> str:
    """Paint ``tooltip`` the way Textual's tooltip timer does (``Static.update``
    on a markup-on ``Static``)."""
    probe = Static(id="tooltip-probe")
    await app.screen.mount(probe)
    probe.update(tooltip)
    await _settle(pilot)
    text = str(probe.render())
    await probe.remove()
    return text


def _folder_cases():
    yield from DIR_NAMES
    # Components ``x[`` and ``]y``: the joined POSIX path holds ``[/]``.
    yield pytest.param(
        "x[/]y",
        marks=pytest.mark.skipif(
            sys.platform == "win32", reason="'/' joins components on POSIX only"
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("name", list(_folder_cases()))
async def test_breadcrumb_label_and_tooltip_paint_the_path_literally(
    name, tmp_path, stored
):
    folder = tmp_path / name
    folder.mkdir(parents=True)
    dialog = EnhancedFileOpen(location=folder, title="Open", context=CONTEXT)
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        crumb = list(dialog.query(".breadcrumb-btn").results(Button))[-1]
        assert crumb.data.name == folder.name
        assert str(crumb.render()) == folder.name
        assert folder.name in _painted(app)
        assert await _render_like_a_tooltip(app, pilot, crumb.tooltip) == str(
            crumb.data
        )
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", list(_folder_cases()))
async def test_clicking_a_breadcrumb_with_markup_brackets_navigates_to_the_real_folder(
    name, tmp_path, stored
):
    folder = (tmp_path / name).resolve()
    child = folder / "child"
    child.mkdir(parents=True)
    dialog = EnhancedFileOpen(location=child, title="Open", context=CONTEXT)
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        crumbs = list(dialog.query(".breadcrumb-btn").results(Button))
        target = next(btn for btn in crumbs if btn.data.resolve() == folder)
        target.press()
        await _settle(pilot)
        dir_nav = dialog.query_one(SearchableDirectoryNavigation)
        assert dir_nav.location.resolve() == folder
        repainted = list(dialog.query(".breadcrumb-btn").results(Button))[-1]
        assert str(repainted.render()) == folder.name
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
async def test_listing_paints_entry_names_literally(tmp_path, stored):
    """The listing already built literal ``Text`` rows before TASK-34401; this
    pins it beside the surfaces that did not."""
    for name in DIR_NAMES:
        (tmp_path / f"d{name}").mkdir()
        (tmp_path / f"f{name}.txt").write_text("x", encoding="utf-8")
    dialog = EnhancedFileOpen(location=tmp_path, title="Open", context=CONTEXT)
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        painted = _painted(app)
        for name in DIR_NAMES:
            assert f"d{name}" in painted
            assert f"f{name}.txt" in painted
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("text", STORED_NAMES)
async def test_the_title_paints_literally(text, tmp_path, stored):
    title = f"Replace {text} Persona Visual"
    dialog = EnhancedFileOpen(location=tmp_path, title=title, context=CONTEXT)
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        frame = dialog.query_one("#enhanced-file-dialog")
        assert Content.from_markup(frame.border_title).plain == title
        assert title in _painted(app)
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", STORED_NAMES)
async def test_recent_and_bookmark_labels_paint_stored_names_literally(
    name, tmp_path, stored
):
    stored[("filepicker", f"bookmarks_{CONTEXT}")] = [
        {"name": name, "path": str(tmp_path), "icon": "📁"}
    ]
    stored[("filepicker", f"recent_{CONTEXT}")] = [
        {"name": name, "path": str(tmp_path), "type": "directory"}
    ]
    dialog = EnhancedFileOpen(location=tmp_path, title="Open", context=CONTEXT)
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        dialog.action_show_recent()
        await _settle(pilot)
        recent = [str(label.render()) for label in dialog.query(".recent-item")]
        assert recent == [f"📁 {name} - {tmp_path}"]
        assert name in _painted(app)
        assert click_meta_cells(app.screen) == []

        dialog.action_toggle_bookmarks()
        await _settle(pilot)
        shown = name if len(name) <= 15 else name[:12] + "..."
        marks = [str(label.render()) for label in dialog.query(".bookmark-item")]
        assert marks == [shown]
        assert shown in _painted(app)
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", DIR_NAMES)
async def test_bookmark_toasts_quote_the_directory_name_literally(
    name, tmp_path, stored
):
    stored[("filepicker", f"bookmarks_{CONTEXT}")] = []
    folder = tmp_path / name
    folder.mkdir()
    dialog = EnhancedFileOpen(location=folder, title="Open", context=CONTEXT)
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        dialog.action_bookmark_current()
        dialog.action_bookmark_current()
        await _settle(pilot)
        toasts = _toasts(app)
        assert f"Added bookmark: {name}" in toasts
        assert f"Removed bookmark: {name}" in toasts
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", STORED_NAMES)
async def test_jump_toast_quotes_the_stored_bookmark_name_literally(
    name, tmp_path, stored
):
    stored[("filepicker", f"bookmarks_{CONTEXT}")] = [
        {"name": name, "path": str(tmp_path), "icon": "📁"}
    ]
    dialog = EnhancedFileOpen(location=tmp_path, title="Open", context=CONTEXT)
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        dialog.action_jump_bookmark("1")
        await _settle(pilot)
        assert f"Jumped to: {name}" in _toasts(app)
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", list(_folder_cases()))
async def test_gone_bookmark_toast_quotes_the_path_literally(name, tmp_path, stored):
    gone = tmp_path / f"gone{name}"
    stored[("filepicker", f"bookmarks_{CONTEXT}")] = [
        {"name": "Gone", "path": str(gone), "icon": "📁"}
    ]
    dialog = EnhancedFileOpen(location=tmp_path, title="Open", context=CONTEXT)
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        dialog.action_toggle_bookmarks()
        await _settle(pilot)
        bookmarks = dialog.query_one("#bookmarks-list", ListView)
        bookmarks.focus()
        bookmarks.index = 0
        await pilot.press("enter")
        await _settle(pilot)
        assert f"Path no longer exists: {gone}" in _toasts(app)
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", list(_folder_cases()))
async def test_typed_missing_path_toast_quotes_the_path_literally(
    name, tmp_path, stored
):
    dialog = EnhancedFileOpen(location=tmp_path, title="Open", context=CONTEXT)
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        dialog.action_focus_path_input()
        await _settle(pilot)
        typed = dialog.query_one("#path-input", Input)
        assert typed.has_focus
        typed.value = str(tmp_path / f"missing{name}")
        await pilot.press("enter")
        await _settle(pilot)
        missing = (tmp_path / f"missing{name}").resolve()
        assert f"Path does not exist: {missing}" in _toasts(app)
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", DIR_NAMES)
async def test_error_line_quotes_the_typed_name_literally(name, tmp_path, stored):
    (tmp_path / name).write_text("not a folder", encoding="utf-8")
    dialog = EnhancedSelectDirectory(location=tmp_path, context=CONTEXT)
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        typed = dialog.query_one("#dir-path-input", Input)
        typed.focus()
        typed.value = name
        await pilot.press("enter")
        await _settle(pilot)
        error_line = dialog.query_one("#error-line", Static)
        assert str(error_line.render()) == f"Not a directory: {name}"
        assert f"Not a directory: {name}" in _painted(app)
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
async def test_error_line_quotes_missing_close_tag_literally(tmp_path, stored):
    dialog = EnhancedSelectDirectory(location=tmp_path, context=CONTEXT)
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        typed = dialog.query_one("#dir-path-input", Input)
        typed.focus()
        typed.value = "[/]"
        await pilot.press("enter")
        await _settle(pilot)
        error_line = dialog.query_one("#error-line", Static)
        assert str(error_line.render()) == "Path not found: [/]"
        assert "Path not found: [/]" in _painted(app)
        assert click_meta_cells(app.screen) == []
