"""Names, paths and titles in the vendored file picker paint literally (TASK-34401.1).

``FileSystemPickerScreen`` (``Third_Party/textual_fspicker/base_dialog.py``),
behind ``FileOpen``, ``FileSave`` and ``SelectDirectory``, passed the caller's
title, directory names, typed paths and recent locations to surfaces that parse
markup: the border title, the current-path ``Label``, breadcrumb ``Button``
labels and tooltips, the recent-locations ``Label`` rows and ``notify()`` toasts.
A title holding ``[/]`` or a folder named ``[x=y]z`` raised ``MarkupError``
while the dialog was drawn (render-time errors exit the app); ``[b]x`` painted
a bold ``x``; ``[@click=app.quit]x`` painted a live click action. PR #4122
(TASK-34401) fixes the same surfaces in ``EnhancedFileDialog`` only.

Each test drives a real dialog over real folders under ``tmp_path`` and reads
what is painted. The names are legal on Windows and POSIX; ``/`` cannot be
part of one name, so ``[/]`` reaches the picker through the title.
"""

from __future__ import annotations

import pytest
from textual.app import App
from textual.content import Content
from textual.widgets import Button, Input, Label, Static
from textual.widgets._toast import Toast

from Tests.UI.roleplay_frame_harness import click_meta_cells, painted_rows
from tldw_chatbook.Third_Party.textual_fspicker import FileOpen, SelectDirectory
from tldw_chatbook.Third_Party.textual_fspicker.parts import DirectoryNavigation
from tldw_chatbook.Widgets import enhanced_file_picker as efp

# Legal as a file or directory name on every platform the app ships on.
DIR_NAMES = ("[b]x", "[x=y]z", "[@click=app.quit]x")
# A caller's title is free text, so a stray close tag can reach it too.
TITLE_TEXTS = ("[/]", *DIR_NAMES)
CONTEXT = "markup_names"
SIZE = (160, 50)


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


@pytest.mark.asyncio
@pytest.mark.parametrize("dialog_class", [FileOpen, SelectDirectory])
@pytest.mark.parametrize("text", TITLE_TEXTS)
async def test_the_title_paints_literally(dialog_class, text, tmp_path):
    title = f"Replace {text} visual"
    dialog = dialog_class(tmp_path, title=title)
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        frame = dialog.query_one("#file-system-picker-dialog")
        assert Content.from_markup(frame.border_title).plain == title
        assert title in _painted(app)
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", DIR_NAMES)
async def test_current_path_label_paints_the_path_literally(name, tmp_path):
    folder = tmp_path / name
    folder.mkdir()
    dialog = FileOpen(folder, title="Open")
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        path_label = dialog.query_one("#current_path_display", Label)
        assert str(path_label.render()) == str(folder)
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", DIR_NAMES)
async def test_breadcrumb_label_and_tooltip_paint_the_folder_literally(name, tmp_path):
    folder = tmp_path / name
    inner = folder / "inner"
    inner.mkdir(parents=True)
    dialog = FileOpen(inner, title="Open")
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        crumbs = list(dialog.query(".breadcrumb-btn").results(Button))
        crumb = crumbs[-2]
        assert str(crumb.render()) == name
        assert await _render_like_a_tooltip(app, pilot, crumb.tooltip) == str(folder)
        assert name in _painted(app)
        assert click_meta_cells(app.screen) == []

        # The crumb still takes the user to its own folder.
        crumb.press()
        await _settle(pilot)
        assert dialog.query_one(DirectoryNavigation).location == folder
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", DIR_NAMES)
async def test_recent_locations_paint_the_path_literally(name, tmp_path, monkeypatch):
    folder = tmp_path / name
    folder.mkdir()
    stored = {
        ("filepicker", f"recent_{CONTEXT}"): [
            {"name": name, "path": str(folder), "type": "directory"}
        ]
    }
    monkeypatch.setattr(
        efp,
        "get_cli_setting",
        lambda section, key, default=None: stored.get((section, key), default),
    )
    dialog = SelectDirectory(tmp_path, title="Choose", notes_context=CONTEXT)
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        dialog.action_show_recent()
        await _settle(pilot)
        rows = [str(label.render()) for label in dialog.query("#recent-list Label")]
        assert rows == [str(folder)]
        assert name in _painted(app)
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", DIR_NAMES)
async def test_bookmark_toast_quotes_the_folder_name_literally(name, tmp_path):
    folder = tmp_path / name
    folder.mkdir()
    dialog = FileOpen(folder, title="Open")
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        await pilot.press("ctrl+d")
        await _settle(pilot)
        assert f"Bookmarked: {name}" in _toasts(app)
        assert click_meta_cells(app.screen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", DIR_NAMES)
async def test_typed_missing_path_toast_quotes_the_path_literally(name, tmp_path):
    dialog = FileOpen(tmp_path, title="Open")
    app = _Host(dialog)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await _settle(pilot)
        await pilot.press("ctrl+l")
        await _settle(pilot)
        typed = dialog.query_one("#path-input", Input)
        assert typed.has_focus
        typed.value = str(tmp_path / f"missing{name}")
        await pilot.press("enter")
        await _settle(pilot)
        missing = (tmp_path / f"missing{name}").resolve()
        assert f"Path does not exist: {missing}" in _toasts(app)
        assert click_meta_cells(app.screen) == []
