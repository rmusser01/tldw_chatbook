"""AudioBook: the primary action must be reachable.

Measured on the running view: `generate-audiobook-btn` sat at y=40 in a
26-row viewport, after eight collapsible groups, with 29 of 35 controls
below the fold. The same defect Settings had, and the same fix -- the
actions go in a strip above the scroll region, so they stay on screen
whatever is expanded below.

The spec asks for this view's collapsible structure to be KEPT; it is
already the closest to the Console grammar. Only the actions move.
"""

from __future__ import annotations

import time

import pytest
from textual.widgets import Button, Collapsible, TextArea

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.TTS.audiobook_generator import Chapter, Character
from tldw_chatbook.UI.Screens.stts_screen import STTSScreen
from tldw_chatbook.UI.STTS_Window import AudioBookGenerationWidget


async def _open_audiobook(app, pilot):
    screen = STTSScreen(app)
    await app.push_screen(screen)
    await pilot.pause()
    row = next(
        b
        for b in screen.query(Button)
        if getattr(b, "lab_view_key", None) == "audiobook"
    )
    row.press()
    for _ in range(8):
        await pilot.pause()
    return screen


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(200, 60), (80, 24)])
@private_profile_test
async def test_generate_is_reachable_without_scrolling(request, size):
    """It is the reason the view exists; it measured at y=40 of 26."""
    app = _build_test_app()
    async with app.run_test(size=size) as pilot:
        screen = await _open_audiobook(app, pilot)
        body = screen.query_one("#lab-body")
        generate = screen.query_one("#generate-audiobook-btn", Button)
        assert body.region.contains_region(generate.region), (
            f"Generate below the fold at {size}: y={generate.region.y}"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_export_stays_beside_generate(request):
    """Export acts on what Generate produced; separating them puts the
    second half of one task several screens from the first."""
    app = _build_test_app()
    async with app.run_test(size=(200, 60)) as pilot:
        screen = await _open_audiobook(app, pilot)
        body = screen.query_one("#lab-body")
        export = screen.query_one("#audiobook-export-btn", Button)
        assert body.region.contains_region(export.region)


@pytest.mark.asyncio
@private_profile_test
async def test_the_collapsible_structure_survives(request):
    """The spec keeps this view's grouping. Only the actions move."""
    app = _build_test_app()
    async with app.run_test(size=(200, 60)) as pilot:
        screen = await _open_audiobook(app, pilot)
        assert len(list(screen.query(Collapsible))) >= 5


async def _open_audiobook_as_start_screen(app, pilot, seconds=60.0):
    """Let the app open Speech itself, and return the settled screen.

    A screen pushed while the app starts shares its rows with the app's first
    screen for a moment: the pane then has 21 rows instead of 49.
    """
    deadline = time.monotonic() + seconds
    while not (
        isinstance(app.screen, STTSScreen)
        and (rows := [b for b in app.screen.query(Button) if _opens_audiobook(b)])
    ):
        assert time.monotonic() < deadline, app.screen_stack
        await pilot.pause(0.02)
    rows[0].press()
    # The view fills in its provider, format and voice shortly after it is mounted.
    while [
        s.value
        for s in app.screen.query("#audiobook-format-select, #narrator-voice-select")
    ] != ["alloy", "m4b"]:
        assert time.monotonic() < deadline, "the audiobook view never settled"
        await pilot.pause(0.02)
    return app.screen


def _opens_audiobook(button):
    return getattr(button, "lab_view_key", None) == "audiobook"


async def _wait_until_whole(pilot, screen, widget, scroll=None, seconds=15.0):
    """Wait until every row of ``widget``, borders included, is painted.

    ``scroll`` runs before each look, as the layout may still be moving.
    """
    deadline = time.monotonic() + seconds
    while True:
        if scroll is not None:
            scroll(widget, top=True, animate=False)
            await pilot.pause()
        try:
            geometry = screen.find_widget(widget)
        except Exception:  # noqa: BLE001 -- not in the compositor map: not painted
            geometry = None
        if geometry is not None:
            region = geometry.region
            if 0 < region.height == region.intersection(geometry.clip).height:
                return
        assert time.monotonic() < deadline, f"#{widget.id} is cut: {geometry}"
        await pilot.pause(0.02)


@pytest.mark.asyncio
@private_profile_test
async def test_text_and_chapters_have_rows_to_read(request):
    """Both had none: the text box took a share of a full column, and the
    editor took 100% of a group that has no height of its own. The log at the
    end lost its last five rows, the newest lines, below the pane."""
    app = _build_test_app("stts")
    async with app.run_test(size=(200, 60)) as pilot:
        screen = await _open_audiobook_as_start_screen(app, pilot)
        screen.query_one("#chapter-editor-widget").set_chapters(
            [
                Chapter(
                    number=i,
                    title=f"Title {i}",
                    content="Some words.\n" * 40,
                    start_position=0,
                    end_position=0,
                )
                for i in range(1, 21)
            ]
        )
        screen.query_one("#content-preview", TextArea).text = "Some words.\n" * 40
        column = screen.query_one(".audiobook-container")
        for selector, rows in (
            ("#content-preview", 8),
            ("#chapter-table", 20),
            ("#chapter-pattern-input", 1),
            ("#chapter-title-input", 1),
            ("#chapter-voice-select", 3),
            ("#narrator-notes", 1),
            ("#chapter-preview", 6),
            ("#preview-audio-btn", 1),
            ("#audiobook-generation-log", 13),
        ):
            widget = screen.query_one(selector)
            await _wait_until_whole(pilot, screen, widget, column.scroll_to_widget)
            assert widget.content_size.height >= rows, (selector, widget.content_size)


@pytest.mark.asyncio
@private_profile_test
async def test_voice_assignment_shows_all_its_parts(request):
    """It took 100% of a group that is as tall as its content: 8 rows, with one
    character in the table. Its parts open and its list grows, so nothing may
    be cut with everything open and a voice for each of 20 characters."""
    app = _build_test_app("stts")
    async with app.run_test(size=(200, 60)) as pilot:
        screen = await _open_audiobook_as_start_screen(app, pilot)
        voices = screen.query_one("#character-voice-widget")
        for group in (*voices.ancestors, *voices.query(Collapsible)):
            if isinstance(group, Collapsible):
                group.collapsed = False
        voices.characters = [
            Character(name=f"Name{i}", voice="narrator") for i in range(1, 21)
        ]
        voices.query_one("#bulk-voice-select").value = "nova"
        voices.query_one("#apply-all-btn", Button).press()
        column = screen.query_one(".audiobook-container")
        for selector, rows in (
            ("#narrator-voice-select", 3),
            ("#multi-voice-switch", 1),
            ("#auto-detect-switch", 1),
            ("#detect-characters-btn", 1),
            ("#add-character-btn", 1),
            ("#character-table", 16),  # The header takes one.
            ("#remove-character-btn", 1),
            ("#reset-voices-btn", 1),
            ("#selected-character-name", 1),
            ("#character-voice-select", 3),
            ("#voice-speed-input", 1),
            ("#voice-pitch-input", 1),
            ("#voice-style-select", 3),
            ("#sample-text-area", 5),
            ("#preview-voice-btn", 1),
            ("#save-assignment-btn", 1),
            ("#bulk-voice-select", 3),
            ("#apply-all-btn", 1),
            ("#apply-selected-btn", 1),
            ("#assignment-summary", 20),
        ):
            widget = screen.query_one(selector)
            await _wait_until_whole(pilot, screen, widget, column.scroll_to_widget)
            painted = screen.find_widget(widget)
            assert painted.clip.contains_region(painted.region), (selector, painted)
            assert widget.content_size.height >= rows, (selector, widget.content_size)


@pytest.mark.asyncio
@private_profile_test
async def test_generate_brings_its_log_into_view(request, monkeypatch):
    """With rows for the text and the chapters, the log starts below the fold."""
    from tldw_chatbook.Event_Handlers.STTS_Events.stts_events import STTSEventHandler

    async def no_speech(self, event):
        return None

    monkeypatch.setattr(STTSEventHandler, "handle_audiobook_generate", no_speech)
    app = _build_test_app("stts")
    async with app.run_test(size=(200, 60)) as pilot:
        screen = await _open_audiobook_as_start_screen(app, pilot)
        screen.query_one("#content-preview", TextArea).disabled = False
        screen.query_one("#content-preview", TextArea).text = "Some words."
        pane = screen.query_one(AudioBookGenerationWidget)
        deadline = time.monotonic() + 15.0
        while pane.content_text != "Some words.":
            assert time.monotonic() < deadline, "the view never took the text"
            await pilot.pause(0.02)
        generate = screen.query_one("#generate-audiobook-btn", Button)
        generate.press()
        await _wait_until_whole(
            pilot, screen, screen.query_one("#audiobook-generation-log")
        )
        assert generate.disabled
