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
from textual.widgets import Button, TextArea

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.TTS.audiobook_generator import Chapter
from tldw_chatbook.UI.Screens.stts_screen import STTSScreen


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
        from textual.widgets import Collapsible

        assert len(list(screen.query(Collapsible))) >= 5


async def _wait_until_whole(pilot, screen, widget, seconds=15.0):
    """Wait until every row of ``widget``, borders included, is painted."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            geometry = screen.find_widget(widget)
        except Exception:  # noqa: BLE001 -- not in the compositor map: not painted
            geometry = None
        if geometry is not None and geometry.clip.contains_region(geometry.region):
            return
        assert time.monotonic() < deadline, f"#{widget.id} is cut: {geometry}"
        await pilot.pause(0.02)


@pytest.mark.asyncio
@private_profile_test
async def test_text_and_chapters_have_rows_to_read(request):
    """Both had none: the text box took a share of a full column, and the
    editor took 100% of a group that has no height of its own. The log at the
    end lost its last five rows, the newest lines, below the pane."""
    app = _build_test_app()
    async with app.run_test(size=(200, 60)) as pilot:
        screen = await _open_audiobook(app, pilot)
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
        for selector, rows in (
            ("#content-preview", 8),
            ("#chapter-table", 20),
            ("#chapter-title-input", 1),
            ("#chapter-voice-select", 3),
            ("#narrator-notes", 1),
            ("#chapter-preview", 6),
            ("#preview-audio-btn", 1),
            ("#audiobook-generation-log", 13),
        ):
            widget = screen.query_one(selector)
            widget.scroll_visible(animate=False)
            await _wait_until_whole(pilot, screen, widget)
            assert widget.content_size.height >= rows, (selector, widget.content_size)


@pytest.mark.asyncio
@private_profile_test
async def test_generate_brings_its_log_into_view(request, monkeypatch):
    """With rows for the text and the chapters, the log starts below the fold."""
    from tldw_chatbook.Event_Handlers.STTS_Events.stts_events import STTSEventHandler

    async def no_speech(self, event):
        return None

    monkeypatch.setattr(STTSEventHandler, "handle_audiobook_generate", no_speech)
    app = _build_test_app()
    async with app.run_test(size=(200, 60)) as pilot:
        screen = await _open_audiobook(app, pilot)
        screen.query_one("#content-preview", TextArea).disabled = False
        screen.query_one("#content-preview", TextArea).text = "Some words."
        await pilot.pause()
        generate = screen.query_one("#generate-audiobook-btn", Button)
        generate.press()
        await _wait_until_whole(
            pilot, screen, screen.query_one("#audiobook-generation-log")
        )
        assert generate.disabled
