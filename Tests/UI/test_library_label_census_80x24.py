"""TASK-34000.32 (S-16): Library labels fit at 80x24, or say they do not.

At 80x24 the review read the Reader's rows as "Find  Read later  Use in
Console  M" and "Read (selected)  Analysis  Highligh": Info and More off
the pane with nothing saying so. The action row now stacks (8b9041834f);
this file pins the mode row ("✓ Read", TASK-45400.7's unpadded mark) and,
from Task 5, a painted label census over the Library routes the review
named. Real app stylesheet throughout: a headless label test without it
passed while the label was cut (lesson TASK-34100.7).

The mode presses are the user's clicks, posted terminal-shaped
(``_terminal_click``); a programmatic ``press()`` is not the user's move.
Opening the Reader is setup, not the subject, and keeps ``press()``.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
from textual.widgets import Button

from Tests.UI.test_library_media_editor_dirty_escape import _terminal_click
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _build_test_app,
    _seed_conversations,
    _two_media_items,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)

pytestmark = pytest.mark.bootstrap_profile

MODES = (("read", "Read"), ("analysis", "Analysis"), ("highlights", "Highlights"), ("info", "Info"))

#: Task 3's reveal label on each host (``file_manager_reveal_label``).
REVEAL_LABELS = {
    "darwin": "Show in Finder",
    "win32": "Show in folder",
    "linux": "Show in folder",
}


def _painted(host, region) -> str:
    strips = list(host.screen._compositor.render_strips())
    return "\n".join(
        strips[y].crop(region.x, region.right).text
        for y in range(region.y, min(region.bottom, len(strips)))
    )


def painted_whole(painted: str, label: str) -> bool:
    """Whether ``label`` is painted exactly, bounded on both sides.

    TASK-34000.32 fix round 0: a bare ``label in painted`` read "Information
    ab" -- a longer label cut at the pane edge -- as "Info" painted whole.
    Whole means the exact label with no letter or digit before it, and no
    letter, digit or "…" after it (a run-on, or an ellipsis cut). A mark
    that is not a word character may sit beside it ("✓ Read", "○ Find",
    "More ▴"), and a label wrapped onto two lines never matches. Every
    region-level label check in this file goes through here, the census
    included.
    """
    return re.search(rf"(?<!\w){re.escape(label)}(?![\w…])", painted) is not None


def assert_painted_whole(painted: str, labels, *, context) -> None:
    """Assert every label in ``labels`` is :func:`painted_whole` in ``painted``."""
    missing = [label for label in labels if not painted_whole(painted, label)]
    assert not missing, (context, missing, painted)


async def _settle_paint(screen, pilot, *, passes: int = 20) -> None:
    """Wait for two identical consecutive frames.

    The Reader's primary row stacks on its first ``Resize`` (the viewer's
    ``on_resize``), so a frame painted after a single pause can be the
    pre-stack one (pre-flight D9).
    """
    previous = None
    for _ in range(passes):
        await pilot.pause()
        frame = "\n".join(strip.text for strip in screen._compositor.render_strips())
        if frame == previous:
            return
        previous = frame
    pytest.fail("the screen never painted two identical frames")


def _reader_host(media=None):
    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items() if media is None else media)
    return LibraryProductionCSSHarness(app)


async def _open_reader(screen, pilot) -> None:
    """Setup, not the subject: Browse ▸ Media, open row 1, wait for its detail."""
    screen.query_one("#library-row-browse-media", Button).press()
    row = await _wait_for_selector(screen, pilot, "#library-media-row-1")
    row.press()
    await _wait_for_condition(
        pilot,
        lambda: screen._media_state.reader_session.loaded_id is not None
        and screen._media_state.reader_session.pending_request is None
        and screen._media_state.detail is not None,
        message="the Reader never loaded row 1",
    )
    await _wait_for_selector(screen, pilot, "#library-media-reader-mode-toolbar")
    await _settle_paint(screen, pilot)


async def _wait_for_active_mode(screen, pilot, mode: str) -> None:
    """The "✓ " mark exists only on the rebuilt mode row (TASK-34000.32)."""
    await _wait_for_condition(
        pilot,
        lambda: str(
            screen.query_one(f"#library-media-reader-select-{mode}", Button).label
        ).startswith("✓ "),
        message=f"the {mode} tab never became the active one",
    )


def _painted_style(host, widget, text: str):
    """The painted style of the segment that carries ``text`` on ``widget``'s row."""
    strips = list(host.screen._compositor.render_strips())
    for segment in strips[widget.region.y]:
        if text in segment.text:
            return segment.style
    return None


def _assert_rows_whole(host, screen, active: str, *, more_label: str) -> None:
    """The mode row and the primary row, read from the painted frame."""
    modes = _painted(host, screen.query_one("#library-media-reader-mode-toolbar").region)
    assert_painted_whole(
        modes,
        [f"✓ {other}" if other_mode == active else other for other_mode, other in MODES],
        context=active,
    )
    # One mark: a stray "✓" before a mode the user did not pick would still
    # leave that mode's bare name bounded.
    assert modes.count("✓") == 1, (active, modes)
    actions = _painted(
        host, screen.query_one("#library-media-reader-primary-toolbar").region
    )
    assert_painted_whole(
        actions,
        ("Find", "Note", "Read later", "Use in Console", more_label),
        context=active,
    )


def test_painted_whole_is_bounded_on_both_sides():
    """Fix round 0: the label check this file (and the census) leans on
    cannot read a cut label as whole. A self-test of the helper, so it
    passes on any tree; the painted tests' controls are in the task report.
    """
    row = "  ✓ Read  Analysis  Highlights  Information ab"
    assert painted_whole(row, "✓ Read")
    assert painted_whole(row, "Analysis")
    assert not painted_whole(row, "Info")  # a run-on: a longer label, cut
    assert not painted_whole("  Keywords…  ", "Keywords")  # an ellipsis cut
    assert not painted_whole("  Highlight ", "Highlights")  # cut short
    assert not painted_whole("  xFind  ", "Find")  # a letter before it
    assert painted_whole("  ○ Find  Note", "Find")
    assert painted_whole("  Use in Console  More ▴ ", "More ▴")
    assert not painted_whole("  Show in\n  Finder ", "Show in Finder")  # wrapped


def test_the_active_mode_reads_check_and_the_row_fits_the_narrowest_reader():
    """AC#7: "✓ Read" (never "(selected)"), and every mode's row fits the
    narrowest pinned Reader (46 content cells at 100x30).

    RED on d8e6e3b175: ``_mode_toolbar_labels`` does not exist; the composed
    label was "Read (selected)" and the row needed 47 cells.
    """
    from tldw_chatbook.Library.library_media_viewer_state import (
        build_library_media_viewer_state,
    )
    from tldw_chatbook.Widgets.Library.library_media_viewer import LibraryMediaViewer

    state = build_library_media_viewer_state(
        {"id": 1, "title": "t", "type": "article", "content": "x"}
    )
    assert LibraryMediaViewer(state, reader_mode="read")._mode_toolbar_labels() == (
        "✓ Read",
        "Analysis",
        "Highlights",
        "Info",
    )
    for mode, _label in MODES:
        viewer = LibraryMediaViewer(state, reader_mode=mode)
        labels = viewer._mode_toolbar_labels()
        assert sum(label.startswith("✓ ") for label in labels) == 1, labels
        assert not any("(selected)" in label for label in labels), labels
        assert viewer._mode_toolbar_one_row_min_width() <= 46, (mode, labels)


@pytest.mark.parametrize("size", [(80, 24), (100, 30)], ids=["80x24", "100x30"])
async def test_every_reader_mode_and_action_is_painted_whole(size):
    """AC#7: at 80x24 (and the narrowest Reader, 100x30) every mode and
    every primary action is painted whole, and the active mode wears "✓ ".

    RED on d8e6e3b175: the label was "Read (selected)", so the wait for
    "✓ " times out ("the read tab never became the active one"). The
    whole-label half is a guard there (the Reader is 70 cells at 80x24);
    Step 2 proves it can fail. The unfocused active label's painted cells
    are underlined: the Library sheet's emphasis rule applies (every Button
    here is bold already, so bold alone would prove nothing).
    """
    host = _reader_host()
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_reader(screen, pilot)
        await _wait_for_active_mode(screen, pilot, "read")
        # The emphasis rule (Library sheet) paints, not only the mark. Read
        # before any mode click: a focused compact Button is underlined by
        # its own focus style, which would hide a rule that never applied.
        read = screen.query_one("#library-media-reader-select-read", Button)
        assert screen.focused is not read, screen.focused
        style = _painted_style(host, read, "✓ Read")
        assert style is not None and style.underline, style
        for mode, _label in MODES:
            await _terminal_click(
                host,
                pilot,
                screen.query_one(f"#library-media-reader-select-{mode}", Button),
            )
            await _wait_for_active_mode(screen, pilot, mode)
            await _settle_paint(screen, pilot)
            _assert_rows_whole(host, screen, mode, more_label="More")


@pytest.mark.parametrize("platform", sorted(REVEAL_LABELS))
async def test_the_reveal_action_is_painted_whole_at_80x24(monkeypatch, platform):
    """AC#7 with More open on a local original: Task 3's host label ("Show
    in Finder" / "Show in folder") and its neighbours are painted whole at
    80x24, and the rows above keep "✓ Read" and every action whole.

    The original is mocked as present through the probe's own seam
    (``existing_regular_file``) and the host through the reveal module's own
    ``sys`` / ``shutil`` names; nothing is revealed.

    RED on d8e6e3b175: the wait for "✓ " times out ("the read tab never
    became the active one"). The More-strip half is a guard there; Step 2's
    negative control proves it can fail.
    """
    from tldw_chatbook.Utils import file_manager_reveal

    monkeypatch.setattr(file_manager_reveal, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(
        file_manager_reveal,
        "shutil",
        SimpleNamespace(which=lambda _name: "/usr/bin/gdbus"),
    )
    monkeypatch.setattr(
        file_manager_reveal,
        "existing_regular_file",
        lambda candidates: next(iter(candidates), ""),
    )

    def never(_path):
        raise AssertionError("nothing is revealed in a paint check")

    monkeypatch.setattr(file_manager_reveal, "reveal_in_file_manager", never)
    label = REVEAL_LABELS[platform]
    media = _two_media_items()
    media[0]["url"] = f"file:///Users/reader/{platform}/retrieval practice.pdf"
    host = _reader_host(media)
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_reader(screen, pilot)
        await _wait_for_active_mode(screen, pilot, "read")
        await _terminal_click(
            host, pilot, screen.query_one("#library-media-reader-more", Button)
        )
        await _wait_for_selector(screen, pilot, "#library-media-reader-more-actions")
        # Re-queried each poll: a recompose can replace the strip mid-wait.
        await _wait_for_condition(
            pilot,
            lambda: bool(
                screen.query("#library-media-reader-more-actions #library-media-open-original")
            )
            and bool(screen.query("#library-media-reader-more-actions #library-media-delete")),
            message=lambda: (
                "the More strip never offered the reveal: "
                f"{[str(b.label) for b in screen.query('#library-media-reader-more-actions Button')]}"
            ),
        )
        assert str(screen.query_one("#library-media-open-original", Button).label) == (
            label
        )
        await _settle_paint(screen, pilot)
        strip = _painted(
            host, screen.query_one("#library-media-reader-more-actions").region
        )
        assert_painted_whole(
            strip, ("Edit metadata", label, "Move to trash"), context=platform
        )
        _assert_rows_whole(host, screen, "read", more_label="More ▴")
