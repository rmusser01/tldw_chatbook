"""TASK-34000.22: the Media reader's analysis and metadata forms keep unsaved
text on Escape and ask to save or discard first (ADR-055 Pattern D).

The review (nl-v-l-08, j4) typed an analysis by hand and pressed Escape out
of habit: the Reader showed "No analysis yet." and the paragraph was gone,
with the footer reading "esc close" the whole time. The same unguarded
discard sat behind the Edit metadata form, the always-visible "‹ Back",
a click on another row, a rail-row switch and the nav bar -- and, because
no draft existed, behind ANY viewer rebuild (a Reader tab switch, More,
Find), which re-prefilled the form from the saved value.

Cause (verified on 0cdd4953f2): ``action_library_media_viewer_back``
cleared ``editing`` / ``editing_analysis`` unconditionally (its docstring
said there was no dirty field to veto on); both Cancel handlers discarded;
``LibraryMediaState`` held no typed text, so ``_compose_edit_form`` and
``_compose_analysis_edit_form`` composed from ``viewer.edit_fields`` /
``viewer.analysis`` every time.

Real app stylesheet (``LibraryProductionCSSHarness``), the production-shaped
exact-page fake, real keys and clicks, painted text through the compositor,
the toast recorder from the quit-guard support. One boot per test. The
file used to stay inside a 35 s lane budget; with TASK-34000.32's L-07
focus pins it measured 90 s serially at host load ~37 (2026-12-11; its
first seven tests took 35 s of that). The fix-round-1 arms (the
Items filter / 0-result / Clear pin, the row press / Up-Down / Tab / Back
boot, the tab reveal, the armed-delete Escape and the Media rail return)
are the slower siblings in
``test_library_media_editor_dirty_escape_extended.py``, also in the census.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from textual import events
from textual.errors import NoWidget
from textual.pilot import _get_mouse_message_arguments
from textual.widgets import Button, Input, Static, TextArea

from Tests.UI.library_quit_guard_support import _record_toasts
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    StaticLibraryMediaScopeService,
    _active_library_screen,
    _build_test_app,
    _media_canvas_repainted,
    _seed_conversations,
    _two_conversations,
    _two_media_items,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_ROW_BROWSE_MEDIA,
    LIBRARY_ROW_BROWSE_NOTES,
)
from tldw_chatbook.UI.Library_Modules.screen_constants import (
    LIBRARY_MEDIA_ANALYSIS_DIRTY_VETO_COPY,
    LIBRARY_MEDIA_EDIT_DIRTY_VETO_COPY,
    LIBRARY_PROMPT_DIRTY_ESCAPE_CHIP,
)
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SIZE = (160, 45)
#: Row 1 of the two-item fixture (newest first): "Interview Recording",
#: backing id 1, no analysis -- the "No analysis yet." case the review hit.
ROW_1 = "local:media:1"


def _media_items() -> list[dict[str, object]]:
    """``_two_media_items`` with production-shaped ids (``"1"``, ``"2"``:
    what ``LocalMediaReadingService`` returns), so the by-link door of the
    last test resolves a bare id exactly as Task 1's lane file does."""
    items = _two_media_items()
    for item in items:
        item["id"] = str(item["id"]).removeprefix("media-")
    return items


def _host():
    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, _two_conversations(), media=_media_items())
    return LibraryProductionCSSHarness(app), app, app.media_reading_scope_service


def _painted(host, region) -> str:
    strips = list(host.screen._compositor.render_strips())
    return "\n".join(
        strips[y].crop(region.x, region.right).text.rstrip()
        for y in range(region.y, min(region.bottom, len(strips)))
    )


def _painted_footer(host, screen) -> str:
    return _painted(host, screen.query_one(AppFooterStatus).region)


def _label(screen, selector: str) -> str:
    return str(screen.query_one(selector, Button).label)


async def _open_row_1(screen, pilot) -> None:
    """Setup, not the subject: ``press()`` on the rail and the row (what
    ``test_library_shell`` does), so the compact 80x24 shell -- where the rail
    is collapsed -- opens the same item as the wide one."""
    screen.query_one("#library-row-browse-media", Button).press()
    row = await _wait_for_selector(screen, pilot, "#library-media-row-1")
    row.press()
    await _wait_for_condition(
        pilot,
        lambda: screen._media_state.reader_session.loaded_id == ROW_1
        and screen._media_state.reader_session.pending_request is None,
        message=lambda: f"row 1 never loaded: {screen._media_state.reader_session!r}",
    )
    await pilot.pause()


async def _open_analysis_form(screen, pilot) -> TextArea:
    """Analysis tab ▸ "Add analysis" ▸ click into the TextArea (the review's
    L-07: the press leaves focus on the Items row, so the user clicks in)."""
    screen.query_one("#library-media-reader-select-analysis", Button).press()
    edit = await _wait_for_selector(screen, pilot, "#library-media-analysis-edit")
    edit.press()
    area = await _wait_for_selector(screen, pilot, "#library-media-analysis-edit-text")
    assert isinstance(area, TextArea)
    await pilot.click("#library-media-analysis-edit-text")
    await _wait_for_condition(
        pilot,
        lambda: screen.focused is area,
        message=lambda: f"the analysis TextArea never took focus: {screen.focused!r}",
    )
    return area


async def _type(pilot, text: str) -> None:
    for char in text:
        await pilot.press("space" if char == " " else char)


async def _wait_for_text(screen, pilot, text: str) -> None:
    await _wait_for_condition(
        pilot,
        lambda: screen.query_one("#library-media-analysis-edit-text", TextArea).text
        == text,
        message=lambda: (
            "typed analysis never landed: "
            f"{screen.query_one('#library-media-analysis-edit-text', TextArea).text!r}"
        ),
    )


async def _open_edit_form(screen, pilot) -> Input:
    """More ▸ Edit metadata (pressed: the primary toolbar re-lays out after
    the detail lands, and a coordinate click taken before that landed on the
    Info tab) ▸ click into the Title input. The strip stays open across Edit
    ▸ Discard, so More is pressed only when the strip is not showing --
    More toggles, and a second press would close it under the Edit press."""
    if not screen.query("#library-media-edit"):
        screen.query_one("#library-media-reader-more", Button).press()
    edit = await _wait_for_selector(screen, pilot, "#library-media-edit")
    edit.press()
    title = await _wait_for_selector(screen, pilot, "#library-media-edit-title")
    assert isinstance(title, Input)
    await pilot.click("#library-media-edit-title")
    await _wait_for_condition(
        pilot,
        lambda: screen.focused is title,
        message=lambda: f"the Title input never took focus: {screen.focused!r}",
    )
    return title


@pytest.mark.parametrize("size", [(160, 45), (80, 24)], ids=["160x45", "80x24"])
async def test_escape_keeps_a_dirty_analysis_and_names_the_blocker(monkeypatch, size):
    """AC#1, AC#3, AC#5, AC#6: Escape over a typed analysis keeps the form and
    the text, the toast names the unsaved analysis, the footer chip reads
    "esc save or discard first", Cancel reads "Discard changes" -- and that
    press is what drops the text ("No analysis yet.")."""
    host, app, _service = _host()
    toasts = _record_toasts(monkeypatch, app)
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        area = await _open_analysis_form(screen, pilot)
        await _type(pilot, "Key points")
        await _wait_for_text(screen, pilot, "Key points")
        await pilot.pause()
        assert ("esc", LIBRARY_PROMPT_DIRTY_ESCAPE_CHIP) in (
            screen._footer_shortcut_registration[1]
        ), screen._footer_shortcut_registration
        assert "esc save or discard first" in _painted_footer(host, screen)

        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()

        assert screen._media_state.editing_analysis is True
        assert screen.query_one("#library-media-analysis-edit-text", TextArea) is area
        assert area.text == "Key points"
        assert "Key points" in _painted(host, area.region)
        assert toasts and toasts[-1] == LIBRARY_MEDIA_ANALYSIS_DIRTY_VETO_COPY, toasts
        assert _label(screen, "#library-media-analysis-cancel") == "Discard changes"
        cancel = screen.query_one("#library-media-analysis-cancel", Button)
        assert "Discard changes" in _painted(host, cancel.region)

        await pilot.click("#library-media-analysis-cancel")
        await _wait_for_condition(
            pilot,
            lambda: not screen._media_state.editing_analysis
            and bool(screen.query("#library-media-viewer-analysis-text")),
            message="Discard changes never closed the form",
        )
        await pilot.pause()
        text = screen.query_one("#library-media-viewer-analysis-text", Static)
        assert "No analysis yet." in _painted(host, text.region)
        assert screen._media_state.analysis_draft is None


async def test_escape_keeps_dirty_metadata_and_a_clean_form_still_closes(monkeypatch):
    """AC#2, AC#3, AC#5: a changed Title keeps the form open on Escape with the
    edited value, Cancel reads "Discard changes" and drops it; an untouched
    form still closes on one Escape and its Cancel reads "Cancel"."""
    host, app, _service = _host()
    toasts = _record_toasts(monkeypatch, app)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        title = await _open_edit_form(screen, pilot)
        saved_title = title.value
        assert saved_title == "Interview Recording"
        await pilot.press("end")
        await pilot.press("exclamation_mark")
        await _wait_for_condition(
            pilot,
            lambda: screen.query_one("#library-media-edit-title", Input).value
            == saved_title + "!",
            message="the typed character never landed",
        )
        await pilot.pause()

        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()

        assert screen._media_state.editing is True
        assert screen.query_one("#library-media-edit-title", Input).value == saved_title + "!"
        assert toasts and toasts[-1] == LIBRARY_MEDIA_EDIT_DIRTY_VETO_COPY, toasts
        assert _label(screen, "#library-media-edit-cancel") == "Discard changes"

        await pilot.click("#library-media-edit-cancel")
        await _wait_for_condition(
            pilot,
            lambda: not screen._media_state.editing
            and not screen.query("#library-media-edit-title"),
            message="Discard changes never closed the metadata form",
        )
        assert screen._media_state.edit_draft is None

        # A clean form: one Escape closes it, as it always did.
        await _open_edit_form(screen, pilot)
        assert _label(screen, "#library-media-edit-cancel") == "Cancel"
        assert ("esc", "close") in screen._footer_shortcut_registration[1]
        before = len(toasts)
        await pilot.press("escape")
        await _wait_for_condition(
            pilot,
            lambda: not screen._media_state.editing
            and not screen.query("#library-media-edit-title"),
            message="a clean Escape no longer closes the form",
        )
        assert len(toasts) == before, toasts[before:]


async def test_switching_reader_tabs_keeps_the_typed_analysis():
    """The recompose class: a Read ▸ Analysis round trip rebuilds the form,
    which used to come back prefilled from the SAVED (empty) analysis."""
    host, _app, _service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _open_analysis_form(screen, pilot)
        await _type(pilot, "Key points")
        await _wait_for_text(screen, pilot, "Key points")

        await pilot.click("#library-media-reader-select-read")
        await _wait_for_selector(screen, pilot, "#library-media-viewer-content")
        assert not screen.query("#library-media-analysis-edit-text")
        await pilot.click("#library-media-reader-select-analysis")
        area = await _wait_for_selector(screen, pilot, "#library-media-analysis-edit-text")

        assert screen._media_state.editing_analysis is True
        assert area.text == "Key points"
        await pilot.pause()
        assert "Key points" in _painted(host, area.region)


async def test_rail_switch_and_nav_flush_refuse_to_drop_a_dirty_analysis(monkeypatch):
    """AC#4: a rail-row press and the nav bar's flush both refuse while the
    analysis is dirty, each saying so once; the quit flush refuses silently."""
    host, app, _service = _host()
    toasts = _record_toasts(monkeypatch, app)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        area = await _open_analysis_form(screen, pilot)
        await _type(pilot, "Key points")
        await _wait_for_text(screen, pilot, "Key points")

        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await pilot.pause()

        assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
        assert screen._media_state.view == "viewer"
        assert screen._media_state.editing_analysis is True
        assert screen.query_one("#library-media-analysis-edit-text", TextArea) is area
        assert area.text == "Key points"
        assert toasts == [LIBRARY_MEDIA_ANALYSIS_DIRTY_VETO_COPY], toasts

        assert await screen.flush_pending_work(destination="Console") is False
        assert toasts == [LIBRARY_MEDIA_ANALYSIS_DIRTY_VETO_COPY] * 2, toasts
        assert screen._media_state.editing_analysis is True
        assert area.text == "Key points"

        assert await screen.flush_pending_work(quitting=True) is False
        assert len(toasts) == 2, toasts


async def _open_item_2_by_bare_id(screen, pilot) -> None:
    """Task 1's by-link door, with the two-item page."""
    await screen._open_library_item_by_id("media", "2")
    await _wait_for_selector(screen, pilot, "#library-media-row-0")
    browse = screen._library_media_browse_controller

    def landed() -> bool:
        session = screen._media_state.reader_session
        return (
            session.loaded_id == "local:media:2"
            and session.pending_request is None
            and not browse.loading
            and browse.applied_scope is not None
            and browse.applied_scope == browse.requested_scope
        )

    await _wait_for_condition(pilot, landed, message="open-by-link of 2 never settled")
    await pilot.pause()
    await pilot.pause()


async def test_a_dirty_metadata_save_targets_the_opened_item(monkeypatch):
    """Task 1 x Task 2 seam: a dirty metadata form opened by bare id saves to
    the OPENED item (never row 0), the save clears the draft, and the next
    form opens clean."""
    host, app, service = _host()
    _record_toasts(monkeypatch, app)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_item_2_by_bare_id(screen, pilot)
        title = await _open_edit_form(screen, pilot)
        assert title.value == "Product Demo Video"
        await pilot.press("end")
        await pilot.press("exclamation_mark")
        await _wait_for_condition(
            pilot,
            lambda: screen.query_one("#library-media-edit-title", Input).value
            == "Product Demo Video!",
            message="the typed character never landed",
        )
        assert _label(screen, "#library-media-edit-cancel") == "Discard changes"

        await pilot.click("#library-media-edit-save")
        await _wait_for_condition(
            pilot,
            lambda: bool(service.update_calls) and not screen._media_state.editing,
            message="Edit Save never completed",
        )

        assert service.update_calls[-1]["media_id"] == 2
        assert service.update_calls[-1]["title"] == "Product Demo Video!"
        assert screen._media_state.edit_draft is None
        assert screen._media_state.reader_session.loaded_id == "local:media:2"

        await _open_edit_form(screen, pilot)
        assert screen.query_one("#library-media-edit-title", Input).value == (
            "Product Demo Video!"
        )
        assert _label(screen, "#library-media-edit-cancel") == "Cancel"


async def test_export_beside_a_dirty_form_is_refused_with_one_toast(monkeypatch):
    """Fix round 1, C-1: the Items pane's Export… used to move the destination
    to Export while the dirty form stayed set behind it, and every way back
    was then refused for a form nobody could see (the only exit was Ctrl+Q).
    Now the opener refuses beside its note flush: the row stays Media, the
    form and its text stay on screen, and exactly one toast says why."""
    host, app, _service = _host()
    toasts = _record_toasts(monkeypatch, app)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        area = await _open_analysis_form(screen, pilot)
        await _type(pilot, "Key points")
        await _wait_for_text(screen, pilot, "Key points")

        screen.query_one("#library-media-export", Button).press()
        await _wait_for_condition(
            pilot, lambda: bool(toasts), message="Export… neither opened nor refused"
        )
        for _ in range(6):
            await pilot.pause()

        assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
        assert toasts == [LIBRARY_MEDIA_ANALYSIS_DIRTY_VETO_COPY], toasts
        assert screen._media_state.editing_analysis is True
        assert screen._media_state.analysis_draft == "Key points"
        assert screen.query_one("#library-media-analysis-edit-text", TextArea) is area
        assert area.text == "Key points"
        assert not screen.query("#library-export-name")


# --- TASK-34000.32 (L-07): the forms take focus, and give it back -----------


def _record_focus_writes(monkeypatch, screen) -> list:
    """Every ``set_focus`` write from now on.

    The end state alone can hide a moment on the wrong control (lesson
    TASK-41601). ``Widget.focus`` and Textual's own focus reset both end in
    ``screen.set_focus``, read off the instance at call time, so this sees
    them all.
    """
    writes: list = []
    real = screen.set_focus

    def recording(widget, *args, **kwargs):
        writes.append(widget)
        return real(widget, *args, **kwargs)

    monkeypatch.setattr(screen, "set_focus", recording)
    return writes


def _row_writes(writes) -> list:
    return [w for w in writes if w is not None and w.has_class("library-media-row")]


async def _terminal_click(host, pilot, widget) -> None:
    """Left-click ``widget`` the way the terminal driver does.

    ``pilot.click`` captures its target before its own pauses and loses it
    to a recompose (lesson "Pilot click identity is not the result of a
    recomposing action"); the driver's MouseDown/MouseUp is the user's
    click. At 80x24 a form button can sit below the body's viewport, so
    it is scrolled into view first and the hit is checked: a click that
    would land on another widget fails here, not as a flake later. The
    scroll lands a refresh or two later, so the hit is waited for across
    layout turns, never sampled once (lesson "Scroll before capturing Pilot
    coordinates, then let layout settle", PR #3248).
    """
    widget.scroll_visible(animate=False)

    def hit_lands() -> bool:
        x, y = widget.region.x + 2, widget.region.y
        try:
            hit, _region = host.screen.get_widget_at(x, y)
        except NoWidget:
            return False
        return hit is widget

    await _wait_for_condition(
        pilot,
        hit_lands,
        message=lambda: (
            f"a click on {widget!r} never had a hit target: region "
            f"{widget.region}, screen {host.screen.size}"
        ),
    )
    arguments = _get_mouse_message_arguments(widget, (2, 0), button=1)
    for event_type in (events.MouseDown, events.MouseUp):
        event = event_type(**arguments)
        event.set_sender(host)
        host._driver.send_message(event)


async def _press_by_key(screen, pilot, selector: str) -> Button:
    """Focus ``selector``, then the user's Enter (a programmatic ``press()``
    is not the user's input: lessons TASK-38981 and 16426)."""
    opener = await _wait_for_selector(screen, pilot, selector)
    opener.focus()
    await _wait_for_condition(
        pilot,
        lambda: screen.focused is opener,
        message=lambda: f"{selector} never took focus: {screen.focused!r}",
    )
    await pilot.press("enter")
    return opener


async def _tab_to(screen, pilot, selector: str, *, limit: int = 8) -> Button:
    """Move focus to ``selector`` with the user's Tab presses."""
    target = screen.query_one(selector, Button)
    for _ in range(limit):
        if screen.focused is target:
            return target
        before = screen.focused
        await pilot.press("tab")
        await _wait_for_condition(
            pilot,
            lambda: screen.focused is not before,
            message=lambda: f"Tab never moved focus off {before!r}",
        )
    assert screen.focused is target, f"{limit} Tabs never reached {selector}: {screen.focused!r}"
    return target


async def _open_form_by_key(host, screen, pilot, opener: str, field: str):
    """Setup for the AC#2 pins: the opener by the user's Enter, then the
    user's click into the field, so the Cancel / Save pins fail for their
    own reason and not for AC#1's (on d8e6e3b175 the Enter left focus on an
    Items row or a pane grip, never in the field)."""
    await _press_by_key(screen, pilot, opener)
    widget = await _wait_for_selector(screen, pilot, field)
    await _terminal_click(host, pilot, widget)
    await _wait_for_condition(
        pilot,
        lambda: screen.focused is widget,
        message=lambda: f"{field} never took focus: {screen.focused!r}",
    )
    return widget


async def _show_analysis_tab(screen, pilot) -> None:
    screen.query_one("#library-media-reader-select-analysis", Button).press()
    await _wait_for_selector(screen, pilot, "#library-media-analysis-edit")


async def _show_more(screen, pilot) -> None:
    if not screen.query("#library-media-edit"):
        screen.query_one("#library-media-reader-more", Button).press()
    await _wait_for_selector(screen, pilot, "#library-media-edit")


def _settled(screen) -> bool:
    """No Reader detail request and no Media page request in flight."""
    browse = screen._library_media_browse_controller
    return (
        screen._media_state.reader_session.pending_request is None
        and not browse.loading
        and browse.applied_scope == browse.requested_scope
    )


class _HeldAnalysisSaveService(StaticLibraryMediaScopeService):
    """Hold the analysis write in its worker thread until released."""

    def __init__(self, media_items):
        super().__init__(media_items)
        self.save_entered = threading.Event()
        self.save_release = threading.Event()

    async def save_analysis_version(self, *, media_id, **kwargs):
        self.save_entered.set()
        await asyncio.to_thread(self.save_release.wait, 15)
        return await super().save_analysis_version(media_id=media_id, **kwargs)


class _HeldUpdateService(StaticLibraryMediaScopeService):
    """Hold the metadata write in its worker thread until released."""

    def __init__(self, media_items):
        super().__init__(media_items)
        self.update_entered = threading.Event()
        self.update_release = threading.Event()

    async def update_media_item(self, *, media_id, **kwargs):
        self.update_entered.set()
        await asyncio.to_thread(self.update_release.wait, 15)
        return await super().update_media_item(media_id=media_id, **kwargs)


def _save_follow_through_done(screen) -> bool:
    """Both Saves' worker tails have run (the write interlock and the
    analysis guard are free) and the Reader has rebuilt on the saved detail
    with no rebuild or post-rebuild restore still queued: the point by which
    a late focus move would already have happened. A condition, never a
    pause count."""
    state = screen._media_state
    viewers = screen.query("#library-media-viewer")
    if not viewers:
        return False
    viewer = viewers.first()
    return (
        not state.bulk_delete_in_flight
        and state.saving_analysis is None
        and state.detail is not None
        and state.composed_detail is state.detail
        and not getattr(viewer, "_recompose_required", False)
        and not viewer.has_pending_recompose_callback
        and _settled(screen)
    )


def _writes_other_than(writes, *keep_ids: str) -> list:
    """Recorded focus writes to anything but ``keep_ids`` and the pane grips.

    A Reader rebuild that removes the focused control makes Textual park
    focus on a pane grip for one turn before the task-31567 restore lands
    it back (base behaviour on every rebuild); that re-pick is not a move
    to another control, so it is left out."""
    return [
        getattr(w, "id", w)
        for w in writes
        if w is not None
        and getattr(w, "id", None) not in keep_ids
        and not w.has_class("library-adaptive-reader-pane-grip")
    ]


@pytest.mark.parametrize("size", [(160, 45), (80, 24)], ids=["160x45", "80x24"])
async def test_add_analysis_by_keyboard_puts_focus_in_the_editor_and_letters_type(
    monkeypatch, size
):
    """AC#1 (L-07): Enter on "Add analysis" lands focus in the text box with
    no stop on an Items row, and "istcl" types -- no Import, no select mode.

    RED on d8e6e3b175: the sync's restore fell back to the first Items row,
    so the TextArea never took focus (and "i" ran the Import row switch).
    """
    host, _app, _service = _host()
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _show_analysis_tab(screen, pilot)
        opener = await _wait_for_selector(screen, pilot, "#library-media-analysis-edit")
        opener.focus()
        await _wait_for_condition(
            pilot, lambda: screen.focused is opener, message="opener never focused"
        )
        writes = _record_focus_writes(monkeypatch, screen)
        stack = len(host.screen_stack)

        await pilot.press("enter")
        area = await _wait_for_selector(
            screen, pilot, "#library-media-analysis-edit-text"
        )
        await _wait_for_condition(
            pilot,
            lambda: screen.focused is area,
            message=lambda: (
                f"the analysis TextArea never took focus: {screen.focused!r}"
            ),
        )
        assert _row_writes(writes) == [], writes
        await _type(pilot, "istcl")
        await _wait_for_text(screen, pilot, "istcl")

        assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
        assert len(host.screen_stack) == stack
        assert screen._media_state.select_mode is False
        assert screen._media_state.editing_analysis is True
        assert screen._media_state.form_focus_target is None


async def test_edit_metadata_by_keyboard_puts_focus_in_the_title(monkeypatch):
    """AC#1 (L-07): Enter on More ▸ "Edit metadata" lands focus in Title.

    RED on d8e6e3b175: focus went back to the Edit metadata button (still
    composed in the More strip), so the Title input never took focus.
    """
    host, _app, _service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _show_more(screen, pilot)
        opener = screen.query_one("#library-media-edit", Button)
        opener.focus()
        await _wait_for_condition(
            pilot, lambda: screen.focused is opener, message="opener never focused"
        )
        writes = _record_focus_writes(monkeypatch, screen)

        await pilot.press("enter")
        title = await _wait_for_selector(screen, pilot, "#library-media-edit-title")
        await _wait_for_condition(
            pilot,
            lambda: screen.focused is title,
            message=lambda: f"the Title input never took focus: {screen.focused!r}",
        )
        assert _row_writes(writes) == [], writes
        await pilot.press("end")
        await _type(pilot, "istcl")
        await _wait_for_condition(
            pilot,
            lambda: title.value.endswith("istcl"),
            message=lambda: f"typed letters never landed: {title.value!r}",
        )
        assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
        assert screen._media_state.select_mode is False


@pytest.mark.parametrize("size", [(160, 45), (80, 24)], ids=["160x45", "80x24"])
async def test_cancel_and_save_return_focus_to_the_opener(monkeypatch, size):
    """AC#2 (L-07): Cancel (a click on the analysis form; Tab ▸ Enter on the
    metadata form) and Save (Ctrl+S from the field) in both forms return
    focus to the button that opened the form, with no stop on an Items row;
    no form target survives the save.

    RED on d8e6e3b175: after the analysis Cancel, focus was on
    ``.library-media-row``.
    """
    host, _app, service = _host()
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)

        def focused_id() -> str | None:
            return getattr(screen.focused, "id", None)

        # Analysis ▸ Cancel.
        await _show_analysis_tab(screen, pilot)
        await _open_form_by_key(
            host, screen, pilot, "#library-media-analysis-edit", "#library-media-analysis-edit-text"
        )
        writes = _record_focus_writes(monkeypatch, screen)
        await _terminal_click(
            host, pilot, screen.query_one("#library-media-analysis-cancel", Button)
        )
        await _wait_for_condition(
            pilot,
            lambda: not screen._media_state.editing_analysis
            and focused_id() == "library-media-analysis-edit",
            message=lambda: f"analysis Cancel left focus on {screen.focused!r}",
        )
        assert _row_writes(writes) == [], writes

        # Analysis ▸ Save.
        await _open_form_by_key(
            host, screen, pilot, "#library-media-analysis-edit", "#library-media-analysis-edit-text"
        )
        await _type(pilot, "Key points")
        await _wait_for_text(screen, pilot, "Key points")
        writes.clear()
        await pilot.press("ctrl+s")
        await _wait_for_condition(
            pilot,
            lambda: bool(service.analysis_calls)
            and not screen._media_state.editing_analysis
            and _settled(screen)
            and focused_id() == "library-media-analysis-edit",
            message=lambda: f"analysis Save left focus on {screen.focused!r}",
        )
        assert _row_writes(writes) == [], writes
        assert screen._media_state.form_focus_target is None

        # Edit metadata ▸ Cancel, then Save.
        await _show_more(screen, pilot)
        await _open_form_by_key(
            host, screen, pilot, "#library-media-edit", "#library-media-edit-title"
        )
        # Tab ▸ Enter, not a click: at 80x24 the metadata form's Save/Cancel
        # row sits below the Info pane's clip (``#library-media-reader-mode-
        # info`` does not scroll; measured y=31 on a 24-row screen), so no
        # click can reach it -- a layout gap outside L-07, filed as a
        # follow-up. The keyboard user's way still reaches it.
        await _tab_to(screen, pilot, "#library-media-edit-cancel")
        writes.clear()
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: not screen._media_state.editing and focused_id() == "library-media-edit",
            message=lambda: f"metadata Cancel left focus on {screen.focused!r}",
        )
        assert _row_writes(writes) == [], writes

        await _open_form_by_key(
            host, screen, pilot, "#library-media-edit", "#library-media-edit-title"
        )
        await pilot.press("end")
        await pilot.press("exclamation_mark")
        writes.clear()
        await pilot.press("ctrl+s")
        await _wait_for_condition(
            pilot,
            lambda: bool(service.update_calls)
            and not screen._media_state.editing
            and _settled(screen)
            and focused_id() == "library-media-edit",
            message=lambda: f"metadata Save left focus on {screen.focused!r}",
        )
        assert _row_writes(writes) == [], writes
        assert screen._media_state.form_focus_target is None


async def test_after_a_save_the_next_reader_rebuild_restores_focus_normally(monkeypatch):
    """Guard (pre-flight P3, the stale-target case): once a Save has landed
    its opener, no form target is left behind -- the next Reader rebuild
    (a Read tab press by key) keeps focus on the pressed tab and never
    falls to an Items row."""
    host, _app, service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _show_analysis_tab(screen, pilot)
        await _open_form_by_key(
            host, screen, pilot, "#library-media-analysis-edit", "#library-media-analysis-edit-text"
        )
        await _type(pilot, "Key points")
        await _wait_for_text(screen, pilot, "Key points")
        await pilot.press("ctrl+s")
        await _wait_for_condition(
            pilot,
            lambda: bool(service.analysis_calls)
            and not screen._media_state.editing_analysis
            and _settled(screen),
            message="the save never settled",
        )
        assert screen._media_state.form_focus_target is None

        writes = _record_focus_writes(monkeypatch, screen)
        await _press_by_key(screen, pilot, "#library-media-reader-select-read")
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.mode == "read"
            and getattr(screen.focused, "id", None) == "library-media-reader-select-read",
            message=lambda: f"the Read tab press left focus on {screen.focused!r}",
        )
        assert _row_writes(writes) == [], writes


@pytest.mark.parametrize(
    "destination",
    ["#library-search-input", "#library-media-reader-more"],
    ids=["rail-search", "reader-more"],
)
async def test_a_save_that_lands_after_the_user_moved_leaves_their_focus(
    monkeypatch, destination
):
    """AC#2's other half: a Save whose write finishes after the user clicked
    away -- the rail search box, or More inside the Reader itself -- never
    yanks focus back to the opener.

    [rail-search] is a guard. [reader-more] is review I1 (fix round 1), RED
    on 3eca30fa0a: the post-save check counted any focus inside the Reader
    as the saved form's, so the late Save moved focus from More to "Add
    analysis".

    The held write is released inside ``run_test`` (lesson TASK-36729: a
    release in an outer ``finally`` cannot unblock the app's teardown)."""
    host, app, _ = _host()
    service = _HeldAnalysisSaveService(_media_items())
    app.media_reading_scope_service = service
    async with host.run_test(size=SIZE) as pilot:
        try:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            await _open_row_1(screen, pilot)
            await _show_analysis_tab(screen, pilot)
            await _open_form_by_key(
                host, screen, pilot, "#library-media-analysis-edit", "#library-media-analysis-edit-text"
            )
            await _type(pilot, "Key points")
            await _wait_for_text(screen, pilot, "Key points")

            await pilot.press("ctrl+s")
            assert await asyncio.to_thread(service.save_entered.wait, 15)
            target_id = destination.removeprefix("#")
            more_open = screen._media_state.reader_session.more_open
            await _terminal_click(host, pilot, screen.query_one(destination))

            def on_target() -> bool:
                return getattr(screen.focused, "id", None) == target_id

            def move_done() -> bool:
                # MouseDown focuses More a turn before its press is handled;
                # the move is the user's only once the toggle's rebuild has
                # landed (the in-flight case is pinned at the seam below).
                if target_id != "library-media-reader-more":
                    return on_target()
                viewer = screen.query_one("#library-media-viewer")
                return (
                    on_target()
                    and screen._media_state.reader_session.more_open is not more_open
                    and not getattr(viewer, "_recompose_required", False)
                    and not viewer.has_pending_recompose_callback
                )

            await _wait_for_condition(
                pilot,
                move_done,
                message=lambda: f"the click never focused {destination}: {screen.focused!r}",
            )
            writes = _record_focus_writes(monkeypatch, screen)
            service.save_release.set()
            await _wait_for_condition(
                pilot,
                lambda: not screen._media_state.editing_analysis
                and bool(screen.query("#library-media-analysis-edit"))
                and _save_follow_through_done(screen),
                message="the held save never completed",
            )
            assert on_target(), screen.focused
            assert _writes_other_than(writes, target_id) == [], writes
        finally:
            service.save_release.set()


@pytest.mark.parametrize(
    "destination", ["rail-search", "items-row", "pane-grip", "parked-grip", "no-id"]
)
async def test_a_move_during_the_saves_own_rebuild_keeps_focus(
    monkeypatch, destination
):
    """TASK-73519: the user moves after the write, while the Reader and the
    list are still rebuilding on the saved item. The landing took focus back
    to "Edit metadata" whatever held it by then.

    [items-row] A further list rebuild (the type facets reload after every
    Save) then removes the chosen row. Restores queued before the move still
    named "Edit metadata" and took focus from the row's replacement.

    [parked-grip] Focus is on that grip already as the Save ends, put there by
    Textual and chosen by nobody; the user's click on it posts no focus event.
    [no-id] Focus was nowhere, and the control the user takes has no id.

    Both rebuilds are held once their children exist, before a landing runs
    -- the gap a slow machine or a long document leaves. Both, because either
    one lands the target: with one held the other lands it before the click."""
    host, _app, service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _show_more(screen, pilot)
        await _open_form_by_key(
            host, screen, pilot, "#library-media-edit", "#library-media-edit-title"
        )
        await _type(pilot, "X")
        grip = screen.query_one("#library-browse-library-grip")
        no_id = Button("No id")
        await screen.query_one("#library-search-input").parent.mount(no_id)

        held: set = set()
        release = asyncio.Event()

        def hold_rebuild(owner) -> None:
            native_mount = owner.mount_all

            def mount_then_hold(*args, **kwargs):
                mounted = native_mount(*args, **kwargs)
                pending = screen._media_state.form_focus_target
                if pending is None or pending.selector != "#library-media-edit":
                    return mounted

                async def hold():
                    await mounted
                    held.add(owner)
                    await release.wait()

                return hold()

            monkeypatch.setattr(owner, "mount_all", mount_then_hold)

        hold_rebuild(screen.query_one("#library-media-viewer"))
        hold_rebuild(screen.query_one("#library-media-canvas").results_owner())
        # ``Pilot.pause`` drains every pump, the held one included.
        unpumped = SimpleNamespace(pause=asyncio.sleep)
        try:
            save = screen.query_one("#library-media-edit-save", Button)
            if destination in ("parked-grip", "no-id"):
                screen.set_focus(grip if destination == "parked-grip" else None)
                await pilot.pause()
                save.press()
            else:
                await _terminal_click(host, pilot, save)
            await _wait_for_condition(
                unpumped,
                lambda: len(held) == 2,
                message=lambda: f"the save's two rebuilds were not held: {held!r}",
            )
            if destination != "items-row":
                chosen = {
                    "rail-search": screen.query_one("#library-search-input"),
                    "no-id": no_id,
                }.get(destination, grip)
                assert (screen.focused is chosen) is (destination == "parked-grip")
                await _terminal_click(host, unpumped, chosen)
                await _wait_for_condition(
                    unpumped,
                    lambda: screen._library_input_focus is chosen,
                    message="the click never arrived",
                )
            else:
                # The held rows have no layout yet, so nothing to click on.
                chosen = next(
                    row
                    for row in screen.query(".library-media-row")
                    if row.media_id == ROW_1
                )
                screen.set_focus(chosen)
                results = screen.query_one("#library-media-canvas").results_owner()
                results.refresh(recompose=True)
            await _wait_for_condition(
                unpumped,
                lambda: screen.focused is chosen,
                message=lambda: f"the move never took focus: {screen.focused!r}",
            )
            writes = _record_focus_writes(monkeypatch, screen)
        finally:
            # Inside run_test, so a RED run can still tear the app down.
            release.set()
        await _wait_for_condition(
            pilot,
            lambda: _save_follow_through_done(screen)
            and not screen._library_media_browse_controller.facet_loading
            and _media_canvas_repainted(screen),
            message="the held rebuilds never completed",
        )
        assert len(service.update_calls) == 1
        if destination != "items-row":
            assert screen.focused is chosen, writes
        else:
            assert not chosen.is_attached
            assert getattr(screen.focused, "media_id", None) == ROW_1, writes
        assert "library-media-edit" not in [getattr(w, "id", None) for w in writes]


@pytest.mark.parametrize("queued", ["before-cancel", "with-the-target"])
async def test_a_list_restore_waits_for_the_readers_rebuild(monkeypatch, queued):
    """TASK-73519 (review): a list rebuild that ends while the Reader has
    removed the form and not yet composed its opener used to put focus on the
    first Items row. Nobody moved, so the opener must still get it.

    [before-cancel] The list's restore was asked for while the form was open
    and names a field that is gone. [with-the-target] It was asked for after
    Escape and names the opener."""
    host, _app, _service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _show_more(screen, pilot)
        await _open_form_by_key(
            host, screen, pilot, "#library-media-edit", "#library-media-edit-title"
        )
        viewer = screen.query_one("#library-media-viewer")
        controller = screen._media_controller
        # As a list sync does it: capture when it asks, restore when it is done.
        capture = controller._capture_library_media_focus_identity
        named = [capture()] if queued == "before-cancel" else []
        native_sync = type(controller)._sync_library_media_viewer_focusing

        def sync_then_capture(self, selector):
            native_sync(self, selector)
            if not named:
                named.append(capture())

        native_mount = viewer.mount_all
        between: list = []

        def mount_after_a_list_restore(*args, **kwargs):
            # The form is pruned and its opener is not mounted yet.
            between.append(screen.focused)
            controller._restore_library_media_focus(named[0])
            return native_mount(*args, **kwargs)

        writes = _record_focus_writes(monkeypatch, screen)
        monkeypatch.setattr(viewer, "mount_all", mount_after_a_list_restore)
        monkeypatch.setattr(
            type(controller), "_sync_library_media_viewer_focusing", sync_then_capture
        )
        await pilot.press("escape")
        await _wait_for_condition(
            pilot,
            lambda: between
            and not viewer.has_pending_recompose_callback
            and not viewer._recompose_required,
            message="the Reader never rebuilt",
        )
        assert named == [
            "#library-media-edit-title"
            if queued == "before-cancel"
            else "#library-media-edit"
        ]
        assert getattr(screen.focused, "id", None) == "library-media-edit", writes
        rows = [w for w in writes if getattr(w, "media_id", None)]
        assert rows == [], "focus passed through an Items row"


async def test_a_parked_row_is_found_by_its_record_not_its_old_position():
    """TASK-73519: a list rebuild can give the parked row's id to another one."""
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        _media_row_by_id,
    )
    from tldw_chatbook.UI.Library_Modules.library_media_focus_preservation import (
        parked_media_selector,
    )
    from tldw_chatbook.UI.Library_Modules.library_media_state import (
        LibraryMediaState,
    )

    state = LibraryMediaState()
    filter_box = object()
    state.pending_row_focus = ("7", "#library-media-row-0", True)
    state.pending_row_focus_reset_target = filter_box
    rows = [
        SimpleNamespace(id="library-media-row-0", media_id="9"),
        SimpleNamespace(id="library-media-row-1", media_id="7"),
    ]
    owner = SimpleNamespace(
        _media_state=state, focused=filter_box, query=lambda _selector: rows
    )
    assert parked_media_selector(owner, _media_row_by_id) == "#library-media-row-1"
    rows.pop()
    assert parked_media_selector(owner, _media_row_by_id) == "#library-media-row-0"
    owner.focused = None
    assert parked_media_selector(owner, _media_row_by_id) is None


async def test_a_late_metadata_save_leaves_a_newly_opened_analysis_editor_focused(
    monkeypatch,
):
    """Review I1 (fix round 1): while a metadata Save's write runs, the user
    opens the Analysis tab and "Add analysis" by key and is typing in the
    TextArea. The Save landing must leave them there -- after it, typed
    letters would hit the Reader's own keys (l, c, t, n).

    RED on 3eca30fa0a: the post-save check counted any focus inside the
    Reader as the metadata form's, so the late Save moved focus from the
    TextArea to Edit metadata."""
    host, app, _ = _host()
    service = _HeldUpdateService(_media_items())
    app.media_reading_scope_service = service
    async with host.run_test(size=SIZE) as pilot:
        try:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            await _open_row_1(screen, pilot)
            await _show_more(screen, pilot)
            await _open_form_by_key(
                host, screen, pilot, "#library-media-edit", "#library-media-edit-title"
            )
            await pilot.press("end")
            await pilot.press("exclamation_mark")
            await pilot.press("ctrl+s")
            assert await asyncio.to_thread(service.update_entered.wait, 15)

            await _press_by_key(screen, pilot, "#library-media-reader-select-analysis")
            await _open_form_by_key(
                host,
                screen,
                pilot,
                "#library-media-analysis-edit",
                "#library-media-analysis-edit-text",
            )
            writes = _record_focus_writes(monkeypatch, screen)
            service.update_release.set()
            await _wait_for_condition(
                pilot,
                lambda: bool(service.update_calls)
                and not screen._media_state.editing
                and _save_follow_through_done(screen),
                message="the held metadata save never completed",
            )
            area_id = "library-media-analysis-edit-text"
            assert getattr(screen.focused, "id", None) == area_id, (
                f"the late metadata Save moved focus off the TextArea to "
                f"{screen.focused!r}; writes {[getattr(w, 'id', w) for w in writes]}"
            )
            assert _writes_other_than(writes, area_id) == [], writes
            assert screen._media_state.editing_analysis is True
        finally:
            service.update_release.set()


async def test_a_form_target_no_rebuild_captured_never_outlives_the_sync():
    """Pre-flight P3, at the seam: a target the sync's rebuild did not
    capture (a no-change sync recomposes nothing) is cleared before
    ``_sync_library_media_viewer_focusing`` returns, so no later, unrelated
    restore can land it; one the rebuild captured stays for that rebuild's
    own restore. A capture while the Reader shows another item drops it.

    No app boot: the two Pilot pins above never reach the no-capture
    branch (each of their syncs recomposes), and a mutant that skipped this
    clear passed all of them."""
    from tldw_chatbook.Library.library_media_reader_state import (
        LibraryMediaReaderSessionState,
    )
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )
    from tldw_chatbook.UI.Library_Modules.library_media_state import (
        LibraryMediaFormFocusTarget,
        LibraryMediaState,
    )

    def _loaded(backing_id: int) -> LibraryMediaReaderSessionState:
        canonical = f"local:media:{backing_id}"
        return LibraryMediaReaderSessionState(
            selected_id=canonical,
            selected_backing_id=backing_id,
            loaded_id=canonical,
            loaded_backing_id=backing_id,
        )

    class _Host:
        focused = None
        _library_media_focus_place = LibraryMediaController._library_media_focus_place
        _library_media_focus_moved = LibraryMediaController._library_media_focus_moved
        _library_focus_is_held = staticmethod(lambda: False)

        def __init__(self, *, rebuilds: bool) -> None:
            self._media_state = LibraryMediaState()
            self._media_state.reader_session = _loaded(1)
            self.rebuilds = rebuilds
            self.captured: list[str | None] = []
            self.viewer = object()

        def _mounted_library_media_viewer(self):
            return self.viewer

        def _sync_library_media_viewer_or_recompose(self) -> None:
            if self.rebuilds:
                self.captured.append(
                    LibraryMediaController._library_media_form_focus_selector(
                        self, "#library-media-reader-more"
                    )
                )

    title = "#library-media-edit-title"
    idle = _Host(rebuilds=False)
    LibraryMediaController._sync_library_media_viewer_focusing(idle, title)
    assert idle._media_state.form_focus_target is None

    busy = _Host(rebuilds=True)
    LibraryMediaController._sync_library_media_viewer_focusing(busy, title)
    assert busy.captured == [title]
    target = busy._media_state.form_focus_target
    assert isinstance(target, LibraryMediaFormFocusTarget)
    assert (target.item_id, target.selector, target.captured, target.fallback) == (
        ROW_1,
        title,
        True,
        "#library-media-reader-more",
    )

    busy._media_state.reader_session = _loaded(2)
    assert (
        LibraryMediaController._library_media_form_focus_selector(busy, None) is None
    )
    assert busy._media_state.form_focus_target is None

    # Review M1 (fix round 1): a captured target whose restore never ran --
    # the viewer that queued it was torn down before its rebuild -- is
    # dropped by the next capture, never landed by some unrelated later
    # rebuild. A second capture from the SAME viewer (two syncs before one
    # rebuild; the second restore replaces the first) still gets it.
    # RED on 3eca30fa0a: the stale capture returned the selector.
    torn = _Host(rebuilds=True)
    LibraryMediaController._sync_library_media_viewer_focusing(torn, title)
    assert LibraryMediaController._library_media_form_focus_selector(torn, "#x") == title
    torn.viewer = object()
    assert LibraryMediaController._library_media_form_focus_selector(torn, "#x") is None
    assert torn._media_state.form_focus_target is None

    # TASK-73519: a second capture after the user moved names their control.
    # The rebuild it is for removes that control and parks focus on a grip,
    # where the landing can no longer tell that they moved.
    moved = _Host(rebuilds=True)
    LibraryMediaController._sync_library_media_viewer_focusing(moved, title)
    moved.focused = SimpleNamespace(id="library-media-reader-more")
    moved._library_focus_is_held = lambda: True
    assert (
        LibraryMediaController._library_media_form_focus_selector(moved, "#x") is None
    )
    assert moved._media_state.form_focus_target is None


@pytest.mark.parametrize("form", ["analysis", "edit"])
async def test_a_clean_escape_returns_focus_to_the_opener(monkeypatch, form):
    """AC#2 (L-07, amended 2026-12-11 to name Escape): Escape out of a clean
    form closes it like Cancel and returns focus to the button that opened
    it, with no stop on an Items row and no form target left behind.

    RED on a91e4f21a7: the clean Escape removed the focused field and the
    generic restore landed the first Items row (``library-media-row-0``),
    where a typed "i" opens Import.
    """
    host, _app, _service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        if form == "analysis":
            await _show_analysis_tab(screen, pilot)
            opener, field = "#library-media-analysis-edit", "#library-media-analysis-edit-text"
        else:
            await _show_more(screen, pilot)
            opener, field = "#library-media-edit", "#library-media-edit-title"
        await _open_form_by_key(host, screen, pilot, opener, field)
        writes = _record_focus_writes(monkeypatch, screen)

        await pilot.press("escape")
        await _wait_for_condition(
            pilot,
            lambda: not screen._media_state.editing
            and not screen._media_state.editing_analysis
            and getattr(screen.focused, "id", None) == opener.removeprefix("#"),
            message=lambda: f"a clean Escape left focus on {screen.focused!r}",
        )
        assert _row_writes(writes) == [], writes
        assert screen._media_state.form_focus_target is None


async def test_escape_with_both_forms_open_closes_the_one_holding_focus(monkeypatch):
    """Review M3 (fix round 1): Edit metadata stays open behind the Info tab
    while the user opens "Add analysis" on the Analysis tab and stands in the
    TextArea. Escape closes the ANALYSIS form -- the one holding focus -- and
    lands its opener; the metadata form stays open behind its tab.

    RED on 3eca30fa0a: Escape closed the hidden metadata form first and
    moved focus from the TextArea to Edit metadata."""
    host, _app, _service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _show_more(screen, pilot)
        await _open_form_by_key(
            host, screen, pilot, "#library-media-edit", "#library-media-edit-title"
        )
        await _press_by_key(screen, pilot, "#library-media-reader-select-analysis")
        await _open_form_by_key(
            host,
            screen,
            pilot,
            "#library-media-analysis-edit",
            "#library-media-analysis-edit-text",
        )
        assert screen._media_state.editing is True
        writes = _record_focus_writes(monkeypatch, screen)

        await pilot.press("escape")
        await _wait_for_condition(
            pilot,
            lambda: not screen._media_state.editing_analysis
            and getattr(screen.focused, "id", None) == "library-media-analysis-edit",
            message=lambda: (
                f"Escape left focus on {screen.focused!r} with "
                f"editing_analysis={screen._media_state.editing_analysis}, "
                f"editing={screen._media_state.editing}"
            ),
        )
        assert screen._media_state.editing is True
        assert _writes_other_than(
            writes, "library-media-analysis-edit", "library-media-analysis-edit-text"
        ) == [], writes


async def test_edit_metadata_by_mouse_open_and_mouse_cancel(monkeypatch):
    """Review M4 (fix round 1), guard: the mouse twin of the keyboard pins.
    A terminal-shaped click on More ▸ Edit metadata puts focus in Title, and
    a click on the form's Cancel returns it to Edit metadata, with no stop on
    an Items row. (At 160x45 the Cancel row is on screen; the 80x24 clip is
    why the keyboard pin above reaches it by Tab.)"""
    host, _app, _service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _show_more(screen, pilot)
        writes = _record_focus_writes(monkeypatch, screen)

        await _terminal_click(host, pilot, screen.query_one("#library-media-edit", Button))
        title = await _wait_for_selector(screen, pilot, "#library-media-edit-title")
        await _wait_for_condition(
            pilot,
            lambda: screen.focused is title,
            message=lambda: f"the click left focus on {screen.focused!r}",
        )
        await _terminal_click(
            host, pilot, screen.query_one("#library-media-edit-cancel", Button)
        )
        await _wait_for_condition(
            pilot,
            lambda: not screen._media_state.editing
            and getattr(screen.focused, "id", None) == "library-media-edit",
            message=lambda: f"the Cancel click left focus on {screen.focused!r}",
        )
        assert _row_writes(writes) == [], writes
        assert screen._media_state.form_focus_target is None


async def test_a_parked_focus_is_the_forms_only_with_no_rebuild_in_flight():
    """Review I1 (fix round 1), at the seam: after a Save, focus is still the
    saved form's when it sits inside THAT form's container, or is parked (a
    pane grip, or nowhere) with no Reader rebuild in flight. The other form,
    More, or a parked focus while a rebuild is in flight (that rebuild's own
    follow-up restores the user's control -- measured: a More press handled
    as the write landed) are not, and a late Save leaves them alone.

    Capability-absent RED on 3eca30fa0a: no per-form predicate (it took no
    ``kind`` and counted any focus inside the Reader)."""
    from types import SimpleNamespace

    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    def node(node_id, *, grip=False, parents=()):
        widget = SimpleNamespace(id=node_id, is_attached=True)
        widget.has_class = lambda name: grip and name == "library-adaptive-reader-pane-grip"
        widget.ancestors_with_self = (widget, *parents)
        return widget

    analysis_form = node("library-media-analysis-edit-form")
    edit_form = node("library-media-edit-form")
    area = node("library-media-analysis-edit-text", parents=(analysis_form,))
    title = node("library-media-edit-title", parents=(edit_form,))
    more = node("library-media-reader-more")
    grip = node("library-browse-items-grip", grip=True)

    class _Host:
        def __init__(
            self, focused, *, in_flight: bool = False, pending: bool = False
        ) -> None:
            self.focused = focused
            # ``in_flight``: a rebuild requested but not started; ``pending``:
            # one under way with its post-recompose follow-up still queued
            # (the measured More-press case). Each half of the rule is pinned.
            self.viewer = SimpleNamespace(
                _recompose_required=in_flight, has_pending_recompose_callback=pending
            )

        def _mounted_library_media_viewer(self):
            return self.viewer

    holds = LibraryMediaController._library_media_form_holds_focus
    assert holds(_Host(area), "analysis") is True
    assert holds(_Host(title), "edit") is True
    assert holds(_Host(title), "analysis") is False
    assert holds(_Host(area), "edit") is False
    assert holds(_Host(more), "analysis") is False
    assert holds(_Host(None), "edit") is True
    assert holds(_Host(grip), "analysis") is True
    assert holds(_Host(grip, in_flight=True), "analysis") is False
    assert holds(_Host(None, in_flight=True), "edit") is False
    assert holds(_Host(grip, pending=True), "analysis") is False
    assert holds(_Host(None, pending=True), "edit") is False
