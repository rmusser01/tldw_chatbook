"""TASK-34000.25: Library rail switches keep the open media reader and a new
note, and the Media reader gains a Note action (review finding S-02).

The reader and the note editor share one work pane, so a researcher
switches rail rows constantly -- and every switch threw state away in both
directions. On the base (``d2c074cb87``):

- ``_select_library_rail_row_after_source_admission`` resets Media to the
  list on every rail press ("A rail-row press is always a fresh entry"), so
  Media ▸ open item ▸ rail Notes ▸ rail Media shows "Select a media item to
  read it here." beside a row still marked ``loaded`` (L-16);
- the Notes retention gate requires ``session_blank_id is None``, and a
  note born from New note keeps that id until an EXPLICIT Save (an autosave
  deliberately does not clear it), so a New-note note with autosaved content
  is flushed and closed by the next rail press;
- ``n`` in the Media reader does nothing: the bare ``n`` branch in ``on_key``
  is gated on ``library_notes_new``, false on the Media row.

This is the lean PR-gated core (``scripts/ui_pr_gate_census.txt``): one
real ``LibraryHarness`` boot per test (``CSS_PATH`` = the app bundle), the
Notes side backed by a REAL ChaChaNotes database behind the real Notes scope
service (``Tests/UI/library_quit_guard_support._NotesProfile``), so every
data-integrity claim is read from the DB, not from widget text. The slower
arms (the Info-tab round trip, the real-external-edit conflict twin and its
positive twin -- the dirty-return arm with two autosaves, moved out on the
PR #3055 review for lane headroom -- ``n`` inside the Find input, the
server-item refusal, the vetoed title, the untouched-blank GC and ‹ Back at
100x30) live in ``test_library_rail_switch_keeps_reader_and_note_extended.py``,
outside the lane.
"""

from __future__ import annotations

import asyncio
import sys
import threading

import pytest
from textual.containers import VerticalScroll
from textual.errors import NoWidget
from textual.widgets import Button, Input, TextArea
from textual.worker import WorkerState

from Tests.UI.library_quit_guard_support import (
    _NotesProfile,
    _armed_editor,
    _new_blank_note,
    _scaled_autosave,
    _type,
    _type_at_end,
    _until,
)
from Tests.UI.test_library_shell import (
    LIBRARY_TEST_SIZE,
    LibraryHarness,
    LibraryProductionCSSHarness,
    StaticLibraryMediaScopeService,
    _active_library_screen,
    _build_test_app,
    _media_canvas_repainted,
    _seed_conversations,
    _two_conversations,
    _two_media_items,
    _two_notes,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.DB.Prompts_DB import PromptsDatabase
from tldw_chatbook.Library.collections_capture_models import CaptureSaveRequest
from tldw_chatbook.Prompt_Management.prompt_scope_service import (
    LocalPromptService,
    PromptScopeService,
)
from tldw_chatbook.UI.Library_Modules.library_media_browse_controller import (
    LibraryMediaBrowseController,
)
from tldw_chatbook.UI.Library_Modules.library_media_focus_preservation import (
    MEDIA_RETAINED_CHROME_RESET_IDS,
)
from tldw_chatbook.UI.Library_Modules.screen_constants import (
    LIBRARY_LIST_ENTRY_FOCUS_EXPIRY_RETRIES,
)
from tldw_chatbook.UI.Screens import library_screen as library_screen_module
from tldw_chatbook.Widgets.Library import LIBRARY_ADAPTIVE_READER_GRIP_CLASS
from tldw_chatbook.Widgets.Library.library_media_canvas import LibraryMediaRowScroll
from tldw_chatbook.Widgets.Library.library_media_content import (
    LibraryMediaContentBody,
)

pytestmark = pytest.mark.bootstrap_profile

#: The review's wide repro size.
SIZE = (160, 45)

MEDIA_UUID = "4b0e1c2d-7a53-4f0e-9b61-2c8d5e7f9a10"
MEDIA_TITLE = "A field guide to Markdown tables"
MEDIA_ROW = "#library-media-row-1"
LOADED_ID = "local:media:1"
VIEWER_TITLE = "#library-media-viewer-title"
NOTE_BODY = "#library-note-body"
NOTE_TITLE = "#library-note-title"

#: Well past the viewport at 160x45, so a restored offset is a real restore.
SCROLL_Y = 10


def _media_items() -> list[dict]:
    """Two local items; the first is long enough to scroll and carries a uuid."""
    body = "\n".join(
        f"Paragraph {n} of the field guide, one plain line of prose." for n in range(1, 160)
    )
    return [
        {
            "id": "media-1",
            "uuid": MEDIA_UUID,
            "title": MEDIA_TITLE,
            "type": "article",
            "last_modified": "2026-07-06T08:00:00Z",
            "author": "Jordan Lee",
            "keywords": ["markdown"],
            "content": body,
            "version": 1,
        },
        {
            "id": "media-2",
            "uuid": "0f1e2d3c-4b5a-4968-8776-5544332211aa",
            "title": "Product Demo Video",
            "type": "video",
            "last_modified": "2026-07-06T10:00:00Z",
            "author": "Morgan Lee",
            "keywords": ["demo"],
            "content": "Full transcript: the product demo video walks through the new dashboard.",
            "version": 2,
        },
    ]


def _host(tmp_path) -> tuple[LibraryHarness, _NotesProfile]:
    """The Library screen over a real notes DB and the static media service."""
    app = _build_test_app()
    _seed_conversations(app, [], media=_media_items())
    profile = _NotesProfile(tmp_path)
    app.chachanotes_db = profile.db
    app.notes_scope_service = profile.scope_service
    app.notes_service = profile.interop
    return LibraryHarness(app), profile


async def _library(host, pilot):
    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    return screen


async def _open_media_item(screen, pilot) -> LibraryMediaContentBody:
    """Browse Media, open the first item, wait for the Reader to settle."""
    screen.query_one("#library-row-browse-media", Button).press()
    row = await _wait_for_selector(screen, pilot, MEDIA_ROW)
    row.press()
    await _wait_for_selector(screen, pilot, VIEWER_TITLE)

    def _settled() -> bool:
        session = screen._media_state.reader_session
        return (
            session.pending_request is None
            and session.loaded_id == LOADED_ID
            and screen._media_state.detail is not None
        )

    await _until(pilot, _settled, "the Reader to settle on the first item")
    await pilot.pause()
    return screen.query_one("#library-media-viewer-content", LibraryMediaContentBody)


async def _select_reader_mode(screen, pilot, mode: str) -> None:
    """Press a Reader tab and wait for the REBUILT children, not the session.

    Fix round 2 (review 2 §4): ``handle_library_media_reader_mode`` sets
    ``reader_session.mode`` synchronously and then recomposes the viewer
    (remove, then mount_all under ``batch()``); a wait on the session alone
    is satisfied mid-flight, so the next DOM read missed the tab button
    (``NoMatches``) or scrolled the OUTGOING body ("max 287" that never
    reached y=10). The "✓ " mark exists only on the rebuilt children
    (TASK-34000.32), so it is the signal that the new tree is mounted.
    """
    screen.query_one(f"#library-media-reader-select-{mode}", Button).press()
    await _until(
        pilot,
        lambda: screen._media_state.reader_session.mode == mode,
        f"the {mode} tab in the session",
    )
    selector = f"#library-media-reader-select-{mode}"
    await _wait_for_selector(screen, pilot, selector)
    await _until(
        pilot,
        lambda: str(screen.query_one(selector, Button).label).startswith("✓ "),
        f"the rebuilt {mode} tab to be the selected one",
    )
    await pilot.pause()


async def _scroll_reader(screen, pilot, body: LibraryMediaContentBody, y: int) -> None:
    """Scroll the Read body to ``y`` once it has laid out enough to get there.

    The Raw view builds its wrap index on its own layout pass, a pump or two
    after the session settles, so an immediate ``scroll_to`` clamps to 0
    (``test_library_media_reader_scroller_resolution.py``).
    """
    await _until(
        pilot,
        lambda: body.scroller.max_scroll_y >= y,
        f"the Read body to lay out past y={y} (max {body.scroller.max_scroll_y})",
        timeout=10.0,
    )
    body.scroller.scroll_to(y=y, animate=False, immediate=True)
    await _until(
        pilot,
        lambda: int(body.scroller.scroll_y) == y,
        f"the Reader to scroll to y={y} (max {body.scroller.max_scroll_y})",
        timeout=5.0,
    )


async def _rail(screen, pilot, row_id: str) -> None:
    screen.query_one(f"#library-row-browse-{row_id}", Button).press()
    await pilot.pause()
    await pilot.pause()


def _reader_scroll_y(screen) -> int | None:
    try:
        body = screen.query_one("#library-media-viewer-content", LibraryMediaContentBody)
    except Exception:  # noqa: BLE001 -- absent while the Reader shows its empty state
        return None
    return int(body.scroller.scroll_y)


def _loaded_rows(screen) -> list[str]:
    return [
        str(row.id)
        for row in screen.query(".library-media-row").results(Button)
        if " · loaded" in str(row.label)
    ]


def _saved(screen) -> bool:
    snapshot = screen._library_note_session.snapshot
    return (
        snapshot is not None
        and not snapshot.dirty
        and not snapshot.saving
        and screen._notes_state.autosave_state == "saved"
    )


def _session(screen):
    snapshot = screen._library_note_session.snapshot
    assert snapshot is not None, "no note session is open"
    return snapshot


# --- AC#2 / AC#5: the open item survives Media -> Notes -> Media -------------


@pytest.mark.asyncio
async def test_media_item_survives_a_rail_round_trip(tmp_path):
    """The same item, the Read tab and the scroll offset come back; the row's
    ``loaded`` marker names exactly that item (L-16)."""
    host, profile = _host(tmp_path)
    async with host.run_test(size=SIZE) as pilot:
        screen = await _library(host, pilot)
        await _open_media_item(screen, pilot)
        await _select_reader_mode(screen, pilot, "info")
        await _select_reader_mode(screen, pilot, "read")
        # Re-queried AFTER the rebuilt tree is in: the body from before the
        # mode presses is the outgoing one.
        body = screen.query_one("#library-media-viewer-content", LibraryMediaContentBody)
        await _scroll_reader(screen, pilot, body, SCROLL_Y)

        await _rail(screen, pilot, "notes")
        await _wait_for_selector(screen, pilot, ".library-notes-tree-note-row")
        await _rail(screen, pilot, "media")

        assert screen.query(VIEWER_TITLE), (
            "the Reader shows its empty state after the round trip: "
            f"view={screen._media_state.view!r}"
        )
        session = screen._media_state.reader_session
        assert session.loaded_id == LOADED_ID
        assert session.mode == "read"
        assert screen._media_state.view == "viewer"
        await _until(
            pilot,
            lambda: _reader_scroll_y(screen) == SCROLL_Y,
            f"the reading position to be restored (now {_reader_scroll_y(screen)})",
            timeout=10.0,
        )
        assert _loaded_rows(screen) == [MEDIA_ROW.lstrip("#")]
    profile.db.close_connection()


# --- AC#1 / AC#5: a New-note note with autosaved text survives ---------------


@pytest.mark.asyncio
async def test_new_note_with_saved_content_survives_a_rail_round_trip(
    tmp_path, monkeypatch
):
    """Capture 28: the note created from New note stays open with its text."""
    _scaled_autosave(monkeypatch)
    mounted = _record_surface_flags_at_mount(monkeypatch)
    host, profile = _host(tmp_path)
    async with host.run_test(size=SIZE) as pilot:
        screen = await _library(host, pilot)
        await _new_blank_note(screen, pilot)
        note_id = _session(screen).note_id
        await _type_at_end(pilot, screen.query_one(NOTE_BODY, TextArea), "s02 paper notes")
        await _until(pilot, lambda: _saved(screen), "the autosave to land")
        assert profile.note(note_id)["content"] == "s02 paper notes"

        await _rail(screen, pilot, "media")
        await _wait_for_selector(screen, pilot, "#library-media-canvas")
        await _rail(screen, pilot, "notes")

        await _until(
            pilot,
            lambda: bool(screen.query(NOTE_BODY)),
            "the note editor to be open again after the round trip",
            timeout=5.0,
        )
        # Fix round 1: the pane exists and nothing has synced it yet -- its
        # ``display`` flags are exactly what compose gave them. On the base
        # they were composed True and flipped only by a later sync (a race
        # the live captures at both sizes never won), so this is the
        # deterministic half; the paint checks below are the user's half.
        _assert_editor_surfaces_composed(screen, "edit")
        # ...and as sampled at the rebuilt pane's own mount, before ANY sync
        # could run: deterministic by construction (5 of 5 on the base).
        assert mounted, "the work pane never mounted an editor"
        assert mounted[-1] == EXPECTED_EDIT_FLAGS_AT_MOUNT, mounted[-1]
        # One pause: the first painted frame of the rebuilt pane.
        await pilot.pause()
        assert screen._notes_state.view == "editor"
        assert _session(screen).note_id == note_id
        assert screen.query_one(NOTE_BODY, TextArea).text == "s02 paper notes"
        assert screen.query_one(NOTE_TITLE, Input).value in {"", "Untitled"}
        # AC#3, the live sequence (nothing typed after the return): the
        # review's false "changed elsewhere" render was the rebuilt work
        # pane's conflict callout, composed visible and hidden only by a
        # later presentation sync that an untouched note never triggered.
        # Fix round 1: the SAME cause showed Edit, Preview and Info stacked,
        # two Back buttons and the bulk strip with the body unpainted --
        # asserted on the compositor, immediately, before any later sync.
        _assert_editor_surfaces_painted(screen, "edit")
        _assert_no_conflict_rendered(screen)
        assert _session(screen).in_conflict is False
    profile.db.close_connection()


EDITOR_SURFACES = {
    "edit": {"painted": ("#library-note-body", "#library-note-editor-region"), "hidden": ("#library-note-preview-region", "#library-note-context-region")},
    "preview": {"painted": ("#library-note-preview-region",), "hidden": ("#library-note-body", "#library-note-context-region")},
    "context": {"painted": ("#library-note-context-region",), "hidden": ("#library-note-body", "#library-note-preview-region")},
}


#: ``display`` of the gated surfaces a retained Edit-mode note must carry the
#: instant its rebuilt pane mounts (the first frame paints from these).
EXPECTED_EDIT_FLAGS_AT_MOUNT = {
    "#library-note-editor-region": True,
    "#library-note-preview-region": False,
    "#library-note-context-region": False,
    "#library-note-back": True,
    "#library-note-context-back": False,
    "#library-note-bulk-status": False,
    "#library-note-conflict-region": False,
    "#library-note-wide-utilities": False,
    "#library-note-delete-confirmation": False,
}


def _record_surface_flags_at_mount(monkeypatch) -> list[dict[str, bool]]:
    """Sample the gated surfaces' ``display`` at every editor pane's mount.

    ``LibraryNotesCanvas._apply_post_compose_state`` runs from ``on_mount``,
    after the children exist and before any later presentation sync can
    land, so what it sees is exactly what compose produced. Recording there
    makes the base's race a certainty: on ``02b60c5e38`` the rebuilt pane
    composed every surface visible and a later sync hid them only
    sometimes (the live captures at both sizes caught the wrong frame).
    """
    from tldw_chatbook.Widgets.Library.library_notes_canvas import LibraryNotesCanvas

    samples: list[dict[str, bool]] = []
    real = LibraryNotesCanvas._apply_post_compose_state

    def sampled(self):
        if self.mode == "editor" and self.query("#library-note-body"):
            samples.append(
                {
                    selector: bool(self.query_one(selector).display)
                    for selector in EXPECTED_EDIT_FLAGS_AT_MOUNT
                }
            )
        return real(self)

    monkeypatch.setattr(LibraryNotesCanvas, "_apply_post_compose_state", sampled)
    return samples


def _assert_editor_surfaces_composed(screen, mode: str) -> None:
    """The gated surfaces' ``display`` flags as composed, before any sync."""
    for selector in EDITOR_SURFACES[mode]["painted"]:
        assert screen.query_one(selector).display is True, f"{selector} composed hidden"
    for selector in EDITOR_SURFACES[mode]["hidden"]:
        assert screen.query_one(selector).display is False, f"{selector} composed shown"
    assert screen.query_one("#library-note-bulk-status").display is False
    assert screen.query_one("#library-note-conflict-region").display is False
    assert screen.query_one("#library-note-wide-utilities").display is False
    assert screen.query_one("#library-note-delete-confirmation").display is False
    backs = [
        selector
        for selector in ("#library-note-back", "#library-note-context-back")
        if screen.query_one(selector).display
    ]
    assert len(backs) == 1, f"back buttons composed shown: {backs}"


def _painted(screen, selector) -> bool:
    widget = screen.query_one(selector)
    return widget in screen._compositor.visible_widgets and widget.region.height > 0


def _assert_editor_surfaces_painted(screen, mode: str) -> None:
    """Exactly the surfaces of ``mode`` are painted: one region, one Back,
    no bulk strip -- the retained editor as the user left it, in the first
    frame after the return (no later sync may be relied on)."""
    for selector in EDITOR_SURFACES[mode]["painted"]:
        assert _painted(screen, selector), f"{selector} is not painted in {mode}"
    if mode == "edit":
        assert screen.query_one("#library-note-body").region.height >= 6
    for selector in EDITOR_SURFACES[mode]["hidden"]:
        assert not _painted(screen, selector), f"{selector} is painted in {mode}"
    backs = [
        selector
        for selector in ("#library-note-back", "#library-note-context-back")
        if _painted(screen, selector)
    ]
    assert len(backs) == 1, f"back buttons painted: {backs}"
    assert not _painted(screen, "#library-note-bulk-status")
    assert not _painted(screen, "#library-note-wide-utilities")
    assert not _painted(screen, "#library-note-delete-confirmation")


def _assert_no_conflict_rendered(screen) -> None:
    """Neither the conflict callout nor the status line says 'changed elsewhere'.

    The callout (``#library-note-conflict-region``) is always composed and
    shown by ``display``; the review's false render is a VISIBLE one, so the
    claim is about the compositor, not the DOM.
    """
    region = screen.query_one("#library-note-conflict-region")
    assert region.display is False, "the conflict callout is displayed"
    assert region not in screen._compositor.visible_widgets, (
        "the conflict callout is painted"
    )
    assert "changed elsewhere" not in screen._notes_controller._library_note_status_line()


# --- AC#4: `n` in the Reader creates a note naming the document --------------


@pytest.mark.asyncio
async def test_n_in_the_reader_creates_a_note_naming_the_document_and_the_reader_keeps_its_place(
    tmp_path,
):
    """A note titled after the document, its first line the media:// source
    link, the caret after it; back on Media the item is at the same place."""
    host, profile = _host(tmp_path)
    async with host.run_test(size=SIZE) as pilot:
        screen = await _library(host, pilot)
        body = await _open_media_item(screen, pilot)
        await _scroll_reader(screen, pilot, body, SCROLL_Y)
        screen.set_focus(body.scroller)
        await pilot.pause()
        rows_before = len(profile.rows())

        await pilot.press("n")

        await _armed_editor(screen, pilot)
        await pilot.pause()
        snapshot = _session(screen)
        assert screen.query_one(NOTE_TITLE, Input).value == MEDIA_TITLE
        source_line = f"[{MEDIA_TITLE}](media://{MEDIA_UUID})"
        note_body = screen.query_one(NOTE_BODY, TextArea)
        assert note_body.text.startswith(source_line + "\n\n"), note_body.text
        assert note_body.cursor_location == note_body.document.end
        assert len(profile.rows()) == rows_before + 1
        row = profile.note(snapshot.note_id)
        assert row["title"] == MEDIA_TITLE
        assert row["content"].startswith(source_line)
        assert "Note from" in screen._notes_controller._library_note_status_line()

        await _type(pilot, "x")
        await _rail(screen, pilot, "media")

        assert screen.query(VIEWER_TITLE), "the Reader lost the item after n"
        assert screen._media_state.reader_session.loaded_id == LOADED_ID
        await _until(
            pilot,
            lambda: _reader_scroll_y(screen) == SCROLL_Y,
            f"the reading position to be restored (now {_reader_scroll_y(screen)})",
            timeout=10.0,
        )
        assert _loaded_rows(screen) == [MEDIA_ROW.lstrip("#")]
    profile.db.close_connection()


@pytest.mark.asyncio
async def test_programmatic_media_row_restore_keeps_reader_until_user_keys(tmp_path):
    from textual._context import active_message_pump
    from textual.events import DescendantFocus

    watched_screen = restored_target = None
    restore_focus_handled = False

    def after_restore_focus():
        nonlocal restore_focus_handled
        restore_focus_handled = True

    def observe_focus(message):
        if (
            isinstance(message, DescendantFocus)
            and watched_screen is not None
            and active_message_pump.get() is watched_screen
            and message.widget is restored_target
            and message.widget is watched_screen.focused
        ):
            watched_screen.call_later(after_restore_focus)

    host, profile = _host(tmp_path)
    try:
        async with host.run_test(size=SIZE, message_hook=observe_focus) as pilot:
            screen = await _library(host, pilot)
            body = await _open_media_item(screen, pilot)
            await pilot.press("tab")  # Real input retires initial resize suppression.
            screen.set_focus(body.scroller)
            await pilot.pause()

            def detail_retired():
                return (
                    screen._media_controller._library_media_selection_timer is None
                    and screen._media_state.reader_session.pending_request is None
                    and not any(
                        worker.group == "library_media_detail"
                        and not worker.is_finished
                        for worker in screen.workers
                    )
                )

            await _until(
                pilot,
                lambda: (
                    not screen._library_media_browse_controller.loading
                    and not screen._library_media_browse_controller.facet_loading
                    and not screen.query_one(
                        "#library-media-canvas"
                    ).has_pending_recompose_callback
                    and not screen._library_pending_list_entry_focus
                    and not screen._media_controller._library_media_find_focus_pending
                    and not screen._library_notes_restoring_focus
                    and not screen._notes_state.resize_settling
                    and screen._library_notes_programmatic_focus_target is None
                    and detail_retired()
                ),
                "the original Media entry/publication owners to retire",
            )
            session = screen._media_state.reader_session
            assert screen._media_state.selected_media_id == LOADED_ID
            assert session.selected_id == session.loaded_id == LOADED_ID
            restored_target = screen.query_one("#library-media-row-0", Button)
            assert str(restored_target.media_id) == "local:media:2"
            watched_screen = screen

            screen.set_focus(None)  # Framework/recompose focus-loss setup.
            screen._media_controller._restore_library_media_focus(
                "#library-media-row-0"
            )
            await _until(
                pilot, lambda: restore_focus_handled, "the real restore focus event"
            )
            await _until(
                pilot, detail_retired, "any focus-triggered detail work to retire"
            )
            assert screen.focused is restored_target
            assert screen._library_notes_programmatic_focus_target is None
            assert screen._media_state.selected_media_id == LOADED_ID
            assert screen._media_state.reader_session.selected_id == LOADED_ID
            assert screen._media_state.reader_session.loaded_id == LOADED_ID

            # Independent genuine-user phase: Down reaches Reader1's row,
            # Up must select/load Reader2, then Down must select/load Reader1.
            for key, expected in (
                ("down", LOADED_ID),
                ("up", "local:media:2"),
                ("down", LOADED_ID),
            ):
                await pilot.press(key)
                await _until(
                    pilot,
                    lambda expected=expected: (
                        str(getattr(screen.focused, "media_id", "")) == expected
                        and screen._media_state.selected_media_id == expected
                        and screen._media_state.reader_session.selected_id == expected
                        and screen._media_state.reader_session.loaded_id == expected
                        and detail_retired()
                    ),
                    "the real row key to focus, select and finish loading its item",
                )
            assert host._exception is None
    finally:
        profile.db.close_connection()


def test_programmatic_media_restore_releases_only_its_failed_focus_marker():
    from types import SimpleNamespace

    from textual.widget import Widget

    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    target = SimpleNamespace(focusable=True, has_class=lambda _: True)
    later_owner = object()

    class FocusAttempt:
        _library_pending_list_entry_focus = False
        _library_media_find_focus_pending = False
        _library_notes_programmatic_focus_target = None
        # TASK-34000.32 (L-07): the restore first checks for a pending form
        # focus target; none stands here, so the generic restore runs.
        _media_state = SimpleNamespace(
            form_focus_target=None, parked_focus_identity=lambda _focused: None
        )

        def __init__(self, outcome):
            self.outcome = outcome
            self.focused = target if outcome == "already-focused" else None
            self.focus_calls = 0

        def _library_focus_is_held(self):
            return False

        def query_one(self, selector, widget_type):
            assert selector == "#restore-target"
            assert widget_type is Widget
            return target

        def set_focus(self, widget, *, scroll_visible):
            self.focus_calls += 1
            assert widget is target and scroll_visible is False
            assert self._library_notes_programmatic_focus_target is target
            if self.outcome == "later-owner":
                self._library_notes_programmatic_focus_target = later_owner
            if self.outcome != "noop":
                raise RuntimeError("focus refused")

    for outcome in ("already-focused", "noop", "raises", "later-owner"):
        attempt = FocusAttempt(outcome)
        if outcome in {"raises", "later-owner"}:
            with pytest.raises(RuntimeError, match="focus refused"):
                LibraryMediaController._restore_library_media_focus(
                    attempt, "#restore-target"
                )
        else:
            LibraryMediaController._restore_library_media_focus(
                attempt, "#restore-target"
            )
        expected = later_owner if outcome == "later-owner" else None
        assert attempt._library_notes_programmatic_focus_target is expected, outcome
        assert attempt.focus_calls == int(outcome != "already-focused"), outcome


# --- TASK-36952.3.3: controller-hosted Media syncs re-request armed focus -----


@pytest.mark.asyncio
async def test_controller_hosted_media_sync_re_requests_an_armed_list_entry_focus(
    tmp_path, monkeypatch
):
    """A Media canvas sync hosted by the media controller re-requests an armed
    list-entry focus with the arm's generation, as a screen-hosted sync does.

    ``_sync_library_canvas`` probes its host for
    ``_focus_library_list_entry_if_current``. TASK-36952.3.3 bound that name on
    ``LibraryMediaController`` for its moved browse sync, so the controller's
    other Media syncs (sort, sort choice, select all, select clear, delete
    selected, cancel bulk delete, bulk-delete confirm, receipt dismiss) now
    queue the re-request after the recompose too. Without the binding the
    probe finds nothing and no re-request is queued.
    """
    from types import SimpleNamespace

    host, profile = _host(tmp_path)
    async with host.run_test(size=SIZE) as pilot:
        screen = await _library(host, pilot)
        await _rail(screen, pilot, "media")
        await _wait_for_selector(screen, pilot, MEDIA_ROW)
        await screen.workers.wait_for_complete()
        await pilot.pause()
        requested: list[int] = []
        monkeypatch.setattr(
            screen, "_focus_library_list_entry_if_current", requested.append
        )
        screen._library_pending_list_entry_focus = True
        generation = screen._library_list_entry_focus_generation

        screen._media_controller.handle_library_media_select_clear(
            SimpleNamespace(stop=lambda: None)
        )
        await _until(
            pilot,
            lambda: bool(requested),
            "the armed list-entry re-request after the controller-hosted sync",
            timeout=5.0,
        )
        for _ in range(4):
            await pilot.pause()

        assert requested == [generation]
    profile.db.close_connection()

#: The first row each destination lands on, once settled.
_FIRST_ROW = {"media": "library-media-row-0", "notes": "library-notes-tree-note-1"}


@pytest.mark.parametrize(
    ("notes", "captures", "setup", "switch", "expected"),
    [
        # TASK-41504: each switch the libfocus stream saw land on a pane grip
        # or the rail row, and where it must land: the first row, or the empty
        # list's documented control (the Notes filter, task-31946; Collections'
        # Quick Capture, or its filter when a scope or filter narrowed it).
        pytest.param(
            True, "", (), ("click", "notes"), _FIRST_ROW["notes"], id="rail-click-notes"
        ),
        pytest.param(
            False, "", (), ("press", "notes"), "library-notes-filter",
            id="press-empty-notes",
        ),
        pytest.param(
            False, "", (), ("click", "notes"), "library-notes-filter",
            id="click-empty-notes",
        ),
        pytest.param(
            False, "", ("media",), ("click", "notes"), "library-notes-filter",
            id="media-click-empty-notes",
        ),
        pytest.param(
            True, "", ("media",), ("press", "collections"),
            "library-collections-quick-capture",
            id="media-press-collections",
        ),
        pytest.param(
            True, "saved", ("media",), ("press", "collections"),
            "library-collections-row-0",
            id="media-press-collections-with-captures",
        ),
        pytest.param(
            True, "saved-archived-scope", ("media",), ("press", "collections"),
            "library-collections-filter",
            id="media-press-collections-empty-scope",
        ),
        pytest.param(
            True, "capture-unavailable", ("media",), ("press", "collections"),
            "library-collections-filter",
            id="media-press-collections-quick-capture-disabled",
        ),
        pytest.param(
            True, "", ("media", "notes"), ("press", "media"), _FIRST_ROW["media"],
            id="notes-press-resident-media",
        ),
        # TASK-42422: the same switch with the Media rows held mid-repaint.
        pytest.param(
            True, "", ("media", "notes"), ("press-rows-held", "media"),
            _FIRST_ROW["media"],
            id="notes-press-resident-media-rows-held",
        ),
        # Review of TASK-42422: and with the page result held, so only the
        # running repaint (no queued one) stands between the entry and ``type:``.
        pytest.param(
            True, "", ("media", "notes"), ("press-rows-and-page-held", "media"),
            _FIRST_ROW["media"],
            id="notes-press-resident-media-rows-and-page-held",
        ),
        pytest.param(
            True, "", ("notes", "media"), ("click", "notes"), _FIRST_ROW["notes"],
            id="media-click-resident-notes",
        ),
    ],
)
async def test_each_library_switch_lands_on_its_first_row_never_a_grip(
    notes, captures, setup, switch, expected, monkeypatch
):
    """TASK-41504: a rail click or a code-driven ``press()`` lands entry focus
    on the destination's first row (or its empty list's control), reachable,
    and still there once the entry window has closed -- never a pane grip
    or the rail row. Production stylesheet at 170x48, where grips were seen.
    """
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=_two_notes() if notes else [],
        media=_two_media_items(),
    )
    scope = app.collections_capture_scope_service
    if captures == "capture-unavailable":
        # No capability answer, so Quick Capture is drawn disabled.
        async def no_capabilities():
            raise RuntimeError("capabilities unavailable")

        scope.capabilities = no_capabilities
    elif captures:
        # Two saved captures, so the entry has rows to wait for.
        for title in ("Alpha", "Beta"):
            await scope.save_capture(
                CaptureSaveRequest(
                    scope.active_authority.key,
                    f"https://example.test/{title.lower()}",
                    title=title,
                    text_content=f"Readable {title} body.",
                )
            )
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        if captures == "saved-archived-scope":
            # Nothing is archived, so the page is empty but narrowed.
            screen._collections_state.active_scope = "archived"

        def on(widget_id: str) -> bool:
            focused = screen.focused
            return (
                focused is not None
                and focused.id == widget_id
                and focused in screen.focus_chain
            )

        def where() -> str:
            focused = screen.focused
            reachable = focused is not None and focused in screen.focus_chain
            return f"focus on {focused!r} (in the focus chain: {reachable})"

        async def settle_on(widget_id: str) -> None:
            await _wait_for_condition(
                pilot, lambda: on(widget_id), message=lambda: f"{widget_id}: {where()}"
            )
            await _wait_for_condition(
                pilot,
                lambda: not screen._library_pending_list_entry_focus,
                message="The entry window never closed.",
            )

        def put_focus_on(widget_id: str) -> bool:
            """Focus ``widget_id`` until it holds, whatever the entry did."""
            if on(widget_id) and not screen._library_pending_list_entry_focus:
                return True
            for widget in screen.query(f"#{widget_id}"):
                screen.set_focus(widget)
            return False

        for row in setup:
            # The user is on the first row before the switch under test.
            screen.query_one(f"#library-row-browse-{row}").press()
            first = _FIRST_ROW[row]
            for _ in range(2):  # again after a pause, should a late repaint move it
                await _wait_for_condition(
                    pilot,
                    lambda first=first: put_focus_on(first),
                    message=lambda first=first: f"setup {first}: {where()}",
                )
                await pilot.pause(0.3)
        how, row = switch
        if captures == "saved":
            # Review r16fo-rev2: this entry waits out the whole capture
            # loader, the closest of these to the 2 s window; give it room.
            monkeypatch.setattr(
                library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS", 6.0
            )
        rows_absent_attempts: list[None] = []
        release_held = asyncio.Event()
        held = how in {"press-rows-held", "press-rows-and-page-held"}
        page_held = how == "press-rows-and-page-held"
        if held:
            # TASK-42422 (CI's UI Fast Lane 33): the Media repaint mounts its
            # toolbar before its rows. An entry attempt in that gap found no
            # row, landed on the empty list's ``type:`` control, and the next
            # repaint removed it, so Textual parked focus on the Library grip.
            # Hold the rows' mount until an attempt has run in that gap.
            compose_rows = LibraryMediaRowScroll._compose
            enter_list = type(screen)._focus_library_list_entry

            async def held_rows(self):
                await release_held.wait()
                await compose_rows(self)

            def counted_entry(self):
                # The first ``type:`` match, as the old one can linger.
                found = self.query("#library-media-type-filter")
                control = found.first() if found else None
                if (
                    control is not None
                    and not control._pruning
                    and control in self.focus_chain
                    and not self.query(".library-media-row")
                    # With the page held no second repaint is queued, so only
                    # the running one can tell this attempt to wait.
                    and not (
                        page_held
                        and any(
                            getattr(node, "_recompose_required", False)
                            for node in control.ancestors
                        )
                    )
                ):
                    rows_absent_attempts.append(None)
                return enter_list(self)

            monkeypatch.setattr(LibraryMediaRowScroll, "_compose", held_rows)
            monkeypatch.setattr(
                type(screen), "_focus_library_list_entry", counted_entry
            )
        if page_held:
            # Review of TASK-42422: hold the page and facet results too, as
            # when they are slow, so nothing queues the next repaint.
            for name in ("_search", "_load_facets"):
                load = getattr(LibraryMediaBrowseController, name)

                async def held_load(self, *args, _load=load, **kwargs):
                    await release_held.wait()
                    return await _load(self, *args, **kwargs)

                monkeypatch.setattr(LibraryMediaBrowseController, name, held_load)
        held_focus = None
        try:
            if how == "click":
                await pilot.click(f"#library-row-browse-{row}")
            else:
                screen.query_one(f"#library-row-browse-{row}").press()
            if held:
                # Not ``pilot.pause``: it waits for every pump, held ones too.
                for _ in range(1500):
                    if rows_absent_attempts:
                        break
                    await asyncio.sleep(0.01)
                held_focus = screen.focused
        finally:
            release_held.set()  # never leave a held mount for teardown
        if held:
            assert rows_absent_attempts, "No entry attempt saw the rows held."
            # Nothing lands on a control the repaint is still replacing.
            assert held_focus is None, f"mid-repaint focus on {held_focus!r}"
        await settle_on(expected)
        await pilot.pause(0.5)  # a late restore or repaint would show here
        assert on(expected), where()
        assert not screen.focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)


@pytest.mark.asyncio
async def test_prompts_list_entry_waits_out_a_running_repaint(tmp_path, monkeypatch):
    """Review of TASK-42422: the Prompts list canvas is not a
    ``RecomposeCaptureGuard``, so ``recompose_in_flight`` never marked its
    repaint as running. Its filter mounts before its rows, like Media's
    toolbar. With the rows held mid-repaint and nothing else queued, a
    re-armed list entry must wait for the repaint, then land on the first
    row, not the filter the repaint is still building.
    """
    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, _two_conversations())
    prompts_db = PromptsDatabase(
        tmp_path / "entry-prompts.db", client_id="entry-prompts-test"
    )
    prompt_id, _uuid, _msg = prompts_db.add_prompt(
        name="Summarize",
        author="Alice",
        details="A summarizer",
        system_prompt="You are concise.",
        user_prompt="Summarize: {text}",
    )
    app.prompt_scope_service = PromptScopeService(
        local_service=LocalPromptService(prompts_db), server_service=None
    )
    host = LibraryProductionCSSHarness(app)
    row_id = f"library-prompt-row-{prompt_id}"
    release_rows = asyncio.Event()
    filter_attempts: list[None] = []
    try:
        async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-prompts").press()
            await _wait_for_selector(screen, pilot, f"#{row_id}")
            await _wait_for_condition(
                pilot,
                lambda: not screen._library_pending_list_entry_focus,
                message="The Prompts entry window never closed.",
            )
            compose_list = VerticalScroll._compose
            enter_list = type(screen)._focus_library_list_entry

            async def held_list(self):
                if self.id == "library-prompts-list":
                    await release_rows.wait()
                await compose_list(self)

            def counted_entry(self):
                found = self.query("#library-prompts-filter")
                control = found.first() if found else None
                if (
                    control is not None
                    and not control._pruning
                    and control in self.focus_chain
                    and not self.query(".library-prompt-row")
                    and not any(
                        getattr(node, "_recompose_required", False)
                        for node in control.ancestors
                    )
                ):
                    filter_attempts.append(None)
                return enter_list(self)

            monkeypatch.setattr(VerticalScroll, "_compose", held_list)
            monkeypatch.setattr(
                type(screen), "_focus_library_list_entry", counted_entry
            )
            held_focus = None
            try:
                screen.set_focus(None)
                # A "back to the list" seam re-arms while the list repaints.
                screen._arm_library_list_entry_focus()
                screen.query_one("#library-prompts-canvas").refresh(recompose=True)
                # Not ``pilot.pause``: it waits for every pump, held ones too.
                for _ in range(1500):
                    if filter_attempts:
                        break
                    await asyncio.sleep(0.01)
                held_focus = screen.focused
            finally:
                release_rows.set()  # never leave a held mount for teardown
            assert filter_attempts, "No entry attempt saw the rows held."
            assert held_focus is None, f"mid-repaint focus on {held_focus!r}"
            await _wait_for_condition(
                pilot,
                lambda: getattr(screen.focused, "id", None) == row_id,
                message=lambda: f"{row_id}: focus on {screen.focused!r}",
            )
    finally:
        prompts_db.close_connection()


@pytest.mark.asyncio
async def test_notes_entry_window_close_waits_for_a_filter_being_repainted():
    """Review of TASK-42422: when the entry window closes on an empty Notes
    list with nothing focused, the expiry lands on the filter. A filter a
    queued repaint is about to replace must not take that landing (Textual's
    reset would move it to a pane grip); the expiry waits for the repaint and
    lands on the new filter.
    """
    app = _build_test_app()
    _seed_conversations(
        app, _two_conversations(), notes=[], media=_two_media_items()
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes").press()
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "library-notes-filter"
            and not screen._library_pending_list_entry_focus,
            message=lambda: f"Notes entry never settled: {screen.focused!r}",
        )
        old_filter = screen.focused
        screen.set_focus(None)
        # The window is still open, and the canvas holding the filter has a
        # repaint queued, when the window's timer fires.
        screen._library_pending_list_entry_focus = True
        screen.query_one("#library-notes-canvas").refresh(recompose=True)
        screen._expire_library_list_entry_focus()
        assert screen.focused is None, f"landed on {screen.focused!r} mid-repaint"

        def on_new_filter() -> bool:
            focused = screen.focused
            return (
                getattr(focused, "id", None) == "library-notes-filter"
                and focused is not old_filter
                and focused in screen.focus_chain
                and not screen._library_pending_list_entry_focus
            )

        await _wait_for_condition(
            pilot,
            on_new_filter,
            message=lambda: f"The window closed on {screen.focused!r}",
        )
        await pilot.pause(0.5)  # a late reset would show here
        assert on_new_filter(), repr(screen.focused)
        assert not screen.focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)


@pytest.mark.asyncio
async def test_list_entry_lands_on_mounted_rows_while_the_screen_lock_is_held():
    """Re-review of TASK-42422: the running-repaint check reads each
    ancestor's lock but stops below the Screen. Rows a whole-screen recompose
    has mounted are final, and waiting for the whole screen to mount could
    outlast the entry window and leave focus unset. With the screen's lock
    held and the Media rows mounted, a re-armed entry still lands on row 0.
    """
    app = _build_test_app()
    _seed_conversations(
        app, _two_conversations(), notes=_two_notes(), media=_two_media_items()
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media").press()
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == _FIRST_ROW["media"]
            and not screen._library_pending_list_entry_focus,
            message=lambda: f"Media entry never settled: {screen.focused!r}",
        )
        release_screen = asyncio.Event()

        async def hold_screen_lock() -> None:
            async with screen.lock:  # as a running screen recompose holds it
                await release_screen.wait()

        holder = asyncio.create_task(hold_screen_lock())
        landed = None
        try:
            for _ in range(100):
                if screen.lock.is_locked:
                    break
                await asyncio.sleep(0.01)
            assert screen.lock.is_locked
            screen.set_focus(None)
            screen._arm_library_list_entry_focus()
            for _ in range(150):  # 1.5 s, inside the 2 s window
                if screen.focused is not None:
                    break
                await asyncio.sleep(0.01)
            landed = screen.focused
        finally:
            release_screen.set()
            await holder
        assert getattr(landed, "id", None) == _FIRST_ROW["media"], repr(landed)


@pytest.mark.asyncio
async def test_notes_window_close_lands_anyway_after_its_retry_cap(monkeypatch):
    """Re-review of TASK-42422: the window-close wait for a repainting Notes
    filter is bounded. With the filter always reading as replaced, the
    expiry retries ``LIBRARY_LIST_ENTRY_FOCUS_EXPIRY_RETRIES`` times, then
    lands on the filter and disarms, and schedules nothing more.
    """
    app = _build_test_app()
    _seed_conversations(
        app, _two_conversations(), notes=[], media=_two_media_items()
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes").press()
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "library-notes-filter"
            and not screen._library_pending_list_entry_focus,
            message=lambda: f"Notes entry never settled: {screen.focused!r}",
        )
        calls: list[int] = []
        expire = type(screen)._expire_library_list_entry_focus

        def counted_expire(self, *args):
            calls.append(len(calls))
            return expire(self, *args)

        monkeypatch.setattr(
            library_screen_module, "_library_entry_target_replaced", lambda _w: True
        )
        monkeypatch.setattr(
            type(screen), "_expire_library_list_entry_focus", counted_expire
        )
        screen.set_focus(None)
        screen._library_pending_list_entry_focus = True
        screen._expire_library_list_entry_focus()
        assert screen.focused is None  # waiting, not landed
        cap = LIBRARY_LIST_ENTRY_FOCUS_EXPIRY_RETRIES
        await _wait_for_condition(
            pilot,
            lambda: not screen._library_pending_list_entry_focus,
            message=lambda: f"The window never closed after {len(calls)} calls.",
        )
        assert len(calls) == cap + 1, calls
        assert getattr(screen.focused, "id", None) == "library-notes-filter"
        await pilot.pause(0.3)  # nothing left scheduled
        assert len(calls) == cap + 1, calls


@pytest.mark.asyncio
async def test_a_reset_onto_a_grip_inside_the_media_entry_window_keeps_the_entry(
    monkeypatch,
):
    """TASK-42473: Media treats Textual's focus reset onto a pane grip, inside
    its list-entry window, as the app's own landing, as Notes does. A Media
    repaint removes the focused ``type:`` control while the entry waits for
    the repaint's rows; the reset parks focus on the Library grip. The entry
    stays armed with nothing focused, then lands on the first row.
    """
    app = _build_test_app()
    _seed_conversations(
        app, _two_conversations(), notes=_two_notes(), media=_two_media_items()
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media").press()
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == _FIRST_ROW["media"]
            and not screen._library_pending_list_entry_focus,
            message=lambda: f"Media entry never settled: {screen.focused!r}",
        )
        screen.set_focus(screen.query_one("#library-media-type-filter"))
        await pilot.pause()
        landed: list[object] = []
        set_focus = type(screen).set_focus

        def recorded_set_focus(self, widget, *args, **kwargs):
            landed.append(widget)
            return set_focus(self, widget, *args, **kwargs)

        release_rows = asyncio.Event()
        compose_rows = LibraryMediaRowScroll._compose

        async def held_rows(self):
            await release_rows.wait()
            await compose_rows(self)

        monkeypatch.setattr(type(screen), "set_focus", recorded_set_focus)
        monkeypatch.setattr(LibraryMediaRowScroll, "_compose", held_rows)
        # Review: a loaded host must not close the window mid-test.
        monkeypatch.setattr(
            library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS", 10.0
        )
        try:
            screen._arm_library_list_entry_focus()
            # The repaint removes the focused control; its rows wait.
            screen.query_one("#library-media-canvas").refresh(recompose=True)
            # Not ``pilot.pause``: it waits for every pump, the held one too.
            for _ in range(500):
                grips = [
                    widget
                    for widget in landed
                    if widget is not None
                    and widget.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
                ]
                if grips and (
                    screen.focused is None
                    or not screen._library_pending_list_entry_focus
                ):
                    break
                await asyncio.sleep(0.01)
            assert grips, f"Textual's reset never landed on a grip: {landed!r}"
            held_focus = screen.focused
            held_armed = screen._library_pending_list_entry_focus
        finally:
            release_rows.set()
        assert held_armed, f"The grip landing disarmed the entry ({held_focus!r})."
        assert held_focus is None, f"Focus was left on {held_focus!r}."
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == _FIRST_ROW["media"]
            and not screen._library_pending_list_entry_focus,
            message=lambda: f"The entry never landed: {screen.focused!r}",
            timeout=30.0,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["media", "notes"])
@pytest.mark.parametrize("gesture", ["click", "tab"])
async def test_a_users_own_move_to_a_grip_disarms_the_list_entry(
    route, gesture, monkeypatch
):
    """TASK-42473: only Textual's reset onto a grip is the app's own. A click
    on a grip, or Tab from the last row onto one, inside the entry window is
    the user's move on Media and Notes alike: the entry disarms and focus
    stays on the grip.
    """
    last_row = {"media": "library-media-row-1", "notes": "library-notes-tree-note-2"}
    app = _build_test_app()
    _seed_conversations(
        app, _two_conversations(), notes=_two_notes(), media=_two_media_items()
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one(f"#library-row-browse-{route}").press()
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == _FIRST_ROW[route]
            and not screen._library_pending_list_entry_focus,
            message=lambda: f"{route} entry never settled: {screen.focused!r}",
        )
        # Review: a loaded host must not close the window before the gesture.
        monkeypatch.setattr(
            library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS", 10.0
        )
        screen._arm_library_list_entry_focus()
        await pilot.pause()  # the entry's own landing on the first row
        if gesture == "tab":
            screen.set_focus(screen.query_one(f"#{last_row[route]}"))
            await pilot.pause()
            assert getattr(screen.focused, "id", None) == last_row[route]
        assert screen._library_pending_list_entry_focus
        if gesture == "tab":
            await pilot.press("tab")
        else:
            await pilot.click("#library-browse-items-grip")
        await pilot.pause()
        assert not screen._library_pending_list_entry_focus
        assert getattr(screen.focused, "id", None) == "library-browse-items-grip"
        await pilot.pause(0.3)
        assert getattr(screen.focused, "id", None) == "library-browse-items-grip"


def _slow_first_page(monkeypatch, *, delay: float) -> None:
    """Make every Media page fetch arrive ``delay`` seconds late (TASK-43743)."""
    search = LibraryMediaBrowseController._search

    async def slow_search(self, scope):
        await asyncio.sleep(delay)
        return await search(self, scope)

    monkeypatch.setattr(LibraryMediaBrowseController, "_search", slow_search)


@pytest.mark.asyncio
async def test_a_media_entry_waits_for_a_slow_first_page(monkeypatch):
    """TASK-43743: a Media list whose first page is still loading is not an
    empty one. The entry used to land on the empty page's ``type:`` filter
    (the toolbar keeps it) when the page arrived after the first attempt, and
    stayed there: the nightly UI shard 33 red ("media entry never settled").
    """
    _slow_first_page(monkeypatch, delay=0.5)
    # Inside the window (4x the delay): the page lands while the entry is armed.
    monkeypatch.setattr(
        library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS", 2.0
    )
    app = _build_test_app()
    _seed_conversations(
        app, _two_conversations(), notes=_two_notes(), media=_two_media_items()
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media").press()
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == _FIRST_ROW["media"]
            and not screen._library_pending_list_entry_focus,
            message=lambda: f"media entry never settled: {screen.focused!r}",
        )


@pytest.mark.asyncio
async def test_an_empty_media_page_later_than_the_window_still_lands(monkeypatch):
    """TASK-43743 review: an EMPTY first page that arrives after the entry's
    window closed left nothing focused once the entry waited for it. The
    window's close keeps a loading Media entry until its page settles, then
    lands it as an in-window entry would: here the empty page's fallback.
    """
    # Later than the window and its ~1 s of close-time retries together.
    _slow_first_page(monkeypatch, delay=2.5)
    monkeypatch.setattr(
        library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS", 0.25
    )
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes(), media=[])
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media").press()
        await _wait_for_condition(
            pilot,
            lambda: not screen._library_media_browse_controller.loading
            and not screen._library_pending_list_entry_focus
            and screen.focused is not None
            and screen.focused is screen._library_media_empty_list_fallback_target(),
            message=lambda: f"empty media entry landed on: {screen.focused!r}",
        )


@pytest.mark.asyncio
async def test_a_media_entry_stops_waiting_for_a_page_that_never_settles(
    monkeypatch,
):
    """TASK-43743 review: the window's close waits for a loading Media page
    for a bounded number of ticks, not for as long as the page never comes.
    """
    never = asyncio.Event()

    async def stuck_search(self, scope):
        await never.wait()

    monkeypatch.setattr(LibraryMediaBrowseController, "_search", stuck_search)
    monkeypatch.setattr(
        library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS", 0.25
    )
    monkeypatch.setattr(
        library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_LOADING_RETRIES", 4
    )
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes(), media=[])
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media").press()
        await _wait_for_condition(
            pilot,
            lambda: screen._library_media_browse_controller.loading
            and not screen._library_pending_list_entry_focus
            and screen._library_list_entry_focus_timer is None,
            message=lambda: "a never-loading Media page kept the entry armed",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_page", [False, True], ids=["ordinary", "loading-page"])
async def test_a_no_op_focus_reset_records_no_landing(monkeypatch, hold_page):
    """TASK-42473 review: Textual's reset does nothing for a widget that
    does not hold focus (a blur of an unfocused control), so it must not
    record whatever holds focus as a reset landing.
    """
    app = _build_test_app()
    _seed_conversations(
        app, _two_conversations(), notes=_two_notes(), media=_two_media_items()
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        result_held, release = asyncio.Event(), asyncio.Event()
        loading_attempts: list[None] = []
        premature_fallback: list[None] = []
        if hold_page:
            browse = screen._library_media_browse_controller
            search = browse._search
            enter = screen._focus_library_list_entry
            empty_target = screen._library_media_empty_list_fallback_target

            async def hold_first_result(scope):
                result = await search(scope)
                if not result_held.is_set():
                    assert result.items
                    result_held.set()
                    await release.wait()
                return result

            def record_empty_target():
                if result_held.is_set() and browse.loading:
                    premature_fallback.append(None)
                return empty_target()

            def observe_loading_entry():
                controls = screen.query("#library-media-type-filter")
                observed = (
                    result_held.is_set()
                    and browse.loading
                    and screen._library_pending_list_entry_focus
                    and not screen.query(".library-media-row")
                    and any(
                        control in screen.focus_chain
                        and not control.disabled
                        and not library_screen_module._library_entry_target_replaced(
                            control
                        )
                        for control in controls
                    )
                )
                enter()
                if observed and not release.is_set():
                    loading_attempts.append(None)
                    release.set()

            monkeypatch.setattr(browse, "_search", hold_first_result)
            monkeypatch.setattr(
                screen, "_library_media_empty_list_fallback_target", record_empty_target
            )
            monkeypatch.setattr(
                screen, "_focus_library_list_entry", observe_loading_entry
            )

        screen.query_one("#library-row-browse-media").press()
        try:
            await _wait_for_condition(
                pilot,
                lambda: (
                    getattr(screen.focused, "id", None) == _FIRST_ROW["media"]
                    and not screen._library_pending_list_entry_focus
                ),
                message=lambda: f"Media entry never settled: {screen.focused!r}",
            )
        finally:
            release.set()
        if hold_page:
            assert len(loading_attempts) == 1
            assert not premature_fallback
        row = screen.focused
        screen._library_reset_landing = None
        screen.query_one("#library-browse-items-grip").blur()
        assert screen.focused is row
        assert screen._library_reset_landing is None


# --- TASK-43527: a first Media visit whose first page is slow ----------------

#: What a first Media visit lands on once its slow first page has settled.
_SLOW_FIRST_PAGE_LANDING = {
    "rows": _FIRST_ROW["media"],
    "empty": "library-media-empty-import",
    "failed": "library-media-retry",
}


def _media_panes_drawn(screen) -> bool:
    """Whether the Media panes are drawn at the shell's first measured layout.

    TASK-43527 (CI run 47894880472): the Media shell applies its pane layout
    when it learns its width, and the list entry can count an attempt in the
    same step, before the screen redraws. A click aimed then reads the
    Library grip's old place (the Library pane not drawn yet) and lands on
    the Library rail, which takes no focus. A test that clicks a Media pane
    grip right after the entry's first attempt waits for this first.

    Until that first measurement the shell holds the zero-width sentinel
    layout (every pane width 0; see ``_sync_library_media_reader_layout_from_shell``),
    which is drawn too, so being drawn is not enough: the real layout would
    still move the grip after the wait.
    """
    shell = screen.query_one(".library-media-route")
    layout = shell.effective_layout
    if not (layout.library_width or layout.items_width or layout.reader_width):
        return False
    grip = shell.library_grip
    try:
        under_grip, _ = screen.get_widget_at(grip.region.x, grip.region.y)
    except NoWidget:
        return False
    return (
        shell.library.region.width
        == (layout.library_width if layout.library_open else 0)
        and shell.items.region.width == (layout.items_width if layout.items_open else 0)
        and under_grip is grip
    )


def _hold_the_first_media_page(
    monkeypatch,
    screen,
    page: str,
    *,
    window: float | None = 10.0,
    loading_ticks: int | None = None,
):
    """Hold the Media page search, and count the attempts made against it.

    Returns ``(release, loading_attempts)``. An attempt is counted when it
    finds what the old code answered with ``type:``: the toolbar live and
    reachable, no row, and no repaint queued or running. ``window`` is the
    entry window for the test, long by default so a loaded host cannot close
    it while the page is held; ``None`` keeps the product's own.
    ``loading_ticks`` shortens the entry's wait for a loading page past the
    window's close (TASK-43743; about 10 s in the product).
    """
    release = asyncio.Event()
    loading_attempts: list[None] = []
    search = LibraryMediaBrowseController._search
    enter_list = type(screen)._focus_library_list_entry

    async def held_search(self, scope):
        await release.wait()
        if page == "failed":
            raise RuntimeError("the first Media page failed")
        return await search(self, scope)

    def counted_entry(self):
        found = self.query("#library-media-type-filter")
        control = found.first() if found else None
        if (
            control is not None
            and control in self.focus_chain
            and not library_screen_module._library_entry_target_replaced(control)
            and not self.query(".library-media-row")
        ):
            loading_attempts.append(None)
        return enter_list(self)

    monkeypatch.setattr(LibraryMediaBrowseController, "_search", held_search)
    monkeypatch.setattr(type(screen), "_focus_library_list_entry", counted_entry)
    if window is not None:
        monkeypatch.setattr(
            library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS", window
        )
    if loading_ticks is not None:
        monkeypatch.setattr(
            library_screen_module,
            "LIBRARY_LIST_ENTRY_FOCUS_LOADING_RETRIES",
            loading_ticks,
        )
    return release, loading_attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("page", ["rows", "empty", "failed"])
async def test_a_first_media_visit_waits_for_its_loading_page(page, monkeypatch):
    """TASK-43527 (CI run 46306183250 and two before): no rows yet is not empty.

    On a first visit the Media canvas draws its toolbar while the first page
    is still loading. An entry attempt in that gap found no row, landed on the
    empty list's ``type:`` control, and that landing ended the entry, so the
    rows arrived with focus left on ``type:``. With the page held, nothing
    takes focus and the entry keeps waiting; once the page settles, focus is
    on the first row, or on the empty or failed page's own recovery control.
    The wait is TASK-43743's. This pins all three page outcomes, and that an
    attempt really met the canvas settled and still loading.
    """
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=_two_notes(),
        media=[] if page == "empty" else _two_media_items(),
    )
    host = LibraryProductionCSSHarness(app)
    expected = _SLOW_FIRST_PAGE_LANDING[page]
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        release_page, loading_attempts = _hold_the_first_media_page(
            monkeypatch, screen, page
        )
        try:
            screen.query_one("#library-row-browse-media").press()
            # A second attempt shows the first neither landed nor gave up.
            for _ in range(1500):
                if len(loading_attempts) >= 2 or (
                    loading_attempts and not screen._library_pending_list_entry_focus
                ):
                    break
                await asyncio.sleep(0.01)
            held_focus = screen.focused
            held_armed = screen._library_pending_list_entry_focus
        finally:
            release_page.set()  # never leave a held load for teardown
        assert len(loading_attempts) >= 2, (
            f"Expected >=2 loading entry attempts, got {len(loading_attempts)}."
        )
        assert held_focus is None, f"focus on {held_focus!r} while the page loads"
        assert held_armed, "The entry stopped waiting while the page was loading."
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == expected
            and screen.focused in screen.focus_chain,
            message=lambda: f"{expected}: focus on {screen.focused!r}",
        )
        if page == "rows":
            # A waiting entry leaves a retry tick behind, and that tick runs
            # the entry again on the row it has just landed on. No focus
            # event follows a write onto the focused row, so it must not mark
            # the row as the system's landing: the mark would outlive the
            # window and the user's next move onto that row would not select.
            await _wait_for_condition(
                pilot,
                lambda: screen._library_notes_programmatic_focus_target is None,
                message="The landing's own mark was never consumed.",
                timeout=5.0,
            )
            screen._focus_library_list_entry()
            assert screen._library_notes_programmatic_focus_target is None
        # Close the window as its timer would, not ten seconds from now.
        screen._expire_library_list_entry_focus()
        assert not screen._library_pending_list_entry_focus
        await pilot.pause(0.5)  # a late restore or repaint would show here
        assert getattr(screen.focused, "id", None) == expected, repr(screen.focused)
        assert not screen.focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
        assert screen._library_notes_programmatic_focus_target is None


@pytest.mark.asyncio
@pytest.mark.parametrize("page", ["rows", "empty", "failed"])
async def test_a_first_media_page_later_than_the_entrys_whole_wait_still_lands(
    page, monkeypatch
):
    """TASK-43527: a page later than the entry's whole wait still lands.

    The entry waits for a loading page through its window (2 s, the product's
    own here) and then for a bounded number of ticks past the close
    (TASK-43743: about 10 s in the product, four ticks here). When that wait
    ends first, nothing holds focus, and the page's own result has to land
    it: on the first row, or on the empty or failed page's recovery control,
    which has no first row to ask for. The page is held until the entry has
    given up.
    """
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=_two_notes(),
        media=[] if page == "empty" else _two_media_items(),
    )
    host = LibraryProductionCSSHarness(app)
    expected = _SLOW_FIRST_PAGE_LANDING[page]
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        release_page, _ = _hold_the_first_media_page(
            monkeypatch, screen, page, window=None, loading_ticks=4
        )
        try:
            screen.query_one("#library-row-browse-media").press()
            # Armed, then not: no attempt has to be seen inside the window.
            await _wait_for_condition(
                pilot,
                lambda: screen._library_pending_list_entry_focus,
                message="The rail press never armed the list entry.",
            )
            await _wait_for_condition(
                pilot,
                lambda: not screen._library_pending_list_entry_focus,
                message="The entry never gave up on the held page.",
            )
            closed_focus = screen.focused
            closed_timers = (
                screen._library_list_entry_focus_timer,
                screen._library_list_entry_focus_retry_timer,
            )
        finally:
            release_page.set()  # never leave a held load for teardown
        assert closed_focus is None, f"focus on {closed_focus!r} at the give-up"
        assert closed_timers == (None, None), closed_timers
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == expected
            and screen.focused in screen.focus_chain,
            message=lambda: f"{expected}: focus on {screen.focused!r}",
        )
        await pilot.pause(0.5)  # a late restore or repaint would show here
        assert getattr(screen.focused, "id", None) == expected, repr(screen.focused)
        assert not screen.focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
        assert not screen._library_pending_list_entry_focus
        assert screen._library_notes_programmatic_focus_target is None


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["down", "tab"])
async def test_a_key_during_a_loading_first_media_page_ends_the_entry(
    key, monkeypatch
):
    """TASK-43527: the wait for a loading page ends when the user takes over.

    Where the page's result then puts focus is not this test's subject
    (TASK-43528). The next test pins the landing that follows a key on a
    page with no row.
    """
    app = _build_test_app()
    _seed_conversations(
        app, _two_conversations(), notes=_two_notes(), media=_two_media_items()
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        release_page, loading_attempts = _hold_the_first_media_page(
            monkeypatch, screen, "rows"
        )
        try:
            screen.query_one("#library-row-browse-media").press()
            await _wait_for_condition(
                pilot,
                lambda: bool(loading_attempts),
                message="No entry attempt saw the canvas settled and loading.",
            )
            assert screen.focused is None, repr(screen.focused)
            assert screen._library_pending_list_entry_focus
            await pilot.press(key)
            await pilot.pause()
            assert not screen._library_pending_list_entry_focus, key
            assert screen._library_list_entry_focus_timer is None
            assert screen._library_list_entry_focus_retry_timer is None
            attempts_at_key = len(loading_attempts)
            await pilot.pause(0.3)  # six retry ticks, had the entry kept going
            assert len(loading_attempts) == attempts_at_key
            assert screen._library_media_browse_controller.loading
        finally:
            release_page.set()  # never leave a held load for teardown
        await _wait_for_condition(
            pilot,
            lambda: not screen._library_media_browse_controller.loading
            and len(screen.query(".library-media-row")) > 0,
            message="The released page never showed its rows.",
        )
        assert not screen._library_pending_list_entry_focus


@pytest.mark.asyncio
@pytest.mark.parametrize("page", ["empty", "failed"])
async def test_a_key_that_leaves_focus_nowhere_is_followed_by_the_late_landing(
    page, monkeypatch
):
    """TASK-43527 review pass 5: a page with no row lands where nothing is focused.

    A key during the load ends the entry. When it leaves focus nowhere (Down
    with nothing focused), a page that then settles empty or failed still
    lands its recovery control, as a visit left alone does: the page result's
    follow-up arms the entry again because nothing holds focus, whatever
    ended the entry.
    """
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=_two_notes(),
        media=[] if page == "empty" else _two_media_items(),
    )
    host = LibraryProductionCSSHarness(app)
    recovery = _SLOW_FIRST_PAGE_LANDING[page]
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        release_page, loading_attempts = _hold_the_first_media_page(
            monkeypatch, screen, page
        )
        try:
            screen.query_one("#library-row-browse-media").press()
            await _wait_for_condition(
                pilot,
                lambda: bool(loading_attempts),
                message="No entry attempt saw the canvas settled and loading.",
            )
            assert screen.focused is None, repr(screen.focused)
            await pilot.press("down")
            await pilot.pause()
            assert not screen._library_pending_list_entry_focus
            assert screen.focused is None, repr(screen.focused)
        finally:
            release_page.set()  # never leave a held load for teardown
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == recovery
            and screen.focused in screen.focus_chain,
            message=lambda: f"{recovery}: focus on {screen.focused!r}",
        )
        await pilot.pause(0.5)  # a late restore or repaint would show here
        assert getattr(screen.focused, "id", None) == recovery, repr(screen.focused)
        assert not screen._library_pending_list_entry_focus
        assert screen._library_notes_programmatic_focus_target is None


@pytest.mark.asyncio
@pytest.mark.parametrize("page", ["empty", "failed"])
async def test_a_clicked_pane_grip_keeps_focus_when_a_late_page_has_no_row(
    page, monkeypatch
):
    """TASK-43527 review: a focused pane grip is not "nowhere".

    A late page with no row lands its recovery control only when nothing
    holds focus. A grip the user clicked while the page loaded is their own
    move (TASK-42473): the page's result must leave it alone.
    """
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=_two_notes(),
        media=[] if page == "empty" else _two_media_items(),
    )
    host = LibraryProductionCSSHarness(app)
    recovery = _SLOW_FIRST_PAGE_LANDING[page]
    grip = "library-browse-library-grip"
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        release_page, loading_attempts = _hold_the_first_media_page(
            monkeypatch, screen, page
        )
        try:
            screen.query_one("#library-row-browse-media").press()
            await _wait_for_condition(
                pilot,
                lambda: bool(loading_attempts),
                message="No entry attempt saw the canvas settled and loading.",
            )
            await _wait_for_condition(
                pilot,
                lambda: _media_panes_drawn(screen),
                message="The Media panes were never drawn at their applied layout.",
            )
            await _until_hittable(screen, pilot, f"#{grip}")
            assert await pilot.click(f"#{grip}"), "The click did not land on the grip."
            await pilot.pause()
            assert getattr(screen.focused, "id", None) == grip, repr(screen.focused)
            assert not screen._library_pending_list_entry_focus
        finally:
            release_page.set()  # never leave a held load for teardown
        await _wait_for_condition(
            pilot,
            lambda: not screen._library_media_browse_controller.loading
            and len(screen.query(f"#{recovery}")) == 1
            and screen.query_one(f"#{recovery}") in screen.focus_chain,
            message=f"The released page never offered {recovery}.",
        )
        await pilot.pause(0.5)  # a landing over the grip would show here
        assert getattr(screen.focused, "id", None) == grip, repr(screen.focused)
        assert not screen._library_pending_list_entry_focus


# --- TASK-43528: a move the user makes while the first Media page loads ------


async def _media_page_is_loading(screen, loading_attempts) -> None:
    """Wait for the state a user's move is made in.

    The canvas is drawn in its loading state and the list entry has already
    made an attempt against it (see ``_hold_the_first_media_page``).
    """
    for _ in range(1500):
        if loading_attempts and screen._library_media_browse_controller.loading:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("The Media canvas never settled in its loading state.")


def _first_media_page_arrived(screen) -> bool:
    """Whether the released page's rows are mounted and can take focus."""
    rows = screen.query("#library-media-row-0")
    return bool(
        rows
        and not screen._library_media_browse_controller.loading
        and _media_canvas_repainted(screen)
        and rows.first() in screen.focus_chain
    )


async def _until_hittable(screen, pilot, selector: str) -> None:
    """Wait until a mouse event aimed at one control would land on it.

    The rail press repaints the rail. An event aimed at a control that has no
    region yet lands on whatever sits at the screen's origin instead.
    """

    def hittable() -> bool:
        control = screen.query_one(selector)
        region = control.region
        if not region.area or control not in screen.focus_chain:
            return False
        try:
            under, _ = screen.get_widget_at(*region.center)
        except NoWidget:
            return False
        return under is control

    await _wait_for_condition(
        pilot, hittable, message=f"{selector} never became clickable."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gesture",
    [
        "search-click",
        "search-click-ahead-of-its-mouse-down",
        "tab",
        "click-on-a-pane-grip",
    ],
)
async def test_a_users_move_while_the_media_page_loads_is_kept_when_it_arrives(
    gesture, monkeypatch
):
    """TASK-43528: the page's own first-row request yields to the user's move.

    The rail press asks for focus on the first row once the page arrives. A
    user who clicked the rail's search box, or pressed Tab, while the page
    was loading was pulled to the first row when the rows arrived. The user's
    own input now withdraws that request, as it ends the list entry, and
    focus stays where they put it.

    Each withdrawal site has its own case. Tab reaches only the input funnel
    (``on_key`` and the focus action). A click also withdraws before Textual
    moves focus (``get_focusable_widget_at``): the second case keeps the
    click's ``on_mouse_down`` from the screen until the page has landed, so
    nothing else can have withdrawn the request. The last case is the one
    grip that keeps focus: the one the user's own click chose.
    """
    app = _build_test_app()
    _seed_conversations(
        app, _two_conversations(), notes=_two_notes(), media=_two_media_items()
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        release_page, loading_attempts = _hold_the_first_media_page(
            monkeypatch, screen, "rows"
        )
        focus_writes: list[object] = []
        late_mouse_downs: list[object] = []
        mouse_down = type(screen).on_mouse_down
        set_focus = type(screen).set_focus

        def recorded_set_focus(self, widget, *args, **kwargs):
            focus_writes.append(widget)
            return set_focus(self, widget, *args, **kwargs)

        try:
            screen.query_one("#library-row-browse-media").press()
            await _media_page_is_loading(screen, loading_attempts)
            if gesture == "tab":
                await pilot.press("tab")
            elif gesture == "click-on-a-pane-grip":
                # The Library grip: its click closes the rail pane, not the
                # Items pane, so the first row can still take focus. The grip
                # sits at the rail's edge and moves when the rail gets its
                # width, so wait for the rail first (its search box can be
                # hit), then aim at the grip.
                await _until_hittable(screen, pilot, "#library-search-input")
                await _until_hittable(screen, pilot, "#library-browse-library-grip")
                assert await pilot.click("#library-browse-library-grip"), (
                    "The click missed the Library grip."
                )
            else:
                pre_focus_entry_armed: list[tuple[object, bool]] = []
                if gesture == "search-click-ahead-of-its-mouse-down":
                    monkeypatch.setattr(
                        type(screen),
                        "on_mouse_down",
                        lambda self, event: late_mouse_downs.append(event),
                    )

                    def observe_click_focus(self, widget, *args, **kwargs):
                        pre_focus_entry_armed.append(
                            (widget, self._library_pending_list_entry_focus)
                        )
                        return set_focus(self, widget, *args, **kwargs)

                    monkeypatch.setattr(type(screen), "set_focus", observe_click_focus)
                await _until_hittable(screen, pilot, "#library-search-input")
                assert await pilot.click("#library-search-input"), (
                    "The click missed the search box."
                )
                if gesture == "search-click-ahead-of-its-mouse-down":
                    search_focus_events = [
                        armed
                        for widget, armed in pre_focus_entry_armed
                        if getattr(widget, "id", None) == "library-search-input"
                    ]
                    assert search_focus_events == [False], (
                        "get_focusable_widget_at must disarm Media entry focus "
                        f"before set_focus/on_descendant_focus: {pre_focus_entry_armed!r}"
                    )
            await _wait_for_condition(
                pilot,
                lambda: screen.focused is not None
                and not screen._library_pending_list_entry_focus,
                message=lambda: f"The move never took focus: {screen.focused!r}",
            )
            moved_to = screen.focused
            still_loading = screen._library_media_browse_controller.loading
            # From here on, every focus write is the app's, not the user's.
            monkeypatch.setattr(type(screen), "set_focus", recorded_set_focus)
        finally:
            release_page.set()  # never leave a held load for teardown
        assert still_loading, "The page arrived before the user's move."
        assert moved_to.is_attached, repr(moved_to)
        assert not any(
            node.id == "library-media-canvas" for node in moved_to.ancestors_with_self
        ), f"The move landed inside the Media list: {moved_to!r}"
        if gesture == "click-on-a-pane-grip":
            assert moved_to.id == "library-browse-library-grip", repr(moved_to)
        elif gesture != "tab":
            assert moved_to.id == "library-search-input", repr(moved_to)
        await _wait_for_condition(
            pilot,
            lambda: _first_media_page_arrived(screen),
            message="The released page never mounted a focusable first row.",
        )
        await pilot.pause(0.5)  # a late landing would show here
        stolen = [
            widget
            for widget in focus_writes
            if widget is not None and widget.has_class("library-media-row")
        ]
        assert not stolen, f"The page result focused {stolen!r} over {moved_to!r}."
        assert screen.focused is moved_to, repr(screen.focused)
        if gesture == "search-click-ahead-of-its-mouse-down":
            assert late_mouse_downs, "The click's mouse-down never reached the screen."
            for event in late_mouse_downs:
                mouse_down(screen, event)
            await pilot.pause()
            assert screen.focused is moved_to, repr(screen.focused)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "visit",
    [
        "fresh",
        "from-notes",
        "fresh-then-a-key-that-moves-nothing",
        "fresh-then-a-key-and-a-grip-nobody-chose",
    ],
)
async def test_a_media_visit_left_alone_lands_on_the_first_row_after_the_entrys_wait(
    visit, monkeypatch
):
    """TASK-43528: what the page's first-row request still does.

    A page that arrives after the list entry has stopped waiting for it (the
    window, then TASK-43743's bounded wait for a loading page) lands on the
    first row when the user has made no move. On a fresh Library nothing is
    focused by then: the rail press repaints the pressed row away. On a visit
    from Notes the pressed rail row keeps focus, outside Media's panes like
    the search box, which is why the request is withdrawn by the user's input
    and not by where focus sits. A key that moves nothing withdraws it too,
    and the row still lands when nothing holds focus, or only a pane grip
    that Textual's own reset parked it on: there is no move to override.
    """
    app = _build_test_app()
    _seed_conversations(
        app, _two_conversations(), notes=_two_notes(), media=_two_media_items()
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        if visit == "from-notes":
            screen.query_one("#library-row-browse-notes").press()
            await _wait_for_condition(
                pilot,
                lambda: getattr(screen.focused, "id", None) == _FIRST_ROW["notes"]
                and not screen._library_pending_list_entry_focus,
                message=lambda: f"Notes entry never settled: {screen.focused!r}",
            )
        release_page, loading_attempts = _hold_the_first_media_page(
            monkeypatch, screen, "rows"
        )
        try:
            if visit == "from-notes":
                # A real click: it is what leaves focus on the rail row.
                assert await pilot.click("#library-row-browse-media")
            else:
                screen.query_one("#library-row-browse-media").press()
            await _media_page_is_loading(screen, loading_attempts)
            if visit.startswith("fresh-then-a-key"):
                assert screen._library_pending_list_entry_focus
                await pilot.press("f20")
                assert not screen._library_pending_list_entry_focus, (
                    "The key never reached the screen."
                )
            if visit == "fresh-then-a-key-and-a-grip-nobody-chose":
                # A repaint removes the focused control, and Textual's reset
                # parks focus on a pane grip: no click or Tab chose it.
                screen.set_focus(screen.query_one("#library-media-type-filter"))
                await pilot.pause()
                screen.query_one("#library-media-canvas").refresh(recompose=True)
                for _ in range(500):
                    parked = screen.focused
                    if parked is not None and parked.has_class(
                        LIBRARY_ADAPTIVE_READER_GRIP_CLASS
                    ):
                        break
                    await asyncio.sleep(0.01)
            # End the entry as its last timer tick would: the window closed,
            # and no tick left of the wait for a loading page (TASK-43743).
            screen._expire_library_list_entry_focus(loading_retries=0)
            await asyncio.sleep(0.2)  # a landing made by the close shows here
            held_focus = screen.focused
            held_armed = screen._library_pending_list_entry_focus
            still_loading = screen._library_media_browse_controller.loading
        finally:
            release_page.set()  # never leave a held load for teardown
        assert still_loading, "The page arrived before the entry gave up."
        assert not held_armed, "The entry never stopped waiting for the page."
        if visit == "from-notes":
            assert getattr(held_focus, "id", None) == "library-row-browse-media", (
                f"The pressed rail row lost focus during the load: {held_focus!r}"
            )
        elif visit == "fresh-then-a-key-and-a-grip-nobody-chose":
            assert held_focus is not None and held_focus.has_class(
                LIBRARY_ADAPTIVE_READER_GRIP_CLASS
            ), f"Textual's reset never parked focus on a grip: {held_focus!r}"
        else:
            assert held_focus is None, f"focus on {held_focus!r} while the page loads"
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == _FIRST_ROW["media"]
            and screen.focused in screen.focus_chain,
            message=lambda: f"The late page never landed: {screen.focused!r}",
        )
        await pilot.pause(0.5)  # a late restore or repaint would show here
        assert getattr(screen.focused, "id", None) == _FIRST_ROW["media"], repr(
            screen.focused
        )
        assert not screen._library_pending_list_entry_focus


@pytest.mark.asyncio
async def test_a_repaint_restores_a_focused_first_row_after_the_users_input(
    monkeypatch,
):
    """TASK-43528: the guard covers the request's own landing, not a restore.

    With the first row focused, every Media repaint re-applies that row's
    identity to put focus back once the repaint has removed the row. That is
    not the page's landing, so the user's own input since the rail press must
    not stop it, wherever Textual's reset left focus in between. Here the
    Library grip cannot take focus, so the reset lands on a rail control,
    which holds focus as a control the user chose would.
    """
    app = _build_test_app()
    _seed_conversations(
        app, _two_conversations(), notes=_two_notes(), media=_two_media_items()
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media").press()
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == _FIRST_ROW["media"]
            and not screen._library_pending_list_entry_focus
            and _media_canvas_repainted(screen),
            message=lambda: f"Media entry never settled: {screen.focused!r}",
        )
        await pilot.press("f20")  # the user's own input withdraws the request
        row = screen.focused
        assert getattr(row, "id", None) == _FIRST_ROW["media"], repr(row)
        screen.query_one("#library-browse-library-grip").can_focus = False
        landed: list[object] = []
        set_focus = type(screen).set_focus

        def recorded_set_focus(self, widget, *args, **kwargs):
            landed.append(widget)
            return set_focus(self, widget, *args, **kwargs)

        monkeypatch.setattr(type(screen), "set_focus", recorded_set_focus)
        # A sync with no control of its own, as a facet result makes, and the
        # repaint it asks for.
        screen._sync_library_media_browse_state(None)
        screen.query_one("#library-media-canvas").refresh(recompose=True)
        await _wait_for_condition(
            pilot,
            lambda: _media_canvas_repainted(screen)
            and screen.focused is not row
            and getattr(screen.focused, "id", None) == _FIRST_ROW["media"],
            message=lambda: (
                f"The repaint left focus on {screen.focused!r}; "
                f"focus writes: {landed!r}"
            ),
        )
        held = [
            widget
            for widget in landed
            if widget is not None
            and not widget.has_class("library-media-row")
            and not widget.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
        ]
        assert held, f"Textual's reset never landed on a held control: {landed!r}"


# --- TASK-45086: a facet result that lands while the page repaint runs -------


@pytest.mark.asyncio
async def test_a_facet_result_at_the_page_repaints_reset_keeps_the_first_row(
    monkeypatch,
):
    """TASK-45086: the page result's first-row restore survives a facet sync.

    A return visit to Media focuses the retained first row at once. The page
    result then repaints the canvas: the row is removed, Textual's reset parks
    focus on the Library grip, and the page's own follow-up puts the row back
    once the repaint ends. A facet result whose sync ran between that reset
    and the grip's focus event found the entry still armed and queued its
    re-request in place of that follow-up. The grip's event then disarmed the
    entry (a row had landed, so it was no longer Textual's reset to wait out),
    the re-request did nothing, and focus stayed on the grip: the three
    resident-Media cases above failed that way under load. Forced here by
    holding the facet result's sync until the reset has landed.

    TASK-37360 keeps the filter chrome mounted while only the results
    repaint, so the reset now parks on that retained chrome rather than a
    grip; either parking forces the same order.
    """
    app = _build_test_app()
    _seed_conversations(
        app, _two_conversations(), notes=_two_notes(), media=_two_media_items()
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)

        def on_first_row(route: str) -> bool:
            focused = screen.focused
            return (
                getattr(focused, "id", None) == _FIRST_ROW[route]
                and focused in screen.focus_chain
            )

        def put_focus_on_first_row(route: str) -> bool:
            if on_first_row(route) and not screen._library_pending_list_entry_focus:
                return True
            for widget in screen.query(f"#{_FIRST_ROW[route]}"):
                screen.set_focus(widget)
            return False

        for route in ("media", "notes"):
            # Media is resident, and the user is on a Notes row, before the
            # return visit under test.
            screen.query_one(f"#library-row-browse-{route}").press()
            for _ in range(2):  # again after a pause, should a late repaint move it
                await _wait_for_condition(
                    pilot,
                    lambda route=route: put_focus_on_first_row(route),
                    message=lambda route=route: f"setup {route}: {screen.focused!r}",
                )
                await pilot.pause(0.3)

        def _parked_by_reset(landing) -> bool:
            # A pane grip, or the Media chrome a results-only repaint keeps.
            return landing.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS) or (
                landing.id in MEDIA_RETAINED_CHROME_RESET_IDS
            )

        browse = LibraryMediaBrowseController
        sync, search = browse._sync, browse._search
        reset_focus = type(screen)._reset_focus
        release_page = asyncio.Event()
        held_facet_syncs: list = []
        reset_landed: list[None] = []
        at_facet_sync: list[tuple] = []

        def held_sync(self, focus_identity):
            # Only the facet RESULT's sync, told by its caller, and only
            # until the reset has landed.
            if sys._getframe(1).f_code.co_name == "_load_facets" and not reset_landed:
                held_facet_syncs.append(lambda: sync(self, focus_identity))
                return
            sync(self, focus_identity)

        async def held_search(self, scope):
            result = await search(self, scope)
            await release_page.wait()
            return result

        def reset_then_facet_sync(self, widget, avoiding=None):
            reset_focus(self, widget, avoiding)
            landing = self.focused
            if (
                not release_page.is_set()
                or not held_facet_syncs
                or reset_landed
                or landing is None
                or landing is widget
                or not _parked_by_reset(landing)
            ):
                return
            reset_landed.append(None)

            def run_held_facet_sync() -> None:
                canvas = self.query_one("#library-media-canvas")
                at_facet_sync.append(
                    (
                        self._library_pending_list_entry_focus,
                        self.focused,
                        # The canvas, or the results owner it repaints alone.
                        canvas.recompose_in_flight
                        or canvas.results_owner().recompose_in_flight,
                    )
                )
                for held in held_facet_syncs:
                    held()

            # The loop's next pass, as a worker's result arrives: after the
            # reset, before the grip's focus event has bubbled to the screen.
            asyncio.get_running_loop().call_soon(run_held_facet_sync)

        # A long window: the forced state needs the entry still armed, and a
        # loaded host must not close its window first.
        monkeypatch.setattr(
            library_screen_module, "LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS", 30.0
        )
        monkeypatch.setattr(browse, "_sync", held_sync)
        monkeypatch.setattr(browse, "_search", held_search)
        monkeypatch.setattr(type(screen), "_reset_focus", reset_then_facet_sync)
        try:
            screen.query_one("#library-row-browse-media").press()
            await _wait_for_condition(
                pilot,
                lambda: bool(held_facet_syncs)
                and on_first_row("media")
                and screen._library_entry_row_landed
                and screen._library_pending_list_entry_focus
                and _media_canvas_repainted(screen),
                message=lambda: (
                    "The return visit never held its retained first row with the "
                    f"facet result in hand: focus on {screen.focused!r}, "
                    f"armed {screen._library_pending_list_entry_focus}, "
                    f"facet syncs held {len(held_facet_syncs)}"
                ),
            )
        finally:
            release_page.set()  # never leave a held load for teardown
        await _wait_for_condition(
            pilot,
            lambda: bool(at_facet_sync),
            message=lambda: (
                "The page repaint's reset never parked focus: "
                f"focus on {screen.focused!r}"
            ),
        )
        armed, parked_on, repainting = at_facet_sync[0]
        assert armed and repainting and _parked_by_reset(parked_on), (
            "The order was not forced: the facet sync ran with the entry armed "
            f"{armed}, the canvas repainting {repainting}, focus on {parked_on!r}"
        )
        await _wait_for_condition(
            pilot,
            lambda: on_first_row("media")
            and not screen._library_pending_list_entry_focus
            and _media_canvas_repainted(screen),
            message=lambda: (
                f"The first row was never restored: focus on {screen.focused!r}"
            ),
        )
        await pilot.pause(0.5)  # a late restore or repaint would show here
        assert on_first_row("media"), repr(screen.focused)
        # The entry's re-request still ran: only it releases this guard.
        assert not screen._library_notes_restoring_focus


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", ["armed-entry", "own-control"])
async def test_only_a_media_sync_with_its_own_control_replaces_a_queued_follow_up(
    sync,
):
    """TASK-45086: which Media browse sync may replace a queued follow-up.

    The armed list entry's re-request is dead once the entry is disarmed, so
    its sync joins a follow-up another sync queued for the same repaint. A
    sync that names a control of its own still replaces it, as an explicit
    follow-up always has.
    """
    app = _build_test_app()
    _seed_conversations(
        app, _two_conversations(), notes=_two_notes(), media=_two_media_items()
    )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media").press()

        def settled() -> bool:
            return (
                getattr(screen.focused, "id", None) == _FIRST_ROW["media"]
                and not screen._library_pending_list_entry_focus
                and not screen._library_media_browse_controller.loading
                and not screen._library_media_browse_controller.facet_loading
                and _media_canvas_repainted(screen)
            )

        await _wait_for_condition(
            pilot,
            settled,
            message=lambda: f"Media entry never settled: {screen.focused!r}",
        )
        canvas = screen.query_one("#library-media-canvas")
        ran: list[str] = []
        canvas.queue_after_recompose(lambda: ran.append("queued follow-up"))
        if sync == "armed-entry":
            screen._arm_library_list_entry_focus()
            screen._sync_library_media_browse_state(None)
        else:
            screen._sync_library_media_browse_state("#library-media-next")
        canvas.refresh(recompose=True)  # the repaint such a sync asks for
        await _wait_for_condition(
            pilot,
            lambda: _media_canvas_repainted(screen),
            message="The Media canvas never finished repainting.",
        )
        screen._disarm_library_list_entry_focus()
        if sync == "armed-entry":
            assert ran == ["queued follow-up"], ran
            # The entry's re-request ran too: only it releases this guard.
            assert not screen._library_notes_restoring_focus
        else:
            assert ran == [], ran
        await _wait_for_condition(
            pilot,
            settled,
            message=lambda: f"The repaint left focus on {screen.focused!r}",
        )


# --- TASK-34000.32 (L-16): the marker and the Reader agree -------------------


class _HeldDetailService(StaticLibraryMediaScopeService):
    """Hold ONE item's detail read in its worker thread until released.

    Synchronous on purpose: the Reader reads detail with
    ``isolate_in_worker=True``, so this blocks a worker thread, never the
    event loop (``ControlledDetailMediaService``'s shape in
    ``test_library_media_reader_flow.py``). ``returned`` is set when the
    held read's THREAD returns; the result is handled later, when the
    Reader's detail worker resumes on the event loop, so the test waits
    for that worker to finish too -- never on a count of pauses.
    """

    def __init__(self, media_items, *, held_backing_id: int) -> None:
        super().__init__(media_items)
        self.held_backing_id = held_backing_id
        self.entered = threading.Event()
        self.release = threading.Event()
        self.returned = threading.Event()

    def get_media_item(self, *, media_id, **kwargs):
        self.detail_calls.append({"media_id": media_id, **kwargs})
        held = media_id == self.held_backing_id
        try:
            if held:
                self.entered.set()
                if not self.release.wait(timeout=15):
                    raise RuntimeError("the held detail was never released")
            for index, item in enumerate(self.media_items):
                if self._backing_id(item, index) == media_id:
                    return dict(item)
            return None
        finally:
            if held:
                self.returned.set()


def _marker_matches_the_reader(screen) -> bool:
    """AC#3: a row says "loaded" only for the item the Reader is showing.

    False while no Items row is mounted (a canvas mid-swap), so the check
    never passes on an empty list. One query, so the rows and their
    markers are read from the same tree.
    """
    rows = list(screen.query(".library-media-row").results(Button))
    if not rows:
        return False
    loaded = [str(row.media_id) for row in rows if " · loaded" in str(row.label)]
    if screen._media_state.detail is None or not screen.query(VIEWER_TITLE):
        return loaded == []
    return loaded == [screen._media_state.reader_session.loaded_id]


@pytest.mark.asyncio
async def test_a_rail_press_while_the_next_item_loads_leaves_no_false_loaded_marker(
    tmp_path,
):
    """AC#3 (L-16): open item 1, press item 2 (its detail held), rail to
    Notes and back, then let item 2's read finish. No row may say "loaded"
    unless the Reader shows that item.

    RED on d8e6e3b175: the rail reset left ``detail=None`` and the old
    ``loaded_id``, so row 1 read "· loaded" beside the empty Reader.
    """
    app = _build_test_app()
    _seed_conversations(app, [], media=_media_items())
    service = _HeldDetailService(_media_items(), held_backing_id=2)
    app.media_reading_scope_service = service
    profile = _NotesProfile(tmp_path)
    app.chachanotes_db = profile.db
    app.notes_scope_service = profile.scope_service
    app.notes_service = profile.interop
    host = LibraryHarness(app)
    try:
        async with host.run_test(size=SIZE) as pilot:
            screen = await _library(host, pilot)
            await _open_media_item(screen, pilot)
            assert _loaded_rows(screen) == [MEDIA_ROW.lstrip("#")]

            def _running_detail_workers() -> set:
                return {
                    worker
                    for worker in screen.workers
                    if worker.group == "library_media_detail"
                    and not worker.is_finished
                }

            # Item 1's worker may still be finishing its tail; only a worker
            # born by THIS press is item 2's.
            before_press = _running_detail_workers()
            # Row 0 is "Product Demo Video" (backing id 2, newest first).
            screen.query_one("#library-media-row-0", Button).press()
            assert await asyncio.to_thread(service.entered.wait, 15), (
                "item 2's detail read never started"
            )
            assert screen._media_state.reader_session.pending_request is not None
            # The coroutine that awaits the held read and then handles its
            # result on the event loop (``_refresh_library_media_detail``).
            held_workers = _running_detail_workers() - before_press
            assert len(held_workers) == 1, (
                f"expected one Reader detail worker for item 2, got {held_workers!r}"
            )
            (held_worker,) = held_workers

            await _rail(screen, pilot, "notes")
            await _wait_for_selector(screen, pilot, ".library-notes-tree-note-row")
            await _rail(screen, pilot, "media")
            await _wait_for_selector(screen, pilot, "#library-media-row-0")
            service.release.set()
            assert await asyncio.to_thread(service.returned.wait, 15), (
                "the held read never returned"
            )
            # ``returned`` is the thread; the result is handled when the
            # worker resumes on the loop and runs to its end. A worker that
            # was cancelled or raised never handled it.
            await _wait_for_condition(
                pilot,
                lambda: held_worker.is_finished,
                message=lambda: (
                    f"item 2's detail worker never finished: {held_worker.state!r}"
                ),
            )
            assert held_worker.state is WorkerState.SUCCESS, (
                f"item 2's detail worker ended {held_worker.state!r}, so its "
                "result was never handled on the loop"
            )
            browse = screen._library_media_browse_controller
            await _until(
                pilot,
                lambda: screen._media_state.reader_session.pending_request is None
                and not browse.loading,
                "the Media surface to settle after the held read",
            )
            await _wait_for_condition(
                pilot,
                lambda: _marker_matches_the_reader(screen),
                message=lambda: (
                    "the loaded marker does not match the Reader: loaded rows "
                    f"{_loaded_rows(screen)} of "
                    f"{len(screen.query('.library-media-row'))} mounted, "
                    f"view {screen._media_state.view!r}, "
                    "detail "
                    f"{'set' if screen._media_state.detail is not None else 'None'}"
                ),
            )
    finally:
        service.release.set()
        profile.db.close_connection()


def test_the_loaded_marker_needs_the_detail_the_reader_is_built_from():
    """AC#3, the unit half: a session id without a detail marks no row."""
    from types import SimpleNamespace

    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    fake = SimpleNamespace(
        _library_media_detail=None,
        _library_media_reader_session=SimpleNamespace(loaded_id="local:media:1"),
    )
    assert LibraryMediaController._library_media_loaded_marker_id(fake) == ""
    fake._library_media_detail = {"id": 1, "title": "t"}
    assert LibraryMediaController._library_media_loaded_marker_id(fake) == "local:media:1"


def test_the_marker_input_leaves_the_reader_highlight_hold_alone():
    """Pre-flight P4: ``marked_loaded_id`` moves only the marker; the
    TASK-34000.18 highlight hold still follows ``loaded_id``."""
    from Tests.UI.library_media_rows import summary_row
    from tldw_chatbook.Library.library_media_state import (
        MediaBrowseScope,
        build_library_media_browse_state,
        build_media_browse_result,
    )

    result = build_media_browse_result(
        MediaBrowseScope(),
        {
            "items": [
                summary_row(id=1, title="A", media_type="audio", updated_at=None),
                summary_row(id=2, title="B", media_type="video", updated_at=None),
            ],
            "total": 2,
            "limit": 20,
            "offset": 0,
        },
    )
    state = build_library_media_browse_state(
        result,
        type_options=(),
        # P4's open-on-deleted case: the item the Reader failed to open is
        # off this page, so the highlight is the hold's to place. (A
        # selection ON the page wins before the hold is consulted.)
        selected_id="local:media:3",
        loaded_id="local:media:2",
        marked_loaded_id="",
        hold_reader_item=True,
    )
    assert [row.loaded for row in state.rows] == [False, False]
    assert state.selected_id == "local:media:2"
