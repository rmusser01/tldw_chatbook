"""TASK-31745: rename meeting speakers from the LIVE media reader.

The rename legend shipped inside ``LibraryMediaCanvas``' preview sub-pane,
which is ``display: none`` app-wide -- so the feature existed and could not
be reached. These pin it on ``LibraryMediaViewer``, the surface a user
actually reads a media item in.

(wave-7 merge) ``_build_library_media_viewer_display_state`` lives on
``LibraryMediaController``; its ``LibraryScreen`` delegator was one of the 22
the media cleanup PR pruned because nothing outside the controller called it.
These calls reach the method at its one home rather than restoring a delegator
whose only caller would be this file -- which is exactly the shape the prune
census exists to remove.
"""

import dataclasses

import pytest
from textual.widgets import Input, Static

from tldw_chatbook.Library.library_media_viewer_state import (
    build_library_media_viewer_state,
)

def _library_screen(tmp_media_db):
    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

    app = _build_test_app()
    app.media_db = tmp_media_db
    return LibraryScreen(app)


def _viewer_app(tmp_media_db, media_id, *, rows=(("S1", "Speaker 1"),)):
    """A one-widget harness holding the real viewer over a real meeting item.

    The app records every ``SpeakerRenamed`` that bubbles out of the viewer.
    """
    from textual import on

    from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
    from tldw_chatbook.Widgets.Library.library_media_viewer import LibraryMediaViewer

    detail = dict(tmp_media_db.get_media_by_id(media_id))
    state = dataclasses.replace(
        build_library_media_viewer_state(detail),
        can_rename_speakers=True,
        speaker_legend_rows=tuple(rows),
    )

    class _App(ConsolidatedCSSApp):
        def __init__(self):
            # The reader's own rules live in the app tier (the boot bundle
            # plus the lazily-loaded Library split sheet), not in a widget
            # `BUNDLED_CSS` -- so a harness on the screen sheets alone mounts
            # this viewer unstyled and every geometry assertion measures
            # Textual's defaults instead of what ships.
            super().__init__(css_path=[str(path) for path in APP_STYLESHEETS])
            self.renamed_ids: list[int] = []

        def compose(self):
            yield LibraryMediaViewer(
                state,
                media_db=tmp_media_db,
                speaker_rename_media_id=media_id,
                id="library-media-viewer",
            )

        @on(LibraryMediaViewer.SpeakerRenamed)
        def _record(self, event) -> None:
            self.renamed_ids.append(event.media_id)

    return _App()


def test_viewer_state_carries_the_rename_legend_for_a_meeting(
    tmp_media_db, meeting_folder_media_item
):
    """The screen's viewer state, not just the canvas presentation, knows the
    selected item is a renameable meeting and what its speakers are."""
    media_id, _folder = meeting_folder_media_item(names={}, segments=[("S1", "hello")])
    screen = _library_screen(tmp_media_db)
    screen._media_state.selected_media_id = f"local:media:{media_id}"

    state = screen._media_controller._build_library_media_viewer_display_state(
        dict(tmp_media_db.get_media_by_id(media_id))
    )

    assert state.can_rename_speakers is True
    assert state.speaker_legend_rows == (("S1", "Speaker 1"),)


def test_viewer_state_has_no_legend_for_a_plain_document(tmp_media_db):
    media_id, _uuid, _msg = tmp_media_db.add_media_with_keywords(
        title="A plain document", media_type="article", content="not a meeting",
    )
    screen = _library_screen(tmp_media_db)
    screen._media_state.selected_media_id = f"local:media:{media_id}"

    state = screen._media_controller._build_library_media_viewer_display_state(
        dict(tmp_media_db.get_media_by_id(media_id))
    )

    assert state.can_rename_speakers is False
    assert state.speaker_legend_rows == ()


def test_the_empty_viewer_state_never_parses_a_transcript(
    tmp_media_db, meeting_folder_media_item
):
    """Final review M1: the ``detail is None`` memo entry is the EMPTY state,
    whose legend the reader discards anyway -- but it still paid for the
    selection's ``SELECT url``, an ``exists()`` and a whole
    ``transcript.jsonl`` parse on the UI thread."""
    media_id, _folder = meeting_folder_media_item(names={}, segments=[("S1", "hi")])

    class _SpyDB:
        def __init__(self, real):
            self._real = real
            self.reads = 0

        def execute_query(self, *args, **kwargs):
            self.reads += 1
            return self._real.execute_query(*args, **kwargs)

        def get_media_by_id(self, *args, **kwargs):
            self.reads += 1
            return self._real.get_media_by_id(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._real, name)

    spy = _SpyDB(tmp_media_db)
    screen = _library_screen(spy)
    screen._media_state.selected_media_id = f"local:media:{media_id}"

    state = screen._media_controller._build_library_media_viewer_display_state(None)

    assert state.can_rename_speakers is False
    assert state.speaker_legend_rows == ()
    assert spy.reads == 0


@pytest.mark.asyncio
async def test_reader_renders_one_legend_row_per_speaker(
    tmp_media_db, meeting_folder_media_item
):
    media_id, _folder = meeting_folder_media_item(names={}, segments=[("S1", "hello")])

    app = _viewer_app(tmp_media_db, media_id)
    async with app.run_test(size=(80, 40)) as pilot:
        await pilot.pause()
        label = app.query_one("#library-media-speaker-label-S1", Static)
        assert str(label.renderable) == "Speaker 1"
        assert app.query_one("#library-media-speaker-input-S1", Input) is not None


@pytest.mark.asyncio
async def test_legend_container_is_height_auto_not_a_half_pane_vertical(
    tmp_media_db, meeting_folder_media_item
):
    """A bare ``Vertical`` here is ``height: 1fr`` with no rule to say
    otherwise, so as a sibling of the ``1fr`` content body the legend would
    claim HALF the reading pane (the task-31222/31276 trap)."""
    from textual.containers import VerticalGroup

    media_id, _folder = meeting_folder_media_item(names={}, segments=[("S1", "hi")])

    app = _viewer_app(tmp_media_db, media_id)
    async with app.run_test(size=(80, 40)) as pilot:
        await pilot.pause()
        legend = app.query_one("#library-media-speaker-legend")
        assert isinstance(legend, VerticalGroup)
        assert legend.styles.height.is_auto
        body = app.query_one("#library-media-viewer-content")
        assert legend.size.height < body.size.height


@pytest.mark.asyncio
async def test_a_full_legend_is_bounded_and_leaves_the_transcript_readable(
    tmp_media_db, meeting_folder_media_item
):
    """Final review I3: ``height: auto`` alone is unbounded. At the shipped
    ``max_speakers = 8`` the legend is 8 labels plus 8 Inputs, and Textual's
    default Input is 3 rows plus a border -- ~35 rows of legend, which left
    the transcript body about 3 rows tall in a 40-row terminal."""
    media_id, _folder = meeting_folder_media_item(names={}, segments=[("S1", "hi")])
    rows = tuple((f"S{n}", f"Speaker {n}") for n in range(1, 9))

    app = _viewer_app(tmp_media_db, media_id, rows=rows)
    async with app.run_test(size=(80, 40)) as pilot:
        await pilot.pause()
        legend = app.query_one("#library-media-speaker-legend")
        body = app.query_one("#library-media-viewer-content")

        assert len(app.query(".library-media-speaker-input")) == 8
        assert legend.size.height <= 12, "the legend must stay bounded"
        # ... and the transcript keeps a readable pane rather than the ~3
        # rows an unbounded legend left it in this same 40-row terminal.
        assert body.size.height >= 15, "the transcript must stay readable"
        assert body.size.height > legend.size.height


@pytest.mark.asyncio
async def test_reader_rename_rewrites_the_item_and_refreshes_the_shown_content(
    tmp_media_db, meeting_folder_media_item
):
    media_id, _folder = meeting_folder_media_item(names={}, segments=[("S1", "hello")])

    app = _viewer_app(tmp_media_db, media_id)
    async with app.run_test(size=(80, 40)) as pilot:
        await pilot.pause()
        input_widget = app.query_one("#library-media-speaker-input-S1", Input)
        input_widget.post_message(Input.Submitted(input_widget, "Alice"))
        await pilot.pause()
        # The write runs on a thread worker; wait for it rather than racing it.
        await app.workers.wait_for_complete()
        await pilot.pause()

        viewer = app.query_one("#library-media-viewer")
        assert "Alice:" in viewer.viewer.content
        label = app.query_one("#library-media-speaker-label-S1", Static)
        assert str(label.renderable) == "Alice"
        # The screen needs to know WHICH item to re-read, not just that
        # something was renamed.
        assert app.renamed_ids == [media_id]

    assert "Alice:" in tmp_media_db.get_media_by_id(media_id)["content"]


@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
def test_a_later_viewer_sync_keeps_the_new_name(
    tmp_media_db, meeting_folder_media_item
):
    """The regression the ``SpeakerRenamed`` seam exists for.

    The screen memoizes viewer state by detail IDENTITY, so after a rename
    the next sync rebuilds from the PRE-rename detail and repaints the old
    speaker name over the new one. Negative control first: without the
    handler the stale text is exactly what comes back.
    """
    from tldw_chatbook.Library.meeting_speaker_rename import rename_meeting_speaker
    from tldw_chatbook.Widgets.Library.library_media_viewer import LibraryMediaViewer

    media_id, _folder = meeting_folder_media_item(names={}, segments=[("S1", "hello")])
    screen = _library_screen(tmp_media_db)
    screen._media_state.selected_media_id = f"local:media:{media_id}"
    screen._media_state.detail = dict(tmp_media_db.get_media_by_id(media_id))
    assert "Speaker 1:" in screen._media_controller._build_library_media_viewer_display_state(
        screen._media_state.detail
    ).content

    rename_meeting_speaker(tmp_media_db, media_id, "S1", "Alice")

    # Negative control: the memo still holds the pre-rename render.
    assert "Speaker 1:" in screen._media_controller._build_library_media_viewer_display_state(
        screen._media_state.detail
    ).content

    screen._media_controller._handle_library_media_speaker_renamed(
        LibraryMediaViewer.SpeakerRenamed(media_id)
    )

    refreshed = screen._media_controller._build_library_media_viewer_display_state(
        screen._media_state.detail
    )
    assert "Alice:" in refreshed.content
    assert refreshed.speaker_legend_rows == (("S1", "Alice"),)


@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
def test_a_rename_for_another_item_leaves_the_loaded_detail_alone(
    tmp_media_db, meeting_folder_media_item
):
    """The message names an id; a stale one (selection moved on) is ignored."""
    from tldw_chatbook.Widgets.Library.library_media_viewer import LibraryMediaViewer

    media_id, _folder = meeting_folder_media_item(names={}, segments=[("S1", "hello")])
    screen = _library_screen(tmp_media_db)
    screen._media_state.selected_media_id = f"local:media:{media_id}"
    detail = dict(tmp_media_db.get_media_by_id(media_id))
    screen._media_state.detail = detail

    screen._media_controller._handle_library_media_speaker_renamed(
        LibraryMediaViewer.SpeakerRenamed(media_id + 999)
    )

    assert screen._media_state.detail is detail


@pytest.mark.asyncio
async def test_reader_rename_refusal_explains_and_touches_nothing(
    tmp_media_db, meeting_folder_media_item
):
    """Ingest-produced content is never overwritten (fix C2); the reader says
    so in static copy instead of silently doing nothing."""
    media_id, _folder = meeting_folder_media_item(
        names={},
        segments=[("S1", "hello")],
        content="A much better offline transcription from the ingest pipeline.",
    )
    before = tmp_media_db.get_media_by_id(media_id)["content"]

    app = _viewer_app(tmp_media_db, media_id)
    notices: list[str] = []
    app.notify = lambda message, **kwargs: notices.append(str(message))
    async with app.run_test(size=(80, 40)) as pilot:
        await pilot.pause()
        input_widget = app.query_one("#library-media-speaker-input-S1", Input)
        input_widget.post_message(Input.Submitted(input_widget, "Alice"))
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()

        viewer = app.query_one("#library-media-viewer")
        assert viewer.viewer.content == before

    assert tmp_media_db.get_media_by_id(media_id)["content"] == before
    assert notices, "a refused rename must say why"
    # Static copy only -- never the item's own transcript/name/path text.
    assert (
        "This transcript came from ingest; rename the live transcript in Meetings."
        in notices[0]
    )
