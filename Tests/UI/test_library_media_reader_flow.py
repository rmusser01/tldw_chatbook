"""Continuous Library Media traversal and authoritative filtering contracts."""

from __future__ import annotations

import asyncio
import threading
from types import MethodType, SimpleNamespace

import pytest
from textual.widgets import Button, Input, Static

from Tests.UI.library_media_rows import summary_row
from Tests.UI.test_library_media_side_by_side import (
    WIDE_SIZE,
    _build_media_test_app,
    _many_media_items,
    _open_media_list,
)
from Tests.UI.test_library_shell import (
    LibraryGlobalKeyProductionCSSHarness,
    LibraryProductionCSSHarness,
    _open_media_find,
    _painted_cells,
    _painted_text,
    _submit_content_search_query,
    _row_is_painted_focused,
    _top_border_row,
    StaticLibraryMediaScopeService,
    _seed_conversations,
    _two_conversations,
    _wait_for_condition,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_media_state import (
    MediaBrowseScope,
    build_library_media_browse_state,
    build_media_browse_result,
)
from tldw_chatbook.Library.library_media_reader_state import (
    LibraryMediaReaderSessionState,
    begin_selection,
    set_mode,
    settle_success,
)
from tldw_chatbook.UI.Library_Modules.library_media_controller import (
    LibraryMediaController,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen, _sync_library_canvas
from tldw_chatbook.Widgets.Library.library_media_viewer import RENDERED_VIEW_NOTE


class ControlledDetailMediaService(StaticLibraryMediaScopeService):
    """Gate each detail response independently without time-based sleeps."""

    def __init__(self, media_items):
        super().__init__(media_items)
        self.detail_entered: dict[int, threading.Event] = {}
        self.detail_release: dict[int, threading.Event] = {}
        self.detail_outcomes: dict[int, object] = {}
        self.progress_calls: list[dict[str, object]] = []
        self.progress_outcomes: dict[int, object] = {}

    def get_media_item(self, *, media_id, **kwargs):
        self.detail_calls.append({"media_id": media_id, **kwargs})
        entered = self.detail_entered.setdefault(media_id, threading.Event())
        release = self.detail_release.setdefault(media_id, threading.Event())
        entered.set()
        if not release.wait(timeout=5):
            raise RuntimeError(f"Timed out waiting to release detail {media_id}.")
        outcome = self.detail_outcomes.get(media_id)
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome is not None:
            return outcome
        for index, item in enumerate(self.media_items):
            if self._backing_id(item, index) == media_id:
                return dict(item)
        return None

    def release(self, media_id: int, outcome: object | None = None) -> None:
        if outcome is not None:
            self.detail_outcomes[media_id] = outcome
        self.detail_release.setdefault(media_id, threading.Event()).set()

    def get_reading_progress(self, *, media_id, **kwargs):
        self.progress_calls.append({"media_id": media_id, **kwargs})
        return self.progress_outcomes.get(media_id)


def _flow_app(count: int = 65):
    app = _build_media_test_app()
    items = _many_media_items(count)
    _seed_conversations(app, _two_conversations(), media=items)
    service = ControlledDetailMediaService(items)
    app.media_reading_scope_service = service
    return app, service


def _row_identity(row: Button) -> tuple[str, int, str]:
    canonical_id = str(row.media_id)
    backing_id = int(canonical_id.rsplit(":", 1)[-1])
    title = str(row._library_media_title)
    return canonical_id, backing_id, title


@pytest.mark.asyncio
async def test_media_global_f6_reaches_content_scroller() -> None:
    """task-28003: F6 into the Reader lands on the scrollable content.

    Before this, the Reader pane's only F6 target was the Find button, so
    the content ScrollView (VirtualizedRawContent, can_focus) was reachable
    by mouse click alone -- keyboard scroll was dead on a fresh open
    (live-verified 2026-09-02). The content scroller is now the first F6
    candidate; Find stays reachable via "/".
    """
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items(3))
    host = LibraryGlobalKeyProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        screen.query_one("#library-media-row-0", Button).press()
        await _wait_for_selector(screen, pilot, "#library-media-reader-find")
        content = await _wait_for_selector(
            screen, pilot, "#library-media-viewer-content-text"
        )
        assert content.can_focus  # scroll keys have somewhere to land
        rail = screen.query_one("#library-search-input", Input)
        items = screen.query_one("#library-media-filter", Input)
        rail.focus()
        await pilot.pause()

        for expected in (items, content, rail):
            await pilot.press("f6")
            await pilot.pause()
            assert screen.focused is expected


async def _wait_for_detail_call(
    service: ControlledDetailMediaService, backing_id: int
) -> None:
    """Wait until the controlled service has ENTERED the gated detail read.

    The deadline is wall-clock contention survival, not a product bound: the
    read is dispatched by the 0.12 s selection settle timer onto the app's
    event loop, and a fixed 2 s budget lost that race to CPU contention about
    once per few dozen isolated runs (TASK-32171 -- the traversal probe's
    "genuine nondeterminism": identical rates on branch and base, because the
    varying input is scheduling latency, not the tree). 15 s matches the
    `_wait_for_condition` convention these suites already use for the same
    reason; it only elongates the FAILURE path when the dispatch is truly
    gone.
    """
    try:
        started = await asyncio.to_thread(
            service.detail_entered.setdefault(backing_id, threading.Event()).wait,
            15,
        )
        if not started:
            raise TimeoutError
    except TimeoutError:
        pytest.fail(f"Detail call for backing id {backing_id} did not start.")


@pytest.mark.asyncio
async def test_arrow_traversal_updates_selection_immediately_but_loads_only_settled_row():
    app, service = _flow_app()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        first = screen.query_one("#library-media-row-0", Button)
        first_id, first_backing_id, _ = _row_identity(first)
        first.press()
        await _wait_for_detail_call(service, first_backing_id)
        service.release(first_backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == first_id,
            message="Initial settled row did not load.",
        )
        service.detail_calls.clear()
        row_1 = _row_identity(screen.query_one("#library-media-row-1", Button))
        row_2 = _row_identity(screen.query_one("#library-media-row-2", Button))
        screen._media_controller._select_library_media_reader_row(
            row_1[0], row_1[2], immediate=False
        )
        screen._media_controller._select_library_media_reader_row(
            row_2[0], row_2[2], immediate=False
        )

        selected, expected_backing_id, _ = row_2
        assert screen._media_state.selected_media_id == selected
        await _wait_for_condition(
            pilot,
            lambda: bool(service.detail_calls),
            message="Settled traversal never dispatched detail.",
        )
        assert [call["media_id"] for call in service.detail_calls] == [
            expected_backing_id
        ]
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.asyncio
async def test_enter_bypasses_selection_settle_window():
    app, service = _flow_app()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        row = screen.query_one("#library-media-row-1", Button)
        _, expected_backing_id, _ = _row_identity(row)
        row.focus()
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: bool(service.detail_calls),
            message="Enter did not dispatch detail immediately.",
        )
        assert service.detail_calls[0]["media_id"] == expected_backing_id
        service.release(expected_backing_id)


@pytest.mark.asyncio
async def test_escape_from_reader_focuses_loaded_row_and_down_advances():
    """task-28004: Escape from the Reader lands on the loaded ROW, not the filter.

    Live repro (2026-09-02): Escape focused the "Filter media" Input, so
    the natural next keystrokes were swallowed -- typed characters landed
    in the filter and Down was inert until a Tab. Landing on the loaded
    row keeps Escape-then-Down as the sequential-review gesture (Down
    moves the selection and auto-loads the adjacent item).
    """
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        # Load ROW 0 fully first (the reliable open-and-settle pattern the
        # sibling traversal test uses): a fully-loaded item is what the
        # Escape-then-Down selection path needs -- a still-pending selection
        # is disarmed, not re-selected, when focus moves. TASK-41127: through
        # `_load_row_0`, which also waits for the re-mounted Reader chrome
        # the next line focuses.
        row_0_id = await _load_row_0(screen, service, pilot)
        assert screen._media_state.selected_media_id == row_0_id

        # Put focus INSIDE the Reader pane, then Escape outward to Items.
        screen.query_one("#library-media-reader-find", Button).focus()
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()

        focused = screen.focused
        assert focused is not None
        assert focused.has_class("library-media-row")
        assert str(getattr(focused, "media_id", "")) == row_0_id

        # The core fix: because focus is on the ROW (not the filter Input),
        # Down moves to the sibling row instead of being swallowed. Focus
        # movement is synchronous and deterministic; the downstream
        # auto-load-on-arrow is covered by
        # test_arrow_traversal_updates_selection_immediately_but_loads_only_settled_row.
        next_row = screen.query_one("#library-media-row-1", Button)
        next_row_id, next_backing_id, _ = _row_identity(next_row)
        try:
            await pilot.press("down")
            await pilot.pause()
            assert str(screen.focused.media_id) == next_row_id
        finally:
            # The detail worker can enter after the focus assertion returns.
            service.release(next_backing_id)


async def _load_row_0(screen, service, pilot):
    """Open and fully settle row 0 in the Reader; return its canonical id."""
    row_0 = screen.query_one("#library-media-row-0", Button)
    row_0_id, backing_id_0, _ = _row_identity(row_0)
    row_0.press()
    await _wait_for_detail_call(service, backing_id_0)
    service.release(backing_id_0)
    await _wait_for_condition(
        pilot,
        lambda: screen._media_state.reader_session.loaded_id == row_0_id,
        message="Row 0 never settled in the Reader.",
    )
    # TASK-41127: the loaded detail re-mounts the Reader chrome after the
    # session publishes ``loaded_id``; callers press Find/More next, so return
    # once that chrome is on the glass (under load the gap is many frames).
    await _wait_for_selector(screen, pilot, "#library-media-reader-find")
    return row_0_id


@pytest.mark.asyncio
async def test_s_key_enters_select_mode_and_space_toggles_a_row():
    """task-28012: keyboard-only bulk selection on the media list."""
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        assert screen._media_state.select_mode is False
        assert ("s", "select") in screen._library_footer_shortcuts_for_current_state()

        # "s" from a focused row enters select mode.
        screen.query_one("#library-media-row-0", Button).focus()
        await pilot.pause()
        await pilot.press("s")
        await pilot.pause()
        assert screen._media_state.select_mode is True
        footer = screen._library_footer_shortcuts_for_current_state()
        assert ("space", "toggle selection") in footer
        assert ("s", "done selecting") in footer

        # Space toggles the focused row's selection.
        row = screen.query_one("#library-media-row-0", Button)
        row_id = str(row.media_id)
        row.focus()
        await pilot.pause()
        await pilot.press("space")
        await pilot.pause()
        assert screen._media_state.row_selection.is_selected(row_id)


@pytest.mark.asyncio
async def test_bracket_keys_walk_to_next_and_previous_item_in_the_reader():
    """task-28005: ] opens the next browse item, [ the previous, from the Reader."""
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        row_0_id = await _load_row_0(screen, service, pilot)
        row_1_id = str(screen.query_one("#library-media-row-1", Button).media_id)
        assert screen._media_state.selected_media_id == row_0_id

        # ] walks DOWN the browse order (newest-first rows) to the next item.
        await pilot.press("]")
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.selected_media_id == row_1_id,
            message="] did not select the next item.",
        )
        # [ walks back to the previous item.
        await pilot.press("[")
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.selected_media_id == row_0_id,
            message="[ did not select the previous item.",
        )
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.asyncio
async def test_prev_item_binding_disabled_at_the_first_item():
    """task-28005: [ is gated off (no-op) at the first item; ] stays active."""
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _load_row_0(screen, service, pilot)
        # Row 0 is the first (top) item: no previous exists.
        assert screen.check_action("library_media_prev_item", ()) is False
        assert screen.check_action("library_media_next_item", ()) is True
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.asyncio
async def test_reader_defaults_to_read_and_keeps_mode_across_local_items():
    """Reader mode is session state, not a per-detail display default."""
    app, service = _flow_app()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        first = screen.query_one("#library-media-row-0", Button)
        first_id, first_backing_id, _ = _row_identity(first)
        assert screen._media_state.reader_session.mode == "read"

        first.press()
        await _wait_for_detail_call(service, first_backing_id)
        service.release(first_backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == first_id,
            message="First local item never loaded.",
        )
        screen._media_state.reader_session = set_mode(
            screen._media_state.reader_session, "analysis"
        )
        screen._media_controller._sync_library_media_viewer_or_recompose()
        await _wait_for_condition(
            pilot,
            lambda: bool(screen.query("#library-media-reader-mode-analysis")),
            message="Analysis mode did not compose.",
        )

        second = screen.query_one("#library-media-row-1", Button)
        second_id, second_backing_id, _ = _row_identity(second)
        second.press()
        await _wait_for_detail_call(service, second_backing_id)
        service.release(second_backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == second_id,
            message="Second local item never loaded.",
        )
        assert screen._media_state.reader_session.mode == "analysis"
        assert screen.query("#library-media-reader-mode-analysis")
        assert not screen.query("#library-media-reader-mode-read")


@pytest.mark.asyncio
async def test_edit_metadata_from_read_routes_to_info_form_actions():
    """More's local metadata action must reveal its editable Info surface."""
    app, service = _flow_app()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        row = screen.query_one("#library-media-row-0", Button)
        canonical_id, backing_id, _ = _row_identity(row)
        row.press()
        await _wait_for_detail_call(service, backing_id)
        service.release(backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == canonical_id,
            message="Local detail never loaded for metadata editing.",
        )
        assert screen._media_state.reader_session.mode == "read"

        # TASK-41127: the loaded detail re-mounts the Reader chrome; press the
        # live More, not whatever the state flag beat to the glass.
        (
            await _wait_for_selector(screen, pilot, "#library-media-reader-more")
        ).press()
        edit = await _wait_for_selector(screen, pilot, "#library-media-edit")
        edit.press()
        await _wait_for_selector(screen, pilot, "#library-media-edit-form")

        assert screen._media_state.reader_session.mode == "info"
        for selector in (
            "#library-media-edit-title",
            "#library-media-edit-author",
            "#library-media-edit-url",
            "#library-media-edit-keywords",
            "#library-media-edit-save",
            "#library-media-edit-cancel",
        ):
            assert screen.query(selector)


@pytest.mark.parametrize("size", [(235, 52), (100, 30)], ids=["wide", "narrow"])
@pytest.mark.asyncio
async def test_more_strip_move_to_trash_is_danger_marked_and_separated(size):
    """task-31980 (critique #6 P2): the destructive More action must not end a
    row of neutral actions unmarked and flush against them. It takes the
    quiet-danger ink the Library's other destructive actions carry (colour
    differs from the neutral Edit) and a left margin that holds it off its
    neighbour, at both regimes."""
    app, service = _flow_app()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = await _open_media_list(host, pilot)
        await _load_row_0(screen, service, pilot)
        screen.query_one("#library-media-reader-more", Button).press()
        delete = await _wait_for_selector(screen, pilot, "#library-media-delete")
        edit = screen.query_one("#library-media-edit", Button)

        # AC#3/#4: the destructive ink is not the neutral action's ink.
        assert delete.styles.color is not None
        assert delete.styles.color != edit.styles.color, (
            delete.styles.color,
            edit.styles.color,
        )
        # AC#3: a real gap holds it off the neutral actions (mirrors the
        # RAG-profile delete-button separation precedent).
        assert delete.styles.margin.left >= 2, delete.styles.margin


@pytest.mark.asyncio
async def test_external_detail_without_original_exposes_no_empty_more_menu():
    """A server-only detail exposes only actions that it can actually perform."""
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await screen._media_controller._open_library_external_media_detail("7")
        await _wait_for_condition(
            pilot,
            lambda: bool(screen.query("#library-media-reader-identity")),
            message=lambda: (
                "External server detail never mounted: "
                f"view={screen._media_state.view!r}, "
                f"row={screen._library_selected_row_id!r}, "
                f"session={screen._media_state.reader_session!r}, "
                f"detail={screen._media_state.detail!r}, "
                f"viewer={bool(screen.query('#library-media-viewer'))!r}."
            ),
        )

        assert screen.query_one(
            "#library-media-reader-identity", Static
        ).renderable == ("Server item · not in local Media list")
        assert screen.app_instance.media_reading_scope_service.detail_calls[-1] == {
            "media_id": 7,
            "mode": "server",
            "include_content": True,
            "include_versions": True,
        }
        assert not any(
            row.loading or row.loaded
            for row in screen._build_library_media_state().rows
        )
        assert screen.query("#library-media-reader-find")
        assert screen.query("#library-media-use-in-chat")
        assert not screen.query("#library-media-reader-more")
        assert not screen.query("#library-media-read-later")
        assert not screen.query("#library-media-reader-mode-toolbar")
        assert not screen.query("#library-media-highlight-add")
        assert not screen.query("#library-media-edit")
        assert not screen.query("#library-media-delete")

        # task-31272: "‹ Back" is not composed in the three-pane shell,
        # so drive the exit seam the button and Escape both share.
        screen._media_controller._exit_library_media_viewer()
        await _wait_for_condition(
            pilot,
            lambda: not screen._media_state.reader_session.external_detail,
            message="Back did not clear the external-detail session.",
        )


@pytest.mark.asyncio
async def test_stale_more_disclosure_paints_nothing_on_a_sourceless_detail():
    """task-31633 AC#3: `more_open` survives the hop onto a server-only
    detail, where every action inside the disclosure is gated off. Without a
    guard the Reader composes an empty actions row under a "More" button that
    is no longer there.
    """
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        screen.query_one("#library-media-row-0", Button).press()
        await _wait_for_selector(screen, pilot, "#library-media-reader-more")
        screen.query_one("#library-media-reader-more", Button).press()
        await _wait_for_selector(screen, pilot, "#library-media-reader-more-actions")

        await screen._media_controller._open_library_external_media_detail("7")
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.external_detail,
            message="External server detail never entered.",
        )
        await _wait_for_selector(screen, pilot, "#library-media-reader-identity")

        # The stale flag is the point: the guard is on what it composes.
        assert screen._media_state.reader_session.more_open is True
        assert not screen.query("#library-media-reader-more")
        assert not screen.query("#library-media-reader-more-actions")


@pytest.mark.asyncio
@pytest.mark.parametrize("late_outcome", [None, RuntimeError("late failure")])
async def test_late_external_a_cannot_replace_b_or_show_error(late_outcome):
    """A stale server detail cannot repaint a newer external Reader session."""
    app, service = _flow_app()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        opening_a = asyncio.create_task(
            screen._media_controller._open_library_external_media_detail("7")
        )
        await _wait_for_detail_call(service, 7)
        opening_b = asyncio.create_task(
            screen._media_controller._open_library_external_media_detail("8")
        )
        await _wait_for_detail_call(service, 8)
        service.release(8)
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._media_state.detail is not None
                and screen._media_state.reader_session.loaded_id == "server:media:8"
            ),
            message="External B did not load.",
        )

        service.release(7, late_outcome)
        await asyncio.gather(opening_a, opening_b)
        await pilot.pause()

        assert screen._media_state.reader_session.loaded_id == "server:media:8"
        assert screen._media_state.reader_session.error is None
        assert screen._media_state.detail["id"] == "media-8"


@pytest.mark.asyncio
async def test_info_describes_the_same_stored_text_representation_sent_to_console():
    """Info and Console share the authoritative handoff decision."""
    app, service = _flow_app()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        row = screen.query_one("#library-media-row-0", Button)
        _, backing_id, _ = _row_identity(row)
        source = next(
            item for item in service.media_items if item["id"] == f"media-{backing_id}"
        )
        source["type"] = "markdown"
        source["content"] = "# Stored Markdown\n\n**Exact source text**"
        row.press()
        await _wait_for_detail_call(service, backing_id)
        service.release(backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_backing_id == backing_id,
            message="Local detail never loaded for the Console handoff check.",
        )

        # TASK-41505 (as TASK-41127 did for the sibling below): the loaded
        # detail re-mounts the Reader chrome after ``loaded_backing_id`` is
        # published, so the tab may not be mounted yet; press the live one.
        (
            await _wait_for_selector(screen, pilot, "#library-media-reader-select-info")
        ).press()
        provenance = await _wait_for_selector(
            screen, pilot, "#library-media-reader-provenance"
        )
        payload = screen._media_controller._selected_media_handoff_payload()

        assert payload is not None
        assert "Complete stored text excerpt" in str(provenance.renderable)
        assert (
            "Content excerpt:\n# Stored Markdown\n\n**Exact source text**"
            in payload.body
        )
        assert payload.body_truncated is False


@pytest.mark.asyncio
async def test_info_calls_empty_content_metadata_only_like_console():
    """Info must not call the Console's explicit no-content payload complete text."""
    app, service = _flow_app()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        row = screen.query_one("#library-media-row-0", Button)
        _, backing_id, _ = _row_identity(row)
        source = next(
            item for item in service.media_items if item["id"] == f"media-{backing_id}"
        )
        source["content"] = ""
        row.press()
        await _wait_for_detail_call(service, backing_id)
        service.release(backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_backing_id == backing_id,
            message="Empty-content detail did not load.",
        )

        # TASK-41127: the loaded detail re-mounts the Reader chrome; press the
        # live tab, not whatever the state flag beat to the glass.
        (
            await _wait_for_selector(screen, pilot, "#library-media-reader-select-info")
        ).press()
        provenance = await _wait_for_selector(
            screen, pilot, "#library-media-reader-provenance"
        )
        payload = screen._media_controller._selected_media_handoff_payload()

        assert payload is not None
        assert "No stored content." in payload.body
        assert "Metadata only (no stored text)" in str(provenance.renderable)


@pytest.mark.asyncio
async def test_pending_banner_names_selected_b_and_loaded_a():
    app, service = _flow_app()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        row_a = screen.query_one("#library-media-row-0", Button)
        canonical_a, backing_a, title_a = _row_identity(row_a)
        row_a.press()
        await _wait_for_detail_call(service, backing_a)
        service.release(backing_a)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == canonical_a,
            message="First detail did not load.",
        )
        row_b = screen.query_one("#library-media-row-1", Button)
        _, backing_b, title_b = _row_identity(row_b)
        row_b.press()
        await _wait_for_detail_call(service, backing_b)
        # task-22207: the banner is now a persistent display-gated widget,
        # so presence alone is vacuous -- wait for it to be PAINTED.
        await _wait_for_condition(
            pilot,
            lambda: (
                bool(screen.query("#library-media-viewer-loading"))
                and screen.query_one("#library-media-viewer-loading", Static).display
            ),
            message="Reader never painted its pending banner.",
        )

        banner = screen.query_one("#library-media-viewer-loading", Static)
        copy = str(banner.renderable)
        assert title_b in copy
        assert title_a in copy
        service.release(backing_b)


@pytest.mark.asyncio
@pytest.mark.parametrize("late_outcome", [None, RuntimeError("late failure")])
async def test_late_completion_for_a_cannot_replace_loaded_b_or_show_error(
    late_outcome,
):
    app, service = _flow_app()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        row_a = screen.query_one("#library-media-row-0", Button)
        row_b = screen.query_one("#library-media-row-1", Button)
        _, backing_a, _ = _row_identity(row_a)
        canonical_b, backing_b, title_b = _row_identity(row_b)
        row_a.press()
        await _wait_for_detail_call(service, backing_a)
        screen._media_controller._select_library_media_reader_row(
            canonical_b, title_b, immediate=True
        )
        await _wait_for_detail_call(service, backing_b)
        service.release(backing_b)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == canonical_b,
            message="B detail did not load.",
        )

        service.release(backing_a, late_outcome)
        await pilot.pause()
        assert screen._media_state.reader_session.loaded_id == canonical_b
        assert screen._media_state.reader_session.error is None
        assert screen._media_state.detail["id"] == f"media-{backing_b}"


@pytest.mark.asyncio
async def test_detail_failure_keeps_items_usable_and_reader_retryable():
    app, service = _flow_app()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        row = screen.query_one("#library-media-row-0", Button)
        _, backing_id, _ = _row_identity(row)
        row.press()
        await _wait_for_detail_call(service, backing_id)
        service.release(backing_id, RuntimeError("private"))
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.error is not None,
            message="Detail failure did not settle as retryable.",
        )

        assert screen.query_one("#library-media-row-1", Button).disabled is False
        assert screen._media_state.view == "viewer"
        assert screen._media_state.reader_session.pending_request is not None
        # The session settles first; the Reader that paints Retry is
        # projected after it, behind two deferred hops (``call_next`` into
        # ``_recompose_library_media_detail_if_unrendered``, then into
        # ``_apply_library_media_active_surface``) and the viewer's own
        # recompose. Querying at the state flip lost that race about one
        # run in sixteen under load (TASK-34000.32), so wait for the button.
        retry = await _wait_for_selector(screen, pilot, "#library-media-reader-retry")
        service.detail_outcomes.pop(backing_id)
        retry.press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_backing_id == backing_id,
            message="Reader-local Retry did not reload the failed item.",
        )
        assert screen._media_state.reader_session.error is None


def test_rows_expose_textual_loading_and_loaded_state():
    scope = MediaBrowseScope()
    result = build_media_browse_result(
        scope,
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
        selected_id="local:media:2",
        loading_id="local:media:2",
        loaded_id="local:media:1",
    )

    assert state.rows[0].loaded is True
    assert state.rows[1].loading is True


@pytest.mark.asyncio
async def test_filter_uses_authoritative_search_and_restores_page_three_anchor():
    app, service = _flow_app()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _wait_for_condition(
            pilot,
            lambda: bool(screen.query("#library-media-next")),
            message="Page 1 pager did not settle.",
        )
        # TASK-41127 review r15lt-rev1: each page re-mounts the pager and the
        # rows, so every press takes the live node (`_wait_for_selector`
        # re-queries after a settle pause); a detached one posts nothing.
        (await _wait_for_selector(screen, pilot, "#library-media-next")).press()
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._library_media_browse_controller.applied_scope.page == 2
                and bool(screen.query("#library-media-next"))
            ),
            message="Page 2 did not apply and settle its pager.",
        )
        (await _wait_for_selector(screen, pilot, "#library-media-next")).press()
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._library_media_browse_controller.applied_scope.page == 3
                and bool(screen.query("#library-media-row-10"))
            ),
            message="Page 3 did not apply and settle its rows.",
        )
        anchor = await _wait_for_selector(screen, pilot, "#library-media-row-10")
        anchor_id, anchor_backing_id, _ = _row_identity(anchor)
        anchor.press()
        await _wait_for_detail_call(service, anchor_backing_id)
        service.release(anchor_backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == anchor_id,
            message="Page-3 anchor did not load.",
        )

        media_filter = screen.query_one("#library-media-filter", Input)
        media_filter.value = "Media item 03"
        await _wait_for_condition(
            pilot,
            lambda: any(
                call.get("query") == "Media item 03" for call in service.search_calls
            ),
            message="Filter did not call authoritative search.",
        )
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._library_media_browse_controller.applied_scope.query
                == "Media item 03"
            ),
            message="Filter result did not apply.",
        )
        filtered_id = str(
            screen._library_media_browse_controller.retained_items[0]["id"]
        )
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._media_state.reader_session.selected_id == filtered_id
                and screen._media_state.reader_session.pending_request is not None
            ),
            message="The first authoritative filter result was not selected in Reader.",
        )
        # TASK-41127: the filter result recomposes the Items pane, so the clear
        # button is pressed once it is mounted again, not on the state flag alone.
        (
            await _wait_for_selector(screen, pilot, "#library-media-filter-clear")
        ).press()
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._library_media_browse_controller.applied_scope
                == MediaBrowseScope(page=3)
            ),
            message="Unfiltered page 3 was not restored.",
        )

        assert screen._media_state.selected_media_id == anchor_id
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == anchor_id,
            message="Clearing the filter did not restore the Reader anchor.",
        )
        assert (
            len({row.media_id for row in screen._build_library_media_state().rows})
            == 20
        )
        assert [
            call["offset"] for call in service.search_calls if not call.get("query")
        ][-1] == 40
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.asyncio
async def test_zero_result_filter_clears_the_reader_it_was_painting():
    """task-32043 Pin A: a 0-result filter stops the Reader painting the open item.

    Before this, a filter that matched nothing emptied ``selected_media_id``
    but never touched the Reader session, so the Reader kept painting the
    previously loaded document beside an empty Items list.
    """
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        row_0_id = await _load_row_0(screen, service, pilot)
        assert screen._media_state.reader_session.loaded_id == row_0_id

        media_filter = screen.query_one("#library-media-filter", Input)
        media_filter.value = "no-media-matches-this-query-xyzzy"
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._library_media_browse_controller.applied_scope is not None
                and screen._library_media_browse_controller.applied_scope.query
                == "no-media-matches-this-query-xyzzy"
                and not screen._library_media_browse_controller.loading
            ),
            message="Zero-result filter did not apply.",
        )
        assert len(screen._library_media_browse_controller.retained_items) == 0

        # The Reader no longer paints the now-absent item.
        assert screen._media_state.reader_session.loaded_id is None
        assert screen._media_state.reader_session.selected_id is None
        assert screen._media_state.view == "list"
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.asyncio
async def test_zero_result_filter_repaints_the_mounted_reader_placeholder():
    """task-32086 (critique #8 gap in 32043): the MOUNTED Reader must repaint.

    task-32043 cleared the Reader SESSION on a 0-result filter (verified by
    ``test_zero_result_filter_clears_the_reader_it_was_painting``), but this
    seam rebuilds only the Items pane through ``_sync_library_canvas`` and
    leaves the sibling ``LibraryMediaViewer`` untouched -- so the mounted
    widget kept its ``#library-media-viewer-title`` and full document
    standing while the Items list read "Media (0)" (critique #8 caps 07/65:
    a stale item + "‹ Back" into an empty list). Drives the live auto-follow
    path -- a filter WITH a hit re-points the Reader, then narrowing to zero
    -- and asserts the mounted Reader repainted its empty placeholder.
    """
    app, service = _flow_app(count=5)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _load_row_0(screen, service, pilot)

        # A filter WITH a match auto-follows the Reader to the sole hit.
        screen.query_one("#library-media-filter", Input).value = "Media item 03"
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._library_media_browse_controller.applied_scope is not None
                and screen._library_media_browse_controller.applied_scope.query
                == "Media item 03"
                and not screen._library_media_browse_controller.loading
            ),
            message="Matching filter did not apply.",
        )
        match_id = str(screen._library_media_browse_controller.retained_items[0]["id"])
        for match in screen._library_media_browse_controller.retained_items:
            service.release(int(str(match["id"]).rsplit(":", 1)[-1]))
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._media_state.reader_session.loaded_id == match_id
                and bool(screen.query("#library-media-viewer-title"))
            ),
            message="Matched filter did not paint the Reader item.",
        )
        await pilot.pause()

        # Narrowing that filter to zero must repaint the empty placeholder.
        screen.query_one("#library-media-filter", Input).value = "Media item 03zzz"
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._library_media_browse_controller.applied_scope is not None
                and screen._library_media_browse_controller.applied_scope.query
                == "Media item 03zzz"
                and not screen._library_media_browse_controller.loading
            ),
            message="Zero-result filter did not apply.",
        )
        assert len(screen._library_media_browse_controller.retained_items) == 0
        assert screen._media_state.reader_session.loaded_id is None

        # The MOUNTED Reader stops painting the filtered-out item and shows
        # its "Select a media item…" placeholder -- not just the session.
        await _wait_for_condition(
            pilot,
            lambda: bool(screen.query("#library-media-reader-empty")),
            message="Reader placeholder did not repaint after the 0-result filter.",
        )
        assert not screen.query("#library-media-viewer-title")
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.asyncio
async def test_bulk_deleting_the_open_reader_item_clears_the_reader():
    """task-32043 Pin B: bulk-deleting the loaded item stops the Reader painting it.

    The single-item viewer delete already reconciled the Reader, but the bulk
    path never touched the Reader session, so the just-trashed item kept
    painting beside the Items list that had already dropped its row.
    """
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        row_0_id = await _load_row_0(screen, service, pilot)
        assert screen._media_state.reader_session.loaded_id == row_0_id

        screen._media_state.bulk_delete_in_flight = True
        screen._media_controller._begin_library_media_mutation()
        await LibraryMediaController._delete_library_media_selection(
            screen._media_controller, (row_0_id,)
        )
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.delete_receipt_ids == (row_0_id,),
            message="Bulk delete did not settle its receipt.",
        )

        # The Reader stops painting the deleted item; the Undo receipt survives.
        assert screen._media_state.reader_session.loaded_id is None
        assert screen._media_state.reader_session.selected_id is None
        assert screen._media_state.view == "list"
        assert screen._media_state.delete_receipt_ids == (row_0_id,)
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.asyncio
async def test_entering_select_mode_cancels_pending_single_item_settlement():
    app, service = _flow_app()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        screen.query_one("#library-media-row-1", Button).focus()
        screen.query_one("#library-media-select-toggle", Button).press()
        # TASK-41127: the press is a posted message; under load one pause did
        # not always reach its handler. Wait for select mode itself.
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.select_mode is True,
            message="The select toggle never entered select mode.",
        )

        assert screen._media_state.select_mode is True
        assert screen._media_state.reader_session.pending_request is None
        assert service.detail_calls == []


@pytest.mark.asyncio
async def test_delete_selects_following_row_then_previous_then_empty():
    """Single delete keeps traversal anchored to the pre-delete ordering."""
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        ordered = [
            _row_identity(screen.query_one(f"#library-media-row-{index}", Button))
            for index in range(3)
        ]
        previous_id, previous_backing_id, _ = ordered[0]
        middle_id, middle_backing_id, _ = ordered[1]
        following_id, following_backing_id, _ = ordered[2]

        screen.query_one("#library-media-row-1", Button).press()
        await _wait_for_detail_call(service, middle_backing_id)
        service.release(middle_backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == middle_id,
            message="Middle item did not load before delete.",
        )

        screen._media_state.bulk_delete_in_flight = True
        screen._media_controller._begin_library_media_mutation()
        await screen._media_controller._delete_library_media_item(middle_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.delete_receipt_ids == (middle_id,),
            message="Single delete did not settle through the shared receipt.",
        )

        assert screen._media_state.reader_session.selected_id == following_id
        await _wait_for_detail_call(service, following_backing_id)
        service.release(following_backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == following_id,
            message="Following item did not load after delete.",
        )

        screen._media_state.bulk_delete_in_flight = True
        screen._media_controller._begin_library_media_mutation()
        await screen._media_controller._delete_library_media_item(following_id)
        assert screen._media_state.reader_session.selected_id == previous_id
        await _wait_for_detail_call(service, previous_backing_id)
        service.release(previous_backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == previous_id,
            message="Previous item did not load after deleting the final row.",
        )

        screen._media_state.bulk_delete_in_flight = True
        screen._media_controller._begin_library_media_mutation()
        await screen._media_controller._delete_library_media_item(previous_id)
        assert screen._media_state.reader_session.selected_id is None
        assert screen._media_state.reader_session.loaded_id is None
        assert screen._media_state.detail is None


@pytest.mark.asyncio
async def test_stale_detail_never_writes_progress_under_new_selected_id():
    """Progress persists under the mounted loaded item, not traversal intent."""
    loaded = LibraryMediaReaderSessionState(
        selected_id="local:media:1",
        selected_backing_id=1,
        selected_title="Loaded",
        loaded_id="local:media:1",
        loaded_backing_id=1,
        loaded_title="Loaded",
    )
    session = begin_selection(loaded, "local:media:2", 2, "Selected")
    calls = []

    async def update_reading_progress(**kwargs):
        calls.append(kwargs)

    async def run_service_call(call, *args, **kwargs):
        kwargs.pop("isolate_in_worker", None)
        return await call(*args, **kwargs)

    workers = []
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            reader_session=session,
            read_scroll_by_id={},
            progress_pending_writes={},
            progress_inflight_write=None,
            progress_persisted_offsets={},
            progress_write_worker=None,
        ),
        is_attached=True,
        app_instance=SimpleNamespace(
            media_reading_scope_service=SimpleNamespace(
                update_reading_progress=update_reading_progress
            )
        ),
        query_one=lambda *_args, **_kwargs: SimpleNamespace(
            scroller=SimpleNamespace(scroll_x=0, scroll_y=17)
        ),
        run_worker=lambda coro, **_kwargs: workers.append(coro),
    )
    fake._run_library_service_call = run_service_call
    _bind_progress_methods(fake)

    LibraryMediaController._capture_library_media_loaded_progress(fake)
    await workers[0]
    stale_cached = LibraryMediaController._cache_library_media_reading_progress(
        fake,
        loaded.request_generation,
        "local:media:1",
        {"scroll_x": 0, "scroll_y": 99},
    )

    assert calls == [
        {
            "mode": "local",
            "media_id": 1,
            "progress_data": {"scroll_x": 0, "scroll_y": 17},
        }
    ]
    assert stale_cached is False
    assert fake._media_state.read_scroll_by_id["local:media:1"] == (0, 17)


def test_progress_restores_after_loaded_content_mounts():
    """The loaded local identity owns the offset restored into its body."""
    calls = []
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            reader_session=LibraryMediaReaderSessionState(
                selected_id="local:media:7",
                selected_backing_id=7,
                selected_title="Seven",
                loaded_id="local:media:7",
                loaded_backing_id=7,
                loaded_title="Seven",
            ),
            read_scroll_by_id={"local:media:7": (2, 19)},
        ),
        query_one=lambda *_args, **_kwargs: SimpleNamespace(
            scroller=SimpleNamespace(
                # task-31968: the restore reads scroll_y after applying to
                # decide whether the body laid out short and needs a re-apply;
                # already at the target here, so it lands once.
                scroll_x=2,
                scroll_y=19,
                scroll_to=lambda **kwargs: calls.append(kwargs),
            )
        ),
    )

    LibraryMediaController._restore_library_media_loaded_progress(fake, "local:media:7")

    assert calls == [
        {"x": 2, "y": 19, "animate": False, "force": True, "immediate": True}
    ]


@pytest.mark.asyncio
async def test_progress_loads_from_service_when_detail_has_no_embedded_progress():
    """Fresh sessions use the progress service after fenced detail ownership."""
    calls = []

    async def get_reading_progress(**kwargs):
        calls.append(kwargs)
        return {"scroll_x": 0, "scroll_y": 12}

    async def run_service_call(call, *args, **kwargs):
        kwargs.pop("isolate_in_worker", None)
        return await call(*args, **kwargs)

    session = begin_selection(
        LibraryMediaReaderSessionState(), "local:media:1", 1, "One"
    )
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            reader_session=session,
            read_scroll_by_id={},
            progress_persisted_offsets={},
        ),
        app_instance=SimpleNamespace(
            media_reading_scope_service=SimpleNamespace(
                get_reading_progress=get_reading_progress
            )
        ),
        _run_library_service_call=run_service_call,
    )
    fake._required_library_media_backing_id = MethodType(
        LibraryMediaController._required_library_media_backing_id, fake
    )
    fake._library_media_backing_id = MethodType(
        LibraryMediaController._library_media_backing_id, fake
    )
    detail = {"id": 1, "content": "No embedded progress"}

    progress = await LibraryMediaController._fetch_library_media_reading_progress(
        fake, "local:media:1"
    )
    cached = LibraryMediaController._cache_library_media_reading_progress(
        fake, session.request_generation, "local:media:1", progress
    )

    assert "reading_progress" not in detail
    assert calls == [{"mode": "local", "media_id": 1}]
    assert cached is True
    assert fake._media_state.read_scroll_by_id["local:media:1"] == (0, 12)


def test_mode_change_preserves_per_item_read_scroll_for_session():
    """Leaving and returning to Read uses the loaded item's session snapshot."""
    restored = []
    scroller = SimpleNamespace(
        scroll_x=0,
        scroll_y=23,
        scroll_to=lambda **kwargs: restored.append(kwargs),
    )
    body = SimpleNamespace(scroller=scroller)
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            reader_session=LibraryMediaReaderSessionState(
                selected_id="local:media:4",
                selected_backing_id=4,
                selected_title="Four",
                loaded_id="local:media:4",
                loaded_backing_id=4,
                loaded_title="Four",
            ),
            read_scroll_by_id={},
        ),
        app_instance=SimpleNamespace(media_reading_scope_service=None),
        query_one=lambda *_args, **_kwargs: body,
    )

    LibraryMediaController._capture_library_media_loaded_progress(fake)
    fake._media_state.reader_session = set_mode(
        fake._media_state.reader_session, "analysis"
    )
    fake._media_state.reader_session = set_mode(
        fake._media_state.reader_session, "read"
    )
    LibraryMediaController._restore_library_media_loaded_progress(fake, "local:media:4")

    assert restored == [
        {"x": 0, "y": 23, "animate": False, "force": True, "immediate": True}
    ]


def test_external_server_detail_does_not_use_local_progress_seam():
    """External detail has no local loaded-id progress ownership."""
    queried = []
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            reader_session=LibraryMediaReaderSessionState(
                selected_id="server:media:9",
                selected_backing_id=9,
                selected_title="Server",
                loaded_id="server:media:9",
                loaded_backing_id=9,
                loaded_title="Server",
                external_detail=True,
            ),
            read_scroll_by_id={},
        ),
        query_one=lambda *_args, **_kwargs: queried.append(True),
        run_worker=lambda *_args, **_kwargs: pytest.fail("local progress worker ran"),
    )

    LibraryMediaController._capture_library_media_loaded_progress(fake)

    assert queried == []


def _escape_fake_query_one(shell, find, *, mounted):
    from textual.css.query import NoMatches

    def query_one(selector, *_args):
        if selector == ".library-media-route":
            return shell
        if selector == "#library-media-content-search-controls" and not mounted:
            raise NoMatches(selector)
        return find

    return query_one


def _escape_fake(
    *,
    region: str,
    more_open: bool = False,
    find_mounted: bool | None = None,
    find_open: bool | None = None,
):
    layout = SimpleNamespace(items_open=True, library_open=True)
    library = SimpleNamespace(role="library", ancestors=())
    items = SimpleNamespace(role="items", ancestors=())
    reader = SimpleNamespace(role="reader", ancestors=())
    shell = SimpleNamespace(
        library=library,
        items=items,
        reader=reader,
        effective_layout=layout,
    )
    find = SimpleNamespace(role="find", ancestors=())
    owner = {"library": library, "items": items, "reader": reader, "find": find}[region]
    focused = SimpleNamespace(ancestors=(owner,))
    # task-31237: the bar is collapsed by default, so the fake mounts it
    # only when the test's region IS the find bar (or explicitly asked).
    mounted = (region == "find") if find_mounted is None else find_mounted
    # task-31271 seam (a): DOM presence and screen state are the same thing
    # AT REST, but a recompose is one refresh behind in both directions --
    # ``find_open`` splits them so a test can sit inside that window.
    open_state = mounted if find_open is None else find_open
    calls = []
    fake = SimpleNamespace(
        focused=focused,
        _media_state=SimpleNamespace(
            bulk_delete_in_flight=False,
            editing=False,
            confirming_delete=False,
            editing_analysis=False,
            # TASK-34000.22: the authoring drafts; None = clean, so the
            # ladder below is never vetoed in these fakes.
            edit_draft=None,
            analysis_draft=None,
            # task-31271 seam (a): the escape label reads the bar's STATE, not
            # its DOM presence (the DOM is one refresh behind). The viewer
            # mounts the bar for exactly ``find_open or content_query``, so the
            # fake keeps the two sides consistent -- a mounted bar with an
            # empty state is a shape production cannot produce.
            find_open=open_state,
            content_query="needle" if open_state else "",
            content_match_index=1 if open_state else 0,
            reader_session=LibraryMediaReaderSessionState(more_open=more_open),
        ),
        query_one=_escape_fake_query_one(shell, find, mounted=mounted),
        _sync_library_media_viewer_or_recompose=lambda: calls.append("sync"),
        _focus_library_control=lambda selector: calls.append(("focus", selector)),
        _focus_library_media_items_pane=lambda: calls.append(("items-pane",)),
        _focus_library_rail_action=lambda selector: calls.append(("rail", selector)),
        _exit_library_media_viewer=lambda: calls.append("back"),
        # TASK-34000.22: Escape and its chip both ask this first; "" = no
        # authoring form holds unsaved text.
        _library_media_editor_dirty=lambda: "",
        # task-31272 review: the Items pane's type/sort strips open over
        # the three-pane Reader, so Escape closes one first (and its chip
        # names that close); no strip is open in these fakes.
        _close_open_library_choice_strip=lambda: False,
        _library_open_choice_strip=lambda: None,
        _register_footer_shortcuts=lambda: calls.append("footer"),
        call_after_refresh=lambda callback, *args: callback(*args),
    )
    # task-31237: Escape's find branch routes through the shared close seam.
    fake._close_library_media_find = MethodType(
        LibraryMediaController._close_library_media_find, fake
    )
    # TASK-34000.32 (L-07): a clean form's Escape names its opener as the
    # focus target and still syncs once; the real seam is bound.
    fake._library_media_form_opener = MethodType(
        LibraryMediaController._library_media_form_opener, fake
    )
    fake._sync_library_media_viewer_focusing = MethodType(
        LibraryMediaController._sync_library_media_viewer_focusing, fake
    )
    fake._library_media_focus_place = lambda: "#focused"
    fake._library_focus_is_held = lambda: True
    # PR H2: and every "sync, then focus this control" follow-up routes
    # through ONE seam, so the fake exercises the real ordering logic. No
    # viewer is mounted in these fakes, so it takes the screen fallback --
    # the same ``sync`` then ``focus`` pair the branches recorded before.
    fake._mounted_library_media_viewer = lambda: None
    fake._after_library_media_viewer_sync = MethodType(
        LibraryMediaController._after_library_media_viewer_sync, fake
    )
    # PR L (task-31950): the seam's ordering half is its own method now, so
    # the fakes bind it too and keep exercising the real logic.
    fake._queue_after_library_media_viewer_recompose = MethodType(
        LibraryMediaController._queue_after_library_media_viewer_recompose, fake
    )
    # task-31271 seam (a): Escape and its footer label read one seam now.
    fake._library_media_find_state = MethodType(
        LibraryMediaController._library_media_find_state, fake
    )
    # task-31272: both the Escape ladder and its chip ask whether a "back
    # to list" exit exists in this layout.
    fake._library_media_reader_exit_available = MethodType(
        LibraryMediaController._library_media_reader_exit_available, fake
    )
    return fake, calls, shell, find


def test_escape_and_its_label_read_the_same_find_state():
    """task-31271 seam (a): the bar's DOM presence lags its state by one
    refresh, so Escape and the chip that describes it must both read the
    STATE -- otherwise, for that one refresh, the footer promises a close
    the key will not perform (or the reverse).
    """
    # Closed, but the bar is still mounted (the window right after Escape).
    fake, calls, _shell, _find = _escape_fake(
        region="reader", find_mounted=True, find_open=False
    )
    assert LibraryMediaController._library_media_escape_label(fake) != "close"
    LibraryMediaController.action_library_media_viewer_back(fake)
    assert calls[:1] == [("items-pane",)]  # graduated panes, did not close find

    # Open, but the bar is not mounted yet (the window right after Find).
    fake, calls, _shell, _find = _escape_fake(
        region="reader", find_mounted=False, find_open=True
    )
    assert LibraryMediaController._library_media_escape_label(fake) == "close"
    LibraryMediaController.action_library_media_viewer_back(fake)
    assert fake._media_state.find_open is False
    assert calls == ["sync", ("focus", "#library-media-reader-find")]


class _MoreHandlerControllerFake:
    """The one production hop the More delegator makes, reproduced minimally.

    (wave-7 merge) ``handle_library_media_reader_more`` moved to
    ``LibraryMediaController``; the screen keeps a one-line delegator, which
    the tests no longer call (TASK-36952.2). The controller reaches the
    session through its GENERATED state shim and calls its own
    ``_after_library_media_viewer_sync`` (a controller method since
    TASK-36952.3.1; the fake reads the screen fake's bound copy of it), so
    both are reproduced here -- the REAL controller bodies still run, against
    this file's own screen fake. The alternative (reverting the
    mover because a post-cleanup test fixtures it) would have re-shaped the
    wave's pinned 140-mover set inside a merge commit; retargeting the
    fixture is recipe SS3's own sanctioned fix for this shape, and it is what
    the media cleanup PR did to 37 other fakes.
    """

    def __init__(self, screen) -> None:
        self._screen = screen

    @property
    def _library_media_reader_session(self):
        return self._screen._media_state.reader_session

    @_library_media_reader_session.setter
    def _library_media_reader_session(self, value) -> None:
        self._screen._media_state.reader_session = value

    @property
    def _after_library_media_viewer_sync(self):
        return self._screen._after_library_media_viewer_sync

    def handle_library_media_reader_more(self, event) -> None:
        return LibraryMediaController.handle_library_media_reader_more(self, event)


class _RecomposeHookViewer:
    """The one-slot post-recompose hook, with no Textual machinery."""

    #: ``refresh(recompose=True)`` arms this on a real widget and the
    #: rebuild clears it. The seam reads it to tell a sync that handed the
    #: rebuild to this viewer's pump from one that changed nothing.
    _recompose_required = True

    def __init__(self, pending=None):
        self._post_recompose_callback = pending

    def queue_after_recompose(self, callback) -> None:
        self._post_recompose_callback = callback


def test_more_toggle_chains_the_restore_already_queued_on_the_viewer():
    """task-31633 AC#3: ``queue_after_recompose`` REPLACES, and the sync this
    handler just ran queues PR F's focus restore on that same one slot -- so
    installing the disclosure's own target has to chain the restore behind it
    rather than evict it (task-31567 lost a receipt's intent exactly that way).
    """
    calls: list = []
    viewer = _RecomposeHookViewer(pending=lambda: calls.append("pr-f-restore"))
    fake = SimpleNamespace(
        # (wave-7 merge) the session is a `LibraryMediaState` field now.
        _media_state=SimpleNamespace(reader_session=LibraryMediaReaderSessionState()),
        _sync_library_media_viewer_or_recompose=lambda: calls.append("sync"),
        _mounted_library_media_viewer=lambda: viewer,
        _focus_library_control=lambda selector: calls.append(("focus", selector)),
        call_after_refresh=lambda *args: calls.append("call_after_refresh"),
    )
    fake._after_library_media_viewer_sync = MethodType(
        LibraryMediaController._after_library_media_viewer_sync, fake
    )
    # PR L (task-31950): the seam's ordering half is its own method now, so
    # the fakes bind it too and keep exercising the real logic.
    fake._queue_after_library_media_viewer_recompose = MethodType(
        LibraryMediaController._queue_after_library_media_viewer_recompose, fake
    )
    # TASK-36952.2: the handler lives on the controller, so the test calls it
    # there rather than through the screen's one-line delegator.
    controller = _MoreHandlerControllerFake(fake)

    controller.handle_library_media_reader_more(SimpleNamespace(stop=lambda: None))

    assert fake._media_state.reader_session.more_open is True
    assert calls == ["sync"]
    # The viewer's recompose fires the one queued callback.
    viewer._post_recompose_callback()
    assert calls == [
        "sync",
        ("focus", "#library-media-reader-more"),
        "pr-f-restore",
    ]


def test_media_filter_debounce_is_dedicated_from_selection_settling():
    """F14: the filter input settles at its own 0.25 s, not the 0.12 s settle.

    The filter handler previously reused ``SELECTION_SETTLE_SECONDS`` (0.12),
    a value tuned for row-selection paint settling, as its search debounce.
    A dedicated ``MEDIA_FILTER_DEBOUNCE_SECONDS`` keeps selection settling
    untouched while giving typing a real debounce window.
    """
    from tldw_chatbook.Library.library_media_reader_state import (
        MEDIA_FILTER_DEBOUNCE_SECONDS,
        SELECTION_SETTLE_SECONDS,
    )
    from tldw_chatbook.UI.Library_Modules.library_media_state import LibraryMediaState

    armed: list[float] = []
    stopped: list[object] = []

    class _FilterHandlerFake:
        """The seams the filter debounce handler touches, nothing else."""

        def __init__(self) -> None:
            self._library_media_filter_timer = ("stale",)
            # TASK-37360: typing withdraws a row focus a recompose carried.
            self._media_state = LibraryMediaState(
                pending_row_focus=("7", "#library-media-row-0", True)
            )

        def _stop_library_media_filter_timer(self) -> None:
            stopped.append(self._library_media_filter_timer)
            self._library_media_filter_timer = None

        def set_timer(self, delay: float, callback) -> object:
            armed.append(delay)
            return ("timer", delay)

        def _request_library_media_filter(self, query: str) -> None:
            raise AssertionError("dispatch must wait for the debounce, not fire now")

    fake = _FilterHandlerFake()
    LibraryMediaController.handle_library_media_filter_changed(
        fake, SimpleNamespace(value="needle")
    )

    assert MEDIA_FILTER_DEBOUNCE_SECONDS == 0.25
    # Selection settling keeps its own (unchanged) delay.
    assert SELECTION_SETTLE_SECONDS == 0.12
    settling = begin_selection(
        LibraryMediaReaderSessionState(), "local:media:1", 1, "Title"
    )
    assert settling.pending_request.delay_seconds == SELECTION_SETTLE_SECONDS
    # The filter timer was re-armed at the dedicated delay, stopping the
    # previous pending timer first.
    assert armed == [MEDIA_FILTER_DEBOUNCE_SECONDS]
    assert stopped == [("stale",)]
    assert fake._library_media_filter_timer == ("timer", MEDIA_FILTER_DEBOUNCE_SECONDS)
    assert fake._media_state.pending_row_focus is None


def test_more_toggle_without_a_viewer_falls_back_to_the_screen_seam():
    """The whole-screen recompose leaves no viewer to hang the hook on."""
    calls: list = []
    fake = SimpleNamespace(
        # (wave-7 merge) the session is a `LibraryMediaState` field now.
        _media_state=SimpleNamespace(reader_session=LibraryMediaReaderSessionState()),
        _sync_library_media_viewer_or_recompose=lambda: calls.append("sync"),
        _mounted_library_media_viewer=lambda: None,
        _focus_library_control=lambda selector: calls.append(("focus", selector)),
        call_after_refresh=lambda callback, *args: calls.append(("after", callback)),
    )
    fake._after_library_media_viewer_sync = MethodType(
        LibraryMediaController._after_library_media_viewer_sync, fake
    )
    # PR L (task-31950): the seam's ordering half is its own method now, so
    # the fakes bind it too and keep exercising the real logic.
    fake._queue_after_library_media_viewer_recompose = MethodType(
        LibraryMediaController._queue_after_library_media_viewer_recompose, fake
    )
    # TASK-36952.2: the handler lives on the controller, so the test calls it
    # there rather than through the screen's one-line delegator.
    controller = _MoreHandlerControllerFake(fake)

    controller.handle_library_media_reader_more(SimpleNamespace(stop=lambda: None))

    assert fake._media_state.reader_session.more_open is True
    assert len(calls) == 2 and calls[0] == "sync"
    label, queued = calls[1]
    assert label == "after"
    queued()
    assert calls[-1] == ("focus", "#library-media-reader-more")


def test_viewer_sync_seam_skips_the_hook_when_no_recompose_was_armed():
    """PR H2: the hook is used only when the VIEWER is the thing rebuilding.

    ``_sync_library_media_viewer_state`` returns True for the no-change
    short-circuit too (nothing is rebuilt, so nothing would ever fire the
    hook), and it returns False -- whole-screen recompose -- while the OLD
    viewer is still mounted and about to be torn down. Queuing on either
    swallows the follow-up outright, so the seam reads the viewer's own armed
    recompose flag rather than assuming a mounted viewer means a rebuild.
    """
    calls: list = []
    viewer = _RecomposeHookViewer(pending=lambda: calls.append("pr-f-restore"))
    viewer._recompose_required = False
    fake = SimpleNamespace(
        _sync_library_media_viewer_or_recompose=lambda: calls.append("sync"),
        _mounted_library_media_viewer=lambda: viewer,
        _focus_library_control=lambda selector: calls.append(("focus", selector)),
        call_after_refresh=lambda callback, *args: calls.append(("after", callback)),
    )
    fake._queue_after_library_media_viewer_recompose = MethodType(
        LibraryMediaController._queue_after_library_media_viewer_recompose, fake
    )

    LibraryMediaController._after_library_media_viewer_sync(fake, "#library-media-reader-more")

    assert calls[0] == "sync"
    # The follow-up went to the screen seam, and the viewer's own slot is
    # untouched -- whatever was queued there still belongs to its owner.
    assert calls[1][0] == "after"
    assert viewer._post_recompose_callback is not None
    calls[1][1]()
    assert calls[-1] == ("focus", "#library-media-reader-more")


def test_escape_closes_more_find_confirmation_before_leaving_reader():
    """Every Reader transient consumes Escape before outward graduation."""
    fake, calls, _shell, _find = _escape_fake(region="reader", more_open=True)
    LibraryMediaController.action_library_media_viewer_back(fake)
    assert fake._media_state.reader_session.more_open is False
    assert calls == ["sync", ("focus", "#library-media-reader-more")]

    fake, calls, _shell, _find = _escape_fake(region="find")
    LibraryMediaController.action_library_media_viewer_back(fake)
    assert fake._media_state.content_query == ""
    assert calls == ["sync", ("focus", "#library-media-reader-find")]

    fake, calls, _shell, _find = _escape_fake(region="reader")
    fake._media_state.confirming_delete = True
    LibraryMediaController.action_library_media_viewer_back(fake)
    assert fake._media_state.confirming_delete is False
    assert calls == ["sync"]

    fake, calls, _shell, _find = _escape_fake(region="reader")
    fake._media_state.editing = True
    LibraryMediaController.action_library_media_viewer_back(fake)
    assert fake._media_state.editing is False
    assert calls == ["sync"]

    fake, calls, _shell, _find = _escape_fake(region="reader")
    fake._media_state.editing_analysis = True
    LibraryMediaController.action_library_media_viewer_back(fake)
    assert fake._media_state.editing_analysis is False
    assert calls == ["sync"]


def test_escape_closes_an_open_find_bar_from_anywhere_in_the_reader():
    """Qodo on #2367: an open Find bar is a reader substate, focus-agnostic.

    F6 to the content pane must not leave the bar stranded — Escape from
    any reader-region focus closes it first (one press), and only the next
    Escape graduates panes. Items/Library-pane Escapes are unaffected.
    """
    fake, calls, _shell, _find = _escape_fake(region="reader", find_mounted=True)
    LibraryMediaController.action_library_media_viewer_back(fake)
    assert fake._media_state.content_query == ""
    assert fake._media_state.find_open is False
    assert calls == ["sync", ("focus", "#library-media-reader-find")]

    # An Items-pane Escape never consumes the reader's find bar.
    fake, calls, shell, _find = _escape_fake(region="items", find_mounted=True)
    LibraryMediaController.action_library_media_viewer_back(fake)
    assert calls == [("rail", "#library-row-browse-media"), "footer"]


def test_escape_label_names_close_find_while_the_bar_is_open():
    """The footer label matches the widened close (Qodo #2367 finding 4)."""
    fake, _calls, _shell, _find = _escape_fake(region="reader", find_mounted=True)
    assert LibraryMediaController._library_media_escape_label(fake) == "close"


def test_escape_moves_reader_to_items_then_library_then_screen_back():
    """One outward handler graduates through the effective pane hierarchy."""
    fake, calls, shell, _find = _escape_fake(region="reader")
    LibraryMediaController.action_library_media_viewer_back(fake)
    # task-28004: the Items landing is the loaded row (falling back to the
    # filter only on an empty list), so Escape-then-Down keeps working.
    assert calls[:1] == [("items-pane",)]

    fake.focused = SimpleNamespace(ancestors=(shell.items,))
    calls.clear()
    LibraryMediaController.action_library_media_viewer_back(fake)
    # task-31272: the ACTIVE RAIL ROW, never the rail's search Input --
    # the old target made the next Escape (and every letter) typing.
    assert calls == [("rail", "#library-row-browse-media"), "footer"]

    # task-31272: the rail row is the terminus in the three-pane shell.
    # Exiting from there flipped the view flag while the Reader kept
    # painting the document, revoking Escape / ] / [ on identical pixels.
    fake.focused = SimpleNamespace(ancestors=(shell.library,))
    calls.clear()
    LibraryMediaController.action_library_media_viewer_back(fake)
    assert calls == []

    # With the Items pane collapsed the exit is real again, so it stays.
    shell.effective_layout.items_open = False
    LibraryMediaController.action_library_media_viewer_back(fake)
    assert calls == ["back"]


def test_escape_skips_responsively_collapsed_panes():
    """Collapsed intermediate roles are absent from outward graduation."""
    fake, calls, shell, _find = _escape_fake(region="reader")
    shell.effective_layout.items_open = False
    LibraryMediaController.action_library_media_viewer_back(fake)
    assert calls[:1] == [("rail", "#library-row-browse-media")]

    calls.clear()
    shell.effective_layout.library_open = False
    LibraryMediaController.action_library_media_viewer_back(fake)
    assert calls == ["back", "footer"]


@pytest.mark.asyncio
async def test_hidden_panes_have_no_focusable_descendants_but_grips_remain_reachable():
    """A collapsed pane leaves only its fixed grip in the focus chain."""
    app, _service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        shell = screen.query_one(".library-media-route")
        screen.query_one("#library-browse-items-grip", Button).press()
        await pilot.pause()

        assert shell.items.display is False
        assert shell.items.disabled is True
        assert all(
            widget is not shell.items and shell.items not in widget.ancestors
            for widget in screen.focus_chain
        )
        assert shell.items_grip in screen.focus_chain


def test_footer_advertises_only_working_current_actions():
    """The Escape hint names the currently effective focus destination."""
    fake, _calls, shell, _find = _escape_fake(region="reader")
    assert LibraryMediaController._library_media_escape_label(fake) == "focus Items"
    fake.focused = SimpleNamespace(ancestors=(shell.items,))
    assert LibraryMediaController._library_media_escape_label(fake) == "focus Library"
    shell.effective_layout.library_open = False
    assert LibraryMediaController._library_media_escape_label(fake) == "back"


class CountingProgressMediaService(ControlledDetailMediaService):
    """Count settled progress writes without gating them (TASK-22210 probe)."""

    def __init__(self, media_items):
        super().__init__(media_items)
        self.progress_update_calls: list[dict[str, object]] = []

    def update_reading_progress(self, **kwargs):
        self.progress_update_calls.append(dict(kwargs))
        return dict(kwargs)


def _bind_progress_methods(fake) -> None:
    """Bind every progress-write method ``LibraryMediaController`` defines."""
    for name in (
        "_write_library_media_loaded_progress",
        "_queue_library_media_progress_write",
        "_drain_library_media_progress_writes",
        "_library_media_progress_write_is_current",
    ):
        method = getattr(LibraryMediaController, name, None)
        if method is not None:
            setattr(fake, name, MethodType(method, fake))


def _progress_capture_fake(
    *,
    workers: list,
    update_reading_progress,
    run_service_call,
    scroll_y: int = 17,
):
    """A capture-surface fake carrying the coalescing state slots."""
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            reader_session=LibraryMediaReaderSessionState(
                selected_id="local:media:3",
                selected_backing_id=3,
                selected_title="Three",
                loaded_id="local:media:3",
                loaded_backing_id=3,
                loaded_title="Three",
            ),
            read_scroll_by_id={},
            progress_pending_writes={},
            progress_inflight_write=None,
            progress_persisted_offsets={},
            progress_write_worker=None,
        ),
        is_attached=True,
        app_instance=SimpleNamespace(
            media_reading_scope_service=SimpleNamespace(
                update_reading_progress=update_reading_progress
            )
        ),
        query_one=lambda *_args, **_kwargs: SimpleNamespace(
            scroller=SimpleNamespace(scroll_x=0, scroll_y=scroll_y)
        ),
        # Production run_worker returns a Worker that stays unfinished until
        # the drainer completes; the queue seam relies on that to spawn only
        # one drainer per burst.
        run_worker=lambda coro, **_kwargs: (
            workers.append(coro),
            SimpleNamespace(is_finished=False),
        )[1],
    )
    fake._run_library_service_call = run_service_call
    _bind_progress_methods(fake)
    return fake


@pytest.mark.asyncio
async def test_identical_consecutive_captures_settle_a_single_progress_write():
    """TASK-22210 probe: 30 unchanged captures coalesce to one settled write."""
    calls = []

    async def update_reading_progress(**kwargs):
        calls.append(kwargs)

    async def run_service_call(call, *args, **kwargs):
        kwargs.pop("isolate_in_worker", None)
        return await call(*args, **kwargs)

    workers: list = []
    fake = _progress_capture_fake(
        workers=workers,
        update_reading_progress=update_reading_progress,
        run_service_call=run_service_call,
    )

    for _ in range(30):
        LibraryMediaController._capture_library_media_loaded_progress(fake)
    for worker in workers:
        await worker

    assert len(workers) == 1, f"expected one queued writer, got {len(workers)}"
    assert len(calls) == 1, f"expected one settled write, got {len(calls)}"
    assert calls[0]["progress_data"] == {"scroll_x": 0, "scroll_y": 17}
    assert fake._media_state.read_scroll_by_id["local:media:3"] == (0, 17)


@pytest.mark.asyncio
async def test_offset_burst_settles_only_the_newest_value_per_item():
    """TASK-22210 probe: queued writes coalesce; only the latest offset lands."""
    calls = []

    async def update_reading_progress(**kwargs):
        calls.append(kwargs)

    async def run_service_call(call, *args, **kwargs):
        kwargs.pop("isolate_in_worker", None)
        return await call(*args, **kwargs)

    workers: list = []
    scroller = SimpleNamespace(scroll_x=0, scroll_y=5)
    body = SimpleNamespace(scroller=scroller)
    fake = _progress_capture_fake(
        workers=workers,
        update_reading_progress=update_reading_progress,
        run_service_call=run_service_call,
    )
    fake.query_one = lambda *_args, **_kwargs: body

    for scroll_y in (5, 9, 17):
        scroller.scroll_y = scroll_y
        LibraryMediaController._capture_library_media_loaded_progress(fake)
    # The drainer had no chance to run during the burst (the fake
    # run_worker defers); drain now and require last-write-wins.
    for worker in workers:
        await worker

    assert len(workers) == 1, f"expected one queued drainer, got {len(workers)}"
    assert [call["progress_data"] for call in calls] == [
        {"scroll_x": 0, "scroll_y": 17}
    ]
    assert fake._media_state.progress_persisted_offsets["local:media:3"] == (0, 17)


@pytest.mark.asyncio
async def test_capture_outside_read_never_persists_the_analysis_body_offset():
    """task-28026: the Analysis body reuses ``#library-media-viewer-content``,
    so capturing progress while a non-Read tab is active must NOT record that
    scroll offset as the transcript's reading progress."""
    calls = []

    async def update_reading_progress(**kwargs):
        calls.append(kwargs)

    async def run_service_call(call, *args, **kwargs):
        kwargs.pop("isolate_in_worker", None)
        return await call(*args, **kwargs)

    workers: list = []
    fake = _progress_capture_fake(
        workers=workers,
        update_reading_progress=update_reading_progress,
        run_service_call=run_service_call,
        scroll_y=42,
    )
    fake._media_state.reader_session = set_mode(
        fake._media_state.reader_session, "analysis"
    )

    LibraryMediaController._capture_library_media_loaded_progress(fake)

    assert workers == []
    assert calls == []
    assert fake._media_state.read_scroll_by_id == {}


def test_find_from_analysis_opens_the_bar_on_the_analysis_tab():
    """task-31269: Find searches the tab you are reading. On the Analysis
    tab it opens the analysis bar in place (task-28026's Analysis->Read
    jump is retired) and hands the viewer a one-shot focus token; the
    query is untouched because the mode did not change."""
    session = set_mode(
        LibraryMediaReaderSessionState(
            selected_id="local:media:1",
            selected_backing_id=1,
            selected_title="A",
            loaded_id="local:media:1",
            loaded_backing_id=1,
            loaded_title="A",
        ),
        "analysis",
    )
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            reader_session=session,
            content_query="needle",
            content_match_index=5,
            content_match_memo=(object(), "needle", (1, 2, 3), "analysis"),
            find_open=False,
            find_focus_pending=False,
            generating_analysis=False,
            editing_analysis=False,
            detail={
                "versions": [{"version_number": 1, "analysis_content": "needle text"}]
            },
        ),
        _sync_library_media_viewer_or_recompose=lambda: None,
        call_after_refresh=lambda *a, **k: None,
        _focus_library_media_content_search_input=lambda: None,
    )
    fake._reset_library_media_search_on_mode_change = MethodType(
        LibraryMediaController._reset_library_media_search_on_mode_change, fake
    )
    fake._close_library_media_find = MethodType(
        LibraryMediaController._close_library_media_find, fake
    )
    # PR H2: the focus follow-up rides the shared post-sync seam; no viewer
    # is mounted in this fake, so it takes the screen fallback.
    fake._mounted_library_media_viewer = lambda: None
    fake._after_library_media_viewer_sync = MethodType(
        LibraryMediaController._after_library_media_viewer_sync, fake
    )
    # PR L (task-31950): the seam's ordering half is its own method now, so
    # the fakes bind it too and keep exercising the real logic.
    fake._queue_after_library_media_viewer_recompose = MethodType(
        LibraryMediaController._queue_after_library_media_viewer_recompose, fake
    )
    # Qodo on #2378: the handler refuses when the tab has nothing to search.
    fake._library_media_find_unavailable_reason = MethodType(
        LibraryMediaController._library_media_find_unavailable_reason, fake
    )
    # task-32348: the button handler and the ctrl+f action share one
    # implementation, so the fake binds that too.
    fake._toggle_library_media_find = MethodType(
        LibraryMediaController._toggle_library_media_find, fake
    )
    LibraryMediaController.handle_library_media_reader_find(
        fake, SimpleNamespace(stop=lambda: None)
    )
    assert fake._media_state.reader_session.mode == "analysis"
    assert fake._media_state.find_open is True
    assert fake._media_state.find_focus_pending is True
    assert fake._media_state.content_query == "needle"


def test_media_content_matches_scopes_corpus_to_the_active_reader_mode():
    """task-28026: the match memo key includes reader mode, so the Analysis
    tab searches the analysis text and Read searches the transcript -- a tab
    switch never serves the other tab's matches from the one-slot memo."""
    detail = {"id": 1}
    state = SimpleNamespace(
        content="alpha\nbeta\nalpha",
        analysis="gamma\nalpha\ndelta",
    )
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            detail=detail,
            content_query="alpha",
            content_match_memo=None,
            reader_session=LibraryMediaReaderSessionState(),
        ),
        _library_media_viewer_state_cached=lambda _detail: state,
    )

    # Read tab -> transcript corpus ("alpha" on lines 0 and 2).
    assert LibraryMediaController._library_media_content_matches(fake) == (0, 2)
    memo_after_read = fake._media_state.content_match_memo
    assert memo_after_read is not None and memo_after_read[3] == "read"

    # Same detail + query, Analysis tab: the memo must MISS on the mode and
    # rescan the analysis text ("alpha" on line 1), not serve the cached
    # transcript matches.
    fake._media_state.reader_session = set_mode(
        fake._media_state.reader_session, "analysis"
    )
    assert LibraryMediaController._library_media_content_matches(fake) == (1,)
    assert fake._media_state.content_match_memo[3] == "analysis"


def test_capture_matching_fetched_progress_skips_the_write():
    """TASK-22210 probe: an offset already in the DB never re-writes."""
    workers: list = []

    def update_reading_progress(**kwargs):  # pragma: no cover - must not run
        pytest.fail("unchanged offset reached the progress service")

    async def run_service_call(call, *args, **kwargs):  # pragma: no cover
        kwargs.pop("isolate_in_worker", None)
        return call(*args, **kwargs)

    fake = _progress_capture_fake(
        workers=workers,
        update_reading_progress=update_reading_progress,
        run_service_call=run_service_call,
        scroll_y=12,
    )
    session = begin_selection(
        LibraryMediaReaderSessionState(), "local:media:3", 3, "Three"
    )
    fake._media_state.reader_session = session
    cached = LibraryMediaController._cache_library_media_reading_progress(
        fake,
        session.request_generation,
        "local:media:3",
        {"scroll_x": 0, "scroll_y": 12},
    )
    fake._media_state.reader_session = settle_success(
        session, session.request_generation, "local:media:3"
    )

    LibraryMediaController._capture_library_media_loaded_progress(fake)

    for coro in workers:
        coro.close()
    assert cached is True
    assert workers == [], "capture queued a write for an unchanged offset"


@pytest.mark.asyncio
async def test_thirty_step_traversal_settles_at_most_one_progress_write():
    """TASK-22210 probe: a held-key traversal must not stack SQLite writers."""
    app = _build_media_test_app()
    items = _many_media_items(40)
    _seed_conversations(app, _two_conversations(), media=items)
    service = CountingProgressMediaService(items)
    app.media_reading_scope_service = service
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        first = screen.query_one("#library-media-row-0", Button)
        first_id, first_backing_id, _ = _row_identity(first)
        first.press()
        await _wait_for_detail_call(service, first_backing_id)
        service.release(first_backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == first_id,
            message="Initial settled row did not load.",
        )
        await _wait_for_condition(
            pilot,
            lambda: bool(screen.query("#library-media-viewer-content")),
            message="Loaded content body never mounted.",
        )

        spawns: list = []
        original_run_worker = screen.run_worker

        def counting_run_worker(work, *args, **kwargs):
            if kwargs.get("group") == "library_media_reading_progress":
                spawns.append(kwargs.get("group"))
            return original_run_worker(work, *args, **kwargs)

        screen.run_worker = counting_run_worker
        # 30 traversal steps across the 20-row page: sweep down, then back up.
        step_indexes = list(range(1, 20)) + list(range(18, 7, -1))
        assert len(step_indexes) == 30
        rows = [
            _row_identity(screen.query_one(f"#library-media-row-{index}", Button))
            for index in step_indexes
        ]
        for canonical_id, _backing_id, title in rows:
            screen._media_controller._select_library_media_reader_row(
                canonical_id, title, immediate=False
            )
            # Key repeat spans event-loop turns: give the drainer the chance
            # to finish between steps so a missing equality skip would
            # re-queue (and re-write) the unchanged offset every step.
            await pilot.pause()
        await _wait_for_condition(
            pilot,
            lambda: (
                not any(
                    worker.group == "library_media_reading_progress"
                    and not worker.is_finished
                    for worker in screen.workers
                )
            ),
            message="Progress write workers never settled.",
        )

        # 30 traversal steps used to spawn 30 concurrent writers; the fix
        # settles exactly one (the loaded item's first snapshot -- every
        # later step captures the same unchanged offset).
        assert len(spawns) == 1, f"expected 1 worker spawn, got {len(spawns)}"
        assert len(service.progress_update_calls) == 1, (
            f"expected 1 settled progress write, "
            f"got {len(service.progress_update_calls)}"
        )
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.asyncio
async def test_unmount_drains_pending_and_ambiguous_inflight_progress_writes():
    """TASK-22210 teardown: the last captured offsets survive screen teardown."""
    app = _build_media_test_app()
    items = _many_media_items(3)
    _seed_conversations(app, _two_conversations(), media=items)
    service = CountingProgressMediaService(items)
    app.media_reading_scope_service = service
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        # A queued-but-undrained value, and a write whose drainer may have
        # been cancelled mid-flight: both must be durable after unmount.
        screen._media_state.progress_pending_writes["local:media:1"] = (1, (0, 33))
        screen._media_state.progress_inflight_write = ("local:media:2", 2, (0, 7))

        await screen.on_unmount()

        written = {
            call["media_id"]: call["progress_data"]
            for call in service.progress_update_calls
        }
        assert written.get(1) == {"scroll_x": 0, "scroll_y": 33}
        assert written.get(2) == {"scroll_x": 0, "scroll_y": 7}
        assert screen._media_state.progress_pending_writes == {}
        assert screen._media_state.progress_inflight_write is None


# ---------------------------------------------------------------------------
# task-28027: Reader action-row accelerator keys (l / c / t)
# ---------------------------------------------------------------------------


def _reader_key_fake(
    *, view="viewer", external=False, substate=False, pending=False, find_open=False
):
    """A minimal screen fake for the Reader action-key check_action gates."""
    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_MEDIA

    media_id = "local:media:1"
    return SimpleNamespace(
        _library_selected_row_id=LIBRARY_ROW_BROWSE_MEDIA,
        _media_state=SimpleNamespace(
            view=view,
            selected_media_id=media_id,
            # task-32348: the trash gate reads this -- with the Find bar
            # open the user is typing a query, not arming a delete.
            find_open=find_open,
            reader_session=SimpleNamespace(
                external_detail=external,
                pending_request=object() if pending else None,
                # A settled Reader has its loaded id == the selected id.
                loaded_id=None if pending else media_id,
            ),
        ),
        _library_media_viewer_substate_active=lambda: substate,
    )


def test_reader_action_keys_gated_to_plain_local_viewer():
    """task-28027: l/c/t active only in a plain local Reader; c also for external."""
    plain = _reader_key_fake()
    for action in (
        "library_media_read_later",
        "library_media_use_in_console",
        "library_media_move_to_trash",
    ):
        assert LibraryScreen.check_action(plain, action, ()) is True, action

    # A sub-state (edit/confirm/analysis-edit) gates all three off.
    sub = _reader_key_fake(substate=True)
    for action in (
        "library_media_read_later",
        "library_media_use_in_console",
        "library_media_move_to_trash",
    ):
        assert LibraryScreen.check_action(sub, action, ()) is False, action

    # External (server) items: read-later/trash are local-only, Console works.
    ext = _reader_key_fake(external=True)
    assert LibraryScreen.check_action(ext, "library_media_read_later", ()) is False
    assert LibraryScreen.check_action(ext, "library_media_move_to_trash", ()) is False
    assert LibraryScreen.check_action(ext, "library_media_use_in_console", ()) is True

    # Not in the viewer at all -> all off.
    listing = _reader_key_fake(view="list")
    for action in (
        "library_media_read_later",
        "library_media_use_in_console",
        "library_media_move_to_trash",
    ):
        assert LibraryScreen.check_action(listing, action, ()) is False, action

    # task-32348 AC#2: with the Find bar open the caret is in a query field,
    # so the one destructive single key stands down; the other two do not.
    finding = _reader_key_fake(find_open=True)
    assert (
        LibraryScreen.check_action(finding, "library_media_move_to_trash", ()) is False
    )
    assert LibraryScreen.check_action(finding, "library_media_read_later", ()) is True

    # Qodo #2317: while a detail request is pending (mid-load/traversal), the
    # displayed detail is not yet the selected item -> all off.
    loading = _reader_key_fake(pending=True)
    for action in (
        "library_media_read_later",
        "library_media_use_in_console",
        "library_media_move_to_trash",
    ):
        assert LibraryScreen.check_action(loading, action, ()) is False, action


def test_t_key_arms_delete_confirmation():
    """task-28027: 't' arms the same inline delete-confirm the button does."""
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            confirming_delete=False,
            delete_receipt_ids=("stale",),
        ),
        _synced=0,
    )
    fake._sync_library_media_viewer_or_recompose = lambda: setattr(
        fake, "_synced", fake._synced + 1
    )
    # TASK-34000.22: `t` refuses while a Media form is dirty; a clean one.
    fake._library_media_editor_dirty = lambda: ""
    LibraryMediaController.action_library_media_move_to_trash(fake)
    assert fake._media_state.confirming_delete is True
    assert fake._media_state.delete_receipt_ids == ()
    assert fake._synced == 1


def test_c_key_opens_console_handoff():
    """task-28027: 'c' routes to the same Use-in-Console handoff as the button."""
    calls = []
    fake = SimpleNamespace(_open_selected_media_handoff=lambda: calls.append(1))
    LibraryMediaController.action_library_media_use_in_console(fake)
    assert calls == [1]


def test_l_key_starts_read_later_toggle():
    """task-28027: 'l' starts the same read-it-later toggle as the button."""
    started = []
    fake = SimpleNamespace(
        _start_library_media_read_later_toggle=lambda: started.append(1)
    )
    LibraryMediaController.action_library_media_read_later(fake)
    assert started == [1]


@pytest.mark.asyncio
async def test_t_key_in_reader_arms_delete_confirm_end_to_end():
    """task-28027: pressing 't' in the mounted Reader arms the delete confirm."""
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _load_row_0(screen, service, pilot)
        assert screen._media_state.confirming_delete is False

        # Focus a non-input Reader control so the printable 't' reaches the
        # screen binding (not a search/filter Input).
        screen.query_one("#library-media-reader-find", Button).focus()
        await pilot.pause()
        await pilot.press("t")
        await _wait_for_selector(screen, pilot, "#library-media-delete-confirm")
        assert screen._media_state.confirming_delete is True
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.asyncio
async def test_l_key_in_reader_toggles_read_later_end_to_end():
    """task-28027 (Qodo #2317): 'l' in the mounted Reader saves read-it-later."""
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _load_row_0(screen, service, pilot)

        screen.query_one("#library-media-reader-find", Button).focus()
        await pilot.pause()
        await pilot.press("l")
        await _wait_for_condition(
            pilot,
            lambda: bool(service.read_it_later_calls),
            message="'l' did not toggle read-it-later.",
        )
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.asyncio
async def test_c_key_in_reader_opens_console_handoff_end_to_end(monkeypatch):
    """task-28027 (Qodo #2317): 'c' in the mounted Reader routes to the handoff."""
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _load_row_0(screen, service, pilot)

        calls = []
        monkeypatch.setattr(
            screen._media_controller, "_open_selected_media_handoff", lambda: calls.append(1)
        )
        screen.query_one("#library-media-reader-find", Button).focus()
        await pilot.pause()
        await pilot.press("c")
        await pilot.pause()
        assert calls == [1]
        for media_id in tuple(service.detail_release):
            service.release(media_id)


# ---------------------------------------------------------------------------
# task-31567: after ANY media-path recompose, focus returns to the widget that
# held it -- never to a pane grip. Measured on this branch's head (d7d8c687df),
# real gestures, at BOTH sizes:
#
#   content focused -> Reader recompose        -> library-browse-items-grip
#   Find input focused -> Reader recompose     -> library-browse-items-grip
#   media row focused -> receipt repaint       -> library-browse-library-grip
#   media row focused -> leave select mode     -> library-browse-library-grip
#
# Textual re-picks focus after the widget that held it is removed, and the
# grips are the first focusable widgets in the adaptive shell. Every earlier
# wave patched one caller (wave 4 PR B's Space collapse, PR C's grip end-caps,
# PR F Task 1's select-mode entry); this is the general seam.
# ---------------------------------------------------------------------------

_MEDIA_GRIP_IDS = {"library-browse-library-grip", "library-browse-items-grip"}


def _focused_id(screen) -> str:
    """The id of whatever currently holds DOM focus ("" when nothing does)."""
    return str(getattr(screen.focused, "id", "") or "")


async def _settle(pilot, times: int = 4) -> None:
    for _ in range(times):
        await pilot.pause()


@pytest.mark.parametrize("size", [(235, 52), (100, 30)])
@pytest.mark.asyncio
async def test_reader_recompose_returns_focus_to_the_content_not_a_grip(size):
    """task-31567 AC#1/AC#3: a Reader recompose leaves focus on the content."""
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = await _open_media_list(host, pilot)
        screen.query_one("#library-media-row-0", Button).focus()
        await pilot.pause()
        await _load_row_0(screen, service, pilot)
        await _settle(pilot)

        content = screen.query_one("#library-media-viewer-content")
        content.focus()
        await pilot.pause()
        assert _focused_id(screen) == "library-media-viewer-content"
        assert _top_border_row(host, content).startswith("┏")

        # A real in-Reader recompose. task-31633 AC#3 re-anchored this off
        # the "More" toggle: that control now claims focus itself (its
        # one-row disclosure has to stay operable from the keyboard), so it
        # can no longer stand in for a focus-NEUTRAL recompose. Arming the
        # inline delete ("t") flips a compose input the same way and claims
        # no focus of its own, so the seam is still the only thing that can
        # decide where focus lands.
        await pilot.press("t")
        await _wait_for_selector(screen, pilot, "#library-media-delete-cancel")
        await _settle(pilot)

        assert _focused_id(screen) not in _MEDIA_GRIP_IDS, screen.focused
        assert _focused_id(screen) == "library-media-viewer-content", screen.focused
        after = _top_border_row(host, screen.query_one("#library-media-viewer-content"))
        assert after.startswith("┏"), after
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.parametrize("size", [(235, 52), (100, 30)])
@pytest.mark.asyncio
async def test_find_input_keeps_focus_through_a_reader_recompose(size):
    """task-31567 AC#1/AC#3: Find keeps focus -- and is focused exactly once.

    The Find bar owns its own one-shot focus token
    (``_library_media_find_focus_pending``); the restore seam must not fire a
    second focus move at the same input.
    """
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = await _open_media_list(host, pilot)
        await _load_row_0(screen, service, pilot)
        await _settle(pilot)

        await _open_media_find(screen, pilot)
        await _settle(pilot)
        assert _focused_id(screen) == "library-media-content-search"

        moves: list[str] = []
        original_set_focus = screen.set_focus

        def counting_set_focus(_self, widget, scroll_visible=True):
            moves.append(str(getattr(widget, "id", widget)))
            return original_set_focus(widget, scroll_visible=scroll_visible)

        screen.set_focus = MethodType(counting_set_focus, screen)
        try:
            # task-31633 AC#3: same re-anchor as the sibling test above.
            # The action is invoked rather than typed because the focused
            # Find Input swallows the "t" key -- this is the exact method
            # that binding fires.
            screen._media_controller.action_library_media_move_to_trash()
            await _wait_for_selector(screen, pilot, "#library-media-delete-cancel")
            await _settle(pilot)
        finally:
            del screen.set_focus

        assert screen._media_state.find_open is True
        assert _focused_id(screen) not in _MEDIA_GRIP_IDS, screen.focused
        assert _focused_id(screen) == "library-media-content-search", screen.focused
        assert moves.count("library-media-content-search") == 1, moves
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.parametrize("size", [(235, 52), (100, 30)])
@pytest.mark.asyncio
async def test_row_focus_survives_a_bulk_delete_receipt_repaint(size):
    """task-31567 AC#1/AC#3: a receipt repaint leaves focus on the same row."""
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = await _open_media_list(host, pilot)
        row_0 = screen.query_one("#library-media-row-0", Button)
        row_0_id, _backing, _title = _row_identity(row_0)
        screen._media_state.delete_receipt_ids = (row_0_id,)
        _sync_library_canvas(screen, "media")
        await _settle(pilot)

        dismiss = screen.query_one("#library-media-bulk-delete-receipt-dismiss", Button)
        screen.query_one("#library-media-row-0", Button).focus()
        await pilot.pause()
        assert _focused_id(screen) == "library-media-row-0"

        dismiss.press()
        await _settle(pilot)

        assert screen._media_state.delete_receipt_ids == ()
        assert _focused_id(screen) not in _MEDIA_GRIP_IDS, screen.focused
        assert _focused_id(screen) == "library-media-row-0", screen.focused
        restored = screen.query_one("#library-media-row-0", Button)
        assert _row_is_painted_focused(host, restored), _painted_cells(
            host, restored.region
        )
        other = screen.query_one("#library-media-row-1", Button)
        assert not any(
            style.underline for _text, style in _painted_cells(host, other.region)
        )
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.parametrize("size", [(235, 52), (100, 30)])
@pytest.mark.asyncio
async def test_media_focus_restore_never_clobbers_a_queued_follow_up(size):
    """task-31567: the restore must not evict another sync's follow-up.

    ``queue_after_recompose`` REPLACES the pending callback. A media
    mutation queues its ``focus_identity`` follow-up (PR E: land on the
    receipt's Undo) from one sync, and the facet reload riding the same
    completion issues a second, target-less sync before the canvas has
    recomposed. Installing the restore there dropped the Undo intent:
    reproduced live at 100x30 -- the receipt came back with a pane grip
    focused instead of ``┃ Undo ┃``.
    """
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = await _open_media_list(host, pilot)
        canvas = screen.query_one("#library-media-canvas")
        ran: list[str] = []

        def owner() -> None:
            ran.append("owner")
            screen.query_one("#library-media-row-1", Button).focus()

        canvas.queue_after_recompose(owner)

        # A target-less media sync (Select all, a receipt dismiss, a facet
        # reload): it must leave the queued follow-up alone.
        _sync_library_canvas(screen, "media")
        await _settle(pilot)

        assert ran == ["owner"], ran
        # ...and the owner's focus outcome survives: the restore defers to
        # whatever the queued follow-up put focus on.
        assert _focused_id(screen) == "library-media-row-1", screen.focused
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.parametrize("size", [(235, 52), (100, 30)])
@pytest.mark.asyncio
async def test_restore_falls_back_to_the_list_entry_when_the_target_is_disabled(size):
    """task-31567 AC#1 (review I1): a target that comes back DISABLED is gone.

    ``Screen.set_focus`` silently no-ops on a widget whose ``focusable`` is
    False, and the seam treated that as success -- so a recompose that
    re-composes the captured id under a flipped gate left focus exactly
    where the defect puts it, on a pane grip. "Export" is gated on the
    selection being non-empty, so clearing the selection from the focused
    Export button is that shape as a real gesture.
    """
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = await _open_media_list(host, pilot)
        screen.query_one("#library-media-select-toggle", Button).press()
        await _wait_for_selector(screen, pilot, "#library-media-export-selected")
        screen.query_one("#library-media-row-0", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: (
                not screen.query_one("#library-media-export-selected", Button).disabled
            ),
            message="Selecting a row never enabled Export.",
        )
        export = screen.query_one("#library-media-export-selected", Button)
        export.focus()
        await pilot.pause()
        assert _focused_id(screen) == "library-media-export-selected"

        # Clear the selection: Export is re-composed under its own gate,
        # disabled, so the captured identity resolves but cannot take focus.
        screen.query_one("#library-media-select-clear", Button).press()
        await _settle(pilot)

        assert screen.query_one("#library-media-export-selected", Button).disabled
        assert _focused_id(screen) not in _MEDIA_GRIP_IDS, screen.focused
        focused = screen.focused
        assert focused is not None and focused.has_class("library-media-row"), focused
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.parametrize("size", [(235, 52), (100, 30)])
@pytest.mark.asyncio
async def test_opening_find_costs_no_extra_focus_move(size):
    """task-31567 (review I2): the Find token owns the gesture that OPENS Find.

    ``_sync_library_media_viewer_state`` consumes the one-shot token into
    ``viewer.find_focus_pending`` BEFORE the restore is queued, so the
    seam's own ``_library_media_find_focus_pending`` guard reads False and
    cannot fire. The restore then re-focused the pressed Find BUTTON on the
    way through -- a third focus move (and a foreign ``DescendantFocus``)
    inside the window the token channel owns. Base makes two.
    """
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = await _open_media_list(host, pilot)
        await _load_row_0(screen, service, pilot)
        await _settle(pilot)

        find_button = screen.query_one("#library-media-reader-find", Button)
        find_button.focus()  # a real click focuses the button it presses
        await pilot.pause()

        moves: list[str] = []
        original_set_focus = screen.set_focus

        def counting_set_focus(_self, widget, scroll_visible=True):
            # PR H2: EFFECTIVE focus changes only. ``Widget.focus()`` always
            # defers a ``set_focus`` call, and ``Screen.set_focus`` returns at
            # ``widget is self.focused`` BEFORE any Blur/Focus pair -- a call
            # naming the widget that already holds focus moves nothing and
            # posts no ``DescendantFocus``, which is what this pin counts.
            # Both channels that land this input now run inside the counted
            # window (the seam's follow-up rides the viewer's post-recompose
            # hook, the token channel rides the content widget's), so one of
            # the two is always such an inert duplicate -- measured: the same
            # Input object, ``widget is screen.focused`` already True.
            if widget is not screen.focused:
                moves.append(str(getattr(widget, "id", widget)))
            return original_set_focus(widget, scroll_visible=scroll_visible)

        screen.set_focus = MethodType(counting_set_focus, screen)
        try:
            find_button.press()
            await _settle(pilot)
        finally:
            del screen.set_focus

        assert screen._media_state.find_open is True
        assert _focused_id(screen) == "library-media-content-search", screen.focused
        assert "library-media-reader-find" not in moves, moves
        # Exact list, not just a ceiling (review M-5): an inequality would let
        # a future regression that silently DROPS a legitimate move pass.
        # TASK-40327: the bar mounts in place, so the Reader recompose that
        # parked focus on the items grip on the way (the old first move) is gone.
        assert moves == ["library-media-content-search"], moves
        for media_id in tuple(service.detail_release):
            service.release(media_id)


# ---------------------------------------------------------------------------
# task-31567 (Qodo round, finding 2): the seam above covers the two MEDIA
# choke points, but a WHOLE-screen ``refresh(recompose=True)`` -- what the
# screen's own background workers end in, and what ``_sync_library_canvas``
# falls back to when a targeted sync raises -- bypassed both and left
# ``screen.focused`` at None. Measured on 45f7e1fef9 at 235x52 and 100x30:
#
#   content focused -> background refresh(recompose=True) -> None
#   row focused     -> background refresh(recompose=True) -> None
#   row focused     -> canvas-sync failure fallback       -> None
#
# ``LibraryScreen.refresh`` is the hook: the screen already owns that
# override (it is where the Notes recompose state is captured), so the media
# capture/restore pair rides the same seam, gated on ``recompose=True`` plus
# Media being the active destination.
# ---------------------------------------------------------------------------


async def _arrow_to_row_1(screen, pilot) -> None:
    """Arrow off the entry row, the way a keyboard user reaches row 1.

    Entering the list ARMS ``_library_pending_list_entry_focus``, which
    re-requests row 0 on every recompose while live and which the restore
    seam defers to by design. A real keystroke disarms it (``on_key``), so
    this is what "the user chose this row" looks like -- and what makes the
    background recompose's focus loss visible rather than masked by the
    arm's own re-request.
    """
    await _wait_for_condition(
        pilot,
        lambda: _focused_id(screen) == "library-media-row-0",
        message="The list-entry arm never focused row 0.",
    )
    await pilot.press("down")
    await pilot.pause()
    assert _focused_id(screen) == "library-media-row-1", screen.focused
    assert screen._library_pending_list_entry_focus is False


async def _background_whole_screen_recompose(screen, pilot) -> None:
    """Recompose the whole screen from a worker thread, as the screen does.

    The real shape (``library_screen.py``'s background workers): a threaded
    worker marshals back with ``call_from_thread`` and the marshaled call
    ends in ``self.refresh(recompose=True)``.
    """
    done = threading.Event()

    def _worker() -> None:
        try:
            screen.app.call_from_thread(screen.refresh, recompose=True)
        finally:
            done.set()

    screen.run_worker(
        _worker, thread=True, group="test-background-whole-screen-recompose"
    )
    await _wait_for_condition(
        pilot,
        done.is_set,
        message="The background whole-screen recompose never ran.",
    )
    await _settle(pilot)


@pytest.mark.parametrize("size", [(235, 52), (100, 30)])
@pytest.mark.asyncio
async def test_background_whole_screen_recompose_keeps_reader_content_focus(size):
    """task-31567 (Qodo 2): a background refresh leaves focus on the content."""
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = await _open_media_list(host, pilot)
        await _load_row_0(screen, service, pilot)
        await _settle(pilot)

        screen.query_one("#library-media-viewer-content").focus()
        await pilot.pause()
        assert _focused_id(screen) == "library-media-viewer-content"

        await _background_whole_screen_recompose(screen, pilot)

        assert screen.focused is not None, "Background recompose dropped focus."
        assert _focused_id(screen) not in _MEDIA_GRIP_IDS, screen.focused
        assert _focused_id(screen) == "library-media-viewer-content", screen.focused
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.parametrize("size", [(235, 52), (100, 30)])
@pytest.mark.asyncio
async def test_background_whole_screen_recompose_keeps_row_focus(size):
    """task-31567 (Qodo 2): the same for a focused media row."""
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = await _open_media_list(host, pilot)
        await _arrow_to_row_1(screen, pilot)

        await _background_whole_screen_recompose(screen, pilot)

        assert screen.focused is not None, "Background recompose dropped focus."
        assert _focused_id(screen) not in _MEDIA_GRIP_IDS, screen.focused
        assert _focused_id(screen) == "library-media-row-1", screen.focused
        restored = screen.query_one("#library-media-row-1", Button)
        assert _row_is_painted_focused(host, restored), _painted_cells(
            host, restored.region
        )
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.parametrize("size", [(235, 52), (100, 30)])
@pytest.mark.asyncio
async def test_canvas_sync_failure_fallback_restores_media_focus(size):
    """task-31567 (Qodo 2): the fallback clears its queued follow-up first.

    ``_sync_library_canvas``'s except branch calls
    ``queue_after_recompose(None)`` -- deliberately dropping the media
    restore it queued moments earlier -- and then does a bare whole-screen
    ``refresh(recompose=True)``. Only the screen-level hook can cover it.
    """
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = await _open_media_list(host, pilot)
        await _arrow_to_row_1(screen, pilot)

        canvas = screen.query_one("#library-media-canvas")

        def _boom(*_args, **_kwargs):
            raise RuntimeError("forced targeted media sync failure")

        canvas.sync_state = _boom
        assert _sync_library_canvas(screen, "media") is False
        await _settle(pilot)

        assert screen.focused is not None, "The fallback recompose dropped focus."
        assert _focused_id(screen) not in _MEDIA_GRIP_IDS, screen.focused
        assert _focused_id(screen) == "library-media-row-1", screen.focused
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.parametrize("size", [(235, 52), (100, 30)])
@pytest.mark.asyncio
async def test_explicit_target_still_wins_over_the_screen_level_restore(size):
    """task-31567 (Qodo 2): an explicit follow-up beats the screen-level seam.

    Same contract the canvas-scoped seam already keeps -- this is the
    ``then=`` shape ``_sync_library_canvas``'s screen fallback uses.
    """
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = await _open_media_list(host, pilot)
        await _arrow_to_row_1(screen, pilot)

        def _explicit() -> None:
            screen.query_one("#library-media-row-2", Button).focus()

        screen.refresh(recompose=True)
        screen.call_after_refresh(_explicit)
        await _settle(pilot)

        assert _focused_id(screen) == "library-media-row-2", screen.focused
        for media_id in tuple(service.detail_release):
            service.release(media_id)


@pytest.mark.asyncio
async def test_screen_refresh_without_recompose_moves_no_focus():
    """task-31567 (Qodo 2): the hook is gated on ``recompose`` only.

    A plain repaint is the hot path -- it must not capture, restore, or
    queue anything.
    """
    app, service = _flow_app(count=3)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _arrow_to_row_1(screen, pilot)

        moves: list[str] = []
        original_set_focus = screen.set_focus

        def counting_set_focus(_self, widget, scroll_visible=True):
            moves.append(str(getattr(widget, "id", widget)))
            return original_set_focus(widget, scroll_visible=scroll_visible)

        screen.set_focus = MethodType(counting_set_focus, screen)
        try:
            screen.refresh()
            await _settle(pilot)
        finally:
            del screen.set_focus

        assert moves == [], moves
        assert _focused_id(screen) == "library-media-row-1", screen.focused
        for media_id in tuple(service.detail_release):
            service.release(media_id)


# ---------------------------------------------------------------------------
# task-31635 (critique #5 items 1, 5, 13): Find copy, Find control gating, and
# the reason the Rendered|Raw toggle is absent on a non-Markdown text item.
# ---------------------------------------------------------------------------

_FIND_COPY_CONTENT = (
    "budget line one\nordinary text\nbudget line two\nmore text\nbudget line three\n"
)


def _article_host():
    """Two plain ``article`` items (no Markdown syntax) with 3 match lines."""
    app = _build_media_test_app()
    items = [
        {
            "id": f"media-{index}",
            "title": f"Budget review {index}",
            "type": "article",
            "last_modified": f"2026-07-0{index}T10:00:00Z",
            "content": _FIND_COPY_CONTENT,
            "version": 1,
        }
        for index in (1, 2)
    ]
    _seed_conversations(app, _two_conversations(), media=items)
    return LibraryProductionCSSHarness(app)


async def _open_article_reader(host, pilot):
    """Open the first article row's Reader and wait for its detail to settle."""
    screen = await _open_media_list(host, pilot)
    screen.query_one("#library-media-row-0", Button).press()
    await _wait_for_condition(
        pilot,
        lambda: (
            screen._media_state.reader_session.pending_request is None
            and screen._media_state.reader_session.loaded_id is not None
        ),
        message="Reader detail never settled.",
    )
    await pilot.pause()
    return screen


@pytest.mark.asyncio
async def test_find_counter_reads_match_n_of_m_without_the_trailing_noun():
    """task-31635 (critique #5 item 1): "Match 1 of 3", not "of 3 matches".

    The old copy said "matches" twice over -- "Match 1 of 3 matches" -- and
    the redundant noun is what pushed the count off the narrow Find row.
    """
    host = _article_host()
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_article_reader(host, pilot)
        await _submit_content_search_query(screen, pilot, "budget")

        status = screen.query_one("#library-media-content-search-status", Static)
        assert str(status.content) == "Match 1 of 3", status.content

        screen.query_one("#library-media-content-search-next", Button).press()
        await pilot.pause()
        await pilot.pause()
        status = screen.query_one("#library-media-content-search-status", Static)
        assert str(status.content) == "Match 2 of 3", status.content


@pytest.mark.asyncio
async def test_find_prev_next_are_disabled_and_marked_with_no_matches():
    """task-31635 (critique #5 item 5): 0 matches gates Prev/Next.

    Both controls used to stay live and arrowed on a query with nothing to
    walk, so pressing them was a silent no-op. They now carry the Library's
    non-colour disabled marker ("○ Prev" / "○ Next") and are disabled --
    the same convention the Media pager's "○ Previous" / "○ Next" uses.
    """
    host = _article_host()
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_article_reader(host, pilot)
        await _submit_content_search_query(screen, pilot, "budget")

        previous = screen.query_one("#library-media-content-search-prev", Button)
        following = screen.query_one("#library-media-content-search-next", Button)
        assert (str(previous.label), previous.disabled) == ("◀ Prev", False)
        assert (str(following.label), following.disabled) == ("Next ▶", False)

        await _submit_content_search_query(screen, pilot, "nothing-here-at-all")
        previous = screen.query_one("#library-media-content-search-prev", Button)
        following = screen.query_one("#library-media-content-search-next", Button)
        assert (str(previous.label), previous.disabled) == ("○ Prev", True)
        assert (str(following.label), following.disabled) == ("○ Next", True)

        # And back again -- the gate follows the live match count, so a
        # second query with matches restores both controls.
        await _submit_content_search_query(screen, pilot, "budget")
        previous = screen.query_one("#library-media-content-search-prev", Button)
        following = screen.query_one("#library-media-content-search-next", Button)
        assert (str(previous.label), previous.disabled) == ("◀ Prev", False)
        assert (str(following.label), following.disabled) == ("Next ▶", False)


@pytest.mark.asyncio
async def test_gating_a_focused_next_hands_focus_to_the_search_box():
    """task-31635 fix round 1: gating Prev/Next never strands screen focus.

    Textual BLURS a focused widget when it is disabled, so disabling Next
    while the user stands on it leaves ``screen.focused`` on NOTHING -- the
    task-28002 keyboard deadlock, where every Escape gate reads
    ``self.focused``.

    Driven through the widget's own in-place seam (``sync_query_state``)
    rather than through a submit: every screen path that reaches a zero-match
    state today focuses the Input on its way (typing into it, or a traversal
    that recomposes the whole viewer), so a submit-driven test passes with or
    without the guard and pins nothing. The invariant belongs to the widget
    -- it must not disable a focused control and leave focus nowhere,
    whichever caller drives it.
    """
    host = _article_host()
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_article_reader(host, pilot)
        await _submit_content_search_query(screen, pilot, "budget")

        controls = screen.query_one("#library-media-content-search-controls")
        following = screen.query_one("#library-media-content-search-next", Button)
        following.focus()
        await pilot.pause()
        assert screen.focused is following

        controls.sync_query_state(
            is_markdown=False,
            query="nothing-here-at-all",
            matches=(),
            match_index=0,
        )
        await pilot.pause()

        assert (str(following.label), following.disabled) == ("○ Next", True)
        assert screen.focused is screen.query_one(
            "#library-media-content-search", Input
        ), screen.focused


@pytest.mark.asyncio
async def test_non_markdown_article_says_why_the_rendered_toggle_is_absent():
    """task-31635 (critique #5 item 13): the empty toggle slot names itself.

    A non-Markdown ``article``/``document`` simply dropped the
    Rendered|Raw strip, so the reader of a plain article had no way to
    know whether a rendered view existed at all. The note answers that --
    text only, no control. task-32068 moved it into Info, where a fact
    about the item belongs, instead of banner-ing every read.
    """
    host = _article_host()
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_article_reader(host, pilot)

        viewer = screen.query_one("#library-media-viewer")
        assert viewer.viewer.media_type == "article"
        assert not viewer.viewer.is_markdown

        screen.query_one("#library-media-reader-select-info", Button).press()
        await pilot.pause()
        note = screen.query_one("#library-media-content-mode-note", Static)
        assert str(note.content) == RENDERED_VIEW_NOTE
        # Text only: the slot gains no control.
        assert not screen.query("#library-media-content-mode-rendered")
        assert not screen.query("#library-media-content-mode-raw")


# ---------------------------------------------------------------------------
# task-31958: the Rendered-view note covers ANY non-Markdown item that has
# content -- not just article/document -- and never paints above an item with
# no stored content, where it would explain nothing.
# ---------------------------------------------------------------------------


def _typed_host(media_type: str, content: str):
    """Two media items of ``media_type``, each carrying exactly ``content``.

    Two, because ``_open_media_list`` waits for the second rendered row.
    """
    app = _build_media_test_app()
    items = [
        {
            "id": f"media-{index}",
            "title": f"Budget review {index}",
            "type": media_type,
            "last_modified": f"2026-07-0{index}T10:00:00Z",
            "content": content,
            "version": 1,
        }
        for index in (1, 2)
    ]
    _seed_conversations(app, _two_conversations(), media=items)
    return LibraryProductionCSSHarness(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("media_type", ["plaintext", "video"])
async def test_any_non_markdown_item_with_content_says_why_rendered_is_absent(
    media_type: str,
):
    """task-31958 AC#1/AC#3: the note is not gated on the media type.

    A ``plaintext``/``video`` item whose content fails the Markdown sniff
    got the same silent blank slot the note was written to replace.
    Painted, because the whole point is what the reader sees. task-32068:
    the slot is the Info tab's, not the reading surface's.
    """
    host = _typed_host(media_type, _FIND_COPY_CONTENT)
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_article_reader(host, pilot)

        viewer = screen.query_one("#library-media-viewer")
        assert viewer.viewer.media_type == media_type
        assert not viewer.viewer.is_markdown

        # TASK-41127: the tab and its note mount, lay out and paint over
        # several frames; one pause read an empty region under load. Wait for
        # the live tab, then for the note to reach the glass.
        (
            await _wait_for_selector(
                screen, pilot, "#library-media-reader-select-info"
            )
        ).press()

        def painted_note() -> str:
            # "" while the note is not mounted: the failure message reads
            # this too, after the wait gave up, and must not raise NoMatches.
            notes = screen.query("#library-media-content-mode-note")
            return _painted_text(host, notes.first().region) if notes else ""

        # Type-neutral copy (batch-3 review ruling 1): it says why THIS item
        # has no rendered view, not which types one is for -- the old
        # spelling told a transcript reader rendering was "for transcripts".
        await _wait_for_condition(
            pilot,
            lambda: (
                "No Markdown formatting to render — showing the stored text"
                in painted_note()
            ),
            message=lambda: f"Rendered-view note never painted: {painted_note()!r}",
        )
        # Text only: the slot gains no control.
        assert not screen.query("#library-media-content-mode-rendered")
        assert not screen.query("#library-media-content-mode-raw")


@pytest.mark.asyncio
async def test_empty_item_paints_no_stored_content_and_no_rendered_view_note():
    """task-31958 AC#2/AC#3: nothing to render, nothing to explain.

    An item with no stored content already says so ("No stored content.");
    the note above it claimed a rendered view was withheld for a formatting
    reason, when there is no content at all.
    """
    host = _typed_host("article", "")
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_article_reader(host, pilot)

        viewer = screen.query_one("#library-media-viewer")
        assert not viewer.viewer.has_content
        body = screen.query_one("#library-media-viewer-content")
        assert "No stored content." in _painted_text(host, body.region)

        assert not screen.query("#library-media-content-mode-note")
        assert RENDERED_VIEW_NOTE not in _painted_text(host, viewer.region)
