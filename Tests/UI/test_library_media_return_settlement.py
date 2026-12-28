"""Media adaptive-stage presentation regressions for return settlement."""

from __future__ import annotations

import dataclasses
from functools import partial
from types import SimpleNamespace
from typing import get_type_hints

import pytest
from textual import events, on
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.geometry import Size
from textual.widget import Widget
from textual.widgets import Button

from Tests.UI.test_library_media_side_by_side import (
    COMPACT_SCROLL_SIZE,
    _build_media_test_app,
    _many_media_items,
    _open_media_list,
    _open_scrolled_compact_media_viewer,
)
from Tests.UI.test_library_media_trash import _wait_for_first_media_page
from Tests.UI.test_library_prompts_canvas import _FakePromptScopeServiceWithList
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _seed_conversations,
    _two_conversations,
    _two_media_items,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.UI.Screens import library_screen as library_screen_module
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Widgets.Library import (
    library_media_canvas as library_media_canvas_module,
)
from tldw_chatbook.Widgets.Library.library_browse_reader_shell import (
    LibraryBrowseReaderShell,
    MediaShellResized,
)


def _media_canvas(screen) -> Widget:
    """The mounted Media canvas -- receiver of the row-geometry message.

    Phase C task 3 moved ``_handle_library_media_row_geometry_changed`` onto
    ``LibraryMediaCanvas``, because ``LibraryMediaRowGeometryChanged`` is
    posted by the canvas's own ``LibraryMediaRowScroll``. Tests that
    hand-post that message must address the canvas: a post to the screen
    would now be handled by nobody, which turns every negative assertion in
    this file into a vacuous pass.
    """
    return screen.query_one("#library-media-canvas", Widget)


#: A scroll offset deep in the wide row list and reachable at BOTH sizes these
#: return tests use. task-31633 made a wide item two painted rows instead of
#: three, so a 20-row page's virtual height fell from 60 to 40 and the old
#: literal ``y=42`` is now past the end everywhere (max_scroll_y is 37 at
#: 100x20 and 33 at 80x24) -- it clamps, which is a different settlement
#: outcome rather than a deeper scroll.
DEEP_ROW_SCROLL_Y = 28

#: The offset ``_open_scrolled_compact_media_viewer`` leaves the compact row
#: list at when it scrolls row 15 into view at ``COMPACT_SCROLL_SIZE``. It was
#: 42 while a wide item painted three rows; task-31633 made it two, so the same
#: row now sits shallower. Measured, not derived -- the helper returns the real
#: offset and the tests below compare against that; this constant keeps the
#: absolute number pinned so a silent clamp cannot pass as a deep scroll.
COMPACT_ROW_SCROLL_Y = 29


def _timer_deadline_body(timer) -> partial:
    """The callable a Textual timer dispatches, to run it at a chosen moment.

    ``set_timer`` stores ``partial(call_next, callback)``: calling the stored
    callback only queues ``callback`` behind whatever the pump already holds,
    so the moment it runs is not the caller's to pick.
    """
    dispatch = timer._callback
    assert isinstance(dispatch, partial), dispatch
    assert getattr(dispatch.func, "__name__", None) == "call_next", dispatch
    (body,) = dispatch.args
    assert isinstance(body, partial), body
    return body


def _park_row_scroll(owner) -> tuple[int, int]:
    """Park the wide row scroller deep in the list and return its offset."""
    owner.scroll_to(
        y=DEEP_ROW_SCROLL_Y, animate=False, force=True, immediate=True
    )
    offset = (int(owner.scroll_x), int(owner.scroll_y))
    assert offset == (0, DEEP_ROW_SCROLL_Y), offset
    return offset


async def _open_compact_media(host, pilot) -> LibraryScreen:
    """Enter Media after selecting the compact presentation contract."""
    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    screen._notes_state.compact = True
    screen.query_one("#library-row-browse-media").press()
    await _wait_for_selector(screen, pilot, ".library-media-route")
    return screen


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_first_frame_media_stage_projects_adaptive_compact_without_legacy_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_two_media_items())
    screen = LibraryScreen(app)
    monkeypatch.setattr(
        screen._media_controller,
        "_reconcile_library_media_stage_presentation",
        lambda: False,
    )
    monkeypatch.setattr(screen, "_apply_library_notes_stage_visibility", lambda: None)
    host = LibraryProductionCSSHarness(app, screen=screen)

    async with host.run_test(size=(170, 48)) as pilot:
        screen = await _open_compact_media(host, pilot)
        stage = screen.query_one("#library-shell-grid", Horizontal)

        assert stage.has_class("library-adaptive-compact")
        assert not stage.has_class("library-notes-compact")


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_same_size_recompose_projects_media_stage_without_reconciliation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_two_media_items())
    screen = LibraryScreen(app)
    monkeypatch.setattr(
        screen._media_controller,
        "_reconcile_library_media_stage_presentation",
        lambda: False,
    )
    monkeypatch.setattr(screen, "_apply_library_notes_stage_visibility", lambda: None)
    host = LibraryProductionCSSHarness(app, screen=screen)

    async with host.run_test(size=(170, 48)) as pilot:
        screen = await _open_compact_media(host, pilot)
        previous_stage = screen.query_one("#library-shell-grid", Horizontal)

        await screen.recompose()
        replacement_stage = screen.query_one("#library-shell-grid", Horizontal)

        assert replacement_stage is not previous_stage
        assert replacement_stage.has_class("library-adaptive-compact")
        assert not replacement_stage.has_class("library-notes-compact")


@pytest.mark.asyncio
async def test_media_shell_lifecycle_reconciles_current_stage_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_two_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=(170, 48)) as pilot:
        screen = await _open_compact_media(host, pilot)
        stage = screen.query_one("#library-shell-grid", Horizontal)
        shell = screen.query_one(".library-media-route", LibraryBrowseReaderShell)
        stage.set_class(True, "library-notes-compact")
        stage.set_class(False, "library-adaptive-compact")

        layout_refreshes: list[bool] = []
        refresh = screen.refresh

        def count_layout_refresh(*args, **kwargs):
            layout_refreshes.append(bool(kwargs.get("layout", False)))
            return refresh(*args, **kwargs)

        monkeypatch.setattr(screen, "refresh", count_layout_refresh)

        assert shell.post_message(MediaShellResized())
        await pilot.pause()

        assert screen.query_one("#library-shell-grid", Horizontal) is stage
        assert stage.has_class("library-adaptive-compact")
        assert not stage.has_class("library-notes-compact")
        assert layout_refreshes == [True]

        assert shell.post_message(MediaShellResized())
        await pilot.pause()

        assert layout_refreshes == [True]


def _require_return_protocol():
    """Return the wished-for Task 2 protocol or fail as an intentional RED."""
    receipt_type = getattr(
        library_screen_module,
        "_LibraryMediaReturnReceipt",
        None,
    )
    settlement_type = getattr(
        library_screen_module,
        "_LibraryMediaReturnSettlement",
        None,
    )
    row_scroll_type = getattr(
        library_media_canvas_module,
        "LibraryMediaRowScroll",
        None,
    )
    geometry_type = getattr(
        library_media_canvas_module,
        "LibraryMediaRowGeometry",
        None,
    )
    geometry_message_type = getattr(
        library_media_canvas_module,
        "LibraryMediaRowGeometryChanged",
        None,
    )
    assert receipt_type is not None, "Task 2 return receipt is not implemented"
    assert settlement_type is not None, "Task 2 settlement request is not implemented"
    assert row_scroll_type is not None, "Task 2 row-scroll owner is not implemented"
    assert geometry_type is not None, "Task 2 geometry value is not implemented"
    assert geometry_message_type is not None, "Task 2 geometry message is not implemented"
    return (
        receipt_type,
        settlement_type,
        row_scroll_type,
        geometry_type,
        geometry_message_type,
    )


def _require_terminal_outcome_type():
    """Return Task 3's transient terminal-outcome alias or fail RED."""
    outcome_type = getattr(
        library_screen_module,
        "_LibraryMediaSettlementOutcome",
        None,
    )
    assert outcome_type is not None, "Task 3 settlement outcomes are not implemented"
    return outcome_type


def test_settlement_request_uses_concrete_current_tree_types() -> None:
    _, settlement_type, *_ = _require_return_protocol()

    annotations = get_type_hints(settlement_type)

    assert annotations["route_identity"] == tuple[object, ...]
    assert annotations["shell_identity"] is int
    assert annotations["items_host_identity"] is int
    assert annotations["owner_identity"] is int


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_viewer_return_capture_is_frozen_receipt_from_normal_media(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receipt_type, *_ = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _wait_for_selector(screen, pilot, "#library-media-row-15")
        content_signature = screen._media_controller._library_media_content_signature()
        layout_signature = screen._media_controller._library_media_layout_signature()
        assert content_signature == (
            screen._library_media_browse_controller.applied_scope,
            tuple(
                str(item["id"])
                for item in screen._library_media_browse_controller.retained_items
            ),
        )
        # task-31979: the signature is derived from the canonical item-open
        # reader width, not the live tracker's, so the empty-reader list
        # widening does not read as a layout change across list<->viewer.
        canonical_reader_width = library_screen_module.resolve_media_reader_layout(
            int(screen.size.width),
            screen._media_state.reader_preferences,
        ).reader_width
        assert layout_signature == (
            int(screen.size.width),
            int(screen.size.height),
            screen._notes_state.compact,
            screen._media_state.reader_preferences,
            library_screen_module.resolve_media_reader_layout(
                canonical_reader_width,
                screen._media_state.reader_preferences,
            ),
        )

        capture_views: list[tuple[str, str]] = []
        real_content_signature = screen._media_controller._library_media_content_signature
        real_layout_signature = screen._media_controller._library_media_layout_signature

        def capture_content_signature() -> tuple[object, ...]:
            capture_views.append(("content", screen._media_state.view))
            return real_content_signature()

        def capture_layout_signature() -> tuple[object, ...]:
            capture_views.append(("layout", screen._media_state.view))
            return real_layout_signature()

        monkeypatch.setattr(
            screen._media_controller,
            "_library_media_content_signature",
            capture_content_signature,
        )
        monkeypatch.setattr(
            screen._media_controller,
            "_library_media_layout_signature",
            capture_layout_signature,
        )
        row = screen.query_one("#library-media-row-15", Button)
        screen._media_controller._open_library_media_viewer(str(row.media_id))

        receipt = screen._media_state.viewer_return
        assert type(receipt) is receipt_type
        assert receipt.stable_id == row.media_id
        assert receipt.content_signature == content_signature
        assert receipt.layout_signature == layout_signature
        assert receipt.final_focus_policy == "row"
        assert receipt.final_focus_identity is None
        assert capture_views == [("content", "list"), ("layout", "list")]
        with pytest.raises(dataclasses.FrozenInstanceError):
            receipt.stable_id = "replacement"


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_trash_return_capture_is_frozen_control_receipt_from_normal_media(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receipt_type, *_ = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _wait_for_first_media_page(screen, pilot)
        trash_button = screen.query_one("#library-media-trash-open", Button)
        trash_button.focus()
        content_signature = screen._media_controller._library_media_content_signature()
        layout_signature = screen._media_controller._library_media_layout_signature()
        capture_views: list[str] = []
        real_content_signature = screen._media_controller._library_media_content_signature
        real_layout_signature = screen._media_controller._library_media_layout_signature

        def capture_content_signature() -> tuple[object, ...]:
            capture_views.append(screen._media_state.view)
            return real_content_signature()

        def capture_layout_signature() -> tuple[object, ...]:
            capture_views.append(screen._media_state.view)
            return real_layout_signature()

        monkeypatch.setattr(
            screen._media_controller,
            "_library_media_content_signature",
            capture_content_signature,
        )
        monkeypatch.setattr(
            screen._media_controller,
            "_library_media_layout_signature",
            capture_layout_signature,
        )
        trash_button.press()
        await _wait_for_selector(screen, pilot, "#library-media-trash-canvas")

        receipt = screen._media_state.trash_return
        assert type(receipt) is receipt_type
        assert receipt.content_signature == content_signature
        assert receipt.layout_signature == layout_signature
        assert receipt.final_focus_policy == "control"
        assert receipt.final_focus_identity == "library-media-trash-open"
        assert capture_views == ["list", "list"]


@pytest.mark.asyncio
async def test_media_row_geometry_publishes_distinct_resize_payloads() -> None:
    (
        _,
        _,
        row_scroll_type,
        geometry_type,
        geometry_message_type,
    ) = _require_return_protocol()

    class GeometryHarness(App[None]):
        messages: list[object]

        def __init__(self) -> None:
            super().__init__()
            self.messages = []

        def compose(self) -> ComposeResult:
            yield row_scroll_type(id="geometry-owner")

        @on(geometry_message_type)
        def capture_geometry(self, message) -> None:
            message.stop()
            self.messages.append(message)

    app = GeometryHarness()
    async with app.run_test(size=(40, 12)) as pilot:
        owner = app.query_one("#geometry-owner", row_scroll_type)
        app.messages.clear()
        initial_revision = (
            owner.latest_geometry.revision
            if owner.latest_geometry is not None
            else 0
        )
        first_event = events.Resize(
            Size(17, 5),
            Size(17, 11),
            Size(19, 7),
        )
        owner.on_resize(first_event)
        owner.on_resize(first_event)
        owner.on_resize(
            events.Resize(
                Size(18, 5),
                Size(18, 13),
                Size(20, 7),
            )
        )
        await pilot.pause()

        assert len(app.messages) == 2
        first, second = app.messages
        assert type(first) is geometry_message_type
        assert first.owner is owner
        assert first.geometry == geometry_type(
            revision=initial_revision + 1,
            size=Size(17, 5),
            virtual_size=Size(17, 11),
            container_size=Size(19, 7),
        )
        assert type(second) is geometry_message_type
        assert second.owner is owner
        assert second.geometry.revision == initial_revision + 2
        assert second.geometry.size == Size(18, 5)
        assert second.geometry.virtual_size == Size(18, 13)
        assert second.geometry.container_size == Size(20, 7)
        assert owner.latest_geometry is second.geometry


@pytest.mark.asyncio
async def test_viewer_return_waits_for_geometry_then_scrolls_before_row_focus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        _,
        settlement_type,
        row_scroll_type,
        _,
        geometry_message_type,
    ) = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, media_id, scroll_offset = await _open_scrolled_compact_media_viewer(
            host,
            pilot,
        )
        assert scroll_offset == (0, COMPACT_ROW_SCROLL_Y)
        real_on_resize = row_scroll_type.on_resize
        monkeypatch.setattr(row_scroll_type, "on_resize", lambda _owner, _event: None)

        screen.query_one("#library-media-back", Button).press()
        await _wait_for_selector(screen, pilot, "#library-media-row-scroll")
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.return_settlement is not None,
            message="Viewer return never armed an immutable settlement request.",
        )
        owner = screen.query_one("#library-media-row-scroll", row_scroll_type)
        request = screen._media_state.return_settlement
        assert type(request) is settlement_type
        assert request.owner_identity == id(owner)
        assert getattr(screen.focused, "media_id", None) != media_id
        assert screen._media_state.last_exact_settlement is None

        focus_observations: list[tuple[int, int]] = []
        real_set_focus = screen.set_focus

        def observe_final_focus(widget, *args, **kwargs):
            if getattr(widget, "media_id", None) == media_id:
                focus_observations.append(
                    (int(owner.scroll_x), int(owner.scroll_y))
                )
            return real_set_focus(widget, *args, **kwargs)

        monkeypatch.setattr(screen, "set_focus", observe_final_focus)
        monkeypatch.setattr(row_scroll_type, "on_resize", real_on_resize)
        owner.on_resize(
            events.Resize(owner.size, owner.virtual_size, owner.container_size)
        )
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_exact_settlement is not None,
            message="Current-owner geometry did not settle the viewer return.",
        )

        assert (int(owner.scroll_x), int(owner.scroll_y)) == scroll_offset
        assert getattr(screen.focused, "media_id", None) == media_id
        assert focus_observations == [scroll_offset]
        settled_request, settled_revision = (
            screen._media_state.last_exact_settlement
        )
        assert settled_request.request_id == request.request_id
        assert settled_request.owner_identity == id(owner)
        assert settled_revision == owner.latest_geometry.revision
        assert screen._media_state.return_settlement is None

        duplicate = geometry_message_type(owner, owner.latest_geometry)
        assert screen.post_message(duplicate)
        await pilot.pause()
        assert screen._media_state.last_exact_settlement == (
            settled_request,
            settled_revision,
        )
        assert focus_observations == [scroll_offset]
        assert (int(owner.scroll_x), int(owner.scroll_y)) == scroll_offset

        screen._disarm_library_list_entry_focus()
        assert screen._media_state.last_exact_settlement is None


@pytest.mark.asyncio
async def test_authoritative_recompose_rearms_before_replacement_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, settlement_type, row_scroll_type, _, _ = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, media_id, scroll_offset = await _open_scrolled_compact_media_viewer(
            host,
            pilot,
        )
        screen.query_one("#library-media-back", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_exact_settlement is not None,
            message="Initial viewer return did not settle from owner geometry.",
        )
        initial_owner = screen.query_one(
            "#library-media-row-scroll",
            row_scroll_type,
        )
        initial_request = screen._media_state.last_exact_settlement[0]

        real_on_resize = row_scroll_type.on_resize
        monkeypatch.setattr(row_scroll_type, "on_resize", lambda _owner, _event: None)
        screen.refresh(recompose=True)
        await _wait_for_condition(
            pilot,
            lambda: bool(screen.query("#library-media-row-scroll"))
            and screen.query_one("#library-media-row-scroll", row_scroll_type)
            is not initial_owner,
            message="Authoritative recompose did not replace the Media owner.",
        )
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.return_settlement is not None,
            message="Replacement owner never received fresh settlement authority.",
        )
        owner = screen.query_one("#library-media-row-scroll", row_scroll_type)
        request = screen._media_state.return_settlement
        assert type(request) is settlement_type
        assert request.request_id > initial_request.request_id
        assert request.owner_identity == id(owner)
        assert owner.latest_geometry is None
        assert getattr(screen.focused, "media_id", None) != media_id

        monkeypatch.setattr(row_scroll_type, "on_resize", real_on_resize)
        owner.on_resize(
            events.Resize(owner.size, owner.virtual_size, owner.container_size)
        )
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_exact_settlement is not None
            and screen._media_state.last_exact_settlement[0].request_id
            == request.request_id,
            message="Replacement-owner geometry did not settle the return.",
        )

        assert (
            (int(owner.scroll_x), int(owner.scroll_y))
            == scroll_offset
            == (0, COMPACT_ROW_SCROLL_Y)
        )
        assert getattr(screen.focused, "media_id", None) == media_id


@pytest.mark.asyncio
async def test_post_exact_responsive_revision_renews_after_focus_guard_drains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The settled focus target owns one real breakpoint-crossing renewal."""
    _, settlement_type, row_scroll_type, _, _ = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, media_id, _scroll_offset = await _open_scrolled_compact_media_viewer(
            host,
            pilot,
        )
        screen.query_one("#library-media-back", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_settlement_outcome is not None
            and screen._media_state.last_settlement_outcome[1] == "exact-settled",
            message="Initial exact Media return never settled.",
        )
        initial_request = screen._media_state.last_exact_settlement
        assert initial_request is not None
        initial_request_id = initial_request[0].request_id
        settled_target = screen.focused
        assert getattr(settled_target, "media_id", None) == media_id
        await _wait_for_condition(
            pilot,
            lambda: screen._library_notes_programmatic_focus_target is None,
            message="Queued programmatic focus guard did not drain.",
        )
        assert screen.focused is settled_target

        owner = screen.query_one("#library-media-row-scroll", row_scroll_type)
        real_on_resize = row_scroll_type.on_resize
        monkeypatch.setattr(row_scroll_type, "on_resize", lambda _owner, _event: None)
        await pilot.resize_terminal(170, 48)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.return_settlement is not None
            and screen._media_state.return_settlement.request_id
            > initial_request_id,
            message=lambda: (
                "Responsive revision did not renew exact settlement authority: "
                f"focus={screen.focused!r}, "
                f"guard={screen._library_notes_programmatic_focus_target!r}, "
                f"request={screen._media_state.return_settlement!r}, "
                f"outcome={screen._media_state.last_settlement_outcome!r}"
            ),
        )
        request = screen._media_state.return_settlement
        assert type(request) is settlement_type
        assert request.request_id > initial_request_id
        assert request.content_signature == screen._library_media_content_signature()
        assert request.layout_signature == screen._library_media_layout_signature()
        assert screen._media_state.last_exact_settlement is None
        assert screen._media_state.last_settlement_attempt is None
        assert screen._media_state.last_settlement_outcome is None
        assert screen.focused is settled_target

        current_owner = screen.query_one("#library-media-row-scroll", row_scroll_type)
        assert current_owner is owner
        monkeypatch.setattr(row_scroll_type, "on_resize", real_on_resize)
        real_on_resize(
            current_owner,
            events.Resize(
                current_owner.size,
                current_owner.virtual_size,
                current_owner.container_size,
            ),
        )
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_settlement_outcome is not None,
            message="Current responsive geometry did not settle fresh authority.",
        )

        assert screen._media_state.last_settlement_outcome == (
            request.request_id,
            "clamped-after-revision",
            current_owner.latest_geometry.revision,
        )
        assert screen._media_state.last_exact_settlement is None
        assert screen._media_state.return_settlement is None
        assert screen._library_pending_list_entry_focus is False
        assert getattr(screen.focused, "media_id", None) == media_id


async def _open_pending_viewer_return(
    host,
    pilot,
    monkeypatch: pytest.MonkeyPatch,
    row_scroll_type,
):
    """Return a viewer Back request whose replacement owner has no geometry."""
    screen, media_id, scroll_offset = await _open_scrolled_compact_media_viewer(
        host,
        pilot,
    )
    real_on_resize = row_scroll_type.on_resize
    monkeypatch.setattr(row_scroll_type, "on_resize", lambda _owner, _event: None)
    screen.query_one("#library-media-back", Button).press()
    await _wait_for_selector(screen, pilot, "#library-media-row-scroll")
    await _wait_for_condition(
        pilot,
        lambda: screen._media_state.return_settlement is not None,
        message="Viewer return never armed without geometry.",
    )
    owner = screen.query_one("#library-media-row-scroll", row_scroll_type)
    assert owner.latest_geometry is None
    return screen, owner, media_id, scroll_offset, real_on_resize


def _hold_next_owner_geometry(
    monkeypatch: pytest.MonkeyPatch,
    owner,
    row_scroll_type,
    geometry_message_type,
    real_on_resize,
):
    """Produce concrete owner geometry without delivering its custom message."""
    held: list[object] = []
    real_post_message = owner.post_message

    def hold_geometry(message) -> bool:
        if type(message) is geometry_message_type:
            held.append(message)
            return True
        return real_post_message(message)

    monkeypatch.setattr(owner, "post_message", hold_geometry)
    monkeypatch.setattr(row_scroll_type, "on_resize", real_on_resize)
    real_on_resize(
        owner,
        events.Resize(owner.size, owner.virtual_size, owner.container_size),
    )
    assert len(held) == 1
    assert owner.latest_geometry is held[0].geometry
    return held[0]


async def _mount_media_canvas_with_retained_owner(
    parent: Widget,
    canvas: Widget,
    owner: Widget,
    retained_rows: tuple[Widget, ...],
    row_scroll_type,
) -> None:
    """Remount a canvas but reparent its original row-scroll owner."""
    await parent.mount(canvas)
    generated_owner = canvas.query_one("#library-media-row-scroll", row_scroll_type)
    assert generated_owner is not owner
    generated_parent = generated_owner.parent
    assert generated_parent is not None
    await generated_owner.remove()
    await generated_parent.mount(owner)
    for row in retained_rows:
        await owner.mount(row)


@pytest.mark.asyncio
async def test_failed_geometry_commit_rolls_back_and_same_revision_is_one_shot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, row_scroll_type, _, geometry_message_type = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, owner, media_id, scroll_offset, real_on_resize = (
            await _open_pending_viewer_return(
                host,
                pilot,
                monkeypatch,
                row_scroll_type,
            )
        )
        geometry = _hold_next_owner_geometry(
            monkeypatch,
            owner,
            row_scroll_type,
            geometry_message_type,
            real_on_resize,
        )
        target = next(
            row
            for row in screen.query(".library-media-row")
            if str(getattr(row, "media_id", "") or "") == media_id
        )
        pre_scroll = (int(owner.scroll_x), int(owner.scroll_y))
        pre_focus = screen.focused
        desired_scroll_commits = 0
        target_focus_attempts = 0
        real_scroll_to = owner.scroll_to
        real_set_focus = screen.set_focus

        def observe_scroll_to(*args, **kwargs):
            nonlocal desired_scroll_commits
            if (kwargs.get("x"), kwargs.get("y")) == scroll_offset:
                desired_scroll_commits += 1
            return real_scroll_to(*args, **kwargs)

        def perturb_first_target_focus(widget, *args, **kwargs):
            nonlocal target_focus_attempts
            result = real_set_focus(widget, *args, **kwargs)
            if widget is target:
                target_focus_attempts += 1
                if target_focus_attempts == 1:
                    real_scroll_to(
                        x=scroll_offset[0],
                        y=scroll_offset[1] - 1,
                        animate=False,
                        force=True,
                        immediate=True,
                    )
            return result

        monkeypatch.setattr(owner, "scroll_to", observe_scroll_to)
        monkeypatch.setattr(screen, "set_focus", perturb_first_target_focus)

        receipt = screen._library_pending_list_entry_media_return
        request = screen._media_state.return_settlement
        assert receipt is not None
        assert request is not None
        # Phase C task 3: the geometry `@on` row moved to
        # `LibraryMediaCanvas` (its message is posted by the canvas's own
        # `LibraryMediaRowScroll`), so the screen no longer carries this
        # method. Every direct call in this file is retargeted to the
        # controller it always forwarded to; the assertions are unchanged.
        screen._media_controller._handle_library_media_row_geometry_changed(geometry)
        duplicate = geometry_message_type(owner, owner.latest_geometry)
        screen._media_controller._handle_library_media_row_geometry_changed(duplicate)

        assert desired_scroll_commits == 1
        assert target_focus_attempts == 1
        assert screen._media_state.last_exact_settlement is None
        assert getattr(screen.focused, "media_id", None) != media_id
        assert screen.focused is pre_focus
        assert screen._library_notes_programmatic_focus_target is None
        assert (int(owner.scroll_x), int(owner.scroll_y)) == pre_scroll

        await pilot.pause()

        assert screen._library_pending_list_entry_focus is True
        assert screen._library_pending_list_entry_media_return is receipt
        assert screen._media_state.return_settlement is request
        assert screen._media_state.last_exact_settlement is None
        assert screen.focused is pre_focus
        assert (int(owner.scroll_x), int(owner.scroll_y)) == pre_scroll

        newer_messages: list[object] = []

        def capture_newer_geometry(message) -> bool:
            if type(message) is geometry_message_type:
                newer_messages.append(message)
                return True
            return row_scroll_type.post_message(owner, message)

        monkeypatch.setattr(owner, "post_message", capture_newer_geometry)
        owner.virtual_size = Size(
            owner.virtual_size.width,
            owner.virtual_size.height + 1,
        )
        real_on_resize(
            owner,
            events.Resize(owner.size, owner.virtual_size, owner.container_size),
        )
        assert len(newer_messages) == 1
        newer = newer_messages[-1]
        assert newer.geometry.revision == geometry.geometry.revision + 1

        screen._media_controller._handle_library_media_row_geometry_changed(newer)
        screen._media_controller._handle_library_media_row_geometry_changed(
            geometry_message_type(owner, owner.latest_geometry)
        )
        await pilot.pause()

        assert desired_scroll_commits == 2
        assert target_focus_attempts == 2
        assert screen._media_state.last_exact_settlement == (
            request,
            newer.geometry.revision,
        )
        assert getattr(screen.focused, "media_id", None) == media_id
        assert (int(owner.scroll_x), int(owner.scroll_y)) == scroll_offset


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_real_compact_transition_floors_prechange_owner_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, row_scroll_type, _, geometry_message_type = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, owner, _, _, real_on_resize = await _open_pending_viewer_return(
            host,
            pilot,
            monkeypatch,
            row_scroll_type,
        )
        queued = _hold_next_owner_geometry(
            monkeypatch,
            owner,
            row_scroll_type,
            geometry_message_type,
            real_on_resize,
        )
        before_epoch = screen._media_state.presentation_epoch
        assert screen._notes_state.compact is True
        identity = screen._capture_library_notes_focus_identity(stage_from_focus=True)

        screen._transition_library_notes_presentation(False, identity)

        stage = screen.query_one("#library-shell-grid", Horizontal)
        assert not stage.has_class("library-adaptive-compact")
        assert screen._media_state.presentation_epoch == before_epoch + 1
        assert screen._media_state.geometry_floor_owner_identity == id(owner)
        assert screen._media_state.geometry_floor == queued.geometry.revision
        equality_epoch = screen._media_state.presentation_epoch
        real_settlement_tree = screen._media_controller._library_media_settlement_tree
        monkeypatch.setattr(
            screen._media_controller,
            "_library_media_settlement_tree",
            lambda: pytest.fail("Equality projection queried settlement authority."),
        )
        screen._apply_library_notes_stage_visibility()
        assert screen._media_state.presentation_epoch == equality_epoch
        assert screen._reconcile_library_media_stage_presentation() is False
        assert screen._media_state.presentation_epoch == equality_epoch
        monkeypatch.setattr(
            screen._media_controller,
            "_library_media_settlement_tree",
            real_settlement_tree,
        )

        assert screen.post_message(queued)
        await pilot.pause()
        assert screen._media_state.last_exact_settlement is None


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_stale_programmatic_focus_releases_guard_before_user_refocus() -> None:
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _wait_for_first_media_page(screen, pilot)
        screen._library_notes_restoring_focus = False
        screen._mark_library_notes_user_interaction()
        target = screen.query_one("#library-media-type-filter", Button)
        live_focus = screen.query_one("#library-media-trash-open", Button)

        screen._library_notes_programmatic_focus_target = target
        screen.set_focus(target, scroll_visible=False)
        assert screen.focused is target
        screen.set_focus(live_focus, scroll_visible=False)
        assert screen.focused is live_focus

        await pilot.pause()

        assert screen.focused is live_focus
        assert screen._library_notes_programmatic_focus_target is None
        assert screen._media_state.view == "list"

        before_user_focus = screen._notes_state.focus_intent_generation
        screen.set_focus(target, scroll_visible=False)
        await pilot.pause()

        assert screen.focused is target
        assert target.has_focus
        assert screen._notes_state.focus_intent_generation == before_user_focus + 1


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_live_user_row_focus_fences_earlier_queued_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, row_scroll_type, _, _ = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, owner, media_id, _, real_on_resize = (
            await _open_pending_viewer_return(
                host,
                pilot,
                monkeypatch,
                row_scroll_type,
            )
        )
        other = next(
            row
            for row in screen.query(".library-media-row")
            if str(getattr(row, "media_id", "")) != media_id
        )
        geometry_arm_focuses: list[object | None] = []
        real_arm = screen._media_controller._arm_library_media_return_settlement

        def observe_geometry_arm_focus(*args, **kwargs):
            geometry_arm_focuses.append(screen.focused)
            return real_arm(*args, **kwargs)

        monkeypatch.setattr(
            screen._media_controller,
            "_arm_library_media_return_settlement",
            observe_geometry_arm_focus,
        )
        other.focus(scroll_visible=False)
        monkeypatch.setattr(row_scroll_type, "on_resize", real_on_resize)
        owner.on_resize(
            events.Resize(owner.size, owner.virtual_size, owner.container_size)
        )
        assert owner.latest_geometry is not None

        await pilot.pause()
        assert geometry_arm_focuses == [other]
        assert screen._media_state.last_exact_settlement is None
        assert screen.focused is other
        assert screen._library_pending_list_entry_focus is False
        assert screen._library_pending_list_entry_media_return is None
        assert screen._media_state.return_settlement is None


@pytest.mark.asyncio
async def test_foreign_control_focus_cancels_pending_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, row_scroll_type, _, _ = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, owner, _, _, real_on_resize = await _open_pending_viewer_return(
            host,
            pilot,
            monkeypatch,
            row_scroll_type,
        )
        control = screen.query_one("#library-media-type-filter", Button)
        screen.set_focus(control, scroll_visible=False)
        screen.on_descendant_focus(events.DescendantFocus(control))

        assert screen._library_pending_list_entry_focus is False
        assert screen._library_pending_list_entry_media_return is None
        assert screen._media_state.return_settlement is None

        monkeypatch.setattr(row_scroll_type, "on_resize", real_on_resize)
        owner.on_resize(
            events.Resize(owner.size, owner.virtual_size, owner.container_size)
        )
        await pilot.pause()
        assert screen._media_state.last_exact_settlement is None
        assert screen.focused is control


@pytest.mark.asyncio
async def test_route_change_rejects_later_geometry_settlement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, row_scroll_type, _, geometry_message_type = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, owner, _, _, real_on_resize = await _open_pending_viewer_return(
            host,
            pilot,
            monkeypatch,
            row_scroll_type,
        )
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._library_selected_row_id != "library-row-browse-media",
            message="Route did not leave Media.",
        )
        # Phase C (resident browse canvas): leaving Media no longer DETACHES
        # its owner -- the media canvas stays mounted and is hidden, which is
        # the whole point of the residency change. The precondition this line
        # is standing in for is "the departed route no longer shows its Media
        # presentation", and the assertions below are unchanged: a geometry
        # settlement arriving after the route change must still be rejected,
        # and focus must still not land on a media row.
        await _wait_for_condition(
            pilot,
            lambda: not owner.is_attached
            or not screen.query_one("#library-media-canvas").display,
            message="Departed route still shows its Media owner.",
        )
        monkeypatch.setattr(row_scroll_type, "on_resize", real_on_resize)
        owner.on_resize(
            events.Resize(owner.size, owner.virtual_size, owner.container_size)
        )
        queued = geometry_message_type(owner, owner.latest_geometry)

        assert screen.post_message(queued)
        await pilot.pause()
        assert screen._media_state.last_exact_settlement is None
        assert getattr(screen.focused, "media_id", None) is None


@pytest.mark.asyncio
async def test_post_exact_direct_ingest_route_synchronously_disarms_lifecycle() -> None:
    """An admitted route change clears exact-return state without focus help."""
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, _media_id, _scroll_offset = await _open_scrolled_compact_media_viewer(
            host,
            pilot,
        )
        screen.query_one("#library-media-back", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_settlement_outcome is not None
            and screen._media_state.last_settlement_outcome[1] == "exact-settled",
            message="Initial exact Media return never settled.",
        )
        await _wait_for_condition(
            pilot,
            lambda: screen._library_notes_programmatic_focus_target is None,
            message="Queued exact-return focus guard did not drain.",
        )
        assert screen._media_state.successful_focus_ownership is not None
        assert screen._media_state.last_exact_settlement is not None
        assert screen._media_state.last_successful_settlement is not None
        assert screen._media_state.last_settlement_attempt is not None
        timer = screen._library_list_entry_focus_timer
        assert timer is not None
        stale_deadline_callback = timer._callback
        assert callable(stale_deadline_callback)
        request_counter = screen._media_state.return_request_id

        await screen._select_library_rail_row(
            library_screen_module.LIBRARY_ROW_INGEST_MEDIA
        )

        assert (
            screen._library_selected_row_id
            == library_screen_module.LIBRARY_ROW_INGEST_MEDIA
        )
        assert screen.query("#library-ingest-canvas")
        assert screen._library_pending_list_entry_focus is False
        assert screen._library_pending_list_entry_media_return is None
        assert screen._library_pending_list_entry_focus_anchor is None
        assert screen._media_state.return_settlement is None
        assert screen._library_list_entry_focus_deadline is None
        assert screen._library_list_entry_focus_timer is None
        assert screen._media_state.successful_focus_ownership is None
        assert screen._media_state.last_exact_settlement is None
        assert screen._media_state.last_successful_settlement is None
        assert screen._media_state.last_settlement_attempt is None
        assert screen._media_state.last_settlement_outcome is None
        assert screen._library_notes_programmatic_focus_target is None

        stale_deadline_callback()
        await pilot.pause()

        assert screen._media_state.return_request_id == request_counter
        assert screen._library_pending_list_entry_focus is False
        assert screen._library_pending_list_entry_media_return is None
        assert screen._media_state.return_settlement is None
        assert screen._media_state.last_settlement_outcome is None

        await screen.recompose()
        await pilot.pause()

        assert (
            screen._library_selected_row_id
            == library_screen_module.LIBRARY_ROW_INGEST_MEDIA
        )
        assert screen._media_state.return_request_id == request_counter
        assert screen._library_pending_list_entry_focus is False
        assert screen._media_state.return_settlement is None
        assert screen._media_state.successful_focus_ownership is None
        assert screen._media_state.last_settlement_outcome is None


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_old_media_deadline_cannot_cancel_new_prompts_list_focus_arm() -> None:
    """A stale Media timer cannot disarm a newer destination's focus arm.

    The stale deadline runs synchronously, right after the Prompts arm and
    before anything of the destination's own can run. TASK-45867: it used to
    be queued through the timer's ``call_next`` and followed by a pause, and
    that pause also ran Prompts' first entry attempt. A cold Prompts list
    whose rows have not mounted lands that attempt on its filter, and the
    landing ends the arm (TASK-32301): pending False, generation one higher,
    the same shape a disarm by the Media deadline would leave, so the test
    failed whenever the filter won that race, while the deadline itself
    returned at its generation fence. Where Prompts' entry lands is not this
    test's subject, so the test no longer waits for it.
    """
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    app.prompt_scope_service = _FakePromptScopeServiceWithList(
        [
            {
                "id": 1,
                "name": "Settlement prompt",
                "last_modified": "2026-08-30T12:00:00+00:00",
                "version": 1,
            }
        ]
    )
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=(170, 48)) as pilot:
        screen = await _open_media_list(host, pilot)
        row = screen.query_one("#library-media-row-19", Button)
        scroll = screen.query_one("#library-media-row-scroll")
        row.focus()
        row.scroll_visible(animate=False, force=True, immediate=True)
        await _wait_for_condition(
            pilot,
            lambda: scroll.scroll_y > 0,
            message="Wide Media Items never reached a nonzero scroll offset.",
        )
        row.press()
        await _wait_for_selector(screen, pilot, "#library-media-viewer-content")
        # task-31272: "‹ Back" is not composed in this three-pane layout;
        # the exit seam it shares with Escape is what this test drives.
        screen._media_controller._exit_library_media_viewer()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_settlement_outcome is not None
            and screen._media_state.last_settlement_outcome[1] == "exact-settled",
            message="Initial exact Media return never settled.",
        )
        await _wait_for_condition(
            pilot,
            lambda: screen._library_notes_programmatic_focus_target is None,
            message="Queued exact-return focus guard did not drain.",
        )
        old_media_timer = screen._library_list_entry_focus_timer
        assert old_media_timer is not None
        old_media_deadline = _timer_deadline_body(old_media_timer)
        assert (
            old_media_deadline.func.__name__
            == "_expire_library_media_return_settlement"
        )
        media_generation = screen._library_list_entry_focus_generation
        assert old_media_deadline.args[1] == media_generation

        await screen._select_library_rail_row(
            library_screen_module.LIBRARY_ROW_BROWSE_PROMPTS
        )

        destination_timer = screen._library_list_entry_focus_timer
        assert destination_timer is not None
        assert destination_timer is not old_media_timer
        assert screen._library_pending_list_entry_focus is True
        assert screen._library_pending_list_entry_media_return is None
        assert screen._library_list_entry_focus_generation > media_generation
        destination_state = (
            screen._library_pending_list_entry_focus,
            screen._library_pending_list_entry_media_return,
            screen._library_pending_list_entry_focus_anchor,
            screen._library_list_entry_focus_timer,
            screen._library_list_entry_focus_deadline,
            screen._library_list_entry_focus_generation,
            screen._media_state.return_settlement,
            screen._media_state.last_exact_settlement,
            screen._media_state.last_successful_settlement,
            screen._media_state.last_settlement_attempt,
            screen._media_state.last_settlement_outcome,
            screen._media_state.successful_focus_ownership,
            screen._library_notes_programmatic_focus_target,
        )

        # Nothing is awaited from here to the comparison, so the Prompts
        # entry's own first attempt cannot run in between (see the docstring).
        old_media_deadline()

        assert (
            screen._library_pending_list_entry_focus,
            screen._library_pending_list_entry_media_return,
            screen._library_pending_list_entry_focus_anchor,
            screen._library_list_entry_focus_timer,
            screen._library_list_entry_focus_deadline,
            screen._library_list_entry_focus_generation,
            screen._media_state.return_settlement,
            screen._media_state.last_exact_settlement,
            screen._media_state.last_successful_settlement,
            screen._media_state.last_settlement_attempt,
            screen._media_state.last_settlement_outcome,
            screen._media_state.successful_focus_ownership,
            screen._library_notes_programmatic_focus_target,
        ) == destination_state


@pytest.mark.asyncio
async def test_post_exact_trash_entry_preserves_only_trash_return_receipt() -> None:
    """Trash captures its return before clearing old exact-settlement state."""
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, media_id, scroll_offset = await _open_scrolled_compact_media_viewer(
            host,
            pilot,
        )
        screen.query_one("#library-media-back", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_settlement_outcome is not None
            and screen._media_state.last_settlement_outcome[1] == "exact-settled",
            message="Initial exact Media return never settled.",
        )
        await _wait_for_condition(
            pilot,
            lambda: screen._library_notes_programmatic_focus_target is None,
            message="Queued exact-return focus guard did not drain.",
        )
        assert screen._media_state.successful_focus_ownership is not None

        screen.query_one("#library-media-trash-open", Button).press()
        await _wait_for_selector(screen, pilot, "#library-media-trash-canvas")

        trash_return = screen._media_state.trash_return
        assert trash_return is not None
        assert trash_return.stable_id == media_id
        assert trash_return.scroll_offset == scroll_offset
        assert trash_return.final_focus_policy == "control"
        assert trash_return.final_focus_identity == "library-media-trash-open"
        assert screen._media_state.view == "trash"
        assert screen._library_pending_list_entry_focus is False
        assert screen._library_pending_list_entry_media_return is None
        assert screen._media_state.return_settlement is None
        assert screen._library_list_entry_focus_timer is None
        assert screen._media_state.successful_focus_ownership is None
        assert screen._media_state.last_exact_settlement is None
        assert screen._media_state.last_successful_settlement is None
        assert screen._media_state.last_settlement_attempt is None
        assert screen._media_state.last_settlement_outcome is None
        assert screen._library_notes_programmatic_focus_target is None


@pytest.mark.asyncio
async def test_detached_current_owner_rejects_later_geometry_settlement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, row_scroll_type, _, geometry_message_type = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, owner, _, _, real_on_resize = await _open_pending_viewer_return(
            host,
            pilot,
            monkeypatch,
            row_scroll_type,
        )
        await owner.remove()
        assert owner.is_attached is False
        monkeypatch.setattr(row_scroll_type, "on_resize", real_on_resize)
        owner.on_resize(
            events.Resize(owner.size, owner.virtual_size, owner.container_size)
        )
        queued = geometry_message_type(owner, owner.latest_geometry)

        assert screen.post_message(queued)
        await pilot.pause()
        assert screen._media_state.last_exact_settlement is None


@pytest.mark.asyncio
async def test_screen_unmount_revokes_complete_pending_return_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, row_scroll_type, _, geometry_message_type = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, owner, _, _, real_on_resize = await _open_pending_viewer_return(
            host,
            pilot,
            monkeypatch,
            row_scroll_type,
        )
        queued = _hold_next_owner_geometry(
            monkeypatch,
            owner,
            row_scroll_type,
            geometry_message_type,
            real_on_resize,
        )
        assert screen._library_pending_list_entry_focus is True
        assert screen._library_pending_list_entry_media_return is not None
        assert screen._media_state.return_settlement is not None
        assert screen._library_list_entry_focus_timer is not None

        await host.pop_screen()

        assert host.screen is not screen
        assert screen.is_attached is False
        assert screen._library_pending_list_entry_focus is False
        assert screen._library_pending_list_entry_media_return is None
        assert screen._media_state.return_settlement is None
        assert screen._library_list_entry_focus_timer is None
        screen._media_controller._handle_library_media_row_geometry_changed(queued)
        assert screen._media_state.last_exact_settlement is None


@pytest.mark.asyncio
async def test_screen_unmount_clears_retained_exact_settlement_proof() -> None:
    _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, _, _ = await _open_scrolled_compact_media_viewer(host, pilot)
        screen.query_one("#library-media-back", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_exact_settlement is not None,
            message="Viewer return did not retain exact proof before unmount.",
        )
        assert screen._library_pending_list_entry_focus is True
        assert screen._library_list_entry_focus_timer is not None

        await host.pop_screen()

        assert screen._media_state.last_exact_settlement is None
        assert screen._library_pending_list_entry_focus is False
        assert screen._library_pending_list_entry_media_return is None
        assert screen._library_list_entry_focus_timer is None


@pytest.mark.asyncio
async def test_old_owner_and_below_floor_geometry_cannot_settle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        _,
        settlement_type,
        row_scroll_type,
        _,
        geometry_message_type,
    ) = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _wait_for_selector(screen, pilot, "#library-media-row-15")
        old_owner = screen.query_one("#library-media-row-scroll", row_scroll_type)
        await _wait_for_condition(
            pilot,
            lambda: old_owner.latest_geometry is not None,
            message="Original Media owner never published concrete geometry.",
        )
        old_geometry = old_owner.latest_geometry
        row = screen.query_one("#library-media-row-15", Button)
        row.focus()
        row.scroll_visible(animate=False, force=True, immediate=True)
        media_id = str(row.media_id)
        row.press()
        await _wait_for_selector(screen, pilot, "#library-media-back")

        real_on_resize = row_scroll_type.on_resize
        monkeypatch.setattr(row_scroll_type, "on_resize", lambda _owner, _event: None)
        screen.query_one("#library-media-back", Button).press()
        await _wait_for_selector(screen, pilot, "#library-media-row-scroll")
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.return_settlement is not None,
            message="Viewer return never armed its replacement-owner request.",
        )
        owner = screen.query_one("#library-media-row-scroll", row_scroll_type)
        assert owner is not old_owner
        assert getattr(screen.focused, "media_id", None) != media_id

        # Phase C task 3: the geometry row is owned by the media canvas
        # now, so a hand-posted message goes to the canvas -- posting it to
        # the screen would be a test that always passes for the wrong
        # reason (nothing there handles it any more).
        assert _media_canvas(screen).post_message(
            geometry_message_type(old_owner, old_geometry)
        )
        await pilot.pause()
        assert screen._media_state.last_exact_settlement is None
        assert getattr(screen.focused, "media_id", None) != media_id

        held: list[object] = []
        real_post_message = owner.post_message

        def hold_geometry(message) -> bool:
            if type(message) is geometry_message_type:
                held.append(message)
                return True
            return real_post_message(message)

        monkeypatch.setattr(owner, "post_message", hold_geometry)
        real_on_resize(
            owner,
            events.Resize(owner.size, owner.virtual_size, owner.container_size),
        )
        assert len(held) == 1
        geometry = owner.latest_geometry
        stage = screen.query_one("#library-shell-grid", Horizontal)
        stage.set_class(True, "library-notes-compact")
        assert screen._project_library_media_stage_classes(stage)
        current_request = screen._media_state.return_settlement
        assert type(current_request) is settlement_type
        assert current_request.presentation_epoch == (
            screen._media_state.presentation_epoch
        )
        assert current_request.exclusive_geometry_floor == geometry.revision

        assert screen.post_message(held[0])
        await pilot.pause()
        assert screen._media_state.last_exact_settlement is None
        assert getattr(screen.focused, "media_id", None) != media_id


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_trash_back_exact_scroll_precedes_captured_control_focus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trash Back has one scroll-then-control commit and retains selection."""
    _require_terminal_outcome_type()
    _, _, row_scroll_type, _, _ = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _wait_for_first_media_page(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-media-row-15")
        selected = screen.query_one("#library-media-row-15", Button)
        selected_id = str(selected.media_id)
        screen._media_state.selected_media_id = selected_id
        owner = screen.query_one("#library-media-row-scroll", row_scroll_type)
        scroll_offset = _park_row_scroll(owner)
        opener = screen.query_one("#library-media-trash-open", Button)
        opener.focus()
        opener.press()
        await _wait_for_selector(screen, pilot, "#library-media-trash-back")

        captured_control_scrolls: list[tuple[int, int]] = []
        real_set_focus = screen.set_focus

        def observe_control_focus(widget, *args, **kwargs):
            if getattr(widget, "id", None) == "library-media-trash-open":
                current_owner = screen.query_one(
                    "#library-media-row-scroll",
                    row_scroll_type,
                )
                captured_control_scrolls.append(
                    (int(current_owner.scroll_x), int(current_owner.scroll_y))
                )
            return real_set_focus(widget, *args, **kwargs)

        monkeypatch.setattr(screen, "set_focus", observe_control_focus)
        screen.query_one("#library-media-trash-back", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_settlement_outcome is not None,
            message="Trash Back never published its terminal settlement outcome.",
        )

        replacement_owner = screen.query_one(
            "#library-media-row-scroll",
            row_scroll_type,
        )
        request_id, outcome, geometry_revision = (
            screen._media_state.last_settlement_outcome
        )
        assert request_id > 0
        assert outcome == "exact-settled"
        assert geometry_revision == replacement_owner.latest_geometry.revision
        assert captured_control_scrolls == [scroll_offset]
        assert screen.focused.id == "library-media-trash-open"
        assert screen._media_state.selected_media_id == selected_id
        assert (int(replacement_owner.scroll_x), int(replacement_owner.scroll_y)) == (
            scroll_offset
        )
        assert not hasattr(screen, "_restore_library_media_trash_return_focus")


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_unavailable_trash_control_uses_exact_scroll_row_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A layout-proven unavailable control cannot report full exact success."""
    _require_terminal_outcome_type()
    _, _, row_scroll_type, _, _ = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _wait_for_first_media_page(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-media-row-15")
        selected = screen.query_one("#library-media-row-15", Button)
        selected_id = str(selected.media_id)
        screen._media_state.selected_media_id = selected_id
        owner = screen.query_one("#library-media-row-scroll", row_scroll_type)
        scroll_offset = _park_row_scroll(owner)
        opener = screen.query_one("#library-media-trash-open", Button)
        opener.focus()
        opener.press()
        await _wait_for_selector(screen, pilot, "#library-media-trash-back")

        real_on_resize = row_scroll_type.on_resize
        monkeypatch.setattr(row_scroll_type, "on_resize", lambda _owner, _event: None)
        screen.query_one("#library-media-trash-back", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.return_settlement is not None,
            message="Trash Back did not arm control-policy settlement authority.",
        )
        old_request = screen._media_state.return_settlement
        assert old_request is not None
        await pilot.resize_terminal(80, 24)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.return_settlement is not None
            and screen._media_state.return_settlement.request_id
            > old_request.request_id,
            message="Responsive layout did not arm fresh control-policy authority.",
        )
        request = screen._media_state.return_settlement
        assert request is not None
        replacement_owner = screen.query_one(
            "#library-media-row-scroll",
            row_scroll_type,
        )
        target_control = screen.query_one("#library-media-trash-open", Button)
        target_control.disabled = True
        assert screen._media_state.last_settlement_outcome is None
        monkeypatch.setattr(row_scroll_type, "on_resize", real_on_resize)
        real_on_resize(
            replacement_owner,
            events.Resize(
                replacement_owner.size,
                replacement_owner.virtual_size,
                replacement_owner.container_size,
            ),
        )
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_settlement_outcome is not None,
            message="Disabled captured control never reached its row fallback.",
        )

        assert screen._media_state.last_settlement_outcome[1] == (
            "exact-scroll-focus-fallback"
        )
        assert screen._media_state.last_settlement_outcome[0] == request.request_id
        assert getattr(screen.focused, "media_id", None) == selected_id
        assert (int(replacement_owner.scroll_x), int(replacement_owner.scroll_y)) == (
            scroll_offset
        )
        assert screen._media_state.selected_media_id == selected_id


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_authoritative_content_revision_clamps_once_and_labels_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Applied revision rejects old authority, then fresh geometry clamps once."""
    _require_terminal_outcome_type()
    _, _, row_scroll_type, _, geometry_message_type = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, old_owner, media_id, _scroll_offset, real_on_resize = (
            await _open_pending_viewer_return(
                host,
                pilot,
                monkeypatch,
                row_scroll_type,
            )
        )
        old_request = screen._media_state.return_settlement
        assert old_request is not None
        old_geometry = _hold_next_owner_geometry(
            monkeypatch,
            old_owner,
            row_scroll_type,
            geometry_message_type,
            real_on_resize,
        )
        monkeypatch.setattr(row_scroll_type, "on_resize", lambda _owner, _event: None)

        controller = screen._library_media_browse_controller
        service = app.media_reading_scope_service
        removed_id = next(
            str(item["id"])
            for item in controller.retained_items
            if str(item["id"]) != media_id
        )
        removed_backing = int(removed_id.rsplit(":", 1)[1])
        service.media_items = [
            item
            for index, item in enumerate(service.media_items)
            if service._backing_id(item, index) != removed_backing
        ]
        screen._media_controller._request_library_media_browse(
            controller.mutation_refresh_scope,
            focus_identity=None,
        )
        await _wait_for_condition(
            pilot,
            lambda: not controller.loading
            and screen._media_controller._library_media_content_signature()
            != old_request.content_signature,
            message="Authoritative reordered Media content never applied.",
        )
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.return_settlement is not None
            and screen._media_state.return_settlement.request_id
            > old_request.request_id,
            message="Revised current tree never received fresh immutable authority.",
        )
        request = screen._media_state.return_settlement
        assert request is not None
        owner = screen.query_one("#library-media-row-scroll", row_scroll_type)
        assert request.content_signature == screen._library_media_content_signature()
        assert request.layout_signature == screen._library_media_layout_signature()
        assert not screen._settle_library_media_return_from_geometry(
            old_request,
            old_owner,
            old_geometry.geometry,
        )
        assert screen._media_state.last_settlement_outcome is None

        clamped_commits = 0
        real_scroll_to = owner.scroll_to

        def observe_clamped_scroll(*args, **kwargs):
            nonlocal clamped_commits
            if kwargs.get("immediate"):
                clamped_commits += 1
            return real_scroll_to(*args, **kwargs)

        monkeypatch.setattr(owner, "scroll_to", observe_clamped_scroll)
        monkeypatch.setattr(row_scroll_type, "on_resize", real_on_resize)
        owner.on_resize(
            events.Resize(owner.size, owner.virtual_size, owner.container_size)
        )
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_settlement_outcome is not None,
            message="Fresh revised request did not reach its clamped commit.",
        )
        outcome = screen._media_state.last_settlement_outcome
        assert outcome == (
            request.request_id,
            "clamped-after-revision",
            owner.latest_geometry.revision,
        )
        assert clamped_commits == 1
        assert getattr(screen.focused, "media_id", None) == media_id
        assert screen._library_pending_list_entry_focus is False
        assert screen._media_state.return_settlement is None

        request_counter = screen._media_state.return_request_id
        owner_before_recompose = owner
        screen.refresh(recompose=True)
        await _wait_for_condition(
            pilot,
            lambda: bool(screen.query("#library-media-row-scroll"))
            and screen.query_one("#library-media-row-scroll", row_scroll_type)
            is not owner_before_recompose,
            message="Terminal revision proof did not cross a mounted recompose.",
        )
        await pilot.pause()

        assert screen._media_state.return_request_id == request_counter
        assert screen._media_state.return_settlement is None
        assert screen._media_state.last_settlement_outcome == outcome
        assert clamped_commits == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("signature_kind", ("content", "layout"))
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_existing_request_rejects_live_signature_drift(
    monkeypatch: pytest.MonkeyPatch,
    signature_kind: str,
) -> None:
    """An immutable request cannot consume geometry after either signature drifts."""
    _, _, row_scroll_type, _, geometry_message_type = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, owner, _media_id, _scroll_offset, real_on_resize = (
            await _open_pending_viewer_return(
                host,
                pilot,
                monkeypatch,
                row_scroll_type,
            )
        )
        request = screen._media_state.return_settlement
        assert request is not None
        geometry = _hold_next_owner_geometry(
            monkeypatch,
            owner,
            row_scroll_type,
            geometry_message_type,
            real_on_resize,
        )
        signature_method = f"_library_media_{signature_kind}_signature"
        original_signature = getattr(screen._media_controller, signature_method)
        monkeypatch.setattr(
            screen._media_controller,
            signature_method,
            lambda: original_signature() + (("drift", signature_kind),),
        )
        scroll_commits = 0
        real_scroll_to = owner.scroll_to

        def observe_scroll(*args, **kwargs):
            nonlocal scroll_commits
            if kwargs.get("immediate"):
                scroll_commits += 1
            return real_scroll_to(*args, **kwargs)

        monkeypatch.setattr(owner, "scroll_to", observe_scroll)
        screen._media_controller._handle_library_media_row_geometry_changed(geometry)
        await pilot.pause()

        assert screen._media_state.return_settlement is None
        assert screen._media_state.last_settlement_outcome is None
        assert screen._media_state.last_successful_settlement is None
        assert scroll_commits == 0


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_deadline_uses_one_current_geometry_fallback_and_never_requeues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ABA-bound deadline is one terminal liveness action, not readiness."""
    _require_terminal_outcome_type()
    _, _, row_scroll_type, _, geometry_message_type = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, owner, media_id, _scroll_offset, real_on_resize = (
            await _open_pending_viewer_return(
                host,
                pilot,
                monkeypatch,
                row_scroll_type,
            )
        )
        geometry = _hold_next_owner_geometry(
            monkeypatch,
            owner,
            row_scroll_type,
            geometry_message_type,
            real_on_resize,
        )
        request = screen._media_state.return_settlement
        assert request is not None
        rearms: list[int] = []
        real_arm = screen._media_controller._arm_library_media_return_settlement

        def observe_rearm(*args, **kwargs):
            rearms.append(request.request_id)
            return real_arm(*args, **kwargs)

        monkeypatch.setattr(
            screen._media_controller,
            "_arm_library_media_return_settlement",
            observe_rearm,
        )
        focus_attempts = 0
        real_set_focus = screen.set_focus

        def observe_focus(widget, *args, **kwargs):
            nonlocal focus_attempts
            if getattr(widget, "media_id", None) == media_id:
                focus_attempts += 1
            return real_set_focus(widget, *args, **kwargs)

        monkeypatch.setattr(screen, "set_focus", observe_focus)
        outer_generation = screen._library_list_entry_focus_generation
        screen._media_controller._expire_library_media_return_settlement(
            request.request_id,
            outer_generation,
        )
        screen._media_controller._expire_library_media_return_settlement(
            request.request_id,
            outer_generation,
        )

        assert screen._media_state.last_settlement_outcome == (
            request.request_id,
            "clamped-after-settlement-failure",
            geometry.geometry.revision,
        )
        assert focus_attempts == 1
        assert rearms == []
        assert screen._media_state.return_settlement is None
        assert screen._library_pending_list_entry_focus is False
        assert screen._library_pending_list_entry_media_return is None
        assert screen._library_list_entry_focus_timer is None


@pytest.mark.asyncio
async def test_deadline_without_geometry_fails_once_with_metadata_only_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No eligible geometry yields one warning and no semantic content leak."""
    _require_terminal_outcome_type()
    _, _, row_scroll_type, _, _ = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, _owner, media_id, _scroll_offset, _real_on_resize = (
            await _open_pending_viewer_return(
                host,
                pilot,
                monkeypatch,
                row_scroll_type,
            )
        )
        request = screen._media_state.return_settlement
        assert request is not None
        notices: list[tuple[str, str | None]] = []

        def capture_notice(message: str, *, severity: str | None = None, **_kwargs):
            notices.append((message, severity))

        monkeypatch.setattr(app, "notify", capture_notice)
        outer_generation = screen._library_list_entry_focus_generation
        screen._media_controller._expire_library_media_return_settlement(
            request.request_id,
            outer_generation,
        )
        screen._media_controller._expire_library_media_return_settlement(
            request.request_id,
            outer_generation,
        )

        assert screen._media_state.last_settlement_outcome == (
            request.request_id,
            "layout-settlement-failed",
            None,
        )
        assert len(notices) == 1
        assert notices[0][1] == "warning"
        assert media_id not in notices[0][0]
        assert screen._media_state.return_settlement is None
        assert screen._library_pending_list_entry_focus is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stale_fence",
    ("request", "compose", "lifecycle", "focus", "trash", "items"),
)
async def test_stale_request_generation_and_subview_fences_cannot_settle(
    monkeypatch: pytest.MonkeyPatch,
    stale_fence: str,
) -> None:
    """Each mutable authority fence rejects a real current-owner geometry."""
    _require_terminal_outcome_type()
    _, _, row_scroll_type, _, geometry_message_type = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, owner, media_id, _scroll_offset, real_on_resize = (
            await _open_pending_viewer_return(
                host,
                pilot,
                monkeypatch,
                row_scroll_type,
            )
        )
        request = screen._media_state.return_settlement
        assert request is not None
        geometry = _hold_next_owner_geometry(
            monkeypatch,
            owner,
            row_scroll_type,
            geometry_message_type,
            real_on_resize,
        )

        if stale_fence == "request":
            screen._media_state.return_settlement = dataclasses.replace(
                request,
                request_id=request.request_id + 1,
            )
            screen._media_controller._settle_library_media_return_from_geometry(
                request,
                owner,
                geometry.geometry,
            )
        else:
            if stale_fence == "compose":
                screen._library_compose_generation += 1
            elif stale_fence == "lifecycle":
                screen._media_state.lifecycle_generation += 1
            elif stale_fence == "focus":
                screen._notes_state.focus_intent_generation += 1
            elif stale_fence == "trash":
                screen._media_state.view = "trash"
            elif stale_fence == "items":
                screen._media_state.reader_layout = dataclasses.replace(
                    screen._media_state.reader_layout,
                    items_open=False,
                )
            screen._media_controller._handle_library_media_row_geometry_changed(
                geometry
            )
        await pilot.pause()

        assert screen._media_state.last_settlement_outcome is None
        assert screen._media_state.last_exact_settlement is None
        assert getattr(screen.focused, "media_id", None) != media_id


@pytest.mark.asyncio
async def test_mounted_media_shell_replacement_rejects_delayed_old_owner_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing only the mounted shell identity rejects same-owner geometry."""
    _, _, row_scroll_type, _, geometry_message_type = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, old_owner, _media_id, _scroll_offset, real_on_resize = (
            await _open_pending_viewer_return(
                host,
                pilot,
                monkeypatch,
                row_scroll_type,
            )
        )
        old_request = screen._media_state.return_settlement
        assert old_request is not None
        old_shell = screen.query_one(
            ".library-media-route", LibraryBrowseReaderShell
        )
        old_items = screen.query_one("#library-canvas", Vertical)
        active_child = old_items.children[0]
        monkeypatch.setattr(row_scroll_type, "on_resize", lambda _owner, _event: None)
        stage = screen.query_one("#library-shell-grid", Horizontal)
        retained_rail = old_shell.library
        retained_rows = tuple(old_owner.children)
        for row in retained_rows:
            await row.remove()
        await old_owner.remove()
        await active_child.remove()
        await old_items.remove()
        await retained_rail.remove()
        await old_shell.remove()
        replacement_shell = LibraryBrowseReaderShell(
            retained_rail,
            old_items,
            screen._media_controller._build_library_media_reader(),
            screen._media_state.reader_layout,
            id="library-browse-reader-shell",
        )
        held_shell_resizes: list[MediaShellResized] = []
        real_shell_post_message = replacement_shell.post_message

        def hold_shell_resize(message) -> bool:
            if type(message) is MediaShellResized:
                held_shell_resizes.append(message)
                return True
            return real_shell_post_message(message)

        monkeypatch.setattr(replacement_shell, "post_message", hold_shell_resize)
        await stage.mount(replacement_shell)
        await _mount_media_canvas_with_retained_owner(
            old_items,
            active_child,
            old_owner,
            retained_rows,
            row_scroll_type,
        )
        replacement_shell.sync_layout(screen._media_state.reader_layout)
        await pilot.pause()
        assert real_shell_post_message(
            events.Resize(
                replacement_shell.size,
                replacement_shell.virtual_size,
                replacement_shell.container_size,
            )
        )
        await _wait_for_condition(
            pilot,
            lambda: bool(held_shell_resizes),
            message="Replacement shell did not queue its real resize lifecycle.",
        )
        replacement_owner = screen.query_one(
            "#library-media-row-scroll", row_scroll_type
        )
        assert screen.query_one(
            ".library-media-route", LibraryBrowseReaderShell
        ) is replacement_shell
        assert screen.query_one("#library-canvas", Vertical) is old_items
        assert replacement_shell is not old_shell
        assert replacement_owner is old_owner
        assert old_items.children[0] is active_child
        assert old_request.items_host_identity == id(old_items)
        assert old_request.owner_identity == id(old_owner)
        assert old_request.shell_identity == id(old_shell)

        current_geometry = _hold_next_owner_geometry(
            monkeypatch,
            old_owner,
            row_scroll_type,
            geometry_message_type,
            real_on_resize,
        )
        monkeypatch.setattr(row_scroll_type, "on_resize", lambda _owner, _event: None)
        assert _media_canvas(screen).post_message(current_geometry)
        await pilot.pause()

        assert screen._media_state.return_settlement is None
        assert screen._media_state.last_settlement_outcome is None
        assert screen._media_state.last_successful_settlement is None

        assert real_shell_post_message(held_shell_resizes.pop(0))
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_successful_settlement is not None
            and screen._media_state.last_successful_settlement[0].request_id
            > old_request.request_id,
            message=lambda: (
                "Replacement shell lifecycle did not mint fresh authority: "
                f"pending={screen._library_pending_list_entry_focus!r}, "
                f"receipt={screen._library_pending_list_entry_media_return!r}, "
                f"request={screen._media_state.return_settlement!r}, "
                f"latest={old_owner.latest_geometry!r}, "
                f"actual={(old_owner.size, old_owner.virtual_size, old_owner.container_size)!r}, "
                f"success={screen._media_state.last_successful_settlement!r}, "
                f"outcome={screen._media_state.last_settlement_outcome!r}"
            ),
        )
        successful_request = screen._media_state.last_successful_settlement[0]
        assert successful_request.shell_identity == id(replacement_shell)
        assert successful_request.items_host_identity == old_request.items_host_identity
        assert successful_request.owner_identity == old_request.owner_identity


@pytest.mark.asyncio
async def test_mounted_items_host_replacement_rejects_delayed_old_owner_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing only the mounted Items identity rejects same-owner geometry."""
    _, _, row_scroll_type, _, geometry_message_type = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, old_owner, _media_id, _scroll_offset, real_on_resize = (
            await _open_pending_viewer_return(
                host,
                pilot,
                monkeypatch,
                row_scroll_type,
            )
        )
        old_request = screen._media_state.return_settlement
        assert old_request is not None
        shell = screen.query_one(
            ".library-media-route", LibraryBrowseReaderShell
        )
        old_items = screen.query_one("#library-canvas", Vertical)
        active_child = old_items.children[0]
        monkeypatch.setattr(row_scroll_type, "on_resize", lambda _owner, _event: None)
        retained_rows = tuple(old_owner.children)
        for row in retained_rows:
            await row.remove()
        await old_owner.remove()
        await active_child.remove()
        await old_items.remove()
        replacement_items = Vertical(
            id="library-canvas",
            classes="destination-workbench-pane library-adaptive-reader-items",
        )
        shell.items = replacement_items
        held_shell_resizes: list[MediaShellResized] = []
        real_shell_post_message = shell.post_message

        def hold_shell_resize(message) -> bool:
            if type(message) is MediaShellResized:
                held_shell_resizes.append(message)
                return True
            return real_shell_post_message(message)

        monkeypatch.setattr(shell, "post_message", hold_shell_resize)

        await shell.mount(replacement_items, before=shell.items_grip)
        await _mount_media_canvas_with_retained_owner(
            replacement_items,
            active_child,
            old_owner,
            retained_rows,
            row_scroll_type,
        )
        shell.sync_layout(screen._media_state.reader_layout)
        await pilot.pause()
        assert real_shell_post_message(
            events.Resize(shell.size, shell.virtual_size, shell.container_size)
        )
        await _wait_for_condition(
            pilot,
            lambda: bool(held_shell_resizes),
            message="Retained shell did not queue its real resize lifecycle.",
        )
        replacement_shell = screen.query_one(
            ".library-media-route", LibraryBrowseReaderShell
        )
        replacement_owner = screen.query_one(
            "#library-media-row-scroll", row_scroll_type
        )
        assert replacement_shell is shell
        assert screen.query_one("#library-canvas", Vertical) is replacement_items
        assert replacement_items is not old_items
        assert replacement_items.children[0] is active_child
        assert replacement_owner is old_owner
        assert old_request.shell_identity == id(shell)
        assert old_request.items_host_identity == id(old_items)
        assert old_request.owner_identity == id(old_owner)

        current_geometry = _hold_next_owner_geometry(
            monkeypatch,
            old_owner,
            row_scroll_type,
            geometry_message_type,
            real_on_resize,
        )
        monkeypatch.setattr(row_scroll_type, "on_resize", lambda _owner, _event: None)
        assert _media_canvas(screen).post_message(current_geometry)
        await pilot.pause()

        assert screen._media_state.return_settlement is None
        assert screen._media_state.last_settlement_outcome is None
        assert screen._media_state.last_successful_settlement is None

        assert real_shell_post_message(held_shell_resizes.pop(0))
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_successful_settlement is not None
            and screen._media_state.last_successful_settlement[0].request_id
            > old_request.request_id,
            message="Replacement Items lifecycle did not mint fresh authority.",
        )
        successful_request = screen._media_state.last_successful_settlement[0]
        assert successful_request.request_id > old_request.request_id
        assert successful_request.shell_identity == old_request.shell_identity
        assert successful_request.items_host_identity == id(replacement_items)
        assert successful_request.owner_identity == old_request.owner_identity


@pytest.mark.asyncio
async def test_deadline_with_failed_nongeometry_fence_clears_silently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expiry after authority loss emits neither fallback outcome nor warning."""
    _, _, row_scroll_type, _, _ = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, owner, _media_id, _scroll_offset, _real_on_resize = (
            await _open_pending_viewer_return(
                host,
                pilot,
                monkeypatch,
                row_scroll_type,
            )
        )
        request = screen._media_state.return_settlement
        assert request is not None
        timer = screen._library_list_entry_focus_timer
        assert timer is not None
        stale_deadline_callback = timer._callback
        assert callable(stale_deadline_callback)
        notices: list[tuple[str, str | None]] = []

        def capture_notice(message: str, *, severity: str | None = None, **_kwargs):
            notices.append((message, severity))

        monkeypatch.setattr(app, "notify", capture_notice)
        control = screen.query_one("#library-media-type-filter", Button)
        control.focus(scroll_visible=False)
        await _wait_for_condition(
            pilot,
            lambda: screen.focused is control
            and not screen._library_pending_list_entry_focus,
            message="Foreign focus did not revoke the pending return authority.",
        )
        request_counter = screen._media_state.return_request_id
        scroll_after_takeover = (int(owner.scroll_x), int(owner.scroll_y))

        stale_deadline_callback()
        await pilot.pause()

        assert notices == []
        assert screen._media_state.last_settlement_outcome is None
        assert (int(owner.scroll_x), int(owner.scroll_y)) == scroll_after_takeover
        assert screen.focused is control
        assert screen._library_pending_list_entry_focus is False
        assert screen._library_pending_list_entry_media_return is None
        assert screen._media_state.return_settlement is None
        assert screen._library_list_entry_focus_timer is None
        assert screen._media_state.return_request_id == request_counter

        await screen.recompose()
        await pilot.pause()

        assert screen._media_state.return_request_id == request_counter
        assert screen._media_state.return_settlement is None
        assert screen._library_pending_list_entry_focus is False
        assert notices == []


@pytest.mark.asyncio
async def test_another_viewer_back_request_invalidates_prior_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second mounted viewer round trip supersedes the first request."""
    _, _, row_scroll_type, _, geometry_message_type = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, old_owner, media_id, _scroll_offset, real_on_resize = (
            await _open_pending_viewer_return(
                host,
                pilot,
                monkeypatch,
                row_scroll_type,
            )
        )
        old_request = screen._media_state.return_settlement
        assert old_request is not None
        old_geometry = _hold_next_owner_geometry(
            monkeypatch,
            old_owner,
            row_scroll_type,
            geometry_message_type,
            real_on_resize,
        )
        monkeypatch.setattr(row_scroll_type, "on_resize", lambda _owner, _event: None)
        row = next(
            row
            for row in screen.query(".library-media-row")
            if str(getattr(row, "media_id", "") or "") == media_id
        )
        row.press()
        await _wait_for_selector(screen, pilot, "#library-media-back")
        screen.query_one("#library-media-back", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.return_settlement is not None
            and screen._media_state.return_settlement.request_id
            > old_request.request_id,
            message="Second Back did not supersede the earlier settlement request.",
        )
        new_request = screen._media_state.return_settlement
        assert new_request is not None

        assert not screen._settle_library_media_return_from_geometry(
            old_request,
            old_owner,
            old_geometry.geometry,
        )
        assert screen._media_state.return_settlement is new_request
        assert screen._media_state.last_settlement_outcome is None


@pytest.mark.asyncio
async def test_post_exact_user_takeover_prevents_recompose_renewal() -> None:
    """After exact success, real user focus ends the outer recompose authority."""
    _, _, row_scroll_type, _, _ = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen, _media_id, _scroll_offset = await _open_scrolled_compact_media_viewer(
            host,
            pilot,
        )
        screen.query_one("#library-media-back", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.last_settlement_outcome is not None,
            message="Initial exact return never settled.",
        )
        assert screen._media_state.last_settlement_outcome[1] == "exact-settled"
        await pilot.pause()
        ownership = screen._media_state.successful_focus_ownership
        assert ownership is not None
        assert ownership.target is screen.focused
        control = screen.query_one("#library-media-type-filter", Button)
        control.focus(scroll_visible=False)
        await pilot.pause()
        assert screen.focused is control
        assert screen._library_pending_list_entry_focus is False
        assert screen._media_state.successful_focus_ownership is None
        request_counter = screen._media_state.return_request_id
        owner = screen.query_one("#library-media-row-scroll", row_scroll_type)

        screen.refresh(recompose=True)
        await _wait_for_condition(
            pilot,
            lambda: bool(screen.query("#library-media-row-scroll"))
            and screen.query_one("#library-media-row-scroll", row_scroll_type) is not owner,
            message="User-takeover inverse did not cross a real recompose.",
        )
        await pilot.pause()

        assert screen._media_state.return_request_id == request_counter
        assert screen._media_state.return_settlement is None
        assert screen._library_pending_list_entry_focus is False


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_trash_capture_uses_opener_identity_without_prefocus() -> None:
    """Trash captures its semantic opener, never arbitrary current focus."""
    receipt_type, *_ = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _wait_for_first_media_page(screen, pilot)
        unrelated = screen.query_one("#library-media-type-filter", Button)
        unrelated.focus(scroll_visible=False)
        await pilot.pause()
        assert screen.focused is unrelated

        screen.query_one("#library-media-trash-open", Button).press()
        await _wait_for_selector(screen, pilot, "#library-media-trash-canvas")

        receipt = screen._media_state.trash_return
        assert type(receipt) is receipt_type
        assert receipt.final_focus_policy == "control"
        assert receipt.final_focus_identity == "library-media-trash-open"
        assert receipt.final_focus_identity != unrelated.id


@pytest.mark.asyncio
@pytest.mark.parametrize("semantic_row_state", ("absent", "mismatched"))
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_control_exact_return_requires_matching_semantic_row(
    monkeypatch: pytest.MonkeyPatch,
    semantic_row_state: str,
) -> None:
    """A valid captured control cannot bypass exact semantic-row authority."""
    _, _, row_scroll_type, _, _ = _require_return_protocol()
    app = _build_media_test_app()
    _seed_conversations(app, _two_conversations(), media=_many_media_items())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=COMPACT_SCROLL_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _wait_for_first_media_page(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-media-row-15")
        semantic_row = screen.query_one("#library-media-row-15", Button)
        selected_id = str(semantic_row.media_id)
        screen._media_state.selected_media_id = selected_id
        original_owner = screen.query_one("#library-media-row-scroll", row_scroll_type)
        _park_row_scroll(original_owner)
        opener = screen.query_one("#library-media-trash-open", Button)
        opener.focus()
        opener.press()
        await _wait_for_selector(screen, pilot, "#library-media-trash-back")

        real_on_resize = row_scroll_type.on_resize
        monkeypatch.setattr(row_scroll_type, "on_resize", lambda _owner, _event: None)
        screen.query_one("#library-media-trash-back", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.return_settlement is not None,
            message="Trash return did not arm control-policy authority.",
        )
        owner = screen.query_one("#library-media-row-scroll", row_scroll_type)
        current_row = next(
            row
            for row in screen.query(".library-media-row")
            if str(getattr(row, "media_id", "") or "") == selected_id
        )
        if semantic_row_state == "absent":
            await current_row.remove()
        else:
            current_row.media_id = f"mismatched:{selected_id}"
        assert not any(
            str(getattr(row, "media_id", "") or "") == selected_id
            for row in screen.query(".library-media-row")
        )
        scroll_commits = 0
        real_scroll_to = owner.scroll_to

        def observe_scroll(*args, **kwargs):
            nonlocal scroll_commits
            if kwargs.get("immediate"):
                scroll_commits += 1
            return real_scroll_to(*args, **kwargs)

        monkeypatch.setattr(owner, "scroll_to", observe_scroll)
        monkeypatch.setattr(row_scroll_type, "on_resize", real_on_resize)
        owner.on_resize(
            events.Resize(owner.size, owner.virtual_size, owner.container_size)
        )
        await pilot.pause()

        assert screen._media_state.last_settlement_outcome is None
        assert screen._media_state.last_successful_settlement is None
        assert getattr(screen.focused, "id", None) != "library-media-trash-open"
        assert scroll_commits == 0
        # The parked offset is never handed back: with no matching semantic row
        # there is no exact settlement to commit, so the replacement owner stays
        # at the top instead of restoring the deep scroll.
        assert (int(owner.scroll_x), int(owner.scroll_y)) == (0, 0)


def test_failed_commit_restores_a_pre_focus_inside_the_screen() -> None:
    """A failed commit hands focus back when the screen still holds it.

    TASK-36952.3.7 (coordinator ruling R2(a)): the moved
    ``_commit_library_media_return`` checks ``self._screen in
    pre_focus.ancestors``. On the controller a bare ``self`` is never a DOM
    ancestor, so with ``self`` there the rollback would silently drop focus
    to ``None``. No Pilot test reaches this branch with a real pre-focus
    widget, so a duck-typed controller drives it directly.
    """
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    screen_handle = object()
    pre_focus = SimpleNamespace(
        name="pre_focus", is_attached=True, ancestors=[screen_handle]
    )
    stray = SimpleNamespace(
        name="stray", is_attached=True, ancestors=[screen_handle]
    )
    target = SimpleNamespace(
        name="target", is_attached=True, ancestors=[screen_handle]
    )
    focus_calls: list[object] = []

    def scroll_to(**_kwargs) -> None:
        # The scroll moves focus off `pre_focus`; the rollback must undo it.
        fake.focused = stray

    owner = SimpleNamespace(scroll_x=0, scroll_y=0, scroll_to=scroll_to)
    receipt = SimpleNamespace(
        stable_id="local:media:7",
        layout_signature=("layout",),
        content_signature=("content",),
        scroll_offset=(0, 4),
    )
    request = SimpleNamespace(
        request_id=1, focus_anchor=None, receipt=receipt, final_focus_policy="row"
    )
    fake = SimpleNamespace(
        _screen=screen_handle,
        focused=pre_focus,
        set_focus=lambda widget, **_kw: focus_calls.append(widget),
        _library_media_settlement_tree=lambda: (None, None, owner),
        _library_pending_list_entry_media_return=receipt,
        _library_media_request_matches_current_authority=lambda *_a: True,
        _library_media_content_signature=lambda: ("content",),
        _library_media_layout_signature=lambda: ("layout",),
        _resolve_library_media_settlement_target=lambda *_a, **_kw: (target, False),
        _library_media_live_focus_is_allowed=lambda *_a: True,
        _library_notes_programmatic_focus_target=None,
        _media_state=SimpleNamespace(
            last_settlement_attempt=None,
            selected_media_id="local:media:7",
            last_settlement_outcome=None,
        ),
    )

    # The scroll never reaches (0, 4), so the commit fails and rolls back.
    committed = LibraryMediaController._commit_library_media_return(
        fake, request, owner, SimpleNamespace(revision=3), (0, 4), "exact-settled"
    )

    assert committed is False
    assert focus_calls == [pre_focus]


@pytest.mark.asyncio
async def test_row_scroll_watch_virtual_size_publishes_finalized_geometry_after_resize() -> None:
    """Post-resize scrollbar reflow republishes finalized (size, virtual_size, container_size)."""
    _, _, row_scroll_type, _, geometry_message_type = _require_return_protocol()
    published: list[object] = []

    class _Harness(App[None]):
        def compose(self):
            yield row_scroll_type(id="library-media-row-scroll")

        def on_library_media_row_geometry_changed(self, event) -> None:
            published.append(event.geometry)

    app = _Harness()
    async with app.run_test(size=(60, 20)) as pilot:
        scroll = app.query_one("#library-media-row-scroll", row_scroll_type)
        await pilot.pause()
        assert scroll.latest_geometry is not None
        initial_rev = scroll.latest_geometry.revision

        # Before initial on_resize (latest_geometry is None), virtual_size edits stay silent.
        saved_latest = scroll.latest_geometry
        scroll.latest_geometry = None
        published.clear()
        scroll.virtual_size = Size(saved_latest.virtual_size.width - 1, 40)
        await pilot.pause()
        assert scroll.latest_geometry is None
        assert published == []

        # Restore post-resize state and drive Textual's _size_updated where
        # virtual_size updates BEFORE _container_size is assigned.
        scroll.latest_geometry = saved_latest
        new_size = saved_latest.size
        new_virtual = Size(saved_latest.virtual_size.width - 1, 40)
        new_container = Size(saved_latest.container_size.width - 1, saved_latest.container_size.height)
        scroll._size_updated(new_size, new_virtual, new_container)
        await pilot.pause()

        assert published
        assert published[0].revision == initial_rev + 1
        assert (
            published[0].size,
            published[0].virtual_size,
            published[0].container_size,
        ) == (new_size, new_virtual, new_container)
        assert not any(
            g.virtual_size == new_virtual
            and g.container_size == saved_latest.container_size
            for g in published
        )
        assert scroll.latest_geometry == published[-1]
