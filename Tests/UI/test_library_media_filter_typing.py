"""TASK-37360: native filter edits survive browse publication boundaries."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace

import pytest
from textual import events
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Static

from Tests.UI.test_library_media_editor_dirty_escape import (
    SIZE,
    _host,
    _open_row_1,
    _painted,
)
from Tests.UI.test_library_shell import (
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
)
from tldw_chatbook.Widgets.Library.library_media_viewer import READER_EMPTY_COPY

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


async def _settled(screen, pilot, query: str) -> None:
    browse = screen._library_media_browse_controller
    await _wait_for_condition(
        pilot,
        lambda: browse.applied_scope is not None
        and browse.applied_scope.query == query
        and browse.requested_scope == browse.applied_scope
        and not browse.loading,
        message=lambda: f"exact query {query!r} did not settle: {browse.applied_scope!r}",
    )
    # Let the accepted publication's own widget pump finish its recompose.
    for _ in range(4):
        await pilot.pause()


async def test_paced_native_typing_keeps_prefix_focus_and_caret():
    """Each letter follows a settled publication, exercising the old prefill selection."""
    host, _app, _service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _settled(screen, pilot, "")
        await pilot.click("#library-media-filter")
        field = screen.query_one("#library-media-filter", Input)
        canvas = screen.query_one("#library-media-canvas")
        original_state = canvas.canvas
        published_before_changed = []

        def publish_before_changed(value: str) -> None:
            if value == "P" and not published_before_changed:
                published_before_changed.append(value)
                # A native value write is synchronous; Changed is still queued.
                canvas.sync_state(original_state, pager=canvas.pager)

        canvas.watch(field, "value", publish_before_changed, init=False)
        query = ""
        for char in "Product":
            await pilot.press(char)
            query += char
            await _settled(screen, pilot, query)
            current = screen.query_one("#library-media-filter", Input)
            assert current.value == query
            assert current is field
            assert screen.focused is field
            assert field.cursor_position == len(query)
            assert field.selection.start == field.selection.end == len(query)
        assert published_before_changed == ["P"]

        await pilot.press("left", "shift+left", "shift+left")
        selection = field.selection
        screen._sync_library_media_browse_state(None)
        for _ in range(4):
            await pilot.pause()
        assert screen.query_one("#library-media-filter", Input) is field
        assert screen.focused is field
        assert field.selection == selection
        assert field.value == "Product"
        # Multiple publications in one turn must reconcile the latest scope
        # without duplicate Clear ids or losing a re-added recovery action.
        for clearable in (False, True, False, True):
            canvas.sync_state(
                replace(canvas.canvas, scope_clearable=clearable), pager=canvas.pager
            )
        for _ in range(4):
            await pilot.pause()
        assert len(screen.query("#library-media-scope-clear")) == 1
        assert screen.query_one("#library-media-filter", Input) is field
        assert field.selection == selection
        # A Reader patch can adopt the newer display model before the browse
        # sync publishes its scope chrome. The old parent model is not proof
        # that the retained scope row already rendered that model.
        latest = replace(
            canvas.canvas,
            scope_line="Media · 1 of 3 · filter “Product” · all types · sort: Newest",
        )
        canvas.apply_reader_state(latest)
        canvas.sync_state(latest, pager=canvas.pager)
        for _ in range(4):
            await pilot.pause()
        assert (
            screen.query_one("#library-media-scope-line").content == latest.scope_line
        )
        assert screen.query_one("#library-media-filter", Input) is field
        assert field.selection == selection


@pytest.mark.parametrize("size", [SIZE, (80, 24)], ids=["wide", "compact"])
async def test_zero_results_backspace_and_clear_keep_the_filter_control(size):
    host, _app, _service = _host()
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _settled(screen, pilot, "")
        if size == (80, 24):
            # Opening the Reader gives it the compact stage. Reopen Items
            # through its native grip before clicking the visible filter.
            await pilot.click("#library-browse-items-grip")
            await _wait_for_condition(
                pilot,
                lambda: screen.query_one("#library-media-filter").region.width > 0,
                message="compact Items filter did not become visible",
            )
        await pilot.click("#library-media-filter")
        field = screen.query_one("#library-media-filter", Input)
        assert screen.focused is field
        await pilot.press("z")
        await _settled(screen, pilot, "z")
        assert not screen._media_state.reader_session.loaded_id
        if size == SIZE:
            empty = screen.query_one("#library-media-reader-empty")
            assert empty.region.width > 0 and empty.region.height > 0
            assert READER_EMPTY_COPY in _painted(host, empty.region)
        assert screen.query_one("#library-media-filter", Input) is field
        assert screen.focused is field
        await pilot.press("backspace")
        await _settled(screen, pilot, "")
        assert field.value == ""
        await pilot.press("P")
        await _settled(screen, pilot, "P")
        screen.query_one("#library-media-filter-clear", Button).press()
        await _settled(screen, pilot, "")
        assert screen.query_one("#library-media-filter", Input) is field
        assert field.value == ""
        assert screen.query_one("#library-media-filter-clear", Button).disabled


async def test_older_completion_keeps_newer_native_edit_and_selection(monkeypatch):
    """Held executor work cannot replace a newer draft or its editing context."""
    host, _app, service = _host()
    search = service.search_media
    entered = {query: threading.Event() for query in ("P", "Pr")}
    release = {query: threading.Event() for query in entered}
    finished = {query: threading.Event() for query in entered}
    wait_finished = {query: threading.Event() for query in entered}

    def wait_for_release(query):
        try:
            return release[query].wait(30)
        finally:
            wait_finished[query].set()

    async def gated_search(**kwargs):
        query = kwargs.get("query")
        if query not in entered:
            return await search(**kwargs)
        entered[query].set()
        try:
            assert await asyncio.to_thread(wait_for_release, query), "gate timed out"
            return await search(**kwargs)
        finally:
            finished[query].set()

    monkeypatch.setattr(service, "search_media", gated_search)
    async with host.run_test(size=SIZE) as pilot:
        try:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            await _open_row_1(screen, pilot)
            await _settled(screen, pilot, "")
            await pilot.click("#library-media-filter")
            field = screen.query_one("#library-media-filter", Input)
            await pilot.press("P")
            await _wait_for_condition(
                pilot, entered["P"].is_set, message="older query never entered"
            )
            await pilot.press("r")
            await _wait_for_condition(
                pilot, entered["Pr"].is_set, message="newer query never entered"
            )
            await pilot.press("shift+left")
            selection = field.selection
            scope = screen._library_media_browse_controller.applied_scope
            scope_copy = str(screen.query_one("#library-media-scope-line").render())
            release["P"].set()
            await _wait_for_condition(
                pilot, finished["P"].is_set, message="older query did not finish"
            )
            for _ in range(4):
                await pilot.pause()
            assert screen._library_media_browse_controller.applied_scope == scope
            assert (
                str(screen.query_one("#library-media-scope-line").render())
                == scope_copy
            )
            assert screen.query_one("#library-media-filter", Input) is field
            assert field.value == "Pr"
            assert field.selection == selection
            assert screen.focused is field
            release["Pr"].set()
            await _settled(screen, pilot, "Pr")
            assert field.value == "Pr"
            assert field.selection == selection
            assert screen.focused is field
        finally:
            for gate in release.values():
                gate.set()
            for query, gate in entered.items():
                if gate.is_set():
                    await _wait_for_condition(
                        pilot,
                        wait_finished[query].is_set,
                        message=f"query {query!r} wait thread did not drain inside App",
                    )
                    await _wait_for_condition(
                        pilot,
                        finished[query].is_set,
                        message=f"query {query!r} did not drain inside App lifetime",
                    )


async def test_accepted_older_completion_keeps_newer_native_draft(monkeypatch):
    """Accept real worker results before the newer native edit's debounce fires."""
    host, _app, _service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _settled(screen, pilot, "")
        browse = screen._library_media_browse_controller
        apply_result = browse._apply
        pending = []
        accepted = []
        next_draft = None

        def hold_completion(result, **kwargs):
            if result.scope.query == "P":
                pending.append((result, kwargs))
                return False
            return apply_result(result, **kwargs)

        monkeypatch.setattr(browse, "_apply", hold_completion)
        await pilot.click("#library-media-filter")
        field = screen.query_one("#library-media-filter", Input)
        canvas = screen.query_one("#library-media-canvas")

        def accept_before_newer_debounce(value: str) -> None:
            if pending and value == next_draft:
                result, kwargs = pending.pop()
                assert apply_result(result, **kwargs), "older result was discarded"
                assert browse.applied_scope.query == "P"
                accepted.append((value, field.value, browse.applied_scope.query))

        canvas.watch(field, "value", accept_before_newer_debounce, init=False)
        try:
            for key, draft in (("r", "Pr"), ("backspace", ""), ("space", "P ")):
                await pilot.press("P")
                await _wait_for_condition(
                    pilot, lambda: bool(pending), message="P completion was not held"
                )
                next_draft = draft
                await pilot.press(key)
                assert accepted[-1] == (draft, draft, "P")
                assert screen.query_one("#library-media-filter", Input) is field
                assert screen.focused is field
                assert field.value == draft
                assert field.cursor_position == len(draft)
                await _settled(screen, pilot, draft.strip())
                assert field.value == draft
                if draft:
                    screen.query_one("#library-media-filter-clear", Button).press()
                    await _settled(screen, pilot, "")
        finally:
            for result, kwargs in pending:
                apply_result(result, **kwargs)
            pending.clear()


@pytest.mark.asyncio
async def test_emptied_page_focus_callback_retains_admitted_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hold both completion boundaries on one real mounted Library screen.

    Actual bound Screen/controller methods and mounted focus owners protect
    their wiring contract. The side-by-side tests qualify results rendering;
    this test deliberately holds the two scheduling boundaries synchronously.
    """
    import dataclasses

    from Tests.UI.test_library_shell import (
        LibraryProductionCSSHarness,
        _build_test_app,
        _seed_conversations,
        _two_conversations,
        _wait_for_selector,
    )
    from tldw_chatbook.UI.Library_Modules import library_media_controller
    from tldw_chatbook.UI.Library_Modules.library_media_state import LibraryMediaState
    from tldw_chatbook.Widgets.Library import LibraryBrowseReaderShell

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, _two_conversations(), media=[])
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=(170, 48)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        recovery = await _wait_for_selector(
            screen, pilot, "#library-media-empty-import"
        )
        browse = screen._library_media_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: browse.applied_result is not None and not browse.loading,
            message="The mounted empty Media page did not settle.",
        )
        shell = screen.query_one(".library-media-route", LibraryBrowseReaderShell)
        reader_focus = Button("Reader focus", id="ownership-reader-focus")
        items_focus = Button("Items focus", id="ownership-items-focus")
        await shell.reader.mount(reader_focus)
        await screen.query_one("#library-media-canvas").mount(items_focus)
        field = screen.query_one("#library-media-filter", Input)
        await pilot.pause()
        assert all(
            widget in screen.focus_chain
            for widget in (reader_focus, items_focus, field, recovery)
        )

        cases = [
            (owner, boundary)
            for owner in (
                "pending-entry",
                "pending-find",
                "settled-reader",
                "settled-items",
                "recovery",
            )
            for boundary in ("results", "focus")
        ] + [("implicit-filter", "results"), ("explicit-filter", "results")]
        empty_session = LibraryMediaState().reader_session
        for new_owner, boundary in cases:
            screen._disarm_library_list_entry_focus()
            screen._media_state.find_focus_pending = False
            initial_focus = field if new_owner.endswith("filter") else reader_focus
            screen.set_focus(initial_focus, scroll_visible=False)
            await pilot.pause()
            assert screen.focused is initial_focus, (new_owner, boundary)

            results_callbacks = []
            focus_callbacks = []
            focus_writes = []
            real_set_focus = screen.set_focus
            real_after_refresh = screen.call_after_refresh

            def hold_results(
                owner, kind, *, then, then_composes=False, _callbacks=results_callbacks
            ):
                assert owner is screen._media_controller and kind == "media"
                _callbacks.append(then)
                return True

            def hold_landing(
                callback,
                *args,
                _callbacks=focus_callbacks,
                _after_refresh=real_after_refresh,
                **kwargs,
            ):
                if "_land_library_media_emptied_page.<locals>.land" in getattr(
                    callback, "__qualname__", ""
                ):
                    assert not args and not kwargs
                    _callbacks.append(callback)
                    return True
                return _after_refresh(callback, *args, **kwargs)

            def record_focus(
                widget, *args, _writes=focus_writes, _set_focus=real_set_focus, **kwargs
            ):
                _writes.append(widget)
                return _set_focus(widget, *args, **kwargs)

            try:
                with monkeypatch.context() as held:
                    held.setattr(
                        library_media_controller, "_sync_library_canvas", hold_results
                    )
                    held.setattr(screen, "call_after_refresh", hold_landing)
                    held.setattr(screen, "set_focus", record_focus)
                    held.setattr(
                        screen._media_controller,
                        "_mounted_library_media_viewer",
                        lambda: None,
                    )
                    screen._media_state.view = "viewer"
                    screen._media_state.reader_session = dataclasses.replace(
                        empty_session,
                        loaded_id="local:media:1",
                        loaded_backing_id=1,
                        selected_id="local:media:1",
                        selected_backing_id=1,
                    )
                    screen._sync_library_media_browse_state(
                        "#library-media-filter"
                        if new_owner == "explicit-filter"
                        else None
                    )
                    assert len(results_callbacks) == 1
                    assert not focus_callbacks and not focus_writes
                    if boundary == "focus":
                        results_callbacks.pop()()
                        assert len(focus_callbacks) == 1
                        assert not focus_writes

                    if new_owner == "pending-entry":
                        screen._library_pending_list_entry_focus = True
                    elif new_owner == "pending-find":
                        screen._media_state.find_focus_pending = True
                    elif new_owner == "settled-reader":
                        # A consumed newer arm returned to the same real control.
                        screen._library_list_entry_focus_generation += 2
                    elif new_owner == "settled-items":
                        real_set_focus(items_focus, scroll_visible=False)

                    if boundary == "results":
                        results_callbacks.pop()()
                    while focus_callbacks:
                        focus_callbacks.pop(0)()
                    expected = (
                        [recovery]
                        if new_owner in {"recovery", "implicit-filter"}
                        else []
                    )
                    if new_owner == "explicit-filter":
                        # The existing explicit restore schedules its focus write.
                        assert screen.focused is field
                    else:
                        assert focus_writes == expected, (new_owner, boundary)
                    if expected:
                        assert screen.focused is recovery
                    assert not results_callbacks and not focus_callbacks
            finally:
                screen._disarm_library_list_entry_focus()
                screen._media_state.find_focus_pending = False
                screen._media_state.reader_session = empty_session
                screen._media_state.view = "list"
            await pilot.pause()
            if new_owner == "explicit-filter":
                assert screen.focused is field


async def test_canvas_follow_ups_fire_on_results_recompose_and_scope_patches_in_place(
    monkeypatch,
):
    """A canvas follow-up fires after a results-only recompose; the scope
    line patches in place; Clear resets filter ownership.

    The follow-up stays queued on the canvas, not on the replaceable results
    owner, so a whole-canvas recompose cannot drop it."""
    host, _app, _service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _settled(screen, pilot, "")
        canvas = screen.query_one("#library-media-canvas")
        fired = []
        canvas.queue_after_recompose(lambda: fired.append("explicit"))
        assert canvas.has_pending_recompose_callback
        canvas.sync_state(canvas.canvas, pager=canvas.pager)
        for _ in range(4):
            await pilot.pause()
        assert fired == ["explicit"]
        assert not canvas.has_pending_recompose_callback

        scope_row = screen.query_one("#library-media-scope-row")
        scope_line_widget = screen.query_one("#library-media-scope-line")
        recomposed = []
        original_refresh = scope_row.refresh

        def track_refresh(*args, **kwargs):
            if kwargs.get("recompose"):
                recomposed.append(True)
            return original_refresh(*args, **kwargs)

        monkeypatch.setattr(scope_row, "refresh", track_refresh)
        updated = replace(
            canvas.canvas,
            scope_line="Media · 2 of 3 · patched in place",
            scope_clearable=canvas.canvas.scope_clearable,
        )
        scope_row.sync_state(updated)
        assert not recomposed
        assert screen.query_one("#library-media-scope-line") is scope_line_widget
        assert scope_line_widget.content == updated.scope_line

        await pilot.click("#library-media-filter")
        await pilot.press("P")
        await _settled(screen, pilot, "P")
        assert canvas._filter_edited is True
        screen.query_one("#library-media-filter-clear", Button).press()
        await _settled(screen, pilot, "")
        assert canvas._filter_edited is False


async def test_zero_result_reset_at_compact_width_reopens_items_stage():
    """Zero-result filter reset at 80x24 updates adaptive layout so Items opens."""
    host, _app, _service = _host()
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _settled(screen, pilot, "")
        assert not screen._media_state.reader_layout.items_open
        screen._media_controller._request_library_media_filter("zzz-no-match")
        await _settled(screen, pilot, "zzz-no-match")
        assert not screen._media_state.reader_session.loaded_id
        assert screen._media_state.reader_layout.items_open is True


@pytest.mark.parametrize("query", ["", "P"], ids=["empty-filter", "active-filter"])
async def test_reset_focus_onto_retained_filter_does_not_disarm_pending_entry_focus(
    query: str,
):
    """Pruning a focused row during pending Media entry must not disarm on chrome reset."""
    host, _app, _service = _host()
    async with host.run_test(size=(160, 44)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _settled(screen, pilot, "")
        if query:
            await pilot.click("#library-media-filter")
            await pilot.press(*query)
            await _settled(screen, pilot, query)
            assert not screen.query_one("#library-media-filter-clear", Button).disabled
        row0 = screen.query_one("#library-media-row-0")
        row0.focus()
        await pilot.pause()
        assert screen.focused is row0

        # Arm pending list-entry focus (same state as resident Media switch / return),
        # then force a results recompose whose removal triggers Textual _reset_focus
        # onto the retained filter bar (filter input or Clear filter button).
        screen._arm_library_list_entry_focus()
        assert screen._library_pending_list_entry_focus is True
        assert screen._library_entry_row_landed is False

        screen._media_controller._sync_library_media_browse_state(None)
        await _wait_for_condition(
            pilot,
            lambda: (
                screen.query_one("#library-media-row-0") is not row0
                and screen.focused is screen.query_one("#library-media-row-0")
            ),
            message=lambda: f"focus did not land on rebuilt row 0: {screen.focused!r}",
        )
        assert screen.focused.id not in {
            "library-media-filter",
            "library-media-filter-clear",
        }


async def test_entry_attempt_inside_results_rebuild_waits_for_the_new_rows(
    monkeypatch,
):
    """An entry attempt between the old rows' removal and the new rows' mount retries.

    The filter outlives a results-only recompose, so in that gap the list only
    looks empty. Landing the empty-list fallback (the filter, with a query in
    force) there ended the entry for good. This is the order the test above
    flaked in under load: the arm's own ``call_after_refresh`` attempt ran in the gap.
    """
    host, _app, _service = _host()
    async with host.run_test(size=(160, 44)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_row_1(screen, pilot)
        await _settled(screen, pilot, "")
        await pilot.click("#library-media-filter")
        await pilot.press("P")
        await _settled(screen, pilot, "P")
        row0 = screen.query_one("#library-media-row-0")
        row0.focus()
        await pilot.pause()
        assert screen.focused is row0

        results = screen.query_one("#library-media-results")
        mount_all = results.mount_all
        attempts: list[bool] = []

        async def attempt_in_the_gap(*args, **kwargs):
            if not attempts:
                attempts.append(not screen.query(".library-media-row"))
                screen._focus_library_list_entry_if_current(
                    screen._library_list_entry_focus_generation
                )
            return await mount_all(*args, **kwargs)

        monkeypatch.setattr(results, "mount_all", attempt_in_the_gap)
        screen._arm_library_list_entry_focus()
        screen._media_controller._sync_library_media_browse_state(None)
        await _wait_for_condition(
            pilot,
            lambda: (
                screen.query_one("#library-media-row-0") is not row0
                and screen.focused is screen.query_one("#library-media-row-0")
            ),
            message=lambda: f"focus did not land on rebuilt row 0: {screen.focused!r}",
            timeout=5.0,
        )
        assert attempts == [True], "the attempt never ran inside the rebuild's gap"


@pytest.mark.parametrize("has_id", [True, False], ids=["with-id", "no-id"])
@pytest.mark.parametrize("preserved", [True, False], ids=["preserved", "explicit"])
async def test_restore_preserved_media_row_handles_rows_and_fallback(
    has_id: bool, preserved: bool
):
    from types import SimpleNamespace
    from tldw_chatbook.UI.Library_Modules.library_media_focus_preservation import (
        restore_preserved_media_row,
    )

    focused_calls: list[tuple[object, bool | None]] = []
    control_calls: list[str] = []

    class _Row:
        def __init__(self, row_id: str | None) -> None:
            self.id = row_id
            self.focusable = True

        def focus(self) -> None:
            focused_calls.append((self, None))

    row = _Row("library-media-row-1" if has_id else None)
    fallback = _Row("library-media-row-0")

    class _Owner:
        def __init__(self) -> None:
            self.focused = None
            self._library_pending_list_entry_focus = False
            self._media_state = SimpleNamespace(find_focus_pending=False)
            self._library_notes_programmatic_focus_target = None

        def query(self, _selector: str):
            return [row]

        def query_one(self, selector: str, _cls=None):
            assert selector == "#library-media-row-0"
            return fallback

        def set_focus(self, target, *, scroll_visible: bool = True) -> None:
            assert self._library_notes_programmatic_focus_target is target
            self.focused = target
            focused_calls.append((target, scroll_visible))

        def _focus_library_control(self, selector: str) -> None:
            control_calls.append(selector)

    owner = _Owner()
    restore_preserved_media_row(
        owner, lambda rows, _mid: rows[0], "m1", "#library-media-row-0", preserved
    )
    if preserved:
        assert focused_calls == [(row, False)]
    else:
        assert focused_calls == [(row, None)]

    focused_calls.clear()
    control_calls.clear()
    owner.focused = None
    restore_preserved_media_row(
        owner, lambda _rows, _mid: None, "missing", "#library-media-row-0", preserved
    )
    if preserved:
        assert focused_calls == [(fallback, False)]
        assert control_calls == []
    else:
        assert control_calls == ["#library-media-row-0"]


async def test_preserved_media_row_focus_carries_across_loading_reset_onto_retained_chrome():
    from types import SimpleNamespace
    from tldw_chatbook.UI.Library_Modules.library_media_focus_preservation import (
        handle_library_focus_reset,
        note_media_reset_landing,
        resolve_preserved_media_row_focus,
        restore_preserved_media_row,
    )
    from tldw_chatbook.UI.Library_Modules.library_media_state import LibraryMediaState

    class _Widget:
        def __init__(self, widget_id: str, media_id: str | None = None) -> None:
            self.id = widget_id
            self.media_id = media_id
            self.focusable = True

        def has_class(self, _name: str) -> bool:
            return False

    row15 = _Widget("library-media-row-15", media_id="local:media:15")
    rebuilt15 = _Widget("library-media-row-2", media_id="local:media:15")
    filter_input = _Widget("library-media-filter")
    other_button = _Widget("library-other-btn")
    focused_targets: list[object] = []

    class _Owner:
        def __init__(self) -> None:
            self._media_state = LibraryMediaState()
            self._library_selected_row_id = "media"
            self._library_entry_row_landed = True
            self._library_notes_programmatic_focus_target = None
            self._library_reset_landing = None
            self._library_pending_list_entry_focus = False
            self._library_media_browse_controller = SimpleNamespace(loading=True)
            self.focused = None
            self._rows: list[_Widget] = []

        def query(self, _selector: str):
            return list(self._rows)

        def set_focus(self, target, *, scroll_visible: bool = True) -> None:
            self.focused = target
            focused_targets.append((target, scroll_visible))

    owner = _Owner()
    # 1. Loading sync saves the focused Media row's stable identity.
    assert resolve_preserved_media_row_focus(
        owner, row15, "#library-media-row-15", "local:media:15", True
    ) == ("#library-media-row-15", "local:media:15", True)
    assert owner._media_state.pending_row_focus == (
        "local:media:15",
        "#library-media-row-15",
        True,
    )

    # 2. Loading recompose prunes rows and Textual resets focus to retained filter chrome.
    assert not handle_library_focus_reset(
        owner,
        filter_input,
        filter_input,
        browse_notes_id="notes",
        browse_media_id="media",
        grip_class="grip",
    )
    assert owner._media_state.pending_row_focus_reset_target is filter_input

    # 3. Loading-state callback keeps saved identity while rows are pruned.
    restore_preserved_media_row(
        owner,
        lambda rows, mid: next((r for r in rows if r.media_id == mid), None),
        "local:media:15",
        "#library-media-row-15",
        True,
    )
    assert owner._media_state.pending_row_focus == (
        "local:media:15",
        "#library-media-row-15",
        True,
    )

    # 4. Settled sync sees retained filter reset and carries the saved row identity.
    owner._library_media_browse_controller.loading = False
    owner._rows = [rebuilt15]
    assert resolve_preserved_media_row_focus(
        owner, filter_input, "#library-media-filter", None, True
    ) == ("#library-media-row-15", "local:media:15", True)

    # 5. Settled restore focuses rebuilt row and clears pending state.
    restore_preserved_media_row(
        owner,
        lambda rows, mid: next((r for r in rows if r.media_id == mid), None),
        "local:media:15",
        "#library-media-row-15",
        True,
    )
    assert focused_targets == [(rebuilt15, False)]
    assert owner._media_state.pending_row_focus is None
    assert owner._media_state.pending_row_focus_reset_target is None

    # 6. Explicit focus elsewhere clears any pending carry.
    resolve_preserved_media_row_focus(
        owner, row15, "#library-media-row-15", "local:media:15", True
    )
    handle_library_focus_reset(
        owner,
        other_button,
        None,
        browse_notes_id="notes",
        browse_media_id="media",
        grip_class="grip",
    )
    assert owner._media_state.pending_row_focus is None
    assert owner._media_state.pending_row_focus_reset_target is None

    # 7. Withdrawing pending row focus (user click/key/Input.Changed in filter)
    # prevents a settling refresh from stealing focus back to the row.
    resolve_preserved_media_row_focus(
        owner, row15, "#library-media-row-15", "local:media:15", True
    )
    handle_library_focus_reset(
        owner,
        filter_input,
        filter_input,
        browse_notes_id="notes",
        browse_media_id="media",
        grip_class="grip",
    )
    owner._media_state.clear_pending_row_focus()
    assert resolve_preserved_media_row_focus(
        owner, filter_input, "#library-media-filter", None, True
    ) == ("#library-media-filter", None, True)

    # 8. Review r1 M2, forced order: a repeated focus event on the parked
    # filter (no reset landing) keeps the carry; the user's click withdraws it
    # before the reset's own focus event reaches the screen. That late event
    # leaves the filter as the user's, and the queued restore keeps it there.
    owner.focused = filter_input
    note_media_reset_landing(owner, row15, filter_input, browse_media_id="media")
    handle_library_focus_reset(
        owner,
        filter_input,
        None,
        browse_notes_id="notes",
        browse_media_id="media",
        grip_class="grip",
    )
    assert owner._media_state.pending_row_focus is not None
    owner._media_state.clear_pending_row_focus()
    handle_library_focus_reset(
        owner,
        filter_input,
        filter_input,
        browse_notes_id="notes",
        browse_media_id="media",
        grip_class="grip",
    )
    focused_targets.clear()
    restore_preserved_media_row(
        owner,
        lambda rows, mid: next((r for r in rows if r.media_id == mid), None),
        "local:media:15",
        "#library-media-row-15",
        True,
    )
    assert focused_targets == []
    assert owner.focused is filter_input


def _hold_canvas_follow_ups(canvas, held: list, holding: list | None = None) -> list:
    """Queue the canvas's post-recompose follow-ups into ``held`` unrun.

    Holding them lets a test deliver the user's input after the results
    repaint (prune, Textual's reset) and before the restore, the order a click
    or key arriving during ``await super().recompose()`` produces. Clear the
    returned flag's only item to stop holding.
    """
    holding = [True] if holding is None else holding
    original = canvas.queue_after_recompose

    def hold(callback):
        if callback is None or not holding[0]:
            return original(callback)
        return original(lambda cb=callback: held.append(cb))

    canvas.queue_after_recompose = hold
    return holding


def _hold_media_restores(screen, held: list) -> list:
    """Hold both routes of the browse sync's restore until the flag clears.

    The canvas's follow-ups, and the Reader viewer's: a sync that also changes
    the viewer's inputs queues task-31567's restore on the viewer's own hook.
    Holding only the canvas let that restore run inside the window, before the
    user's input (a probe on #3569's round 4: 7 of 24 runs under load).
    """
    holding = _hold_canvas_follow_ups(screen.query_one("#library-media-canvas"), held)
    for viewer in screen.query("#library-media-viewer"):
        _hold_canvas_follow_ups(viewer, held, holding)
    return holding


def _run_held(held: list) -> None:
    for _ in range(20):
        if not held:
            return
        held.pop(0)()


async def _wait_for_reader_settled_on(screen, pilot, row) -> None:
    """Wait until the Reader has loaded ``row`` and its viewer repaint is done."""

    def settled() -> bool:
        session = screen._media_state.reader_session
        return (
            session.pending_request is None
            and session.loaded_id == session.selected_id == row.media_id
            and not any(
                viewer.has_pending_recompose_callback or viewer._recompose_required
                for viewer in screen.query("#library-media-viewer")
            )
        )

    await _wait_for_condition(
        pilot,
        settled,
        message=lambda: f"the Reader never settled: {screen._media_state.reader_session!r}",
    )


class _Cover(ModalScreen):
    """A dialog pushed over Library and popped again (its suspend and resume)."""

    def compose(self):
        yield Static("cover")


async def _deliver_window_input(user_input: str, host, screen, pilot) -> None:
    """Deliver one input while the restore is held (``"no-input"``: none)."""
    if user_input == "click":
        await pilot.click("#library-media-filter")
    elif user_input == "wheel":
        row = screen.query_one(".library-media-row")
        screen.post_message(
            events.MouseScrollDown(row, 0, 0, 0, 1, 0, False, False, False)
        )
        await pilot.pause()
    elif user_input == "title-click":
        await pilot.click("#library-media-title")
    elif user_input == "modal":
        await host.push_screen(_Cover())
        await pilot.pause()
        host.pop_screen()
        await pilot.pause()
        browse = screen._library_media_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: screen.is_current
            and not browse.loading
            and browse.requested_scope == browse.applied_scope,
            message="the resume's Media refresh never settled",
        )
    elif user_input == "rail-search":
        await pilot.click("#library-search-input")
    for _ in range(3):
        await pilot.pause()


#: Where focus ends for each input in the window. Only input that lands on the
#: chrome the reset parked focus on keeps it there (r1 M2). A wheel, a click on
#: text and a dialog choose nothing, so the row comes back as on dev (r2 N1).
#: A control held outside Media's panes is the user's (r2 N2).
_ROW_RESTORE_ENDS = {
    "no-input": "library-media-row-1",
    "click": "library-media-filter",
    "wheel": "library-media-row-1",
    "title-click": "library-media-row-1",
    "modal": "library-media-row-1",
    "rail-search": "library-search-input",
}


@pytest.mark.parametrize("user_input", list(_ROW_RESTORE_ENDS))
async def test_row_restore_leaves_focus_the_user_put_on_the_filter(
    tmp_path, user_input
):
    """Review r1 M2 and r2 N1/N2 (#3569): a held row restore and the input before it.

    The browse-state sync binds the focused row's carry into its follow-up.
    The results repaint prunes the row and Textual parks focus on the retained
    filter. A click there withdraws the carry, and the held restore must then
    leave focus on the filter. Input that chooses nothing leaves the carry, and
    the row comes back; a click outside Media keeps that control.
    """
    from Tests.UI.test_library_media_cross_page_selection import (
        _browse_real,
        _real_host,
    )

    host, screen, db, _notified = _real_host(tmp_path, items=3)
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            await _browse_real(screen, pilot)
            await _wait_for_condition(
                pilot,
                lambda: getattr(screen.focused, "id", None) == "library-media-row-0",
                message=lambda: f"entry never landed row 0: {screen.focused!r}",
            )
            await pilot.press("down")
            row = screen.query_one("#library-media-row-1", Button)
            await _wait_for_condition(
                pilot, lambda: screen.focused is row, message="Down never reached row 1"
            )
            # Down selects row 1 for the Reader after a short settle. Its load
            # and the viewer repaint restore focus off the parked filter too, so
            # they must finish before the window opens.
            await _wait_for_reader_settled_on(screen, pilot, row)
            held: list = []
            holding = _hold_media_restores(screen, held)
            screen._media_controller._sync_library_media_browse_state(None)
            await _wait_for_condition(
                pilot,
                lambda: bool(held)
                and screen.query_one("#library-media-row-1") is not row,
                message="the results repaint never queued its follow-up",
            )
            field = screen.query_one("#library-media-filter", Input)
            assert screen.focused is field
            assert screen._media_state.pending_row_focus is not None
            await _deliver_window_input(user_input, host, screen, pilot)
            if user_input == "click":
                assert screen._media_state.pending_row_focus is None
            holding[0] = False
            _run_held(held)
            for _ in range(6):
                await pilot.pause()
            assert getattr(screen.focused, "id", None) == _ROW_RESTORE_ENDS[user_input]
    finally:
        db.close_connection()


#: The default restore (the Keywords chooser's add control, pruned by leaving
#: Select) lands the list entry, row 0, unless the user chose the filter.
_DEFAULT_RESTORE_ENDS = {
    "no-input": "library-media-row-0",
    "click": "library-media-filter",
    "wheel": "library-media-row-0",
    "title-click": "library-media-row-0",
}


@pytest.mark.parametrize("user_input", list(_DEFAULT_RESTORE_ENDS))
async def test_default_restore_moves_off_the_parked_filter_unless_the_user_chose_it(
    tmp_path, user_input
):
    """Review r2 N1 (#3569): a wheel or a click on text does not keep the parked filter."""
    from Tests.UI.test_library_media_cross_page_selection import (
        _browse_real,
        _real_host,
        _select_real_rows,
    )
    from Tests.UI.test_library_media_editor_dirty_escape import _terminal_click
    from Tests.UI.test_library_shell import _wait_for_selector

    host, screen, db, _notified = _real_host(tmp_path, items=3)
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            await _browse_real(screen, pilot)
            await _select_real_rows(screen, pilot, 2)
            opener = await _wait_for_selector(
                screen, pilot, "#library-media-keywords-selected"
            )
            await _terminal_click(host, pilot, opener)
            await _wait_for_condition(
                pilot,
                lambda: getattr(screen.focused, "id", None)
                == "library-media-keyword-add",
                message=lambda: f"chooser never focused: {screen.focused!r}",
            )
            held: list = []
            holding = _hold_media_restores(screen, held)
            await pilot.press("s")
            await _wait_for_condition(
                pilot,
                lambda: bool(held) and not screen._media_state.select_mode,
                message="leaving Select never queued the restore",
            )
            assert screen.focused is screen.query_one("#library-media-filter", Input)
            assert screen._media_state.pending_row_focus is not None
            await _deliver_window_input(user_input, host, screen, pilot)
            holding[0] = False
            _run_held(held)
            for _ in range(6):
                await pilot.pause()
            assert getattr(screen.focused, "id", None) == _DEFAULT_RESTORE_ENDS[user_input]
    finally:
        db.close_connection()


async def test_a_filter_key_withdraws_the_carry_before_its_changed_event(tmp_path):
    """Review r1 M3 (#3569): the native write itself withdraws the carry.

    Forced order: the parked restore runs from a value watcher on the key's
    synchronous write, before the queued ``Input.Changed`` (whose handler also
    clears the carry) reaches the controller. The character must stay in the
    box with focus.
    """
    from Tests.UI.test_library_media_cross_page_selection import (
        _browse_real,
        _real_host,
        _select_real_rows,
    )
    from Tests.UI.test_library_media_editor_dirty_escape import _terminal_click
    from Tests.UI.test_library_shell import _wait_for_selector

    host, screen, db, _notified = _real_host(tmp_path, items=3)
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            await _browse_real(screen, pilot)
            await _select_real_rows(screen, pilot, 2)
            opener = await _wait_for_selector(
                screen, pilot, "#library-media-keywords-selected"
            )
            await _terminal_click(host, pilot, opener)
            await _wait_for_condition(
                pilot,
                lambda: getattr(screen.focused, "id", None)
                == "library-media-keyword-add",
                message=lambda: f"chooser never focused: {screen.focused!r}",
            )
            canvas = screen.query_one("#library-media-canvas")
            held: list = []
            holding = _hold_media_restores(screen, held)
            await pilot.press("s")
            await _wait_for_condition(
                pilot,
                lambda: bool(held) and not screen._media_state.select_mode,
                message="leaving Select never queued the restore",
            )
            field = screen.query_one("#library-media-filter", Input)
            assert screen.focused is field
            assert screen._media_state.pending_row_focus is not None
            ran_at: list = []

            def restore_on_write(value: str) -> None:
                if value == "q" and not ran_at:
                    ran_at.append(screen._media_state.pending_row_focus)
                    holding[0] = False
                    _run_held(held)

            canvas.watch(field, "value", restore_on_write, init=False)
            await pilot.press("q")
            for _ in range(6):
                await pilot.pause()
            assert ran_at == [None]
            assert field.value == "q"
            assert screen.focused is field
    finally:
        db.close_connection()
