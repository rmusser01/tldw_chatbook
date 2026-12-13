"""Select evidence keeps the keyboard where it was (TASK-34000.34 L-17, AC#4).

Before: pressing "Select evidence" rebuilt every evidence card. The pressed
control was removed, Textual moved focus to the nearest focusable before it
-- the last Sources toggle -- and scrolled the panel up to it; the next Enter
flipped that source, silently narrowing the search. Now a selection is shown
in place.

Real app, production stylesheet, one boot per test. The only fake is the
counting retrieval seam (Search mode never calls a provider). Every focus
write is recorded (lesson TASK-41601): an end-state check alone passes while
focus visits a Sources toggle on the way. The click route posts the
terminal's own MouseDown/MouseUp (lesson TASK-33003.12).
"""

from __future__ import annotations

import asyncio

import pytest
from textual import events
from textual.pilot import _get_mouse_message_arguments
from textual.widgets import Button, Input

from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_library_rag_result_focus import _assert_painted
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _seed_conversations,
    _StaticLibraryRagSearchService,
    _two_media_items,
    _wait_for_library_rag_query_ready,
    _wait_for_library_shell,
    _wait_for_selector,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

_CARDS = 6


def _thesis_results() -> dict:
    return {
        "results": [
            {
                "document_title": f"Thesis chapter {n}",
                "snippet": f"Thesis evidence {n}.",
                "score": "0.9",
                "source_id": f"note-{n}",
                "chunk_id": f"chunk-{n}",
                "provenance": {"source_type": "note"},
            }
            for n in range(1, _CARDS + 1)
        ]
    }


def _host():
    app = _build_test_app()
    _seed_conversations(
        app,
        [],
        notes=[
            {"id": f"note-{n}", "title": f"Thesis chapter {n}"}
            for n in range(1, _CARDS + 1)
        ],
        media=_two_media_items(),
    )
    service = _StaticLibraryRagSearchService(_thesis_results())
    app.library_rag_search_service = service
    return LibraryProductionCSSHarness(app), service


async def _settle(screen, pilot) -> None:
    await asyncio.wait_for(screen.workers.wait_for_complete(), timeout=10)
    await pilot.wait_for_scheduled_animations()
    await pilot.pause()


async def _until(pilot, predicate, message: str, *, attempts: int = 200) -> None:
    for _ in range(attempts):
        if predicate():
            await pilot.pause()
            return
        await pilot.pause(0.02)
    raise AssertionError(message)


def _painted_label(screen, button: Button) -> str:
    """The text the terminal paints on `button`'s row, cropped to its region.

    The label property is not what the user reads: the AC#10 live run
    (2026-12-13) showed the property "Selected evidence" while the screen
    painted "Selected", because an in-place relabel kept the old width.
    The focused button's edge glyphs (``┃``) are not part of its label.
    """
    strips = list(screen._compositor.render_strips())
    row = strips[button.region.y].crop(button.region.x, button.region.right)
    return row.text.strip().strip("┃").strip()


def _record_focus_writes(monkeypatch, screen) -> list[str]:
    """Record every focus write from here on (lesson TASK-41601)."""
    writes: list[str] = []
    real_set_focus = screen.set_focus

    def recording_set_focus(widget, *args, **kwargs):
        writes.append(getattr(widget, "id", None) or "")
        return real_set_focus(widget, *args, **kwargs)

    monkeypatch.setattr(screen, "set_focus", recording_set_focus)
    return writes


async def _boot_with_thesis_results(host, pilot):
    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    screen.query_one("#library-row-browse-search").press()
    await _wait_for_selector(screen, pilot, "#library-rag-query-input")
    field = screen.query_one("#library-rag-query-input", Input)
    field.value = "thesis"
    await _wait_for_library_rag_query_ready(screen, pilot, "thesis")
    field.focus()
    await pilot.pause()
    await pilot.press("enter")
    await _wait_for_selector(screen, pilot, f"#library-rag-result-card-{_CARDS - 1}")
    await _settle(screen, pilot)
    return screen


@pytest.mark.parametrize("size", [(100, 30), (160, 45)])
@pytest.mark.parametrize("route", ["button-enter", "button-click", "card-enter"])
async def test_select_evidence_keeps_focus_label_and_scroll(monkeypatch, size, route):
    """AC#4: after Select evidence on card 3, focus stays on that card's
    control, now labelled "Selected evidence", the panel does not scroll,
    and the next Enter toggles no Sources checkbox."""
    host, service = _host()
    async with host.run_test(size=size) as pilot:
        screen = await _boot_with_thesis_results(host, pilot)
        panel = screen.query_one("#library-search-rag-panel")
        target_id = (
            "library-rag-result-card-2"
            if route == "card-enter"
            else "library-rag-select-result-2"
        )
        target = screen.query_one(f"#{target_id}")
        target.focus()
        await _settle(screen, pilot)
        assert screen.focused is target
        _assert_painted(screen, target)
        offset = panel.scroll_offset
        # The old remount's jump up to the Sources toggle cannot show from
        # the top: start scrolled, so the scroll comparison below has teeth.
        assert offset.y > 0, offset
        writes = _record_focus_writes(monkeypatch, screen)

        if route == "button-click":
            point = (target.region.x + 2, target.region.y)
            arguments = _get_mouse_message_arguments(screen, point, button=1)
            host.post_message(events.MouseDown(**arguments))
            host.post_message(events.MouseUp(**arguments))
        else:
            await pilot.press("enter")
        await _until(
            pilot,
            lambda: str(
                screen.query_one("#library-rag-select-result-2", Button).label
            )
            == "Selected evidence",
            "Select evidence never relabelled card 3",
        )
        await _settle(screen, pilot)

        toggles = [w for w in writes if w.startswith("library-rag-scope-toggle-")]
        assert not toggles, f"focus visited a Sources toggle: {writes}"
        # Only the pressed control is ever focused, not just "no toggle".
        assert set(writes) <= {target_id}, f"focus was written elsewhere: {writes}"
        assert screen.focused is not None and screen.focused.id == target_id, writes
        assert panel.scroll_offset == offset
        _assert_painted(screen, screen.focused)
        select = screen.query_one("#library-rag-select-result-2", Button)
        _assert_painted(screen, select)
        assert _painted_label(screen, select) == "Selected evidence"
        assert screen.query_one("#library-rag-result-2").has_class("is-selected")
        use = screen.query_one("#library-rag-use-selected-in-console", Button)
        children = list(screen.query_one("#library-rag-results").children)
        card = screen.query_one("#library-rag-result-card-2")
        assert children.index(use) == children.index(card) + 1

        # The next Enter is the user's: it selects again, never narrows scope.
        await pilot.press("enter")
        await _settle(screen, pilot)
        assert screen._rag_search_state.scope_deselected == set()
        assert screen.focused is not None and screen.focused.id == target_id
        assert set(writes) <= {target_id}, f"focus was written elsewhere: {writes}"
        assert len(service.calls) == 1


async def test_a_stale_card_set_still_selects_the_right_row():
    """Guard (Review Focus 5): a newer outcome is applied but its refresh has
    not run, so the mounted cards are not the current rows. The selection
    must land on the row the state names, never on the stale card at that
    index."""
    host, _service = _host()
    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _boot_with_thesis_results(host, pilot)
        screen._rag_search_state.results = tuple(
            reversed(screen._rag_search_state.results)
        )
        screen.query_one("#library-rag-select-result-2", Button).press()
        await _until(
            pilot,
            lambda: screen._rag_search_state.selected_result_id != "",
            "no selection was recorded",
        )
        await _settle(screen, pilot)
        expected = screen._library_rag_panel_state().results[2]
        assert screen._rag_search_state.selected_result_id == expected.result_id
        selected = list(screen.query(".library-rag-result-row.is-selected"))
        assert [row.id for row in selected] == ["library-rag-result-2"]
        assert expected.title in str(selected[0].render())
        labels = [str(b.label) for b in screen.query(".library-rag-result-action")]
        assert labels.count("Selected evidence") == 1


@pytest.mark.parametrize("route", ["button-enter", "button-click"])
async def test_moving_the_selection_down_keeps_focus_and_scroll(monkeypatch, route):
    """Pre-flight PF4 (Review Focus 6). The first card (index 0) is selected
    first, so its Use in Console button sits ABOVE the fourth card (index 3).
    Selecting the fourth removes that button -- the content above the
    focused control shrinks -- and focus and the panel's scroll offset must
    still hold (AC#4)."""
    host, service = _host()
    async with host.run_test(size=(100, 30)) as pilot:
        screen = await _boot_with_thesis_results(host, pilot)
        screen.query_one("#library-rag-select-result-0", Button).focus()
        await _settle(screen, pilot)
        await pilot.press("enter")
        await _until(
            pilot,
            lambda: str(screen.query_one("#library-rag-select-result-0", Button).label)
            == "Selected evidence",
            "card 1 was never selected",
        )
        await _settle(screen, pilot)
        results = screen.query_one("#library-rag-results")
        children = list(results.children)
        use = screen.query_one("#library-rag-use-selected-in-console", Button)
        card0 = screen.query_one("#library-rag-result-card-0")
        assert children.index(use) == children.index(card0) + 1

        panel = screen.query_one("#library-search-rag-panel")
        target = screen.query_one("#library-rag-select-result-3", Button)
        target.focus()
        await _settle(screen, pilot)
        _assert_painted(screen, target)
        offset = panel.scroll_offset
        assert offset.y > 0, offset  # start scrolled: the scroll check has teeth
        writes = _record_focus_writes(monkeypatch, screen)
        if route == "button-click":
            point = (target.region.x + 2, target.region.y)
            arguments = _get_mouse_message_arguments(screen, point, button=1)
            host.post_message(events.MouseDown(**arguments))
            host.post_message(events.MouseUp(**arguments))
        else:
            await pilot.press("enter")
        await _until(
            pilot,
            lambda: str(screen.query_one("#library-rag-select-result-3", Button).label)
            == "Selected evidence",
            "Select evidence never relabelled card 4",
        )
        await _settle(screen, pilot)

        stray = [
            w
            for w in writes
            if w.startswith("library-rag-scope-toggle-") or w == "library-rag-mode-toggle"
        ]
        assert not stray, f"focus visited another control: {writes}"
        assert set(writes) <= {"library-rag-select-result-3"}, (
            f"focus was written elsewhere: {writes}"
        )
        assert screen.focused is not None
        assert screen.focused.id == "library-rag-select-result-3", writes
        assert panel.scroll_offset == offset
        _assert_painted(screen, screen.focused)
        assert (
            str(screen.query_one("#library-rag-select-result-0", Button).label)
            == "Select evidence"
        )
        uses = list(screen.query("#library-rag-use-selected-in-console"))
        assert len(uses) == 1
        children = list(results.children)
        card3 = screen.query_one("#library-rag-result-card-3")
        assert children.index(uses[0]) == children.index(card3) + 1
        assert len(service.calls) == 1
