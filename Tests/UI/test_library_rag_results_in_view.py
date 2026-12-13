"""Sources take two rows and results land in view (TASK-34000.34 L-23, AC#5, AC#6).

At 100x30 the four Sources toggles took three rows each, so a run left the
Answer or Evidence heading on the panel's last row with its first line below
the fold. The toggles now share a two-column grid; the run lands the Answer
or Evidence heading and its first line in view while the focused control
stays painted (TASK-32751).

The run test also pins the painted Sources strip at two rows or fewer, so a
taller strip that still squeezes the heading in fails AC#5's pin too, not
only AC#6's. AC#5 names 100x30 and 120x36; 80x24 and 160x45 pin the
measured behaviour at the narrowest and the large size (coordinator ruling
before review; the brief specifies nothing at 80x24).

Real app, production stylesheet (rebuild the bundle after any .tcss edit),
one boot per test. A counting retrieval fake and a recording answer callable
stand at the seams. The click trigger posts the terminal's MouseDown/MouseUp
(lesson TASK-33003.12); focus writes are recorded (lesson TASK-41601).
"""

from __future__ import annotations

import asyncio

import pytest
from textual import events
from textual.pilot import _get_mouse_message_arguments
from textual.widgets import Button, Input, Static

from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_library_rag_result_focus import _assert_painted
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _seed_conversations,
    _StaticLibraryRagSearchService,
    _two_conversations,
    _two_media_items,
    _wait_for_library_rag_query_ready,
    _wait_for_library_shell,
    _wait_for_selector,
)
from Tests.UI.test_product_maturity_gate16_library_search_rag import (
    _rag_result_fixture,
    _ready_library_rag_provider,  # noqa: F401 - shared autouse fixture (openai · gpt-4.1-mini)
    _switch_to_rag_mode,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

ANSWER = "The incident was caused by an expired credential. [S1]"


def _host():
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=[{"id": "note-42", "title": "Incident Review"}],
        media=_two_media_items(),
    )
    service = _StaticLibraryRagSearchService(_rag_result_fixture())
    app.library_rag_search_service = service
    answers: list[dict] = []

    def answer(**kwargs):
        answers.append(kwargs)
        return ANSWER

    app.library_rag_answer_chat = answer
    return LibraryProductionCSSHarness(app), service, answers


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


def _painted(screen) -> str:
    return " ".join(strip.text for strip in screen._compositor.render_strips())


def _painted_region(host, region) -> str:
    strips = list(host.screen._compositor.render_strips())
    return "\n".join(
        strips[y].crop(region.x, region.right).text
        for y in range(region.y, min(region.bottom, len(strips)))
    )


def _record_focus_writes(monkeypatch, screen) -> list[str]:
    writes: list[str] = []
    real_set_focus = screen.set_focus

    def recording_set_focus(widget, *args, **kwargs):
        writes.append(getattr(widget, "id", None) or "")
        return real_set_focus(widget, *args, **kwargs)

    monkeypatch.setattr(screen, "set_focus", recording_set_focus)
    return writes


async def _open_search(host, pilot):
    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    screen.query_one("#library-row-browse-search").press()
    await _wait_for_selector(screen, pilot, "#library-rag-query-input")
    await _settle(screen, pilot)
    return screen


@pytest.mark.parametrize("size", [(80, 24), (100, 30), (120, 36), (160, 45)])
@pytest.mark.parametrize("mode", ["search", "rag"])
@pytest.mark.parametrize("trigger", ["enter-in-query", "click-run"])
async def test_run_lands_heading_and_first_line_in_view(monkeypatch, size, mode, trigger):
    """AC#5: the Answer (rag) or Evidence (search) heading and its first line
    are painted when the run completes, with no scrolling by the user, and
    the focused control stays painted (TASK-32751)."""
    host, service, answers = _host()
    async with host.run_test(size=size) as pilot:
        screen = await _open_search(host, pilot)
        if mode == "rag":
            await _switch_to_rag_mode(screen, pilot)
            await _settle(screen, pilot)
        field = screen.query_one("#library-rag-query-input", Input)
        field.value = "Why did the incident happen?"
        await _wait_for_library_rag_query_ready(screen, pilot, field.value)
        writes = _record_focus_writes(monkeypatch, screen)
        if trigger == "enter-in-query":
            field.focus()
            await pilot.pause()
            await pilot.press("enter")
        else:
            run = screen.query_one("#library-rag-run-query", Button)
            _assert_painted(screen, run)
            point = (run.region.x + 2, run.region.y)
            arguments = _get_mouse_message_arguments(screen, point, button=1)
            host.post_message(events.MouseDown(**arguments))
            host.post_message(events.MouseUp(**arguments))
        if mode == "rag":
            await _until(
                pilot,
                lambda: len(answers) == 1 and screen.query("#library-rag-answer-text"),
                "the RAG Answer never landed",
            )
        else:
            await _wait_for_selector(screen, pilot, "#library-rag-results-count-line")
        await _settle(screen, pilot)

        assert len(service.calls) == 1
        stray = [
            w
            for w in writes
            if w.startswith("library-rag-scope-toggle-")
            or w == "library-rag-mode-toggle"
            or w == ""
        ]
        assert not stray, writes  # PF3: never a toggle, never None
        assert screen.focused is field, writes
        _assert_painted(screen, field)
        if mode == "rag":
            _assert_painted(screen, screen.query_one("#library-rag-answer-heading"))
            assert "The incident was caused" in _painted(screen)
        else:
            # AC#5's "first line" of Evidence is the count line,
            # "1 result for '…'.", directly under the heading (pre-flight T5).
            _assert_painted(screen, screen.query_one("#library-rag-results-heading"))
            _assert_painted(screen, screen.query_one("#library-rag-results-count-line"))
        # The spec's two-row Sources, painted, not merely a heading that still
        # fits: a 10-row strip passed the checks above at 100x30.
        strip = screen.query_one("#library-rag-scope-toggles")
        _assert_painted(screen, strip)
        assert strip.region.height <= 2, strip.region


@pytest.mark.parametrize("size", [(80, 24), (100, 30), (120, 36), (160, 45)])
async def test_sources_toggles_share_rows_without_gaps(size):
    """AC#6: four toggles, no blank rows between them, sharing rows -- at
    most two rows at 100 columns -- and every label painted whole."""
    host, _service, _answers = _host()
    async with host.run_test(size=size) as pilot:
        screen = await _open_search(host, pilot)
        toggles = list(screen.query(".library-rag-scope-toggle"))
        assert [t.id for t in toggles] == [
            f"library-rag-scope-toggle-{s}"
            for s in ("notes", "media", "conversations", "prompts")
        ]
        rows = sorted({t.region.y for t in toggles})
        assert len(rows) <= 2, rows
        assert rows == list(range(rows[0], rows[0] + len(rows))), rows
        assert any(sum(t.region.y == y for t in toggles) >= 2 for y in rows)
        for toggle in toggles:
            assert toggle.region.height == 1, toggle.region
            assert str(toggle.label) in _painted_region(host, toggle.region), toggle.id


async def test_search_count_line_lands_in_view_with_one_more_row_above(monkeypatch):
    """Final re-review Minor A. At 80x24, with focus in the query box, the
    Evidence count line landed on the panel's last row by layout alone: the
    results-arrival `scroll_visible` of the heading computes its scroll from
    the layout before the results refresh, and the line it uncovers under
    the heading was the in-flight line's row. A row above the results that
    appears in that same refresh -- #4026's longer scope summary wrapping is
    a likely source -- pushed the count line one row below the fold. (A row
    present before the run is laid out in time, so it never did.) The run now
    reveals the Evidence heading and its count line beside the focused query
    box on the painted layout. The extra row is a 1-row Static mounted above
    Sources as the results land."""
    host, service, _answers = _host()
    async with host.run_test(size=(80, 24)) as pilot:
        screen = await _open_search(host, pilot)
        panel = screen.query_one("#library-search-rag-panel")
        refresh_results = screen._refresh_library_rag_results_widgets

        async def refresh_then_grow_a_row(panel_state):
            await refresh_results(panel_state)
            if panel_state.results and not screen.query("#test-extra-row"):
                await panel.mount(
                    Static("one more row", id="test-extra-row"),
                    before="#library-rag-source-scope",
                )

        monkeypatch.setattr(
            screen, "_refresh_library_rag_results_widgets", refresh_then_grow_a_row
        )
        field = screen.query_one("#library-rag-query-input", Input)
        field.value = "Why did the incident happen?"
        await _wait_for_library_rag_query_ready(screen, pilot, field.value)
        writes = _record_focus_writes(monkeypatch, screen)
        field.focus()
        await pilot.pause()
        await pilot.press("enter")
        await _wait_for_selector(screen, pilot, "#library-rag-results-count-line")
        await _settle(screen, pilot)
        assert len(service.calls) == 1
        extra = screen.query_one("#test-extra-row")
        assert extra.region.height == 1, extra.region  # the one more row is laid out
        assert screen.focused is field, writes
        _assert_painted(screen, field)
        _assert_painted(screen, screen.query_one("#library-rag-results-heading"))
        _assert_painted(screen, screen.query_one("#library-rag-results-count-line"))
