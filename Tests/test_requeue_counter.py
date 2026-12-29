"""The request counter reports loops, and only loops."""

from __future__ import annotations

import asyncio
from collections import Counter

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Static

from Tests.requeue_counter import count_requeues, over_limit

LIMIT = 100


class _FourWidgets(App[None]):
    def compose(self) -> ComposeResult:
        for number in range(4):
            yield Static(id=f"widget-{number}")


async def _wait_over_limit(counts: Counter[str]) -> list[str]:
    for _ in range(1000):
        if found := over_limit(counts, LIMIT):
            return found
        await asyncio.sleep(0.02)
    raise AssertionError(f"nothing went over the limit: {counts.most_common(3)}")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ("after refresh", "timer"))
async def test_a_callback_that_asks_for_itself_again_is_reported(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """A layout wait written the wrong way, and one paced by a short timer."""
    counts = count_requeues(monkeypatch)
    app = _FourWidgets()

    def again() -> None:
        if kind == "timer":
            app.set_timer(0.001, again)
        else:
            app.call_after_refresh(again)

    async with app.run_test():
        counts.clear()
        with app.batch_update():
            await asyncio.sleep(0.1)
            assert over_limit(counts, LIMIT) == []
            again()
            assert "again" in (await _wait_over_limit(counts))[0]
        app.exit()


@pytest.mark.asyncio
async def test_widgets_are_counted_apart_and_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four quiet widgets do not add up to a loop; a busy one is named."""
    counts = count_requeues(monkeypatch)
    app = _FourWidgets()
    async with app.run_test():
        widgets = list(app.query(Static))
        assert len(widgets) == 4
        counts.clear()
        for widget in widgets:
            for _ in range(LIMIT // 2):
                app.call_after_refresh(widget.check_idle)
        await asyncio.sleep(0.1)
        assert over_limit(counts, LIMIT) == []

        for _ in range(LIMIT):
            app.call_after_refresh(widgets[2].check_idle)
        found = await _wait_over_limit(counts)
        assert len(found) == 1
        assert "Static#widget-2 " in found[0]
