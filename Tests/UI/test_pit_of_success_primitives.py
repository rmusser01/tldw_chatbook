"""Unit tests for pit-of-success UI primitives (TASK-45709, AC #2).

Covers:
- ``tldw_chatbook.UI.Navigation.base_app_screen.repaint_static``
- ``BaseAppScreen.repaint_static``
- ``BaseAppScreen.run_exclusive_worker``
- ``BaseAppScreen.run_worker`` exclusive-group runtime validation
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from rich.panel import Panel
from rich.text import Text
from textual.app import App, ComposeResult
from textual.content import Content
from textual.screen import Screen
from textual.widgets import Static

from tldw_chatbook.UI.Navigation.base_app_screen import (
    BaseAppScreen,
    _static_content_unchanged,
    repaint_static,
)


class _FakeStatic:
    """Minimal Static stand-in recording update calls and kwargs."""

    def __init__(self, content: Any = "") -> None:
        self.content = content
        self.calls: list[tuple[Any, bool]] = []

    def update(self, content: Any = "", *, layout: bool = True) -> None:
        self.calls.append((content, layout))
        self.content = content


class _StaticHostApp(App[None]):
    def __init__(self, initial: Any = "hello") -> None:
        super().__init__()
        self._initial = initial

    def compose(self) -> ComposeResult:
        yield Static(self._initial, id="target")


class _StubBaseScreen(BaseAppScreen):
    """Minimal BaseAppScreen subclass for worker-scheduling tests."""

    def __init__(self) -> None:
        super().__init__(app_instance=cast(Any, None), screen_name="stub")


# ---------------------------------------------------------------------------
# repaint_static
# ---------------------------------------------------------------------------


def test_repaint_static_defaults_to_layout_false_and_skips_unchanged_str() -> None:
    widget = _FakeStatic("initial")
    static_widget = cast(Static, widget)

    assert repaint_static(static_widget, "updated") is True
    assert widget.calls == [("updated", False)]

    assert repaint_static(static_widget, "updated") is False
    assert widget.calls == [("updated", False)]

    assert repaint_static(static_widget, "next", layout=True) is True
    assert widget.calls == [("updated", False), ("next", True)]


@pytest.mark.asyncio
async def test_repaint_static_with_real_textual_static_widget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _StaticHostApp("initial")
    async with app.run_test() as pilot:
        await pilot.pause()
        widget = app.query_one("#target", Static)
        calls: list[tuple[Any, bool]] = []
        original_update = widget.update

        def recording_update(content: Any = "", *, layout: bool = True) -> None:
            calls.append((content, layout))
            original_update(content, layout=layout)

        monkeypatch.setattr(widget, "update", recording_update)

        # Same str as initial Static("initial") skips without calling update.
        assert repaint_static(widget, "initial") is False
        assert calls == []

        # Changed str repaints with layout=False by default.
        assert repaint_static(widget, "changed") is True
        assert calls == [("changed", False)]

        # Second write of the same str skips again.
        assert repaint_static(widget, "changed") is False
        assert calls == [("changed", False)]

        # Styled Rich Text repaints on style change, skips when identical.
        bold = Text("status", style="bold")
        italic = Text("status", style="italic")
        assert repaint_static(widget, bold) is True
        assert repaint_static(widget, Text("status", style="bold")) is False
        assert repaint_static(widget, italic) is True
        assert len(calls) == 3


def test_repaint_static_does_not_skip_content_with_different_spans() -> None:
    """TASK-36012 regression: Textual Content.__eq__ ignores .spans."""
    bold = Content.from_markup("[bold]hi[/bold]")
    italic = Content.from_markup("[italic]hi[/italic]")
    assert bold == italic  # confirms Textual's Content.__eq__ ignores spans

    widget = _FakeStatic(bold)
    static_widget = cast(Static, widget)
    assert repaint_static(static_widget, Content.from_markup("[bold]hi[/bold]")) is False
    assert widget.calls == []

    assert repaint_static(static_widget, italic) is True
    assert widget.calls == [(italic, False)]


def test_repaint_static_does_not_skip_text_with_different_style_or_spans() -> None:
    plain_bold = Text("hello", style="bold")
    plain_italic = Text("hello", style="italic")
    spanned_a = Text.from_markup("[red]he[/red]llo")
    spanned_b = Text.from_markup("[green]he[/green]llo")

    widget = _FakeStatic(plain_bold)
    static_widget = cast(Static, widget)
    assert repaint_static(static_widget, Text("hello", style="bold")) is False
    assert repaint_static(static_widget, plain_italic) is True
    assert repaint_static(static_widget, spanned_a) is True
    assert repaint_static(static_widget, Text.from_markup("[red]he[/red]llo")) is False
    assert repaint_static(static_widget, spanned_b) is True
    assert repaint_static(static_widget, Text("hello", justify="left")) is True
    assert repaint_static(static_widget, Text("hello", justify="right")) is True
    assert len(widget.calls) == 5


def test_repaint_static_never_skips_mixed_types_or_opaque_renderables() -> None:
    widget = _FakeStatic("hello")
    static_widget = cast(Static, widget)
    assert repaint_static(static_widget, Content("hello")) is True
    assert repaint_static(static_widget, Text("hello")) is True
    assert repaint_static(static_widget, "hello") is True

    panel = Panel("hello")
    widget_panel = _FakeStatic(panel)
    assert _static_content_unchanged(panel, panel) is False
    assert repaint_static(cast(Static, widget_panel), panel) is True


def test_repaint_static_respects_skip_unchanged_false_and_base_app_screen_alias() -> None:
    widget = _FakeStatic("same")
    static_widget = cast(Static, widget)
    assert repaint_static(static_widget, "same", skip_unchanged=False) is True
    assert widget.calls == [("same", False)]

    assert BaseAppScreen.repaint_static is repaint_static
    screen = _StubBaseScreen()
    assert screen.repaint_static(static_widget, "same") is False
    assert screen.repaint_static(static_widget, "new") is True


# ---------------------------------------------------------------------------
# BaseAppScreen.run_exclusive_worker & BaseAppScreen.run_worker
# ---------------------------------------------------------------------------


def test_run_exclusive_worker_requires_keyword_only_non_default_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_run_worker(self: Any, *args: Any, **kwargs: Any) -> str:
        recorded.append((args, kwargs))
        return "worker-handle"

    monkeypatch.setattr(Screen, "run_worker", fake_run_worker)
    screen = _StubBaseScreen()
    any_screen = cast(Any, screen)

    def job() -> None:
        pass

    with pytest.raises(TypeError):
        any_screen.run_exclusive_worker(job)

    with pytest.raises(TypeError):
        any_screen.run_exclusive_worker(job, "load")

    for bad_group in ("", "   ", "default", None, 123):
        with pytest.raises(ValueError, match="run_exclusive_worker"):
            any_screen.run_exclusive_worker(job, group=bad_group)

    assert recorded == []

    handle = screen.run_exclusive_worker(
        job,
        group="load-data",
        name="loader",
        description="Load data",
        exit_on_error=False,
        start=False,
        thread=True,
    )
    assert handle == "worker-handle"
    assert recorded == [
        (
            (job,),
            {
                "name": "loader",
                "group": "load-data",
                "description": "Load data",
                "exit_on_error": False,
                "start": False,
                "exclusive": True,
                "thread": True,
            },
        )
    ]


def test_run_worker_exclusive_requires_explicit_non_default_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_run_worker(self: Any, *args: Any, **kwargs: Any) -> str:
        recorded.append((args, kwargs))
        return "ok"

    monkeypatch.setattr(Screen, "run_worker", fake_run_worker)
    screen = _StubBaseScreen()

    def job() -> None:
        pass

    # Keyword exclusive=True without explicit non-default group fails loudly.
    with pytest.raises(ValueError, match="run_exclusive_worker"):
        screen.run_worker(job, exclusive=True)
    with pytest.raises(ValueError, match="run_exclusive_worker"):
        screen.run_worker(job, exclusive=True, group="default")
    with pytest.raises(ValueError, match="run_exclusive_worker"):
        screen.run_worker(job, exclusive=True, group="")
    with pytest.raises(ValueError, match="run_exclusive_worker"):
        screen.run_worker(job, exclusive=True, group="   ")

    # Positional exclusive=True with default/empty group also fails loudly.
    with pytest.raises(ValueError, match="run_exclusive_worker"):
        screen.run_worker(job, "", "default", "", True, True, True)

    assert recorded == []

    # Non-exclusive run_worker succeeds with default group.
    assert screen.run_worker(job) == "ok"
    assert recorded[-1][1]["exclusive"] is False
    assert recorded[-1][1]["group"] == "default"

    # Explicit non-default group succeeds (both keyword and positional).
    assert screen.run_worker(job, exclusive=True, group="load") == "ok"
    assert recorded[-1][1]["exclusive"] is True
    assert recorded[-1][1]["group"] == "load"

    assert screen.run_worker(job, "n", "pos-group", "d", True, True, True) == "ok"
    assert recorded[-1][1]["exclusive"] is True
    assert recorded[-1][1]["group"] == "pos-group"


def test_run_exclusive_worker_delegates_through_instance_run_worker_stub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stubbing screen.run_worker still observes run_exclusive_worker calls."""
    screen = _StubBaseScreen()
    observed: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        screen,
        "run_worker",
        lambda *args, **kwargs: observed.append((args, kwargs)) or "stubbed",
    )

    def job() -> None:
        pass

    with pytest.raises(ValueError, match="run_exclusive_worker"):
        screen.run_exclusive_worker(job, group="default")
    assert observed == []

    assert screen.run_exclusive_worker(job, group="refresh") == "stubbed"
    assert len(observed) == 1
    assert observed[0][0] == (job,)
    assert observed[0][1]["exclusive"] is True
    assert observed[0][1]["group"] == "refresh"


def test_rejected_exclusive_worker_closes_unawaited_coroutine() -> None:
    """Rejecting an invalid group closes coroutine work instead of leaking it."""
    import gc
    import warnings

    screen = _StubBaseScreen()

    async def _sample() -> None:
        return None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        coro_a = _sample()
        with pytest.raises(ValueError, match="run_exclusive_worker"):
            screen.run_worker(coro_a, exclusive=True)
        assert coro_a.cr_frame is None

        coro_b = _sample()
        with pytest.raises(ValueError, match="run_exclusive_worker"):
            screen.run_exclusive_worker(coro_b, group="default")
        assert coro_b.cr_frame is None

        del coro_a, coro_b
        gc.collect()

    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
