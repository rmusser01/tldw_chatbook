"""TASK-37000: Inspector widgets under the collapsed rail's cascade.

``ChatScreen._sync_console_rail_descendant_visibility`` hides every
descendant of a collapsed Console rail and records the display each had in
``_console_rail_prior_display``; the rail's opening restores it. A widget in
that state is not drawn, yet any layout it requests lays out the whole
screen. These cases drive the production cascade around the two Inspector
widgets a send changes, ``ConsoleRunInspector`` and ``ConsoleInspectorSection``:
while hidden, a change requests no layout (the copy is re-written in place,
a rebuild waits), and once the cascade opens the rail again, the widget
matches one that was never hidden, widget for widget and box for box.

On the base build each change below requests layouts inside the hidden
rail, and the section's secondary line, shown by a direct ``display`` write
the opening then undid, stays hidden after the rail opens.
"""

from __future__ import annotations

import asyncio
import time

import pytest
from textual._compositor import Compositor
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Button, Static

# The UI fixture imports the app after selecting a per-test profile. Import it
# under the collection bootstrap first, before config freezes its source owner.
import tldw_chatbook.app  # noqa: F401
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from Tests.UI.test_console_run_tick_layout_requests import _LayoutRequests, _names
from tldw_chatbook.Chat.console_display_state import (
    ConsoleDisplayRow,
    ConsoleInspectorAction,
    ConsoleInspectorState,
)
from tldw_chatbook.Chat.console_session_settings import (
    ConsoleSettingsReadiness,
    ConsoleSettingsSummaryState,
)
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.Widgets.Console.console_bounded_section import (
    ConsoleBoundedSection,
)
from tldw_chatbook.Widgets.Console.console_inspector_section import (
    ConsoleInspectorSection,
    ConsoleInspectorSectionRow,
    ConsoleInspectorSectionState,
    InspectorSectionRow,
)
from tldw_chatbook.Widgets.Console.console_run_inspector import ConsoleRunInspector
from tldw_chatbook.Widgets.Console.console_settings_summary import (
    ConsoleSettingsSummary,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


def _inspector_state(*, provider: str, chat: bool) -> ConsoleInspectorState:
    """The run inspector before (``chat=False``) and after a first send."""
    reason = "Start or load a conversation first"
    return ConsoleInspectorState(
        rows=(
            ConsoleDisplayRow("Run recipe", "Chat with provider"),
            ConsoleDisplayRow("Live work", provider),
        ),
        actions=(),
        dictionary_rows=(
            ConsoleDisplayRow(
                "No dictionaries in play" if chat else "No active chat", ""
            ),
        ),
        dictionary_actions=(
            ConsoleInspectorAction(
                "console-inspector-dictionaries-attach",
                "Attach dictionary…",
                enabled=chat,
                disabled_reason=reason,
            ),
            ConsoleInspectorAction(
                "console-inspector-dictionaries-detach",
                "Detach dictionary…",
                enabled=False,
            ),
        ),
    )


def _section_state(*, summary: str, detail: str) -> ConsoleInspectorSectionState:
    return ConsoleInspectorSectionState(
        rows=(InspectorSectionRow("run-1", "Run one", secondary_text=detail),),
        summary=summary,
    )


class _RailHost(ConsolidatedCSSApp):
    """A rail holding one production widget, as the Inspector rail holds it."""

    def __init__(self, widget: Widget) -> None:
        super().__init__()
        self.app_config = {}
        self.widget = widget

    def compose(self) -> ComposeResult:
        with Vertical(id="rail"):
            yield self.widget


def _painted(widget: Widget) -> str:
    if isinstance(widget, Button):
        return widget.label.plain
    if isinstance(widget, Static):
        return str(widget.render())
    return ""


def _witness(rail: Widget) -> list[tuple]:
    origin = rail.region.offset
    return [
        (
            type(widget).__name__,
            widget.id or "",
            _painted(widget),
            bool(widget.disabled),
            tuple(sorted(widget.classes)),
            (
                widget.region.x - origin.x,
                widget.region.y - origin.y,
                widget.region.width,
                widget.region.height,
            ),
        )
        for widget in rail.query("*")
        if all(
            node.display
            for node in (widget, *widget.ancestors)
            if node is not rail and rail in node.ancestors
        )
    ]


async def _settled_witness(pilot, rail: Widget) -> list[tuple]:
    """The rail's witness once it has settled.

    Settled: no batch open, no bounded section with a reconcile pending, and
    two pauses in a row leave the witness as it was. A fixed number of pauses
    could sample before the bounded sections reconciled against their laid-out
    viewport (TASK-38650 review: a run viewport 14 rows tall instead of 2).
    """
    previous = None
    for _ in range(40):
        await pilot.pause(0.05)
        current = _witness(rail)
        pending = any(
            section._reconcile_scheduled
            for section in rail.query(ConsoleBoundedSection)
        )
        if current == previous and not rail.app._batch_count and not pending:
            return current
        previous = current
    raise AssertionError(f"the rail never settled: {current}")


async def _never_hidden(widget: Widget) -> list[tuple]:
    host = _RailHost(widget)
    async with host.run_test(size=(40, 30)) as pilot:
        return await _settled_witness(pilot, host.query_one("#rail"))


async def _changed_while_hidden(monkeypatch, widget: Widget, change) -> tuple:
    """Hide the rail, apply ``change``, open it; return requests and witness."""
    requests = _LayoutRequests(monkeypatch)
    host = _RailHost(widget)
    async with host.run_test(size=(40, 30)) as pilot:
        await pilot.pause()
        rail = host.query_one("#rail")
        ChatScreen._sync_console_rail_descendant_visibility(rail, False)
        await pilot.pause()
        with requests.counting() as calls:
            change()
            await pilot.pause()
            await pilot.pause()
            hidden_calls = list(calls)
        ChatScreen._sync_console_rail_descendant_visibility(rail, True)
        return hidden_calls, await _settled_witness(pilot, rail)


async def test_run_inspector_holds_a_rebuild_for_the_rails_opening(monkeypatch) -> None:
    """A first send's dictionary change, made while the rail is collapsed."""
    after = _inspector_state(provider="No active work", chat=True)
    inspector = ConsoleRunInspector(
        _inspector_state(provider="No active work", chat=False)
    )
    calls, opened = await _changed_while_hidden(
        monkeypatch, inspector, lambda: inspector.sync_state(after)
    )
    assert _names(calls) == [], (
        f"the hidden inspector asked for layouts: {_names(calls)}"
    )
    assert inspector.state == after
    assert opened == await _never_hidden(ConsoleRunInspector(after))


async def test_run_inspector_rewrites_a_row_in_place_without_a_layout(
    monkeypatch,
) -> None:
    """A "Live work" copy change, the in-place path, while the rail is collapsed."""
    after = _inspector_state(provider="1 run streaming in this chat now", chat=True)
    inspector = ConsoleRunInspector(
        _inspector_state(provider="No active work", chat=True)
    )
    calls, opened = await _changed_while_hidden(
        monkeypatch, inspector, lambda: inspector.sync_state(after)
    )
    assert _names(calls) == [], (
        f"the hidden inspector asked for layouts: {_names(calls)}"
    )
    assert inspector.recompose_count == 0, "an in-place change was rebuilt"
    assert opened == await _never_hidden(ConsoleRunInspector(after))


async def test_section_holds_a_rebuild_for_the_rails_opening(monkeypatch) -> None:
    """A summary that appears (the Agents section's "Run history")."""
    after = _section_state(summary="Run history", detail="")
    section = ConsoleInspectorSection(
        title="Agents",
        section_id="agents",
        **_kwargs(_section_state(summary="", detail="")),
    )
    calls, opened = await _changed_while_hidden(
        monkeypatch, section, lambda: section.sync_state(after)
    )
    assert _names(calls) == [], f"the hidden section asked for layouts: {_names(calls)}"
    assert (section.rows, section.summary) == (after.rows, after.summary)
    assert opened == await _never_hidden(
        ConsoleInspectorSection(title="Agents", section_id="agents", **_kwargs(after))
    )


async def test_section_patch_in_a_hidden_rail_keeps_its_new_secondary_line(
    monkeypatch,
) -> None:
    """An in-place patch that gives a row its detail line while hidden."""
    # Too long to share the primary's line, so the row keeps its two-line
    # shape and the patch only re-shows the line it already has.
    after = _section_state(summary="1 run", detail="finished after reading four files")
    section = ConsoleInspectorSection(
        title="Agents",
        section_id="agents",
        **_kwargs(_section_state(summary="1 run", detail="")),
    )
    calls, opened = await _changed_while_hidden(
        monkeypatch, section, lambda: section.sync_state(after)
    )
    assert _names(calls) == [], f"the hidden section asked for layouts: {_names(calls)}"
    assert section.recompose_count == 0, "an in-place change was rebuilt"
    assert opened == await _never_hidden(
        ConsoleInspectorSection(title="Agents", section_id="agents", **_kwargs(after))
    )


class _EmptyRailHost(_RailHost):
    """A rail that mounts its widget later, as the Inspector rail's sections can."""

    def compose(self) -> ComposeResult:
        yield Vertical(id="rail")


async def test_a_section_mounted_into_a_collapsed_rail_waits_for_the_opening(
    monkeypatch,
) -> None:
    """TASK-38946: a late mount is hidden by the rail it lands in.

    Under parallel load the first rail sync can collapse the Inspector rail
    before the rail has mounted its sections (TASK-38698, 4 of 16 runs). The
    cascade then marked nothing, so a section mounted afterwards did not count
    as hidden, and each update it made laid out the whole screen while the
    rail stayed closed.
    """
    after = _section_state(summary="Run history", detail="")
    section = ConsoleInspectorSection(
        title="Agents",
        section_id="agents",
        **_kwargs(_section_state(summary="", detail="")),
    )
    requests = _LayoutRequests(monkeypatch)
    host = _EmptyRailHost(section)
    async with host.run_test(size=(40, 30)) as pilot:
        await pilot.pause()
        rail = host.query_one("#rail")
        ChatScreen._sync_console_rail_descendant_visibility(rail, False)
        await rail.mount(section)
        await pilot.pause()
        with requests.counting() as calls:
            section.sync_state(after)
            await pilot.pause()
            await pilot.pause()
            hidden_calls = list(calls)
        ChatScreen._sync_console_rail_descendant_visibility(rail, True)
        opened = await _settled_witness(pilot, rail)
    assert _names(hidden_calls) == [], (
        f"the late-mounted section asked for layouts: {_names(hidden_calls)}"
    )
    assert (section.rows, section.summary) == (after.rows, after.summary)
    assert opened == await _never_hidden(
        ConsoleInspectorSection(title="Agents", section_id="agents", **_kwargs(after))
    )


@pytest.mark.parametrize("held", ["run inspector", "section"])
async def test_the_held_rebuild_lands_before_the_openings_first_paint(
    monkeypatch, held
) -> None:
    """TASK-38650: no frame of the opening shows the rows the rail held.

    The opening queues the held rebuild on the widget's own message pump,
    while the screen's update timer ticks on a task of its own. When that
    tick was already queued as the opening ran (the screen's idle woke the
    timer earlier in the same loop pass), it ran first and painted the held
    rows twice, for its layout and its repaint, before the rebuild began.
    The ``call_soon`` below queues that tick.
    """
    if held == "run inspector":
        widget = ConsoleRunInspector(
            _inspector_state(provider="No active work", chat=False)
        )
        after = _inspector_state(provider="No active work", chat=True)
        selector = "#console-inspector-dictionaries-attach"
    else:
        widget = ConsoleInspectorSection(
            title="Agents",
            section_id="agents",
            **_kwargs(_section_state(summary="", detail="")),
        )
        after = _section_state(summary="Run history", detail="")
        selector = "#console-inspector-section-agents-summary"

    def facts(screen) -> tuple:
        return tuple((_painted(node), node.disabled) for node in screen.query(selector))

    frames: list[tuple] = []
    paint = Screen._compositor_refresh

    def painted(screen) -> None:
        frames.append(facts(screen))
        return paint(screen)

    host = _RailHost(widget)
    async with host.run_test(size=(40, 30)) as pilot:
        await pilot.pause()
        rail = host.query_one("#rail")
        ChatScreen._sync_console_rail_descendant_visibility(rail, False)
        await pilot.pause()
        held_rows = facts(host.screen)
        widget.sync_state(after)
        await pilot.pause()
        assert widget._rail_rebuild_deferred
        monkeypatch.setattr(Screen, "_compositor_refresh", painted)
        asyncio.get_running_loop().call_soon(host.screen._on_timer_update)
        ChatScreen._sync_console_rail_descendant_visibility(rail, True)
        host.screen.refresh(layout=True)  # the opening's own layout
        for _ in range(6):
            await pilot.pause(0.05)
        rebuilt = facts(host.screen)
        opening = list(frames)
        # The hold's 1 s net releases it a second time; the release ends the
        # batch only once, so the count stays 0 and painting carries on.
        await pilot.pause(1.2)
        assert host._batch_count == 0, "the hold ended its batch twice"
        frames.clear()
        host.screen.refresh(layout=True)
        await pilot.pause(0.1)
        assert frames, "nothing painted after the hold's net"
    assert rebuilt != held_rows
    assert opening, "the opening painted no frame"
    assert set(opening) == {rebuilt}, opening


async def test_the_inspectors_first_opening_paints_the_environment_rows_it_holds(
    monkeypatch,
) -> None:
    """TASK-38698: the first opening paints the captured Environment rows at once.

    No worker landing paints an unbound first open, so the opening lands the
    controller's captured snapshot itself, after the rail's cascade has shown
    the section. A changed row set queues a rebuild there. Nothing held paints
    for it, so a screen tick queued before the opening (TASK-38650) painted the
    section's compose-time body: its header and no rows. The section may not
    carry the cascade's mark at all: under load the first rail sync can run
    before the rail mounts its sections. Every frame here must paint exactly
    the rows the section holds.
    """
    from Tests.UI.test_console_left_rail import make_console_pilot

    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        assert not screen.query_one("#console-right-rail").display, (
            "precondition: the Inspector starts collapsed"
        )
        section = screen.query_one(
            "#console-environment-section", ConsoleInspectorSection
        )
        # Only the opening's own landing may change the rows in this window:
        # its refresh is skipped, and a poll landing (a later snapshot) ends
        # the recording, since that one updates a section already shown.
        environment = screen._console_environment
        monkeypatch.setattr(environment, "notify_rail_opened", lambda: None)
        captured = environment.snapshot
        frames: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        paint = Screen._compositor_refresh

        def painted(painting) -> None:
            shown = painting._compositor.widgets
            if (
                painting is screen
                and section in shown
                and environment.snapshot is captured
            ):
                frames.append(
                    (
                        tuple(
                            row.row_id
                            for row in section.query(ConsoleInspectorSectionRow)
                            if row in shown
                        ),
                        tuple(r.row_id for r in section.rows[: section.max_visible_rows]),
                    )
                )
            return paint(painting)

        monkeypatch.setattr(Screen, "_compositor_refresh", painted)
        asyncio.get_running_loop().call_soon(screen._on_timer_update)
        await screen.action_toggle_console_inspector_rail()
        for _ in range(10):
            await pilot.pause(0.05)
        assert screen.app._batch_count == 0, "the opening left paints held"
    assert frames, "the opening never painted the Environment section"
    assert frames[-1][1], "precondition: the captured snapshot has rows"
    assert all(shown == held for shown, held in frames), frames


class _KeepAliveRailHost(_RailHost):
    """Keeps running after a widget pump's error, as TldwCli does (TASK-32533)."""

    def __init__(self, widget: Widget) -> None:
        super().__init__(widget)
        self.kept: list[BaseException] = []

    def _handle_exception(self, error: Exception) -> None:
        self.kept.append(error)


async def test_a_failed_rebuild_does_not_leave_the_paints_held(monkeypatch) -> None:
    """TASK-38650 review: the opening's paint hold ends when the rebuild raises.

    A raising callback makes ``_flush_next_callbacks`` drop the rest of the
    pump's queue, the hold's release included. TldwCli keeps the app alive
    for a widget pump's error (``app_lifecycle._handle_exception``), so that
    left the batch open and nothing painted again.
    """
    section = ConsoleInspectorSection(
        title="Agents",
        section_id="agents",
        **_kwargs(_section_state(summary="", detail="")),
    )
    host = _KeepAliveRailHost(section)
    async with host.run_test(size=(40, 30)) as pilot:
        await pilot.pause()
        rail = host.query_one("#rail")
        ChatScreen._sync_console_rail_descendant_visibility(rail, False)
        await pilot.pause()
        section.sync_state(_section_state(summary="Run history", detail=""))
        await pilot.pause()
        assert section._rail_rebuild_deferred

        async def failed_rebuild() -> None:
            raise RuntimeError("the rebuild failed")

        monkeypatch.setattr(section, "recompose", failed_rebuild)
        ChatScreen._sync_console_rail_descendant_visibility(rail, True)
        deadline = time.monotonic() + 1.5
        while host._batch_count and time.monotonic() < deadline:
            await pilot.pause(0.05)
        assert any(isinstance(error, RuntimeError) for error in host.kept)
        assert not host._batch_count, "a failed rebuild left every paint held"
        frames: list[Screen] = []
        paint = Screen._compositor_refresh

        def painted(screen) -> None:
            frames.append(screen)
            return paint(screen)

        monkeypatch.setattr(Screen, "_compositor_refresh", painted)
        host.screen.refresh(layout=True)
        await pilot.pause(0.1)
        assert frames, "nothing painted after the hold"


class _FocusRailHost(_RailHost):
    """The rail beside a control outside it, as the Console composer sits."""

    def compose(self) -> ComposeResult:
        yield Button("Outside", id="outside")
        with Vertical(id="rail"):
            yield self.widget


@pytest.mark.parametrize("same_tick", [False, True], ids=["later", "same-tick"])
async def test_a_control_focused_at_the_collapse_leaves_no_focus_to_carry(
    same_tick,
) -> None:
    """The held rebuild drops the focus recovery an immediate rebuild sets up.

    That is safe because Textual blurs a focused control the collapse hides:
    the control gets a Hide event at the collapse's first layout, as on the
    base build, before the opening could need its focus back. A change in
    the same tick as the collapse, made while the control still holds focus,
    is held all the same.
    """
    inspector = ConsoleRunInspector(
        _inspector_state(provider="No active work", chat=True)
    )
    after = _inspector_state(provider="No active work", chat=False)
    host = _FocusRailHost(inspector)
    async with host.run_test(size=(40, 30)) as pilot:
        await pilot.pause()
        attach = host.query_one("#console-inspector-dictionaries-attach", Button)
        attach.focus()
        await pilot.pause()
        assert host.focused is attach
        rail = host.query_one("#rail")
        ChatScreen._sync_console_rail_descendant_visibility(rail, False)
        if same_tick:
            assert host.focused is attach, "the collapse blurred at once"
            inspector.sync_state(after)
        await pilot.pause()
        await pilot.pause()
        assert host.focused is None or rail not in host.focused.ancestors, (
            f"focus stayed in the collapsed rail: {host.focused!r}"
        )
        if not same_tick:
            inspector.sync_state(after)
            await pilot.pause()
        assert inspector._rail_rebuild_deferred
        assert inspector.recompose_count == 0
        ChatScreen._sync_console_rail_descendant_visibility(rail, True)
        await pilot.pause()
        await pilot.pause()
        await pilot.pause()
        assert inspector.recompose_count == 1
        assert host.query_one(
            "#console-inspector-dictionaries-attach", Button
        ).disabled, "the opening did not paint the held state"
        focused = host.focused
        assert focused is None or (
            focused.is_mounted and rail not in focused.ancestors
        ), f"the opening left focus on {focused!r}"


def _kwargs(state: ConsoleInspectorSectionState) -> dict:
    return {"rows": state.rows, "summary": state.summary, "notice": state.notice}


# -- ConsoleSettingsSummary (TASK-46537) --------------------------------------
#
# The Inspector rail is collapsed by default and the summary's context row
# changes about 0.8 times a second while a reply streams. On the base build
# each change showed the rows again inside the hidden rail (a layout), and
# every later one repainted a row Textual was not showing, which makes the
# compositor discard its whole widget map.


def _summary_state(
    *, context: str, transport: str = "", readiness=None
) -> ConsoleSettingsSummaryState:
    return ConsoleSettingsSummaryState(
        model_row="Model: test-model",
        context_row=context,
        sampling_row="Sampling: T 0.7, P 1",
        identity_row="",
        provider_row="Provider: Test",
        transport_row=transport,
        readiness=readiness,
    )


def _summary_rows(summary: ConsoleSettingsSummary) -> list[tuple[str, str, bool]]:
    return [
        (row.id or "", str(row.content), bool(row.display))
        for row in summary.query(".console-settings-row")
    ]


async def test_settings_summary_holds_its_rows_for_the_rails_opening(
    monkeypatch,
) -> None:
    """A context estimate that moves, and a row that gains text, while collapsed."""
    after = _summary_state(
        context="Context: 1,960 / 8,000 tokens", transport="Transport: streaming"
    )
    summary = ConsoleSettingsSummary(
        _summary_state(context="Context: 1,200 / 8,000 tokens")
    )
    calls, opened = await _changed_while_hidden(
        monkeypatch, summary, lambda: summary.sync_state(after)
    )
    assert _names(calls) == [], f"the hidden summary asked for layouts: {_names(calls)}"
    assert summary.state == after
    assert opened == await _never_hidden(ConsoleSettingsSummary(after))


async def test_a_hidden_settings_summary_asks_the_screen_for_no_repaint(
    monkeypatch,
) -> None:
    """Two estimates in a row: the second met rows the first had shown again."""
    states = [
        _summary_state(context=f"Context: {tokens} / 8,000 tokens")
        for tokens in ("1,200", "1,480", "1,960")
    ]
    summary = ConsoleSettingsSummary(states[0])
    requests = _LayoutRequests(monkeypatch)
    sent: list[Widget] = []
    update_widgets = Compositor.update_widgets

    def recording(compositor, widgets):
        sent.extend(widgets)
        return update_widgets(compositor, widgets)

    host = _RailHost(summary)
    async with host.run_test(size=(40, 30)) as pilot:
        await pilot.pause()
        rail = host.query_one("#rail")
        ChatScreen._sync_console_rail_descendant_visibility(rail, False)
        await pilot.pause()
        held = _summary_rows(summary)
        monkeypatch.setattr(Compositor, "update_widgets", recording)
        with requests.counting() as calls:
            for state in states[1:]:
                summary.sync_state(state)
                await pilot.pause()
                await pilot.pause()
            hidden_calls = list(calls)
        assert _names(hidden_calls) == []
        assert not _names([widget for widget in sent if summary in widget.ancestors])
        now = _summary_rows(summary)
        assert [(row_id, shown) for row_id, _text, shown in now] == [
            (row_id, shown) for row_id, _text, shown in held
        ], "a hidden row was shown"
        # A reader of the hidden row still finds the current text: a row whose
        # own display is off posts no repaint, so that write costs nothing.
        assert ("console-settings-context-row", states[-1].context_row, False) in now
        assert summary.state == states[-1]


async def test_the_openings_first_paint_has_the_summarys_current_rows(
    monkeypatch,
) -> None:
    """No frame of the opening shows the estimate the rail held."""
    after = _summary_state(
        context="Context: 1,960 / 8,000 tokens", transport="Transport: streaming"
    )
    summary = ConsoleSettingsSummary(
        _summary_state(context="Context: 1,200 / 8,000 tokens")
    )
    frames: list[list] = []
    paint = Screen._compositor_refresh

    def painted(screen) -> None:
        frames.append(_summary_rows(summary))
        return paint(screen)

    host = _RailHost(summary)
    async with host.run_test(size=(40, 30)) as pilot:
        await pilot.pause()
        rail = host.query_one("#rail")
        ChatScreen._sync_console_rail_descendant_visibility(rail, False)
        await pilot.pause()
        held = _summary_rows(summary)
        summary.sync_state(after)
        await pilot.pause()
        monkeypatch.setattr(Screen, "_compositor_refresh", painted)
        # A screen tick already queued when the opening runs (TASK-38650).
        asyncio.get_running_loop().call_soon(host.screen._on_timer_update)
        ChatScreen._sync_console_rail_descendant_visibility(rail, True)
        host.screen.refresh(layout=True)  # the opening's own layout
        for _ in range(6):
            await pilot.pause(0.05)
        current = _summary_rows(summary)
    texts = {row_id: (text, shown) for row_id, text, shown in current}
    assert texts["console-settings-context-row"] == (
        "Context: 1,960 / 8,000 tokens",
        True,
    )
    assert texts["console-settings-transport-row"] == ("Transport: streaming", True)
    assert current != held
    assert frames, "the opening painted no frame"
    assert all(frame == current for frame in frames), frames


async def test_a_row_set_changed_while_hidden_is_rebuilt_at_the_opening(
    monkeypatch,
) -> None:
    """Readiness rows that arrive while collapsed: the recompose waits too."""
    after = _summary_state(
        context="Context: 1,960 / 8,000 tokens",
        readiness=ConsoleSettingsReadiness("Ready", "Ready.", True),
    )
    summary = ConsoleSettingsSummary(
        _summary_state(context="Context: 1,200 / 8,000 tokens")
    )
    calls, opened = await _changed_while_hidden(
        monkeypatch, summary, lambda: summary.sync_state(after)
    )
    assert _names(calls) == [], f"the hidden summary asked for layouts: {_names(calls)}"
    assert opened == await _never_hidden(ConsoleSettingsSummary(after))


async def test_an_open_rails_settings_summary_writes_its_rows_at_once() -> None:
    """The open rail keeps the behaviour it had: nothing is held."""
    after = _summary_state(
        context="Context: 1,960 / 8,000 tokens", transport="Transport: streaming"
    )
    summary = ConsoleSettingsSummary(
        _summary_state(context="Context: 1,200 / 8,000 tokens")
    )
    host = _RailHost(summary)
    async with host.run_test(size=(40, 30)) as pilot:
        await pilot.pause()
        summary.sync_state(after)
        rows = {row_id: (text, shown) for row_id, text, shown in _summary_rows(summary)}
        assert rows["console-settings-context-row"] == (
            "Context: 1,960 / 8,000 tokens",
            True,
        )
        assert rows["console-settings-transport-row"] == ("Transport: streaming", True)
        assert not summary._rail_rows_deferred
        assert not summary.rebuild_if_deferred()
