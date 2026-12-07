"""Focused tests for Console Assistant-turn presentation primitives."""

from __future__ import annotations

from typing import ClassVar

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Static

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleActivityPresentation,
    ConsoleChatMessage,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.console_roleplay_identity import ConsolePresentationContext
from tldw_chatbook.css.Themes.themes import ALL_THEMES
from tldw_chatbook.Widgets.Console.console_assistant_turn import (
    ConsoleActivityActivated,
    ConsoleActivityDisclosure,
    ConsoleActivityHeader,
    ConsoleAssistantTurnWidget,
)
from tldw_chatbook.Widgets.Console.console_transcript import ConsoleTranscript


def _painted_background(app: App, widget) -> object:
    """Return the compositor-painted background near a widget's right edge."""
    strips = app.screen._compositor.render_strips()
    y = widget.region.y
    x = widget.region.x + max(0, widget.region.width - 2)
    cursor = 0
    for segment in strips[y]:
        next_cursor = cursor + segment.cell_length
        if cursor <= x < next_cursor:
            return None if segment.style is None else segment.style.bgcolor
        cursor = next_cursor
    raise AssertionError(f"no painted segment at ({x}, {y})")


def _relative_luminance(color) -> float:
    """Return WCAG relative luminance for one compositor-painted color."""
    triplet = color.get_truecolor()

    def _channel(value: int) -> float:
        srgb = value / 255
        return srgb / 12.92 if srgb <= 0.04045 else ((srgb + 0.055) / 1.055) ** 2.4

    return (
        0.2126 * _channel(triplet.red)
        + 0.7152 * _channel(triplet.green)
        + 0.0722 * _channel(triplet.blue)
    )


def _contrast(first, second) -> float:
    """Return WCAG contrast between two compositor-painted colors."""
    lighter, darker = sorted(
        (_relative_luminance(first), _relative_luminance(second)), reverse=True
    )
    return (lighter + 0.05) / (darker + 0.05)


def _painted_foreground_and_background(app: App, widget) -> tuple[object, object]:
    """Return the first visible glyph's compositor foreground/background."""
    strips = app.screen._compositor.render_strips()
    for y in range(widget.region.y, widget.region.bottom):
        cursor = 0
        for segment in strips[y]:
            next_cursor = cursor + segment.cell_length
            overlaps = cursor < widget.region.right and next_cursor > widget.region.x
            if overlaps:
                overlap_start = max(0, widget.region.x - cursor)
                overlap_end = min(segment.cell_length, widget.region.right - cursor)
                _, overlap = segment.split_cells(overlap_start)
                overlap, _ = overlap.split_cells(overlap_end - overlap_start)
            if overlaps and overlap.text.strip() and overlap.style is not None:
                foreground = overlap.style.color
                background = overlap.style.bgcolor
                if foreground is not None and background is not None:
                    return foreground, background
            cursor = next_cursor
    raise AssertionError(f"no painted glyph colors inside {widget.region!r}")


class ActivityHarness(ConsolidatedCSSApp):
    """Mount two independent disclosures and apply their emitted state."""

    def __init__(self, *disclosures: ConsoleActivityDisclosure) -> None:
        super().__init__()
        self.disclosures = disclosures
        self.activations: list[ConsoleActivityActivated] = []

    def compose(self) -> ComposeResult:
        yield from self.disclosures

    def on_console_activity_activated(self, event: ConsoleActivityActivated) -> None:
        self.activations.append(event)
        disclosure = self.query_one(
            f"#console-activity-disclosure-{event.message_id}",
            ConsoleActivityDisclosure,
        )
        disclosure.sync_state(
            expanded=(not disclosure.expanded)
            if event.toggle_requested
            else disclosure.expanded,
            selected=True,
        )


class StyledActivityHarness(ActivityHarness):
    """Activity harness loading the exact production stylesheet stack."""

    CSS_PATH: ClassVar = list(APP_STYLESHEETS)


def _disclosure(
    activity_message_id: str,
    *,
    label: str = "Thinking",
    status: str = "done",
    selected: bool = False,
    actions: tuple[Static, ...] = (),
    details: tuple[Static, ...] = (),
) -> ConsoleActivityDisclosure:
    return ConsoleActivityDisclosure(
        activity_message_id,
        label,
        status,
        selected=selected,
        action_widgets=actions,
        detail_widgets=details,
    )


@pytest.mark.asyncio
async def test_disclosures_are_independently_collapsed_by_default() -> None:
    app = ActivityHarness(
        _disclosure("activity-one", details=(Static("one detail"),)),
        _disclosure("activity-two", details=(Static("two detail"),)),
    )

    async with app.run_test():
        first = app.query_one(
            "#console-activity-disclosure-activity-one", ConsoleActivityDisclosure
        )
        second = app.query_one(
            "#console-activity-disclosure-activity-two", ConsoleActivityDisclosure
        )

        assert not first.expanded
        assert not second.expanded
        assert not first.query_one(".console-activity-detail-stack").display
        assert not second.query_one(".console-activity-detail-stack").display


@pytest.mark.asyncio
async def test_expandable_header_click_enter_and_space_emit_original_id() -> None:
    disclosure = _disclosure(
        "activity-expandable",
        label="fs_[literal]",
        status="success",
        details=(Static("detail"),),
    )
    app = ActivityHarness(disclosure)

    async with app.run_test() as pilot:
        header = app.query_one(ConsoleActivityHeader)
        assert header.can_focus
        assert header.renderable.plain == "▸ fs_[literal] · success"

        await pilot.click("#console-activity-header-activity-expandable")
        await pilot.pause()
        assert [
            (event.message_id, event.toggle_requested) for event in app.activations
        ] == [("activity-expandable", True)]
        assert header.renderable.plain == "▾ fs_[literal] · success"

        header.focus()
        await pilot.press("enter")
        await pilot.press("space")
        await pilot.press("x")
        await pilot.pause()

    assert [
        (event.message_id, event.toggle_requested) for event in app.activations
    ] == [
        ("activity-expandable", True),
        ("activity-expandable", True),
        ("activity-expandable", True),
    ]


@pytest.mark.asyncio
async def test_activity_header_child_regions_preserve_literal_copy_and_activation() -> (
    None
):
    """Split label/status children stay literal and bubble activation to the header."""
    disclosure = _disclosure(
        "child-activation",
        label="fs_[literal]",
        status="success",
        details=(Static("detail"),),
    )
    app = StyledActivityHarness(disclosure)

    async with app.run_test(size=(42, 12)) as pilot:
        label = app.query_one("#console-activity-label-child-activation", Static)
        status = app.query_one("#console-activity-status-child-activation", Static)
        assert label.renderable.plain == "▸ fs_[literal]"
        assert status.renderable.plain == "· success"

        await pilot.click(label)
        await pilot.click(status)
        disclosure.header.focus()
        await pilot.press("enter")
        await pilot.press("space")
        await pilot.pause()

    assert [
        (event.message_id, event.toggle_requested) for event in app.activations
    ] == [
        ("child-activation", True),
        ("child-activation", True),
        ("child-activation", True),
        ("child-activation", True),
    ]


@pytest.mark.asyncio
async def test_no_detail_activity_is_focusable_and_selects_without_toggle() -> None:
    app = ActivityHarness(_disclosure("thinking-empty"))

    async with app.run_test() as pilot:
        header = app.query_one(ConsoleActivityHeader)
        assert header.can_focus
        assert header.renderable.plain == "Thinking · done"
        assert "▸" not in header.renderable.plain
        assert "▾" not in header.renderable.plain

        header.focus()
        await pilot.press("enter")
        await pilot.pause()

        disclosure = app.query_one(ConsoleActivityDisclosure)
        assert disclosure.selected
        assert not disclosure.expanded

    assert [
        (event.message_id, event.toggle_requested) for event in app.activations
    ] == [("thinking-empty", False)]


@pytest.mark.asyncio
async def test_selected_actions_precede_hidden_detail_while_collapsed() -> None:
    disclosure = _disclosure(
        "activity-selected",
        selected=True,
        actions=(Static("Copy", id="activity-action"),),
        details=(Static("private detail", id="activity-detail"),),
    )
    app = ActivityHarness(disclosure)

    async with app.run_test():
        children = list(disclosure.children)
        assert [child.id for child in children] == [
            "console-activity-header-activity-selected",
            "console-activity-actions-activity-selected",
            "console-activity-detail-activity-selected",
        ]
        assert children[1].display
        assert not children[2].display
        assert disclosure.query_one("#activity-action").display


@pytest.mark.asyncio
async def test_parent_applied_expansion_leaves_sibling_collapsed() -> None:
    app = ActivityHarness(
        _disclosure("first", details=(Static("first detail"),)),
        _disclosure("second", details=(Static("second detail"),)),
    )

    async with app.run_test() as pilot:
        await pilot.click("#console-activity-header-first")
        await pilot.pause()

        first = app.query_one(
            "#console-activity-disclosure-first", ConsoleActivityDisclosure
        )
        second = app.query_one(
            "#console-activity-disclosure-second", ConsoleActivityDisclosure
        )
        assert first.expanded
        assert first.query_one(".console-activity-detail-stack").display
        assert not second.expanded
        assert not second.query_one(".console-activity-detail-stack").display


@pytest.mark.asyncio
async def test_activity_sync_preserves_child_identity_and_replaces_status_class() -> (
    None
):
    disclosure = _disclosure(
        "sync-status",
        label="fs_list",
        status="success",
        details=(Static("detail"),),
    )
    app = ActivityHarness(disclosure)

    async with app.run_test():
        label = disclosure.header.label_widget
        status = disclosure.header.status_widget

        disclosure.sync_activity(
            "fs_list retry",
            "failed",
            expanded=False,
            selected=True,
        )

        assert disclosure.header.label_widget is label
        assert disclosure.header.status_widget is status
        assert label.renderable.plain == "▸ fs_list retry"
        assert status.renderable.plain == "· failed"
        assert status.has_class("console-activity-status-failed")
        assert not status.has_class("console-activity-status-success")


class AssistantTurnHarness(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.header = Static("Assistant", id="assistant-header")
        self.answer = Static("Final answer", id="assistant-answer")
        self.turn = ConsoleAssistantTurnWidget(
            "assistant-one",
            self.header,
            (Static("Thinking", id="activity-old"),),
            self.answer,
            (Static("Sources", id="assistant-adjunct"),),
        )

    def compose(self) -> ComposeResult:
        yield self.turn


@pytest.mark.asyncio
async def test_assistant_turn_dom_order_is_header_activity_answer_adjunct() -> None:
    app = AssistantTurnHarness()

    async with app.run_test():
        assert [child.id for child in app.turn.children] == [
            "assistant-header",
            "console-assistant-activities-assistant-one",
            "assistant-answer",
            "console-assistant-adjuncts-assistant-one",
        ]
        assert app.turn.assistant_message_id == "assistant-one"


@pytest.mark.asyncio
async def test_replacing_activities_preserves_turn_header_and_answer_identity() -> None:
    app = AssistantTurnHarness()

    async with app.run_test():
        turn = app.turn
        original_turn = turn
        original_header = app.header
        original_answer = app.answer
        replacement = Static("Tool", id="activity-old")

        await turn.replace_activity_widgets(
            (replacement, Static("Thinking again", id="activity-new"))
        )

        assert turn is original_turn
        assert turn.query_one("#assistant-header") is original_header
        assert turn.query_one("#assistant-answer") is original_answer
        assert turn.query_one("#activity-old") is replacement
        assert len(turn.query("#activity-old")) == 1
        assert len(turn.query("#activity-new")) == 1
        assert [child.id for child in turn.activity_stack.children] == [
            "activity-old",
            "activity-new",
        ]


class StyledTranscriptHarness(ConsolidatedCSSApp):
    """Production-shaped transcript host loading the exact app CSS stack."""

    CSS_PATH: ClassVar = list(APP_STYLESHEETS)

    def __init__(self) -> None:
        super().__init__()
        self.transcript = ConsoleTranscript(id="console-native-transcript")

    def compose(self) -> ComposeResult:
        yield self.transcript


class AllThemesStyledTranscriptHarness(StyledTranscriptHarness):
    """Production transcript harness with every shipped theme registered."""

    def __init__(self) -> None:
        super().__init__()
        for theme in ALL_THEMES:
            self.register_theme(theme)


def _styled_turn_messages() -> tuple[ConsoleChatMessage, ConsoleChatMessage]:
    assistant = ConsoleChatMessage(
        role=ConsoleMessageRole.ASSISTANT,
        content="The requested files are listed below, with their current status.",
        id="styled-assistant",
    )
    activity = ConsoleChatMessage(
        role=ConsoleMessageRole.TOOL,
        content="short preview",
        id="styled-tool",
        activity_presentation=ConsoleActivityPresentation(
            "tool",
            "fs_list · a deliberately long literal workspace label [not markup]",
            "success",
        ),
        tool_output_full="short preview\nfull detail line that remains visibly nested",
    )
    return assistant, activity


@pytest.mark.parametrize(
    ("status", "line"),
    [
        ("denied", "list_characters · denied by you"),
        ("blocked_off", "list_characters · blocked (Off)"),
        ("blocked_kill_switch", "list_characters · blocked (kill switch)"),
        ("blocked", "list_characters · blocked"),
    ],
)
def test_refusal_marker_line_names_who_refused(status: str, line: str) -> None:
    """task-32279: a Deny the user made must not read as a policy block.

    Live evidence on dev: pressing Deny on the card left the transcript
    saying `list_characters · blocked` -- the same word an Off entry or the
    kill switch produces.
    """
    header = ConsoleActivityHeader("refusal", "list_characters", status)

    assert header.renderable.plain == line


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_size", [(120, 32), (42, 24)])
async def test_assistant_turn_geometry_under_production_bundle(
    terminal_size: tuple[int, int],
) -> None:
    """Wide and narrow Console sizes keep the complete Assistant unit contained."""
    app = StyledTranscriptHarness()

    async with app.run_test(size=terminal_size) as pilot:
        assistant, activity = _styled_turn_messages()
        transcript = app.transcript
        transcript.set_messages([assistant, activity])
        await transcript.refresh_messages()
        transcript.toggle_tool_output(activity.id)
        await pilot.pause(0.2)

        turn = transcript.query_one("#console-assistant-turn-styled-assistant")
        header = transcript.query_one("#console-activity-header-styled-tool")
        label = transcript.query_one("#console-activity-label-styled-tool", Static)
        status = transcript.query_one("#console-activity-status-styled-tool", Static)
        detail = transcript.query_one("#console-activity-detail-styled-tool")
        answer = transcript.query_one("#console-message-styled-assistant")

        for name, widget in {
            "turn": turn,
            "activity header": header,
            "activity label": label,
            "activity status": status,
            "expanded detail": detail,
            "Assistant answer": answer,
        }.items():
            assert widget.region.width > 0, f"{name} collapsed to zero width"
            assert widget.region.height > 0, f"{name} collapsed to zero height"

        content = turn.content_region
        for name, widget in {
            "activity header": header,
            "expanded detail": detail,
            "Assistant answer": answer,
        }.items():
            assert widget.region.x >= content.x, f"{name} overflows left"
            assert widget.region.right <= content.right, f"{name} overflows right"

        assert label.region.right <= status.region.x
        assert status.region.width == 9
        assert status.region.right <= header.content_region.right
        assert detail.region.width >= header.region.width - 4
        assert "success" in app.export_screenshot(), "status text is compositor-clipped"


@pytest.mark.asyncio
async def test_narrow_activity_label_ellipsizes_before_fixed_status() -> None:
    """The bounded status never yields its columns to a worst-case literal label."""
    app = StyledTranscriptHarness()

    async with app.run_test(size=(42, 24)) as pilot:
        assistant, activity = _styled_turn_messages()
        app.transcript.set_messages([assistant, activity])
        await app.transcript.refresh_messages()
        await pilot.pause(0.2)

        header = app.query_one("#console-activity-header-styled-tool")
        label = app.query_one("#console-activity-label-styled-tool", Static)
        status = app.query_one("#console-activity-status-styled-tool", Static)
        screenshot = app.export_screenshot()

        assert label.region.width < len(activity.activity_presentation.label)
        assert label.region.right <= status.region.x
        assert status.region.width == 9
        assert status.region.right <= header.content_region.right
        assert "…" in screenshot
        assert "success" in screenshot


@pytest.mark.asyncio
@pytest.mark.parametrize("theme", ["textual-dark", "textual-light"])
async def test_composite_retains_roleplay_and_failed_answer_backgrounds(
    theme: str,
) -> None:
    """The shared surface must not erase answer-level semantic fills."""
    app = StyledTranscriptHarness()
    app.app_config = {"chat_defaults": {"assistant_markdown": False}}

    async with app.run_test(size=(90, 30)) as pilot:
        app.theme = theme
        transcript = app.transcript
        transcript.set_presentation_context(
            ConsolePresentationContext(
                assistant_kind="character",
                character_name="Alraune",
            )
        )
        transcript.set_messages(
            [
                ConsoleChatMessage(
                    role=ConsoleMessageRole.ASSISTANT,
                    content="character answer",
                    id="roleplay-answer",
                ),
                ConsoleChatMessage(
                    role=ConsoleMessageRole.TOOL,
                    content="roleplay tool",
                    id="roleplay-tool",
                    activity_presentation=ConsoleActivityPresentation(
                        "tool", "fs_list", "success"
                    ),
                ),
                ConsoleChatMessage(
                    role=ConsoleMessageRole.ASSISTANT,
                    content="failed answer",
                    id="failed-answer",
                    status="failed",
                ),
                ConsoleChatMessage(
                    role=ConsoleMessageRole.TOOL,
                    content="failed tool",
                    id="failed-tool",
                    activity_presentation=ConsoleActivityPresentation(
                        "tool", "fs_write", "failed"
                    ),
                ),
                ConsoleChatMessage(
                    role=ConsoleMessageRole.SYSTEM,
                    content="neutral",
                    id="neutral-system",
                ),
            ]
        )
        await transcript.refresh_messages()
        await pilot.pause(0.2)

        roleplay = transcript.query_one("#console-message-roleplay-answer")
        failed = transcript.query_one("#console-message-failed-answer")
        neutral = transcript.query_one("#console-message-neutral-system")
        roleplay_background = _painted_background(app, roleplay)
        failed_background = _painted_background(app, failed)
        neutral_background = _painted_background(app, neutral)

        assert roleplay_background != neutral_background
        assert failed_background != neutral_background
        assert failed_background != roleplay_background


@pytest.mark.asyncio
@pytest.mark.parametrize("theme", ["textual-dark", "textual-light"])
@pytest.mark.parametrize("status", ["success", "failed", "blocked", "done"])
@pytest.mark.parametrize("state", ["rest", "focus", "selected"])
async def test_activity_status_compositor_contrast(
    theme: str,
    status: str,
    state: str,
) -> None:
    """Every terminal status remains ordinary-text readable in every state."""
    disclosure = _disclosure(
        f"contrast-{theme}-{status}-{state}",
        label="fs_list",
        status=status,
        selected=state == "selected",
        details=(Static("detail"),),
    )
    app = StyledActivityHarness(disclosure)
    app.theme = theme

    async with app.run_test(size=(48, 12)) as pilot:
        if state == "focus":
            disclosure.header.focus()
        else:
            app.set_focus(None)
        await pilot.pause(0.2)

        status_widget = disclosure.header.status_widget
        foreground, background = _painted_foreground_and_background(app, status_widget)
        ratio = _contrast(foreground, background)
        assert ratio >= 4.5, (
            f"{status} status contrast is {ratio:.2f}:1 under {theme}/{state}; "
            f"foreground={foreground}, background={background}"
        )


@pytest.mark.asyncio
async def test_success_status_rest_contrast_in_every_shipped_theme() -> None:
    """Success remains readable against every shipped theme's resolved tokens."""
    app = AllThemesStyledTranscriptHarness()

    async with app.run_test(size=(48, 12)) as pilot:
        assistant, activity = _styled_turn_messages()
        app.transcript.set_messages([assistant, activity])
        await app.transcript.refresh_messages()
        await pilot.pause(0.2)
        status_widget = app.query_one("#console-activity-status-styled-tool", Static)
        results: dict[str, float] = {}
        for theme in ALL_THEMES:
            app.theme = theme.name
            await pilot.pause()
            foreground, background = _painted_foreground_and_background(
                app, status_widget
            )
            results[theme.name] = _contrast(foreground, background)

        theme_name, ratio = min(results.items(), key=lambda item: item[1])
        assert len(results) == len(ALL_THEMES)
        assert ratio >= 4.5, (
            f"success status contrast is {ratio:.3f}:1 under {theme_name}; "
            f"all results={results}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_size", [(120, 32), (42, 24)])
@pytest.mark.parametrize("with_diff", [False, True])
@pytest.mark.parametrize("status", ["running", "success"])
@pytest.mark.bootstrap_profile
async def test_live_tool_preview_and_expanded_body_update_without_remount(
    terminal_size, with_diff, status
):
    """Catch unbounded wrapped previews and disappearing focused live details."""
    from dataclasses import replace

    app = StyledTranscriptHarness()
    assistant = ConsoleChatMessage(
        role=ConsoleMessageRole.ASSISTANT, content="", id="live-answer"
    )
    presentation = ConsoleActivityPresentation(
        "tool",
        "fs_read",
        "running",
        call_id="read-1",
        arguments='{"path": "README.md"}',
    )
    tool = ConsoleChatMessage(
        role=ConsoleMessageRole.TOOL,
        content="⚙ fs_read",
        id="live-call",
        activity_presentation=presentation,
    )
    async with app.run_test(size=terminal_size) as pilot:
        transcript = app.transcript
        transcript.set_messages([assistant, tool], session_id="first")
        await transcript.refresh_messages()
        transcript.toggle_tool_output(tool.id)
        await pilot.pause()
        disclosure = transcript.query_one("#console-activity-disclosure-live-call")
        body = disclosure.query_one("#console-tool-detail-live-call", Static)
        assert "Arguments" in body.content.plain and "README.md" in body.content.plain
        disclosure.header.focus()
        output = "First result line\n" + "long output " * 90 + "\nLast result line"
        tool = replace(
            tool,
            content="⚙ fs_read → " + output,
            tool_output_full=output if status == "success" else None,
            tool_diff=("README.md", "before\n", "after\n") if with_diff else None,
            activity_presentation=replace(
                presentation,
                status=status,
                result_preview=output,
                elapsed_seconds=0.2,
            ),
        )
        transcript.set_messages([assistant, tool], session_id="first")
        await transcript.refresh_messages()
        await pilot.pause()
        assert (
            transcript.query_one("#console-activity-disclosure-live-call") is disclosure
        )
        assert disclosure.query_one("#console-tool-detail-live-call") is body
        assert app.focused is disclosure.header
        assert "Last result line" in body.content.plain
        await pilot.press("enter")
        await pilot.pause()
        preview = disclosure.query_one("#console-tool-preview-live-call", Static)
        assert preview.display and preview.region.height <= 3
        strips = app.screen._compositor.render_strips()
        painted = "\n".join(
            strips[y].text for y in range(preview.region.y, preview.region.bottom)
        )
        assert "First result line" in painted
        assert "more" in painted
        assert preview.region.right <= transcript.content_region.right
        assert not disclosure.detail_stack.display


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_model_shell_takeover_keeps_disclosure_and_live_details(tmp_path):
    from dataclasses import replace

    from Tests.Chat.test_console_raw_shell_progress import (
        _bridge,
        _call_step,
        _raw_result,
    )
    from tldw_chatbook.Agents.agent_models import AGENT_KIND_PRIMARY
    from tldw_chatbook.Chat.console_tool_activity import ConsoleToolActivity
    from tldw_chatbook.Tools.raw_cli_executor import RawCliStreamEvent

    bridge, store, session_id = _bridge(tmp_path)
    store.append_message(
        session_id, role=ConsoleMessageRole.ASSISTANT, content="I will run that."
    )
    activity = ConsoleToolActivity(store, session_id)
    bridge._tool_activity_runs["run"] = activity
    step = _call_step(tmp_path, "call", "printf alpha")
    activity.observe(replace(step, kind="tool_proposed"), 1)
    marker_id = store.messages_for_session(session_id)[-1].id
    app = StyledTranscriptHarness()
    async with app.run_test(size=(100, 30)) as pilot:
        transcript = app.transcript
        transcript.set_messages(
            store.messages_for_session(session_id), session_id=session_id
        )
        await transcript.refresh_messages()
        transcript.toggle_tool_output(marker_id)
        await pilot.pause()
        disclosure = transcript.query_one(f"#console-activity-disclosure-{marker_id}")
        body = disclosure.query_one(f"#console-tool-detail-{marker_id}", Static)
        disclosure.header.focus()
        assert bridge._project_raw_shell_step(
            session_id, "run", step, AGENT_KIND_PRIMARY
        )
        bridge.raw_shell_progress_sink(
            "run",
            "call",
            RawCliStreamEvent(
                stream="stdout", text="partial-alpha", total_bytes=13, truncated=False
            ),
        )
        transcript.set_messages(
            store.messages_for_session(session_id), session_id=session_id
        )
        await transcript.refresh_messages()
        await pilot.pause()
        assert disclosure.query_one(f"#console-tool-detail-{marker_id}") is body
        assert "partial-alpha" in body.content.plain
        assert "Cleanup: Pending" in body.content.plain
        assert app.focused is disclosure.header
        result = replace(
            _raw_result(tmp_path, "call", "stdout: alpha"),
            truncated=True,
            cleanup_proven=False,
        )
        bridge.raw_shell_progress_sink("run", "call", result)
        bridge._project_raw_shell_step(
            session_id,
            "run",
            replace(
                step, kind="tool_result", result="stdout: alpha", tool_outcome="success"
            ),
            AGENT_KIND_PRIMARY,
        )
        transcript.set_messages(
            store.messages_for_session(session_id), session_id=session_id
        )
        await transcript.refresh_messages()
        await pilot.pause()
        assert (
            transcript.query_one(f"#console-activity-disclosure-{marker_id}")
            is disclosure
        )
        assert disclosure.query_one(f"#console-tool-detail-{marker_id}") is body
        assert body.content.plain.count("stdout: alpha") == 1
        assert "Shell: /bin/bash" in body.content.plain
        assert f"CWD: {tmp_path}" in body.content.plain
        assert "Truncated: Yes" in body.content.plain
        assert "Cleanup: Unproven" in body.content.plain
        assert "Exit code: 0" in body.content.plain
        assert app.focused is disclosure.header


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_live_tool_completion_does_not_pull_reader_out_of_history():
    from dataclasses import replace

    history = [
        ConsoleChatMessage(
            role=role,
            content=f"Earlier {index}\n" * 3,
            id=f"history-{index}-{role.value}",
        )
        for index in range(12)
        for role in (ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT)
    ]
    assistant = ConsoleChatMessage(
        role=ConsoleMessageRole.ASSISTANT, content="Working", id="active"
    )
    activity = ConsoleActivityPresentation("tool", "fs_read", "running", call_id="read")
    tool = ConsoleChatMessage(
        role=ConsoleMessageRole.TOOL,
        content="⚙ fs_read",
        id="active-tool",
        activity_presentation=activity,
    )
    app = StyledTranscriptHarness()
    async with app.run_test(size=(100, 24)) as pilot:
        transcript = app.transcript
        transcript.set_messages([*history, assistant, tool], session_id="history")
        await transcript.refresh_messages()
        await pilot.pause()
        transcript.scroll_home(animate=False)
        await pilot.pause()
        assert transcript.max_scroll_y > 0
        before = transcript.scroll_y
        tool = replace(
            tool,
            content="⚙ fs_read → Finished",
            activity_presentation=replace(
                activity, status="success", result_preview="Finished\n" * 10
            ),
        )
        transcript.set_messages([*history, assistant, tool], session_id="history")
        await transcript.refresh_messages()
        await pilot.pause()
        assert transcript.scroll_y == before == 0


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    "boundary",
    [
        "activity-remove",
        "activity-mount",
        "action-remove",
        "action-mount",
        "detail-remove",
        "detail-mount",
        "detail-tail-remove",
        "detail-tail-mount",
        "adjunct-remove",
        "adjunct-mount",
    ],
)
async def test_transcript_update_stops_after_real_owner_removal(monkeypatch, boundary):
    """Every nested await must retire without mounts or committed row signatures."""
    import asyncio
    from dataclasses import replace

    assistant = ConsoleChatMessage(
        role=ConsoleMessageRole.ASSISTANT, content="Answer", id="detach-answer"
    )
    tool = ConsoleChatMessage(
        role=ConsoleMessageRole.TOOL,
        content="Old detail",
        id="detach-tool",
        activity_presentation=ConsoleActivityPresentation(
            "feedback", "Question answered", "done"
        ),
    )
    if boundary.startswith("detail-tail"):
        tool = replace(
            tool,
            activity_presentation=ConsoleActivityPresentation(
                "tool", "fs_read", "success", call_id="read"
            ),
        )
    if boundary == "detail-mount":
        tool = replace(tool, content="")
    app = StyledTranscriptHarness()
    async with app.run_test(size=(100, 32)):
        transcript = app.transcript
        initial_tools = [] if boundary == "activity-mount" else [tool]
        transcript.set_messages([assistant, *initial_tools])
        if boundary == "action-remove":
            transcript.selected_message_id = tool.id
        if boundary == "adjunct-remove":
            transcript.set_original_attempt_previews({assistant.id: "Old attempt"})
        if boundary == "detail-tail-remove":
            transcript.set_annotation_previews({tool.id: ("Old annotation",)})
        await transcript.refresh_messages()
        turn = transcript.query_one(ConsoleAssistantTurnWidget)
        old_signature = transcript._row_signatures[f"assistant-turn:{assistant.id}"]
        if boundary.startswith("activity"):
            target = turn.activity_stack
        elif boundary.startswith("adjunct"):
            target = turn.adjunct_stack
        else:
            assert turn.activity_stack is not None
            disclosure = turn.activity_stack.children[0]
            target = (
                disclosure.action_stack
                if boundary.startswith("action")
                else disclosure.detail_stack
            )
        if boundary in {"activity-mount", "adjunct-mount"}:
            assert target is None
            target = turn  # The first child mounts with its new stack.
        assert target is not None
        method = "remove_children" if boundary.endswith("remove") else "mount"
        original_operation = getattr(target, method)
        original_mount = target.mount
        mounts_after_detach = []
        detached = False

        async def observed_mount(*widgets, **kwargs):
            if not target.is_attached:
                mounts_after_detach.extend(widget.id for widget in widgets)
            return await original_mount(*widgets, **kwargs)

        monkeypatch.setattr(target, "mount", observed_mount)
        if method == "mount":
            original_operation = observed_mount

        async def mutate_then_detach(*args, **kwargs):
            nonlocal detached
            result = await original_operation(*args, **kwargs)
            if not detached:
                detached = True
                await transcript.remove()
            return result

        monkeypatch.setattr(target, method, mutate_then_detach)
        if boundary == "activity-remove":
            transcript.set_messages([assistant, replace(tool, id="new-detach-tool")])
        elif boundary == "activity-mount":
            transcript.set_messages(
                [assistant, tool, replace(tool, id="second-detach-tool")]
            )
        elif boundary == "action-remove":
            transcript.selected_message_id = None
        elif boundary == "action-mount":
            transcript.selected_message_id = tool.id
        elif boundary.startswith("adjunct"):
            transcript.set_original_attempt_previews({assistant.id: "New attempt"})
        elif boundary.startswith("detail-tail"):
            transcript.set_annotation_previews({tool.id: ("New annotation",)})
        else:
            transcript.set_messages([assistant, replace(tool, content="New detail")])
        await asyncio.wait_for(transcript.refresh_messages(), 5)
        assert detached, f"{boundary} did not reach its real mutation"
        assert not transcript.is_attached
        assert mounts_after_detach == []
        assert (
            transcript._row_signatures[f"assistant-turn:{assistant.id}"]
            == old_signature
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_transcript_refresh_lock_resume_stops_after_real_removal(monkeypatch):
    import asyncio

    app = StyledTranscriptHarness()
    async with app.run_test(size=(100, 32)):
        transcript = app.transcript
        assistant = ConsoleChatMessage(
            role=ConsoleMessageRole.ASSISTANT, content="Answer", id="lock-answer"
        )
        transcript.set_messages([assistant])
        await transcript.refresh_messages()
        transcript.set_messages(
            [
                assistant,
                ConsoleChatMessage(
                    role=ConsoleMessageRole.TOOL,
                    content="Question answered",
                    id="lock-tool",
                ),
            ]
        )
        entered = asyncio.Event()
        original_acquire = transcript._refresh_lock.acquire

        async def observed_acquire():
            entered.set()
            return await original_acquire()

        async with transcript._refresh_lock:
            monkeypatch.setattr(transcript._refresh_lock, "acquire", observed_acquire)
            refresh = asyncio.create_task(transcript.refresh_messages())
            await asyncio.wait_for(entered.wait(), 5)
            await transcript.remove()
        await asyncio.wait_for(refresh, 5)
        assert not transcript.is_attached


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("initial_mount", [False, True])
async def test_activity_projection_during_child_composition_eventually_renders(
    monkeypatch, initial_mount
):
    """A composing view must keep the changed projection without an external retry."""
    import asyncio

    entered, release, refresh_entered = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    original_compose = ConsoleAssistantTurnWidget.mount_composed_widgets
    hold = initial_mount
    refresh = None
    assistant = ConsoleChatMessage(
        role=ConsoleMessageRole.ASSISTANT, content="Answer", id="composing-answer"
    )
    tool = ConsoleChatMessage(
        role=ConsoleMessageRole.TOOL,
        content="Question answered",
        id="composing-tool",
        activity_presentation=ConsoleActivityPresentation(
            "feedback", "Question answered", "done"
        ),
    )
    app = StyledTranscriptHarness()
    transcript = app.transcript
    transcript.set_messages([assistant])
    original_acquire = transcript._refresh_lock.acquire

    async def observed_acquire():
        refresh_entered.set()
        return await original_acquire()

    monkeypatch.setattr(transcript._refresh_lock, "acquire", observed_acquire)

    async def held_child_mount(turn, widgets):
        nonlocal hold, refresh
        if hold:
            hold = False
            assert transcript.is_attached and turn.is_attached
            assert turn.activity_stack is None
            assert not turn.answer_widget.is_attached
            entered.set()
            if initial_mount:
                # Inherit the real app context from Textual's composition task.
                transcript.set_messages([assistant, tool])
                refresh = asyncio.create_task(transcript.refresh_messages())
                await asyncio.wait_for(refresh_entered.wait(), 5)
            else:
                await release.wait()
        await original_compose(turn, widgets)

    monkeypatch.setattr(
        ConsoleAssistantTurnWidget, "mount_composed_widgets", held_child_mount
    )
    async with app.run_test(size=(100, 32)) as pilot:
        if not initial_mount:
            hold = True
            refresh_entered.clear()
            recompose = asyncio.create_task(transcript.recompose())
            try:
                await asyncio.wait_for(entered.wait(), 5)
                refresh_entered.clear()
                transcript.set_messages([assistant, tool])
                refresh = asyncio.create_task(transcript.refresh_messages())
                await asyncio.wait_for(refresh_entered.wait(), 5)
                assert not refresh.done(), (
                    "refresh must wait for real child composition"
                )
            finally:
                release.set()
            await asyncio.wait_for(recompose, 5)
        assert refresh is not None
        await asyncio.wait_for(refresh, 5)
        await pilot.pause()
        disclosure = transcript.query_one(
            "#console-activity-disclosure-composing-tool", ConsoleActivityDisclosure
        )
        assert disclosure.is_attached
        assert "Question answered" in str(
            disclosure.detail_stack.children[0].renderable
        )


@pytest.mark.asyncio
async def test_a_running_tools_elapsed_time_is_never_left_clipped(monkeypatch) -> None:
    """TASK-40608: a running tool's status grows when its elapsed time does.

    A tool row's status is as wide as its text. The 0.1 s elapsed tick writes
    the new text without a layout, and it used to rely on the next transcript
    reconcile to lay the row out again. The reconcile now skips copy the row
    already shows, which is exactly what the tick just wrote, so past 10 s the
    status kept its old width and showed ``10.…`` for the rest of the run.
    """
    from tldw_chatbook.Widgets.Console import console_assistant_turn as module

    clock = [100.0]
    monkeypatch.setattr(module, "monotonic", lambda: clock[0])
    running = ConsoleActivityPresentation(
        "tool",
        "fs_read",
        "running",
        call_id="read-1",
        arguments="{}",
        started_at_monotonic=90.06,
    )
    disclosure = ConsoleActivityDisclosure(
        "slow", "fs_read", "running", tool_presentation=running
    )
    # The app's own stylesheet: the status of a tool row is as wide as its text.
    app = StyledActivityHarness(disclosure)

    def reconcile() -> None:
        disclosure.sync_activity(
            "fs_read",
            "running",
            expanded=False,
            selected=False,
            tool_presentation=running,
        )

    async with app.run_test(size=(100, 20)) as pilot:
        reconcile()
        await pilot.pause()
        status = disclosure.header.status_widget
        assert status.content.plain.endswith("9.9s")
        before = status.size.width

        clock[0] = 100.08  # 10.02 s: the text is one cell longer
        disclosure.header._tick_raw_cli_elapsed()  # the 0.1 s timer
        reconcile()  # the 0.2 s reconcile: the same text the tick wrote
        await pilot.pause()

        assert status.content.plain.endswith("10.0s")
        assert status.size.width == before + 1, "the status kept its old width"

        clock[0] = 100.28  # the same length: a repaint is enough
        layouts: list[bool] = []
        update = Static.update

        def recorded(widget, *args, layout=True, **kwargs):
            layouts.append(layout)
            return update(widget, *args, layout=layout, **kwargs)

        monkeypatch.setattr(Static, "update", recorded)
        disclosure.header._tick_raw_cli_elapsed()
        assert layouts == [False], "a tick that keeps the text's length asked for a layout"
        monkeypatch.setattr(Static, "update", update)


@pytest.mark.asyncio
async def test_reapplying_unchanged_activity_copy_updates_no_widget(monkeypatch) -> None:
    """TASK-40608: every transcript reconcile re-applies each activity row.

    ``Static.update`` asks for a whole-screen layout even when handed the copy
    it already shows, so an unchanged row must update nothing; each changed
    part updates only its own widget.
    """
    from dataclasses import replace

    tool = ConsoleActivityPresentation(
        "tool",
        "fs_read",
        "success",
        call_id="read-1",
        arguments="{}",
        result_preview="first line",
        elapsed_seconds=1.0,
    )
    disclosure = ConsoleActivityDisclosure(
        "steady", "fs_read", "success", tool_presentation=tool
    )
    app = ActivityHarness(disclosure)

    def apply(label: str = "fs_read", presentation=tool) -> None:
        disclosure.sync_activity(
            label,
            "success",
            expanded=False,
            selected=False,
            tool_presentation=presentation,
        )

    async with app.run_test() as pilot:
        apply()
        await pilot.pause()
        updated: list[Static] = []
        update = Static.update

        def recorded(widget, *args, **kwargs):
            updated.append(widget)
            return update(widget, *args, **kwargs)

        monkeypatch.setattr(Static, "update", recorded)

        apply()
        assert updated == []

        apply(label="fs_read again")
        assert updated == [disclosure.header.label_widget]
        assert disclosure.header.label_widget.content.plain == "fs_read again"
        updated.clear()

        slower = replace(tool, elapsed_seconds=2.0)
        apply(label="fs_read again", presentation=slower)
        assert updated == [disclosure.header.status_widget]
        assert "2.0s" in disclosure.header.status_widget.content.plain
        updated.clear()

        apply(
            label="fs_read again",
            presentation=replace(slower, result_preview="second line"),
        )
        assert updated == [disclosure.preview]
        assert disclosure.preview.content.plain == "second line"
        updated.clear()

        # The preview is wrapped to its width: a new width wraps again.
        disclosure.preview._wrapped = ("second line", 3)
        apply(
            label="fs_read again",
            presentation=replace(slower, result_preview="second line"),
        )
        assert updated == [disclosure.preview]


def test_raw_cli_elapsed_ticker_is_throttled_to_half_second() -> None:
    from tldw_chatbook.Widgets.Console import console_assistant_turn as module

    assert module._RAW_CLI_ELAPSED_TICK_SECONDS == 0.5


@pytest.mark.asyncio
async def test_replace_detail_widgets_preserves_tool_and_raw_cli_presentations() -> None:
    from time import monotonic
    from tldw_chatbook.Chat.console_chat_models import RawCliPresentation

    tool = ConsoleActivityPresentation(
        "tool",
        "fs_read",
        "running",
        call_id="read-1",
        arguments="{}",
        started_at_monotonic=monotonic() - 1.5,
    )
    tool_disclosure = ConsoleActivityDisclosure(
        "tool-preserve",
        "fs_read",
        "running",
        expanded=True,
        detail_available=True,
        tool_presentation=tool,
    )
    raw_cli = RawCliPresentation(
        invocation_id="inv-1",
        caller="user",
        command="pytest -q",
        shell="/bin/bash",
        cwd="/tmp",
        lifecycle_state="running",
        elapsed_seconds=1.2,
        exit_code=None,
        truncated=False,
        cleanup_proven=None,
        started_at_monotonic=monotonic() - 1.2,
    )
    cli_disclosure = ConsoleActivityDisclosure(
        "cli-preserve",
        "pytest -q",
        "live",
        expanded=True,
        detail_available=True,
        raw_cli_presentation=raw_cli,
    )
    app = ActivityHarness(tool_disclosure, cli_disclosure)

    async with app.run_test() as pilot:
        await pilot.pause()
        await tool_disclosure.replace_detail_widgets([Static("tool detail")])
        await cli_disclosure.replace_detail_widgets([Static("cli detail")])
        await pilot.pause()

        assert tool_disclosure.header.tool_presentation is tool
        assert tool_disclosure.header.status_widget.has_class(
            "console-activity-status-tool"
        )
        assert "Running ·" in tool_disclosure.header.status_widget.content.plain
        assert tool_disclosure.header._raw_cli_elapsed_timer is not None

        assert cli_disclosure.header.raw_cli_presentation is raw_cli
        assert "Running ·" in cli_disclosure.header.status_widget.content.plain
        assert cli_disclosure.header._raw_cli_elapsed_timer is not None
