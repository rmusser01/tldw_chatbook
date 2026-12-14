from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
from Tests.UI.consolidated_css import BUNDLED_STYLESHEET
from textual.app import App, ComposeResult
from textual.widgets import Static

from tldw_chatbook.Chat.console_display_state import (
    ConsoleDisplayRow,
    ConsoleInspectorState,
)
from tldw_chatbook.Widgets.Console.console_send_authority_summary import (
    ConsoleSendAuthoritySummary,
    project_console_send_authority,
)


def _state(**overrides) -> ConsoleInspectorState:
    values = {
        "rows": (
            ConsoleDisplayRow("Workspace", "Research Lab"),
            ConsoleDisplayRow("Selected conversation", "Research conversation 3"),
            ConsoleDisplayRow("Provider", "ready", status="ready"),
            ConsoleDisplayRow("Sources", "ready", status="ready"),
        ),
    }
    values.update(overrides)
    return ConsoleInspectorState(**values)


def test_projection_is_one_frozen_five_fact_value_for_saved_conversation() -> None:
    projection = project_console_send_authority(_state())

    assert projection.where == "Research Lab › Research conversation 3"
    assert projection.scope == "Everything available"
    assert projection.run == "Ready"
    assert projection.sources == "None staged"
    assert projection.approvals == "None pending"
    assert projection.hooks_summary == ""
    assert projection.library_summary == ""
    assert projection.capture_summary == ""
    assert tuple(projection.__dataclass_fields__) == (
        "where",
        "scope",
        "run",
        "sources",
        "approvals",
        "hooks_summary",
        "library_summary",
        "capture_summary",
    )
    with pytest.raises(FrozenInstanceError):
        projection.run = "Changed"  # type: ignore[misc]


def test_projection_uses_explicit_default_and_temporary_fallbacks() -> None:
    state = _state(
        rows=(
            ConsoleDisplayRow("Selected conversation", "No active conversation"),
            ConsoleDisplayRow("Provider", "ready", status="ready"),
        ),
        ephemeral=True,
    )

    assert project_console_send_authority(state).where == (
        "Default › Temporary conversation · Temporary"
    )


def test_projection_marks_named_ephemeral_conversation_temporary() -> None:
    assert project_console_send_authority(_state(ephemeral=True)).where.endswith(
        "Research conversation 3 · Temporary"
    )


@pytest.mark.parametrize(
    ("prefill_rows", "scope_item_count", "expected"),
    [
        (
            (
                ConsoleDisplayRow("Prefill (pinned)", "Pinned"),
                ConsoleDisplayRow("Prefill (next send only)", "One shot"),
            ),
            4,
            "One-shot prefill · narrowed to 4 items",
        ),
        (
            (ConsoleDisplayRow("Prefill (pinned)", "Pinned"),),
            2,
            "Pinned prefill · narrowed to 2 items",
        ),
        ((), 3, "narrowed to 3 items"),
    ],
)
def test_projection_scope_precedence(prefill_rows, scope_item_count, expected) -> None:
    state = _state(rows=_state().rows + prefill_rows, scope_item_count=scope_item_count)

    assert project_console_send_authority(state).scope == expected


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"run_active": True}, "Running"),
        ({"pending_approval_count": 1, "run_active": True}, "Waiting for approval"),
        (
            {
                "rows": _state().rows
                + (ConsoleDisplayRow("Next action", "Reconnect"),),
                "pending_approval_count": 1,
            },
            "Recovery required",
        ),
        (
            {
                "rows": (
                    ConsoleDisplayRow("Provider", "missing", status="blocked"),
                    ConsoleDisplayRow("Sources", "ready", status="ready"),
                ),
                "run_active": True,
            },
            "Blocked",
        ),
        (
            {
                "rows": (
                    ConsoleDisplayRow("Provider", "ready", status="ready"),
                    ConsoleDisplayRow("RAG/source", "missing", status="blocked"),
                )
            },
            "Blocked",
        ),
    ],
)
def test_projection_run_precedence(changes, expected) -> None:
    assert project_console_send_authority(_state(**changes)).run == expected


def test_projection_uses_typed_nonzero_counts() -> None:
    projection = project_console_send_authority(
        _state(staged_source_count=2, pending_approval_count=1)
    )

    assert projection.sources == "2 staged"
    assert projection.approvals == "1 pending · action required"


def test_projection_never_invents_ready_for_incomplete_ownership() -> None:
    projection = project_console_send_authority(
        _state(rows=(ConsoleDisplayRow("Unknown", "secret"),))
    )

    assert projection.where == "Default › No active conversation"
    assert projection.scope == "Everything available"
    assert projection.run == "Inspector data incomplete"


class _SummaryHarness(App):
    CSS_PATH = str(BUNDLED_STYLESHEET)
    def __init__(self, state: ConsoleInspectorState) -> None:
        super().__init__()
        self.state = state

    def compose(self) -> ComposeResult:
        yield ConsoleSendAuthoritySummary(self.state)


EXPECTED_IDS = (
    "console-send-authority-heading",
    "console-send-authority-where",
    "console-send-authority-scope",
    "console-send-authority-run",
    "console-send-authority-sources",
    "console-send-authority-approvals",
)
OPTIONAL_IDS = (
    "console-send-authority-hooks",
    "console-send-authority-library",
    "console-send-authority-capture",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [34, 80])
async def test_summary_is_one_focus_stop_with_exactly_six_fixed_rows(width) -> None:
    app = _SummaryHarness(_state())

    async with app.run_test(size=(width, 12)):
        summary = app.query_one(
            "#console-send-authority-summary", ConsoleSendAuthoritySummary
        )
        assert tuple(child.id for child in summary.children) == (
            *EXPECTED_IDS,
            *OPTIONAL_IDS,
        )
        visible_children = [child for child in summary.children if child.display]
        assert tuple(child.id for child in visible_children) == EXPECTED_IDS
        assert summary.can_focus
        assert all(not child.can_focus for child in summary.children)
        assert summary.region.height == 6
        for child in visible_children:
            assert child.region.height == 1
            assert str(child.styles.text_wrap) == "nowrap"
            assert str(child.styles.text_overflow) == "ellipsis"


@pytest.mark.asyncio
async def test_summary_sync_atomically_patches_rows_without_recompose(
    monkeypatch,
) -> None:
    before = _state()
    app = _SummaryHarness(before)

    async with app.run_test(size=(80, 12)) as pilot:
        summary = app.query_one(
            "#console-send-authority-summary", ConsoleSendAuthoritySummary
        )
        identities = {child.id: child for child in summary.children}
        updates = []
        update = Static.update

        def record_update(row, content="", *, layout=True):
            if row.parent is summary:
                updates.append((row.id, layout))
            return update(row, content, layout=layout)

        monkeypatch.setattr(Static, "update", record_update)
        after = _state(
            rows=(
                ConsoleDisplayRow("Workspace", "Studio"),
                ConsoleDisplayRow("Selected conversation", "Draft B"),
                ConsoleDisplayRow("Provider", "ready", status="ready"),
            ),
            staged_source_count=3,
            pending_approval_count=2,
        )

        summary.sync_state(after)
        await pilot.pause()

        assert summary.last_state is after
        assert summary.recompose_count == 0
        assert {child.id: child for child in summary.children} == identities
        assert updates == [
            ("console-send-authority-where", False),
            ("console-send-authority-run", False),
            ("console-send-authority-sources", False),
            ("console-send-authority-approvals", False),
        ]
        rendered = "\n".join(str(child.renderable) for child in summary.children)
        assert "Studio › Draft B" in rendered
        assert "3 staged" in rendered
        assert "2 pending · action required" in rendered
        assert "Research Lab" not in rendered


@pytest.mark.asyncio
async def test_summary_sync_defers_when_a_fact_row_is_temporarily_missing() -> None:
    """A recompose window cannot turn an authority refresh into an exception."""

    before = _state()
    app = _SummaryHarness(before)

    async with app.run_test(size=(80, 12)) as pilot:
        summary = app.query_one(
            "#console-send-authority-summary", ConsoleSendAuthoritySummary
        )
        where = summary.query_one("#console-send-authority-where", Static)
        rendered_before = str(where.renderable)
        scope = summary.query_one("#console-send-authority-scope", Static)
        await scope.remove()
        await pilot.pause()
        after = _state(
            rows=(
                ConsoleDisplayRow("Workspace", "Studio"),
                ConsoleDisplayRow("Selected conversation", "Draft B"),
                ConsoleDisplayRow("Provider", "ready", status="ready"),
            )
        )

        summary.sync_state(after)

        assert summary.last_state is before
        assert str(where.renderable) == rendered_before


@pytest.mark.asyncio
async def test_unicode_tooltips_and_context_help_only_expose_complete_values() -> None:
    long_state = _state(
        rows=(
            ConsoleDisplayRow("Workspace", "研究所🧪" * 8),
            ConsoleDisplayRow("Selected conversation", "会話💡" * 8),
            ConsoleDisplayRow("Provider", "ready", status="ready"),
            ConsoleDisplayRow("Prefill (next send only)", "literal [bold] markup"),
        ),
        scope_item_count=1234,
    )
    app = _SummaryHarness(long_state)

    async with app.run_test(size=(34, 12)) as pilot:
        summary = app.query_one(
            "#console-send-authority-summary", ConsoleSendAuthoritySummary
        )
        where = summary.query_one("#console-send-authority-where", Static)
        scope = summary.query_one("#console-send-authority-scope", Static)
        projection = project_console_send_authority(long_state)
        assert str(where.tooltip) == projection.where
        assert str(scope.tooltip) == projection.scope
        assert summary.contextual_help_rows() == (
            ("Where", projection.where),
            ("Scope", projection.scope),
            ("Run", projection.run),
            ("Sources", projection.sources),
            ("Approvals", projection.approvals),
        )
        assert "[bold]" not in str(scope.renderable)

        await pilot.resize_terminal(160, 12)
        await pilot.pause()
        assert where.tooltip is None
        assert scope.tooltip is None

        await pilot.resize_terminal(34, 12)
        summary.sync_state(
            _state(
                rows=(
                    ConsoleDisplayRow("Workspace", "A"),
                    ConsoleDisplayRow("Selected conversation", "B"),
                    ConsoleDisplayRow("Provider", "ready", status="ready"),
                )
            )
        )
        await pilot.pause()
        assert summary.query_one("#console-send-authority-where").tooltip is None
        assert summary.query_one("#console-send-authority-scope").tooltip is None


@pytest.mark.asyncio
async def test_optional_posture_summaries_render_in_expanded_summary_and_tooltip() -> None:
    app = _SummaryHarness(_state())

    async with app.run_test(size=(80, 16)) as pilot:
        summary = app.query_one(
            "#console-send-authority-summary", ConsoleSendAuthoritySummary
        )
        assert summary.region.height == 6
        assert summary.tooltip is None

        summary.sync_state(
            _state(),
            hooks_summary="2 active (PreToolUse)",
            library_summary="Auto-retrieve on · Direct tools off",
            capture_summary="Saving to device",
        )
        await pilot.pause()

        assert summary.region.height == 9
        assert tuple(child.id for child in summary.children if child.display) == (
            *EXPECTED_IDS,
            *OPTIONAL_IDS,
        )
        assert (
            str(summary.query_one("#console-send-authority-hooks", Static).renderable)
            == "Hooks: 2 active (PreToolUse)"
        )
        assert (
            str(summary.query_one("#console-send-authority-library", Static).renderable)
            == "Library: Auto-retrieve on · Direct tools off"
        )
        assert (
            str(summary.query_one("#console-send-authority-capture", Static).renderable)
            == "Capture: Saving to device"
        )
        tooltip_text = str(summary.tooltip)
        assert "Hooks: 2 active (PreToolUse)" in tooltip_text
        assert "Library: Auto-retrieve on · Direct tools off" in tooltip_text
        assert "Capture: Saving to device" in tooltip_text
        assert ("Hooks", "2 active (PreToolUse)") in summary.contextual_help_rows()

        summary.set_compact(True)
        await pilot.pause()
        assert summary.region.height == 2
        assert (
            str(summary.query_one("#console-send-authority-heading", Static).renderable)
            == "If I send now? · +7 more"
        )
        assert "Capture: Saving to device" in str(summary.tooltip)

        summary.set_compact(False)
        summary.sync_state(
            _state(),
            hooks_summary="",
            library_summary="",
            capture_summary="",
        )
        await pilot.pause()
        assert summary.region.height == 6
        assert tuple(child.id for child in summary.children if child.display) == (
            EXPECTED_IDS
        )
        assert summary.tooltip is None


@pytest.mark.asyncio
async def test_optional_posture_rows_rapid_toggle_and_canonical_order() -> None:
    """Static optional rows never raise DuplicateIds on rapid toggles and keep canonical order."""
    app = _SummaryHarness(_state())

    async with app.run_test(size=(80, 16)) as pilot:
        summary = app.query_one(
            "#console-send-authority-summary", ConsoleSendAuthoritySummary
        )
        identities = {child.id: child for child in summary.children}

        # Populate capture first, then reveal hooks after it: canonical order
        # must still place Hooks ahead of Capture.
        summary.sync_state(_state(), capture_summary="Saving to device")
        summary.sync_state(
            _state(),
            hooks_summary="1 active (PreToolUse)",
            capture_summary="Saving to device",
        )
        # Rapid synchronous toggle on -> off -> on without awaiting between calls.
        summary.sync_state(_state(), hooks_summary="", capture_summary="")
        summary.sync_state(
            _state(),
            hooks_summary="3 active (PreToolUse)",
            capture_summary="Saving to device",
        )
        await pilot.pause()

        assert {child.id: child for child in summary.children} == identities
        assert summary.region.height == 8
        visible_ids = tuple(child.id for child in summary.children if child.display)
        assert visible_ids == (
            *EXPECTED_IDS,
            "console-send-authority-hooks",
            "console-send-authority-capture",
        )
        assert (
            str(summary.query_one("#console-send-authority-hooks", Static).renderable)
            == "Hooks: 3 active (PreToolUse)"
        )
        assert (
            str(summary.query_one("#console-send-authority-capture", Static).renderable)
            == "Capture: Saving to device"
        )
        assert summary.query_one("#console-send-authority-library", Static).display is False
