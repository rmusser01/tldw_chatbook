"""UI tests for ADR-387 Console one-way-door permission floor (TASK-45712)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, Select, Static

from tldw_chatbook.Chat.approval_presentation import (
    ApprovalAuthority,
    _build_approval_payload,
    capture_approval_view,
)
from tldw_chatbook.MCP.hub_tool_catalog import HubTool
from tldw_chatbook.MCP.one_way_door import (
    ONE_WAY_DOOR_OPTIONS,
    ONE_WAY_DOOR_REASON,
    format_one_way_door_inspector_notice,
)
from tldw_chatbook.MCP.permission_store import EffectiveToolState
from tldw_chatbook.UI.MCP_Modules.mcp_permissions_mode import (
    _LEGEND_TEXT,
    format_tool_state_label,
    tool_state_kind,
)
from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import (
    ChatApprovalCard,
    _collapse_pending_calls,
    _default_decision_for_row,
    _options_for_row,
    format_approval_reason,
)

pytestmark = pytest.mark.bootstrap_profile


class _ExecutionPolicy(StrEnum):
    BOUNDED_ABANDONABLE = "bounded_abandonable"


@dataclass(frozen=True)
class _PendingCall:
    """Minimal stand-in matching ``MCPPendingCall`` fields for presentation/card tests."""

    llm_name: str
    server_key: str
    tool_name: str
    server_label: str
    arguments: dict[str, Any]
    reason: str
    options: tuple[str, ...] = ()
    call_id: str = ""
    path_precheck_failed: bool = False
    full_command: str = ""
    warning: str = ""
    scope_notice: str = ""
    effects: tuple[str, ...] = ()
    execution_policy: _ExecutionPolicy = _ExecutionPolicy.BOUNDED_ABANDONABLE
    rationale: str = ""
    description: str = ""
    presentation_authority: ApprovalAuthority | None = None
    requires_individual_review: bool = False
    captured_arguments: dict[str, Any] | None = field(
        default=None, repr=False, compare=False
    )


class _ApprovalCardApp(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.decided: list[dict[str, str]] = []

    def compose(self) -> ComposeResult:
        yield ChatApprovalCard()

    def on_chat_approval_card_approval_decided(
        self, event: ChatApprovalCard.ApprovalDecided
    ) -> None:
        self.decided.append(dict(event.decisions))


def _mcp_authority(profile: str = "default") -> ApprovalAuthority:
    return ApprovalAuthority(
        "mcp",
        profile,
        "Default" if profile == "default" else profile,
        "External MCP",
        "profile",
        "call",
        "Settings ▸ Tools & MCP ▸ Permissions",
        profile == "default",
    )


def _raw_shell_authority() -> ApprovalAuthority:
    return ApprovalAuthority(
        "raw_shell",
        "chat-1",
        "Console chat",
        "/tmp/work",
        "console_chat",
        "call",
        "Disarm or exit",
    )


def _destructive_tool() -> HubTool:
    return HubTool(
        server_key="local:github",
        server_label="GitHub",
        source="local",
        name="delete_repository",
        description="Permanently delete a remote repository.",
        input_schema={"type": "object", "properties": {"repo": {"type": "string"}}},
        tags=("destructive",),
        stale=False,
        executable=True,
    )


def _select_option_values(select: Select) -> list[str]:
    return [str(value) for _prompt, value in select._options if value != Select.BLANK]


def _select_option_labels(select: Select) -> list[str]:
    return [str(prompt) for prompt, value in select._options if value != Select.BLANK]


# ---------------------------------------------------------------------------
# ChatApprovalCard & approval_presentation — one-way-door rows
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mounted_mcp_one_way_door_card_labels_warning_options_and_default_deny():
    warning = (
        "One-way door (Destructive tool): tool is tagged destructive/irreversible. "
        "Irreversible action — explicit per-call confirmation is required."
    )
    pending = [
        _PendingCall(
            llm_name="mcp__github__delete_repository",
            tool_name="delete_repository",
            server_key="local:github",
            server_label="GitHub",
            arguments={"repo": "acme/prod"},
            reason=ONE_WAY_DOOR_REASON,
            call_id="call-owd-1",
            options=ONE_WAY_DOOR_OPTIONS,
            warning=warning,
            presentation_authority=_mcp_authority(),
            requires_individual_review=True,
        )
    ]
    payload = _build_approval_payload(
        "round-owd-mcp",
        "sess-1",
        "run-1",
        pending,
        timeout_seconds=0,
        deadline=None,
        read_global_ToolExecutionPolicy=lambda: _ExecutionPolicy,
    )
    assert payload["calls"][0]["reason"] == ONE_WAY_DOOR_REASON
    assert payload["calls"][0]["warning"] == warning
    assert payload["calls"][0]["options"] == ["approve_once", "deny"]
    assert payload["calls"][0]["requires_individual_review"] is True

    app = _ApprovalCardApp()
    async with app.run_test(size=(100, 30)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(
            payload["calls"],
            timeout_seconds=0,
            round_id=payload["round_id"],
            view=payload["view"],
        )
        await pilot.pause()

        header_text = str(card.query_one(".approval-row-header", Static).content)
        reason_text = str(card.query_one(".approval-row-reason", Static).content)
        warning_text = str(card.query_one(".approval-row-warning", Static).content)
        select = card.query_one(".approval-row-decision", Select)

        assert "· one-way door" in header_text
        assert "Irreversible one-way door action" in reason_text
        assert "standing grants do not apply" in reason_text
        assert warning in warning_text
        assert _select_option_values(select) == ["approve_once", "deny"]
        assert select.value == "deny"


@pytest.mark.asyncio
async def test_mounted_raw_shell_one_way_door_narrows_options_and_omits_session_grant():
    warning = (
        "One-way door (Irreversible git action): git push --force rewrites remote history. "
        "Irreversible action — explicit per-call confirmation is required."
    )
    raw_call = {
        "llm_name": "shell_exec",
        "server_key": "local:__local__",
        "tool_name": "shell_exec",
        "server_label": "Local",
        "arguments": {
            "command": "git push --force origin main",
            "shell": "bash",
            "initial_directory": "/tmp/repo",
            "timeout_seconds": 30,
        },
        "full_command": "git push --force origin main",
        "reason": ONE_WAY_DOOR_REASON,
        "options": ["approve_once", "deny"],
        "warning": warning,
        "scope_notice": "One-way door actions cannot use session-wide shell approval.",
        "call_id": "call-shell-owd",
        "requires_individual_review": True,
    }

    assert [value for _label, value in _options_for_row(raw_call)] == [
        "approve_once",
        "deny",
    ]
    assert "All shell · session" not in [
        label for label, _value in _options_for_row(raw_call)
    ]
    assert _default_decision_for_row(raw_call, ["approve_once", "deny"]) == "deny"

    app = _ApprovalCardApp()
    async with app.run_test(size=(100, 35)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch([raw_call], timeout_seconds=0, round_id="round-shell-owd")
        await pilot.pause()

        header_text = str(card.query_one(".approval-row-header", Static).content)
        reason_text = str(card.query_one(".approval-row-reason", Static).content)
        warning_text = str(card.query_one(".approval-row-raw-warning", Static).content)
        select = card.query_one(".approval-row-decision", Select)

        assert "· one-way door" in header_text
        assert "Irreversible one-way door action" in reason_text
        assert warning in warning_text
        assert _select_option_values(select) == ["approve_once", "deny"]
        assert "All shell · session" not in _select_option_labels(select)
        assert select.value == "deny"


@pytest.mark.asyncio
async def test_mounted_raw_shell_one_way_door_with_captured_view():
    warning = (
        "One-way door (Irreversible git action): git push --force rewrites remote history."
    )
    pending = [
        _PendingCall(
            llm_name="shell_exec",
            server_key="local:__local__",
            tool_name="shell_exec",
            server_label="Local",
            arguments={
                "command": "git push --force origin main",
                "shell": "bash",
                "initial_directory": "/tmp/repo",
                "timeout_seconds": 30,
            },
            full_command="git push --force origin main",
            reason=ONE_WAY_DOOR_REASON,
            options=("approve_once", "approve_session", "deny"),
            warning=warning,
            call_id="call-shell-owd-view",
            presentation_authority=_raw_shell_authority(),
            requires_individual_review=False,
        )
    ]
    payload = _build_approval_payload(
        "round-shell-view",
        "sess-1",
        "run-1",
        pending,
        timeout_seconds=0,
        deadline=None,
        read_global_ToolExecutionPolicy=lambda: _ExecutionPolicy,
    )
    assert payload["view"].bulk_once is False
    assert payload["view"].rows[0].legal_decisions == ("approve_once", "deny")
    assert payload["view"].rows[0].requires_review is True

    app = _ApprovalCardApp()
    async with app.run_test(size=(100, 35)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(
            payload["calls"],
            timeout_seconds=0,
            round_id=payload["round_id"],
            view=payload["view"],
        )
        await pilot.pause()

        header_text = str(card.query_one(".approval-row-header", Static).content)
        warning_text = str(card.query_one(".approval-row-raw-warning", Static).content)
        select = card.query_one(".approval-row-decision", Select)

        assert "· one-way door" in header_text
        assert warning in warning_text
        assert _select_option_values(select) == ["approve_once", "deny"]
        assert "All shell · session" not in _select_option_labels(select)
        assert select.value == "deny"


@pytest.mark.asyncio
async def test_mixed_batch_disables_bulk_once_while_preserving_reversible_row_options():
    reversible = _PendingCall(
        llm_name="mcp__docs__search",
        tool_name="search",
        server_key="local:docs",
        server_label="Docs",
        arguments={"query": "adr-387"},
        reason="ask",
        call_id="call-rev-1",
        options=(
            "approve_once",
            "approve_session",
            "allow_matching",
            "always_allow",
            "deny",
        ),
        presentation_authority=_mcp_authority(),
        requires_individual_review=False,
    )
    owd = _PendingCall(
        llm_name="mcp__github__delete_repository",
        tool_name="delete_repository",
        server_key="local:github",
        server_label="GitHub",
        arguments={"repo": "acme/prod"},
        reason=ONE_WAY_DOOR_REASON,
        call_id="call-owd-2",
        # Even if a producer supplied wider options and False review flag,
        # approval_presentation must enforce the one-way-door floor.
        options=("approve_once", "approve_session", "always_allow", "deny"),
        warning="One-way door (Destructive tool): deletes repository.",
        presentation_authority=_mcp_authority(),
        requires_individual_review=False,
    )
    view = capture_approval_view(
        [reversible, owd],
        round_id="round-mixed",
        session_id="sess-1",
        run_id="run-1",
        revision=1,
    )

    assert view.bulk_once is False
    assert view.bulk_deny is True
    rev_row, owd_row = view.rows
    assert rev_row.requires_review is False
    assert rev_row.legal_decisions == (
        "approve_once",
        "approve_session",
        "allow_matching",
        "always_allow",
        "deny",
    )
    assert owd_row.requires_review is True
    assert owd_row.legal_decisions == ("approve_once", "deny")
    assert "Irreversible one-way door action" in owd_row.withheld_scope_copy
    assert "standing grants do not apply" in owd_row.withheld_scope_copy

    payload = _build_approval_payload(
        "round-mixed",
        "sess-1",
        "run-1",
        [reversible, owd],
        timeout_seconds=0,
        deadline=None,
        read_global_ToolExecutionPolicy=lambda: _ExecutionPolicy,
    )
    app = _ApprovalCardApp()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(
            payload["calls"],
            timeout_seconds=0,
            round_id=payload["round_id"],
            view=payload["view"],
        )
        await pilot.pause()

        assert card._bulk_once_available is False
        bulk_btn = card.query_one("#approval-approve-all", Button)
        assert "Allow all" not in str(bulk_btn.label)
        assert "Review individually" in str(bulk_btn.label)

        selects = list(card.query(".approval-row-decision"))
        assert len(selects) == 2
        assert _select_option_values(selects[0]) == [
            "approve_once",
            "approve_session",
            "allow_matching",
            "always_allow",
            "deny",
        ]
        assert selects[0].value == "approve_once"
        assert _select_option_values(selects[1]) == ["approve_once", "deny"]
        assert selects[1].value == "deny"

        # Clicking the bulk button must open individual review, never auto-submit.
        await pilot.click(bulk_btn)
        await pilot.pause()
        assert app.decided == []
        withheld = list(card.query(".approval-row-withheld-scope"))
        assert any(
            w.display and "Irreversible one-way door action" in str(w.content)
            for w in withheld
        )


def test_format_approval_reason_and_default_decision_helpers():
    assert "Irreversible one-way door action" in format_approval_reason(
        {"reason": ONE_WAY_DOOR_REASON}
    )
    assert (
        _default_decision_for_row(
            {"reason": ONE_WAY_DOOR_REASON}, ["approve_once", "deny"]
        )
        == "deny"
    )
    assert _default_decision_for_row({"reason": "ask"}, ["approve_once", "deny"]) == (
        "approve_once"
    )


@pytest.mark.asyncio
async def test_name_collapsed_group_promotes_second_call_one_way_door_metadata():
    warning = (
        "One-way door (Database destructive): DROP TABLE users is irreversible."
    )
    calls = [
        {
            "llm_name": "mcp__db__run_sql",
            "server_key": "local:db",
            "tool_name": "run_sql",
            "server_label": "DB",
            "arguments": {"sql": "SELECT 1"},
            "reason": "ask",
            "options": [
                "approve_once",
                "approve_session",
                "allow_matching",
                "always_allow",
                "deny",
            ],
            "warning": "",
            "requires_individual_review": False,
        },
        {
            "llm_name": "mcp__db__run_sql",
            "server_key": "local:db",
            "tool_name": "run_sql",
            "server_label": "DB",
            "arguments": {"sql": "DROP TABLE users"},
            "reason": ONE_WAY_DOOR_REASON,
            "options": ["approve_once", "deny"],
            "warning": warning,
            "requires_individual_review": True,
        },
    ]

    collapsed = _collapse_pending_calls(calls)
    assert len(collapsed) == 1
    assert collapsed[0]["count"] == 2
    assert collapsed[0]["reason"] == ONE_WAY_DOOR_REASON
    assert collapsed[0]["warning"] == warning
    assert collapsed[0]["options"] == ["approve_once", "deny"]
    assert collapsed[0]["requires_individual_review"] is True

    app = _ApprovalCardApp()
    async with app.run_test(size=(100, 35)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(calls, timeout_seconds=0, round_id="round-collapsed-owd")
        await pilot.pause()

        header_text = str(card.query_one(".approval-row-header", Static).content)
        reason_text = str(card.query_one(".approval-row-reason", Static).content)
        warning_text = str(card.query_one(".approval-row-warning", Static).content)
        select = card.query_one(".approval-row-decision", Select)

        assert "· one-way door" in header_text
        assert "×2" in header_text
        assert "Irreversible one-way door action" in reason_text
        assert warning in warning_text
        assert _select_option_values(select) == ["approve_once", "deny"]
        assert select.value == "deny"
        assert card._bulk_once_available is False


@pytest.mark.asyncio
async def test_raw_shell_one_way_door_omits_dangling_session_scope_when_empty():
    raw_call = {
        "llm_name": "shell_exec",
        "server_key": "local:__local__",
        "tool_name": "shell_exec",
        "server_label": "Local",
        "arguments": {
            "command": "rm -rf ./build",
            "shell": "bash",
            "initial_directory": "/tmp/repo",
            "timeout_seconds": 30,
        },
        "full_command": "rm -rf ./build",
        "reason": ONE_WAY_DOOR_REASON,
        "options": ["approve_once", "deny"],
        "warning": "One-way door (Destructive delete): rm -rf ./build.",
        "scope_notice": "",
        "call_id": "call-raw-empty-scope",
        "requires_individual_review": True,
    }
    app = _ApprovalCardApp()
    async with app.run_test(size=(100, 35)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch([raw_call], timeout_seconds=0, round_id="round-raw-empty-scope")
        await pilot.pause()

        assert list(card.query(".approval-row-raw-scope")) == []
        assert "DANGER:" in str(
            card.query_one(".approval-row-raw-warning", Static).content
        )


@pytest.mark.asyncio
async def test_card_reuse_across_rounds_has_no_stale_owd_state_and_uncaptured_multi_row_disables_bulk():
    ordinary_call = {
        "llm_name": "mcp__docs__search",
        "server_key": "local:docs",
        "tool_name": "search",
        "server_label": "Docs",
        "arguments": {"query": "hello"},
        "reason": "ask",
        "call_id": "call-ord-1",
    }
    owd_call_a = {
        "llm_name": "mcp__github__delete_repository",
        "server_key": "local:github",
        "tool_name": "delete_repository",
        "server_label": "GitHub",
        "arguments": {"repo": "acme/a"},
        "reason": ONE_WAY_DOOR_REASON,
        "options": ["approve_once", "deny"],
        "warning": "One-way door warning A.",
        "call_id": "call-owd-a",
        "requires_individual_review": True,
    }
    owd_call_b = {
        **owd_call_a,
        "arguments": {"repo": "acme/b"},
        "warning": "One-way door warning B.",
        "call_id": "call-owd-b",
    }

    app = _ApprovalCardApp()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)

        # Round 1: ordinary
        card.set_batch([ordinary_call], timeout_seconds=0, round_id="r1")
        await pilot.pause()
        assert "· one-way door" not in str(
            card.query_one(".approval-row-header", Static).content
        )
        assert list(card.query(".approval-row-warning")) == []
        assert card.query_one(".approval-row-decision", Select).value == "approve_once"
        assert card._bulk_once_available is True

        # Round 2: OWD warning A
        card.set_batch([owd_call_a], timeout_seconds=0, round_id="r2")
        await pilot.pause()
        assert "· one-way door" in str(
            card.query_one(".approval-row-header", Static).content
        )
        assert (
            str(card.query_one(".approval-row-warning", Static).content)
            == "One-way door warning A."
        )
        assert _select_option_values(
            card.query_one(".approval-row-decision", Select)
        ) == ["approve_once", "deny"]
        assert card.query_one(".approval-row-decision", Select).value == "deny"
        assert card._bulk_once_available is False

        # Round 3: OWD warning B (in-place single-row reuse path)
        card.set_batch([owd_call_b], timeout_seconds=0, round_id="r3")
        await pilot.pause()
        assert "· one-way door" in str(
            card.query_one(".approval-row-header", Static).content
        )
        assert (
            str(card.query_one(".approval-row-warning", Static).content)
            == "One-way door warning B."
        )
        assert _select_option_values(
            card.query_one(".approval-row-decision", Select)
        ) == ["approve_once", "deny"]
        assert card.query_one(".approval-row-decision", Select).value == "deny"
        assert card._bulk_once_available is False

        # Round 4: back to ordinary — zero stale OWD badge, warning, or narrowed options
        card.set_batch(
            [{**ordinary_call, "call_id": "call-ord-4"}],
            timeout_seconds=0,
            round_id="r4",
        )
        await pilot.pause()
        assert "· one-way door" not in str(
            card.query_one(".approval-row-header", Static).content
        )
        assert list(card.query(".approval-row-warning")) == []
        assert list(card.query(".approval-row-reason")) == []
        select = card.query_one(".approval-row-decision", Select)
        assert _select_option_values(select) == [
            "approve_once",
            "approve_session",
            "allow_matching",
            "always_allow",
            "deny",
        ]
        assert select.value == "approve_once"
        assert card._bulk_once_available is True

        # Round 5: multi-row set_batch(..., view=None) with one OWD row disables bulk-once
        card.set_batch(
            [{**ordinary_call, "call_id": "call-ord-5"}, owd_call_a],
            timeout_seconds=0,
            round_id="r5",
        )
        await pilot.pause()
        assert card._bulk_once_available is False
        bulk_btn = card.query_one("#approval-approve-all", Button)
        assert "Review individually" in str(bulk_btn.label)
        await pilot.click(bulk_btn)
        await pilot.pause()
        assert app.decided == []


@pytest.mark.asyncio
async def test_warning_renders_rich_markup_tokens_verbatim():
    markup_warning = "One-way door: [bold red]rm -rf[/bold red] [/invalid]"
    mcp_owd = {
        "llm_name": "mcp__github__delete_repository",
        "server_key": "local:github",
        "tool_name": "delete_repository",
        "server_label": "GitHub",
        "arguments": {"repo": "acme/prod"},
        "reason": ONE_WAY_DOOR_REASON,
        "options": ["approve_once", "deny"],
        "warning": markup_warning,
        "call_id": "call-markup-mcp",
        "requires_individual_review": True,
    }
    raw_owd = {
        "llm_name": "shell_exec",
        "server_key": "local:__local__",
        "tool_name": "shell_exec",
        "server_label": "Local",
        "arguments": {"command": "rm -rf ./tmp"},
        "full_command": "rm -rf ./tmp",
        "reason": ONE_WAY_DOOR_REASON,
        "options": ["approve_once", "deny"],
        "warning": markup_warning,
        "scope_notice": "",
        "call_id": "call-markup-raw",
        "requires_individual_review": True,
    }

    app = _ApprovalCardApp()
    async with app.run_test(size=(100, 35)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch([mcp_owd], timeout_seconds=0, round_id="round-markup-mcp")
        await pilot.pause()
        assert (
            str(card.query_one(".approval-row-warning", Static).content)
            == markup_warning
        )

        card.set_batch([raw_owd], timeout_seconds=0, round_id="round-markup-raw")
        await pilot.pause()
        assert markup_warning in str(
            card.query_one(".approval-row-raw-warning", Static).content
        )


# ---------------------------------------------------------------------------
# Settings → Tools & MCP → Permissions & Inspector
# ---------------------------------------------------------------------------


def test_permissions_legend_and_state_labels_for_one_way_door_tools():
    assert "⛨ one-way door" in _LEGEND_TEXT
    assert "⚑ high-risk floor" in _LEGEND_TEXT

    # One-way-door tool with explicit tool_override="allow" floored to ask
    floored_override = EffectiveToolState(
        state="ask",
        origin="tool_override",
        risk_floored=True,
        one_way_door=True,
    )
    assert format_tool_state_label(floored_override) == "Ask ⛨"
    assert tool_state_kind(floored_override) == "warning"

    # One-way-door tool with default ask (not floored)
    default_ask = EffectiveToolState(
        state="ask",
        origin="global_default",
        risk_floored=False,
        one_way_door=True,
    )
    assert format_tool_state_label(default_ask) == "Ask ⛨"
    assert tool_state_kind(default_ask) == "warning"

    # One-way-door tool explicitly denied stays Off (error) AND visibly badged
    denied_owd = EffectiveToolState(
        state="deny",
        origin="tool_override",
        risk_floored=False,
        one_way_door=True,
    )
    assert format_tool_state_label(denied_owd) == "Off ⛨"
    assert tool_state_kind(denied_owd) == "error"

    # Ordinary and high-risk-only rows remain completely unchanged
    assert (
        format_tool_state_label(
            EffectiveToolState(state="allow", origin="tool_override")
        )
        == "Allow •"
    )
    assert (
        format_tool_state_label(
            EffectiveToolState(state="ask", origin="server_default", risk_floored=True)
        )
        == "Ask ⚑"
    )
    assert (
        format_tool_state_label(
            EffectiveToolState(state="deny", origin="tool_override")
        )
        == "Off •"
    )
    assert (
        tool_state_kind(EffectiveToolState(state="allow", origin="tool_override"))
        == "ready"
    )


def test_inspector_risk_floored_notice_for_one_way_door_states():
    from tldw_chatbook.UI.MCP_Modules.mcp_inspector import _risk_floored_notice

    expected = format_one_way_door_inspector_notice()
    for state in (
        EffectiveToolState(
            state="ask", origin="tool_override", risk_floored=True, one_way_door=True
        ),
        EffectiveToolState(
            state="ask", origin="global_default", risk_floored=False, one_way_door=True
        ),
        EffectiveToolState(
            state="deny", origin="tool_override", risk_floored=False, one_way_door=True
        ),
    ):
        assert _risk_floored_notice(state) == expected

    # Non-OWD notices stay unchanged
    assert "High-risk tool" in _risk_floored_notice(
        EffectiveToolState(state="ask", origin="server_default", risk_floored=True)
    )
    assert "Asks on every call" in _risk_floored_notice(
        EffectiveToolState(state="ask", origin="tool_override", risk_floored=True)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "effective",
    [
        EffectiveToolState(
            state="ask", origin="tool_override", risk_floored=True, one_way_door=True
        ),
        EffectiveToolState(
            state="ask", origin="global_default", risk_floored=False, one_way_door=True
        ),
        EffectiveToolState(
            state="deny", origin="tool_override", risk_floored=False, one_way_door=True
        ),
    ],
)
async def test_mounted_inspector_renders_one_way_door_notice_for_all_states(
    effective: EffectiveToolState,
):
    from tldw_chatbook.UI.MCP_Modules.mcp_inspector import MCPInspector

    class _InspectorHarnessApp(App[None]):
        def compose(self) -> ComposeResult:
            yield MCPInspector()

    app = _InspectorHarnessApp()
    async with app.run_test(size=(100, 50)) as pilot:
        inspector = app.query_one(MCPInspector)
        await inspector.show_permission(_destructive_tool(), effective)
        await pilot.pause()

        notice = str(
            app.query_one("#mcp-inspector-permission-notice", Static).content
        )
        assert notice == format_one_way_door_inspector_notice()
        assert not list(app.query("#mcp-inspector-reallow"))


@pytest.mark.asyncio
async def test_mounted_inspector_one_way_door_arg_rules_config_changed_and_cascade():
    from tldw_chatbook.UI.MCP_Modules.mcp_inspector import MCPInspector

    class _InspectorHarnessApp(App[None]):
        def compose(self) -> ComposeResult:
            yield MCPInspector()

    app = _InspectorHarnessApp()
    async with app.run_test(size=(100, 50)) as pilot:
        inspector = app.query_one(MCPInspector)

        # 1. Stored exact-input allow rule on OWD tool is flagged inert + cascade shows ⛨
        floored_owd = EffectiveToolState(
            state="ask", origin="tool_override", risk_floored=True, one_way_door=True
        )
        await inspector.show_permission(
            _destructive_tool(),
            floored_owd,
            cascade=("allow", None, "ask"),
            arg_rules=[{"rule_id": "rule-1", "args_json": '{"repo":"acme/prod"}'}],
        )
        await pilot.pause()
        rule_text = str(app.query_one("#mcp-inspector-arg-rule-0", Static).content)
        assert rule_text.startswith("Exact-input allow (not in effect: risk floor)")
        cascade_tool = str(
            app.query_one("#mcp-inspector-permission-cascade-tool", Static).content
        )
        assert "Allow ⛨" in cascade_tool

        # 2. config_changed=True on OWD tool still shows OWD floor notice and suppresses Re-allow
        changed_owd = EffectiveToolState(
            state="ask",
            origin="tool_override",
            config_changed=True,
            one_way_door=True,
        )
        await inspector.show_permission(_destructive_tool(), changed_owd)
        await pilot.pause()
        notice = str(
            app.query_one("#mcp-inspector-permission-notice", Static).content
        )
        assert notice == format_one_way_door_inspector_notice()
        assert not list(app.query("#mcp-inspector-reallow"))
