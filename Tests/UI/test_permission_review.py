"""Mounted Console review commands and proposal boundaries."""

from dataclasses import replace

import pytest
from textual.widgets import Input

from textual import on
from textual.app import ComposeResult
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.Chat.console_chat_controller import _build_approval_payload
from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
from tldw_chatbook.Chat.approval_presentation import (
    capture_approval_view,
    profile_authority,
)
from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import ChatApprovalCard

pytestmark = pytest.mark.bootstrap_profile


class _PaintedCardHarness(ConsolidatedCSSApp):
    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def __init__(self):
        super().__init__()
        self.decided = []

    def compose(self) -> ComposeResult:
        yield ChatApprovalCard(id="chat-approval-card")

    @on(ChatApprovalCard.ApprovalDecided)
    def capture_decision(self, event):
        self.decided.append(event.decisions)


def _owner_payload(count=1):
    calls = [
        MCPPendingCall(
            llm_name="read",
            tool_name="read",
            server_key="external:test",
            server_label="Test",
            arguments={"path": "demo"},
            reason="ask",
            call_id=f"key-{index}",
            presentation_authority=profile_authority("mcp", "default", "Test", "call"),
        )
        for index in range(count)
    ]
    return _build_approval_payload("review", "s", "r", calls, 0, None)


def _set_payload(card, payload, round_id="review"):
    card.set_batch(
        payload["calls"],
        timeout_seconds=0,
        round_id=round_id,
        view=replace(payload["view"], round_id=round_id),
    )


async def _wait_for_actionable_card(card, pilot):
    import asyncio

    async with asyncio.timeout(10):
        while not card._information_ready:
            await pilot.pause()
    await pilot.pause()


def _capture(name, arguments, kind="local"):
    call = MCPPendingCall(
        llm_name=name,
        server_key="local:__local__",
        tool_name=name,
        server_label="Local",
        arguments=arguments,
        reason="ask",
        presentation_authority=profile_authority(kind, "default", "Workspace", "call"),
    )
    return capture_approval_view(
        [call], round_id="r", session_id="s", run_id="run", revision=1
    ).rows[0]


def test_proposal_uses_only_bounded_local_dispatch_inputs():
    args = {"path": "missing", "old_string": "old", "new_string": "new\n[bold]\u202e"}
    row = _capture("fs_edit", args)
    assert "- old\n+ new\n+ [bold]\\u202e" in row.proposal
    assert not _capture("fs_edit", args, "mcp").proposal
    assert "every match" in _capture("fs_edit", dict(args, replace_all=True)).proposal
    patch = _capture("fs_patch", {"diff": "password = example-secret"})
    assert "example-secret" not in str(patch.targets) + patch.proposal
    secret = "sk-" + "a" * 32
    assert (
        "example-secret"
        not in _capture("fs_write", {"content": "password = example-secret"}).proposal
    )
    assert secret not in _capture("fs_write", {"content": secret}).proposal
    assert "Details" in _capture("fs_patch", {"diff": "x" * 9000}).proposal
    assert "dry run" in _capture("fs_write", {"content": "a", "dry_run": True}).proposal


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (100, 30), (120, 40), (160, 50)])
async def test_keys_require_explicit_activation_and_reset_on_replacement(size):
    app = _PaintedCardHarness()
    async with app.run_test(size=size) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload())
        await _wait_for_actionable_card(card, pilot)
        keys = card._review_keys[0]
        keys.focus()
        await pilot.press("a")
        assert app.decided == []
        await pilot.press("enter", "a")
        assert app.decided == [{"key-0": "approve_once"}]
        _set_payload(card, _owner_payload(), round_id="next")
        await _wait_for_actionable_card(card, pilot)
        await pilot.press("a", "a")
        assert len(app.decided) == 1
        card._review_keys[0].focus()
        await pilot.press("enter", "e")
        await pilot.pause()
        assert isinstance(app.focused, Input)
        await pilot.press("a", "d", "i", "m", "e")
        assert app.focused.value == "adime"
        deny = card.query_one(".approval-row-fast-deny")
        assert str(deny.label) == "Deny and send"
        await pilot.press("tab", "enter")
        await pilot.pause()
        assert card._batch_reason_inputs[0].value == ""
        assert str(deny.label) == "Deny"
        assert len(app.decided) == 1


@pytest.mark.asyncio
async def test_review_navigation_does_not_approve_or_change_required_choices():
    app = _PaintedCardHarness()
    async with app.run_test(size=(100, 30)) as pilot:
        card = app.query_one(ChatApprovalCard)
        payload = _owner_payload(count=2)
        view = payload["view"]
        payload["view"] = replace(
            view,
            bulk_once=False,
            rows=(view.rows[0], replace(view.rows[1], requires_review=True)),
        )
        _set_payload(card, payload)
        await _wait_for_actionable_card(card, pilot)
        assert "MCP ×2" in str(card.query_one("#approval-request-summary").content)
        card._review_keys[0].focus()
        await pilot.press("enter", "down")
        assert app.focused is card._review_keys[1]
        await pilot.press("up", "n")
        assert app.focused is card._review_keys[1]
        await pilot.press("m")
        await pilot.pause()
        assert app.focused is card._batch_selects[1]
        assert card._draft.pending_reviews() == [1]
        assert "Allow 1 · Deny 0 · Review 1" in card._draft.summary(compact=True)
        assert card.query_one("#approval-submit").disabled
        assert app.decided == []


@pytest.mark.asyncio
async def test_grants_navigation_keeps_review_pending_and_uses_permissions_mode():
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    class Host(_PaintedCardHarness):
        route = None

        @on(NavigateToScreen)
        def capture_route(self, event):
            self.route = event

    app = Host()
    async with app.run_test(size=(100, 30)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload())
        await _wait_for_actionable_card(card, pilot)
        grants = card.query_one(".approval-review-tools").children[-1]
        grants.focus()
        await pilot.press("enter")
        assert app.route.screen_context == {"mode": "permissions"}
        assert not app.decided


@pytest.mark.asyncio
async def test_review_shortcuts_inspect_deny_and_exit():
    app = _PaintedCardHarness()
    async with app.run_test(size=(100, 30)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload())
        await _wait_for_actionable_card(card, pilot)
        keys = card._review_keys[0]
        keys.focus()
        await pilot.press("enter", "i")
        await pilot.pause()
        assert card.query_one("#approval-details-panel").display
        await pilot.press("escape")
        keys.focus()
        for command in ("escape", "d"):
            # Textual suppresses another Enter during a button's active effect.
            for _ in range(30):
                if not keys.has_class("-active"):
                    break
                await pilot.pause(0.02)
            await pilot.press("enter")
            assert card._active_keys is keys
            await pilot.press(command)
            if command == "escape":
                await pilot.press("a")
                assert not app.decided
        assert app.decided == [{"key-0": "deny"}]
