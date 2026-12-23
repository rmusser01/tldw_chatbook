"""Approval choices never confuse a displayed default with deliberate review."""

from html import unescape
from typing import Any, ClassVar

import pytest
from textual.widgets import Button, Select, Static

from Tests.UI.consolidated_css import APP_STYLESHEETS
from Tests.UI.test_console_mcp_approval import (
    _CardHarnessApp,
    _raw_shell_call,
    _sample_calls,
)
from tldw_chatbook.Chat.approval_presentation import (
    ApprovalAuthority,
    ApprovalBatchView,
    ApprovalRowView,
)
from tldw_chatbook.UI.Console_Modules.approval_controls import ApprovalDraft
from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import (
    _FAST_APPROVE_CLASS,
    ChatApprovalCard,
)

pytestmark = pytest.mark.bootstrap_profile


def view(raw=False):
    owner = ApprovalAuthority(
        "raw_shell" if raw else "mcp",
        "default",
        "Default",
        "Console",
        "console_chat" if raw else "profile",
        "call",
        "Settings",
    )
    row = ApprovalRowView(
        "one",
        2,
        "Tool",
        (),
        owner,
        ("approve_once", "approve_session", "deny"),
        raw,
        "",
        (),
    )
    return ApprovalBatchView("round", "chat", "run", 1, (row,), 2, not raw, True)


def test_programmatic_default_does_not_complete_raw_review():
    draft = ApprovalDraft(view(True))
    assert not draft.can_apply()
    assert draft.stage("one", "deny", deliberate=False)
    assert not draft.can_apply()
    assert draft.submit_map() == {}


def test_reselecting_raw_default_deny_is_deliberate():
    draft = ApprovalDraft(view(True))
    assert draft.stage("one", "deny", deliberate=True)
    assert draft.can_apply()
    assert draft.submit_map() == {"one": "deny"}


def test_draft_rejects_unavailable_scope_without_changing_choice():
    draft = ApprovalDraft(view())
    assert not draft.stage("one", "always_allow", deliberate=True)
    assert draft.submit_map() == {"one": "approve_once"}
    assert "2" in draft.summary()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action,decision", [("approve", "approve_once"), ("deny", "deny")]
)
async def test_single_more_options_is_noncommitting_and_allow_once_is_one_gesture(
    action, decision
):
    app = _CardHarnessApp()
    async with app.run_test(size=(80, 24)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(_sample_calls()[:1], timeout_seconds=0, round_id="single")
        await pilot.pause()
        more = card.query_one(".approval-more-options", Button)
        await pilot.click(more)
        await pilot.pause()
        assert app.decided == []
        await pilot.press("escape")
        await pilot.click(card.query_one(f".approval-row-fast-{action}", Button))
        await pilot.pause()
        assert app.decided == [{"mcp__srv_a__search": decision}]
        assert app.decided_round_ids == ["single"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action,decision", [("approve", "approve_once"), ("deny", "deny")]
)
async def test_bulk_commits_complete_counted_batch_immediately(action, decision):
    app = _CardHarnessApp()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(_sample_calls(), timeout_seconds=0, round_id="bulk")
        await pilot.pause()
        button = card.query_one(f"#approval-{action}-all", Button)
        assert "3" in str(button.label)
        await pilot.click(button)
        await pilot.pause()
        assert app.decided == [
            {"mcp__srv_a__search": decision, "mcp__srv_b__write": decision}
        ]


@pytest.mark.asyncio
async def test_alt_a_enter_cannot_commit():
    app = _CardHarnessApp()
    async with app.run_test(size=(80, 24)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(_sample_calls()[:1], timeout_seconds=0, round_id="neutral")
        await pilot.pause()
        card.focus_first_decision()
        await pilot.press("enter")
        await pilot.pause()
        assert app.focused.id == "approval-request-summary"
        assert app.decided == []


@pytest.mark.asyncio
async def test_stale_more_options_cannot_change_replacement():
    app = _CardHarnessApp()
    async with app.run_test() as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(_sample_calls()[:1], timeout_seconds=0, round_id="old")
        await pilot.pause()
        card.query_one(".approval-more-options", Button).press()
        card.set_batch(_sample_calls()[:1], timeout_seconds=0, round_id="new")
        await pilot.pause()
        assert not card.has_class("approval-options-open")
        assert not card.query_one(".approval-row-decision", Select).display
        assert app.decided == []


@pytest.mark.asyncio
async def test_raw_same_default_deny_selection_completes_mixed_review():
    app = _CardHarnessApp()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(
            [*_sample_calls()[:1], _raw_shell_call("echo approved")],
            timeout_seconds=0,
            round_id="raw",
        )
        await pilot.pause()
        card.query_one("#approval-submit", Button).press()
        await pilot.pause()
        assert app.decided == []
        await pilot.click(card.query_one("#approval-more-options-batch", Button))
        raw = list(card.query(".approval-row-decision"))[1]
        raw.focus()
        await pilot.press("enter", "enter")
        await pilot.pause()
        card.query_one("#approval-submit", Button).press()
        await pilot.pause()
        assert app.decided == [
            {"mcp__srv_a__search": "approve_once", "raw-call-1": "deny"}
        ]


@pytest.mark.asyncio
async def test_more_options_scope_choice_requires_explicit_apply():
    app = _CardHarnessApp()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        call = _sample_calls()[0]
        card.set_batch([call], timeout_seconds=0, round_id="scope")
        await pilot.pause()
        await pilot.click(card.query_one(".approval-more-options", Button))
        select = card.query_one(".approval-row-decision", Select)
        select.focus()
        await pilot.press("enter", "down", "enter")
        await pilot.pause()
        assert select.value == "approve_session"
        assert app.decided == []
        await pilot.click(card.query_one("#approval-submit", Button))
        await pilot.pause()
        assert app.decided == [{"mcp__srv_a__search": "approve_session"}]
        assert app.decided_round_ids == ["scope"]


@pytest.mark.asyncio
async def test_captured_replacement_revision_rejects_queued_decision():
    from dataclasses import replace

    app = _CardHarnessApp()
    async with app.run_test() as pilot:
        card = app.query_one(ChatApprovalCard)
        first = view()
        calls = [
            {
                "llm_name": "one",
                "call_id": "one",
                "tool_name": "read_file",
                "arguments": {"path": "preview"},
            }
        ] * 2
        card.set_batch(
            calls,
            timeout_seconds=0,
            round_id="round",
            view=first,
            presentation_revision=1,
        )
        await pilot.pause()
        card.query_one("#approval-approve-all", Button).press()
        card.set_batch(
            calls,
            timeout_seconds=0,
            round_id="round",
            view=replace(first, revision=2),
            presentation_revision=2,
        )
        for _ in range(10):
            await pilot.pause()
            if card._information_ready:
                break
        assert app.decided == []
        assert card._information_ready
        assert not card.query_one("#approval-submit", Button).disabled


@pytest.mark.asyncio
async def test_bulk_once_cannot_fall_back_to_temporary_scope():
    app = _CardHarnessApp()
    async with app.run_test() as pilot:
        card = app.query_one(ChatApprovalCard)
        calls = _sample_calls()
        calls[0]["options"] = ["approve_session", "deny"]
        card.set_batch(calls, timeout_seconds=0, round_id="narrowed")
        # Decisions stay disabled until the round's facts lay out
        # (a41da77591); read the button once they are actionable, bounded.
        from Tests.UI.test_approval_action_ownership import _wait_for_actionable_card

        await _wait_for_actionable_card(card, pilot)
        button = card.query_one("#approval-approve-all", Button)
        assert not button.disabled and str(button.label) == "Review individually"
        button.press()
        await pilot.pause()
        assert app.decided == []


class _PaintedCardHarness(_CardHarnessApp):
    """Load shipping source sheets for painted presentation assertions."""

    CSS_PATH: ClassVar = list(APP_STYLESHEETS)


def _owner_payload(*, count=1, warning=False, args=None, stamp_domain="call"):
    from dataclasses import replace

    from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
    from tldw_chatbook.Chat.approval_presentation import profile_authority
    from tldw_chatbook.Chat.console_chat_controller import _build_approval_payload

    pending = [
        MCPPendingCall(
            llm_name=f"tool-{index}",
            server_key="external:review",
            tool_name="read_file",
            server_label="External",
            arguments=args or {"path": f"target-{index}.md"},
            reason="ask",
            options=(
                "approve_once",
                "approve_session",
                "allow_matching",
                "always_allow",
                "deny",
            ),
            call_id=f"key-{index}",
            path_precheck_failed=warning,
            presentation_authority=profile_authority(
                "mcp", "Writer", "Captured location", stamp_domain
            ),
        )
        for index in range(min(count, 2))
    ]
    payload = _build_approval_payload("review-round", "chat", "run", pending, 0, None)
    if count > 2:
        payload["view"] = replace(
            payload["view"],
            call_count=count,
            rows=tuple(
                replace(row, call_count=count // 2) for row in payload["view"].rows
            ),
        )
    return payload


def _set_payload(card, payload, *, round_id="review-round"):
    from dataclasses import replace

    card.set_batch(
        payload["calls"],
        timeout_seconds=0,
        round_id=round_id,
        view=replace(payload["view"], round_id=round_id),
        presentation_revision=payload["presentation_revision"],
    )


def _assert_painted(app, widget):
    assert app.screen.region.contains_region(widget.region), (
        widget.region,
        widget.parent.region,
        widget.parent.styles.layout,
        app.query_one(ChatApprovalCard).classes,
    )
    hit, _ = app.screen.get_widget_at(*widget.region.center)
    assert hit is widget


@pytest.mark.asyncio
async def test_captured_warning_survives_reused_row_and_is_painted():
    from textual.widgets import Static

    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        payload = _owner_payload(warning=True)
        _set_payload(card, payload)
        await pilot.pause()
        for round_id in ("review-round", "replacement"):
            if round_id == "replacement":
                _set_payload(card, payload, round_id=round_id)
                await pilot.pause()
            header = card.query_one(".approval-row-header", Static)
            assert "will fail even if approved" in str(header.content).lower()
            _assert_painted(app, header)


@pytest.mark.asyncio
async def test_captured_header_redacts_secrets_and_preserves_long_targets():
    from textual.widgets import Static

    secret = "sk-test-" + "A" * 32
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(
            card, _owner_payload(args={"api_key": "private-key-value", "note": secret})
        )
        await pilot.pause()
        text = str(card.query_one(".approval-row-header", Static).content)
        assert "private-key-value" not in text and secret not in text
        prefix = "/" + "directory/" * 40
        payload = _owner_payload(count=2)
        from dataclasses import replace

        payload["view"] = replace(
            payload["view"],
            rows=tuple(
                replace(row, targets=(prefix + suffix,))
                for row, suffix in zip(payload["view"].rows, ("one.md", "two.md"))
            ),
        )
        _set_payload(card, payload, round_id="long-targets")
        await pilot.pause()
        headers = list(card.query(".approval-row-header"))
        assert prefix + "one.md" in str(headers[0].content)
        assert prefix + "two.md" in str(headers[1].content)


@pytest.mark.asyncio
async def test_single_commit_names_selected_scope_and_escape_returns_to_opener():
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload())
        await pilot.pause()
        more = card.query_one(".approval-more-options", Button)
        await pilot.click(more)
        select = card.query_one(Select)
        select.value = "approve_session"
        await pilot.pause()
        submit = card.query_one("#approval-submit", Button)
        assert str(submit.label) == "Allow until Chatbook exits"
        _assert_painted(app, submit)
        await pilot.press("escape")
        assert app.focused is more
        assert app.decided == []
        await pilot.click(more)
        select.value = "always_allow"
        await pilot.pause()
        assert "Remember this tool" in str(submit.label)
        await pilot.click(submit)
        await pilot.pause()
        assert app.decided == [{"key-0": "always_allow"}]
        assert app.decided_round_ids == ["review-round"]


@pytest.mark.asyncio
async def test_mixed_commit_paints_complete_count_and_scope_summary():
    from textual.widgets import Static

    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload(count=2))
        await pilot.pause()
        await pilot.click(card.query_one("#approval-more-options-batch", Button))
        await pilot.pause()
        selects = list(card.query(Select))
        selects[0].value = "approve_session"
        selects[1].value = "deny"
        await pilot.pause()
        summary = card.query_one("#approval-count-scope-summary", Static)
        assert summary.display
        text = str(summary.content)
        assert (
            "Allow 1" in text
            and "Deny 1" in text
            and "Until Chatbook exits" in text
            and "Writer" in text
        )
        _assert_painted(app, summary)
        await pilot.click(card.query_one("#approval-submit", Button))
        await pilot.pause()
        assert app.decided == [{"key-0": "approve_session", "key-1": "deny"}]
        assert app.decided_round_ids == ["review-round"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action,decision", [("approve", "approve_once"), ("deny", "deny")]
)
async def test_narrow_counted_bulk_actions_remain_distinct_and_exact(action, decision):
    from textual.widgets import Static

    count = 12345678901234567890
    app = _PaintedCardHarness()
    async with app.run_test(size=(40, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload(count=count))
        await pilot.pause()
        allow = card.query_one("#approval-approve-all", Button)
        deny = card.query_one("#approval-deny-all", Button)
        assert "Allow" in str(allow.label) and "once" in str(allow.label)
        assert "Deny" in str(deny.label) and str(allow.label) != str(deny.label)
        summary = card.query_one("#approval-count-scope-summary", Static)
        assert str(count) in str(summary.content)
        for widget in (allow, deny, summary):
            _assert_painted(app, widget)
        await pilot.click(allow if action == "approve" else deny)
        await pilot.pause()
        assert app.decided == [{"key-0": decision, "key-1": decision}]
        assert app.decided_round_ids == ["review-round"]


def test_draft_summary_binds_each_tool_to_its_selected_scope():
    from dataclasses import replace

    first = replace(
        view().rows[0], verdict_key="search", call_count=1, action_label="Search"
    )
    second = replace(first, verdict_key="write", action_label="Write")
    draft = ApprovalDraft(replace(view(), rows=(first, second)))
    draft.stage("search", "approve_session", deliberate=True)
    draft.stage("write", "approve_once", deliberate=True)
    text = draft.summary()
    assert "Search: Until Chatbook exits" in text
    assert "Write: Allow this call once" in text
    assert "Allow 2" in text and "Deny 0" in text


@pytest.mark.asyncio
async def test_many_tool_scope_summary_keeps_commit_painted_at_compact_size():
    """Full per-tool scope prose must not push Apply outside the viewport."""
    from textual.widgets import Static

    from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
    from tldw_chatbook.Chat.approval_presentation import profile_authority
    from tldw_chatbook.Chat.console_chat_controller import _build_approval_payload

    pending = [
        MCPPendingCall(
            llm_name=f"tool-{index}",
            server_key="external:review",
            tool_name=f"tool-{index}",
            server_label="External",
            arguments={"path": f"target-{index}.md"},
            reason="ask",
            options=("approve_once", "approve_session", "deny"),
            call_id=f"key-{index}",
            presentation_authority=profile_authority(
                "mcp", "Writer", "Captured location", "call"
            ),
        )
        for index in range(10)
    ]
    payload = _build_approval_payload("review-round", "chat", "run", pending, 0, None)
    app = _PaintedCardHarness()
    async with app.run_test(size=(80, 24)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, payload)
        await pilot.pause()
        await pilot.click(card.query_one("#approval-more-options-batch", Button))
        await pilot.pause()
        for select in card.query(Select):
            select.value = "approve_session"
        await pilot.pause()
        summary = card.query_one("#approval-count-scope-summary", Static)
        assert "Allow 10" in str(summary.content)
        assert "Deny 0" in str(summary.content)
        assert "Until Chatbook exits" in str(summary.content)
        submit = card.query_one("#approval-submit", Button)
        _assert_painted(app, submit)
        headers = list(card.query(".approval-row-header"))
        assert len(headers) == 10
        for index, header in enumerate(headers):
            assert f"tool-{index}" in str(header.content)
            assert "Writer" in str(header.content)
        scopes = list(card.query(".approval-row-scope"))
        assert len(scopes) == 10
        assert all("Until Chatbook exits" in str(scope.content) for scope in scopes)
        await pilot.click(submit)
        await pilot.pause()
        assert app.decided == [
            {f"key-{index}": "approve_session" for index in range(10)}
        ]
        assert app.decided_round_ids == ["review-round"]


@pytest.mark.asyncio
async def test_batch_broader_scopes_require_disclosure_and_survive_escape():
    from textual.widgets import Static

    app = _PaintedCardHarness()
    async with app.run_test(size=(80, 24)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload(count=2))
        await pilot.pause()
        assert all(not select.display for select in card.query(Select))
        more = card.query_one("#approval-more-options-batch", Button)
        _assert_painted(app, more)
        await pilot.click(more)
        select = next(iter(card.query(Select)))
        select.focus()
        await pilot.press("enter", "down", "enter")
        assert select.value == "approve_session" and not app.decided
        await pilot.press("escape")
        assert app.focused is more and not select.display
        assert select.value == "approve_session" and not app.decided
        summary = card.query_one("#approval-count-scope-summary", Static)
        assert "Until Chatbook exits" in str(summary.content)
        await pilot.click(more)
        submit = card.query_one("#approval-submit", Button)
        _assert_painted(app, submit)
        await pilot.click(submit)
        await pilot.pause()
        assert app.decided == [{"key-0": "approve_session", "key-1": "approve_once"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("deny_all", [False, True], ids=["reselect-deny", "deny-all"])
@pytest.mark.parametrize("captured_view", [True, False], ids=["captured", "legacy"])
async def test_ineligible_bulk_routes_to_individual_review_without_accepting_raw_default(
    tmp_path, deny_all, captured_view
):
    from textual.widgets import Static

    from Tests.Chat.test_console_raw_shell_approval import _provider
    from Tests.UI.test_approval_action_ownership import _wait_for_actionable_card
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
    from tldw_chatbook.Chat.console_chat_controller import _build_approval_payload

    raw_call = _provider(tmp_path).pending_gate_for(
        ToolCall("shell_exec", {"command": "echo sample"}, "raw-call-1")
    )
    assert raw_call is not None
    payload = _build_approval_payload(
        "mixed", "chat", "run", [MCPPendingCall(**_sample_calls()[0]), raw_call], 0, None
    )
    app = _PaintedCardHarness()
    async with app.run_test(size=(80, 24)) as pilot:
        card = app.query_one(ChatApprovalCard)
        if captured_view:
            _set_payload(card, payload, round_id="mixed")
        else:
            card.set_batch(payload["calls"], timeout_seconds=0, round_id="mixed")
        await _wait_for_actionable_card(card, pilot)
        review = card.query_one("#approval-approve-all", Button)
        assert str(review.label) == "Review individually" and not review.disabled
        _assert_painted(app, review)
        await pilot.click(review)
        await pilot.pause()
        assert app.focused in list(card.query(Select))
        assert all(select.display for select in card.query(Select))
        raw = list(card.query(Select))[1]
        assert raw.value == "deny"
        if captured_view:
            assert not card._draft.can_apply()
        submit = card.query_one("#approval-submit", Button)
        _assert_painted(app, submit)
        assert submit.disabled, "Apply is available before deliberate raw-shell review"
        hint = card.query_one("#approval-choices-hint", Static)
        _assert_painted(app, hint)
        assert "Review required" in str(hint.content)
        assert "each shell choice, even to keep Deny" in str(hint.content)

        if deny_all:
            deny = card.query_one("#approval-deny-all", Button)
            assert not deny.disabled
            _assert_painted(app, deny)
            await pilot.click(deny)
        else:
            await pilot.click(submit)
            assert not app.decided
            raw.focus()
            await pilot.press("enter", "enter")
            await pilot.pause()
            assert raw.value == "deny" and not submit.disabled
            assert "Review required" not in str(hint.content)
            await pilot.click(submit)
        await pilot.pause()
        assert app.decided == [
            {
                "mcp__srv_a__search": "deny" if deny_all else "approve_once",
                "raw-call-1": "deny",
            }
        ]
        assert app.decided_round_ids == ["mixed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["more", "review"])
async def test_batch_disclosure_gesture_cannot_open_a_replacement_snapshot(action):
    from dataclasses import replace

    app = _PaintedCardHarness()
    async with app.run_test(size=(80, 24)) as pilot:
        card = app.query_one(ChatApprovalCard)
        payload = _owner_payload(count=2)
        if action == "review":
            payload["view"] = replace(payload["view"], bulk_once=False)
        _set_payload(card, payload)
        await pilot.pause()
        selector = (
            "#approval-more-options-batch"
            if action == "more"
            else "#approval-approve-all"
        )
        old = card.query_one(selector, Button)
        old.press()
        payload["view"] = replace(payload["view"], revision=2)
        payload["presentation_revision"] = 2
        _set_payload(card, payload)
        await pilot.pause()
        assert not card._options_open
        assert all(not select.display for select in card.query(Select))
        assert not app.decided


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_repeated_tool_withheld_scope_is_explained_only_after_disclosure(size):
    """Removing a legal choice must not silently hide its captured limitation."""
    from textual.widgets import Static

    payload = _owner_payload(count=2, stamp_domain="tool_name")
    assert all(row.withheld_scope_copy for row in payload["view"].rows)
    assert all(
        "allow_matching" not in row.legal_decisions for row in payload["view"].rows
    )
    app = _PaintedCardHarness()
    async with app.run_test(size=size) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, payload)
        await pilot.pause()
        notes = list(card.query(".approval-row-withheld-scope"))
        assert len(notes) == 2
        assert all(not note.display for note in notes)
        assert not app.decided

        await pilot.click(card.query_one("#approval-more-options-batch", Button))
        await pilot.pause()
        for row, captured in zip(card.query(".approval-row"), payload["view"].rows):
            note = row.query_one(".approval-row-withheld-scope", Static)
            assert note.display
            assert str(note.content) == captured.withheld_scope_copy
            assert note.region.width > 0 and note.region.height > 0
            assert row.region.contains_region(note.region)
            note.scroll_visible(animate=False)
            await pilot.pause()
            _assert_painted(app, note)
            assert card.query_one(
                "#approval-batch-rows"
            ).content_region.contains_region(note.region)
            for action_id in (
                "#approval-more-options-batch",
                "#approval-submit",
                "#approval-deny-all",
            ):
                action = card.query_one(action_id, Button)
                _assert_painted(app, action)
                assert action.region.width >= len(action.label.plain)
            assert "Remember these inputs is unavailable" in unescape(
                app.export_screenshot()
            ).replace("\xa0", " ")
        assert all(select.value == "approve_once" for select in card.query(Select))
        assert not app.decided

        # Ordinary re-sync preserves the disclosed limitation and staged scopes.
        _set_payload(card, payload)
        await pilot.pause()
        assert card.has_class("approval-options-open")
        assert all(note.display for note in notes)
        await pilot.press("escape")
        assert all(not note.display for note in notes)
        assert not app.decided


@pytest.mark.asyncio
async def test_withheld_scope_copy_refreshes_in_reused_row_and_clears_when_unaffected():
    """A reused row must neither lose captured copy nor keep a prior limitation."""
    from dataclasses import replace

    from textual.widgets import Static

    original = _owner_payload()
    limited = dict(original)
    limited["view"] = replace(
        original["view"],
        rows=(
            replace(
                original["view"].rows[0],
                legal_decisions=("approve_once", "approve_session", "deny"),
                withheld_scope_copy="Captured limitation [literal]. Allow once remains available.",
            ),
        ),
    )
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, original)
        await pilot.pause()
        row = card.query_one(".approval-row")
        note = row.query_one(".approval-row-withheld-scope", Static)
        assert not note.display and not str(note.content)

        for round_id, payload in (
            ("limited", limited),
            ("limited-again", limited),
            ("restored", original),
        ):
            _set_payload(card, payload, round_id=round_id)
            await pilot.pause()
            assert card.query_one(".approval-row") is row
            assert row.query_one(".approval-row-withheld-scope", Static) is note
            assert not note.display
            await pilot.click(card.query_one(".approval-more-options", Button))
            await pilot.pause()
            expected = payload["view"].rows[0].withheld_scope_copy
            assert note.display == bool(expected)
            assert str(note.content) == expected
            if expected:
                _assert_painted(app, note)
                assert "[literal]" in app.export_screenshot()
            assert not app.decided
            await pilot.press("escape")
            assert not note.display


@pytest.mark.asyncio
async def test_card_shows_the_workspace_name_and_keeps_the_profile_id_on_hover():
    """TASK-47886: 'Profile: ws-workspace-local-1 · folder-…' named ids."""
    from dataclasses import replace
    from types import SimpleNamespace

    from tldw_chatbook.Chat.approval_presentation import profile_authority

    from tldw_chatbook.Chat.approval_presentation import name_workspace_profiles

    app = _CardHarnessApp()
    lookups: list[str] = []
    # The run's worker names the profile (TASK-47886 review); the card never
    # opens the workspace registry on the UI thread.
    app.workspace_registry_service = SimpleNamespace(get_workspace=lookups.append)
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        base = view()
        owner = profile_authority("local", "ws-workspace-local-1", "pacman", "call")
        captured = name_workspace_profiles(
            replace(base, rows=(replace(base.rows[0], authority=owner),)),
            {"workspace-local-1": "Pac-Man"}.get,
        )
        card.set_batch(
            [{"llm_name": "one", "call_id": "one", "tool_name": "fs_read"}] * 2,
            timeout_seconds=0,
            round_id="round",
            view=captured,
        )
        await pilot.pause()
        header = card.query_one(".approval-row-header")
        assert "Profile: Pac-Man workspace · pacman" in str(header.render())
        assert "ws-" not in str(header.render())
        assert header.tooltip == "Profile id: ws-workspace-local-1"
        assert lookups == []


def _shown_decision_labels(card) -> list[str]:
    """Labels of painted buttons, with Apply's prefix folded into its decision."""
    labels = []
    for button in card.query(Button):
        if button.region.area and str(button.label) != "More options":
            labels.append(str(button.label).removeprefix("Apply "))
    return labels


@pytest.mark.asyncio
async def test_more_options_shows_each_decision_once():
    """TASK-47888: More options showed both 'Allow once' and 'Apply Allow once'."""
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(_sample_calls()[:1], timeout_seconds=0, round_id="once")
        await pilot.pause()
        closed = _shown_decision_labels(card)
        assert closed.count("Allow once") == 1 and closed.count("Deny") == 1
        await pilot.click(card.query_one(".approval-more-options", Button))
        await pilot.pause()
        opened = _shown_decision_labels(card)
        assert len(opened) == len(set(opened)), opened
        assert opened == ["Allow once"], opened
        select = card.query_one(".approval-row-decision", Select)
        select.value = "deny"
        await pilot.pause()
        # TASK-45500.1 on dev names a single call's submit by its decision ("Deny call").
        assert _shown_decision_labels(card) == ["Deny call"]
        await pilot.press("escape")
        await pilot.pause()
        assert _shown_decision_labels(card) == closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "disposition,facts",
    [
        ("create", "Creates a new file · 3 lines · 22 bytes"),
        ("overwrite", "Overwrites the existing file · 3 lines · 22 bytes"),
    ],
    ids=["create", "overwrite"],
)
async def test_write_card_shows_size_disposition_and_content(disposition, facts):
    """TASK-47887: a Write file card showed only the path; its Details was a
    3-line pager of raw JSON."""
    from tldw_chatbook.Chat.approval_presentation import profile_authority
    from tldw_chatbook.Chat.console_chat_controller import _build_approval_payload
    from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
    from textual.widgets import Static, TextArea

    content = "line one\nline two\nend\n"
    pending = MCPPendingCall(
        llm_name="fs_write",
        server_key="local:__local__",
        tool_name="fs_write",
        server_label="Local tools",
        arguments={"path": "game.js", "content": content},
        reason="ask",
        options=("approve_once", "deny"),
        call_id="write-1",
        presentation_authority=profile_authority("local", "default", "pac", "call"),
        write_disposition=disposition,
    )
    payload = _build_approval_payload("w", "chat", "run", [pending], 0, None)
    view, (call,) = payload["view"], payload["calls"]
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch([call], timeout_seconds=0, round_id="w", view=view)
        await pilot.pause()
        header = card.query_one(".approval-row-header", Static)
        assert "Write file · game.js" in str(header.render())
        assert str(card.query_one(".approval-row-write-facts", Static).render()) == facts
        preview = card.query_one(".approval-row-write-preview", TextArea)
        assert preview.text == content and preview.read_only
        assert preview.region.height >= 3
        # The raw arguments stay one press away.
        assert list(card.query(".approval-details-open"))


def _write_round(content: str, round_id: str = "w") -> tuple[Any, dict]:
    """One local fs_write round, captured as the run's worker captures it."""
    from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
    from tldw_chatbook.Chat.approval_presentation import profile_authority
    from tldw_chatbook.Chat.console_chat_controller import _build_approval_payload

    pending = MCPPendingCall(
        llm_name="fs_write",
        server_key="local:__local__",
        tool_name="fs_write",
        server_label="Local tools",
        arguments={"path": "game.js", "content": content},
        reason="ask",
        options=("approve_once", "deny"),
        call_id="write-1",
        presentation_authority=profile_authority("local", "default", "pac", "call"),
        write_disposition="create",
    )
    payload = _build_approval_payload(round_id, "chat", "run", [pending], 0, None)
    return payload["view"], payload["calls"][0]


@pytest.mark.asyncio
async def test_write_card_with_a_lone_surrogate_still_offers_its_decision():
    """TASK-47887 review: a lone surrogate in the content raised inside
    set_batch; the card kept its title, showed no rows and timed out."""
    from textual.widgets import TextArea

    view, call = _write_round("ok\ud800end")
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch([call], timeout_seconds=0, round_id="w", view=view)
        await pilot.pause()
        assert card.query_one(".approval-row-write-preview", TextArea).text == (
            "ok\\ud800end"
        )
        assert list(card.query(f".{_FAST_APPROVE_CLASS}"))


@pytest.mark.asyncio
async def test_a_row_that_fails_to_build_denies_the_round_with_a_reason(monkeypatch):
    """TASK-47887 reviews: a row that fails to build must not escape the
    production caller (it swallows only QueryError), and must not leave a
    card with stale rows and dead buttons until the auto-deny. The round is
    denied at once, with a reason the model reads; only the error type is
    logged."""
    from loguru import logger
    from textual import on

    from tldw_chatbook.UI.Screens.chat_screen_state import TaskResumeState
    from tldw_chatbook.Widgets.Chat_Widgets import chat_approval_card as module
    from tldw_chatbook.Widgets.Chat_Widgets.chat_task_cards import ChatTaskCards

    decided: list[Any] = []

    class TaskApp(_PaintedCardHarness):
        def compose(self):
            yield ChatTaskCards()

        @on(ChatApprovalCard.ApprovalDecided)
        def _record(self, event: ChatApprovalCard.ApprovalDecided) -> None:
            decided.append(event)

    view, call = _write_round("x\n")
    state = TaskResumeState(
        pending_approval={
            "calls": [call], "timeout_seconds": 0, "round_id": "w", "view": view
        }
    )

    def broken(*_args, **_kwargs):
        raise RuntimeError("private row text")

    monkeypatch.setattr(module, "_write_preview_children", broken)
    logged: list[str] = []
    app = TaskApp()
    async with app.run_test(size=(120, 40)) as pilot:
        sink = logger.add(lambda line: logged.append(str(line)), level="WARNING")
        try:
            cards = app.query_one(ChatTaskCards)
            assert cards.sync_state(state) is True  # nothing escapes the caller
            await pilot.pause()
        finally:
            logger.remove(sink)
        assert any("RuntimeError" in line for line in logged)
        assert not any("private row text" in line for line in logged)
        (event,) = decided
        key = view.rows[0].verdict_key
        assert event.round_id == "w" and dict(event.decisions) == {key: "deny"}
        assert "could not show" in event.decisions.denial_reasons[key]
        card = cards.query_one(ChatApprovalCard)
        title = str(card.query_one("#approval-title", Static).content)
        assert title == "Couldn't show this request, so it was denied. Ask again."
        assert card.query_one("#approval-deny-all", Button).disabled


_REVEAL_SECRET = "sk-ant-api03-" + "B" * 32


@pytest.mark.asyncio
async def test_show_hidden_reveals_every_hidden_span_and_logs_nothing():
    """TASK-47887 security re-review: the approver's sight of what a write
    does outranks hiding a secret, so one key or button swaps the preview
    and Details to the raw content, and back. Nothing of it is logged."""
    from loguru import logger
    from textual.widgets import TextArea

    content = f"DB_PASSWORD='S3cr3tMore'\nkey = '{_REVEAL_SECRET}'\nok\n"
    view, call = _write_round(content)
    logged: list[str] = []
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        sink = logger.add(lambda line: logged.append(str(line)), level="TRACE")
        try:
            card = app.query_one(ChatApprovalCard)
            card.set_batch([call], timeout_seconds=0, round_id="w", view=view)
            await pilot.pause()
            preview = card.query_one(".approval-row-write-preview", TextArea)
            facts = str(card.query_one(".approval-row-write-facts", Static).render())
            assert facts.endswith(" · 2 hidden · Show hidden below")
            assert preview.text == "DB_PASSWORD='***'\nkey = '***'\nok\n"
            button = card.query_one(".approval-reveal-hidden", Button)
            assert str(button.label) == "Show hidden"

            # ADR-299 rule 2: ctrl+r is history search, never an app action.
            card.query(".approval-details-open").first().focus()
            await pilot.press("ctrl+r")
            assert "S3cr3t" not in preview.text
            button.focus()
            await pilot.press("enter")
            assert preview.text == content and str(button.label) == "Hide again"
            card.query(".approval-details-open").first().press()
            await app.workers.wait_for_complete()
            await pilot.pause()
            page = card.query_one("#approval-details-page", TextArea)
            assert "S3cr3tMore" in page.text and _REVEAL_SECRET in page.text

            button.press()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert preview.text == "DB_PASSWORD='***'\nkey = '***'\nok\n"
            assert "S3cr3t" not in page.text and _REVEAL_SECRET not in page.text
            assert str(button.label) == "Show hidden"
        finally:
            logger.remove(sink)
    assert [line for line in logged if "S3cr3t" in line or _REVEAL_SECRET in line] == []


@pytest.mark.asyncio
async def test_hidden_content_hides_again_when_the_round_changes():
    """TASK-47887 security re-review: the raw view is local to one round."""
    from textual.widgets import TextArea

    content = "DB_PASSWORD='S3cr3tMore'\n"
    view, call = _write_round(content)
    next_view, next_call = _write_round(content, round_id="w2")
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch([call], timeout_seconds=0, round_id="w", view=view)
        await pilot.pause()
        card.query_one(".approval-reveal-hidden", Button).press()
        await pilot.pause()
        assert card.query_one(".approval-row-write-preview", TextArea).text == content
        card.set_batch([next_call], timeout_seconds=0, round_id="w2", view=next_view)
        await pilot.pause()
        preview = card.query_one(".approval-row-write-preview", TextArea)
        assert preview.text == "DB_PASSWORD='***'\n"
        assert str(card.query_one(".approval-reveal-hidden", Button).label) == "Show hidden"


@pytest.mark.asyncio
async def test_an_unshowable_round_that_posts_no_deny_does_not_claim_one(monkeypatch):
    """TASK-47887 security re-review (Minor): the title said the round was
    denied when no deny had been sent (no round id to send it for)."""
    from textual import on

    from tldw_chatbook.Widgets.Chat_Widgets import chat_approval_card as module

    decided: list[Any] = []

    class App(_PaintedCardHarness):
        @on(ChatApprovalCard.ApprovalDecided)
        def _record(self, event: ChatApprovalCard.ApprovalDecided) -> None:
            decided.append(event)

    def broken(*_args, **_kwargs):
        raise RuntimeError("private row text")

    monkeypatch.setattr(module, "_write_preview_children", broken)
    view, call = _write_round("x\n")
    app = App()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch([call], timeout_seconds=0, round_id=None, view=view)
        await pilot.pause()
        title = str(card.query_one("#approval-title", Static).content)
        # Round 6: its controls are disabled, so the title cannot ask for a deny.
        assert title == "Couldn't show this request, and this card can't answer it."
        assert card.query_one("#approval-deny-all", Button).disabled
        assert decided == []


@pytest.mark.asyncio
async def test_hide_again_works_after_the_round_is_answered():
    """TASK-47887 security re-review (round 6): after a decision, the card
    refused every press, so revealed content could not be hidden again."""
    from textual.widgets import TextArea

    view, call = _write_round("DB_PASSWORD='S3cr3tMore'\n")
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch([call], timeout_seconds=0, round_id="w", view=view)
        await pilot.pause()
        button = card.query_one(".approval-reveal-hidden", Button)
        button.press()
        await pilot.pause()
        card.query_one(f".{_FAST_APPROVE_CLASS}", Button).press()
        await pilot.pause()
        assert card.query_one("#approval-deny-all", Button).disabled  # answered
        button.press()
        await pilot.pause()
        preview = card.query_one(".approval-row-write-preview", TextArea)
        assert preview.text == "DB_PASSWORD='***'\n"
        button.press()  # showing again is a review gesture: not after answering
        await pilot.pause()
        assert preview.text == "DB_PASSWORD='***'\n"


@pytest.mark.asyncio
async def test_an_unshowable_round_clears_the_rows_it_replaces(monkeypatch):
    """TASK-47887 security re-review (round 6): when the next round could not
    be shown, the previous round's rows stayed, revealed content included."""
    from textual.widgets import TextArea

    from tldw_chatbook.Widgets.Chat_Widgets import chat_approval_card as module

    view, call = _write_round("DB_PASSWORD='S3cr3tMore'\n")
    next_view, next_call = _write_round("x\n", round_id="w2")
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch([call], timeout_seconds=0, round_id="w", view=view)
        await pilot.pause()
        card.query_one(".approval-reveal-hidden", Button).press()
        await pilot.pause()

        def broken(*_args, **_kwargs):
            raise RuntimeError("private row text")

        monkeypatch.setattr(module, "_write_preview_children", broken)
        card.set_batch([next_call], timeout_seconds=0, round_id="w2", view=next_view)
        await pilot.pause()
        assert list(card.query(".approval-row")) == []
        assert not [area for area in card.query(TextArea) if "S3cr3t" in area.text]


def _write_and_http_payload() -> dict:
    """A write row and an http_call row whose arguments hold secrets."""
    from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
    from tldw_chatbook.Chat.approval_presentation import profile_authority
    from tldw_chatbook.Chat.console_chat_controller import _build_approval_payload

    write = MCPPendingCall(
        llm_name="fs_write",
        server_key="local:__local__",
        tool_name="fs_write",
        server_label="Local tools",
        arguments={"path": "a.env", "content": "DB_PASSWORD='S3cr3tMore'\n"},
        reason="ask",
        options=("approve_once", "deny"),
        call_id="write-1",
        presentation_authority=profile_authority("local", "default", "pac", "call"),
        write_disposition="create",
    )
    other = MCPPendingCall(
        llm_name="http_call",
        server_key="external:review",
        tool_name="http_call",
        server_label="External",
        arguments={
            "headers": {"Authorization": "Bearer sk-live-abcdefghijklmnop1234"},
            "api_key": "keyed-secret-value",
            "argv": ["tool", "--token", "argv-secret-value"],
        },
        reason="ask",
        options=("approve_once", "deny"),
        call_id="other-1",
        presentation_authority=profile_authority("mcp", "Writer", "Captured location", "call"),
    )
    return _build_approval_payload("w", "chat", "run", [write, other], 0, None)


@pytest.mark.asyncio
async def test_show_hidden_leaves_other_rows_details_redacted():
    """TASK-47887 security re-review (round 6): Show hidden on a write made
    another row's Details show its bearer token, api_key and argv values."""
    from textual.widgets import TextArea

    payload = _write_and_http_payload()
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(payload["calls"], timeout_seconds=0, round_id="w", view=payload["view"])
        await pilot.pause()
        card.query_one(".approval-reveal-hidden", Button).press()
        await pilot.pause()
        openers = list(card.query(".approval-details-open"))
        assert len(openers) == 2
        openers[1].press()
        await app.workers.wait_for_complete()
        await pilot.pause()
        page = card.query_one("#approval-details-page", TextArea).text
        assert "http_call" in page or "headers" in page
        leaks = ["sk-live", "keyed-secret-value", "argv-secret-value"]
        assert [leak for leak in leaks if leak in page] == []


@pytest.mark.asyncio
async def test_show_hidden_values_reveals_one_rows_arguments_until_details_close():
    """TASK-47887 round 10: every hidden value can be revealed. Details has a
    focusable "Show hidden values" button for its own row; it says how many
    values are hidden, resets when Details closes or another row opens, and
    leaves the card's write reveal alone."""
    from textual.widgets import TextArea

    payload = _write_and_http_payload()
    leaks = ["sk-live-abcdefghijklmnop1234", "keyed-secret-value", "argv-secret-value"]
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(payload["calls"], timeout_seconds=0, round_id="w", view=payload["view"])
        await pilot.pause()
        preview = card.query_one(".approval-row-write-preview", TextArea)
        write_reveal = card.query_one(".approval-reveal-hidden", Button)
        page = card.query_one("#approval-details-page", TextArea)
        status = card.query_one("#approval-details-status", Static)
        values = card.query_one("#approval-details-values", Button)
        write_row, other_row = card.query(".approval-details-open")

        async def settle() -> None:
            await app.workers.wait_for_complete()
            await pilot.pause()

        other_row.press()
        await settle()
        assert [leak for leak in leaks if leak in page.text] == []
        assert str(status.render()).endswith(" · 3 values hidden")
        assert str(values.label) == "Show hidden values" and values.focusable
        values.focus()
        await pilot.press("enter")
        await settle()
        assert [leak for leak in leaks if leak not in page.text] == []
        # Disabled while it loads, it hands focus to the page and gets it
        # back once the page paints (rounds 11 and 12).
        assert str(values.label) == "Hide values again" and app.focused is values
        assert str(status.render()).endswith(" · Hidden values shown")

        # Another row: the reveal resets, and its values stay hidden until
        # asked; asking there leaves the write preview and its button alone.
        write_row.press()
        await settle()
        assert "S3cr3t" not in page.text and str(values.label) == "Show hidden values"
        assert str(status.render()).endswith(" · 1 value hidden")
        values.press()
        await settle()
        assert "S3cr3tMore" in page.text
        assert "S3cr3t" not in preview.text and str(write_reveal.label) == "Show hidden"

        # Back on the first row it is hidden again; Close resets it too.
        other_row.press()
        await settle()
        assert [leak for leak in leaks if leak in page.text] == []
        values.press()
        await settle()
        assert [leak for leak in leaks if leak not in page.text] == []
        card.query_one("#approval-details-close", Button).press()
        await settle()
        other_row.press()
        await settle()
        assert [leak for leak in leaks if leak in page.text] == []
        assert str(values.label) == "Show hidden values"


@pytest.mark.asyncio
async def test_show_hidden_values_waits_for_the_next_rows_page():
    """TASK-47887 round 11: opening another row reset the reveal, but until
    its first page painted the button still said "Hide values again", and a
    click then revealed the new row. Disabling it while it had focus left
    nothing focused."""
    from textual.widgets import TextArea

    payload = _write_and_http_payload()
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(payload["calls"], timeout_seconds=0, round_id="w", view=payload["view"])
        await pilot.pause()
        page = card.query_one("#approval-details-page", TextArea)
        values = card.query_one("#approval-details-values", Button)
        write_row, other_row = card.query(".approval-details-open")

        async def settle() -> None:
            await app.workers.wait_for_complete()
            await pilot.pause()

        other_row.press()
        await settle()
        values.focus()
        await pilot.press("enter")
        assert app.focused in (page, values)  # never nothing, loading or painted
        await settle()
        assert str(values.label) == "Hide values again" and app.focused is values  # round 12

        held: list = []
        spawn = card._details._spawn_worker
        card._details._spawn_worker = held.append  # keep the next row loading
        write_row.press()
        await pilot.pause()
        assert str(values.label) == "Show hidden values" and values.disabled
        values.press()
        await pilot.pause()
        assert card._details.reveal_values is False
        write_row.focus()  # moved on while it loaded: the paint leaves it there
        await pilot.pause()
        card._details._spawn_worker = spawn
        for work in held:
            spawn(work)
        await settle()
        assert "S3cr3t" not in page.text and not values.disabled
        assert str(values.label) == "Show hidden values" and app.focused is write_row  # round 12


@pytest.mark.asyncio
async def test_details_paging_keeps_focus_on_the_pressed_button():
    """TASK-47887 round 12: every page load moved focus to the page text.
    Once a page paints, focus is back on the button pressed; when that one
    is now disabled, on the other page button (round 13: Close made a run of
    Enter presses close Details); never on nothing."""
    payload = _owner_payload(args={"path": "a.md", "content": "synthetic-body-" * 1000})
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(payload["calls"], timeout_seconds=0, round_id="p", view=payload["view"])
        await pilot.pause()

        async def settle() -> None:
            await app.workers.wait_for_complete()
            await pilot.pause()

        card.query(".approval-details-open").first().press()
        await settle()
        nxt = card.query_one("#approval-details-next", Button)
        previous = card.query_one("#approval-details-previous", Button)
        close = card.query_one("#approval-details-close", Button)
        nxt.focus()
        pages = 1
        while not nxt.disabled:
            await pilot.press("enter")
            assert app.focused is not None
            await settle()
            pages += 1
            assert app.focused is (nxt if not nxt.disabled else previous), pages
        assert pages > 2 and not close.has_focus
        previous.focus()
        await pilot.press("enter")
        await settle()
        assert app.focused is previous


@pytest.mark.asyncio
async def test_details_focus_falls_back_to_close_when_no_page_button_works():
    """TASK-47887 round 13: Close takes focus only when neither page button
    can be pressed (a one-page row whose values button is off)."""
    payload = _write_and_http_payload()
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        card.set_batch(payload["calls"], timeout_seconds=0, round_id="w", view=payload["view"])
        await pilot.pause()

        async def settle() -> None:
            await app.workers.wait_for_complete()
            await pilot.pause()

        card._toggle_hidden()  # the write's Details shows its content: nothing hidden
        write_row, other_row = card.query(".approval-details-open")
        other_row.press()
        await settle()
        values = card.query_one("#approval-details-values", Button)
        values.focus()
        await pilot.pause()
        write_row.press()
        await settle()
        assert values.disabled and card.query_one("#approval-details-next", Button).disabled
        assert app.focused is card.query_one("#approval-details-close", Button)
