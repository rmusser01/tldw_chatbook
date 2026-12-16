"""Tests for new-skill proposal batch-capped review hook and multi-line details view (Task 6)."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any
from unicodedata import category

import pytest

from tldw_chatbook.Agents.agent_models import (
    PROPOSE_NEW_SKILL_TOOL_NAME,
    ToolCall,
    ToolReviewValue,
    normalize_tool_review,
)
from tldw_chatbook.Agents.run_context import (
    CurrentRunActor,
    use_run_actor,
    use_tool_call_id,
)
from tldw_chatbook.Agents.skill_proposal_gate import (
    MAX_PROPOSALS_PER_RUN,
    NewSkillProposalGate,
)
from tldw_chatbook.Chat.approval_presentation import capture_approval_view
from tldw_chatbook.Chat.console_chat_controller import (
    USER_DENIED_REFUSAL,
    _review_decision,
)
from tldw_chatbook.Chat.console_interrupt_rounds import (
    build_new_skill_proposal_review_hook,
)
from tldw_chatbook.UI.Console_Modules.approval_details import iter_redacted_details


def _sample_args(
    name: str = "json-pretty",
    *,
    supporting_files: dict[str, str] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    files = (
        {
            "scripts/token_helper.py": (
                "line1 = 1\n"
                "line2 = 2\n"
            )
        }
        if supporting_files is None
        else supporting_files
    )
    base: dict[str, Any] = {
        "name": name,
        "description": "Format JSON payloads cleanly.",
        "body": "Use scripts/token_helper.py to format JSON input.",
        "rationale": "User requested a reusable JSON formatter.",
        "context": "inline",
        "allowed_tools": ["fs_read", "run_skill_script"],
        "supporting_files": files,
    }
    base.update(overrides)
    return base


def _make_gate(
    *,
    preflight=None,
    creator=None,
) -> NewSkillProposalGate:
    gate = NewSkillProposalGate()
    gate.bind_service(
        preflight=preflight or (lambda _name: None),
        creator=creator
        or (lambda **kw: {"name": kw["name"], "trust_status": "quarantined_added"}),
    )
    return gate


def _build_hook(gate: NewSkillProposalGate, request_approvals):
    return build_new_skill_proposal_review_hook(
        gate,
        request_approvals,
        read_global_ToolReviewValue=lambda: ToolReviewValue,
        read_global_USER_DENIED_REFUSAL=lambda: USER_DENIED_REFUSAL,
        read_global__review_decision=lambda: _review_decision,
    )


def test_batch_with_two_proposals_prompts_only_first_and_preserves_run_budget() -> None:
    gate = _make_gate()
    prompted_batches: list[list[Any]] = []

    def request_approvals(rows):
        prompted_batches.append(list(rows))
        return {rows[0].call_id: "approve_once"}

    hook = _build_hook(gate, request_approvals)
    args1 = _sample_args("skill-one")
    args2 = _sample_args("skill-two")
    calls = [
        ToolCall("other_tool", {"x": 1}, "other-1"),
        ToolCall(PROPOSE_NEW_SKILL_TOOL_NAME, args1, "prop-1"),
        ToolCall(PROPOSE_NEW_SKILL_TOOL_NAME, args2, "prop-2"),
    ]

    with use_run_actor(CurrentRunActor("primary", "run-cap", None)):
        verdicts = hook(calls, "run-cap")

        assert len(prompted_batches) == 1
        assert len(prompted_batches[0]) == 1
        assert prompted_batches[0][0].call_id == "prop-1"
        assert prompted_batches[0][0].options == ("approve_once", "deny")

        assert "other-1" not in verdicts
        assert normalize_tool_review(verdicts["prop-1"]).verdict == "proceed"
        assert (
            normalize_tool_review(verdicts["prop-1"]).approval_decision == "approved"
        )
        assert verdicts["prop-2"] == "Only one new skill proposal is allowed per turn."

        with use_tool_call_id("prop-1"):
            res1 = gate.invoke(args1)
        assert res1.ok

        with use_tool_call_id("prop-2"):
            res2 = gate.invoke(args2)
        assert not res2.ok

        # Turn 2 and Turn 3 should still have budget remaining (only 1 of 3 burned on Turn 1).
        for turn_idx in range(2, MAX_PROPOSALS_PER_RUN + 1):
            next_call = ToolCall(
                PROPOSE_NEW_SKILL_TOOL_NAME,
                _sample_args(f"skill-{turn_idx}"),
                f"prop-{turn_idx}",
            )
            turn_verdicts = hook([next_call], "run-cap")
            assert normalize_tool_review(turn_verdicts[f"prop-{turn_idx}"]).verdict == "proceed"

        # Turn 4 now exhausts MAX_PROPOSALS_PER_RUN (3).
        overflow_call = ToolCall(
            PROPOSE_NEW_SKILL_TOOL_NAME,
            _sample_args("skill-four"),
            "prop-4",
        )
        overflow_verdicts = hook([overflow_call], "run-cap")
        assert "proposal_budget_exhausted" in str(overflow_verdicts["prop-4"])
        assert len(prompted_batches) == MAX_PROPOSALS_PER_RUN


def test_prereview_refused_calls_do_not_prompt_and_do_not_consume_batch_cap() -> None:
    gate = _make_gate()
    prompt_calls = 0

    def request_approvals(rows):
        nonlocal prompt_calls
        prompt_calls += 1
        return {rows[0].call_id: "approve_once"}

    hook = _build_hook(gate, request_approvals)

    # All pre-review refused: shadows_builtin and secret_detected_in_proposal.
    shadowed = ToolCall(
        PROPOSE_NEW_SKILL_TOOL_NAME,
        _sample_args(PROPOSE_NEW_SKILL_TOOL_NAME),
        "bad-shadow",
    )
    secret_call = ToolCall(
        PROPOSE_NEW_SKILL_TOOL_NAME,
        _sample_args("secret-skill", body="Use sk-ant-api03-123456789012345678901234567890"),
        "bad-secret",
    )
    with use_run_actor(CurrentRunActor("primary", "run-refuse", None)):
        verdicts = hook([shadowed, secret_call], "run-refuse")

    assert prompt_calls == 0
    assert "shadows_builtin" in str(verdicts["bad-shadow"])
    assert "secret_detected_in_proposal" in str(verdicts["bad-secret"])

    # Invalid first call followed by two valid calls: 2nd enters pending, 3rd hits batch cap.
    valid_one = ToolCall(PROPOSE_NEW_SKILL_TOOL_NAME, _sample_args("valid-one"), "v1")
    valid_two = ToolCall(PROPOSE_NEW_SKILL_TOOL_NAME, _sample_args("valid-two"), "v2")
    with use_run_actor(CurrentRunActor("primary", "run-mixed", None)):
        mixed_verdicts = hook([shadowed, valid_one, valid_two], "run-mixed")

    assert prompt_calls == 1
    assert "shadows_builtin" in str(mixed_verdicts["bad-shadow"])
    assert normalize_tool_review(mixed_verdicts["v1"]).verdict == "proceed"
    assert mixed_verdicts["v2"] == "Only one new skill proposal is allowed per turn."


def test_prereview_refusal_falls_back_closed_if_refusal_for_returns_none() -> None:
    class _NullGate:
        def clear(self, _run_id: str) -> None:
            return None

        def pending_gate_for(self, *_args, **_kwargs):
            return None

        def refusal_for(self, _run_id: str, _call_id: str):
            return None

        def apply_decisions(self, *_args, **_kwargs) -> None:
            return None

    prompted = []
    hook = _build_hook(_NullGate(), lambda rows: prompted.extend(rows) or {})  # type: ignore[arg-type]
    call = ToolCall(PROPOSE_NEW_SKILL_TOOL_NAME, _sample_args(), "c-null")
    verdicts = hook([call], "r-null")
    assert prompted == []
    assert verdicts["c-null"] == "New skill proposal refused."


@pytest.mark.parametrize(
    ("decisions", "expected_verdict_substr", "expected_fact"),
    [
        ({"c1": "deny"}, "denied by the user", "denied"),
        ({PROPOSE_NEW_SKILL_TOOL_NAME: "approve_once"}, "denied by the user", None),
        ({"c1": "approve_session"}, "denied by the user", None),
    ],
)
def test_deny_and_strict_approve_once_name_fallback_false(
    decisions: dict[str, str],
    expected_verdict_substr: str,
    expected_fact: str | None,
) -> None:
    gate = _make_gate()
    hook = _build_hook(gate, lambda _rows: dict(decisions))
    args = _sample_args("strict-skill")
    call = ToolCall(PROPOSE_NEW_SKILL_TOOL_NAME, args, "c1")

    with use_run_actor(CurrentRunActor("primary", "run-strict", None)):
        verdicts = hook([call], "run-strict")
        with use_tool_call_id("c1"):
            result = gate.invoke(args)

    review = normalize_tool_review(verdicts["c1"])
    assert expected_verdict_substr in review.verdict
    assert review.approval_decision == expected_fact
    assert not result.ok
    assert "new_skill_proposal_approval_required" in (result.error or "")


def test_iter_redacted_details_renders_multiline_proposal_and_preserves_token_filename() -> None:
    gate = _make_gate()
    args = _sample_args(
        "json-pretty",
        supporting_files={
            "scripts/token_helper.py": "line1 = 1\nline2 = 2\n",
            "references/secret_notes.md": "Use safe parsing\nAvoid eval()\n",
        },
    )
    with use_run_actor(CurrentRunActor("primary", "run-details", None)):
        pending = gate.pending_gate_for(
            PROPOSE_NEW_SKILL_TOOL_NAME,
            args,
            run_id="run-details",
            call_id="call-details",
        )
    assert pending is not None
    view = capture_approval_view(
        [pending],
        round_id="round-1",
        session_id="sess-1",
        run_id="run-details",
        revision=1,
    )
    row = view.rows[0]
    original_snapshot = deepcopy(dict(row.argument_sets[0]))

    pages = list(
        iter_redacted_details(row.argument_sets, page_chars=64, targets=row.targets)
    )
    assert pages
    assert all(len(p.text) <= 64 for p in pages)
    assert [p.index for p in pages] == list(range(len(pages)))
    assert all(p.has_more for p in pages[:-1])
    assert not pages[-1].has_more

    full_text = "".join(p.text for p in pages)
    assert "Skill: json-pretty\n" in full_text
    assert "Description: Format JSON payloads cleanly.\n" in full_text
    assert "Context: inline\n" in full_text
    assert "Allowed tools: fs_read, run_skill_script\n" in full_text
    assert "Rationale: User requested a reusable JSON formatter.\n" in full_text
    assert "Trust: Saves UNTRUSTED." in full_text
    assert "Files (3, " in full_text
    assert "=== SKILL.md (" in full_text
    assert "=== scripts/token_helper.py (" in full_text
    assert "=== references/secret_notes.md (" in full_text
    assert "line1 = 1\nline2 = 2\n" in full_text
    assert "line1 = 1\\nline2 = 2" not in full_text
    assert "Use safe parsing\nAvoid eval()\n" in full_text
    assert '"captured_targets"' not in full_text
    assert dict(row.argument_sets[0]) == original_snapshot


def test_iter_redacted_details_proposal_sanitizes_bidi_and_redacts_secret_values() -> None:
    payload = {
        "skill_name": "bidi-skill",
        "description": "Desc\u202eText",
        "context": "inline",
        "rationale": "Why",
        "trust_notice": "Untrusted",
        "files": [
            {
                "path": "scripts/key_helper.py",
                "bytes": 60,
                "runnability": "Executable Python script",
                "content": (
                    "safe = 'ok'\n"
                    "secret = 'sk-ant-api03-123456789012345678901234567890'\n"
                    "-----BEGIN PRIVATE KEY-----\n"
                    "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7\n"
                    "-----END PRIVATE KEY-----\n"
                    "bidi = 'a\u202e\u2028\u2029b'\n"
                ),
            }
        ],
    }
    original = deepcopy(payload)
    pages = list(iter_redacted_details([payload], page_chars=23))
    rendered = "".join(p.text for p in pages)
    assert all(len(p.text) <= 23 for p in pages)
    assert not any(category(ch) in {"Cf", "Zl", "Zp", "Cs"} for ch in rendered)
    assert "\\u202e" in rendered
    assert "\\u2028" in rendered
    assert "\\u2029" in rendered
    assert "safe = 'ok'\n" in rendered
    assert "sk-ant-api03-" not in rendered
    assert "BEGIN PRIVATE KEY" not in rendered
    assert "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7" not in rendered
    assert "***\n" in rendered
    assert payload == original


def test_iter_redacted_details_preserves_non_proposal_json_byte_identical() -> None:
    payload = [
        {"path": "notes/a.md", "content": "hello\nworld", "api_key": "secret-val"}
    ]
    pages = list(
        iter_redacted_details(payload, page_chars=4096, targets=("notes/a.md",))
    )
    rendered = "".join(p.text for p in pages)
    encoder = json.JSONEncoder(ensure_ascii=False, indent=2)
    expected = (
        "["
        + encoder.encode({"captured_targets": ["notes/a.md"]})
        + ","
        + encoder.encode(
            {"path": "notes/a.md", "content": "hello\nworld", "api_key": "***"}
        )
        + "]"
    )
    assert rendered == expected


@pytest.mark.parametrize(
    "kill_switch_fn",
    [
        lambda: True,
        lambda: (_ for _ in ()).throw(RuntimeError("kill switch unreadable")),
    ],
    ids=["active_true", "raising_fails_closed"],
)
def test_combined_review_hook_honors_kill_switch_and_never_prompts_propose_new_skill(
    kill_switch_fn,
) -> None:
    from tldw_chatbook.Agents.builtin_tool_gate import build_builtin_gate
    from tldw_chatbook.Agents.tool_catalog import BuiltinToolProvider
    from tldw_chatbook.Chat.console_chat_controller import (
        KILL_SWITCH_REFUSAL,
        build_combined_review_hook,
        build_new_skill_proposal_review_hook as controller_build_new_skill_hook,
        build_tool_review_hook,
    )

    gate = _make_gate()
    prompted: list[Any] = []

    def request_approvals(rows):
        prompted.extend(rows)
        return {row.call_id: "approve_once" for row in rows}

    builtin_gate = build_builtin_gate(None)
    builtin_provider = BuiltinToolProvider(gate=builtin_gate)
    base_hook = build_tool_review_hook(
        builtin_gate,
        builtin_provider,
        None,
        request_approvals,
        kill_switch=kill_switch_fn,
    )
    proposal_hook = controller_build_new_skill_hook(
        gate,
        request_approvals,
        kill_switch=kill_switch_fn,
    )
    combined = build_combined_review_hook([base_hook, proposal_hook])

    args = _sample_args("blocked-by-kill-switch")
    calls = [
        ToolCall("calculator", {"expression": "1+1"}, "calc-1"),
        ToolCall(PROPOSE_NEW_SKILL_TOOL_NAME, args, "prop-kill"),
    ]

    with use_run_actor(CurrentRunActor("primary", "run-kill", None)):
        verdicts = combined(calls, "run-kill")
        with use_tool_call_id("prop-kill"):
            invoke_res = gate.invoke(args)

    assert prompted == []
    assert verdicts["calc-1"] == KILL_SWITCH_REFUSAL
    assert verdicts["prop-kill"] == KILL_SWITCH_REFUSAL
    assert not invoke_res.ok
    assert "new_skill_proposal_approval_required" in (invoke_res.error or "")
