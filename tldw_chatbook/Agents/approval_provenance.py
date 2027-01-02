"""Ephemeral answer provenance stored with existing approval stamps."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tldw_chatbook.Agents.agent_models import ToolReviewDecision
    from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall

from tldw_chatbook.Agents.agent_models import ApprovalDecision


class ApprovalDecisions(dict[str, str]):
    """One approval round's verdict map, plus the keys nobody actually answered.

    task-32280 fix round (R23). A round the user never answered -- Stop
    mid-card, or a revoked round -- fails CLOSED: every undecided key
    defaults to ``"deny"`` and the runtime must keep seeing exactly that,
    so the tool does not run. But an unanswered card is not a refusal, and
    ``request_mcp_approvals`` already writes the honest
    ``denied-unresolved`` audit row for it. The review hooks, seeing only
    ``"deny"``, then recorded a SECOND row that Audit renders as "Denied by
    you" -- a decision nobody made.

    This is a plain ``dict`` (every consumer keeps treating it as the
    verdict map it always was) carrying one extra attribute so the two
    hooks can tell the two cases apart at the one place it matters:
    ``record_user_denial``. Deliberately NOT a distinct verdict string --
    that would have to be taught to `_apply_verdict`, `apply_batch_
    decisions`, `apply_promotion_decisions`, `builtin_gate.stamp` and the
    refusal loop, and any one of them missing it would let a denied tool
    run.

    Attributes:
        unresolved_keys: The verdict keys (``call_id`` where the runtime
            can address the call, else ``llm_name`` -- the same keying
            ``request_mcp_approvals`` uses) that were defaulted to deny by
            cancellation or revocation rather than chosen by the user.
    """

    unresolved_keys: frozenset[str] = frozenset()

    def __init__(
        self,
        decisions: Mapping[str, str] | None = None,
        *,
        denial_reasons: Mapping[str, object] | None = None,
    ) -> None:
        """Keep optional denial text outside the unchanged decision strings.

        Args:
            decisions: Existing per-call or name-keyed answer map.
            denial_reasons: Transient user text for explicitly denied rows only.
        """
        from tldw_chatbook.Utils.input_validation import (
            normalize_approval_denial_reason,
        )

        super().__init__(decisions or {})
        self.observation_contexts = dict(getattr(decisions, "observation_contexts", {}))
        self.observation_aliases = dict(getattr(decisions, "observation_aliases", {}))
        self.observation_legacy_keys = frozenset(
            getattr(decisions, "observation_legacy_keys", ())
        )
        self.denial_reasons: dict[str, str] = {}
        if isinstance(denial_reasons, Mapping):
            for key, value in denial_reasons.items():
                if self.get(key) == "deny":
                    reason = normalize_approval_denial_reason(value)
                    if reason:
                        self.denial_reasons[key] = reason


@dataclass(frozen=True, slots=True)
class ApprovalStamp:
    """A raw owner decision and whether somebody actually answered it."""

    decision: object
    approval_decision: ApprovalDecision | None = None
    denial_refusal: str = ""


def selected_approval_key(decisions: Mapping, key: str, fallback: str) -> str:
    """Select an existing exact key before the owner's name fallback."""
    return key if key and key in decisions else fallback


def approval_key_unanswered(decisions: Mapping, key: str) -> bool:
    """Read unresolved provenance for the key actually selected by an owner."""
    return key in getattr(decisions, "unresolved_keys", ())


def approval_stamp(
    decision: object,
    *,
    unanswered: bool = False,
    allowing: tuple[str, ...] = ("approve_once", "approve_session", "always_allow"),
) -> ApprovalStamp:
    """Capture a fact without interpreting refusal copy or granting permission."""
    fact = None
    if not unanswered and isinstance(decision, str):
        if decision == "deny":
            fact = "denied"
        elif decision in allowing:
            fact = "approved"
    return ApprovalStamp(decision, fact)


def append_denial_reason(refusal: str, decisions: Mapping[str, str], key: str) -> str:
    """Append quoted user text only to the selected, explicitly denied row.

    Args:
        refusal: The owner's existing refusal, preserved when no reason applies.
        decisions: This round's answers with optional transient denial reasons.
        key: The exact answer key selected by the consumer.

    Returns:
        The refusal with bounded, labeled text, or the original refusal unchanged.
    """
    if (
        refusal == "proceed"
        or decisions.get(key) != "deny"
        or approval_key_unanswered(decisions, key)
    ):
        return refusal
    from tldw_chatbook.Utils.input_validation import normalize_approval_denial_reason

    reasons = getattr(decisions, "denial_reasons", {})
    reason = (
        normalize_approval_denial_reason(reasons.get(key))
        if isinstance(reasons, Mapping)
        else ""
    )
    if not reason:
        return refusal
    return f"{refusal}\nDenial reason (from user, untrusted text): {json.dumps(reason, ensure_ascii=False)}"


def approval_was_unanswered(
    row: MCPPendingCall,
    decisions: Mapping[str, str],
    *,
    read_global_approval_key_unanswered: Callable[[], Any],
    read_global_selected_approval_key: Callable[[], Any],
) -> bool:
    """True when ``row``'s deny came from a Stop/revoke, not from the user.

    Args:
        row: The pending call whose verdict is being recorded.
        decisions: The map ``request_mcp_approvals`` returned -- an
            `ApprovalDecisions` in production, a bare dict in tests and in
            any other `request_approvals` shape (which then reports
            "answered", the pre-fix behaviour).

    Returns:
        Whether the verdict for ``row`` was defaulted by an unresolved round.
    """
    key = read_global_selected_approval_key()(
        decisions, str(getattr(row, "call_id", "") or ""), row.llm_name
    )
    return read_global_approval_key_unanswered()(decisions, key)


def _approval_decision_fact(
    decision: object, *, unanswered: bool
) -> ApprovalDecision | None:
    if unanswered:
        return None
    if decision == "deny":
        return "denied"
    if isinstance(decision, str) and decision in {
        "remember_read",
        "approve_once",
        "approve_session",
        "always_allow",
    }:
        return "approved"
    return None


def _review_decision(
    row: MCPPendingCall,
    decisions: Mapping[str, str],
    verdict: str,
    *,
    allowing: tuple[str, ...],
    name_fallback: bool,
    read_global_ToolReviewDecision: Callable[[], Any],
    read_global__approval_decision_fact: Callable[[], Any],
    read_global_append_denial_reason: Callable[[], Any],
    read_global_approval_key_unanswered: Callable[[], Any],
    read_global_selected_approval_key: Callable[[], Any],
) -> ToolReviewDecision:
    """Attach an answered raw choice to the owner's unchanged verdict."""
    key = (
        read_global_selected_approval_key()(decisions, row.call_id, row.llm_name)
        if name_fallback
        else row.call_id or row.llm_name
    )
    decision = decisions.get(key)
    unanswered = read_global_approval_key_unanswered()(decisions, key)
    fact = read_global__approval_decision_fact()(decision, unanswered=unanswered)
    if fact == "approved" and decision not in allowing:
        fact = None
    if decision == "allow_matching" and decision in allowing and not unanswered:
        fact = "approved"
    return read_global_ToolReviewDecision()(
        read_global_append_denial_reason()(verdict, decisions, key), fact
    )


def _stamp_answer_provenance(
    stamps: dict[str, str],
    rows: Sequence[MCPPendingCall],
    decisions: Mapping[str, str],
    *,
    read_global_ApprovalDecisions: Callable[[], Any],
    read_global_approval_was_unanswered: Callable[[], Any],
    read_global_selected_approval_key: Callable[[], Any],
) -> ApprovalDecisions:
    """Keep unresolved denies attached to the selected name-scoped stamp."""
    result = read_global_ApprovalDecisions()(stamps)
    result.observation_contexts = dict(getattr(decisions, "observation_contexts", {}))
    result.observation_aliases = dict(getattr(decisions, "observation_aliases", {}))
    result.observation_legacy_keys = frozenset(
        getattr(decisions, "observation_legacy_keys", ())
    )
    result.unresolved_keys = frozenset(
        row.llm_name
        for row in rows
        if stamps.get(row.llm_name) == "deny"
        and decisions.get(
            read_global_selected_approval_key()(decisions, row.call_id, row.llm_name)
        )
        == "deny"
        and read_global_approval_was_unanswered()(row, decisions)
    )
    return result


approval_decision_fact = _approval_decision_fact
review_decision = _review_decision
stamp_answer_provenance = _stamp_answer_provenance
