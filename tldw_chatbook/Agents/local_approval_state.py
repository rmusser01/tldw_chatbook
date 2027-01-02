"""Private local approval stamp lifetime and best-effort remembering (ADR235/300)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Mapping


@contextmanager
def local_stamp_scope(provider: Any, run_id: str) -> Iterator[None]:
    """Snapshot/restore ``run_id``'s stamps around a nested sub-agent run.

    Clears ``run_id``'s slice on entry -- a deliberate divergence from
    a pure snapshot, preserved from the pre-Task-5 version: a nested
    run that somehow reused this run id would start stamp-less and
    re-check permissions itself. The run's stamps are restored on exit,
    even on exception; other runs' slices are untouched in both
    directions.

    Per-run keying is the real protection now (a child stamps under
    its OWN run id and never sees this one's), and it is the only one
    that holds once children run concurrently -- snapshot/restore is
    sound only for a strictly nested inline child.

    Args:
        run_id: The run whose slice is cleared, then restored.
    """
    from .approval_observation import provider_observation_scope

    with provider_observation_scope(provider, run_id, clear=True):
        with provider._stamps_lock:
            provider._index_call_stamps = {
                key: value
                for key, value in provider._index_call_stamps.items()
                if key[0] != run_id
            }
            saved_declines = getattr(provider, "_read_declines", {}).pop(run_id, None)
            saved_reads = {
                key: provider._read_calls.pop(key)
                for key in tuple(getattr(provider, "_read_calls", {}))
                if key[0] == run_id
            }
            saved = {
                key: value
                for key, value in provider._stamps.items()
                if key[0] == run_id
            }
            provider._stamps = {
                key: value
                for key, value in provider._stamps.items()
                if key[0] != run_id
            }
            owd_stamps = getattr(provider, "_one_way_door_stamps", None)
            saved_owd = (
                owd_stamps.snapshot_run(run_id, clear=True)
                if owd_stamps is not None
                else None
            )
        try:
            yield
        finally:
            with provider._stamps_lock:
                provider._index_call_stamps = {
                    key: value
                    for key, value in provider._index_call_stamps.items()
                    if key[0] != run_id
                }
                provider._stamps = {
                    key: value
                    for key, value in provider._stamps.items()
                    if key[0] != run_id
                }
                provider._stamps.update(saved)
                provider._read_calls = {
                    key: value
                    for key, value in getattr(provider, "_read_calls", {}).items()
                    if key[0] != run_id
                }
                provider._read_calls.update(saved_reads)
                getattr(provider, "_read_declines", {}).pop(run_id, None)
                if saved_declines is not None:
                    provider._read_declines[run_id] = saved_declines
                owd_stamps = getattr(provider, "_one_way_door_stamps", None)
                if owd_stamps is not None:
                    if saved_owd is not None:
                        owd_stamps.restore_run(run_id, saved_owd)
                    else:
                        owd_stamps.clear_run(run_id)


def local_owd_stamps(provider: Any) -> Any:
    """Return (lazily initializing) the per-call one-way-door stamp store."""
    stamps = getattr(provider, "_one_way_door_stamps", None)
    if stamps is None:
        from tldw_chatbook.MCP.one_way_door import OneWayDoorStampStore

        stamps = OneWayDoorStampStore()
        provider._one_way_door_stamps = stamps
    return stamps


def apply_local_batch_decisions(
    provider: Any, run_id: str, decisions: dict[str, str]
) -> None:
    """Replace ``run_id``'s local approval stamps (clearing one-way-door stamps too)."""
    from .approval_observation import remember_approval_contexts
    from .approval_provenance import approval_key_unanswered, approval_stamp

    remember_approval_contexts(provider, run_id, decisions)
    with provider._stamps_lock:
        provider._read_calls = {
            key: value
            for key, value in getattr(provider, "_read_calls", {}).items()
            if key[0] != run_id
        }
        provider._index_call_stamps = {
            key: value
            for key, value in provider._index_call_stamps.items()
            if key[0] != run_id
        }
        provider._stamps = {
            key: value for key, value in provider._stamps.items() if key[0] != run_id
        }
        owd_stamps = getattr(provider, "_one_way_door_stamps", None)
        if owd_stamps is not None:
            owd_stamps.clear_run(run_id)
        for name, verdict in (decisions or {}).items():
            provider._stamps[(run_id, name)] = approval_stamp(
                verdict, unanswered=approval_key_unanswered(decisions, name)
            )


def stamp_local_one_way_door_call(
    provider: Any,
    run_id: str,
    call_id: str,
    tool_name: str,
    args: Mapping[str, Any] | None,
    verdict: str,
    *,
    unanswered: bool = False,
) -> None:
    """Record a single-use, call-id + args-bound one-way-door stamp on ``provider``."""
    with provider._stamps_lock:
        local_owd_stamps(provider).record(
            run_id, call_id, verdict, tool_name, args, unanswered=unanswered
        )


def discard_local_owd_stamp(
    provider: Any,
    run_id: str | None = None,
    call_id: str | None = None,
) -> None:
    """Unconditionally consume any one-way-door stamp for ``(run_id, call_id)``."""
    owd_stamps = getattr(provider, "_one_way_door_stamps", None)
    if owd_stamps is None:
        return
    from .run_context import current_run_id, current_tool_call_id

    owd_stamps.discard_call(
        current_run_id() if run_id is None else run_id,
        current_tool_call_id() if call_id is None else call_id,
    )


def local_one_way_door_match(hub: Any, args: Mapping[str, Any] | None) -> Any:
    """Classify a local tool invocation against ADR-419 Layer A + Layer B."""
    from tldw_chatbook.MCP.one_way_door import classify_invocation_one_way_door

    return classify_invocation_one_way_door(
        hub.server_key,
        hub.name,
        args,
        tags=hub.tags,
        source=hub.source,
    )


def local_one_way_door_gate_fields(
    owd_match: Any, default_reason: str, default_options: tuple[str, ...]
) -> tuple[str, tuple[str, ...], bool, str]:
    """Return ``(reason, options, requires_individual_review, warning)`` for a local gate."""
    if owd_match is None:
        return default_reason, default_options, False, ""
    from tldw_chatbook.MCP.one_way_door import (
        ONE_WAY_DOOR_OPTIONS,
        ONE_WAY_DOOR_REASON,
        format_one_way_door_warning,
    )

    return (
        ONE_WAY_DOOR_REASON,
        ONE_WAY_DOOR_OPTIONS,
        True,
        format_one_way_door_warning(owd_match),
    )


def local_one_way_door_verdict(
    provider: Any,
    name: str,
    args: dict,
    hub: Any,
    run_id: str,
) -> Any:
    """Resolve a one-way-door local invocation without standing grants or name stamps."""
    from tldw_chatbook.MCP.one_way_door import coerce_one_way_door_verdict

    from .approval_observation import remember_approval_contexts
    from .approval_provenance import (
        append_denial_reason,
        approval_key_unanswered,
        approval_stamp,
    )
    from .local_tool_provider import (
        LOCAL_USER_DENY_REFUSAL,
        LocalToolInvocationReason,
        _LocalGateDecision,
    )
    from .run_context import current_tool_call_id

    call_id = current_tool_call_id()
    owd_stamps = getattr(provider, "_one_way_door_stamps", None)
    owd_detail = (
        owd_stamps.pop_verified_detail(run_id, call_id, hub.name, args)
        if owd_stamps is not None
        else None
    )
    if owd_detail is not None:
        owd_verdict, owd_unanswered = owd_detail
        if owd_verdict == "approve_once":
            return _LocalGateDecision(
                verdict="allow",
                approval_consumed=True,
                approval_decision=None if owd_unanswered else "approved",
            )
        return _LocalGateDecision(
            verdict="deny",
            approval_consumed=False,
            refusal_reason=LocalToolInvocationReason.APPROVAL_REFUSED,
            approval_decision=None if owd_unanswered else "denied",
        )
    if provider._approval_callback is None:
        return _LocalGateDecision(
            verdict="no_callback",
            approval_consumed=False,
            refusal_reason=LocalToolInvocationReason.APPROVAL_TIMEOUT,
        )
    gate, resolve_failed = provider._resolve_pending_gate(
        name, args, hub, call_id=call_id
    )
    if gate is None:
        if resolve_failed:
            return _LocalGateDecision(
                verdict="gate_error",
                approval_consumed=False,
                refusal_reason=LocalToolInvocationReason.PERMISSION_UNRESOLVED,
            )
        return _LocalGateDecision(
            verdict="timeout",
            approval_consumed=False,
            refusal_reason=LocalToolInvocationReason.APPROVAL_TIMEOUT,
        )
    decisions, callback_failed = provider._invoke_approval_callback(gate)
    if callback_failed:
        return _LocalGateDecision(
            verdict="timeout",
            approval_consumed=False,
            refusal_reason=LocalToolInvocationReason.APPROVAL_TIMEOUT,
        )
    remember_approval_contexts(provider, run_id, decisions or {})
    key = call_id if (call_id and call_id in (decisions or {})) else name
    raw_decision = (decisions or {}).get(key, "timeout")
    if raw_decision == "timeout":
        return _LocalGateDecision(
            verdict="timeout",
            approval_consumed=False,
            refusal_reason=LocalToolInvocationReason.APPROVAL_TIMEOUT,
        )
    decision = coerce_one_way_door_verdict(raw_decision)
    if decision == "approve_once":
        return _LocalGateDecision(
            verdict="allow",
            approval_consumed=True,
            approval_decision=approval_stamp(
                decision, unanswered=approval_key_unanswered(decisions, key)
            ).approval_decision,
        )
    return _LocalGateDecision(
        verdict="deny",
        denial_refusal=append_denial_reason(
            LOCAL_USER_DENY_REFUSAL, decisions or {}, key
        ),
        approval_decision=approval_stamp(
            decision, unanswered=approval_key_unanswered(decisions or {}, key)
        ).approval_decision,
        approval_consumed=False,
        refusal_reason=LocalToolInvocationReason.APPROVAL_REFUSED,
    )


def persist_local_approval(provider: Any, hub: Any, decision: str, *, log: Any) -> None:
    """Observe a real writer while preserving best-effort current-call execution."""
    from .approval_observation import (
        approval_contexts_scope,
        provider_approval_contexts,
        publish_grant_application,
    )

    with approval_contexts_scope(provider_approval_contexts(provider, hub.name)):
        if provider._persist_approval is None:
            publish_grant_application("not_applied", error_code="writer_unavailable")
            return
        try:
            provider._persist_approval(hub, decision)
        except Exception as exc:  # noqa: BLE001 - current call survives optional grant write failure
            publish_grant_application("failed", error_code="writer_failed")
            log.warning(
                f"LocalToolProvider: persist_approval ({decision}) failed for {hub.name}: {exc}"
            )
