"""Exact provider payload for native-prefill compaction accounting."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .console_chat_controller import ConsoleChatController
    from .console_turn_context import ConsoleTurnExecutionContext


def native_admission_inputs(
    controller: ConsoleChatController,
    turn_context: ConsoleTurnExecutionContext | None,
    prefill: str | None,
    skill_bundle_block: str,
) -> dict[str, Any]:
    """Budget the reserved seed and its single combined prefix as at dispatch."""
    if turn_context is None or turn_context.reasoning_prefill is None:
        return {}
    session_id = turn_context.session_id
    return {
        "reasoning_prefill": turn_context.reasoning_prefill,
        "response_prefill": prefill,
        "native_turn_context": turn_context,
        "skill_bundle_block": skill_bundle_block,
        "thinking_sidecar": controller._provider_thinking_sidecar_for_session(
            session_id
        ),
        "thinking_policy": controller.store.session_thinking_history_policy(session_id),
    }


def prepare_native_compaction_request(
    prepare, native_agent_preview, request_kwargs, rows
):
    """Prepare the sampled agent vector with its pinned continuation and thinking."""
    payload = native_agent_preview(messages=rows) if native_agent_preview else None
    if payload is None:
        return None
    request = payload[0]
    return prepare(
        request["messages"], tools=request.get("tools", []), **request_kwargs
    )


def native_compaction_options(
    prepare,
    resolution,
    reasoning_prefill,
    response_prefill,
    native_agent_preview,
    *,
    owner_key,
    continuation_sidecar,
    continuation_target,
    thinking_sidecar,
    thinking_policy,
    agent_tools_enabled,
    apply_safety_window=False,
):
    """Separate the plain request options from the exact native tool projection."""
    if reasoning_prefill is None:
        return {}, None
    options = {
        "reasoning_prefill": reasoning_prefill,
        "response_prefill": response_prefill,
    }
    if not agent_tools_enabled:
        return options, None
    request_kwargs = dict(
        apply_safety_window=apply_safety_window,
        continuation_sidecar=continuation_sidecar,
        continuation_target=continuation_target,
        continuation_owner_key=owner_key if continuation_sidecar else None,
        thinking_sidecar=thinking_sidecar,
        thinking_owner_key=owner_key if thinking_sidecar else None,
        thinking_policy=thinking_policy,
        **options,
    )
    return {}, partial(
        prepare_native_compaction_request,
        partial(prepare, resolution),
        native_agent_preview,
        request_kwargs,
    )


def compaction_memory_provenance(preflight, semantic):
    """Add the conversation-memory descriptor with the current capture policy."""
    if semantic.provenance is None:
        return None
    return preflight.read_global_replace()(
        semantic.provenance,
        memory=(
            preflight.read_global_ProviderArtifactTraceProvenance()(
                preflight.read_global_TraceProvenanceSource().CONVERSATION_MEMORY,
                preflight.read_global_frozen_policy_from_provenance()(
                    semantic.provenance
                ),
            ),
        ),
    )


def compaction_accounting(
    self, prepare, resolution, prepared_before, surface, retained_messages
):
    """Record only the system-prompt rendering delta alongside request accounting."""
    accounting = prepared_before.accounting
    if surface.system_prompt is not None:
        # Count only the original prompt, never history or a second send.
        # The live estimate already includes this prompt; remember only
        # the signed rendering delta (fenced tools/runtime guidance).
        original_system = []
        for row in retained_messages:
            if row.get("role") != "system":
                break
            original_system.append(row)
        original = prepare(
            resolution,
            [*original_system, {"role": "user", "content": ""}],
            apply_safety_window=False,
        )
        accounting = self.read_global_replace()(
            accounting,
            system_prompt_delta_tokens=(
                accounting.system_tokens - original.accounting.system_tokens
            ),
        )
    return accounting
