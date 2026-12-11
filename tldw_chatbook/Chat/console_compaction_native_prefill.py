"""Exact provider payload for native-prefill compaction accounting."""

from __future__ import annotations

from functools import partial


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
        apply_safety_window=False,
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
