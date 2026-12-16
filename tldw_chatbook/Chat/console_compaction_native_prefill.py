"""Exact provider payload for native-prefill compaction accounting."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .console_chat_controller import ConsoleChatController
    from .console_context_compaction import ConsoleCompactionPreflight
    from .console_prepared_request import (
        PreparedConsoleRequest,
        PreparedProviderRequest,
    )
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


def prepare_compaction_input(
    preflight: ConsoleCompactionPreflight,
    prepare: Callable[..., PreparedProviderRequest],
    resolution: Any,
    *,
    surface: Any,
    retained_messages: list,
    memory_rows: Any,
    reasoning_prefill: Any,
    response_prefill: str | None,
    native_agent_preview: Callable[..., Any] | None,
    continuation_sidecar: tuple,
    continuation_target: Any,
    thinking_sidecar: tuple,
    thinking_policy: str,
    agent_tools_enabled: bool,
    trim_history: bool,
) -> tuple[
    PreparedConsoleRequest,
    PreparedProviderRequest,
    dict[str, Any],
    Callable[..., PreparedProviderRequest | None] | None,
]:
    """Prepare the semantic input and bind the exact native agent projection.

    Preserve the original sidecar ownership on both paths. Only the exact
    agent projection can trim history against the agent's final tool set.
    """
    owner_key = preflight.read_global_NATIVE_MESSAGE_ID_KEY()
    history = dict(
        continuation_sidecar=continuation_sidecar,
        continuation_target=continuation_target,
        continuation_owner_key=owner_key if continuation_sidecar else None,
        thinking_sidecar=thinking_sidecar,
        thinking_owner_key=owner_key if thinking_sidecar else None,
        thinking_policy=thinking_policy,
    )
    native_kwargs = {}
    prepare_agent = None
    if reasoning_prefill is not None:
        options = {
            "reasoning_prefill": reasoning_prefill,
            "response_prefill": response_prefill,
        }
        if agent_tools_enabled:
            prepare_agent = partial(
                prepare_native_compaction_request,
                partial(prepare, resolution),
                native_agent_preview,
                dict(history, apply_safety_window=trim_history, **options),
            )
        else:
            native_kwargs = options

    prepared = prepare(
        resolution,
        surface.request_messages(retained_messages),
        tools=list(surface.tools),
        apply_safety_window=trim_history and prepare_agent is None,
        **native_kwargs,
        **history,
    )
    semantic = prepared.semantic
    if memory_rows:
        semantic = preflight.read_global_replace()(
            semantic,
            memory=memory_rows,
            provenance=compaction_memory_provenance(preflight, semantic),
        )
        prepared = prepare(
            resolution,
            semantic,
            apply_safety_window=False,
            continuation_target=continuation_target,
            **native_kwargs,
        )
    return semantic, prepared, native_kwargs, prepare_agent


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
