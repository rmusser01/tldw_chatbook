"""Build the disposable Console Context and its next-send request preview."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Agents.agent_service import append_personal_context
from tldw_chatbook.Provider_Contract.thinking_blocks import (
    normalize_thinking_history_policy,
)

from .console_chat_models import (
    ConsoleChatMessage,
    ConsoleContextSnapshot,
    ConsoleMessageRole,
    ConsoleStagedSource,
    MessageAttachment,
)
from .console_prepared_request import (
    MEMORY_OWNER_KEY,
    PERSISTED_CONVERSATION_ID_KEY,
    PERSISTED_MESSAGE_ID_KEY,
    thaw_json,
)

if TYPE_CHECKING:
    from tldw_chatbook.Personal_Context.context_service import (
        ProfileContextRequest,
        ProfileContextSelectionExplanation,
        ProfileContextService,
    )

    from .console_chat_controller import ConsoleChatController
    from .console_provider_gateway import ConsoleProviderResolution
    from .console_turn_context import ConsoleTurnExecutionContext


def native_agent_preview_request(
    self: ConsoleChatController,
    *,
    session_id: str,
    resolution: ConsoleProviderResolution,
    messages: list[dict[str, Any]],
    turn_context: ConsoleTurnExecutionContext,
    skill_bindings: tuple[str, ...] = (),
    skill_bundle_block: str = "",
) -> tuple[dict[str, Any], Any] | None:
    """Use the shared planner, or decline inputs requiring live composition."""
    session = next(
        (item for item in self.store.sessions() if item.id == session_id), None
    )
    if (
        session is None
        or self._agent_bridge is None
        or session.project_instruction_state.project_instructions_enabled
        or self.app is not None
        or self._library_provider_factory is not None
        or self._agent_bridge._session_progress_inbox(session_id) is None
    ):
        # These routes require independently admitted project/provider state.
        # A catalog-only count must never be presented as the native input.
        return None
    rows = copy.deepcopy(messages)
    system = ""
    if rows and rows[0].get("role") == "system":
        system = str(rows.pop(0).get("content", ""))
    chat_create = (
        self.set_pending_chat_create is not None
        and self.complete_agent_chat_create is not None
    )
    return self._agent_bridge.build_project_instruction_preview_request(
        candidate=None,
        session_id=session_id,
        resolution=resolution,
        fallback_model=resolution.model or "",
        session_system_prompt=system,
        agent_messages=rows,
        native_tools_enabled=bool(
            turn_context.tool_configuration.get("native_tool_calls_enabled", True)
        ),
        fork_chat_enabled=chat_create,
        new_chat_enabled=chat_create,
        turn_skill_bindings=skill_bindings,
        turn_bundle_block=skill_bundle_block,
        persona_policy_rules=turn_context.persona_policy_rules,
        skills_context=turn_context.skill_context_maximum
        if turn_context.skill_context_maximum.get("backend") == "local"
        else None,
    )


async def build_context_snapshot(
    self: ConsoleChatController,
    draft: str,
    attachments: Iterable[MessageAttachment] | None = None,
    staged_sources: Iterable[ConsoleStagedSource] | None = None,
    *,
    report_failure: Callable[[str, bool], None],
    session_id: str | None = None,
    profile_selection_sink: Callable[
        [
            ProfileContextService,
            ProfileContextRequest,
            ProfileContextSelectionExplanation,
        ],
        None,
    ]
    | None = None,
) -> ConsoleContextSnapshot:
    """Return a read-only snapshot of the current transcript and the assembled next-send payload.

    Skill rendering runs on disposable messages; live session state is untouched.

    Args:
        draft: The current composer draft text to include as a synthetic user turn.
        attachments: Pending attachments to include with the synthetic user turn.
        staged_sources: Staged workspace sources to include in the payload.

    Returns:
        A ``ConsoleContextSnapshot`` containing a deep-copied transcript and the
        redacted next-send provider payload. If assembly fails, the payload may
        contain an ``"error"`` key with a human-readable message.
    """
    from .console_chat_controller import (
        NATIVE_MESSAGE_ID_KEY,
        _empty_profile_context_snapshot,
    )

    session_id = session_id or self.store.active_session_id
    if not session_id:
        return ConsoleContextSnapshot(current_messages=[], next_send_payload={})
    from .console_configuration_preparation import publish_cold_skill_trust

    # TASK-47790: the capture below reads it. The Inspector built it first;
    # the prompt mix-in preview, also a caller, did not.
    await publish_cold_skill_trust(getattr(self, "app", None))
    session = next(
        (item for item in self.store.sessions() if item.id == session_id), None
    )
    preview_current = self.capture_personal_context_preview_guard(session_id)
    profile_selections = []
    turn_context = self.resolve_turn_execution_context(session_id)
    provider_selection = turn_context.provider_selection
    current_messages = list(self.store.messages_for_session(session_id))
    staged_sources_list = [
        {"source_id": s.source_id, "label": s.label, "type": s.source_type}
        for s in (staged_sources or ())
    ]

    def context_transcript():
        rows = self._presented_message_snapshots(session_id, current_messages)
        for row in rows:
            row.provider_continuation = None
            row.opaque_thinking_json = None
            if row.variants is not None:
                row.variants.variants = [
                    replace(
                        variant,
                        provider_continuation=None,
                        opaque_thinking_json=None,
                    )
                    for variant in row.variants.variants
                ]
        return rows

    provider_messages: list[dict[str, Any]] = []

    try:
        service = self.prompt_mixin_service()
        mixins = await service.capture(
            session_id,
            expected_revision=service.preferences(session_id).revision,
        )
        # Build the next-send payload as submit_draft would, but do not persist.
        # task-548: annotate native ids so the boundary-summary compaction
        # below can anchor by identity, exactly like the real dispatch path
        # (the keys are stripped again before the snapshot is returned).
        provider_messages = self._provider_messages_for_session(
            session_id,
            annotate_ids=True,
            turn_context=turn_context,
        )

        # Append a synthetic user turn for the draft so the preview matches what would be sent.
        attachment_tuple = tuple(attachments or ())
        synthetic_turn_added = bool(draft.strip() or attachment_tuple)
        if synthetic_turn_added:
            synthetic_user = self._provider_message_payloads(
                [
                    ConsoleChatMessage(
                        role=ConsoleMessageRole.USER,
                        content=draft,
                        attachments=attachment_tuple,
                    )
                ],
                skip_failed=True,
                session_id=session_id,
                turn_context=turn_context,
            )
            synthetic_anchor = "preview:" + session_id
            synthetic_user[-1][NATIVE_MESSAGE_ID_KEY] = synthetic_anchor
            provider_messages.extend(synthetic_user)

        native_preview = self.store.reasoning_prefill_state(
            session_id
        ).preview_snapshot()
        prefill, prefill_from_one_shot = self._resolve_submit_prefill(session_id)
        dispatch_eligible = self._agent_dispatch_is_eligible(session, prefill=prefill)
        skill_bindings: tuple[str, ...] = ()
        skill_bundle_block = ""
        if dispatch_eligible:
            (
                provider_messages,
                skill_refusal,
                _skill_notes,
                skill_bindings,
                skill_bundle_block,
            ) = await self._apply_skill_substitution(copy.deepcopy(provider_messages))
            if skill_refusal is not None:
                dispatch_eligible = False
        else:
            # Historical turns have already been resolved at send time;
            # annotate only a newly synthesized bypassed turn.
            provider_messages = self._annotate_skill_commands(
                provider_messages, synthetic_turn_added=synthetic_turn_added
            )

        # Chat dictionaries are safe to apply (string replacements only).
        provider_messages = await self._apply_chat_dictionaries(
            provider_messages, session_id
        )

        if synthetic_turn_added:
            from .console_prepared_request import compose_current_mixin_messages

            provider_messages = compose_current_mixin_messages(
                provider_messages,
                mixins,
                user_message_id=synthetic_anchor,
                attempt_id=synthetic_anchor,
            )

        # Project the same typed effective memory used by dispatch. Memory
        # stays separately app-owned until provider serialization.
        _effective, projection = self._project_session_effective_memory(
            session_id, provider_messages
        )
        leading_end = 0
        while (
            leading_end < len(projection.rows)
            and projection.rows[leading_end].get("role")
            == ConsoleMessageRole.SYSTEM.value
        ):
            leading_end += 1
        provider_messages = [
            *projection.rows[:leading_end],
            # Detach immutable memory before copying either preview. Keep
            # the owner key until the provider and display paths separate.
            *thaw_json(projection.memory),
            *projection.rows[leading_end:],
        ]

        # task-401: mirror the send path's response prefill exactly --
        # same resolution (one-shot wins over pinned) and same trailing
        # assistant turn -- WITHOUT consuming the one-shot (this is a
        # read-only preview). Placed after dictionaries to match
        # `_stream_assistant_response`'s ordering (dictionaries never
        # rewrite prefill text).
        if prefill and native_preview is None:
            provider_messages = [
                *provider_messages,
                {
                    "role": ConsoleMessageRole.ASSISTANT.value,
                    "content": prefill,
                },
            ]

        # Preserve the exact provider projection for disposable agent
        # admission.  Redaction and image placeholders are display-only:
        # applying either before AgentService's token admission can change
        # whether the project source fits compared with the live request.
        native_source_messages = (
            copy.deepcopy(provider_messages) if native_preview is not None else []
        )
        exact_provider_messages = copy.deepcopy(
            [
                {
                    key: value
                    for key, value in row.items()
                    if key
                    not in {
                        "_tldw_mixin_attempt",
                        NATIVE_MESSAGE_ID_KEY,
                        PERSISTED_MESSAGE_ID_KEY,
                        PERSISTED_CONVERSATION_ID_KEY,
                    }
                }
                for row in provider_messages
            ]
        )

        provider_messages = [
            {
                key: value
                for key, value in row.items()
                if key
                not in {
                    "_tldw_mixin_attempt",
                    NATIVE_MESSAGE_ID_KEY,
                    PERSISTED_MESSAGE_ID_KEY,
                    PERSISTED_CONVERSATION_ID_KEY,
                    MEMORY_OWNER_KEY,
                }
            }
            for row in provider_messages
        ]

        personal_context_snapshot = _empty_profile_context_snapshot()
        if dispatch_eligible:
            personal_context_snapshot = await self._build_personal_context_snapshot(
                session,
                exact_provider_messages,
                provider_selection=provider_selection,
                turn_configuration=turn_context,
                turn_skill_bindings=skill_bindings,
                turn_bundle_block=skill_bundle_block,
                **(
                    {
                        "profile_selection_sink": lambda *args: (
                            profile_selections.append(args)
                        )
                    }
                    if profile_selection_sink is not None
                    else {}
                ),
            )
        if personal_context_snapshot.serialized_block:
            provider_messages = copy.deepcopy(provider_messages)
            if (
                provider_messages
                and provider_messages[0].get("role") == ConsoleMessageRole.SYSTEM.value
                and isinstance(provider_messages[0].get("content"), str)
            ):
                provider_messages[0]["content"] = append_personal_context(
                    provider_messages[0]["content"],
                    personal_context_snapshot.serialized_block,
                )
            else:
                provider_messages.insert(
                    0,
                    {
                        "role": ConsoleMessageRole.SYSTEM.value,
                        "content": personal_context_snapshot.serialized_block,
                    },
                )

        if native_preview is not None and personal_context_snapshot.serialized_block:
            if (
                native_source_messages
                and native_source_messages[0].get("role") == "system"
            ):
                native_source_messages[0]["content"] = append_personal_context(
                    str(native_source_messages[0].get("content", "")),
                    personal_context_snapshot.serialized_block,
                )
            else:
                native_source_messages.insert(
                    0,
                    {
                        "role": "system",
                        "content": personal_context_snapshot.serialized_block,
                    },
                )
        native_accounting = None
        native_unavailable = None
        if native_preview is not None:
            resolution = await self.provider_gateway.resolve_for_send(
                provider_selection
            )
            await self._refresh_native_continuation_identity(
                session_id, resolution, has_prefill=True
            )
            continuation_sidecar, continuation_target = (
                self._provider_continuation_history_for_resolution(
                    session_id, resolution
                )
            )
            native_payload = {"messages": native_source_messages, "tools": []}
            if dispatch_eligible:
                from tldw_chatbook.Backup_Recovery.participants import (
                    run_finite_local_worker,
                )

                preview_request = await asyncio.to_thread(
                    run_finite_local_worker,
                    self._native_agent_preview_request,
                    session_id=session_id,
                    resolution=resolution,
                    messages=native_source_messages,
                    turn_context=turn_context,
                    skill_bindings=skill_bindings,
                    skill_bundle_block=skill_bundle_block,
                )
                if preview_request is None:
                    native_payload = None
                    native_unavailable = (
                        "Exact native input requires live runtime admission."
                    )
                else:
                    native_payload = preview_request[0]
            if native_payload is not None:
                native_prepared = self.provider_gateway.prepare_chat_request(
                    resolution,
                    native_payload["messages"],
                    tools=native_payload.get("tools", []),
                    reasoning_prefill=native_preview,
                    response_prefill=prefill,
                    continuation_sidecar=continuation_sidecar,
                    continuation_target=continuation_target,
                    continuation_owner_key=NATIVE_MESSAGE_ID_KEY
                    if continuation_sidecar
                    else None,
                    thinking_sidecar=self._provider_thinking_sidecar_for_session(
                        session_id
                    ),
                    thinking_policy=normalize_thinking_history_policy(
                        session.thinking_history_policy if session is not None else None
                    ),
                    thinking_owner_key=NATIVE_MESSAGE_ID_KEY,
                )
                native_accounting = native_prepared.accounting.total_input_tokens
                del native_prepared
            del native_payload

        # Replace image data with placeholders for the preview, including historical images.
        provider_messages = self._replace_image_data_with_placeholders(
            provider_messages
        )

        # Gather native tool schemas and MCP note.
        tools_info = self._build_tools_info_for_snapshot()

        # Redact secrets before returning.
        redacted_messages = self._redact_secrets(provider_messages)
        # task-548: derive the duplicated `system` field from the payload's
        # complete leading system block. App-owned memory is a separate
        # leading system row, so selecting only row zero would make this
        # preview disagree with the single-preamble dispatch artifact.
        preview_system_end = 0
        while (
            preview_system_end < len(provider_messages)
            and provider_messages[preview_system_end].get("role")
            == ConsoleMessageRole.SYSTEM.value
        ):
            preview_system_end += 1
        leading_system: list[dict[str, Any]] = (
            provider_messages[:preview_system_end]
            if preview_system_end
            else self._leading_system_message(
                session_id=session_id, turn_context=turn_context
            )
        )
        redacted_system = self._redact_secrets(leading_system)

        # Deep-copy messages so the snapshot is independent of the store.
        copied_messages = context_transcript()

        next_send_payload: dict[str, Any] = {
            "model": (
                provider_selection.explicit_model or provider_selection.configured_model
            ),
            "messages": redacted_messages,
            # `system` is intentionally duplicated from the leading system
            # message in `messages` so the preview viewer can show the
            # effective system prompt at a glance without scanning the
            # message list.  It is the same redacted value.
            "system": redacted_system,
            "staged_sources": staged_sources_list,
            "tools": tools_info,
            "mix_ins": [
                {
                    "name": item.name,
                    "placement": item.definition.placement,
                    "version": item.record_version,
                }
                for item in mixins.items
            ],
        }
        if native_preview is not None:
            next_send_payload["reasoning_prefill"] = {
                "source": native_preview.source,
                "input_tokens": native_accounting,
                "preview_only": True,
                "unavailable": native_unavailable,
            }
        if prefill:
            # Text mirrors the redacted trailing assistant turn so the
            # indicator can never leak what the messages list redacted.
            next_send_payload["response_prefill"] = {
                "source": "one-shot" if prefill_from_one_shot else "pinned",
                "text": self._redact_secrets([{"content": prefill}])[0]["content"],
                "agent_loop_bypassed": not dispatch_eligible,
            }
        preview = None
        if dispatch_eligible:
            preview = await self._build_project_instruction_preview_for_session(
                session_id,
                next_send_payload,
                exact_provider_messages,
                provider_selection=provider_selection,
                turn_skill_bindings=skill_bindings,
                turn_bundle_block=skill_bundle_block,
                personal_context_snapshot=personal_context_snapshot,
            )
        if preview is not None:
            next_send_payload = preview.next_send_payload
        if not preview_current():
            return ConsoleContextSnapshot(current_messages=[], next_send_payload={})
        for selection in profile_selections:
            try:
                profile_selection_sink(*selection)
            except Exception:  # noqa: BLE001, S110 - diagnostics cannot change the model block.
                pass
        return ConsoleContextSnapshot(
            current_messages=copied_messages,
            next_send_payload=next_send_payload,
            project_instruction_preview=preview,
            personal_context_snapshot=personal_context_snapshot,
        )
    except Exception as exc:
        if not preview_current():
            return ConsoleContextSnapshot(current_messages=[], next_send_payload={})
        from .console_prompt_mixins import (
            MixinPreferenceConflictError,
            MixinSnapshotUnavailableError,
            MixinSourceChangedError,
        )

        expected_mixin_failure = isinstance(
            exc,
            (
                MixinPreferenceConflictError,
                MixinSnapshotUnavailableError,
                MixinSourceChangedError,
            ),
        )
        report_failure(session_id, expected_mixin_failure)
        # Preserve whatever was assembled before the failure so the viewer
        # still sees the transcript-derived payload and effective system
        # prompt rather than an empty placeholder. A failure inside the
        # annotate->strip window leaves the private id-threading key on the
        # assembled rows, so strip it here too (Qodo, PR #860).
        degraded_messages = self._replace_image_data_with_placeholders(
            self._redact_secrets(
                [
                    {k: v for k, v in row.items() if k != NATIVE_MESSAGE_ID_KEY}
                    for row in provider_messages
                ]
            )
        )
        degraded_system = self._redact_secrets(
            self._leading_system_message(
                session_id=session_id, turn_context=turn_context
            )
        )
        return ConsoleContextSnapshot(
            current_messages=context_transcript(),
            next_send_payload={
                "model": (
                    provider_selection.explicit_model
                    or provider_selection.configured_model
                ),
                "messages": degraded_messages,
                "system": degraded_system,
                "staged_sources": staged_sources_list,
                "tools": {
                    "native_schemas": [],
                    "mcp_note": None,
                    "preview_note": (
                        "Mix-ins unavailable. Disable or remove unavailable selections, or refresh and retry Preview."
                        if expected_mixin_failure
                        else "Preview unavailable due to an internal error."
                    ),
                },
                "error": (
                    "Mix-ins unavailable; draft kept."
                    if expected_mixin_failure
                    else f"Failed to build context snapshot: {exc}"
                ),
            },
            personal_context_snapshot=_empty_profile_context_snapshot(),
        )
