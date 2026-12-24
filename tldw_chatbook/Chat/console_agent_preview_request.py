"""Build a disposable Console agent request for the Context preview."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager as ContextManager
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .console_agent_bridge import (
        InstructionSnapshot,
        ProfileContextSnapshot,
        StartupInstructionCandidate,
    )


def _build_project_instruction_preview_request(
    self,
    *,
    candidate: StartupInstructionCandidate | None,
    session_id: str,
    resolution: Any,
    fallback_model: str,
    native_tools_enabled: bool | None = None,
    session_system_prompt: str,
    agent_messages: list[dict],
    mcp_provider: Any | None = None,
    builtin_gate: Any | None = None,
    local_provider: Any | None = None,
    virtual_cli_provider: Any | None = None,
    raw_shell_provider: Any | None = None,
    calendar_provider: Any | None = None,
    scratch_root: Path | None = None,
    scratch_lease: Callable[[], ContextManager[Path]] | None = None,
    turn_skill_bindings: tuple[str, ...] = (),
    turn_bundle_block: str = "",
    skills_context: Mapping[str, Any] | None = None,
    fork_chat_enabled: bool = False,
    new_chat_enabled: bool = False,
    request_skill_install_enabled: bool = False,
    request_skill_script_enabled: bool = False,
    worktree_merge_enabled: bool = False,
    persona_policy_rules: tuple[Mapping[str, Any], ...] | None = None,
    profile_context_service: Any | None = None,
    profile_provider: Any | None = None,
    personal_context_snapshot: ProfileContextSnapshot | None = None,
) -> tuple[dict[str, Any], InstructionSnapshot | None] | None:
    """Build a disposable first request; None candidate omits project guidance.

    Return None when runtime-only run-log inputs cannot be established.
    Captured native_tools_enabled overrides the mutable bridge default.
    """
    from . import console_agent_bridge as host

    context: Mapping[str, Any] = skills_context or {}
    if self._skills_service is not None and skills_context is None:
        context = host.asyncio.run(self._skills_service.get_context(mode="local"))
    workspace_id = None
    ephemeral = False
    if self._store is not None:
        try:
            workspace_id = self._store.session_workspace_id(session_id)
        except KeyError:
            pass
        try:
            ephemeral = self._store.session_is_ephemeral(session_id)
        except KeyError:
            pass
    native_tools = (
        native_tools_enabled
        if native_tools_enabled is not None
        else (
            True
            if self._native_tools_enabled is None
            else bool(self._native_tools_enabled())
        )
    )
    script_tool_enabled = False
    if self._skills_service is not None and request_skill_script_enabled:
        from tldw_chatbook.Skills_Interop.skill_script_runner import (
            sandbox_supported,
        )

        script_tool_enabled = sandbox_supported()
    run_budget = host.workspace_run_budget(workspace_id)
    runtime_definitions, fleet_max_live = host._console_first_request_runtime_context(
        self._db, run_budget
    )
    light_surface = self.light_surface_for(turn_skill_bindings, session_id=session_id)
    plan = host.build_console_first_request_plan(
        shared_registry=self._registry,
        shared_allowed_tools=self._allowed_tools,
        context=context,
        skills_present=self._skills_service is not None,
        mcp_provider=mcp_provider,
        builtin_gate=builtin_gate,
        local_provider=local_provider,
        virtual_cli_provider=virtual_cli_provider,
        raw_shell_provider=raw_shell_provider,
        calendar_provider=calendar_provider,
        library_provider=None,
        library_authority=None,
        profile_provider=profile_provider,
        workspace_id=workspace_id,
        ephemeral=ephemeral,
        diff_sink=None,
        scratch_root=scratch_root,
        scratch_lease=scratch_lease,
        resolution=resolution,
        fallback_model=fallback_model,
        session_system_prompt=session_system_prompt,
        native_tools=native_tools,
        turn_skill_bindings=turn_skill_bindings,
        turn_bundle_block=turn_bundle_block,
        install_skill_enabled=bool(
            self._skills_service is not None and request_skill_install_enabled
        ),
        run_skill_script_enabled=script_tool_enabled,
        fork_chat_enabled=fork_chat_enabled,
        new_chat_enabled=new_chat_enabled,
        worktree_merge_enabled=worktree_merge_enabled,
        agent_messages=agent_messages,
        agent_definitions=runtime_definitions,
        fleet_max_live=fleet_max_live,
        run_budget=run_budget,
        persona_policy_rules=persona_policy_rules,
        profile_context_service=profile_context_service,
        personal_context_snapshot=personal_context_snapshot,
        progress_inbox_exists=self._send_binds_progress_inbox(session_id, ephemeral),
        light_surface=light_surface,
        session_disabled_tools=self.session_disabled_tools(session_id),
    )
    if plan.run_log.requested:
        # A disposable preview cannot bind a real run-log writer, so it
        # cannot know whether live first-request history/log tools are
        # admissible. The controller turns this content-free sentinel
        # into an explicit unavailable preview rather than guessing.
        return None

    def no_provider_call(**_kwargs):
        raise RuntimeError("preview must not call the provider")

    service = host.AgentService(
        self._db,
        plan.registry,
        chat_call=no_provider_call,
        run_log_request_plan=plan.run_log,
    )
    from tldw_chatbook.Agents.fleet_message_tools import (
        offer_progress_reader,
        takes_late_progress,
    )

    config, runtime_schemas = plan.config, list(plan.schemas.runtime_schemas)
    if (
        host._run_opens_fleet(plan.schemas, light_surface)
        and takes_late_progress(
            runtime_schemas,
            plan.schemas.active_schemas,
            plan.schemas.schema_input_budget_tokens,
        )
        and host.agent_models_constants.READ_AGENT_MESSAGES_TOOL_NAME
        not in config.disabled_runtime_tools
    ):
        # As the run itself: a temporary chat's inbox opens after it plans.
        config = offer_progress_reader(config, runtime_schemas)
    request_options = {
        "config": config,
        "api_endpoint": plan.api_endpoint,
        "runtime_schemas": runtime_schemas,
        "messages": list(plan.messages),
        "active_schemas": plan.schemas.active_schemas,
        "log_active": False,
    }
    if candidate is None:
        request = service._build_model_request(**request_options)
        snapshot = None
    else:
        request, snapshot = service.build_project_instruction_request(
            candidate=candidate,
            input_budget_tokens=plan.schemas.schema_input_budget_tokens,
            **request_options,
        )
    payload: dict[str, Any] = {
        "model": plan.config.model,
        "messages": [dict(message) for message in request.messages],
    }
    if request.tools:
        payload["tools"] = [dict(tool) for tool in request.tools]
    return payload, snapshot
