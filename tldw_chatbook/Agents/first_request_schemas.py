"""Pure runtime-schema construction for the first-request disclosure planner."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

from .agent_models import (
    AGENT_KIND_PRIMARY,
    AGENT_KIND_SUBAGENT,
    FIND_TOOLS_NAME,
    FORK_CHAT_TOOL_NAME,
    INSTALL_SKILL_TOOL_NAME,
    LIST_PEER_AGENTS_TOOL_NAME,
    LOAD_TOOLS_NAME,
    MESSAGE_TOOL_NAMES,
    NEW_CHAT_TOOL_NAME,
    PREPARE_MANAGED_SKILL_PROMOTION_TOOL_NAME,
    PROPOSE_NEW_SKILL_TOOL_NAME,
    READ_AGENT_MESSAGES_TOOL_NAME,
    REPORT_TO_SUPERVISOR_TOOL_NAME,
    RUN_SKILL_SCRIPT_TOOL_NAME,
    SEND_TO_PEER_TOOL_NAME,
    SKILL_FILE_TOOL_NAME,
    SPAWN_TOOL_NAME,
    AgentConfig,
    AgentDefinition,
    FirstRequestSchemaPlan,
    ToolSchema,
)
from .tool_catalog import (
    CHECK_AGENTS_SCHEMA,
    WAIT_AGENTS_SCHEMA,
    SEND_TO_AGENT_SCHEMA,
    FORK_CHAT_TOOL_SCHEMA,
    NEW_CHAT_TOOL_SCHEMA,
    INSTALL_SKILL_TOOL_SCHEMA,
    PREPARE_MANAGED_SKILL_PROMOTION_TOOL_SCHEMA,
    PROPOSE_NEW_SKILL_TOOL_SCHEMA,
    SKILL_FILE_TOOL_SCHEMA,
    RUN_SKILL_SCRIPT_TOOL_SCHEMA,
    SEARCH_RUN_LOG_TOOL_SCHEMA,
    RUN_LOG_STATS_TOOL_SCHEMA,
    RUN_LOG_SLICE_TOOL_SCHEMA,
    LOAD_TOOLS_SCHEMA,
    build_chat_create_schema,
    build_find_tools_schema,
    build_spawn_schema,
)


def build_runtime_schema_plan(
    active: tuple[ToolSchema, ...],
    offer_find_load: bool,
    system_prompt: str,
    *,
    config: AgentConfig,
    agent_definitions: tuple[AgentDefinition, ...] | None,
    fleet_max_live: int | None,
    agent_kind: str,
    fleet_active: bool,
    progress_available: bool,
    reporting_available: bool,
    peers_available: bool,
    worktree_merge_enabled: bool,
    spawn_override_enabled: bool,
    spawn_override_targets: tuple[tuple[str, tuple[str, ...]], ...],
    skill_file_enabled: bool,
    install_skill_enabled: bool,
    managed_skill_promotion_enabled: bool,
    run_skill_script_enabled: bool,
    fork_chat_enabled: bool,
    new_chat_enabled: bool,
    run_log_active: bool,
    deferred_names: Callable[[], tuple[str, ...]],
    review_spawn_enabled: bool = False,
    propose_new_skill_enabled: bool = False,
) -> FirstRequestSchemaPlan:
    """Compose only runtime schemas enabled for this run and agent kind."""
    disabled_runtime = config.disabled_runtime_tools - {
        FIND_TOOLS_NAME,
        LOAD_TOOLS_NAME,
    }
    runtime: list[ToolSchema] = []
    if config.budget.max_subagents > 0 and SPAWN_TOOL_NAME not in disabled_runtime:
        # ADR-344 Task 7: provider/model override args appear ONLY when
        # the operator opted in; the enumerated targets let the master
        # pick a VALID one. With no definitions and the gate closed,
        # build_spawn_schema returns SPAWN_TOOL_SCHEMA itself -- the
        # pre-ADR-344 payload stays byte-identical.
        runtime.append(
            build_spawn_schema(
                agent_definitions or (),
                override_enabled=spawn_override_enabled,
                override_targets=spawn_override_targets,
            )
        )
    if runtime and review_spawn_enabled:
        from .tool_catalog import review_spawn_schema

        runtime[0] = review_spawn_schema(runtime[0])
    if fleet_active and agent_kind == AGENT_KIND_PRIMARY:
        for schema in (WAIT_AGENTS_SCHEMA, CHECK_AGENTS_SCHEMA, SEND_TO_AGENT_SCHEMA):
            if schema.name not in disabled_runtime:
                runtime.append(schema)
        if worktree_merge_enabled:
            from .tool_catalog import (
                DISCARD_AGENT_WORKTREE_SCHEMA,
                MERGE_AGENT_WORKTREE_SCHEMA,
            )

            for schema in (MERGE_AGENT_WORKTREE_SCHEMA, DISCARD_AGENT_WORKTREE_SCHEMA):
                if schema.name not in disabled_runtime:
                    runtime.append(schema)
    if (
        progress_available
        and agent_kind == AGENT_KIND_PRIMARY
        and READ_AGENT_MESSAGES_TOOL_NAME not in disabled_runtime
    ):
        from .fleet_message_tools import (
            READ_AGENT_MESSAGES_SCHEMA,
            READ_INSTRUCTIONS,
        )

        runtime.append(READ_AGENT_MESSAGES_SCHEMA)
        if READ_INSTRUCTIONS not in system_prompt:
            system_prompt += "\n\n" + READ_INSTRUCTIONS
    if (
        reporting_available
        and agent_kind == AGENT_KIND_SUBAGENT
        and REPORT_TO_SUPERVISOR_TOOL_NAME not in disabled_runtime
    ):
        from .fleet_message_tools import (
            REPORT_TO_SUPERVISOR_SCHEMA,
            REPORT_INSTRUCTIONS,
        )

        runtime.append(REPORT_TO_SUPERVISOR_SCHEMA)
        if REPORT_INSTRUCTIONS not in system_prompt:
            system_prompt += "\n\n" + REPORT_INSTRUCTIONS
    if peers_available and agent_kind == AGENT_KIND_SUBAGENT:
        from .fleet_message_tools import (
            LIST_PEER_AGENTS_SCHEMA,
            PEER_INSTRUCTIONS,
            SEND_TO_PEER_SCHEMA,
        )

        peer_schemas = tuple(
            schema
            for schema in (LIST_PEER_AGENTS_SCHEMA, SEND_TO_PEER_SCHEMA)
            if schema.name not in disabled_runtime
        )
        if peer_schemas:
            runtime.extend(peer_schemas)
            if PEER_INSTRUCTIONS not in system_prompt:
                system_prompt += "\n\n" + PEER_INSTRUCTIONS
    if offer_find_load:
        # TASK-26007: the deferred surface NAMES what exists -- the
        # model must never conclude a present capability is absent.
        runtime.extend(
            (
                build_find_tools_schema(deferred_names()),
                LOAD_TOOLS_SCHEMA,
            )
        )
    if skill_file_enabled and SKILL_FILE_TOOL_NAME not in disabled_runtime:
        runtime.append(SKILL_FILE_TOOL_SCHEMA)
    if (
        install_skill_enabled
        and agent_kind == AGENT_KIND_PRIMARY
        and INSTALL_SKILL_TOOL_NAME not in disabled_runtime
    ):
        runtime.append(INSTALL_SKILL_TOOL_SCHEMA)
    if (
        managed_skill_promotion_enabled
        and agent_kind == AGENT_KIND_PRIMARY
        and PREPARE_MANAGED_SKILL_PROMOTION_TOOL_NAME not in disabled_runtime
    ):
        runtime.append(PREPARE_MANAGED_SKILL_PROMOTION_TOOL_SCHEMA)
    if (
        propose_new_skill_enabled
        and agent_kind == AGENT_KIND_PRIMARY
        and PROPOSE_NEW_SKILL_TOOL_NAME not in disabled_runtime
    ):
        runtime.append(PROPOSE_NEW_SKILL_TOOL_SCHEMA)
    if run_skill_script_enabled and RUN_SKILL_SCRIPT_TOOL_NAME not in disabled_runtime:
        runtime.append(RUN_SKILL_SCRIPT_TOOL_SCHEMA)
    if fork_chat_enabled and FORK_CHAT_TOOL_NAME not in disabled_runtime:
        # TASK-32874: the DISCLOSED schema is built per run (preset
        # roster + gated override args, ADR-344 pattern); the static
        # constant remains only as the nothing-to-add identity base.
        # TASK-32531: disclosed to sub-agents too (children are scoped
        # to the parent conversation; confirm still gates every call).
        runtime.append(
            build_chat_create_schema(
                FORK_CHAT_TOOL_SCHEMA,
                agent_definitions or (),
                override_enabled=spawn_override_enabled,
                override_targets=spawn_override_targets,
            )
        )
    if new_chat_enabled and NEW_CHAT_TOOL_NAME not in disabled_runtime:
        runtime.append(
            build_chat_create_schema(
                NEW_CHAT_TOOL_SCHEMA,
                agent_definitions or (),
                override_enabled=spawn_override_enabled,
                override_targets=spawn_override_targets,
            )
        )
    run_log_schemas = tuple(
        schema
        for schema in (
            SEARCH_RUN_LOG_TOOL_SCHEMA,
            RUN_LOG_STATS_TOOL_SCHEMA,
            RUN_LOG_SLICE_TOOL_SCHEMA,
        )
        if schema.name not in disabled_runtime
    )
    log_active = bool(
        agent_kind == AGENT_KIND_PRIMARY
        and run_log_active
        and run_log_schemas
        and (runtime or active)
    )
    if log_active:
        runtime.extend(run_log_schemas)
    return FirstRequestSchemaPlan(
        active_schemas=active,
        runtime_schemas=tuple(runtime),
        offer_find_load=offer_find_load,
        log_active=log_active,
        system_prompt=system_prompt,
        agent_definitions=agent_definitions,
        fleet_max_live=fleet_max_live,
    )


def build_compact_schema_plan(
    no_tools: FirstRequestSchemaPlan,
    discovery: FirstRequestSchemaPlan,
    *,
    context_limit: int,
    response_reserve_tokens: int,
    progress_available: bool,
    reporting_available: bool,
    peers_available: bool,
    agent_kind: str,
) -> FirstRequestSchemaPlan:
    """Keep discovery and already-gated progress under the same input ceiling."""
    # ADR-253: optional runtime schemas must not crowd out a usable
    # catalog. Keep the caller's session prompt and only the discovery
    # and already-gated progress surface, then cost the whole request.
    from .fleet_message_tools import (
        PEER_INSTRUCTIONS,
        READ_INSTRUCTIONS,
        REPORT_INSTRUCTIONS,
    )

    compact_names = MESSAGE_TOOL_NAMES | {FIND_TOOLS_NAME, LOAD_TOOLS_NAME}
    compact_runtime = tuple(
        schema for schema in discovery.runtime_schemas if schema.name in compact_names
    )
    compact_schema_names = {schema.name for schema in compact_runtime}
    compact_prompt = (
        no_tools.system_prompt
        + "\n\nUse find_tools to discover available tools, then call load_tools "
        "alone with ids for every tool to retain before calling those tools."
    )
    for enabled, instruction in (
        (
            progress_available
            and agent_kind == AGENT_KIND_PRIMARY
            and READ_AGENT_MESSAGES_TOOL_NAME in compact_schema_names,
            READ_INSTRUCTIONS,
        ),
        (
            reporting_available
            and agent_kind == AGENT_KIND_SUBAGENT
            and REPORT_TO_SUPERVISOR_TOOL_NAME in compact_schema_names,
            REPORT_INSTRUCTIONS,
        ),
        (
            peers_available
            and agent_kind == AGENT_KIND_SUBAGENT
            and bool(
                compact_schema_names
                & {LIST_PEER_AGENTS_TOOL_NAME, SEND_TO_PEER_TOOL_NAME}
            ),
            PEER_INSTRUCTIONS,
        ),
    ):
        if enabled and instruction not in compact_prompt:
            compact_prompt += "\n\n" + instruction
    return dataclasses.replace(
        no_tools,
        runtime_schemas=compact_runtime,
        offer_find_load=True,
        system_prompt=compact_prompt,
        schema_input_budget_tokens=context_limit - response_reserve_tokens,
    )


def build_light_fallback_plan(
    active: tuple[ToolSchema, ...],
    system_prompt: str,
    *,
    context_limit: int,
    response_reserve_tokens: int,
) -> FirstRequestSchemaPlan:
    """Full mode's last rung: the light set, runtime-free and frozen.

    TASK-34100.5.3.1 (ADR-104, 2026-12-11 amendment). Built with every runtime
    flag off -- no sub-agent, fleet, skill, chat, run-log, discovery or progress
    schema, no definitions, a fleet of one -- because the full-mode runtime
    flags would disclose tools this rung's budget never counted. Like a compact
    plan it keeps its input ceiling, so no late progress schema joins it.

    Args:
        active: The light tools, disclosed directly.
        system_prompt: The light surface's direct prompt.
        context_limit: The planning window the rung was admitted against.
        response_reserve_tokens: The reply reserve within that window.

    Returns:
        The rung's plan, marked ``light_fallback``.
    """
    return FirstRequestSchemaPlan(
        active_schemas=active,
        runtime_schemas=(),
        offer_find_load=False,
        log_active=False,
        system_prompt=system_prompt,
        agent_definitions=(),
        fleet_max_live=1,
        schema_input_budget_tokens=context_limit - response_reserve_tokens,
        light_fallback=True,
    )


def apply_late_progress_schemas(
    runtime_schemas: tuple[ToolSchema, ...] | list[ToolSchema],
    config: AgentConfig,
    *,
    late_progress: bool,
    progress_sender: Any | None,
    peer_messenger: Any | None,
    progress_inbox: Any | None,
) -> tuple[list[ToolSchema], AgentConfig]:
    """Append late-bound progress, peer, and inbox schemas unless disabled."""
    schemas = list(runtime_schemas)
    if not late_progress:
        return schemas, config
    disabled_runtime = config.disabled_runtime_tools - {
        FIND_TOOLS_NAME,
        LOAD_TOOLS_NAME,
    }
    if (
        progress_sender is not None
        and REPORT_TO_SUPERVISOR_TOOL_NAME not in disabled_runtime
    ):
        from .fleet_message_tools import (
            REPORT_INSTRUCTIONS,
            REPORT_TO_SUPERVISOR_SCHEMA,
        )

        if REPORT_TO_SUPERVISOR_SCHEMA not in schemas:
            schemas.append(REPORT_TO_SUPERVISOR_SCHEMA)
        if REPORT_INSTRUCTIONS not in config.system_prompt:
            config = dataclasses.replace(
                config,
                system_prompt=config.system_prompt + "\n\n" + REPORT_INSTRUCTIONS,
            )
    if peer_messenger is not None:
        from .fleet_message_tools import (
            LIST_PEER_AGENTS_SCHEMA,
            PEER_INSTRUCTIONS,
            SEND_TO_PEER_SCHEMA,
        )

        added_peer = False
        for peer_schema in (LIST_PEER_AGENTS_SCHEMA, SEND_TO_PEER_SCHEMA):
            if peer_schema.name in disabled_runtime:
                continue
            added_peer = True
            if peer_schema not in schemas:
                schemas.append(peer_schema)
        if added_peer and PEER_INSTRUCTIONS not in config.system_prompt:
            config = dataclasses.replace(
                config,
                system_prompt=config.system_prompt + "\n\n" + PEER_INSTRUCTIONS,
            )
    if (
        progress_inbox is not None
        and READ_AGENT_MESSAGES_TOOL_NAME not in disabled_runtime
    ):
        from .fleet_message_tools import offer_progress_reader

        config = offer_progress_reader(config, schemas)
    return schemas, config
