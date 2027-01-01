"""Bounded ordinary-log representation of agent terminal steps."""

import json
from collections.abc import Iterable, Sequence

from loguru import logger

from .agent_models import (
    AGENT_KIND_PRIMARY,
    MESSAGE_TOOL_NAMES,
    AgentConfig,
    AgentStep,
    ModelTurn,
    ToolCall,
)


def model_record_text(
    turn: ModelTurn,
    calls: Sequence[ToolCall],
    *,
    protect_arguments: bool,
    ephemeral: bool,
) -> tuple[str, str]:
    """Project the durable model log and step summary without leaking tool arguments."""
    if any(call.name in MESSAGE_TOOL_NAMES for call in calls):
        content = summary = "progress_tool_call"
    elif protect_arguments:
        # A fence can repeat raw arguments in turn.text. Honor the catalog's
        # opt-in even when the projected arguments happen to be identical.
        content = summary = "; ".join(
            f"Tool call recorded: {call.name}" for call in calls
        )
    else:
        content, summary = turn.text, turn.text[:200]
    if ephemeral:
        summary = "Ephemeral tool continuation is non-resumable."
    return content, summary


def workspace_tool_notice(config: AgentConfig, turn: ModelTurn, proposed: bool) -> str:
    """Explain a text-only vLLM workspace turn without inferring intent."""
    if (
        not proposed
        and config.workspace_tools_offered
        and turn.tool_protocol == "fenced"
        and (config.execution_provider or config.provider or "").lower()
        in {"vllm", "local_vllm"}
    ):
        return (
            "No tools ran. For workspace access, check the vLLM parser and "
            "Native tool support for this endpoint and model in Settings."
        )
    return ""


def log_agent_steps(steps: Iterable[AgentStep], run_id: str) -> None:
    """Log step metadata without copying arguments or result bodies."""
    for step in steps:
        logger.info(
            "agent run step kind={} tool={:.128} outcome={} run={}",
            step.kind,
            json.dumps(step.tool_name),
            step.tool_outcome,
            run_id,
            agent_kind=AGENT_KIND_PRIMARY,
            step_kind=step.kind,
            tool_name=step.tool_name,
            summary=step.summary,
            step_index=step.index,
        )
