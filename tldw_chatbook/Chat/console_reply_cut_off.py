"""What the Console says when a reply cut off inside a tool call stops a run.

TASK-48402 review round 13. The runtime marks such a run
(``RunTerminationReason.REPLY_CUT_OFF``) and records a neutral summary for the
model and the run log. This adds the advice, which depends on who caps the
reply: Max tokens alone, or Max tokens and an automatic-work policy's per-call
cap (``AutomaticWorkContext.output_cap`` sends the lower of the two).
"""

from __future__ import annotations

from typing import Any

from .console_context_budget_copy import MAX_TOKENS_SETTING
from .provider_catalog import provider_display_name

#: Each automatic-work policy's per-call output cap, as Settings names it
#: (``settings_goal_policy`` / ``settings_workflow_policy``). Fleet wakes have
#: no Settings field; their cap is read from config.
_AUTOMATIC_CAPS = {
    "goal_iteration": (
        "a goal run",
        "Maximum output tokens per call in Settings (F4) ▸ Console Behavior ▸ "
        "Goal runs",
    ),
    "workflow_phase": (
        "a workflow run",
        "Maximum output tokens per call in Settings (F4) ▸ Console Behavior ▸ "
        "Workflow runs",
    ),
    "fleet_wake": (
        "an automatic run",
        "max_autowake_output_tokens in the [agents] section of config.toml",
    ),
}


def cut_off_reply_reason(outcome: Any, resolution: Any = None) -> str:
    """Return the Console's reason for a run a cut-off reply stopped, else ''.

    Args:
        outcome: The run's ``RunOutcome``.
        resolution: The run's provider resolution, for the provider and model
            names the status bar shows.

    Returns:
        The reason, without the "Agent run stuck: " lead-in or a closing period.
    """
    from tldw_chatbook.Agents.agent_models import RunTerminationReason
    from tldw_chatbook.Agents.automatic_work_runtime import current_automatic_work

    reason = getattr(outcome, "termination_reason", None)
    if reason is not RunTerminationReason.REPLY_CUT_OFF:
        return ""
    provider = str(getattr(resolution, "provider", "") or "")
    model = str(getattr(resolution, "model", "") or "")
    name = provider_display_name(provider, _app_config())  # as the status bar
    source = " · ".join(filter(None, (name, model)))
    head = (
        f"The reply from {source or 'the model'} stopped partway through a tool "
        "call, probably because it hit the reply limit"
    )
    automatic = current_automatic_work()
    if automatic is None:
        return (
            f"{head} (Max tokens), so the call did not run. Ask for smaller "
            f"steps, or raise {MAX_TOKENS_SETTING}"
        )
    run, cap = _AUTOMATIC_CAPS[_policy_kind(automatic)]
    return (
        f"{head}, so the call did not run. In {run} each reply is capped by "
        f"{MAX_TOKENS_SETTING} and by {cap}: ask for smaller steps, or raise "
        "the lower one"
    )


def _app_config() -> Any:
    """The settings that name a Settings ▸ Providers endpoint, or None."""
    try:
        from tldw_chatbook.config import load_settings

        return load_settings()
    except Exception:  # noqa: BLE001 -- the row then names the endpoint's id
        return None


def _policy_kind(automatic: Any) -> str:
    """The policy whose cap applies: the chain root's, else the attempt's."""
    try:
        kind = automatic.policy_kind()
    except Exception:  # noqa: BLE001 -- advice only; the attempt still names it
        kind = automatic.attempt_kind
    return kind if kind in _AUTOMATIC_CAPS else "fleet_wake"
