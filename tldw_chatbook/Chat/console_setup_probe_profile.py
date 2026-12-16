"""The turn-scoped probe profile for setup's test message (TASK-34100.28 AC#3).

A setup probe is one real Console turn sent with a narrowed copy of its
session's own ``ConsoleTurnConfigurationSnapshot``. Nothing here is written to
the session, the conversation or config: the snapshot lives for one
``submit_draft`` call, so the session's next normal turn uses its own
settings again.

API (consumed by ``console_setup_probe.py`` and TASK-34100.29):

* :func:`probe_reply_plan` -- the model-aware reply cap and reasoning fields,
  decided only by the ``model_capabilities`` predicates.
* :func:`probe_selection` -- a provider selection with the plan applied and
  ``PLAIN_CHAT_SYSTEM_PROMPT``; the prepare-only estimate resolves it.
* :func:`probe_configuration` -- the narrowed snapshot: agent runtime off (so
  zero tools and no tool-protocol prompt), Library auto-search never and
  assistant access blocked, no project authority, prompt mix-ins, skills,
  dictionaries, world info, persona rules or workspace roots, and
  :func:`probe_selection`. It carries :data:`PROBE_MARKER`.
* :func:`probe_wire_rows` / :func:`apply_probe_wire_rows` -- the provider
  rows a probe sends: the minimal system prompt and this turn's user row,
  nothing else. The controller applies them after every request transform,
  so no history, retrieved evidence, project or persona text, greeting or
  hook row can reach the wire even if an upstream feature adds one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

from tldw_chatbook.Agents.first_request_window import PLAIN_CHAT_SYSTEM_PROMPT
from tldw_chatbook.Provider_Contract.sampling_params import MIN_THINKING_BUDGET_TOKENS

#: ``tool_configuration`` key marking a snapshot as a setup probe's profile.
PROBE_MARKER = "setup_probe"
#: Reply cap for an ordinary model, or one whose thinking the probe turns off.
ORDINARY_REPLY_CAP = 256
#: Reply cap where thinking cannot be turned off: the provider's minimum
#: thinking budget plus the ordinary reply (D5: 1,024 + 256).
THINKING_REPLY_CAP = MIN_THINKING_BUDGET_TOKENS + ORDINARY_REPLY_CAP

_LLAMA_CPP_FAMILY = frozenset(
    {"llama_cpp", "local_llamacpp", "local_llamafile", "local_llm"}
)
#: Effort values from least to most reasoning (the values Console validates).
_EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh")

#: Wire names a provider may use, in a 400, for each field the probe sets
#: (``max_tokens`` is listed for diagnostics; it is never probe-only).
_WIRE_NAMES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "max_tokens": (
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
            "maxoutputtokens",
            "num_predict",
            "n_predict",
        ),
        "reasoning_effort": ("reasoning_effort", "reasoning", "effort"),
        "thinking_effort": ("thinking", "output_config", "effort"),
        "thinking_budget_tokens": (
            "budget_tokens",
            "thinking",
            "reasoning_budget_tokens",
        ),
    }
)


@dataclass(frozen=True, slots=True)
class ProbeReplyPlan:
    """The cap and reasoning fields one probe sends.

    Attributes:
        max_tokens: The reply cap.
        reasoning_effort: OpenAI-style effort, or ``None`` to send none.
        thinking_effort: Anthropic-style effort (``"off"`` turns it off).
        thinking_budget_tokens: Always ``None``: no probe pins a budget.
        thinks_anyway: True when the model reasons whatever the probe asks,
            so the cap includes the minimum thinking budget.
    """

    max_tokens: int = ORDINARY_REPLY_CAP
    reasoning_effort: str | None = None
    thinking_effort: str | None = None
    thinking_budget_tokens: int | None = None
    thinks_anyway: bool = False

    def changed_parameters(self, settings: Any) -> frozenset[str]:
        """Return the wire names of the reasoning fields this plan adds or changes.

        Coordinator ruling 2026-12-13, pending owner confirmation (code
        review, Minor 3): a parameter is probe-only only if an ordinary send
        does not carry it at all, or it is a reasoning field the probe adds
        or changes. Every ordinary send carries a reply cap, so the cap is
        never probe-only: a 400 naming it records readiness like any other.

        Args:
            settings: The session's own settings (or ``None``).

        Returns:
            Wire parameter names a 400 may name when only the probe set them.
        """
        names: set[str] = set()
        for field_name in (
            "reasoning_effort",
            "thinking_effort",
            "thinking_budget_tokens",
        ):
            probe_value = getattr(self, field_name)
            if probe_value is None:
                continue
            if probe_value != getattr(settings, field_name, None):
                names.update(_WIRE_NAMES[field_name])
        return frozenset(names)


def _provider_key(provider: str | None) -> str:
    return str(provider or "").strip().lower()


def probe_reply_plan(provider: str | None, model: str | None) -> ProbeReplyPlan:
    """Choose the probe's reply cap and reasoning fields for one model.

    Only ``model_capabilities`` predicates decide; no model list is kept here.

    Args:
        provider: The provider key.
        model: The model id.

    Returns:
        The plan: 256 tokens for an ordinary model or one whose thinking can
        be turned off; the lowest effort and the minimum thinking budget plus
        256 where thinking always runs.
    """
    from tldw_chatbook import model_capabilities as caps

    key = _provider_key(provider)
    model_id = str(model or "")
    if key == "anthropic":
        if caps.anthropic_model_rejects_disabled_thinking(model_id):
            # Thinking always runs: ask for the least, budget for it.
            return ProbeReplyPlan(
                max_tokens=THINKING_REPLY_CAP, thinking_effort="low", thinks_anyway=True
            )
        # "off" sends {"type": "disabled"} where omission would think, and
        # omits thinking elsewhere (LLM_API_Calls._anthropic_thinking_config).
        return ProbeReplyPlan(thinking_effort="off")
    if key == "openai" and caps.openai_model_rejects_sampling_params(model_id):
        # "low" is the lowest effort the reasoning families this predicate
        # admits share ("minimal" and "none" are family-specific); a family
        # with a higher floor says so (gpt-5.x-pro: "medium", review r2 V2-2).
        effort = caps.openai_model_minimum_reasoning_effort(model_id) or "low"
        return ProbeReplyPlan(
            max_tokens=THINKING_REPLY_CAP, reasoning_effort=effort, thinks_anyway=True
        )
    if key == "moonshot" and caps.moonshot_model_supports_reasoning_effort(model_id):
        return ProbeReplyPlan(
            max_tokens=THINKING_REPLY_CAP, reasoning_effort="low", thinks_anyway=True
        )
    if key == "zai" and caps.zai_model_supports_reasoning_effort(model_id):
        return ProbeReplyPlan(reasoning_effort="none")
    if key == "deepseek":
        thinks = caps.deepseek_model_thinks_by_default(model_id)
        return ProbeReplyPlan(
            max_tokens=THINKING_REPLY_CAP if thinks else ORDINARY_REPLY_CAP,
            reasoning_effort=(
                "none" if caps.deepseek_model_supports_reasoning_effort(model_id) else None
            ),
            thinks_anyway=thinks,
        )
    from .console_session_settings import reasoning_effort_hint_for_model

    hint = reasoning_effort_hint_for_model(model_id)
    always = caps.model_always_reasons(model_id)
    # A reasoning model behind another provider (OpenRouter, Groq), a local
    # engine whose handler takes no effort (Ollama), or a family whose
    # template always reasons: its thinking counts against the cap
    # (TASK-21515's empty completion; review round r1, F5; Z.ai's GLM, round
    # r2, R2-5; R1, QwQ, "Thinking" releases and Gemini 2.5, code review).
    # Each predicate normalizes a provider prefix; the hint names the
    # families whose chat template reasons (Qwen3, gpt-oss).
    reasons = (
        caps.openai_model_rejects_sampling_params(model_id)
        or caps.anthropic_model_thinks_by_default(model_id)
        or caps.deepseek_model_thinks_by_default(model_id)
        or caps.moonshot_model_returns_reasoning_content(model_id)
        or caps.zai_model_supports_reasoning_effort(model_id)
        or caps.google_model_thinks_inside_output_cap(model_id)
        or always
        or hint is not None
    )
    if key in _LLAMA_CPP_FAMILY and hint is not None and "none" in hint and not always:
        # Thinking off where the template takes "none" (Qwen3).
        return ProbeReplyPlan(reasoning_effort="none")
    if not reasons:
        return ProbeReplyPlan()
    # llama.cpp hands an effort to the chat template: send the lowest one it
    # consumes, never "none" for a family that reasons anyway (review round
    # r2, R2-3: gpt-oss). Elsewhere no effort is sent.
    efforts = (hint or frozenset()) - {"none"} if key in _LLAMA_CPP_FAMILY else ()
    return ProbeReplyPlan(
        max_tokens=THINKING_REPLY_CAP,
        reasoning_effort=_lowest_effort(efforts) if efforts else None,
        thinks_anyway=True,
    )


def _lowest_effort(values: frozenset[str] | set[str]) -> str:
    """The least reasoning of ``values`` (an unknown value sorts last)."""
    return min(
        sorted(values),
        key=lambda value: (
            _EFFORT_ORDER.index(value) if value in _EFFORT_ORDER else len(_EFFORT_ORDER)
        ),
    )


def _reasoning_fields(plan: ProbeReplyPlan) -> dict[str, Any]:
    return {
        "max_tokens": plan.max_tokens,
        "reasoning_effort": plan.reasoning_effort,
        "thinking_effort": plan.thinking_effort,
        "thinking_budget_tokens": plan.thinking_budget_tokens,
    }


def probe_selection(
    selection: Any, plan: ProbeReplyPlan, *, model: str | None = None
) -> Any:
    """Apply the probe's cap, reasoning fields and system prompt to a selection.

    Args:
        selection: A ``ConsoleProviderSelection`` built from the session's
            own settings.
        plan: The reply plan from :func:`probe_reply_plan`.
        model: The model under test; pinned as the explicit model.

    Returns:
        A new selection with no workspace context; ``selection`` is unchanged.
    """
    from .console_chat_models import ConsoleWorkspaceContext

    return replace(
        selection,
        **_reasoning_fields(plan),
        reasoning_summary=None,
        verbosity=None,
        system_prompt=PLAIN_CHAT_SYSTEM_PROMPT,
        workspace_context=ConsoleWorkspaceContext(
            active_workspace_id=selection.workspace_context.active_workspace_id
        ),
        **({"explicit_model": model} if model else {}),
    )


def probe_configuration(
    base: Any,
    plan: ProbeReplyPlan,
    *,
    model: str | None = None,
    selection: Any = None,
    settings: Any = None,
) -> Any:
    """Narrow a session's own turn snapshot into the probe's profile.

    Args:
        base: The session's ``ConsoleTurnConfigurationSnapshot``.
        plan: The reply plan from :func:`probe_reply_plan`.
        model: The model under test; pinned as the explicit model.
        selection: The provider selection to test, when it is not the
            session's own: a reopened "Setup test" conversation resumes with
            the app's defaults, and the probe tests the provider and model it
            was asked for (the selection the estimate resolved).
        settings: The session settings matching ``selection``.

    Returns:
        A new snapshot; ``base`` is not modified.
    """
    from .console_library_policy import (
        ConsoleAssistantLibraryAccess,
        ConsoleAutoRetrieve,
        ConsoleLibraryPolicySnapshot,
    )
    from .console_prompt_mixins import MixinAttemptSnapshot

    selection = probe_selection(
        selection if selection is not None else base.provider_selection,
        plan,
        model=model,
    )
    settings = settings if settings is not None else base.session_settings
    if settings is not None:
        settings = replace(
            settings,
            **_reasoning_fields(plan),
            reasoning_summary=None,
            verbosity=None,
            system_prompt=PLAIN_CHAT_SYSTEM_PROMPT,
            pinned_prefill=None,
        )
    maximum = base.library_policy_maximum
    library = ConsoleLibraryPolicySnapshot(
        auto_retrieve=ConsoleAutoRetrieve.NEVER,
        assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
        policy_revision=getattr(maximum, "policy_revision", None),
        source=getattr(maximum, "source", "new_session"),
        error_code=getattr(maximum, "error_code", None),
    )
    transforms = dict(base.prompt_transform_inputs)
    # No conversation id: the dictionary and world-info appliers then skip.
    transforms.update(
        conversation_id=None, dictionary_entries=(), world_books=(), world_enabled=False
    )
    skills = {
        "backend": base.skill_context_maximum.get("backend", "local"),
        "available_skills": (),
        "blocked_skills": (),
        "context_text": "",
    }
    tools = dict(base.tool_configuration)
    tools.update(
        agent_runtime_enabled=False,
        native_tool_calls_enabled=False,
        local_tools_enabled=False,
        direct_library_tools=False,
        **{PROBE_MARKER: True},
    )
    return replace(
        base,
        provider_selection=selection,
        session_settings=settings,
        workspace_roots=(),
        library_policy_maximum=library,
        project_authority=None,
        prompt_mixins=MixinAttemptSnapshot(),
        prompt_mixins_revision=None,
        prompt_transform_inputs=transforms,
        skill_context_maximum=skills,
        persona_policy_rules=(),
        tool_configuration=tools,
    )


def is_probe_configuration(configuration: Any) -> bool:
    """Whether a snapshot (or execution context) carries the probe profile."""
    tools = getattr(configuration, "tool_configuration", None)
    return bool(isinstance(tools, Mapping) and tools.get(PROBE_MARKER))


def probe_wire_rows(prompt: str) -> list[dict[str, Any]]:
    """The provider rows a probe of ``prompt`` sends (the estimate's input)."""
    return [
        {"role": "system", "content": PLAIN_CHAT_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


#: The controller's private id key on transcript-derived provider rows
#: (``console_chat_controller.NATIVE_MESSAGE_ID_KEY``). Rows a transform adds
#: (a hook's context, project instructions, evidence) carry none.
_NATIVE_MESSAGE_ID_KEY = "_native_message_id"


def apply_probe_wire_rows(
    turn_context: Any, provider_messages: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Reduce a probe turn's provider rows to the minimal prompt and its user row.

    Args:
        turn_context: The turn's execution context.
        provider_messages: Rows after every request transform.

    Returns:
        ``provider_messages`` unchanged for any other turn; for a probe, the
        minimal system row followed by this turn's user row: the last user
        row taken from the transcript (its private id keys kept, so the
        controller strips them as for any row), never a row a transform
        appended after it.

    Raises:
        ValueError: If a probe's rows hold no user message.
    """
    rows = [dict(row) for row in provider_messages]
    if not is_probe_configuration(turn_context):
        return rows
    users = [row for row in rows if row.get("role") == "user"]
    transcript = [
        row for row in users if isinstance(row.get(_NATIVE_MESSAGE_ID_KEY), str)
    ]
    if not users:
        raise ValueError("A setup probe needs its user message.")
    user = (transcript or users)[-1]
    return [{"role": "system", "content": PLAIN_CHAT_SYSTEM_PROMPT}, user]
