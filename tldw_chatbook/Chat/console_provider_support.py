"""Console provider identity helpers."""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from threading import get_ident
from typing import Any, Literal
from weakref import WeakKeyDictionary

from loguru import logger

from tldw_chatbook.Chat.console_context_policy import ContextCarryForwardMode
from tldw_chatbook.Chat.provider_catalog import provider_display_name
from tldw_chatbook.Chat.provider_readiness import (
    PROVIDERS_REQUIRING_API_KEY_KEYS,
    provider_config_key,
)
from tldw_chatbook.model_capabilities import (
    anthropic_model_rejects_fixed_thinking_budget,
    deepseek_model_supports_reasoning_effort,
    moonshot_model_supports_reasoning_effort,
    zai_model_supports_reasoning_effort,
)
from tldw_chatbook.provider_registry import RECORDS_BY_KEY, thinking_toggle_key

DIRECT_CONSOLE_PROVIDER_KEYS = frozenset({"llama_cpp", "local_llamacpp"})

ConsoleGenerationControl = Literal[
    "reasoning_effort",
    "reasoning_summary",
    "verbosity",
    "thinking_effort",
    "thinking_budget_tokens",
]
ConsoleControlSupport = Literal["supported", "unsupported", "unknown"]

_READINESS_TO_EXECUTION_ALIASES = {
    "custom": "custom-openai-api",
    "custom_2": "custom-openai-api-2",
    "local_llm": "local-llm",
    "local_mlx_lm": "local_mlx_lm",
    "mistralai": "mistralai",
}

_EXECUTION_TO_READINESS_ALIASES = {
    "custom-openai-api": "custom",
    "custom-openai-api-2": "custom_2",
    "local-llm": "local_llm",
    "mlx_lm": "local_mlx_lm",
}


@dataclass(frozen=True)
class ConsoleProviderIdentity:
    """Resolved Console provider identities for config, readiness, and send.

    Attributes:
        display_key: Normalized provider key used by Console controls.
        readiness_key: Provider key used for configuration/readiness lookup.
        execution_key: Provider key passed to ``chat_api_call``.
        is_supported: Whether Console can send through this provider.
        uses_direct_llama_path: Whether the provider bypasses the generic
            adapter and uses the direct llama.cpp path.
    """

    display_key: str
    readiness_key: str
    execution_key: str
    is_supported: bool
    uses_direct_llama_path: bool = False


@dataclass(frozen=True)
class ConsoleProviderCatalogEntry:
    """Provider option Settings can display for Console-compatible sends."""

    readiness_key: str
    execution_key: str
    display_name: str
    requires_api_key: bool
    uses_direct_llama_path: bool = False

    @property
    def setup_facts(self):  # -> ProviderSetupFacts (lazy: avoids an import cycle)
        """What setup needs to know: locality, key URL, base URL, ports (SF5).

        Settings and first-run setup read these from this one shared record
        (TASK-34100.6); ``Provider_Contract/provider_setup_facts.py`` owns the values.
        """
        from tldw_chatbook.Provider_Contract.provider_setup_facts import provider_setup_facts

        return provider_setup_facts(self.readiness_key)


# ADR-311: per-execution-key wire formats for Console thinking controls.
# Level = reasoning_effort; budget = thinking_budget_tokens.
CUSTOM_OPENAI_EXECUTION_KEYS = frozenset(
    {"custom-openai-api", "custom-openai-api-2", "custom-hosted"}
)
"""The custom-endpoint family's execution keys (ADR-179 Phase 2 Task 6).

Every gateway/trace surface keyed on the custom family's EXECUTION keys
must consume THIS constant, never a bare literal set: the engine swap
routes ``openai_compatible`` custom-ep entries through ``custom-hosted``,
and a literal set would drop the swapped key from base-URL forwarding,
credential decisions, and thinking support in one silent step. Identity
surfaces (aliases, readiness maps, dispatch registration) keep their own
spellings -- they key on ``custom``/``custom-ep:<slug>``, which
``family_execution_key`` resolves to the legacy slots
(ADR-179 Phase 2 Task 6 decision 1). Guarded by the literal-grep test
``Tests/Chat/test_custom_openai_execution_keys_constant.py``.
"""
_LLAMA_CPP_THINKING_KEYS = frozenset(
    {"llama_cpp", "local_llamacpp", "local_llamafile", "local-llm"}
)
_VLLM_THINKING_KEYS = frozenset({"vllm", "local_vllm"})
_STRATA_THINKING_KEYS = frozenset({"strata", "polystrata"})
_STRATA_EFFORTS = frozenset({"none", "low", "medium", "high"})
_CUSTOM_OPENAI_THINKING_KEYS = CUSTOM_OPENAI_EXECUTION_KEYS
# MLX-LM: template-kwargs shape pending live verification of mlx_lm.server
# support; if unsupported this row degrades to drop-and-log.
_TEMPLATE_KWARGS_THINKING_KEYS = frozenset({"local_mlx_lm"})
# Live-verified (llama.cpp b10430 + Qwen3.8): strict chat templates such as
# Qwen3.8's validate reasoning_effort and raise on unknown values ("minimal"
# -> HTTP 500). "high" is aliased to "xhigh" by the template and is safe;
# "none" is safe because we pair it with enable_thinking=false which
# short-circuits the template's validation block. Such a server's /props
# lists only low/medium/xhigh, so server_sent_effort sends "high" as "xhigh".
_TEMPLATE_SAFE_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "none"})

_LOCAL_REASONING_EXECUTION_KEYS = (
    _LLAMA_CPP_THINKING_KEYS
    | _VLLM_THINKING_KEYS
    | _CUSTOM_OPENAI_THINKING_KEYS
    | _TEMPLATE_KWARGS_THINKING_KEYS
    | _STRATA_THINKING_KEYS
)
_LOCAL_BUDGET_EXECUTION_KEYS = _LLAMA_CPP_THINKING_KEYS | _STRATA_THINKING_KEYS
_LOCAL_DROPPED_CONTROLS = frozenset(
    {"reasoning_summary", "verbosity", "thinking_effort"}
)

#: Each generation field's ``chat_api_call`` request key(s): the generic names
#: the Console send builders fill from that field
#: (``ConsoleProviderGateway._chat_api_kwargs_from_prepared`` for sends and
#: tool rounds, ``_auxiliary_chat_api_kwargs`` for auxiliary calls; the table
#: test in Tests/Chat/test_console_provider_support.py measures both).
#: ``top_p`` rides both ``topp`` and ``maxp``, so a provider map carrying
#: either one forwards it (OpenAI's carries only ``maxp``). The only place the
#: support decision's field-to-key mapping is defined.
GENERATION_FIELD_REQUEST_KEYS: dict[str, tuple[str, ...]] = {
    "temperature": ("temp",),
    "top_p": ("topp", "maxp"),
    "min_p": ("minp",),
    "top_k": ("topk",),
    "max_tokens": ("max_tokens",),
    "seed": ("seed",),
    "presence_penalty": ("presence_penalty",),
    "frequency_penalty": ("frequency_penalty",),
    "reasoning_effort": ("reasoning_effort",),
    "reasoning_summary": ("reasoning_summary",),
    "verbosity": ("verbosity",),
    "thinking_effort": ("thinking_effort",),
    "thinking_budget_tokens": ("thinking_budget_tokens",),
    "streaming": ("streaming",),
}


@dataclass(frozen=True)
class ModelConfigField:
    """One model-configuration field's user-facing copy (TASK-33002.1).

    Attributes:
        name: Field name; generation fields use their
            ``GENERATION_FIELD_REQUEST_KEYS`` name.
        label: The one label every editor shows.
        help: A plain-language line saying what the field does. It never
            names a config key.
        valid_range: The values the field accepts.
    """

    name: str
    label: str
    help: str
    valid_range: str

    @property
    def request_keys(self) -> tuple[str, ...]:
        """Request keys read from the one definition.

        Returns:
            The request keys this field writes, or ``()`` for a
            non-generation field.
        """
        return GENERATION_FIELD_REQUEST_KEYS.get(self.name, ())


#: The one field table: every editor's label, help and range for each field
#: (Alt+M popover, Chat settings, Settings model defaults and Console
#: Behavior fallbacks). Labels stay within the modal's 23-cell label column;
#: a model field's help stays within 44 cells, so Settings rows show it
#: whole at 211x44 (Model defaults has 60; Console Behavior 44, after its
#: 32-cell control column and the help's own one-cell gap from its Source
#: word).
MODEL_CONFIG_FIELDS: dict[str, ModelConfigField] = {
    field.name: field
    for field in (
        ModelConfigField(
            "temperature",
            "Temperature",
            "Lower stays focused; higher is more varied.",
            "0.0 to 2.0",
        ),
        ModelConfigField(
            "top_p",
            "Top P",
            "Use only top tokens whose chances sum to P.",
            "0.0 to 1.0",
        ),
        ModelConfigField(
            "min_p",
            "Min P",
            "Skip tokens far less likely than the top.",
            "0.0 to 1.0",
        ),
        ModelConfigField(
            "top_k",
            "Top K",
            "Sample only from the K most likely tokens.",
            "whole number, 0 or more",
        ),
        ModelConfigField(
            "max_tokens",
            "Max tokens",
            "Longest reply the model may give, in tokens.",
            "whole number, 1 or more",
        ),
        ModelConfigField(
            "seed",
            "Seed",
            "Same number, same reply, where supported.",
            "whole number, 0 or more",
        ),
        ModelConfigField(
            "presence_penalty",
            "Presence penalty",
            "Higher pushes the model toward new topics.",
            "-2.0 to 2.0",
        ),
        ModelConfigField(
            "frequency_penalty",
            "Frequency penalty",
            "Higher makes the model repeat words less.",
            "-2.0 to 2.0",
        ),
        ModelConfigField(
            "reasoning_effort",
            "Reasoning effort",
            "How much a reasoning model thinks first.",
            "a level from the list",
        ),
        ModelConfigField(
            "reasoning_summary",
            "Reasoning summary",
            "How much of its reasoning the model sums up.",
            "auto, concise, detailed or none",
        ),
        ModelConfigField(
            "verbosity",
            "Verbosity",
            "How long and detailed replies are.",
            "low, medium or high",
        ),
        ModelConfigField(
            "thinking_effort",
            "Thinking",
            "How much extended thinking comes first.",
            "off, low, medium, high, xhigh or max",
        ),
        ModelConfigField(
            "thinking_budget_tokens",
            "Thinking budget",
            "Tokens reserved for Thinking when it is on.",
            "whole number, 1,024 or more",
        ),
        ModelConfigField(
            "streaming",
            "Streaming",
            "Show the reply as it is generated.",
            "On or Off",
        ),
        ModelConfigField(
            "endpoint",
            "Endpoint",
            "Server address the requests go to.",
            "an http:// or https:// address",
        ),
        ModelConfigField(
            "conversation_budget_mode",
            "Budget strategy",
            "How much conversation history each request may carry.",
            "Automatic or Custom",
        ),
        ModelConfigField(
            "compaction_mode",
            "When limit nears",
            "What happens when the conversation nears its token limit.",
            "Ask, Automatic or Off",
        ),
        ModelConfigField(
            "compaction_target_ratio",
            "Reduce context to (%)",
            "How full the conversation budget is left after compaction.",
            "a percentage at least 15 below Compact at",
        ),
        ModelConfigField(
            "compaction_carry_forward_mode",
            "Keep after compaction",
            "What stays word for word next to the memory summary.",
            "Memory with recent turns or Memory with latest exchange",
        ),
    )
}
MODEL_FIELD_LABELS = {name: field.label for name, field in MODEL_CONFIG_FIELDS.items()}
#: The Keep after compaction choices, shared by both editors of the field.
CARRY_FORWARD_OPTIONS = (
    (
        "Memory with recent turns",
        ContextCarryForwardMode.MEMORY_WITH_RECENT_TURNS.value,
    ),
    (
        "Memory with latest exchange",
        ContextCarryForwardMode.MEMORY_WITH_LATEST_EXCHANGE.value,
    ),
)
_PROVIDER_GATED_GENERATION_FIELDS = frozenset(
    {
        "reasoning_effort",
        "reasoning_summary",
        "verbosity",
        "thinking_effort",
        "thinking_budget_tokens",
    }
)
_DIRECT_PROVIDER_GENERATION_FIELDS = {
    "openai": frozenset({"reasoning_effort", "reasoning_summary", "verbosity"}),
    "qwencloud": frozenset({"reasoning_effort"}),
}


def _engine_reasoning_effort_support(
    execution_key: str | None, model: str | None
) -> ConsoleControlSupport | None:
    """Decide reasoning effort for an engine preset whose record refuses it.

    Such a preset fails the send locally, so the Console must not offer the
    control (TASK-33501) -- unless the model has a thinking toggle the engine
    sends instead (TASK-33502).

    Args:
        execution_key: ``chat_api_call`` provider key.
        model: Selected model identifier, if any.

    Returns:
        ``supported`` or ``unsupported`` for such a preset; ``None`` for any
        other provider, whose answer is decided elsewhere.
    """
    record = RECORDS_BY_KEY.get(execution_key or "")
    if record is None or not record.engine_driven or record.reasoning_effort:
        return None
    return "supported" if thinking_toggle_key(record, model) else "unsupported"


def _capability_generation_fields(
    provider: str | None, model: str | None
) -> frozenset[str]:
    """Return the fields the provider/model capability rules allow."""

    provider_key = provider_config_key(provider or "")
    supported = set(GENERATION_FIELD_REQUEST_KEYS) - _PROVIDER_GATED_GENERATION_FIELDS
    if provider_key == "deepseek" and deepseek_model_supports_reasoning_effort(model):
        supported.add("reasoning_effort")
    if provider_key == "moonshot" and moonshot_model_supports_reasoning_effort(model):
        supported.add("reasoning_effort")
    if provider_key == "zai" and zai_model_supports_reasoning_effort(model):
        supported.add("reasoning_effort")
    supported.update(_DIRECT_PROVIDER_GENERATION_FIELDS.get(provider_key, ()))
    if provider_key == "anthropic":
        supported.add("thinking_effort")
        if not anthropic_model_rejects_fixed_thinking_budget(model):
            supported.add("thinking_budget_tokens")

    execution_key = resolve_console_provider_identity(provider_key).execution_key
    if build_local_thinking_payload_fields(execution_key, "low", None):
        supported.add("reasoning_effort")
    if _engine_reasoning_effort_support(execution_key, model) == "supported":
        supported.add("reasoning_effort")
    engine_record = RECORDS_BY_KEY.get(execution_key or "")
    if engine_record is not None and engine_record.engine_driven and engine_record.reasoning_effort:
        # A preset that sends reasoning effort (Fireworks): the draft rebase
        # must carry the user's level to the request.
        supported.add("reasoning_effort")
    if execution_key in _LOCAL_BUDGET_EXECUTION_KEYS:
        supported.add("thinking_budget_tokens")
    return frozenset(supported)


def _registry_family_provider(
    provider: str | None, app_config: Mapping[str, object] | None
) -> str:
    """Return a ``custom-ep`` id's family key, as the gateway sends it.

    Without ``app_config`` (or for any other id) the provider is returned
    unchanged, so a registry id then has no map entry.
    """
    if app_config is not None:
        # Lazy: the registry imports this module via console_session_settings.
        from tldw_chatbook.Chat.custom_endpoint_registry import (
            entry_for,
            family_execution_key,
        )

        entry = entry_for(app_config, provider)
        if entry is not None:
            return family_execution_key(entry.family)
    return provider or ""


#: TASK-47850: what a local server's chat template reports about reasoning
#: (llama.cpp ``/props`` ``chat_template_caps``), by ``(_server_root, model)``:
#: the reasoning-effort levels it accepts (None when it lists none) and
#: whether it reports reasoning support. Written by the Console's ``/props``
#: reads (the chat-open window probe and the send-time reasoning metadata
#: read), and the window the same read reported (TASK-47851). A router serves
#: each model's own ``/props?model=``, so one model's report must not set
#: another's levels or budget; model "" is a read that named no model, the
#: one-model server's answer for every model.
_SERVER_REASONING: dict[
    tuple[str, str], tuple[frozenset[str] | None, bool, int | None]
] = {}
_SERVER_REASONING_MAX_ENTRIES = 64
#: The model a send that named none resolved to, per
#: server (llama.cpp's first ``/v1/models`` entry). That send's reads name it
#: (``?model=``) and record under it, so a blank-model chat's lookups read it
#: there (``_report_key``).
_SERVER_DEFAULT_MODEL: dict[str, str] = {}
#: Whether a server's no-model report may stand for a
#: model with no read of its own: True when its ``/v1/models`` listed exactly
#: one model, False for more, or when a ``/props`` read answered as a router.
#: Unknown (absent) counts as one model.
_SERVER_ONE_MODEL: dict[str, bool] = {}


def _server_root(endpoint: object) -> str:
    """One spelling per server, the send's: no chat or ``/props`` route, no
    ``/v1`` or slash, and a scheme-less loopback read as ``http://``, so the
    Endpoint text an editor holds names the server the send reads."""
    from .console_session_settings import normalize_llamacpp_base_url

    text = str(endpoint or "").strip()
    text = normalize_llamacpp_base_url(text).lower().rstrip("/") if text else ""
    for suffix in ("/props", "/chat/completions", "/v1"):
        text = text.removesuffix(suffix).rstrip("/")
    return text


def note_server_default_model(
    endpoint: object, model: object, listing: object = None
) -> None:
    """Remember the model a send naming none resolved to on this server, and
    how many models its ``/v1/models`` response (``listing``) listed."""
    root, named = _server_root(endpoint), str(model or "").strip()
    try:
        data = listing.json().get("data")  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001 -- no listing, or not one we can read
        data = None
    for store, value in (
        (_SERVER_DEFAULT_MODEL, named or None),
        (_SERVER_ONE_MODEL, len(data) == 1 if isinstance(data, list) else None),
    ):
        if root and value is not None:
            store.pop(root, None)
            store[root] = value
            while len(store) > _SERVER_REASONING_MAX_ENTRIES:
                store.pop(next(iter(store)))


def _report_key(endpoint: object, model: object) -> tuple[str, str]:
    """The store key a lookup for ``model`` reads: a blank model is the one a
    send resolved it to (and named on the wire), once a send has."""
    root = _server_root(endpoint)
    return root, str(model or "").strip() or _SERVER_DEFAULT_MODEL.get(root, "")


def record_server_reasoning_caps(
    endpoint: object,
    caps: object,
    window: int | None = None,
    *,
    model: object = None,
    router: bool = False,
) -> None:
    """Keep what one ``/props`` read said about the server's reasoning.

    A report without levels forgets earlier ones: the server may now run
    another model and template. It is kept as that model's own "no
    reasoning", so the lookup does not fall back to a no-model read's report.

    Args:
        endpoint: The URL that was read.
        caps: Its ``chat_template_caps`` object, or anything else.
        window: The context window the same read reported, if any.
        model: The model the read named (``?model=``), or None.
        router: The read answered as a llama.cpp router (``"role": "router"``).
    """
    key = (_server_root(endpoint), str(model or "").strip())  # what the read named
    if not key[0]:
        return
    if router:  # a listing, when one is known, says how many models it serves
        _SERVER_ONE_MODEL.setdefault(key[0], False)
    caps = caps if isinstance(caps, Mapping) else {}
    raw = caps.get("reasoning_effort_levels")
    levels = (
        frozenset(level.strip().lower() for level in raw)
        if isinstance(raw, list) and raw and all(isinstance(level, str) for level in raw)
        else None
    )
    reasons = caps.get("supports_reasoning_effort") is True or levels is not None
    _SERVER_REASONING.pop(key, None)
    _SERVER_REASONING[key] = (levels, reasons, window)
    while len(_SERVER_REASONING) > _SERVER_REASONING_MAX_ENTRIES:
        _SERVER_REASONING.pop(next(iter(_SERVER_REASONING)))


def server_reasoning_report(
    endpoint: object, model: object = None
) -> tuple[frozenset[str] | None, bool, int | None]:
    """Return ``(accepted levels or None, reports reasoning, window)``.

    ``model``'s own report, else, only when it has none and the server serves
    one model, what a read naming no model got. A router's unread model keeps
    the factory budget and the full level list until its own read lands:
    over-budgeting an unknown 8k model is the worse error.
    """
    key = _report_key(endpoint, model)
    report = _SERVER_REASONING.get(key)
    if report is None and _SERVER_ONE_MODEL.get(key[0], True):
        report = _SERVER_REASONING.get((key[0], ""))
    return report or (None, False, None)


def server_sent_effort(
    effort: str | None, endpoint: object, model: object = None
) -> str | None:
    """Return the level a request for ``effort`` carries to this server.

    "none" is the thinking switch (sent with ``enable_thinking`` false, which
    skips the template's level check), not a level, so it is never rejected.
    A listed "xhigh" carries an unlisted "high": live (llama.cpp b10430 +
    Qwen3.8) the template aliases "high" to "xhigh" while ``/props`` lists
    only low/medium/xhigh. Another unlisted level is
    rejected (None).
    """
    levels = server_reasoning_report(endpoint, model)[0]
    if effort in (None, "none") or levels is None or effort in levels:
        return effort
    return "xhigh" if effort == "high" and "xhigh" in levels else None


def server_effort_note(effort: str, endpoint: object, model: object = None) -> str:
    """Return the label suffix for a level sent as another, e.g. " (sent as xhigh)"."""
    sent = server_sent_effort(effort, endpoint, model)
    return f" (sent as {sent})" if sent not in (None, effort) else ""


def server_accepted_effort(
    effort: str | None, endpoint: object, model: object = None
) -> str | None:
    """Return the level to send for ``effort``, or None when the server rejects it."""
    sent = server_sent_effort(effort, endpoint, model)
    if sent is None and effort is not None:
        logger.debug(
            "reasoning effort '{}' is not accepted by the server; dropped", effort
        )
    return sent


#: TASK-47851: the ``max_tokens`` every ``[api_settings.*]`` table in the
#: shipped config template carries (``Config_Files/default_config.toml``).
FACTORY_PROVIDER_MAX_TOKENS = 4096
#: TASK-47851: what a self-hosted model known to reason is sent in place of
#: that factory value, so it can think and still answer.
REASONING_DEFAULT_MAX_TOKENS = 32768
#: (provider config key, model) pairs this process saw stream thinking.
_REASONING_OBSERVED: set[tuple[str, str]] = set()


def note_reasoning_observed(provider: object, model: object) -> None:
    """Remember that ``provider``/``model`` streamed thinking (TASK-47851)."""
    key = (provider_config_key(str(provider or "")), str(model or "").strip())
    if key not in _REASONING_OBSERVED and len(_REASONING_OBSERVED) < 256:
        _REASONING_OBSERVED.add(key)


def reasoning_reply_max_tokens(
    settings: Any,
    app_config: Mapping[str, Any],
    *,
    provider: str,
    model: str | None,
    endpoint: str | None,
) -> int | None:
    """Return the Max tokens a send of ``settings`` carries (TASK-47851).

    The factory 4,096 left a local reasoning model nothing to answer with. A
    self-hosted model known to reason -- its server reports reasoning support
    (``/props``) or this process saw it stream thinking -- gets
    ``REASONING_DEFAULT_MAX_TOKENS`` instead, at most half the known window
    so the rest stays for input (the gateway bounds it again by the window it
    attaches to the send, ``reasoning_budget_within``). Only the provider
    table's template value is replaced: a Max tokens set on this chat, as a
    model default, as a saved Console default or in Console Behavior is the
    user's, whatever its value.

    Args:
        settings: The chat's ``ConsoleSessionSettings``.
        app_config: The configuration the default chain reads.
        provider: The send's provider identity.
        model: The send's model, or None.
        endpoint: The send's endpoint, or None.

    Returns:
        The Max tokens to send, or None to send none.
    """
    value = settings.max_tokens
    budget = reasoning_max_tokens_default(provider, model, endpoint, value)
    if budget is None:
        return value
    from .console_session_settings import (
        ConsoleValueLayer,
        resolve_console_value_layers,
    )

    layer = resolve_console_value_layers(
        app_config,
        settings.provider,
        settings.model,
        ("max_tokens",),
        chat_settings=settings,
    )["max_tokens"]
    return budget if layer is ConsoleValueLayer.PROVIDER_SCALARS else value


def reasoning_budget_within(budget: int | None, window: int | None) -> int | None:
    """Hold a reasoning default ``budget`` to half ``window``, never under 4,096.

    The other half stays for input. The send's selection applies it with the
    window it knows; the gateway applies it again with the window it attaches
    to the send, which may be newer or a saved Context window override.

    Args:
        budget: The reasoning default, or None.
        window: The context window, or None when unknown.

    Returns:
        The bounded budget; ``budget`` itself when either is None.
    """
    if budget is None or window is None:
        return budget
    return max(FACTORY_PROVIDER_MAX_TOKENS, min(budget, window // 2))


def reasoning_max_tokens_default(
    provider: str,
    model: object,
    endpoint: object,
    value: object,
    *,
    window: int | None = None,
    window_verified: bool = True,
) -> int | None:
    """Return what an inherited factory ``value`` is sent as for a known reasoner.

    The send (``reasoning_reply_max_tokens``) and Chat settings' Max tokens
    row both read it, so the field names what goes on the wire.

    Args:
        provider: The send's or draft's provider.
        model: Its model, or None.
        endpoint: Its endpoint, or None.
        value: The inherited Max tokens.
        window: The window the send will use, when the caller knows it: the
            gateway bounds the budget by it too.
        window_verified: False caps it as the gateway caps an estimated window.

    Returns:
        The budget sent, or None when a send carries ``value`` itself.
    """
    if value != FACTORY_PROVIDER_MAX_TOKENS:
        return None
    from .console_session_settings import CONSOLE_SEND_OUTCOMES
    from .provider_readiness import is_self_hosted_provider

    model_id = _report_key(endpoint, model)[1]  # a blank model: the resolved one
    _levels, reasons, known = server_reasoning_report(endpoint, model_id)
    if not is_self_hosted_provider(provider) or not (
        reasons or (provider_config_key(provider), model_id) in _REASONING_OBSERVED
    ):
        return None
    if known is None:
        observed = CONSOLE_SEND_OUTCOMES.window_for(provider, model_id, endpoint)
        known = observed[0] if observed and observed[1] else None
    budget = reasoning_budget_within(REASONING_DEFAULT_MAX_TOKENS, known)
    budget = reasoning_budget_within(budget, window)
    if window is not None and not window_verified:
        from .console_history_budget import estimated_window_reply_cap

        budget = min(budget, estimated_window_reply_cap(window))
    return budget if budget != FACTORY_PROVIDER_MAX_TOKENS else None


def reasoning_effort_values_sent(
    provider: str | None,
    values: tuple[str, ...],
    app_config: Mapping[str, object] | None = None,
    *,
    endpoint: object = None,
    model: object = None,
) -> tuple[str, ...]:
    """Return the reasoning-effort ``values`` a request for ``provider`` carries.

    A local strict-template request drops a level its chat template rejects
    ("minimal" on llama.cpp) with only a debug log, so an editor offering it
    would save a value that is never sent (TASK-33002.1). An engine preset
    with ``reasoning_effort_values`` (Fireworks) keeps the levels it sends,
    after its ``reasoning_effort_map`` (Fireworks sends "minimal" as "low").
    A server that reported the levels it accepts keeps only those
    (TASK-47850), and "high" where it lists "xhigh" (sent as that). Every
    other provider keeps ``values`` unchanged.

    Args:
        provider: Provider identity, config key or ``custom-ep`` id.
        values: Candidate levels, in display order.
        app_config: Config holding the ADR-343 endpoint registry.
        endpoint: The endpoint a request would use, when the caller knows it.
        model: The model a request would name, when the caller knows it.

    Returns:
        The subset of ``values`` the request builder forwards, in order.
    """
    execution_key = resolve_console_provider_identity(
        provider_config_key(_registry_family_provider(provider, app_config))
    ).execution_key
    engine_record = RECORDS_BY_KEY.get(execution_key or "")
    if engine_record is not None and engine_record.reasoning_effort_values is not None:
        mapped = engine_record.reasoning_effort_map
        values = tuple(
            value for value in values
            if mapped.get(value, value) in engine_record.reasoning_effort_values
        )
    elif build_local_thinking_payload_fields(execution_key, "low", None):
        values = tuple(
            value
            for value in values
            if build_local_thinking_payload_fields(execution_key, value, None)
        )
    return tuple(
        value for value in values if server_sent_effort(value, endpoint, model)
    )


def provider_request_keys(
    provider: str | None, app_config: Mapping[str, object] | None = None
) -> Mapping[str, str] | None:
    """Return the ``PROVIDER_PARAM_MAP`` entry a request for ``provider`` uses.

    Args:
        provider: Provider identity, config key or ``custom-ep`` id.
        app_config: Config holding the ADR-343 endpoint registry.

    Returns:
        The entry, or ``None`` when no request map decides the provider's
        fields: local_onnx and local_transformers have none, nor a chat
        handler (TASK-33006.11).
    """
    from tldw_chatbook.Chat.Chat_Functions import PROVIDER_PARAM_MAP

    provider_key = provider_config_key(_registry_family_provider(provider, app_config))
    return PROVIDER_PARAM_MAP.get(
        resolve_console_provider_identity(provider_key).execution_key
    )


def supported_generation_fields(
    provider: str | None,
    model: str | None,
    app_config: Mapping[str, object] | None = None,
) -> frozenset[str]:
    """Return the generation fields one provider/model request really carries.

    The single field-support decision for the Console draft rebase, the
    model-default writer and Settings' model-default rows: the capability
    rules intersected with the provider's ``PROVIDER_PARAM_MAP`` entry, so a
    field the request would drop (Anthropic's Min P, Seed and penalties) is
    never reported supported. A provider with no map entry keeps the
    capability answer unchanged (TASK-30012 AC#3).

    Args:
        provider: Provider identity or config key selected by the draft.
        model: Selected model identifier, when one is chosen.
        app_config: Config holding the ADR-343 endpoint registry. With it, a
            ``custom-ep`` id is decided as its entry's family, the way the
            gateway sends it; without it, a registry id has no map entry.

    Returns:
        Names of the supported fields, drawn from
        ``GENERATION_FIELD_REQUEST_KEYS``.
    """
    provider_key = provider_config_key(_registry_family_provider(provider, app_config))
    capable = _capability_generation_fields(provider_key, model)
    request_keys = provider_request_keys(provider, app_config)
    if request_keys is None:
        return capable
    return frozenset(
        field
        for field in capable
        if any(key in request_keys for key in GENERATION_FIELD_REQUEST_KEYS[field])
    )


def console_generation_control_support(
    provider: str,
    model: str | None,
    control: ConsoleGenerationControl,
    app_config: Mapping[str, object] | None = None,
) -> ConsoleControlSupport:
    """Return existing authoritative support for one generation control.

    The answer describes whether the current Console send path and known model
    family consume the control. An unrecognised model stays ``unknown`` rather
    than inheriting a negative result from a capability predicate whose false
    value also covers names outside that predicate's domain.

    Args:
        provider: Provider selected by the Console draft.
        model: Optional selected model identifier.
        control: Generation control whose support should be projected.
        app_config: Config holding the ADR-343 endpoint registry. With it, a
            ``custom-ep`` id is decided as its entry's family, the way
            ``supported_generation_fields`` and the gateway decide it.

    Returns:
        ``supported``, ``unsupported``, or ``unknown`` for the exact draft.
    """
    identity = resolve_console_provider_identity(
        _registry_family_provider(provider, app_config)
    )
    execution_key = identity.execution_key
    readiness_key = identity.readiness_key

    if execution_key in _LOCAL_REASONING_EXECUTION_KEYS:
        if control in _LOCAL_DROPPED_CONTROLS:
            return "unsupported"
        if control == "thinking_budget_tokens":
            return (
                "supported"
                if execution_key in _LOCAL_BUDGET_EXECUTION_KEYS
                else "unsupported"
            )
        if control == "reasoning_effort":
            # A custom OpenAI-compatible server accepts an arbitrary model and
            # does not provide authoritative model capability metadata.
            if execution_key in (
                _CUSTOM_OPENAI_THINKING_KEYS | _TEMPLATE_KWARGS_THINKING_KEYS
            ):
                return "unknown"
            return "supported"

    if control == "reasoning_effort":
        engine_answer = _engine_reasoning_effort_support(execution_key, model)
        if engine_answer is not None:
            return engine_answer

    if identity.is_supported:
        from tldw_chatbook.Chat.Chat_Functions import PROVIDER_PARAM_MAP

        provider_params = PROVIDER_PARAM_MAP.get(execution_key)
        if provider_params is not None and control not in provider_params:
            return "unsupported"

    if readiness_key == "anthropic":
        if anthropic_model_rejects_fixed_thinking_budget(model):
            return "unsupported" if control == "thinking_budget_tokens" else "supported"
        return "unknown"

    if readiness_key == "deepseek" and control == "reasoning_effort":
        return (
            "supported"
            if deepseek_model_supports_reasoning_effort(model)
            else "unsupported"
        )

    if readiness_key == "moonshot":
        return (
            "supported"
            if moonshot_model_supports_reasoning_effort(model)
            else "unknown"
        )

    if readiness_key == "zai":
        return "supported" if zai_model_supports_reasoning_effort(model) else "unknown"

    return "unknown"


def build_local_thinking_payload_fields(
    execution_key: str | None,
    reasoning_effort: str | None,
    thinking_budget_tokens: int | None,
) -> dict[str, Any]:
    """Compose thinking-control payload fragments for a local provider.

    Args:
        execution_key: ``chat_api_call`` provider key (e.g. ``llama_cpp``).
        reasoning_effort: Verbatim user-selected effort level, if any.
        thinking_budget_tokens: Max thinking tokens, if any.

    Returns:
        Fragments to merge into an OpenAI-compatible chat payload. Empty
        dict when the key has no thinking support or no values are set.
    """
    key = str(execution_key or "").strip().lower()
    effort = str(reasoning_effort or "").strip().lower() or None
    budget: int | None = (
        thinking_budget_tokens
        if isinstance(thinking_budget_tokens, int)
        and not isinstance(thinking_budget_tokens, bool)
        else None
    )
    fields: dict[str, Any] = {}
    if key in _STRATA_THINKING_KEYS:
        # Strata parses these itself; no llama.cpp template kwargs are needed.
        if effort in _STRATA_EFFORTS:
            fields["reasoning_effort"] = effort
        if budget is not None:
            fields["reasoning_budget_tokens"] = budget
    elif key in _LLAMA_CPP_THINKING_KEYS or key in _TEMPLATE_KWARGS_THINKING_KEYS:
        if effort is not None:
            if effort in _TEMPLATE_SAFE_EFFORTS:
                template_kwargs: dict[str, Any] = {"reasoning_effort": effort}
                if effort == "none":
                    template_kwargs["enable_thinking"] = False
                fields["chat_template_kwargs"] = template_kwargs
            else:
                logger.debug(
                    "reasoning effort '{}' is not consumable by strict chat "
                    "templates; dropped from chat_template_kwargs",
                    effort,
                )
        if budget is not None and key in _LLAMA_CPP_THINKING_KEYS:
            fields["reasoning_budget_tokens"] = budget
        if budget is not None and key in _TEMPLATE_KWARGS_THINKING_KEYS:
            logger.debug(
                "thinking budget not supported for provider {}; dropped",
                key,
            )
    elif key in _VLLM_THINKING_KEYS:
        if effort is not None:
            fields["reasoning_effort"] = effort
            if effort in _TEMPLATE_SAFE_EFFORTS:
                fields["chat_template_kwargs"] = {"reasoning_effort": effort}
            else:
                logger.debug(
                    "reasoning effort '{}' is not consumable by strict chat "
                    "templates; dropped from chat_template_kwargs",
                    effort,
                )
        if budget is not None:
            logger.debug(
                "thinking budget not supported for provider {}; dropped",
                key,
            )
    elif key in _CUSTOM_OPENAI_THINKING_KEYS:
        if effort is not None:
            fields["reasoning_effort"] = effort
        if budget is not None:
            logger.debug(
                "thinking budget not supported for provider {}; dropped",
                key,
            )
    return fields


def _handler_keys(handler_keys: Collection[str] | None = None) -> frozenset[str]:
    """Return supported ``chat_api_call`` execution keys."""
    if handler_keys is not None:
        return frozenset(handler_keys)

    from tldw_chatbook.Chat.Chat_Functions import API_CALL_HANDLERS

    return frozenset(API_CALL_HANDLERS)


def resolve_console_provider_identity(
    provider: str | None,
    *,
    handler_keys: Collection[str] | None = None,
) -> ConsoleProviderIdentity:
    """Resolve Console provider display, readiness, and execution keys.

    Args:
        provider: Raw provider name from config or Console controls.
        handler_keys: Optional ``chat_api_call`` handler keys for deterministic
            tests or side-effect-free callers.

    Returns:
        Resolved provider identity describing display, readiness, and execution
        keys plus whether the provider is supported.
    """
    raw_provider = (provider or "").strip()
    display_key = provider_config_key(raw_provider)
    exact_key = raw_provider.lower()

    # ADR-343: a custom-ep id addresses a registry entry that only
    # app_config-holding seams can resolve (``entry_for`` in
    # ``custom_endpoint_registry``). Importing that module here would cycle
    # (registry -> console_session_settings -> this module), so this is a
    # deliberately minimal inline prefix check: an unresolvable custom-ep id
    # degrades to the generic OpenAI-compatible family instead of an unknown
    # provider, and registry-aware seams override it with the entry's family.
    if raw_provider.startswith("custom-ep:") and len(raw_provider) > len("custom-ep:"):
        return ConsoleProviderIdentity(
            display_key=raw_provider,
            readiness_key="custom",
            execution_key="custom",
            is_supported=True,
            uses_direct_llama_path=False,
        )

    if (
        exact_key in DIRECT_CONSOLE_PROVIDER_KEYS
        or display_key in DIRECT_CONSOLE_PROVIDER_KEYS
    ):
        direct_key = (
            exact_key if exact_key in DIRECT_CONSOLE_PROVIDER_KEYS else display_key
        )
        return ConsoleProviderIdentity(
            display_key=direct_key,
            readiness_key=direct_key,
            execution_key=direct_key,
            is_supported=True,
            uses_direct_llama_path=True,
        )

    handlers = _handler_keys(handler_keys)
    normalized_handler_keys = {
        provider_config_key(handler_key): handler_key for handler_key in handlers
    }
    handler_exact_key = (
        exact_key
        if exact_key in handlers
        else normalized_handler_keys.get(display_key, exact_key)
    )
    readiness_key = _EXECUTION_TO_READINESS_ALIASES.get(handler_exact_key, display_key)
    execution_key = _READINESS_TO_EXECUTION_ALIASES.get(readiness_key)
    if execution_key is None:
        execution_key = (
            handler_exact_key if handler_exact_key in handlers else readiness_key
        )

    return ConsoleProviderIdentity(
        display_key=display_key,
        readiness_key=readiness_key,
        execution_key=execution_key,
        is_supported=execution_key in handlers,
        uses_direct_llama_path=False,
    )


def supported_console_provider_catalog(
    handler_keys: Collection[str] | None = None,
) -> tuple[ConsoleProviderCatalogEntry, ...]:
    """Return Console-sendable provider catalog entries for Settings.

    Args:
        handler_keys: Optional ``chat_api_call`` handler keys for deterministic
            tests or side-effect-free callers.

    Returns:
        Stable, de-duplicated provider entries keyed by readiness/config key.
    """
    handlers = _handler_keys(handler_keys)
    entries: dict[str, ConsoleProviderCatalogEntry] = {}
    for handler_key in sorted(handlers):
        identity = resolve_console_provider_identity(
            handler_key,
            handler_keys=handlers,
        )
        if not identity.is_supported:
            continue
        entries.setdefault(
            identity.readiness_key,
            ConsoleProviderCatalogEntry(
                readiness_key=identity.readiness_key,
                execution_key=identity.execution_key,
                display_name=provider_display_name(identity.readiness_key),
                requires_api_key=identity.readiness_key
                in PROVIDERS_REQUIRING_API_KEY_KEYS,
                uses_direct_llama_path=identity.uses_direct_llama_path,
            ),
        )
    return tuple(sorted(entries.values(), key=lambda entry: entry.readiness_key))


def supported_console_provider_readiness_keys(
    handler_keys: Collection[str] | None = None,
) -> frozenset[str]:
    """Return readiness keys supported by Console provider execution.

    Args:
        handler_keys: Optional ``chat_api_call`` handler keys for deterministic
            tests or side-effect-free callers.

    Returns:
        Set of normalized readiness keys whose providers can be sent from
        Console.
    """
    handlers = _handler_keys(handler_keys)
    return frozenset(
        resolve_console_provider_identity(
            handler_key,
            handler_keys=handlers,
        ).readiness_key
        for handler_key in handlers
    )


@dataclass
class _WarmState:
    """One gateway's warms (P0 review round 2): what is in flight, what resolved."""

    #: Chat -> whether a trigger arrived while its warm runs; it then runs
    #: once more (not once per trigger), for a target changed meanwhile.
    queued: dict[str, bool] = field(default_factory=dict)
    #: Chat -> (its settings' window key, the send's resolved window key):
    #: keys carry a credential digest, never the key (PR #4319 review), for
    #: the ``_WARM_RESOLVED_MAX`` chats warmed most recently.
    resolved: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = field(
        default_factory=dict
    )


_WARM_STATES: WeakKeyDictionary[Any, _WarmState] = WeakKeyDictionary()
#: A forgotten chat costs one more warm when it opens, never a wrong window.
_WARM_RESOLVED_MAX = 64


def warm_session_context_window(
    runtime: Any, session_id: str | None, *, opened: bool = False
) -> None:
    """Start the probe for a chat's chosen server window, off the send path.

    TASK-47843: a send attaches only a window already cached, so the first
    send after a chat opened or its model was chosen always planned against
    the unverified fallback (4,096 tokens for a self-hosted server). The
    runtime calls this on session activation (``opened``) and on every
    settings write. It runs on the app's own loop (a worker thread's
    short-lived loop would cancel the probe and leave a failure record),
    never blocks or raises, and waits for ``_ui_ready``: serving-metadata
    discovery stays off the boot census (ADR-097). Review round 2: one warm
    per chat at a time, none for a write that cannot change the target, and
    no I/O on open while its window is fresh.

    Args:
        runtime: The ``ConsoleRuntime`` that owns the store and gateway.
        session_id: The chat whose selection changed or that opened.
        opened: True when the chat was opened rather than its settings written.
    """
    if not session_id:
        return
    app_loop = getattr(getattr(runtime, "app", None), "_loop", None)
    try:
        if app_loop is not None:
            app_loop.call_soon_threadsafe(_warm_when_ready, runtime, session_id, opened)
        elif get_ident() == getattr(runtime, "_receipt_owner_thread_id", None):
            asyncio.get_running_loop().call_soon(
                _warm_when_ready, runtime, session_id, opened
            )
    except RuntimeError:  # no live app loop: the chat's first send refreshes
        return


def _warm_when_ready(runtime: Any, session_id: str, opened: bool) -> None:
    if getattr(runtime, "_disposed", False):
        return
    loop = asyncio.get_running_loop()
    try:
        ui_ready = runtime.app._ui_ready
    except AttributeError:  # an app without the boot flag counts as ready
        ui_ready = True
    if not ui_ready:
        # ponytail: one 50 ms poll per pre-ready call (boot is ~1 s); coalesce
        # per runtime if a long pre-ready phase ever makes these pile up.
        loop.call_later(0.05, _warm_when_ready, runtime, session_id, opened)
        return
    gateway, store = runtime.provider_gateway, runtime.chat_store
    try:
        track = gateway.track_context_window_task
    except AttributeError:  # no gateway, or one without serving metadata
        return
    if store is None:
        return
    state = _WARM_STATES.setdefault(gateway, _WarmState())
    if session_id in state.queued:  # in flight: it runs once more when done
        state.queued[session_id] = True
        return
    state.queued[session_id] = False
    track(loop.create_task(_warm_send_target(gateway, store, session_id, opened, state)))


async def _warm_send_target(
    gateway: Any, store: Any, session_id: str, opened: bool, state: _WarmState
) -> None:
    """Warm one chat, then once more if a trigger arrived meanwhile.

    The warm that just ran already serves a chat opened meanwhile, so the
    second pass only catches a target its settings changed to.
    """
    try:
        while True:
            await _warm_once(gateway, store, session_id, opened, state)
            if not state.queued.get(session_id):
                return
            state.queued[session_id], opened = False, False
    finally:
        state.queued.pop(session_id, None)


async def _warm_once(
    gateway: Any, store: Any, session_id: str, opened: bool, state: _WarmState
) -> None:
    """Resolve the chat exactly as its send does; that schedules the probe.

    The send's model can be explicit, the configured default, or the one a
    llama.cpp server lists, so the warm uses the send's own selection builder
    and ``resolve_for_send`` rather than the settings' Model field. It is
    skipped when the settings' target is the one last resolved and, on open,
    that window is fresh or being probed.
    """
    try:
        from .console_chat_controller import (
            build_console_provider_selection_from_settings,
        )
        from .console_context_window import ContextWindowTarget

        settings = store.effective_session_settings(session_id)
        if settings is None:
            return
        inputs = gateway.context_window_warm_inputs(
            settings, state.resolved.get(session_id), opened=opened
        )
        if inputs is None:
            return
        chosen, app_config = inputs
        selection = build_console_provider_selection_from_settings(
            settings,
            app_config=app_config,
            workspace_context=store.workspace_context,
            endpoint_policy=store.session_ephemeral_endpoint_policy(session_id),
        )
        resolution = await gateway.resolve_for_send(selection)
        if resolution.ready:  # the target resolve_for_send keyed its probe by
            state.resolved.pop(session_id, None)  # most recent last
            state.resolved[session_id] = (
                chosen,
                ContextWindowTarget(
                    selection.provider,
                    resolution.readiness_key or resolution.provider,
                    resolution.base_url,
                    resolution.model or "",
                    resolution.api_key,
                ).key,
            )
            while len(state.resolved) > _WARM_RESOLVED_MAX:
                state.resolved.pop(next(iter(state.resolved)))
    except Exception as exc:  # noqa: BLE001 -- an optional warm must never raise
        logger.debug(
            "Context-window warm skipped (error_type={})", type(exc).__name__
        )
