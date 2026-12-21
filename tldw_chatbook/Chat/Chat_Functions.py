# Chat_Functions.py
# Description: Chat functions for interacting with the LLMs as chatbots
"""
This module provides a comprehensive set of functions and classes for managing chat interactions,
character data, and chat dictionaries in a multimodal chatbot system. It includes functionality
for handling API calls, saving and loading chat history, managing character cards, and processing
user input with chat dictionaries.

Key Features:
- Chat API call handling with error management and multimodal support.
- Chat history saving and exporting to JSON.
- Character card management, including saving, loading, and updating character data.
- Chat dictionary processing for keyword-based text replacement and token budget management.
"""

#
# Imports
import inspect
import json
import logging
import os
import re
import time
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    NoReturn,
    Optional,
    Tuple,
    Union,
)

#
# 3rd-party Libraries
from loguru import logger
import requests
from pydantic import BaseModel, Field, ValidationError

# Configure logger with context
logger = logger.bind(module="Chat_Functions")

#
# Local Imports
from ..Provider_Contract import (  # noqa: E402
    ChatBadRequestError,
    ChatConfigurationError,
    ChatAPIError,
    ChatProviderError,
    ChatRateLimitError,
    ChatAuthenticationError,
    ChatModelUnavailableError,
    ChatUnreadableReplyError,
    model_unavailable_error,
)
from tldw_chatbook.DB.ChaChaNotes_DB import (  # noqa: E402
    CharactersRAGDB,
)
from tldw_chatbook.LLM_Calls.LLM_API_Calls import (  # noqa: E402
    chat_with_openai,
    chat_with_anthropic,
    chat_with_cohere,
    chat_with_groq,
    chat_with_openrouter,
    chat_with_deepseek,
    chat_with_mistral,
    chat_with_huggingface,
    chat_with_google,
    chat_with_moonshot,
    chat_with_zai,
)
from tldw_chatbook.LLM_Calls.LLM_API_Calls_Local import (  # noqa: E402
    chat_with_aphrodite,
    chat_with_local_llm,
    chat_with_ollama,
    chat_with_kobold,
    chat_with_llama,
    chat_with_oobabooga,
    chat_with_tabbyapi,
    chat_with_vllm,
    chat_with_custom_openai,
    chat_with_custom_openai_2,
    chat_with_mlx_lm,
)
from tldw_chatbook.LLM_Calls.qwencloud import chat_with_qwencloud  # noqa: E402
from tldw_chatbook.provider_registry import (  # noqa: E402
    AUDITED_ENDPOINT_KEYS,
    ENGINE_RECORDS,
)
from tldw_chatbook.Utils.sensitive_llm_logging import (  # noqa: E402
    is_sensitive_llm_request,
    native_rule_transport_remaining,
    safe_llm_error_detail,
    safe_llm_exception_message,
)
from tldw_chatbook.Metrics.metrics_logger import log_counter, log_histogram  # noqa: E402
from tldw_chatbook.config import (  # noqa: E402
    is_encrypted_config_value,
    load_settings,
)
from .console_project_instructions import EPHEMERAL_ORIGIN_KEY  # noqa: E402
from .console_provider_support import CUSTOM_OPENAI_EXECUTION_KEYS  # noqa: E402
from ..Provider_Contract.provider_continuation import (  # noqa: E402
    ProviderContinuationCheckpoint,
    dump_provider_continuation_json,
    read_provider_continuation_json,
)
from ..DB.assistant_generation_state import (  # noqa: E402
    normalize_assistant_generation_state,
)
from ..Provider_Contract.thinking_blocks import (  # noqa: E402
    THINKING_EXPORT_WARNING,
    normalize_thinking_history_policy,
    thinking_envelope_to_exchange,
)

if TYPE_CHECKING:
    from .console_prepared_request import ConsoleCacheBoundary

#
####################################################################################################
#
# Functions:

# +++ Default Character Configuration +++
DEFAULT_CHARACTER_NAME = "Default Character"
DEFAULT_CHARACTER_DESCRIPTION = "This is a default character created by the system."


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object"] = Field(
        "text", description="Must be one of `text` or `json_object`."
    )


# 1. Dispatch table for handler functions
class _LazyHostedChatHandler:
    """Engine-driven dispatch entry that imports the engine on first use.

    ``hosted_provider_engine`` stays off this module's import scope so it is
    not resident at UI-ready (ADR-097 ``MAX_TLDW_MODULES_AT_UI_READY``
    ratchet). Calls, ``inspect.signature`` and attribute reads (e.g.
    ``__name__`` in the dispatch debug log) all resolve the real handler.
    """

    __slots__ = ("_record", "_handler")

    def __init__(self, record: Any) -> None:
        self._record = record
        self._handler: Callable[..., Any] | None = None

    def _resolve(self) -> Callable[..., Any]:
        if self._handler is None:
            from tldw_chatbook.LLM_Calls.hosted_provider_engine import (
                build_hosted_chat_handler,
            )

            self._handler = build_hosted_chat_handler(self._record)
        return self._handler

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._resolve()(*args, **kwargs)

    @property
    def __signature__(self) -> inspect.Signature:
        return inspect.signature(self._resolve())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._resolve(), name)


API_CALL_HANDLERS = {
    "openai": chat_with_openai,
    "anthropic": chat_with_anthropic,
    "cohere": chat_with_cohere,
    "groq": chat_with_groq,
    "openrouter": chat_with_openrouter,
    "deepseek": chat_with_deepseek,
    "mistral": chat_with_mistral,
    "mistralai": chat_with_mistral,  # Handle both 'mistral' and 'MistralAI' API types
    "google": chat_with_google,
    "huggingface": chat_with_huggingface,
    "moonshot": chat_with_moonshot,
    "zai": chat_with_zai,
    "qwencloud": chat_with_qwencloud,
    "llama_cpp": chat_with_llama,
    "strata": chat_with_llama,
    "polystrata": chat_with_llama,
    "koboldcpp": chat_with_kobold,
    "oobabooga": chat_with_oobabooga,
    "tabbyapi": chat_with_tabbyapi,
    "vllm": chat_with_vllm,
    "local-llm": chat_with_local_llm,
    "ollama": chat_with_ollama,
    "aphrodite": chat_with_aphrodite,
    "custom-openai-api": chat_with_custom_openai,
    "custom-openai-api-2": chat_with_custom_openai_2,
    "mlx_lm": chat_with_mlx_lm,
    # Map local_* provider names to their handler functions
    "local_llamacpp": chat_with_llama,
    "local_llamafile": chat_with_llama,
    "local_ollama": chat_with_ollama,
    "local_vllm": chat_with_vllm,
    "local_mlx_lm": chat_with_mlx_lm,
    "tldw_server": lambda **kw: __import__(
        "tldw_chatbook.LLM_Calls.tldw_server_gateway", fromlist=["chat_with_tldw_server"]
    ).chat_with_tldw_server(**kw),
}
# Engine-driven presets (every ``engine_driven`` registry record, including
# ``custom-hosted``) get their handler from the registry: adding a preset is
# one record, no edit here (TASK-36946.2).
API_CALL_HANDLERS.update(
    {record.key: _LazyHostedChatHandler(record) for record in ENGINE_RECORDS}
)

EPHEMERAL_GROUPING_ENDPOINTS = frozenset({"anthropic", "google"})
PROVIDERS_WITH_PROVIDER_NAME = frozenset(
    {
        "llama_cpp",
        "strata",
        "polystrata",
        "vllm",
        "ollama",
        "mlx_lm",
        "vllm_api",
        "mlx",
        "local_llamacpp",
        "local_llamafile",
        "local_vllm",
        "local_ollama",
        "local_mlx_lm",
    }
)


def _project_instruction_messages_for_handler(
    endpoint: str, messages: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Copy request rows and remove internal origin tags where not consumed."""
    preserve = endpoint in EPHEMERAL_GROUPING_ENDPOINTS
    return [
        dict(message)
        if preserve or EPHEMERAL_ORIGIN_KEY not in message
        else {
            key: value for key, value in message.items() if key != EPHEMERAL_ORIGIN_KEY
        }
        for message in messages
    ]


# Kept explicit via the provider registry (ADR-179): the set is registry-
# derived (every canonical dispatch key plus its legacy aliases), and the
# parity test still forces every newly registered chat handler through the
# sensitive auxiliary-request audit before it can silently join the dispatch
# surface.
SENSITIVE_AUXILIARY_AUDITED_ENDPOINTS = frozenset(AUDITED_ENDPOINT_KEYS)
# These installed handlers use DefaultTimeoutSession for every HTTP path.
# Engine presets share that same audited hosted transport. A new independent
# adapter must establish its native-helper transport contract before admission.
# The custom family joins through CUSTOM_OPENAI_EXECUTION_KEYS, never literals.
NATIVE_RULE_TIMEOUT_ENDPOINTS = (
    frozenset(
        {
            "openai", "anthropic", "cohere", "groq", "openrouter", "deepseek",
            "mistral", "mistralai", "google", "huggingface", "moonshot", "zai",
            "qwencloud", "tldw_server", "llama_cpp", "strata", "polystrata", "koboldcpp", "oobabooga",
            "tabbyapi", "vllm", "local-llm", "ollama", "aphrodite", "mlx_lm",
            "local_llamacpp", "local_llamafile", "local_ollama", "local_vllm",
            "local_mlx_lm",
        }
    )
    | CUSTOM_OPENAI_EXECUTION_KEYS
    | frozenset(record.key for record in ENGINE_RECORDS)
)
"""
A dispatch table mapping API endpoint names (e.g., 'openai') to their
corresponding handler functions (e.g., `chat_with_openai`). This is used by
`chat_api_call` to route requests to the appropriate LLM provider.
FIXME: The mappings and handlers should be validated for correctness.
"""

# Shared parameter map for engine-driven providers (ADR-179): the zai-parity
# key set, verified against the ``build_hosted_chat_handler`` closure signature
# (provider-invented kwargs such as ``do_sample``/``request_id`` are not mapped).
ENGINE_PROVIDER_PARAM_MAP = {
    "api_key": "api_key",
    "messages_payload": "input_data",
    "temp": "temp",
    "system_message": "system_message",
    "streaming": "streaming",
    "maxp": "maxp",  # maps to top_p
    "model": "model",
    "max_tokens": "max_tokens",
    "tools": "tools",
    "tool_choice": "tool_choice",
    "stop": "stop",
    "response_format": "response_format",
    "user_identifier": "user",
    "reasoning_effort": "reasoning_effort",
    "provider_continuations": "provider_continuations",
    "request_timeout": "request_timeout",
    "request_retries": "request_retries",
    "request_retry_delay": "request_retry_delay",
}

# 2. Parameter mapping for each provider
# Maps generic chat_api_call param name to provider-specific param name
PROVIDER_PARAM_MAP = {
    "qwencloud": {
        "messages_payload": "input_data",
        "model": "model",
        "api_key": "api_key",
        "system_message": "system_message",
        "temp": "temp",
        "streaming": "streaming",
        "topp": "topp",
        "topk": "topk",
        "max_tokens": "max_tokens",
        "seed": "seed",
        "stop": "stop",
        "logprobs": "logprobs",
        "top_logprobs": "top_logprobs",
        "presence_penalty": "presence_penalty",
        "response_format": "response_format",
        "n": "n",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "reasoning_effort": "reasoning_effort",
        "api_base_url": "api_base_url",
        "api_mode": "api_mode",
    },
    "openai": {
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",
        "system_message": "system_message",
        "streaming": "streaming",
        "maxp": "maxp",
        "model": "model",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "logprobs": "logprobs",
        "top_logprobs": "top_logprobs",
        "logit_bias": "logit_bias",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "max_tokens": "max_tokens",
        "seed": "seed",
        "stop": "stop",
        "response_format": "response_format",
        "n": "n",
        "user_identifier": "user",
        "reasoning_effort": "reasoning_effort",
        "reasoning_summary": "reasoning_summary",
        "verbosity": "verbosity",
    },
    "anthropic": {
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",
        "system_message": "system_prompt",
        "streaming": "streaming",
        "model": "model",
        "topp": "topp",
        "topk": "topk",
        "tools": "tools",
        #'tool_choice': 'tool_choice',
        "max_tokens": "max_tokens",  # Anthropic uses max_tokens
        "stop": "stop_sequences",  # Anthropic uses stop_sequences
        "thinking_effort": "thinking_effort",
        "thinking_budget_tokens": "thinking_budget_tokens",
        # Console-only opt-in for the per-turn cache_control breakpoint.
        # Deliberately absent from every other provider's map: the loop below
        # only forwards mapped keys, so non-Anthropic calls drop it silently.
        "prompt_caching": "prompt_caching",
        "console_cache_boundary": "console_cache_boundary",
    },
    "cohere": {
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",  # audit task-286: generic name is 'temp'; the 'temperature' key was dead
        "system_message": "system_prompt",
        "streaming": "streaming",
        "model": "model",
        "topp": "topp",
        "topk": "topk",
        "tools": "tools",
        #'tool_choice': 'tool_choice',
        "max_tokens": "max_tokens",
        "stop": "stop_sequences",
        "seed": "seed",
        "n": "num_generations",
        "frequency_penalty": "frequency_penalty",
        "presence_penalty": "presence_penalty",
    },
    "groq": {
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",  # generic name is 'temp' — 'temperature' was a dead key (temp silently dropped)
        "system_message": "system_message",
        "streaming": "streaming",
        "maxp": "maxp",
        "model": "model",  # Groq also uses top_p, handled by chat_with_groq
        "tools": "tools",
        "tool_choice": "tool_choice",
        "max_tokens": "max_tokens",
        "response_format": "response_format",
        "logit_bias": "logit_bias",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
    },
    "openrouter": {
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",  # audit task-286: generic name is 'temp'; the 'temperature' key was dead
        "system_message": "system_message",
        "streaming": "streaming",
        "topp": "top_p",
        "topk": "top_k",
        "minp": "min_p",  # OpenRouter expects min_p not minp
        "model": "model",
        "max_tokens": "max_tokens",
        "seed": "seed",
        "stop": "stop",
        "response_format": "response_format",
        "n": "n",
        "user_identifier": "user",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "logit_bias": "logit_bias",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "logprobs": "logprobs",
        "top_logprobs": "top_logprobs",
    },
    "tldw_server": {
        "api_key": "api_key", "api_base_url": "api_base_url", "messages_payload": "input_data",
        "temp": "temp", "system_message": "system_message", "streaming": "streaming",
        "maxp": "maxp", "topp": "topp", "model": "model", "max_tokens": "max_tokens",
        "tools": "tools", "tool_choice": "tool_choice", "stop": "stop",
        "response_format": "response_format", "user_identifier": "user",
        "reasoning_effort": "reasoning_effort", "thinking_effort": "thinking_effort",
        "thinking_budget_tokens": "thinking_budget_tokens", "request_timeout": "request_timeout",
    },
    "deepseek": {
        "reasoning_effort": "reasoning_effort",
        "api_mode": "api_mode",
        "api_key": "api_key",
        "api_base_url": "api_base_url",
        "native_prefill_request": "native_prefill_request",
        "thinking_effort": "thinking_effort",
        "messages_payload": "input_data",
        "temp": "temp",  # generic name is 'temp' — 'temperature' was a dead key (temp silently dropped)
        "system_message": "system_message",
        "streaming": "streaming",
        "topp": "topp",
        "model": "model",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "max_tokens": "max_tokens",
        "seed": "seed",
        "stop": "stop",
        "logprobs": "logprobs",
        "top_logprobs": "top_logprobs",  # if supported
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
    },
    "mistral": {
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",  # generic name is 'temp' — 'temperature' was a dead key (temp silently dropped)
        "system_message": "system_message",
        "streaming": "streaming",
        "topp": "topp",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "model": "model",
        "max_tokens": "max_tokens",
        "seed": "random_seed",  # Mistral uses random_seed
        "topk": "top_k",  # Mistral uses top_k
    },
    "mistralai": {  # Same mapping as 'mistral'
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",  # generic name is 'temp' — 'temperature' was a dead key (temp silently dropped)
        "system_message": "system_message",
        "streaming": "streaming",
        "topp": "topp",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "model": "model",
        "max_tokens": "max_tokens",
        "seed": "random_seed",  # Mistral uses random_seed
        "topk": "top_k",  # Mistral uses top_k
    },
    "google": {
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",  # generic name is 'temp' — 'temperature' was a dead key (temp silently dropped)
        "system_message": "system_message",
        "streaming": "streaming",
        "topp": "topp",
        "topk": "topk",
        "tools": "tools",
        #'tool_choice': 'tool_choice',
        "model": "model",
        "max_tokens": "max_output_tokens",
        "stop": "stop_sequences",  # List of strings
        "n": "candidate_count",
    },
    "huggingface": {
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",  # audit task-286: generic name is 'temp'; the 'temperature' key was dead
        "system_message": "system_message",
        "streaming": "streaming",
        "model": "model",
        "max_tokens": "max_tokens",
        "topp": "top_p",
        "topk": "top_k",
        "seed": "seed",
        "stop": "stop",  # often 'stop_sequences'
    },
    "llama_cpp": {  # Has api_url as a positional argument which needs special handling if not None
        "api_key_resolved": "api_key_resolved",
        "api_key": "api_key",
        "temp": "temp",  # audit task-286: was a dead 'temperature' key (temp silently dropped); handler takes temp
        "messages_payload": "input_data",
        "system_message": "system_prompt",
        "streaming": "streaming",
        "topp": "top_p",
        "topk": "top_k",
        "minp": "min_p",
        "model": "model",
        #'tools': 'tools',
        #'tool_choice': 'tool_choice',
        "max_tokens": "n_predict",  # Common for llama.cpp server
        "seed": "seed",
        "stop": "stop",  # list of strings
        "response_format": "response_format",  # if OpenAI compatible endpoint
        "logit_bias": "logit_bias",
        "n": "n_probs",  # FIXME: n_probs mapping might not be direct.
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "logprobs": "logprobs",
        "top_logprobs": "top_logprobs",
        "reasoning_effort": "reasoning_effort",
        "thinking_budget_tokens": "thinking_budget_tokens",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "chat_template_kwargs": "chat_template_kwargs",
    },
    "koboldcpp": {
        "api_key": "api_key",
        "messages_payload": "input_data",
        "llm_fixed_tokens_kobold": "fixed_tokens_mode",  # Added
        "temp": "temp",  # audit task-286: generic name is 'temp'; the 'temperature' key was dead
        "system_message": "system_message",
        "streaming": "streaming",
        "topp": "top_p",
        "topk": "top_k",
        "model": "model",
        "max_tokens": "max_length",  # or 'max_context_length'
        "stop": "stop_sequence",  # Often a list
        "n": "num_responses",
        "seed": "seed",
    },
    "oobabooga": {  # api_url also a consideration like llama.cpp
        "api_key": "api_key",
        "temp": "temp",  # audit task-286: was a dead 'temperature' key (temp silently dropped); handler takes temp
        "messages_payload": "input_data",
        "system_message": "system_prompt",  # often part of messages or specific param
        "streaming": "streaming",
        "topp": "top_p",
        "model": "model",
        "topk": "top_k",
        "minp": "min_p",
        "max_tokens": "max_tokens",  # or 'max_new_tokens'
        "seed": "seed",
        "stop": "stop",
        "response_format": "response_format",
        "n": "n",
        "user_identifier": "user_identifier",
        "logit_bias": "logit_bias",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
    },
    "tabbyapi": {
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",
        "system_message": "system_message",
        "streaming": "streaming",
        "topp": "top_p",
        "topk": "top_k",
        "minp": "min_p",
        "model": "model",
        "max_tokens": "max_tokens",
        "seed": "seed",
        "stop": "stop",
    },
    "vllm": {  # vllm_api_url consideration
        "api_key_resolved": "api_key_resolved",
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temperature",
        "system_message": "system_prompt",
        "streaming": "streaming",
        "topp": "top_p",
        "topk": "top_k",
        "minp": "min_p",
        "model": "model",
        "max_tokens": "max_tokens",
        "seed": "seed",
        "stop": "stop",
        "response_format": "response_format",
        "n": "n",
        "logit_bias": "logit_bias",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "logprobs": "logprobs",
        "top_logprobs": "top_logprobs",
        "user_identifier": "user_identifier",
        "reasoning_effort": "reasoning_effort",
        "thinking_budget_tokens": "thinking_budget_tokens",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "chat_template_kwargs": "chat_template_kwargs",
    },
    "local-llm": {
        "chat_template_kwargs": "chat_template_kwargs",
        "messages_payload": "input_data",
        "temp": "temp",
        "system_message": "system_message",
        "streaming": "streaming",
        "topp": "top_p",
        "topk": "top_k",
        "minp": "min_p",
        "model": "model",
        "max_tokens": "max_tokens",
        "seed": "seed",
        "stop": "stop",
        "reasoning_effort": "reasoning_effort",
        "thinking_budget_tokens": "thinking_budget_tokens",
    },
    "ollama": {  # api_url consideration
        "api_key_resolved": "api_key_resolved",
        "api_key": "api_key",  # api_key is not used by ollama directly, url is more important
        "messages_payload": "input_data",
        "temp": "temperature",
        "system_message": "system_message",  # Part of request body
        "streaming": "streaming",
        "topp": "top_p",
        "topk": "top_k",
        "model": "model",
        "max_tokens": "num_predict",  # For generate endpoint, chat might be different
        "seed": "seed",
        "stop": "stop",  # list of strings
        "response_format": "format",  # 'json' string
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "chat_template_kwargs": "chat_template_kwargs",
    },
    "aphrodite": {
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temperature",
        "system_message": "system_message",
        "streaming": "streaming",
        "topp": "top_p",
        "topk": "top_k",
        "minp": "min_p",
        "model": "model",
        "max_tokens": "max_tokens",
        "seed": "seed",
        "stop": "stop",
        "response_format": "response_format",
        "n": "n",
        "logit_bias": "logit_bias",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "logprobs": "logprobs",
        "user_identifier": "user_identifier",
    },
    "custom-openai-api": {
        "api_key": "api_key",
        "api_key_resolved": "api_key_resolved",
        "messages_payload": "input_data",
        "temp": "temp",
        "system_message": "system_message",
        "streaming": "streaming",
        "maxp": "maxp",
        "minp": "minp",
        "topk": "topk",
        "model": "model",
        "max_tokens": "max_tokens",
        "seed": "seed",
        "stop": "stop",
        "response_format": "response_format",
        "n": "n",
        "user_identifier": "user_identifier",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "logit_bias": "logit_bias",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "logprobs": "logprobs",
        "top_logprobs": "top_logprobs",
        "reasoning_effort": "reasoning_effort",
        "thinking_budget_tokens": "thinking_budget_tokens",
    },
    "custom-openai-api-2": {
        "api_key": "api_key",
        "api_key_resolved": "api_key_resolved",
        "messages_payload": "input_data",
        "temp": "temp",
        "system_message": "system_message",
        "streaming": "streaming",
        "model": "model",
        "max_tokens": "max_tokens",
        "seed": "seed",
        "stop": "stop",
        "response_format": "response_format",
        "n": "n",
        "user_identifier": "user_identifier",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "logit_bias": "logit_bias",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "logprobs": "logprobs",
        "top_logprobs": "top_logprobs",
        "reasoning_effort": "reasoning_effort",
        "thinking_budget_tokens": "thinking_budget_tokens",
    },
    "mlx_lm": {
        "api_key": "api_key",  # chat_with_mlx_lm doesn't use it, but map for consistency if passed via chat_api_call
        "messages_payload": "input_data",
        "temp": "temp",
        "system_message": "system_message",
        "streaming": "streaming",
        "model": "model",  # In chat_with_mlx_lm, 'model' parameter is the model_path
        "max_tokens": "max_tokens",
        # chat_api_call uses 'topp', 'topk', 'minp' as its generic names.
        # chat_with_mlx_lm (via _chat_with_openai_compatible_local_server) expects 'top_p', 'top_k', 'min_p'.
        "topp": "top_p",
        "topk": "top_k",
        "minp": "min_p",
        "stop": "stop",
        "seed": "seed",
        "response_format": "response_format",
        "n": "n",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "logit_bias": "logit_bias",
        "logprobs": "logprobs",
        "top_logprobs": "top_logprobs",
        "user_identifier": "user_identifier",
        "tools": "tools",
        "tool_choice": "tool_choice",
        # api_url is a direct kwarg to chat_with_mlx_lm, not typically mapped from these generic chat_api_call args.
        # It's usually derived from config within the function itself or passed via UI directly to server start.
    },
    # Local provider mappings (same as their non-local counterparts)
    "local_llamacpp": {
        "api_key_resolved": "api_key_resolved",
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",  # audit task-286: generic name is 'temp'; the 'temperature' key was dead
        "system_message": "system_prompt",
        "streaming": "streaming",
        "topp": "top_p",
        "topk": "top_k",
        "minp": "min_p",
        "model": "model",
        "max_tokens": "n_predict",
        "seed": "seed",
        "stop": "stop",
        "response_format": "response_format",
        "logit_bias": "logit_bias",
        "n": "n_probs",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "reasoning_effort": "reasoning_effort",
        "thinking_budget_tokens": "thinking_budget_tokens",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "chat_template_kwargs": "chat_template_kwargs",
    },
    "local_llamafile": {
        "api_key_resolved": "api_key_resolved",
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",  # audit task-286: generic name is 'temp'; the 'temperature' key was dead
        "system_message": "system_prompt",
        "streaming": "streaming",
        "topp": "top_p",
        "topk": "top_k",
        "minp": "min_p",
        "model": "model",
        "max_tokens": "n_predict",
        "seed": "seed",
        "stop": "stop",
        "response_format": "response_format",
        "logit_bias": "logit_bias",
        "n": "n_probs",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "reasoning_effort": "reasoning_effort",
        "thinking_budget_tokens": "thinking_budget_tokens",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "chat_template_kwargs": "chat_template_kwargs",
    },
    "local_ollama": {
        "api_key_resolved": "api_key_resolved",
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temperature",
        "system_message": "system_message",
        "streaming": "streaming",
        "model": "model",
        "topp": "top_p",
        "topk": "top_k",
        "max_tokens": "num_predict",
        "seed": "seed",
        "stop": "stop",
        "response_format": "format",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "chat_template_kwargs": "chat_template_kwargs",
    },
    "local_vllm": {
        "api_key_resolved": "api_key_resolved",
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temperature",
        "system_message": "system_prompt",
        "streaming": "streaming",
        "model": "model",
        "topk": "top_k",
        "topp": "top_p",
        "minp": "min_p",
        "max_tokens": "max_tokens",
        "seed": "seed",
        "stop": "stop",
        "response_format": "response_format",
        "n": "n",
        "logit_bias": "logit_bias",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "logprobs": "logprobs",
        "user_identifier": "user_identifier",
        "reasoning_effort": "reasoning_effort",
        "thinking_budget_tokens": "thinking_budget_tokens",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "chat_template_kwargs": "chat_template_kwargs",
    },
    "local_mlx_lm": {
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",
        "system_message": "system_message",
        "streaming": "streaming",
        "model": "model",
        "max_tokens": "max_tokens",
        "topp": "top_p",
        "topk": "top_k",
        "minp": "min_p",
        "stop": "stop",
        "seed": "seed",
        "response_format": "response_format",
        "n": "n",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "logit_bias": "logit_bias",
        "logprobs": "logprobs",
        "top_logprobs": "top_logprobs",
        "user_identifier": "user_identifier",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "reasoning_effort": "reasoning_effort",
        "thinking_budget_tokens": "thinking_budget_tokens",
    },
    "moonshot": {
        "api_key": "api_key",
        "messages_payload": "input_data",
        "temp": "temp",
        "system_message": "system_message",
        "streaming": "streaming",
        "maxp": "maxp",
        "model": "model",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "max_tokens": "max_tokens",
        "seed": "seed",
        "stop": "stop",
        "response_format": "response_format",
        "n": "n",
        "user_identifier": "user",
        "reasoning_effort": "reasoning_effort",
        "provider_continuations": "provider_continuations",
        "request_timeout": "request_timeout",
        "request_retries": "request_retries",
        "request_retry_delay": "request_retry_delay",
    },
}

# Engine presets share the engine map. ``custom-hosted`` (own map below) is the
# only engine record that does not; ``zai`` is a hand-written adapter that
# happens to take the same kwargs, so it stays an explicit one-off.
PROVIDER_PARAM_MAP["zai"] = ENGINE_PROVIDER_PARAM_MAP
PROVIDER_PARAM_MAP.update(
    {
        record.key: ENGINE_PROVIDER_PARAM_MAP
        for record in ENGINE_RECORDS
        if record.key != "custom-hosted"
    }
)

# These independent providers share the local compatible adapter, not the
# Console's direct llama.cpp execution path or its thinking wire format.
PROVIDER_PARAM_MAP["strata"] = dict(PROVIDER_PARAM_MAP["llama_cpp"])
PROVIDER_PARAM_MAP["polystrata"] = dict(PROVIDER_PARAM_MAP["llama_cpp"])

# Custom-endpoint engine surface (ADR-179 Phase 2 Task 6): the legacy
# "custom-openai-api" map, copied verbatim so the swapped "custom-hosted"
# execution key accepts the legacy kwargs plus durable continuation groups
# (set/value parity is pinned by Tests/Chat/test_custom_endpoint_engine_swap.py;
# the engine closure accepts every mapped provider-side name, including
# ``user_identifier`` and the gateway's ``api_key_resolved`` decision flag).
CUSTOM_PROVIDER_PARAM_MAP = {
    "api_key": "api_key",
    "api_key_resolved": "api_key_resolved",
    "messages_payload": "input_data",
    "temp": "temp",
    "system_message": "system_message",
    "streaming": "streaming",
    "maxp": "maxp",
    "minp": "minp",
    "topk": "topk",
    "model": "model",
    "max_tokens": "max_tokens",
    "seed": "seed",
    "stop": "stop",
    "response_format": "response_format",
    "n": "n",
    "user_identifier": "user_identifier",
    "tools": "tools",
    "tool_choice": "tool_choice",
    "logit_bias": "logit_bias",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "logprobs": "logprobs",
    "top_logprobs": "top_logprobs",
    "reasoning_effort": "reasoning_effort",
    "thinking_budget_tokens": "thinking_budget_tokens",
    "provider_continuations": "provider_continuations",
}
PROVIDER_PARAM_MAP["custom-hosted"] = CUSTOM_PROVIDER_PARAM_MAP
"""
Maps generic parameter names used in `chat_api_call` to provider-specific
parameter names for each LLM API. This allows `chat_api_call` to use a
consistent interface while adapting to the idiosyncrasies of different providers.
FIXME: The mappings should be validated for correctness and completeness for each provider.
"""


def extract_response_content(resp: Any) -> str:
    """Extract the assistant text from a non-streaming ``chat_api_call`` result.

    ``chat_api_call`` returns the provider handler's full response. For the
    common OpenAI-shaped dict that is ``resp["choices"][0]["message"]["content"]``;
    some paths return a flat ``{"content": ...}``. Returns "" for any missing/
    malformed/None content. Never raises.

    Args:
        resp: A ``chat_api_call`` non-streaming return value (dict), or any value.

    Returns:
        The assistant text as a str, or "" when it cannot be found or is not a string.
    """
    if not isinstance(resp, dict):
        return resp if isinstance(resp, str) else ""
    choices = resp.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else None
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if content is None:
        content = resp.get("content")
    if not content:
        return ""
    return content if isinstance(content, str) else str(content)


def safe_endpoint_for_display(api_endpoint: Any) -> str:
    """Return an endpoint string that is safe to log, label, or raise.

    TASK-17165. `api_endpoint` is caller-supplied text, and a mis-ordered
    caller can put a CREDENTIAL there -- `BaseReranker._call_llm_impl` does
    exactly that today (TASK-17065), which is how an API key reached an
    ERROR log line, an INFO line on every call, and a metrics label.

    The rule is an ALLOWLIST, not a blocklist: a registered endpoint is safe
    by definition and prints verbatim, so real diagnostics stay readable;
    anything else is unknown-provenance text and is elided to its length.
    Pattern-matching key SHAPES would miss any credential that does not look
    like one, and this sink cannot know what it was handed.

    Args:
        api_endpoint: The raw endpoint argument, of any type.

    Returns:
        The lowercased endpoint when registered, else a redaction marker
        carrying only its length.
    """
    text = str(api_endpoint or "")
    lowered = text.lower()
    if lowered in API_CALL_HANDLERS:
        return lowered
    return f"<unrecognised endpoint, {len(text)} chars, redacted>"


#: The one label an unrecognised endpoint may contribute to metrics.
UNRECOGNISED_ENDPOINT_LABEL = "<unrecognised>"


def safe_endpoint_for_metrics(api_endpoint: Any) -> str:
    """Return a BOUNDED label for the endpoint dimension.

    TASK-17165 redacted the endpoint's VALUE from logs, labels and errors,
    and Qodo (PR #1759) caught what that left behind: the redaction marker
    embeds ``{len(text)} chars``, so N unrecognised endpoints of N different
    lengths still mint N distinct metric series. Redacting the value is not
    the same as bounding the cardinality, and this label lands in exported
    metrics where unbounded series cost memory and scrape size.

    So metrics and diagnostics diverge deliberately: a registered endpoint
    labels itself (a closed set, one series each), and everything else
    collapses to a single constant. The length stays in the LOG line, where
    it tells an operator what shape of value arrived and costs nothing.

    Args:
        api_endpoint: The raw endpoint argument, of any type.

    Returns:
        The lowercased endpoint when registered, else
        ``UNRECOGNISED_ENDPOINT_LABEL``.
    """
    lowered = str(api_endpoint or "").lower()
    return lowered if lowered in API_CALL_HANDLERS else UNRECOGNISED_ENDPOINT_LABEL


def raise_for_http_error(
    endpoint_lower: str, e: requests.exceptions.HTTPError, api_key: Optional[str]
) -> NoReturn:
    """Raise the typed chat error for a handler's HTTP status error.

    TASK-42529: one classifier for a status error raised before a handler
    returns and one a stream raises on its first read (OpenAI's).

    Args:
        endpoint_lower: The dispatched endpoint key, e.g. ``"openai"``.
        e: The status error, raised by ``raise_for_status``.
        api_key: The request's key, hidden in the provider's reason.

    Raises:
        ChatAPIError: Always; call it while ``e`` is handled, so the raised
            error's context keeps the response the Console reads a reason from.
    """
    status_code = getattr(e.response, "status_code", 500)
    # A streamed reply's body is first read here; a connection that drops
    # before it arrives makes it no body, never a status-less error.
    unreadable = (ValueError, AttributeError, requests.exceptions.RequestException)
    if status_code in {400, 404}:
        try:
            payload = e.response.json()
        except unreadable:
            payload = None
        unavailable = model_unavailable_error(endpoint_lower, status_code, payload)
        if unavailable is not None:
            raise unavailable from None
    try:
        raw_error_text = getattr(e.response, "text", None)
    except requests.exceptions.RequestException:
        raw_error_text = None
    if raw_error_text is None:
        raw_error_text = safe_llm_exception_message(e)
    error_text = str(safe_llm_error_detail(raw_error_text))
    logger.error(
        "{} API call failed; status={}; reason=http_error",
        endpoint_lower,
        status_code,
    )
    if status_code == 401:
        raise ChatAuthenticationError(
            provider=endpoint_lower,
            message=f"Authentication failed for {endpoint_lower}. Check API key. Detail: {error_text[:200]}",
        )
    elif status_code == 429:
        # TASK-25901 AC#2: carry the provider's own Retry-After when it is
        # a usable number of seconds; the retry backoff honours it.
        retry_after_header = None
        try:
            raw_retry_after = getattr(e.response, "headers", {}).get("Retry-After")
            if raw_retry_after is not None:
                retry_after_header = float(str(raw_retry_after).strip())
        except (TypeError, ValueError):
            retry_after_header = None
        from tldw_chatbook.LLM_Calls.provider_reason import rate_limit_reason

        raise ChatRateLimitError(
            provider=endpoint_lower,
            message=f"Rate limit exceeded for {endpoint_lower}. Detail: {error_text[:200]}",
            retry_after=retry_after_header,
            # TASK-34100.2 AC#18: the provider's own reason, for Console.
            provider_reason=rate_limit_reason(error_text, secrets=(api_key,)),
        )
    elif 400 <= status_code < 500:
        # Carry the REAL status: 402/403 mean the money or quota is gone,
        # which the fallback chain treats differently from a malformed
        # request (TASK-25902 review C3c). Type unchanged for catchers.
        bad_request = ChatBadRequestError(
            provider=endpoint_lower,
            message=f"Bad request to {endpoint_lower} (Status {status_code}). Detail: {error_text[:200]}",
            status_code=status_code,
        )
        # TASK-34100.28 review r2 (V2-1): the field a 400 blames, which its
        # message may not name, survives Console's content-free projection.
        # Nothing is kept for a sensitive request (code review, Minor 2).
        from tldw_chatbook.Chat.provider_error_reason import param_from_error_body

        bad_request.provider_param = (
            None
            if is_sensitive_llm_request()
            else param_from_error_body(raw_error_text)
        )
        raise bad_request
    elif 500 <= status_code < 600:
        raise ChatProviderError(
            provider=endpoint_lower,
            message=f"Error from {endpoint_lower} server (Status {status_code}). Detail: {error_text[:200]}",
            status_code=status_code,
        )
    else:
        raise ChatAPIError(
            provider=endpoint_lower,
            message=f"Unexpected HTTP status {status_code} from {endpoint_lower}. Detail: {error_text[:200]}",
            status_code=status_code,
        )


def chat_api_call(
    api_endpoint: str,
    messages_payload: List[Dict[str, Any]],  # CHANGED from input_data, prompt
    api_key: Optional[str] = None,
    temp: Optional[float] = None,
    system_message: Optional[
        str
    ] = None,  # Still passed separately, some providers might use it, others expect it in messages_payload
    streaming: Optional[bool] = None,
    minp: Optional[float] = None,
    maxp: Optional[float] = None,  # Often maps to top_p
    model: Optional[str] = None,
    topk: Optional[int] = None,
    topp: Optional[float] = None,  # Often maps to top_p
    logprobs: Optional[bool] = None,
    top_logprobs: Optional[int] = None,
    logit_bias: Optional[Dict[str, float]] = None,
    presence_penalty: Optional[float] = None,
    frequency_penalty: Optional[float] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    max_tokens: Optional[int] = None,
    seed: Optional[int] = None,
    stop: Optional[Union[str, List[str]]] = None,
    response_format: Optional[
        Dict[str, str]
    ] = None,  # Expects {'type': 'text' | 'json_object'}
    n: Optional[int] = None,
    user_identifier: Optional[
        str
    ] = None,  # Renamed from 'user' to avoid conflict with 'user' role in messages
    reasoning_effort: Optional[str] = None,
    reasoning_summary: Optional[str] = None,
    verbosity: Optional[str] = None,
    thinking_effort: Optional[str] = None,
    thinking_budget_tokens: Optional[int] = None,
    prompt_caching: Optional[bool] = None,
    llm_fixed_tokens_kobold: Optional[bool] = False,  # Added
    api_base_url: Optional[str] = None,
    api_mode: Optional[str] = None,
    provider_continuations: Tuple[ProviderContinuationCheckpoint, ...] = (),
    request_timeout: Optional[float] = None,
    request_retries: Optional[int] = None,
    request_retry_delay: Optional[float] = None,
    *,
    console_cache_boundary: "ConsoleCacheBoundary | None" = None,
    api_key_resolved: bool | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    native_prefill_request: Any = None,
):
    """
    Acts as a unified dispatcher to call various LLM API providers.

    This function routes chat requests to the appropriate LLM provider based on
    `api_endpoint`. It uses `API_CALL_HANDLERS` to find the correct handler
    function and `PROVIDER_PARAM_MAP` to translate generic parameters to
    provider-specific ones.

    Args:
        api_endpoint: The identifier for the target LLM provider (e.g., "openai", "anthropic").
        messages_payload: A list of message objects (OpenAI format: `{'role': ..., 'content': ...}`)
                          representing the conversation history and current user message.
        api_base_url: Optional request-pinned provider endpoint override.
        native_prefill_request: Runtime-only immutable native request owner.
        api_mode: Optional provider-specific external API mode. Only mapped
            providers receive this value.
        api_key: The API key for the specified provider.
        api_key_resolved: Whether a trusted caller made the final credential
            decision, including an explicit keyless decision.
        temp: Temperature for sampling, controlling randomness.
        system_message: An optional system-level instruction for the LLM. How this is
                        used depends on the provider; some prepend it to messages, others
                        have a dedicated parameter.
        streaming: Whether to stream the response from the LLM.
        minp: Minimum probability for token sampling (nucleus sampling related).
        maxp: Maximum probability for token sampling (often maps to `top_p`).
        model: The specific model to use for the LLM provider.
        topk: Top-K sampling parameter.
        topp: Top-P (nucleus) sampling parameter.
        logprobs: Whether to return log probabilities of tokens.
        top_logprobs: Number of top log probabilities to return.
        logit_bias: A dictionary to bias token generation probabilities.
        presence_penalty: Penalty for new tokens based on their presence in the text so far.
        frequency_penalty: Penalty for new tokens based on their frequency in the text so far.
        tools: A list of tools the model may call.
        tool_choice: Controls which tool the model should call.
        max_tokens: The maximum number of tokens to generate in the response.
        seed: A seed for deterministic generation, if supported.
        stop: A string or list of strings that, when generated, will cause the LLM to stop.
        response_format: Specifies the format of the response (e.g., `{'type': 'json_object'}`).
        n: The number of chat completion choices to generate.
        user_identifier: An identifier for the end-user, for tracking or moderation purposes.
        reasoning_effort: Provider-specific reasoning effort for OpenAI-compatible reasoning models.
        reasoning_summary: Provider-specific reasoning summary setting for OpenAI-compatible reasoning models.
        verbosity: Provider-specific response verbosity setting for OpenAI-compatible reasoning models.
        thinking_effort: Provider-specific thinking level for Anthropic-style thinking models.
        thinking_budget_tokens: Optional thinking token budget for Anthropic-style thinking models.
        prompt_caching: Anthropic-only opt-in for the per-turn `cache_control`
            breakpoint (multi-turn callers such as the Console gateway). Only
            `PROVIDER_PARAM_MAP["anthropic"]` maps it, so it is silently
            dropped for every other provider.
        console_cache_boundary: Private verified clean-history boundary; only the
            Anthropic adapter consumes it, never a request JSON field.

    Returns:
        The LLM's response. This can be a string for non-streaming responses or
        a generator for streaming responses. The exact type depends on the
        underlying provider's handler function.

    Raises:
        ValueError: If the `api_endpoint` is unsupported or if there's a parameter issue.
        ChatAuthenticationError: If authentication with the provider fails (e.g., invalid API key).
        ChatRateLimitError: If the provider's rate limit is exceeded.
        ChatBadRequestError: If the request to the provider is malformed or invalid.
        ChatProviderError: If the provider's server returns an error or there's a network issue.
        ChatConfigurationError: If there's a configuration issue for the specified provider.
        ChatAPIError: For other unexpected API-related errors.
        requests.exceptions.HTTPError: Propagated from underlying HTTP requests if not caught and re-raised.
        requests.exceptions.RequestException: For network errors during the request.
        :rtype: str | dict | Generator[str, Any, None]
    """
    endpoint_lower = api_endpoint.lower()
    if (
        native_rule_transport_remaining() is not None
        and endpoint_lower not in NATIVE_RULE_TIMEOUT_ENDPOINTS
    ):
        raise ChatConfigurationError(
            "Native response-rule helpers are unavailable for this provider."
        )
    if native_prefill_request is not None and endpoint_lower != "deepseek":
        from tldw_chatbook.Chat.reasoning_prefill import PrefillUnsupportedError

        raise PrefillUnsupportedError("Native prefill provider changed.")
    # TASK-17165: never echo the raw value -- these two fire on EVERY call,
    # not just failures, and the label additionally lands in exported
    # metrics (where it is also an unbounded-cardinality hazard).
    endpoint_display = safe_endpoint_for_display(api_endpoint)
    logger.info(f"Chat API Call - Routing to endpoint: {endpoint_display}")
    # The LABEL is bounded (Qodo PR-1759); the log line above keeps the
    # length. Redacting a value and bounding a dimension are different jobs.
    log_counter(
        "chat_api_call_attempt",
        labels={"api_endpoint": safe_endpoint_for_metrics(api_endpoint)},
    )
    start_time = time.time()

    handler = API_CALL_HANDLERS.get(endpoint_lower)
    if not handler:
        logger.error(f"Unsupported API endpoint requested: {endpoint_display}")
        # The message lists what IS valid instead of echoing what was passed:
        # more useful for a genuine typo, and safe when the value is a
        # credential (TASK-17165).
        raise ValueError(
            f"Unsupported API endpoint: {endpoint_display}. "
            f"Valid endpoints: {', '.join(sorted(API_CALL_HANDLERS))}"
        )

    messages_payload = _project_instruction_messages_for_handler(
        endpoint_lower, messages_payload
    )

    # TASK-34100.4: still-encrypted `enc:` ciphertext (a locked or undecrypted
    # config) is never a credential. Dropping it lets the handler report the
    # key as missing instead of sending ciphertext as a bearer token.
    if is_encrypted_config_value(api_key):
        logger.warning(
            "Chat API Call - ignoring an API key that is still encrypted; "
            "unlock or re-enter the key."
        )
        api_key = None

    # Generic parameters available from chat_api_call, derived from the
    # function's own signature so the dispatcher can never drift from it —
    # a hand-maintained dict here previously allowed map keys that existed
    # on the signature but were still silently dropped (PR #668 review).
    available_generic_params = {
        name: value
        for name, value in locals().items()
        if name in _CHAT_API_GENERIC_PARAMS
    }
    call_kwargs = project_chat_handler_kwargs(endpoint_lower, available_generic_params)
    params_map = PROVIDER_PARAM_MAP.get(endpoint_lower, {})

    if call_kwargs.get(params_map.get("api_key", "api_key")):
        logger.info("Debug - Chat API Call - API key provided.")

    try:
        logger.debug(
            f"Calling handler {handler.__name__} with kwargs: { {k: (type(v) if k != params_map.get('api_key') else 'key_hidden') for k, v in call_kwargs.items()} }"
        )
        response = handler(**call_kwargs)

        call_duration = time.time() - start_time
        log_histogram(
            "chat_api_call_duration",
            call_duration,
            labels={"api_endpoint": endpoint_lower},
        )
        log_counter("chat_api_call_success", labels={"api_endpoint": endpoint_lower})

        # Provider handlers disagree on return shape: cloud and local
        # OpenAI-compatible handlers return the raw normalized response DICT
        # (tool_calls, finish_reason, usage -- the Console gateway parses
        # all of these), so chat_api_call must pass dicts through UNCHANGED
        # (an earlier normalization to content strings here broke the
        # Console's tool/continuation paths). String-expecting consumers
        # extract content via ``chat_reply_text`` (task-16331 correction).
        # Usage recording reads the dict without altering it.
        if isinstance(response, dict):
            choices = response.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                message = choices[0].get("message")
                content = message.get("content") if isinstance(message, dict) else None
                if isinstance(content, str):
                    usage = response.get("usage")
                    if not isinstance(usage, dict):
                        usage = {}  # absent usage -> estimates path, not an AttributeError
                    try:
                        from .usage_recorder import active_recorder

                        recorder = active_recorder()
                        # Providers normalize to the OpenAI chat shape but
                        # may keep their own usage field names (Anthropic:
                        # input_tokens/output_tokens); OpenAI names win when
                        # both are present (task-16335). Exact counts when
                        # the provider reported usage, estimates otherwise.
                        usage_prompt = usage.get("prompt_tokens")
                        if usage_prompt is None:
                            usage_prompt = usage.get("input_tokens")
                        usage_completion = usage.get("completion_tokens")
                        if usage_completion is None:
                            usage_completion = usage.get("output_tokens")
                        if (
                            recorder is not None
                            and isinstance(usage, dict)
                            and (
                                usage_prompt is not None or usage_completion is not None
                            )
                        ):
                            recorder.record_usage(
                                prompt_tokens=usage_prompt,
                                completion_tokens=usage_completion,
                            )
                        elif recorder is not None:
                            recorder.record_exchange(
                                prompt_text=_estimate_prompt_text(
                                    messages_payload, system_message
                                ),
                                completion_text=content,
                            )
                    except Exception:  # noqa: BLE001 - accounting must never break a call
                        logger.debug("usage recording skipped", exc_info=True)

        if isinstance(response, str):
            logger.debug(
                f"Debug - Chat API Call - Response type=str; length={len(response)}"
            )
            # task-16329: token-usage plumbing. When a usage scope is active
            # (research budget ledger), record estimated prompt/completion
            # tokens for this exchange. One contextvar get when no scope is
            # active -- zero behavior change for every other caller.
            try:
                from .usage_recorder import active_recorder

                recorder = active_recorder()
                if recorder is not None:
                    recorder.record_exchange(
                        prompt_text=_estimate_prompt_text(
                            messages_payload, system_message
                        ),
                        completion_text=response,
                    )
            except Exception:  # noqa: BLE001 - accounting must never break a call
                logger.debug("usage recording skipped", exc_info=True)
        elif hasattr(response, "__iter__") and not isinstance(
            response, (str, bytes, dict)
        ):
            logger.debug("Debug - Chat API Call - Response: Streaming Generator")
        else:
            logger.debug(f"Debug - Chat API Call - Response Type: {type(response)}")
        return response

    # --- Exception Mapping (copied from your original, ensure it's still relevant) ---
    except requests.exceptions.HTTPError as e:
        raise_for_http_error(endpoint_lower, e, api_key)
    except requests.exceptions.RequestException as e:
        # TASK-34100.2 AC#18: every shipped requests-based chat handler now
        # mounts chat_transport_retry (no 429 retry; the last 5xx is
        # returned) or, like OpenAI's non-streaming call, no retry at all,
        # so none raises RetryError for a status. A handler added
        # later with its own urllib3 retry would, when the provider kept
        # answering one status -- that is the provider's answer, not a
        # network failure: a 429 is a rate limit, a 5xx keeps its status.
        from tldw_chatbook.LLM_Calls.chat_transport_retry import (
            exhausted_retry_status,
        )

        exhausted_status = exhausted_retry_status(e)
        if exhausted_status == 429:
            logger.error(
                "{} API call failed; status=429; reason=retries_exhausted",
                endpoint_lower,
            )
            raise ChatRateLimitError(
                provider=endpoint_lower,
                message=f"Rate limit exceeded for {endpoint_lower} (Status 429).",
            ) from e
        if exhausted_status is not None and 500 <= exhausted_status < 600:
            logger.error(
                "{} API call failed; status={}; reason=retries_exhausted",
                endpoint_lower,
                exhausted_status,
            )
            raise ChatProviderError(
                provider=endpoint_lower,
                message=(
                    f"Error from {endpoint_lower} server (Status "
                    f"{exhausted_status}) after retries."
                ),
                status_code=exhausted_status,
            ) from e
        logger.error(
            "Network error connecting to {}; error_type={}",
            endpoint_lower,
            type(e).__name__,
        )
        error_detail = safe_llm_exception_message(e)
        raise ChatProviderError(
            provider=endpoint_lower,
            message=f"Network error: {error_detail}",
            status_code=504,
        )
    except (
        ChatAuthenticationError,
        ChatRateLimitError,
        ChatBadRequestError,
        ChatConfigurationError,
        ChatProviderError,
        ChatAPIError,
    ) as e_chat_direct:
        # This catches cases where the handler itself has already processed an error
        # (e.g. non-HTTP error, or it decided to raise a specific Chat*Error type)
        # and raises one of our custom exceptions.
        status_code = getattr(e_chat_direct, "status_code", 0)
        logger.error(
            "Handler for {} directly raised; error_type={}; status={}",
            endpoint_lower,
            type(e_chat_direct).__name__,
            status_code,
        )
        if is_sensitive_llm_request():
            safe_message = f"{type(e_chat_direct).__name__} from {endpoint_lower}."
            if isinstance(e_chat_direct, ChatAuthenticationError):
                raise ChatAuthenticationError(
                    provider=endpoint_lower, message=safe_message
                ) from None
            if isinstance(e_chat_direct, ChatRateLimitError):
                raise ChatRateLimitError(
                    provider=endpoint_lower, message=safe_message
                ) from None
            if isinstance(e_chat_direct, ChatBadRequestError):
                from tldw_chatbook.Chat.provider_error_reason import (
                    rejected_sent_tool,
                )

                rewritten = ChatBadRequestError(
                    provider=endpoint_lower, message=safe_message
                )
                # TASK-33621.26: the one fact kept from the text this rewrite
                # drops -- which sent tool the provider blamed, by its sent
                # name only -- so the Console card can name it. A failure
                # here must not escape: it would carry the unsevered chain.
                try:
                    rewritten.rejected_tool = rejected_sent_tool(
                        e_chat_direct, tools
                    )
                except Exception:  # noqa: BLE001 - classification is optional
                    rewritten.rejected_tool = None
                raise rewritten from None
            if isinstance(e_chat_direct, ChatConfigurationError):
                # task-32342: keep the carried status. Dropping it here
                # restored the 500 default under the sensitive policy, and a
                # client-side request-preparation failure carries none.
                # TASK-32369 (Qodo #2974): keep the failed field too, or a
                # sensitive run's local refusal loses the field Console names.
                raise ChatConfigurationError(
                    provider=endpoint_lower,
                    message=safe_message,
                    status_code=status_code,
                    field=getattr(e_chat_direct, "field", None),
                ) from None
            if isinstance(e_chat_direct, ChatModelUnavailableError):
                raise ChatModelUnavailableError(provider=endpoint_lower, status_code=status_code) from None
            if isinstance(e_chat_direct, ChatUnreadableReplyError):  # TASK-34100.5.2
                raise ChatUnreadableReplyError(provider=endpoint_lower, message=safe_message) from None
            if isinstance(e_chat_direct, ChatProviderError):
                raise ChatProviderError(
                    provider=endpoint_lower,
                    message=safe_message,
                    status_code=status_code,
                ) from None
            raise ChatAPIError(
                provider=endpoint_lower,
                message=safe_message,
                status_code=status_code,
            ) from None
        raise e_chat_direct  # Re-raise the specific error
    except (ValueError, TypeError, KeyError) as e:
        logger.error(
            "Chat API call setup failed for {}; error_type={}; "
            "reason=invalid_parameter",
            endpoint_lower,
            type(e).__name__,
        )
        error_type = "Configuration/Parameter Error"
        if "Unsupported API endpoint" in str(e):
            safe_endpoint = safe_endpoint_for_display(endpoint_lower)
            raise ChatConfigurationError(
                provider=safe_endpoint,
                message=f"Unsupported API endpoint: {safe_endpoint}",
            )
        else:
            error_detail = safe_llm_exception_message(e)
            raise ChatBadRequestError(
                provider=endpoint_lower,
                message=f"{error_type} for {endpoint_lower}: {error_detail}",
            )
    except Exception as e:
        logger.error(
            "Unexpected internal error in chat_api_call for {}; error_type={}",
            endpoint_lower,
            type(e).__name__,
        )
        error_detail = safe_llm_exception_message(e)
        raise ChatAPIError(
            provider=endpoint_lower,
            message=(
                "An unexpected internal error occurred in chat_api_call for "
                f"{endpoint_lower}: {error_detail}"
            ),
            status_code=500,
        )


def _estimate_prompt_text(messages_payload: Any, system_message: Optional[str]) -> str:
    """Text used for ESTIMATED prompt tokens (task-16814): the system
    message is part of the prompt and must count; multimodal content lists
    contribute only their text parts so base64 image payloads cannot
    explode the estimate."""
    parts: list = []
    if system_message:
        parts.append(str(system_message))
    for message in messages_payload or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(
                str(item.get("text") or "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            )
    return "\n".join(part for part in parts if part)


def chat_reply_text(response: Any) -> str:
    """Best-effort assistant text out of one ``chat_api_call`` reply
    (task-16331 correction).

    Provider handlers disagree on shape: handlers returning strings pass
    through; handlers returning OpenAI-shaped response dicts (cloud AND
    local OpenAI-compatible providers -- tool_calls/finish_reason/usage for
    the Console gateway) extract ``choices[0].message.content`` (or the
    legacy ``choices[0].text``). Anything unparseable yields "" so string
    consumers' existing falsy/fallback handling applies -- never a dict
    that would silently fail every downstream parse.
    """
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        choices = response.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    return content
            text = choices[0].get("text")
            if isinstance(text, str):
                return text
    return ""


_CHAT_API_GENERIC_PARAMS = frozenset(inspect.signature(chat_api_call).parameters) - {
    "api_endpoint"
}
"""The dispatcher's generic parameter names — the single source of truth is
``chat_api_call``'s own signature (see ``available_generic_params``)."""


def project_chat_handler_kwargs(
    api_endpoint: str,
    generic_values: Mapping[str, Any],
) -> Dict[str, Any]:
    """Project generic dispatcher values through Chatbook-owned provider rules."""

    endpoint = api_endpoint.lower()
    params_map = PROVIDER_PARAM_MAP.get(endpoint, {})
    bound = inspect.signature(chat_api_call).bind_partial(
        api_endpoint=endpoint, **dict(generic_values)
    )
    bound.apply_defaults()
    available = {
        name: value
        for name, value in bound.arguments.items()
        if name in _CHAT_API_GENERIC_PARAMS
    }
    messages = available.get("messages_payload")
    if not isinstance(messages, list):
        raise TypeError("messages_payload must be a list")
    available["messages_payload"] = _project_instruction_messages_for_handler(
        endpoint, messages
    )
    projected = {
        provider_name: available[generic_name]
        for generic_name, provider_name in params_map.items()
        if generic_name in available and available[generic_name] is not None
    }
    if available.get("api_base_url") is not None:
        projected["api_base_url"] = available["api_base_url"]
    if endpoint in PROVIDERS_WITH_PROVIDER_NAME:
        projected["provider_name"] = endpoint
    return projected


def _debug_dump_llm_payload_summary(
    llm_messages_payload: List[Dict[str, Any]],
) -> None:
    """Emit the DEBUG-only per-message summary of the final LLM payload (task-20b).

    The call site guards this with the root logger's DEBUG level so the
    per-message summary work (part scans + ``", ".join``) is skipped entirely
    when DEBUG is disabled; module-level ``logging.debug`` delegates to that
    same root logger, so the guard suppresses exactly the emissions the
    unguarded loop would have dropped anyway.
    """

    logging.debug("Debug - Chat Function - Final LLM payload structure:")
    for i, msg_p in enumerate(llm_messages_payload):
        content_log = []
        if isinstance(msg_p.get("content"), list):
            for part_c in msg_p["content"]:
                if part_c.get("type") == "text":
                    content_log.append(f"text(length={len(part_c.get('text', ''))})")
                elif part_c.get("type") == "image_url":
                    image_url_value = part_c.get("image_url", {}).get("url", "")
                    content_log.append(f"image_url(length={len(image_url_value)})")
        logging.debug(
            "  Msg %d: content_type=%s; parts=[%s]",
            i,
            type(msg_p.get("content")).__name__,
            ", ".join(content_log),
        )


def _load_post_gen_dict_entries(dict_path: str) -> Dict[str, str]:
    """Load cached replacements through the parser's current source admission."""
    return parse_user_dict_markdown_file(str(dict_path))


def chat(
    message: str,
    history: List[Dict[str, Any]],
    media_content: Optional[Dict[str, str]],
    selected_parts: List[str],
    api_endpoint: str,
    api_key: Optional[str],
    custom_prompt: Optional[str],
    temperature: float,
    system_message: Optional[str] = None,
    streaming: bool = False,
    minp: Optional[float] = None,
    maxp: Optional[float] = None,
    model: Optional[str] = None,
    topp: Optional[float] = None,
    topk: Optional[int] = None,
    chatdict_entries: Optional[List[Any]] = None,  # Should be List[ChatDictionary]
    max_tokens: int = 500,
    strategy: str = "sorted_evenly",
    current_image_input: Optional[Dict[str, str]] = None,
    image_history_mode: str = "tag_past",
    llm_max_tokens: Optional[int] = None,
    llm_seed: Optional[int] = None,
    llm_stop: Optional[Union[str, List[str]]] = None,
    llm_response_format: Optional[Dict[str, str]] = None,
    llm_n: Optional[int] = None,
    llm_user_identifier: Optional[str] = None,
    llm_logprobs: Optional[bool] = None,
    llm_top_logprobs: Optional[int] = None,
    llm_logit_bias: Optional[Dict[str, float]] = None,
    llm_presence_penalty: Optional[float] = None,
    llm_frequency_penalty: Optional[float] = None,
    llm_tools: Optional[List[Dict[str, Any]]] = None,
    llm_tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    llm_fixed_tokens_kobold: Optional[bool] = False,  # Added
    strip_thinking_tags: bool = True,  # Added for thinking tag stripping
) -> Union[str, Any]:  # Any for streaming generator
    """
    Orchestrates a chat interaction with an LLM, handling message processing,
    RAG, multimodal content, and chat dictionary features.

    This function prepares the `messages_payload` in OpenAI format, including
    history, current user message (with optional RAG and image), and then
    calls `chat_api_call` to get the LLM's response.

    Args:
        message: The current text message from the user.
        history: A list of previous messages in OpenAI format
                 (e.g., `[{'role': 'user', 'content': '...'}, {'role': 'assistant', 'content': '...'}]`).
                 Content can be simple text or a list of multimodal parts.
        media_content: A dictionary containing RAG content (e.g., `{'summary': '...', 'transcript': '...'}`).
        selected_parts: A list of keys from `media_content` to include as RAG.
        api_endpoint: Identifier for the target LLM provider.
        api_key: API key for the provider.
        custom_prompt: An additional prompt/instruction to prepend to the user's current message.
        temperature: LLM sampling temperature.
        system_message: A system-level instruction for the LLM. Passed to `chat_api_call`.
        streaming: Whether to stream the LLM response.
        minp: Min-P sampling parameter for the LLM.
        maxp: Max-P (often Top-P) sampling parameter for the LLM.
        model: The specific LLM model to use.
        topp: Top-P (nucleus) sampling parameter for the LLM.
        topk: Top-K sampling parameter for the LLM.
        chatdict_entries: A list of `ChatDictionary` objects for keyword replacement/expansion.
        max_tokens: Max tokens for chat dictionary content processing (not LLM response).
        strategy: Strategy for applying chat dictionary entries (e.g., "sorted_evenly").
        current_image_input: An optional dictionary for the current image being sent by the user,
                             in the format `{'base64_data': '...', 'mime_type': 'image/png'}`.
        image_history_mode: How to handle images from past messages:
                            "send_all": Send all past images.
                            "send_last_user_image": Send only the last image sent by a user.
                            "tag_past": Replace past images with a textual tag (e.g., "<image: prior_history.png>").
                            "ignore_past": Do not include any past images.
        llm_max_tokens: Max tokens for the LLM to generate in its response.
        llm_seed: Seed for LLM generation.
        llm_stop: Stop sequence(s) for LLM generation.
        llm_response_format: Desired response format from LLM (e.g., JSON object).
                             Passed as a dictionary, e.g., `{"type": "json_object"}`.
        llm_n: Number of LLM completion choices to generate.
        llm_user_identifier: User identifier for LLM API call.
        llm_logprobs: Whether LLM should return log probabilities.
        llm_top_logprobs: Number of top log probabilities for LLM to return.
        llm_logit_bias: Logit bias for LLM token generation.
        llm_presence_penalty: Presence penalty for LLM generation.
        llm_frequency_penalty: Frequency penalty for LLM generation.
        llm_tools: Tools for LLM function calling.
        llm_tool_choice: Tool choice for LLM function calling.

    Returns:
        The LLM's response, either as a string (non-streaming) or a generator
        (streaming).

    Raises:
        ChatAPIError: The Chat*Error family raised by ``chat_api_call``
            (authentication, rate limit, bad request, provider, model
            unavailable, configuration) propagates unchanged on failure.
        Exception: Any other internal error (e.g. payload ``ValidationError``)
            propagates as-is. Failures are never stringified into the reply.
    """
    log_counter(
        "chat_attempt_multimodal",
        labels={"api_endpoint": api_endpoint, "image_mode": image_history_mode},
    )
    start_time = time.time()

    try:
        logging.info(
            "Debug - Chat Function - Input type=%s; length=%d; image_provided=%s",
            type(message).__name__,
            len(message),
            bool(current_image_input),
        )
        if current_image_input:
            logging.info(
                "DEBUG: current_image_input type=%s; key_count=%d",
                type(current_image_input).__name__,
                len(current_image_input)
                if isinstance(current_image_input, dict)
                else 0,
            )
            if isinstance(current_image_input, dict):
                logging.info(
                    "DEBUG: image has_base64_data=%s; has_mime_type=%s",
                    bool(current_image_input.get("base64_data")),
                    bool(current_image_input.get("mime_type")),
                )
        logging.info(
            f"Debug - Chat Function - History length: {len(history)}, Image History Mode: {image_history_mode}"
        )
        logging.info(
            "Debug - Chat Function - LLM options: max_tokens=%s; seed_set=%s; "
            "stop_type=%s; n=%s; user_identifier_set=%s; logprobs=%s; "
            "top_logprobs=%s",
            llm_max_tokens,
            llm_seed is not None,
            type(llm_stop).__name__ if llm_stop is not None else "none",
            llm_n,
            llm_user_identifier is not None,
            llm_logprobs,
            llm_top_logprobs,
        )
        logging.info(
            "Debug - Chat Function - Structured options: logit_bias_count=%d; "
            "presence_penalty=%s; frequency_penalty=%s; tools_count=%d; "
            "tool_choice_type=%s; response_format_type=%s",
            len(llm_logit_bias or {}),
            llm_presence_penalty,
            llm_frequency_penalty,
            len(llm_tools or []),
            type(llm_tool_choice).__name__ if llm_tool_choice is not None else "none",
            type(llm_response_format).__name__
            if llm_response_format is not None
            else "none",
        )

        # Ensure selected_parts is a list
        if not isinstance(selected_parts, (list, tuple)):
            selected_parts = [selected_parts] if selected_parts else []

        # Process message with Chat Dictionary (text only for now)
        processed_text_message = message
        if chatdict_entries and message:
            dict_start_time = time.time()
            processed_text_message = process_user_input(
                message, chatdict_entries, max_tokens=max_tokens, strategy=strategy
            )
            dict_duration = time.time() - dict_start_time
            log_histogram(
                "chat_dictionary_processing_duration",
                dict_duration,
                labels={"api_endpoint": api_endpoint},
            )
            log_counter(
                "chat_dictionary_applied", labels={"api_endpoint": api_endpoint}
            )

        # --- Construct messages payload for the LLM API (OpenAI format) ---
        llm_messages_payload: List[Dict[str, Any]] = []

        # PHILOSOPHY:
        # `chat()` prepares the `llm_messages_payload` (user/assistant turns with multimodal content).
        # `chat()` also collects the `system_message`.
        # `chat_api_call()` receives both `llm_messages_payload` and the separate `system_message`.
        # `chat_api_call()` then dispatches these to the specific provider function (e.g., `chat_with_openai`).
        # The provider function (e.g., `chat_with_openai`) is responsible for:
        #   1. Taking the `messages` (which is `llm_messages_payload`).
        #   2. Taking the `system_message` parameter.
        #   3. If `system_message` is provided, *it* prepends `{"role": "system", "content": system_message}`
        #      to the `messages` list *if* that's how its API works (like OpenAI).
        #   4. Or, if its API takes system message as a separate top-level parameter (like Anthropic's `system_prompt`),
        #      it uses it directly there.
        # This way, `chat()` doesn't need to know the specifics of each API for system prompts

        # 2. Process History (now expecting list of OpenAI message dicts)
        last_user_image_url_from_history: Optional[str] = None

        history_start_time = time.time()
        history_message_count = len(history)
        history_image_count = 0

        for hist_msg_obj in history:
            role = hist_msg_obj.get("role")
            original_content = hist_msg_obj.get(
                "content"
            )  # This can be str or list of parts

            processed_hist_content_parts = []

            if isinstance(original_content, str):  # Simple text history message
                processed_hist_content_parts.append(
                    {"type": "text", "text": original_content}
                )
            elif isinstance(original_content, list):  # Already structured content
                for part in original_content:
                    if part.get("type") == "text":
                        processed_hist_content_parts.append(part)
                    elif part.get("type") == "image_url":
                        history_image_count += 1
                        image_url_data = part.get("image_url", {}).get(
                            "url", ""
                        )  # data URI
                        if image_history_mode == "send_all":
                            processed_hist_content_parts.append(part)
                            if role == "user":
                                last_user_image_url_from_history = image_url_data
                        elif (
                            image_history_mode == "send_last_user_image"
                            and role == "user"
                        ):
                            last_user_image_url_from_history = (
                                image_url_data  # Track, add later
                            )
                        elif image_history_mode == "tag_past":
                            mime_type_part = "image"
                            if (
                                image_url_data.startswith("data:image/")
                                and ";base64," in image_url_data
                            ):
                                try:
                                    mime_type_part = image_url_data.split(";base64,")[
                                        0
                                    ].split("/")[-1]
                                except (IndexError, ValueError):
                                    logger.debug(
                                        "Failed to parse image MIME type from data URL; "
                                        "reason=invalid_data_url"
                                    )
                                    # mime_type_part remains "image"
                            processed_hist_content_parts.append(
                                {
                                    "type": "text",
                                    "text": f"<image: prior_history.{mime_type_part}>",
                                }
                            )
                        # "ignore_past": do nothing, image part is skipped

            if processed_hist_content_parts:  # Add if content remains
                llm_messages_payload.append(
                    {"role": role, "content": processed_hist_content_parts}
                )

        # Handle "send_last_user_image" - append it to the last user message in payload if applicable
        if (
            image_history_mode == "send_last_user_image"
            and last_user_image_url_from_history
        ):
            appended_to_last = False
            for i in range(len(llm_messages_payload) - 1, -1, -1):  # Iterate backwards
                if llm_messages_payload[i]["role"] == "user":
                    # Ensure content is a list
                    if not isinstance(llm_messages_payload[i]["content"], list):
                        llm_messages_payload[i]["content"] = [
                            {
                                "type": "text",
                                "text": str(llm_messages_payload[i]["content"]),
                            }
                        ]

                    # Avoid duplicates if already processed (e.g., if history was already "send_all" style)
                    is_duplicate = any(
                        p.get("type") == "image_url"
                        and p.get("image_url", {}).get("url")
                        == last_user_image_url_from_history
                        for p in llm_messages_payload[i]["content"]
                    )
                    if not is_duplicate:
                        llm_messages_payload[i]["content"].append(
                            {
                                "type": "image_url",
                                "image_url": {"url": last_user_image_url_from_history},
                            }
                        )
                    appended_to_last = True
                    break
            if (
                not appended_to_last
            ):  # No user message in history, or image already there
                logging.debug(
                    "Could not append last user image from history; "
                    "reason=no_suitable_user_message"
                )

        # Log history processing metrics
        history_duration = time.time() - history_start_time
        log_histogram(
            "chat_history_processing_duration",
            history_duration,
            labels={"api_endpoint": api_endpoint},
        )
        log_histogram(
            "chat_history_message_count",
            history_message_count,
            labels={"api_endpoint": api_endpoint},
        )
        log_histogram(
            "chat_history_image_count",
            history_image_count,
            labels={"api_endpoint": api_endpoint, "image_mode": image_history_mode},
        )

        # 3. Add RAG Content (prepended to current user's text)
        rag_text_prefix = ""
        if media_content and selected_parts:
            rag_start_time = time.time()
            rag_text_prefix = "\n\n".join(
                f"{part.capitalize()}: {media_content.get(part, '')}"
                for part in selected_parts
                if media_content.get(part)
            )
            if "evidence" not in selected_parts:
                rag_text_prefix = rag_text_prefix.strip()
            if rag_text_prefix.strip():
                rag_text_prefix += "\n\n---\n\n"
                rag_duration = time.time() - rag_start_time
                log_histogram(
                    "chat_rag_processing_duration",
                    rag_duration,
                    labels={"api_endpoint": api_endpoint},
                )
                log_histogram(
                    "chat_rag_content_length",
                    len(rag_text_prefix),
                    labels={"api_endpoint": api_endpoint},
                )
                log_counter(
                    "chat_rag_content_added", labels={"api_endpoint": api_endpoint}
                )

        # 4. Construct Current User Message (text + optional new image)
        current_user_content_parts: List[Dict[str, Any]] = []

        # Combine RAG, custom_prompt (if it's for current turn's text), and processed_text_message
        # Deciding where `custom_prompt` goes: if it's a direct instruction for *this* turn,
        # it should be part of the user's text. If it's more like a persona or ongoing rule,
        # it's better in `system_message`. Let's assume it's for this turn.
        final_text_for_current_message = processed_text_message
        if custom_prompt:  # Prepend custom_prompt if it exists
            final_text_for_current_message = (
                f"{custom_prompt}\n\n{final_text_for_current_message}"
            )

        final_text_for_current_message = (
            f"{rag_text_prefix}{final_text_for_current_message}".strip()
        )

        if final_text_for_current_message:
            current_user_content_parts.append(
                {"type": "text", "text": final_text_for_current_message}
            )

        if (
            current_image_input
            and current_image_input.get("base64_data")
            and current_image_input.get("mime_type")
        ):
            logging.info(
                f"DEBUG: Adding image to current_user_content_parts: mime_type={current_image_input['mime_type']}, base64_data_length={len(current_image_input['base64_data'])}"
            )
            image_url = f"data:{current_image_input['mime_type']};base64,{current_image_input['base64_data']}"
            current_user_content_parts.append(
                {"type": "image_url", "image_url": {"url": image_url}}
            )
            logging.info(
                f"✅ Successfully added image to message payload for {api_endpoint}/{model}"
            )
        else:
            if current_image_input:
                logging.warning(
                    f"Image input provided but missing required data: has_base64={bool(current_image_input.get('base64_data'))}, has_mime_type={bool(current_image_input.get('mime_type'))}"
                )

        if not current_user_content_parts:  # Should only happen if message, custom_prompt, RAG, and image are all empty/None
            logging.warning(
                "Current user message has no text or image content parts. Sending a placeholder."
            )
            current_user_content_parts.append(
                {"type": "text", "text": "(No user input for this turn)"}
            )

        llm_messages_payload.append(
            {"role": "user", "content": current_user_content_parts}
        )

        # Temperature and other LLM params
        temperature_float = 0.7
        try:
            temperature_float = float(temperature) if temperature is not None else 0.7
        except ValueError:
            logging.warning(
                "Invalid temperature; reason=value_error; using_default=0.7"
            )

        if logging.getLogger().isEnabledFor(logging.DEBUG):
            _debug_dump_llm_payload_summary(llm_messages_payload)

        logging.debug(
            "Debug - Chat Function - Temperature configured: %s",
            temperature_float,
        )
        logging.debug("Debug - Chat Function - API key provided: %s", bool(api_key))
        logging.debug(
            "Debug - Chat Function - Custom prompt length: %d",
            len(custom_prompt) if custom_prompt else 0,
        )

        #####################################################################
        # --- Adapt payload for specific provider requirements ---
        #####################################################################
        final_api_payload_for_provider = (
            llm_messages_payload  # Default to the multimodal one
        )

        if api_endpoint.lower() == "deepseek":
            logging.info(
                "Adapting message payload for DeepSeek (text-only string content)."
            )
            adapted_payload_for_deepseek = []
            for message_index, msg_obj in enumerate(llm_messages_payload):
                role = msg_obj.get("role")
                content_input = msg_obj.get("content")

                text_parts = []
                image_detected_and_ignored = False

                if isinstance(content_input, list):  # Standard multimodal format
                    for part in content_input:
                        if part.get("type") == "text":
                            text_parts.append(part.get("text", ""))
                        elif part.get("type") == "image_url":
                            image_detected_and_ignored = True
                            # You already log warnings about image handling during payload construction if current_image_input is present.
                            # This is an additional safeguard if history contains images.
                            logging.warning(
                                "DeepSeek does not support images; "
                                f"message_index={message_index}; image_ignored=true"
                            )
                elif isinstance(
                    content_input, str
                ):  # If content somehow became a string already
                    text_parts.append(content_input)
                else:
                    logging.warning(
                        "Unexpected DeepSeek content type; "
                        f"message_index={message_index}; "
                        f"content_type={type(content_input).__name__}"
                    )
                    text_parts.append(str(content_input))

                final_text_content = "\n".join(text_parts).strip()

                # If only an image was present and ignored, the content might be empty.
                # DeepSeek might not like empty content strings, decide on a placeholder if necessary.
                # For now, we'll pass the potentially empty string.
                if image_detected_and_ignored and not final_text_content:
                    logging.debug(
                        "DeepSeek message contained only an ignored image; "
                        f"message_index={message_index}"
                    )

                adapted_payload_for_deepseek.append(
                    {"role": role, "content": final_text_content}
                )

            final_api_payload_for_provider = adapted_payload_for_deepseek

            logging.debug("Debug - Chat Function - Adapted LLM Payload for DeepSeek:")
            for i, msg_p in enumerate(final_api_payload_for_provider):
                logging.debug(
                    "  Msg %d: content_type=%s; content_length=%d",
                    i,
                    type(msg_p.get("content")).__name__,
                    len(str(msg_p.get("content", ""))),
                )

        # --- Call the LLM via the updated chat_api_call ---
        response = chat_api_call(
            api_endpoint=api_endpoint,
            api_key=api_key,
            messages_payload=final_api_payload_for_provider,
            temp=temperature_float,
            system_message=system_message,
            streaming=streaming,
            minp=minp,
            maxp=maxp,
            model=model,
            topp=topp,
            topk=topk,
            # Pass through new params from ChatCompletionRequest
            max_tokens=llm_max_tokens,
            seed=llm_seed,
            stop=llm_stop,
            response_format=llm_response_format,
            n=llm_n,
            user_identifier=llm_user_identifier,
            logprobs=llm_logprobs,
            top_logprobs=llm_top_logprobs,
            logit_bias=llm_logit_bias,
            presence_penalty=llm_presence_penalty,
            frequency_penalty=llm_frequency_penalty,
            tools=llm_tools,
            tool_choice=llm_tool_choice,
            llm_fixed_tokens_kobold=llm_fixed_tokens_kobold,  # Added
        )

        if streaming:
            logging.debug("Chat Function - Response: Streaming Generator")
            return response
        else:
            chat_duration = time.time() - start_time
            log_histogram(
                "chat_duration_multimodal",
                chat_duration,
                labels={"api_endpoint": api_endpoint},
            )
            log_counter(
                "chat_success_multimodal", labels={"api_endpoint": api_endpoint}
            )
            logging.debug(
                "Chat Function - Response type=%s; length=%d",
                type(response).__name__,
                len(response) if isinstance(response, (str, bytes)) else 0,
            )

            loaded_config_data = load_settings()
            post_gen_replacement_config = loaded_config_data.get(
                "chat_dictionaries", {}
            ).get("post_gen_replacement")
            if post_gen_replacement_config and isinstance(response, str):
                post_gen_replacement_dict_path = loaded_config_data.get(
                    "chat_dictionaries", {}
                ).get("post_gen_replacement_dict")
                if post_gen_replacement_dict_path and os.path.exists(
                    post_gen_replacement_dict_path
                ):
                    try:
                        parsed_dict_entries = _load_post_gen_dict_entries(
                            post_gen_replacement_dict_path
                        )
                        if parsed_dict_entries:
                            post_gen_chat_dict_objects = [
                                ChatDictionary(key=k, content=str(v))
                                for k, v in parsed_dict_entries.items()
                            ]
                            if post_gen_chat_dict_objects:
                                response = process_user_input(
                                    response, post_gen_chat_dict_objects
                                )
                                logging.debug(
                                    "Post-generation replacement complete; "
                                    f"response_length={len(response)}"
                                )
                            else:
                                logging.debug(
                                    "Post-gen dictionary parsed but resulted in no ChatDictionary objects."
                                )
                        else:
                            logging.debug(
                                "Post-generation replacement dictionary empty "
                                "or unavailable"
                            )

                        logging.debug(
                            "Post-generation processing complete; "
                            f"response_length={len(response)}"
                        )
                    except Exception as e_post_gen:
                        logging.error(
                            "Error during post-generation replacement; "
                            "reason=processing_failure; error_type=%s",
                            type(e_post_gen).__name__,
                        )
                else:
                    logging.warning(
                        "Post-gen replacement enabled but dict file not found/configured."
                    )
            # For non-streaming, apply stripping logic if enabled
            logging.info(
                f"Non-streaming response - strip_thinking_tags setting: {strip_thinking_tags}"
            )
            if not streaming and isinstance(response, str) and strip_thinking_tags:
                # Regex to find all <think>...</think> blocks, non-greedy
                # Match both <think> and <thinking> tags
                think_blocks = list(
                    re.finditer(
                        r"<think(?:ing)?>.*?</think(?:ing)?>", response, re.DOTALL
                    )
                )

                if len(think_blocks) > 1:
                    logging.debug(
                        f"Processing thinking tags for non-streaming. Found {len(think_blocks)} blocks."
                    )
                    # Keep only the last think block
                    text_parts = []
                    last_kept_block_end = 0
                    for i, block in enumerate(think_blocks):
                        if i < len(think_blocks) - 1:  # This is a block to remove
                            text_parts.append(
                                response[last_kept_block_end : block.start()]
                            )  # Text before this block
                            last_kept_block_end = block.end()  # Skip this block
                    # Add the text after the last removed block, which includes the final think block and any subsequent text
                    text_parts.append(response[last_kept_block_end:])
                    response = "".join(text_parts)
                    logging.debug(
                        "Response thinking-tag stripping complete; "
                        f"response_length={len(response)}"
                    )
                elif think_blocks:  # Only one block, or stripping not needed / done
                    logging.info(
                        f"Thinking tags: {len(think_blocks)} block(s) found, no stripping needed or already processed if only one."
                    )
            elif (
                not streaming and isinstance(response, str) and not strip_thinking_tags
            ):
                logging.info(
                    "Not stripping thinking tags from non-streaming response - setting is disabled"
                )

            # For streaming=True, stripping logic should be applied by the receiver
            # of the stream (e.g., in app.py's on_stream_done event handler).
            return response

    except Exception as e:
        error_reason = (
            "validation_failure"
            if isinstance(e, ValidationError)
            else "unexpected_error"
        )
        log_counter(
            "chat_error_multimodal",
            labels={"api_endpoint": api_endpoint, "reason": error_reason},
        )
        logging.error(
            "Error in multimodal chat function; reason=%s; error_type=%s",
            error_reason,
            type(e).__name__,
        )
        # TASK-38602: failures surface as exceptions instead of being
        # stringified into the assistant reply. Chat*Error family failures
        # raised by ``chat_api_call`` re-raise unchanged, and every other
        # exception propagates as-is, so callers can distinguish failure
        # from content. The previous ``f"An error occurred ..."`` return
        # made a failed call indistinguishable from a real reply and flowed
        # raw exception text -- sometimes echoing user input -- into chat
        # content.
        raise


def parse_tool_calls_from_response(
    response: Union[str, Dict[str, Any]],
) -> Optional[List[Dict[str, Any]]]:
    """
    Extract tool calls from LLM response, handling various provider formats.

    Args:
        response: The LLM response, either as a string or dict

    Returns:
        List of tool calls in OpenAI format, or None if no tool calls found

    Example tool call format:
    [{
        "id": "call_function_name_timestamp",
        "type": "function",
        "function": {
            "name": "function_name",
            "arguments": "json_string_of_arguments"
        }
    }]
    """
    # Handle string responses by attempting to parse as JSON
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except json.JSONDecodeError:
            logging.debug("Response is not valid JSON, no tool calls to extract")
            return None

    if not isinstance(response, dict):
        return None

    # Check for tool calls in various locations
    tool_calls = None

    # OpenAI format: response.message.tool_calls
    if isinstance(response.get("message"), dict):
        tool_calls = response["message"].get("tool_calls")

    # Alternative: tool_calls at root level
    if not tool_calls:
        tool_calls = response.get("tool_calls")

    # Legacy format: single function_call
    if not tool_calls and "function_call" in response.get("message", {}):
        func_call = response["message"]["function_call"]
        tool_calls = [
            {
                "id": f"call_{func_call.get('name', 'unknown')}_{int(time.time())}",
                "type": "function",
                "function": func_call,
            }
        ]

    # Anthropic format: check for tool_use in stop_reason
    if not tool_calls and response.get("stop_reason") == "tool_use":
        # Tool calls might be in content blocks
        content = response.get("content", [])
        if isinstance(content, list):
            tool_calls = []
            for block in content:
                if block.get("type") == "tool_use":
                    tool_calls.append(
                        {
                            "id": block.get("id", f"call_{int(time.time())}"),
                            "type": "function",
                            "function": {
                                "name": block.get("name"),
                                "arguments": json.dumps(block.get("input", {})),
                            },
                        }
                    )

    # Validate tool calls format
    if tool_calls and isinstance(tool_calls, list):
        valid_calls = []
        for call in tool_calls:
            if isinstance(call, dict) and "function" in call:
                # Ensure required fields exist
                if not call.get("id"):
                    call["id"] = f"call_{int(time.time())}"
                if not call.get("type"):
                    call["type"] = "function"
                valid_calls.append(call)
        return valid_calls if valid_calls else None

    return None


def generate_chat_history_content(
    history: List[Union[Tuple[Optional[str], Optional[str]], Dict[str, Any]]],
    conversation_id: Optional[str],
    media_content: Optional[Dict[str, Any]],
    db_instance: Optional[CharactersRAGDB] = None,
) -> Tuple[str, str]:
    """
    Generates JSON content representing the chat history and determines a conversation name.

    The conversation name is fetched from the database using `conversation_id` if
    `db_instance` is provided. Otherwise, it's derived from `media_content` or
    a timestamp. The history is formatted into a list of role-content dictionaries.

    Args:
        history: The chat history. Can be a list of (user_msg, bot_msg) tuples
                 or a list of OpenAI message dicts (`{'role': ..., 'content': ...}`).
        conversation_id: Optional ID of the conversation.
        media_content: Optional dictionary with media details, used for deriving
                       conversation name as a fallback.
        db_instance: Optional `CharactersRAGDB` instance for fetching conversation title.

    Returns:
        A tuple containing:
        - `str`: JSON string of the chat data.
        - `str`: The derived or fetched conversation name.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Resolve DB-owned conversation metadata once so policy cannot silently
    # downgrade when the owning lookup fails.
    conversation = None
    conversation_name = None
    if conversation_id is not None:
        if db_instance is None:
            raise ValueError("Conversation metadata is unavailable for export.")
        try:
            conversation = db_instance.get_conversation_by_id(conversation_id)
        except Exception:
            raise ValueError(
                "Conversation metadata is unavailable for export."
            ) from None
        if not conversation:
            raise ValueError("Conversation metadata is unavailable for export.")
        if conversation and conversation.get("title"):
            conversation_name = conversation["title"]

    if not conversation_name:  # Fallback logic
        media_name_extracted = extract_media_name(
            media_content
        )  # media_content is the original complex object
        if media_name_extracted:
            conversation_name = f"{media_name_extracted}-chat-{timestamp}"
        else:
            conversation_name = f"chat-{timestamp}"

    chat_data: Dict[str, Any] = {
        "format": "tldw_chat_history",
        "format_version": 1,
        "conversation_id": conversation_id,  # Can be None if new chat not yet saved to DB
        "conversation_name": conversation_name,
        "timestamp": timestamp,
        "history": [],
        # The original history format seemed to be a list of tuples (user, bot) or just a list of messages
        # The new DB stores messages individually. This JSON should reflect the 'chatbot' structure if it's for UI.
        # Assuming 'history' is like chatbot: List[Tuple[Optional[str], Optional[str]]]
    }

    raw_policy = conversation.get("thinking_history_policy") if conversation else None
    chat_data["thinking_history_policy"] = normalize_thinking_history_policy(raw_policy)
    from tldw_chatbook.Chat.reasoning_prefill_persistence import (
        prefill_exchange_metadata,
    )

    pin_metadata = prefill_exchange_metadata(
        conversation.get("metadata") if conversation else None
    )
    if pin_metadata is not None:
        chat_data["metadata"] = pin_metadata

    contains_private = False
    contains_thinking = False
    for item in history:  # Iterating through the provided history structure
        if isinstance(item, tuple) and len(item) == 2:  # Expected (user_msg, bot_msg)
            user_msg, bot_msg = item
            if user_msg is not None:
                chat_data["history"].append({"role": "user", "content": user_msg})
            if bot_msg is not None:
                chat_data["history"].append(
                    {"role": "assistant", "content": bot_msg}
                )  # Changed "bot" to "assistant" for consistency
        elif (
            isinstance(item, dict) and "role" in item and "content" in item
        ):  # Already in desired format
            projected = {"role": item["role"], "content": item["content"]}
            for source_key, export_key, expected_type in (
                ("id", "id", str),
                ("parent_message_id", "parent_id", str),
                ("timestamp", "timestamp", str),
                ("variant_number", "variant_number", int),
                ("is_selected_variant", "is_selected_variant", bool),
                ("total_variants", "total_variants", int),
            ):
                value = item.get(source_key)
                if type(value) is expected_type:
                    projected[export_key] = value
            if "variant_of" in item and (
                item["variant_of"] is None or isinstance(item["variant_of"], str)
            ):
                projected["variant_of"] = item["variant_of"]

            private_value = item.get("provider_continuation_json")
            if private_value is None and isinstance(item.get("_private"), dict):
                private_value = item["_private"].get("provider_continuation")
            private = read_provider_continuation_json(private_value)
            raw_state = item.get("assistant_generation_state")
            if raw_state is not None and item["role"] != "assistant":
                raise ValueError("Invalid assistant generation state on export.")
            try:
                generation_state = normalize_assistant_generation_state(
                    role=item["role"],
                    raw_state=raw_state,
                    has_valid_active_continuation=(
                        private.checkpoint is not None
                        and private.checkpoint.state == "active"
                    ),
                )
            except ValueError:
                raise ValueError(
                    "Invalid assistant generation state on export."
                ) from None
            if (
                generation_state is not None
                and generation_state.value == "continuation_active"
                and (private.checkpoint is None or private.checkpoint.state != "active")
            ):
                raise ValueError("Invalid assistant generation state on export.")
            if raw_state is not None:
                projected["assistant_generation_state"] = (
                    generation_state.value if generation_state is not None else None
                )
            thinking_value = item.get("thinking_blocks_json")
            if thinking_value is not None:
                if item["role"] != "assistant":
                    raise ValueError("Invalid thinking owner on export.")
                thinking_payload = thinking_envelope_to_exchange(thinking_value)
                if thinking_payload is not None:
                    projected["thinking_blocks"] = thinking_payload
                    contains_thinking = contains_thinking or bool(
                        thinking_payload["blocks"]
                    )
            if item["role"] == "assistant" and private.checkpoint is not None:
                canonical = dump_provider_continuation_json(private.checkpoint)
                projected["_private"] = {
                    "provider_continuation": json.loads(canonical or "null")
                }
                contains_private = True
            chat_data["history"].append(projected)
        else:
            logging.warning("Unexpected item format in history for JSON export.")

    if contains_private:
        chat_data["private_data_warning"] = (
            "This JSON contains private provider continuation data."
        )
    if contains_private or contains_thinking:
        chat_data["sensitive_data_warning"] = THINKING_EXPORT_WARNING

    return json.dumps(
        chat_data, indent=2, ensure_ascii=False
    ), conversation_name  # Return the derived/fetched name


def extract_media_name(media_content: Optional[Dict[str, Any]]) -> Optional[str]:
    """
    Extracts a name or title from a media content dictionary.

    It attempts to find a name by looking at common keys like 'title', 'name',
    'media_title', 'webpage_title' within the `media_content` dictionary itself
    or within a nested 'content' field (which might be a JSON string or a sub-dictionary).

    Args:
        media_content: A dictionary potentially containing media metadata.

    Returns:
        The extracted name as a string if found, otherwise None.
    """
    if not media_content or not isinstance(media_content, dict):
        return None

    # Try to get from 'content' which might be a JSON string or a dict
    content_field = media_content.get("content")
    parsed_content = None

    if isinstance(content_field, str):
        try:
            parsed_content = json.loads(content_field)
        except json.JSONDecodeError:
            logging.warning(
                "Failed to parse media_content['content'] JSON string in extract_media_name"
            )
            # It might be a plain string title itself, or not what we expect
            # For now, if it's a non-JSON string, we don't assume it's the name.
            parsed_content = {}
    elif isinstance(content_field, dict):
        parsed_content = content_field

    if isinstance(parsed_content, dict):
        # Check common keys for a title or name
        name = (
            parsed_content.get("title")
            or parsed_content.get("name")
            or parsed_content.get("media_title")
            or parsed_content.get("webpage_title")
        )
        if name:
            return name

    # Fallback to top-level keys in media_content itself if 'content' didn't yield a name
    name_top_level = (
        media_content.get("title")
        or media_content.get("name")
        or media_content.get("media_title")
    )
    if name_top_level:
        return name_top_level

    logging.warning(
        f"Could not extract a clear media name from media_content: {str(media_content)[:200]}"
    )
    return None


# FIXME
# update_chat_content Note Parsing:
#     Issue: raw_note_content_field can be a plain string or a JSON string. This dual nature can be brittle.
#     Improvement: Enforce a consistent structure for notes.content in the database if it's meant to hold structured data. If it's always JSON, then json.loads can be used directly (with error handling). If it can be either, the current logic is a necessary workaround but adds complexity.

#######################################################################################################################
#
# Chat Dictionary Functions - Moved to Character_Chat/Chat_Dictionary_Lib.py
# Import the functions for backward compatibility
from ..Character_Chat.Chat_Dictionary_Lib import (  # noqa: E402
    ChatDictionary,
    parse_user_dict_markdown_file,
    process_user_input,
)

#
# End of Chat Dictionary functions
#######################################################################################################################
