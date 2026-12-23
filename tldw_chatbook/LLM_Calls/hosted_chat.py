"""Provider-neutral hosted Chat-Completions transport and normalization."""

from __future__ import annotations

from tldw_chatbook.LLM_Calls import recovery_review as _provider_recovery
from tldw_chatbook.Utils.input_validation import (
    StrictJSONError,
    strict_json_loads,
)

import re
import json
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, Never, Protocol, cast
from urllib.parse import unquote, urlsplit

import requests
from loguru import logger
from requests.exceptions import RequestException, Timeout as RequestsTimeout
from urllib3.util import Retry

from tldw_chatbook.Provider_Contract import (
    ChatAuthenticationError,
    model_unavailable_error,
    ChatBadRequestError,
    ChatConfigurationError,
    ChatProviderError,
    ChatRateLimitError,
    ChatUnreadableReplyError,
)
from tldw_chatbook.LLM_Calls.hosted_chat_streaming import (
    HostedSSEIncompleteError,
    HostedSSETransportError,
    OwnedSSEStream,
    SSERecord,
)
from tldw_chatbook.Utils.egress import create_pooled_default_session
from tldw_chatbook.Utils.sensitive_llm_logging import llm_retry_count


_MAX_URL_LENGTH = 2_000
_MAX_PATH_DECODE_PASSES = 3
_PERCENT_ESCAPE_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_ENCODED_PATH_SEPARATOR_RE = re.compile(r"%(?:2[fF]|5[cC])")
_MAX_JSON_DEPTH = 128
_MAX_JSON_NODES = 1_000_000
_MAX_OUTPUT_CHARS = 32 * 1024 * 1024
_MAX_METADATA_CHARS = 4 * 1024
_MAX_TOOL_CALLS = 128
_JSON_DECODE_FAILED = object()
# Closed allowlists by level (ADR-179 Phase 2 level-keyed allowances):
# top/event, body choice, stream choice, and message/delta shapes.
_KNOWN_TOP_LEVEL_KEYS = frozenset(
    {"id", "object", "created", "model", "system_fingerprint", "choices", "usage"}
)
_KNOWN_CHOICE_KEYS = frozenset({"index", "message", "finish_reason"})
_KNOWN_MESSAGE_KEYS = frozenset({"role", "content", "reasoning_content", "tool_calls"})
_KNOWN_STREAM_CHOICE_KEYS = frozenset({"index", "delta", "finish_reason", "usage"})
_KNOWN_STREAM_TOOL_KEYS = frozenset({"index", "id", "type", "function"})
_REQUIRED_TOOL_CALL_KEYS = frozenset({"id", "type", "function"})
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
# Auth schemes the shared transport accepts (ADR-179 engine). ``"bearer"``
# hard-requires a non-empty key; ``"bearer_optional"`` (Phase 2) admits an
# empty key and then sends no Authorization header at all.
# ``"api_key_header"`` (Phase 3, TASK-33350) hard-requires a key too and
# sends it as ``api-key: <key>`` instead of an Authorization header -- the
# header Xiaomi MiMo documents (Azure OpenAI uses the same one). Any other
# scheme fails closed as invalid transport configuration.
_SUPPORTED_AUTH_SCHEMES = frozenset({"bearer", "bearer_optional", "api_key_header"})
_KEY_REQUIRED_AUTH_SCHEMES = frozenset({"bearer", "api_key_header"})
_API_KEY_HEADER = "api-key"
# Header names only the transport may set: the credential carriers for every
# scheme plus Content-Type. A provider's extra_headers can never override or
# duplicate the credential.
_RESERVED_HEADER_NAMES = frozenset({"authorization", _API_KEY_HEADER, "content-type"})
# TASK-38609: _MAX_RETRY_AFTER_SECONDS is defined ONCE, directly above its
# only consumer _retry_delay; an earlier duplicate definition here (same
# 60.0 value, dead by shadowing) was deleted.

ReasoningDisposition = Literal["displayable", "proprietary", "ignored"]


class HostedChatBaseURLValidationError(ValueError):
    """Raised when a hosted Chat API base URL is malformed or ambiguous."""


class HostedChatProtocolError(ValueError):
    """Raised when a hosted provider returns malformed Chat data."""

    #: TASK-34100.5.2: True for a stream that was cut off before its terminal
    #: record: its bytes stopped arriving (the connection failed mid-read), or
    #: the server or a proxy closed the body early. Not all of that reply
    #: arrived, so it is not one the parser refused, and asking again may get
    #: the whole of it (dev's retried 502). A verdict set where it is raised,
    #: never read back from the message; the class name stays the same because
    #: diagnostics record it.
    cut_off = False


class HostedChatStreamIncompleteError(HostedChatProtocolError):
    """Raised when a hosted Chat stream ends before its terminal metadata.

    The body ended with no terminal record (an empty body, or a whole JSON
    answer that is not SSE), or the ``[DONE]`` came with no finish reason or
    required usage. A malformed record or a failed read raises the parent
    type only. Console asks a retried server once more without streaming for
    this one (TASK-37762). The first shape is ``cut_off``; a ``[DONE]`` the
    server sent too early is not (TASK-34100.5.2).
    """


def unreadable_reply_error(provider: str, label: str) -> ChatUnreadableReplyError:
    """Return the one error a provider wrapper raises for a reply it cannot read.

    TASK-34100.5.2: OpenRouter, Groq, Mistral, Moonshot and Z.ai each raised
    ``ChatProviderError(..., status_code=502)`` here, which was retried as
    an outage. The diagnostic names only the provider, never the reply, and
    does not call the reply malformed: the parser that refused it may be the
    party at fault (the incident's allowlist was).

    Args:
        provider: Provider key, e.g. ``"openrouter"``.
        label: Display name for the diagnostic, e.g. ``"OpenRouter"``.

    Returns:
        A status-less, non-retryable unreadable-reply error.
    """
    return ChatUnreadableReplyError(
        provider=provider,
        message=f"{label}'s reply could not be read.",
    )


def is_unreadable_stream_failure(exc: BaseException) -> bool:
    """Whether a stream failure means the reply could not be read.

    Args:
        exc: What iterating a :class:`HostedChatStream` raised.

    Returns:
        True for a protocol error the parser raised on what arrived; False
        for a stream that was cut off (``cut_off``) and for every other
        exception.
    """
    return isinstance(exc, HostedChatProtocolError) and not exc.cut_off


def _same_json_value(left: object, right: object) -> bool:
    return json.dumps(
        left,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ) == json.dumps(
        right,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


class HostedChatFinishPolicy(Protocol):
    """Provider-owned finish and reasoning validation policy."""

    reasoning_disposition: ReasoningDisposition

    def validate_finish(
        self,
        *,
        finish_reason: object,
        has_text: bool,
        has_calls: bool,
    ) -> str: ...

    def validate_reasoning_content(self, value: object) -> str | None: ...


@dataclass(frozen=True)
class HostedHTTPTransportConfig:
    """Resolved immutable values for one hosted HTTP transport."""

    provider: str
    base_url: str
    api_key: str = field(repr=False, compare=False)
    timeout: float
    retries: int
    retry_delay: float
    # Provider-requested additional request headers (TASK-32851). The
    # credential headers (Authorization, api-key) and Content-Type are not
    # overridable; any other header a provider's wire contract requires rides
    # through here.
    extra_headers: Mapping[str, str] = field(default_factory=dict, compare=False)
    # Auth contract (engine, ADR-179 Phase 2): ``"bearer"`` requires a
    # non-empty key; ``"bearer_optional"`` admits an empty key (keyless
    # endpoint, ADR-343) and then sends no Authorization header at all.
    # ``"api_key_header"`` (Phase 3) requires a key and sends it as
    # ``api-key: <key>`` with no Authorization header. Legacy adapters
    # construct without the field and keep the byte-identical ``"bearer"``
    # default.
    auth_scheme: str = "bearer"
    # The name user-facing error copy uses ("NVIDIA NIM authentication
    # failed"); ``provider`` stays the error's identity key. Unset keeps the
    # key in the copy, as legacy adapters always had (TASK-33002.14).
    display_name: str | None = field(default=None, compare=False)
    # Retry once without ``stream_options`` when the server rejects it. Only
    # for records whose stream may end without usage: a strict record would
    # bill a whole generation and then fail for missing usage.
    retry_without_stream_options: bool = field(default=False, compare=False)
    # A qualified private request may be sent to exactly one destination once.
    private_request: bool = field(default=False, compare=False)


@dataclass(frozen=True)
class HostedChatTurn:
    """One normalized hosted Chat assistant turn."""

    text: str
    tool_calls: tuple[dict[str, Any], ...]
    assistant_message: dict[str, Any] | None = field(repr=False)
    finish_reason: str
    reasoning_content: str | None = field(default=None, repr=False)
    usage: dict[str, Any] | None = field(default=None, repr=False)


@dataclass
class _StreamToolState:
    call_id: str
    name: str
    arguments: list[str]


class HostedChatStream(Iterator[dict[str, Any]]):
    """Normalize one stream of OpenAI-shaped hosted Chat SSE records."""

    def __init__(
        self,
        records: Iterator[SSERecord],
        *,
        finish_policy: HostedChatFinishPolicy,
        allowed_extra_keys: frozenset[str] = frozenset(),
        allowed_choice_keys: frozenset[str] = frozenset(),
        allowed_message_keys: frozenset[str] = frozenset(),
        tolerant_top_level_extras: bool = False,
        usage_optional: bool = False,
        event_check: Callable[[Mapping[str, Any]], None] | None = None,
        annotation_key: str | None = None,
        wire_normalizer: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        self._records = records
        # The call-owned provider normalizer runs between bounded JSON loading
        # and the unchanged strict wire/terminal checks (ADR-179).
        self._wire_normalizer = wire_normalizer
        # A provider annotation frame (TASK-33505: Azure's
        # prompt_filter_results): no choices, no usage, this key present.
        self._annotation_key = annotation_key
        # Provider-specific check on each decoded event before parsing
        # (TASK-33201: MiniMax status envelope); may raise ChatProviderError.
        self._event_check = event_check
        # A provider whose documented chunk schema has no usage (TASK-33201):
        # [DONE] without usage ends a usage-None turn; nothing else relaxes.
        self._usage_optional = usage_optional
        self._finish_policy = finish_policy
        self._allowed_extra_keys = allowed_extra_keys
        self._allowed_choice_keys = allowed_choice_keys
        self._allowed_message_keys = allowed_message_keys
        # Tolerant profile (ADR-179 Phase 2, custom family only): shape-safe
        # unknown event keys dropped; null-valued unknown choice/delta keys
        # dropped; tool-call objects may carry extra keys; a [DONE] without
        # any usage frame terminates a usage-None turn instead of failing.
        self._tolerant = tolerant_top_level_extras
        self._text_segments: list[str] = []
        self._reasoning_segments: list[str] = []
        self._tools: dict[int, _StreamToolState] = {}
        self._call_ids: set[str] = set()
        self._finish_reason: str | None = None
        self._usage: dict[str, Any] | None = None
        self._usage_from_choice = False
        self._trailing_usage_seen = False
        self._terminal_turn: HostedChatTurn | None = None
        self._output_chars = 0
        self._closed = False

    def __iter__(self) -> HostedChatStream:
        return self

    def __next__(self) -> dict[str, Any]:
        if self._closed:
            raise StopIteration
        try:
            record = next(self._records)
        except (StopIteration, HostedSSEIncompleteError):
            self.close()
            ended = HostedChatStreamIncompleteError(
                "Hosted Chat stream ended before a clean terminal record."
            )
            # The body ended before its terminal record: cut off by a server
            # or proxy close, not refused (TASK-34100.5.2 review r1).
            ended.cut_off = True
            raise ended from None
        except Exception as exc:
            self.close()
            failure = HostedChatProtocolError("Hosted Chat stream read failed.")
            # The transport's own failure, or a raw socket/requests error from
            # a records iterator that is not an OwnedSSEStream; a decoder
            # refusal (HostedSSEReadError) is the reply's.
            failure.cut_off = isinstance(exc, (HostedSSETransportError, OSError))
            raise failure from None
        if record.data == "[DONE]":
            # Tolerant profile: a terminal frame without any usage (both
            # captured long-tail servers ship none) ends a usage-None turn;
            # a missing finish reason still fails (controller ruling b).
            if self._finish_reason is None or (
                self._usage is None
                and not (self._tolerant or self._usage_optional)
            ):
                self.close()
                raise HostedChatStreamIncompleteError(
                    "Hosted Chat stream terminated before required metadata."
                )
            self._terminal_turn = _build_turn(
                text="".join(self._text_segments),
                reasoning_content="".join(self._reasoning_segments)
                if self._reasoning_segments
                else None,
                tool_calls=_finish_stream_tools(self._tools),
                finish_reason=self._finish_reason,
                usage=self._usage,
            )
            self.close()
            raise StopIteration

        event = _strict_json_loads(record.data)
        if event is _JSON_DECODE_FAILED or not isinstance(event, Mapping):
            self.close()
            raise HostedChatProtocolError("Hosted Chat stream JSON is malformed.")
        try:
            if self._event_check is not None:
                self._event_check(cast(Mapping[str, Any], event))
            if self._wire_normalizer is not None:
                event = self._wire_normalizer(cast(Mapping[str, Any], event))
                if not isinstance(event, Mapping) or not _json_shape_is_safe(event):
                    raise HostedChatProtocolError(
                        "Hosted Chat normalized event is malformed."
                    )
            safe_event = self._consume_event(cast(Mapping[str, Any], event))
        except (HostedChatProtocolError, ChatProviderError):
            self.close()
            raise
        except Exception:
            self.close()
            raise HostedChatProtocolError(
                "Hosted Chat stream data is malformed."
            ) from None
        return safe_event

    @property
    def terminal_turn(self) -> HostedChatTurn:
        """Return terminal metadata after clean stream exhaustion."""
        if self._terminal_turn is None:
            raise HostedChatProtocolError("Hosted Chat stream metadata is incomplete.")
        return self._terminal_turn

    def close(self) -> None:
        """Close this stream."""
        if self._closed:
            return
        self._closed = True
        close = getattr(self._records, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def _consume_event(self, event: Mapping[str, Any]) -> dict[str, Any]:
        _check_top_level_extras(
            event,
            allowed_extra_keys=self._allowed_extra_keys,
            tolerant=self._tolerant,
            label="stream event is malformed",
        )
        fingerprint = event.get("system_fingerprint")
        if fingerprint is not None:
            _required_metadata(fingerprint, "system fingerprint")
        choices = event.get("choices")
        usage = event.get("usage")
        usage_from_choice = False
        if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)):
            raise HostedChatProtocolError("Hosted Chat stream choices are malformed.")
        if usage is not None and not isinstance(usage, Mapping):
            raise HostedChatProtocolError("Hosted Chat stream usage is malformed.")
        if not choices:
            if (
                usage is None
                and self._annotation_key is not None
                and self._annotation_key in event
            ):
                return self._filtered_event(event)
            if self._finish_reason is None or usage is None:
                raise HostedChatProtocolError("Hosted Chat stream usage is misplaced.")
            normalized_usage = deepcopy(dict(usage))
            if self._usage is None:
                self._usage = normalized_usage
            elif not (
                self._usage_from_choice
                and not self._trailing_usage_seen
                and _same_json_value(self._usage, normalized_usage)
            ):
                raise HostedChatProtocolError("Hosted Chat stream usage is malformed.")
            else:
                self._trailing_usage_seen = True
            return self._filtered_event(event)
        if self._finish_reason is not None:
            raise HostedChatProtocolError(
                "Hosted Chat stream data followed terminal state."
            )
        if len(choices) != 1:
            raise HostedChatProtocolError(
                "Hosted Chat stream choice count is unsupported."
            )
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise HostedChatProtocolError("Hosted Chat stream choice is malformed.")
        _check_level_extras(
            choice,
            known=_KNOWN_STREAM_CHOICE_KEYS,
            allowed=self._allowed_choice_keys,
            tolerant=self._tolerant,
            label="stream choice is malformed",
        )
        if "usage" in choice:
            choice_usage = choice.get("usage")
            if "usage" in event or not isinstance(choice_usage, Mapping):
                raise HostedChatProtocolError("Hosted Chat stream usage is malformed.")
            usage = choice_usage
            usage_from_choice = True
        if type(choice.get("index")) is not int or choice.get("index") != 0:
            raise HostedChatProtocolError(
                "Hosted Chat stream choice index is malformed."
            )
        delta = choice.get("delta")
        if not isinstance(delta, Mapping):
            raise HostedChatProtocolError("Hosted Chat stream delta is malformed.")
        _check_level_extras(
            delta,
            known=_KNOWN_MESSAGE_KEYS,
            allowed=self._allowed_message_keys,
            tolerant=self._tolerant,
            label="stream delta is malformed",
        )
        if "role" in delta and delta.get("role") != "assistant":
            raise HostedChatProtocolError("Hosted Chat stream role is malformed.")
        content = delta.get("content")
        if content is not None and not isinstance(content, str):
            raise HostedChatProtocolError("Hosted Chat stream content is malformed.")
        if isinstance(content, str):
            self._reserve_output(len(content))
            self._text_segments.append(content)
        if "reasoning_content" in delta:
            reasoning = _validate_reasoning(
                self._finish_policy, delta.get("reasoning_content")
            )
            if reasoning is not None:
                self._reserve_output(len(reasoning))
                self._reasoning_segments.append(reasoning)
        if delta.get("tool_calls") is not None:
            self._consume_tool_deltas(delta["tool_calls"])

        finish_reason = choice.get("finish_reason")
        if finish_reason is not None:
            calls = _finish_stream_tools(self._tools)
            self._finish_reason = _validate_finish(
                self._finish_policy,
                finish_reason=finish_reason,
                has_text=bool("".join(self._text_segments)),
                has_calls=bool(calls),
            )
            if usage is not None:
                self._usage = deepcopy(dict(usage))
                self._usage_from_choice = usage_from_choice
        elif usage is not None:
            raise HostedChatProtocolError(
                "Hosted Chat stream usage preceded terminal state."
            )
        return self._filtered_event(event)

    @staticmethod
    def _filtered_event(event: Mapping[str, Any]) -> dict[str, Any]:
        """Return the caller-visible event with tolerated extras dropped.

        Validation tolerates (allowance-listed or tolerant-profile) unknown
        keys, but the spec's contract is DROP, not passthrough: the visible
        frame keeps only the known protocol keys at every level -- event,
        choice, delta, and tool-call objects (normalized to
        index/id/type/function). Terminal accounting above always reads the
        ORIGINAL validated values, so filtering never affects the turn.
        Records without allowances or tolerance can never carry unknown
        keys past validation, so their visible frames are unchanged.

        Copy strategy (perf remediation, wave 3): the raw event is parsed
        fresh for every SSE record and discarded after this call, and every
        leaf at the rebuilt levels is an immutable scalar validated by
        ``_consume_event`` (strings, ints, bools, None) -- so constructing
        each level as a fresh dict isolates the consumer without deepcopy.
        The one exception is ``usage`` at either level: provider usage
        payloads may nest arbitrary mappings (OpenRouter
        ``prompt_tokens_details``/``cost``), so that key path keeps its
        deepcopy. The mutable-leaf enumeration this relies on is pinned by
        ``Tests/LLM_Calls/test_hosted_streaming_copy_tax.py``.
        """
        safe: dict[str, Any] = {
            key: deepcopy(event[key]) if key == "usage" else event[key]
            for key in _KNOWN_TOP_LEVEL_KEYS
            if key in event
        }
        choices = safe.get("choices")
        if isinstance(choices, list):
            safe["choices"] = [
                HostedChatStream._filtered_choice(choice)
                for choice in choices
                if isinstance(choice, Mapping)
            ]
        return safe

    @staticmethod
    def _filtered_choice(choice: Mapping[str, Any]) -> dict[str, Any]:
        # Same copy strategy as ``_filtered_event``: fresh dict per level,
        # validated immutable leaves by reference, ``usage`` deep-copied.
        safe_choice: dict[str, Any] = {
            key: deepcopy(choice[key]) if key == "usage" else choice[key]
            for key in _KNOWN_STREAM_CHOICE_KEYS
            if key in choice
        }
        delta = safe_choice.get("delta")
        if isinstance(delta, Mapping):
            safe_delta: dict[str, Any] = {
                key: delta[key] for key in _KNOWN_MESSAGE_KEYS if key in delta
            }
            tool_calls = safe_delta.get("tool_calls")
            if isinstance(tool_calls, list):
                safe_delta["tool_calls"] = [
                    HostedChatStream._filtered_tool_call(call)
                    for call in tool_calls
                    if isinstance(call, Mapping)
                ]
            safe_choice["delta"] = safe_delta
        return safe_choice

    @staticmethod
    def _filtered_tool_call(call: Mapping[str, Any]) -> dict[str, Any]:
        # ``_consume_tool_deltas`` validated every leaf here (index int,
        # id/type strings, function name/arguments strings) before the
        # event reaches the filter, so fresh dicts isolate the consumer.
        safe_call: dict[str, Any] = {
            key: call[key] for key in _KNOWN_STREAM_TOOL_KEYS if key in call
        }
        function = safe_call.get("function")
        if isinstance(function, Mapping):
            safe_call["function"] = {
                key: function[key] for key in ("name", "arguments") if key in function
            }
        return safe_call

    def _consume_tool_deltas(self, value: object) -> None:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise HostedChatProtocolError("Hosted Chat stream tools are malformed.")
        event_indexes: set[int] = set()
        for raw_tool in value:
            if not isinstance(raw_tool, Mapping) or (
                set(raw_tool) - _KNOWN_STREAM_TOOL_KEYS and not self._tolerant
            ):
                # Tolerant profile: tool-call objects may carry extra keys
                # (controller ruling a); index/id/type/function semantics
                # are unchanged and extras are never passed through.
                raise HostedChatProtocolError("Hosted Chat stream tool is malformed.")
            index = raw_tool.get("index")
            if type(index) is not int or index < 0 or index >= _MAX_TOOL_CALLS:
                raise HostedChatProtocolError(
                    "Hosted Chat stream tool index is malformed."
                )
            if index in event_indexes:
                raise HostedChatProtocolError(
                    "Hosted Chat stream tool index was duplicated."
                )
            event_indexes.add(index)
            function = raw_tool.get("function")
            if not isinstance(function, Mapping) or set(function) - {
                "name",
                "arguments",
            }:
                raise HostedChatProtocolError(
                    "Hosted Chat stream function is malformed."
                )
            arguments = function.get("arguments", "")
            if not isinstance(arguments, str):
                raise HostedChatProtocolError(
                    "Hosted Chat stream arguments are malformed."
                )
            state = self._tools.get(index)
            if state is None:
                call_id = _required_metadata(raw_tool.get("id"), "tool ID")
                name = _required_metadata(function.get("name"), "tool name")
                if raw_tool.get("type") != "function" or call_id in self._call_ids:
                    raise HostedChatProtocolError(
                        "Hosted Chat stream tool identity is malformed."
                    )
                self._call_ids.add(call_id)
                state = _StreamToolState(call_id=call_id, name=name, arguments=[])
                self._tools[index] = state
                self._reserve_output(len(call_id) + len(name))
            else:
                # A continuation may repeat a field as null (Fireworks sends
                # ``"id": null``) instead of omitting it. Null claims nothing,
                # so it counts as not sent; any other value must still match
                # the call's first delta (TASK-34364).
                if raw_tool.get("id") is not None and raw_tool["id"] != state.call_id:
                    raise HostedChatProtocolError(
                        "Hosted Chat stream tool identity changed."
                    )
                if raw_tool.get("type") is not None and raw_tool["type"] != "function":
                    raise HostedChatProtocolError(
                        "Hosted Chat stream tool type changed."
                    )
                if function.get("name") is not None and function["name"] != state.name:
                    raise HostedChatProtocolError(
                        "Hosted Chat stream tool name changed."
                    )
            self._reserve_output(len(arguments))
            state.arguments.append(arguments)

    def _reserve_output(self, characters: int) -> None:
        if characters < 0 or self._output_chars + characters > _MAX_OUTPUT_CHARS:
            raise HostedChatProtocolError(
                "Hosted Chat stream output limit was exceeded."
            )
        self._output_chars += characters


def normalize_hosted_chat_response(
    response: object,
    *,
    finish_policy: HostedChatFinishPolicy,
    allowed_extra_keys: frozenset[str] = frozenset(),
    allowed_choice_keys: frozenset[str] = frozenset(),
    allowed_message_keys: frozenset[str] = frozenset(),
    tolerant_top_level_extras: bool = False,
    wire_normalizer: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    allowed_tool_call_keys: frozenset[str] = frozenset(),
) -> HostedChatTurn:
    """Normalize one non-streaming OpenAI-shaped Chat response.

    Args:
        response: The decoded response body.
        finish_policy: Validates the finish reason and reasoning content.
        allowed_extra_keys: Tolerated extra top-level keys.
        allowed_choice_keys: Tolerated extra choice-level keys (value rule).
        allowed_message_keys: Tolerated extra message-level keys (value rule).
        tolerant_top_level_extras: The long-tail tolerant profile switch.
        wire_normalizer: Provider-owned normalization before strict shape checks.
        allowed_tool_call_keys: Tolerated extra keys on each tool-call object
            (value rule), validated then dropped (TASK-34364).

    Returns:
        The normalized turn.

    Raises:
        HostedChatProtocolError: The response does not match the strict shape
            plus the given allowances.
    """
    if not _json_shape_is_safe(response) or not isinstance(response, Mapping):
        raise HostedChatProtocolError("Hosted Chat response JSON is malformed.")
    if wire_normalizer is not None:
        response = wire_normalizer(response)
        if not isinstance(response, Mapping) or not _json_shape_is_safe(response):
            raise HostedChatProtocolError(
                "Hosted Chat normalized response is malformed."
            )
    _check_top_level_extras(
        response,
        allowed_extra_keys=allowed_extra_keys,
        tolerant=tolerant_top_level_extras,
        label="response is malformed",
    )
    choices = response.get("choices")
    if (
        not isinstance(choices, Sequence)
        or isinstance(choices, (str, bytes))
        or len(choices) != 1
    ):
        raise HostedChatProtocolError("Hosted Chat response choices are malformed.")
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise HostedChatProtocolError("Hosted Chat response choice is malformed.")
    _check_level_extras(
        choice,
        known=_KNOWN_CHOICE_KEYS,
        allowed=allowed_choice_keys,
        tolerant=tolerant_top_level_extras,
        label="response choice is malformed",
    )
    if type(choice.get("index")) is not int or choice.get("index") != 0:
        raise HostedChatProtocolError("Hosted Chat response choice index is malformed.")
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise HostedChatProtocolError("Hosted Chat response message is malformed.")
    _check_level_extras(
        message,
        known=_KNOWN_MESSAGE_KEYS,
        allowed=allowed_message_keys,
        tolerant=tolerant_top_level_extras,
        label="response message is malformed",
    )
    if message.get("role") != "assistant":
        raise HostedChatProtocolError("Hosted Chat response role is malformed.")
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise HostedChatProtocolError("Hosted Chat response content is malformed.")
    text = content or ""
    reasoning = _validate_reasoning(finish_policy, message.get("reasoning_content"))
    tool_calls = _normalize_tool_calls(
        message.get("tool_calls", ()),
        tolerant_extras=tolerant_top_level_extras,
        allowed_keys=allowed_tool_call_keys,
    )
    if (
        len(text) + len(reasoning or "") + _tool_character_count(tool_calls)
        > _MAX_OUTPUT_CHARS
    ):
        raise HostedChatProtocolError("Hosted Chat response output limit was exceeded.")
    finish_reason = _validate_finish(
        finish_policy,
        finish_reason=choice.get("finish_reason"),
        has_text=bool(text),
        has_calls=bool(tool_calls),
    )
    usage = response.get("usage")
    if usage is not None and not isinstance(usage, Mapping):
        raise HostedChatProtocolError("Hosted Chat response usage is malformed.")
    return _build_turn(
        text=text,
        reasoning_content=reasoning,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        usage=deepcopy(dict(usage)) if isinstance(usage, Mapping) else None,
    )


def hosted_chat_request(
    *,
    config: HostedHTTPTransportConfig,
    payload: Mapping[str, Any],
    streaming: bool,
    finish_policy: HostedChatFinishPolicy,
    allowed_extra_keys: frozenset[str] = frozenset(),
    allowed_choice_keys: frozenset[str] = frozenset(),
    allowed_message_keys: frozenset[str] = frozenset(),
    tolerant_top_level_extras: bool = False,
    wire_normalizer: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    allowed_tool_call_keys: frozenset[str] = frozenset(),
    refused_body_protocol_error: bool = False,
) -> HostedChatTurn | HostedChatStream:
    """Run one hosted Chat-Completions request through the shared boundary.

    ``allowed_tool_call_keys`` is a record's own allowance for extra keys on
    a non-streaming tool-call item (OpenRouter's ``index``, TASK-34100.2);
    it defaults off, and each key follows its ``_TOOL_CALL_ALLOWANCE_RULES``
    rule. ``wire_normalizer`` is the call-owned provider normalizer
    (ADR-179) that runs before the strict checks; OpenRouter's repeated
    terminal usage choice is handled there, not in the engine.
    ``refused_body_protocol_error`` is passed to :func:`owned_json_post`.
    """
    response = owned_json_post(
        config=config,
        route="chat/completions",
        payload=payload,
        streaming=streaming,
        refused_body_protocol_error=refused_body_protocol_error,
    )
    if streaming:
        return HostedChatStream(
            cast(Iterator[SSERecord], response),
            finish_policy=finish_policy,
            allowed_extra_keys=allowed_extra_keys,
            allowed_choice_keys=allowed_choice_keys,
            allowed_message_keys=allowed_message_keys,
            tolerant_top_level_extras=tolerant_top_level_extras,
            wire_normalizer=wire_normalizer,
        )
    return normalize_hosted_chat_response(
        response,
        finish_policy=finish_policy,
        allowed_extra_keys=allowed_extra_keys,
        allowed_choice_keys=allowed_choice_keys,
        allowed_message_keys=allowed_message_keys,
        tolerant_top_level_extras=tolerant_top_level_extras,
        wire_normalizer=wire_normalizer,
        allowed_tool_call_keys=allowed_tool_call_keys,
    )


def _new_zero_retry_session() -> requests.Session:
    """Build one zero-transport-retry session for the per-thread registry.

    ADR-222 (TASK-34418) + task-34387: identical wire semantics to the
    session ``owned_json_post`` used to build per call -- a default session
    with the transport-level Retry(total=0) mount that keeps every retry
    decision in the engine's own bounded loop. The adapter is mounted by
    :func:`create_pooled_default_session` at pooled-session creation (its
    configuration is part of the pool key), so the shared session is never
    mutated after creation. Resolved through this module's
    ``create_pooled_default_session`` global at call time so the existing
    test seam (monkeypatching it) keeps working.
    """
    retry_policy = Retry(
        total=0,
        connect=0,
        read=0,
        redirect=0,
        status=0,
        other=0,
        allowed_methods=frozenset({"POST"}),
        raise_on_status=False,
    )
    return create_pooled_default_session(
        mount_retry=retry_policy,
        mount_prefixes=("https://", "http://"),
    )


def _cached_error_body(response: requests.Response) -> str:
    """Read an error body bounded and exception-safe, caching what was read."""
    from tldw_chatbook.Chat.provider_error_reason import bounded_response_body

    body = bounded_response_body(response)
    if not isinstance(getattr(response, "_content", None), (bytes, bytearray)):
        # The provider-reason reader below then sees the same bounded bytes
        # instead of a half-consumed stream.
        response._content = body.encode("utf-8")
        response._content_consumed = True
    return body


@_provider_recovery.unqualified
def owned_json_post(
    *,
    config: HostedHTTPTransportConfig,
    route: Literal["chat/completions", "responses"],
    payload: Mapping[str, Any],
    streaming: bool,
    refused_body_protocol_error: bool = False,
) -> dict[str, Any] | OwnedSSEStream:
    """POST JSON with bounded retries and explicit response/session ownership.

    Args:
        config: Fully resolved provider transport values.
        route: Exact hosted generation route.
        payload: Already-built provider request body.
        streaming: Transfer resource ownership to an SSE stream when true.
        refused_body_protocol_error: When true, a successful body that
            arrived whole but is not a JSON object raises
            :class:`HostedChatProtocolError`, which the caller reports as an
            unreadable reply (TASK-34100.5.2); off, it stays the retryable
            502 the other callers keep. A body that was cut off is a
            transport failure (502) either way: one whose read fails, an
            empty one, and one with no ``Content-Length`` or chunked
            framing that stops partway through its JSON.

    Returns:
        A decoded object response or an owned SSE record stream.

    Raises:
        ChatConfigurationError: Status-less, for a base URL the provider
            endpoint contract refuses; nothing is sent.
        ChatAuthenticationError: For authentication failures.
        ChatRateLimitError: For exhausted rate limiting.
        ChatBadRequestError: For other client request failures.
        ChatProviderError: For network, service, or malformed response failures.
        HostedChatProtocolError: Only with ``refused_body_protocol_error``.
    """
    label = (
        config.display_name
        if isinstance(config.display_name, str) and config.display_name.strip()
        else config.provider
    )
    if route not in {"chat/completions", "responses"}:
        raise _transport_error(config.provider, "request route is invalid", label=label)
    from tldw_chatbook.LLM_Calls.LLM_API_Calls_Local import _refuse_a_refused_endpoint
    from tldw_chatbook.provider_registry import RECORDS_BY_KEY

    # TASK-41522: Groq, OpenRouter, DeepSeek, Mistral, Moonshot and Z.ai
    # sent to a base from their own table that no contract had read.
    record = RECORDS_BY_KEY.get(label) if label == config.provider else None
    name = record.display_name if record else label  # "Groq", not "groq"
    _refuse_a_refused_endpoint(name, config.base_url, config.provider, config.provider)
    try:
        base_url = normalize_hosted_chat_base_url(
            config.base_url,
            default=config.base_url,
        )
    except HostedChatBaseURLValidationError:
        raise _transport_error(
            config.provider,
            "transport configuration is invalid",
            label=label,
        ) from None
    if (
        not isinstance(config.provider, str)
        or not config.provider
        or not isinstance(config.api_key, str)
        or config.auth_scheme not in _SUPPORTED_AUTH_SCHEMES
        or (config.auth_scheme in _KEY_REQUIRED_AUTH_SCHEMES and not config.api_key)
        or isinstance(config.timeout, bool)
        or not isinstance(config.timeout, (int, float))
        or not math.isfinite(float(config.timeout))
        or config.timeout <= 0
        or isinstance(config.retries, bool)
        or not isinstance(config.retries, int)
        or isinstance(config.retry_delay, bool)
        or not isinstance(config.retry_delay, (int, float))
        or not math.isfinite(float(config.retry_delay))
        or config.retry_delay < 0
        or not isinstance(payload, Mapping)
        or not isinstance(config.extra_headers, Mapping)
        or any(
            not isinstance(name, str)
            or not name
            or not isinstance(value, str)
            or not value
            or name.lower() in _RESERVED_HEADER_NAMES
            for name, value in config.extra_headers.items()
        )
    ):
        raise _transport_error(config.provider, "transport configuration is invalid", label=label)

    retries = 0 if config.private_request else llm_retry_count(max(0, config.retries))
    url = f"{base_url}/{route}"
    if config.api_key and config.auth_scheme == "api_key_header":
        headers = {
            _API_KEY_HEADER: config.api_key,
            "Content-Type": "application/json",
            **config.extra_headers,
        }
    elif config.api_key:
        headers = {
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
            **config.extra_headers,
        }
    else:
        # bearer_optional with no resolved key: no Authorization header at
        # all -- an empty "Bearer " challenge must never hit the wire under
        # any scheme.
        headers = {
            "Content-Type": "application/json",
            **config.extra_headers,
        }
    from tldw_chatbook.LLM_Calls.provider_sessions import (
        get_session,
        trust_setting_fragment,
    )

    # ADR-222 (TASK-34418): one registry session per (provider, base_url)
    # per thread; the TLS-trust value is part of the key because this call
    # relies on the session's `verify` set at factory time. The zero-retry
    # adapter mount lives in the factory -- mounting per call on a cached
    # session would swap the adapter (and its warm pool) every call.
    session = get_session(
        f"{config.provider}:{base_url}:{trust_setting_fragment()}",
        _new_zero_retry_session,
    )
    response: requests.Response | None = None
    for attempt in range(retries + 1):
        response = None
        try:
            # ADR-222: `requests` never mutates the json= argument (it
            # json.dumps's it per attempt); passing the payload by
            # reference drops a full-history deepcopy per attempt.
            response = session.post(
                url,
                headers=headers,
                json=payload,
                timeout=float(config.timeout),
                stream=True,
                **({"allow_redirects": False} if config.private_request else {}),
            )
            status = int(response.status_code)
            if config.private_request and 300 <= status < 400:
                raise _transport_error(
                    config.provider, "redirect refused", status_code=status, label=label
                )
            if status in _RETRYABLE_STATUS_CODES and attempt < retries:
                delay = _retry_delay(
                    response,
                    attempt=attempt,
                    retry_delay=float(config.retry_delay),
                )
                _best_effort_close(response)
                response = None
                if delay > 0:
                    time.sleep(delay)
                continue
            if status >= 400:
                if config.private_request:
                    _raise_http_error(config.provider, status, label=label)
                if status in {400, 404}:
                    try:
                        error_payload = response.json()
                    except ValueError:
                        error_payload = None
                    unavailable = model_unavailable_error(config.provider, status, error_payload)
                    if unavailable is not None:
                        raise unavailable
                # Mirror chat_with_openai: a strict OpenAI-compatible (or
                # FastAPI 422) server may reject the usage option; drop it
                # once. The body is read bounded and exception-safe, and
                # cached so a refusal below still carries its provider reason.
                if (
                    status in {400, 422}
                    and config.retry_without_stream_options
                    and "stream_options" in payload
                    and "stream_options" in _cached_error_body(response)
                ):
                    logger.warning(
                        "{}: endpoint rejected stream_options; retrying "
                        "without usage reporting.",
                        label,
                    )
                    _best_effort_close(response)
                    response = None
                    return owned_json_post(
                        config=config,
                        route=route,
                        payload={
                            key: value
                            for key, value in payload.items()
                            if key != "stream_options"
                        },
                        streaming=streaming,
                        refused_body_protocol_error=refused_body_protocol_error,
                    )
                _raise_http_error(
                    config.provider,
                    status,
                    label=label,
                    response=response,
                    known_credentials=(config.api_key,),
                )
            if streaming:
                # ADR-222: the stream owns (and closes) its response; the
                # session belongs to the per-thread registry.
                stream = OwnedSSEStream(response=response, session=None)
                response = None
                return stream
            body: object = None
            try:
                if refused_body_protocol_error:
                    body = response.content  # a read that fails is the transport's
                result = response.json()
            except Exception:
                if body is not None and not _cut_short_or_unknown(response, body):
                    raise HostedChatProtocolError(
                        "Hosted Chat response JSON is malformed."
                    ) from None
                raise _transport_error(
                    config.provider, "returned malformed provider JSON", label=label
                ) from None
            if not isinstance(result, Mapping):
                if refused_body_protocol_error:
                    raise HostedChatProtocolError(
                        "Hosted Chat response envelope must be an object."
                    )
                raise _transport_error(
                    config.provider, "response envelope must be an object", label=label
                )
            return deepcopy(dict(result))
        except (ChatAuthenticationError, ChatRateLimitError, ChatBadRequestError):
            raise
        except ChatProviderError:
            raise
        except (requests.ConnectionError, RequestsTimeout) as exc:
            if attempt < retries:
                if response is not None:
                    _best_effort_close(response)
                    response = None
                delay = float(config.retry_delay) * (2**attempt)
                if delay > 0:
                    time.sleep(delay)
                continue
            raise _transport_error(
                config.provider,
                "network request failed",
                status_code=504 if isinstance(exc, RequestsTimeout) else 502,
                label=label,
            ) from None
        except RequestException:
            raise _transport_error(
                config.provider, "network request failed", label=label
            ) from None
        finally:
            if response is not None:
                _best_effort_close(response)
                response = None
    # ADR-222 (TASK-34418): the session is registry-owned for this
    # thread's lifetime and must NOT be closed here; each attempt's
    # response is closed inside the loop above.
    raise _transport_error(config.provider, "request attempts were exhausted", label=label)


def _json_shape_is_safe(value: object) -> bool:
    stack: list[tuple[object, int]] = [(value, 1)]
    scheduled_nodes = 1
    try:
        while stack:
            node, depth = stack.pop()
            if depth > _MAX_JSON_DEPTH:
                return False
            if type(node) is dict:
                for key, child in cast(dict[object, object], node).items():
                    if not isinstance(key, str):
                        return False
                    scheduled_nodes += 1
                    if scheduled_nodes > _MAX_JSON_NODES:
                        return False
                    stack.append((child, depth + 1))
                continue
            if type(node) is list:
                for child in cast(list[object], node):
                    scheduled_nodes += 1
                    if scheduled_nodes > _MAX_JSON_NODES:
                        return False
                    stack.append((child, depth + 1))
                continue
            if node is None or isinstance(node, (str, bool)):
                continue
            if isinstance(node, int) and not isinstance(node, bool):
                continue
            if isinstance(node, float) and math.isfinite(node):
                continue
            return False
    except (RecursionError, TypeError, ValueError):
        return False
    return True


def _level_allowance_value_is_valid(value: object) -> bool:
    """Value rule for level-keyed allowances (choice/message/delta).

    An allowlisted extra may be null, an empty list (no data, e.g. OpenAI's
    ``annotations: []``), a scalar (str/int/float/bool), or a shape-safe
    mapping; anything else (e.g. a non-empty list) fails closed. Valid
    values are validated then dropped -- never passed through.
    """
    if value is None or value == [] or isinstance(value, (str, int, float)):
        return True
    return isinstance(value, Mapping) and _json_shape_is_safe(value)


def _check_top_level_extras(
    mapping: Mapping[str, Any],
    *,
    allowed_extra_keys: frozenset[str],
    tolerant: bool,
    label: str,
) -> None:
    """Check unknown keys at the top/event level.

    Phase 1 semantics: a key in ``allowed_extra_keys`` is dropped from the
    check (no value rule -- the whole envelope was already shape-checked).
    Tolerant mode (ADR-179 Phase 2, custom family): remaining unknown keys
    are dropped when their values are shape-safe. Otherwise fail closed.
    """
    unknown = set(mapping) - _KNOWN_TOP_LEVEL_KEYS - allowed_extra_keys
    if not unknown:
        return
    if not tolerant:
        raise HostedChatProtocolError(f"Hosted Chat {label}.")
    for key in unknown:
        if not _json_shape_is_safe(mapping.get(key)):
            raise HostedChatProtocolError(f"Hosted Chat {label}.")


#: Allowanced keys whose documented value is a LIST of objects, so the scalar
#: or mapping rule above would refuse every real reply carrying them.
#: OpenRouter's ``reasoning_details`` (a reasoning model's structured
#: reasoning, on the message and on stream deltas) is the one such key
#: (TASK-34100.2 AC#16). It applies only to a provider that allowlists the
#: key; the value is validated, then dropped like every allowance.
_LIST_OF_OBJECTS_ALLOWANCES = frozenset({"reasoning_details"})


def _list_of_objects_value_is_valid(value: object) -> bool:
    """Value rule for ``_LIST_OF_OBJECTS_ALLOWANCES``: null, or a list of
    shape-safe mappings (a bare string or number inside fails closed)."""
    if value is None:
        return True
    return (
        isinstance(value, list)
        and all(isinstance(item, Mapping) for item in value)
        and _json_shape_is_safe(value)
    )


def _check_level_extras(
    mapping: Mapping[str, Any],
    *,
    known: frozenset[str],
    allowed: frozenset[str],
    tolerant: bool,
    label: str,
    rules: Mapping[str, Callable[[object], bool]] | None = None,
) -> None:
    """Check unknown keys at the choice, message/delta or tool-call level.

    A key in ``allowed`` (the record's level-keyed allowance) must follow
    the value rule and is dropped from the normalized turn. ``rules`` names
    a stricter rule for a key at this level (a tool call's ``index``).
    Tolerant mode also drops null-valued unknowns; unknown non-null keys
    fail closed.
    """
    unknown = set(mapping) - known
    if not unknown:
        return
    for key in unknown:
        if key in allowed:
            valid = (rules or {}).get(key) or (
                _list_of_objects_value_is_valid
                if key in _LIST_OF_OBJECTS_ALLOWANCES
                else _level_allowance_value_is_valid
            )
            if not valid(mapping.get(key)):
                raise HostedChatProtocolError(f"Hosted Chat {label}.")
        elif not (tolerant and mapping.get(key) is None):
            raise HostedChatProtocolError(f"Hosted Chat {label}.")


def _strict_json_loads(value: str) -> object:
    # task-32805.5: delegate to the one shared strict loader. This family
    # used to accept duplicate keys (last-wins) while the storage family
    # (provider_continuation) rejected them, so a dup-key tool argument
    # accepted here raised an uncaught error when its checkpoint was built.
    # Both now reject duplicate keys.
    try:
        return strict_json_loads(
            value, max_depth=_MAX_JSON_DEPTH, max_nodes=_MAX_JSON_NODES
        )
    except StrictJSONError:
        return _JSON_DECODE_FAILED


_PAYLOAD_MAX_JSON_DEPTH = 64
_PAYLOAD_MAX_JSON_NODES = 50_000
_PAYLOAD_MAX_JSON_STRING_CHARS = 16 * 1024 * 1024
TOOL_FUNCTION_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{2,63}$")


class ProviderPayloadValidators:
    """Shared request-payload validators for hosted Chat-Completions providers.

    Moonshot and Z.ai carried these as two label-only copies; ADR-175 homes
    the mechanics here, parameterized by the provider wire identity. Payload
    builders stay with their providers (ADR-062) and credential resolution
    stays per provider (ADR-012/ADR-062: the neutral layer never imports
    configuration).
    """

    def __init__(self, provider: str, label: str):
        self._provider = provider
        self._label = label

    def bad_request(self, message: str) -> ChatBadRequestError:
        """Build the family bad-request error.

        Args:
            message: Human-readable failure detail.

        Returns:
            The provider-identified ``ChatBadRequestError``.
        """
        return ChatBadRequestError(provider=self._provider, message=message)

    def configuration_error(self, message: str) -> ChatConfigurationError:
        """Build the family configuration error.

        Args:
            message: Human-readable failure detail.

        Returns:
            The provider-identified ``ChatConfigurationError``.
        """
        return ChatConfigurationError(provider=self._provider, message=message)

    def nonnegative_integer(self, 
        settings: Mapping[str, object], name: str, default: int
    ) -> int:
        """Coerce a non-negative integer setting.

        Args:
            settings: Provider settings mapping.
            name: Setting key.
            default: Value used when the key is absent.

        Returns:
            The validated integer.

        Raises:
            ChatConfigurationError: On a negative or non-integer value.
        """
        value = settings.get(name, default)
        if type(value) is not int or value < 0:
            raise self.configuration_error(f"{self._label} {name} must be a non-negative integer.")
        return value

    def nonnegative_number(self, 
        settings: Mapping[str, object], name: str, default: float
    ) -> float:
        """Coerce a finite non-negative numeric setting.

        Args:
            settings: Provider settings mapping.
            name: Setting key.
            default: Value used when the key is absent.

        Returns:
            The validated float.

        Raises:
            ChatConfigurationError: On a non-numeric, negative, or non-finite value.
        """
        value = settings.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise self.configuration_error(f"{self._label} {name} must be numeric.")
        normalized = float(value)
        if not math.isfinite(normalized) or normalized < 0:
            raise self.configuration_error(f"{self._label} {name} must be non-negative.")
        return normalized

    def positive_integer(self, name: str, value: object) -> int:
        """Coerce a positive integer payload value.

        Args:
            name: Setting name, for the error message.
            value: The candidate integer.

        Returns:
            The validated integer.

        Raises:
            ChatBadRequestError: On a zero, negative, or non-integer value.
        """
        if type(value) is not int or value <= 0:
            raise self.bad_request(f"{self._label} {name} is invalid.")
        return value

    def positive_number(self, 
        settings: Mapping[str, object], name: str, default: float
    ) -> float:
        """Coerce a finite positive numeric setting.

        Args:
            settings: Provider settings mapping.
            name: Setting key.
            default: Value used when the key is absent.

        Returns:
            The validated float.

        Raises:
            ChatConfigurationError: On a non-numeric, non-positive, or non-finite value.
        """
        value = settings.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise self.configuration_error(f"{self._label} {name} must be numeric.")
        normalized = float(value)
        if not math.isfinite(normalized) or normalized <= 0:
            raise self.configuration_error(f"{self._label} {name} must be positive and finite.")
        return normalized

    def normalize_stop(self, value: object) -> object:
        """Normalize a stop/stop-sequence value.

        Args:
            value: A non-empty string, or a 1-4 element sequence of them.

        Returns:
            The string, or the sequence as a list.

        Raises:
            ChatBadRequestError: On any other shape.
        """
        if isinstance(value, str) and value:
            return value
        if (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
            and 1 <= len(value) <= 4
            and all(isinstance(item, str) and item for item in value)
        ):
            return list(value)
        raise self.bad_request(f"{self._label} stop is invalid.")

    def normalize_response_format(self, value: object) -> dict[str, Any]:
        """Normalize a response_format payload.

        Args:
            value: A ``text``/``json_object``/``json_schema`` mapping.

        Returns:
            A deep copy of the validated mapping.

        Raises:
            ChatBadRequestError: On an unknown type or unsupported keys.
        """
        if not isinstance(value, Mapping) or not self.json_shape_is_bounded(value):
            raise self.bad_request(f"{self._label} response format is invalid.")
        format_type = value.get("type")
        if format_type in {"text", "json_object"}:
            if set(value) != {"type"}:
                raise self.bad_request(f"{self._label} response format is invalid.")
        elif format_type == "json_schema":
            if set(value) != {"type", "json_schema"} or not isinstance(
                value.get("json_schema"), Mapping
            ):
                raise self.bad_request(f"{self._label} response format is invalid.")
        else:
            raise self.bad_request(f"{self._label} response format is invalid.")
        return deepcopy(dict(value))

    def normalize_call_batch(self, 
        value: object,
        prior_ids: set[str],
    ) -> tuple[dict[str, Any], ...]:
        """Normalize an assistant tool-call batch.

        Args:
            value: Sequence of raw ``{id, type, function}`` call mappings.
            prior_ids: Mutable set of already-seen call ids, extended here.

        Returns:
            The validated calls as a tuple of deep-copied mappings.

        Raises:
            ChatBadRequestError: On a malformed batch, duplicate id, invalid
                function name, or unparseable arguments.
        """
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
            raise self.bad_request(f"{self._label} tool call batch is invalid.")
        calls: list[dict[str, Any]] = []
        for raw_call in value:
            if not isinstance(raw_call, Mapping) or set(raw_call) != {
                "id",
                "type",
                "function",
            }:
                raise self.bad_request(f"{self._label} tool call is malformed.")
            call_id = raw_call.get("id")
            function = raw_call.get("function")
            if (
                not isinstance(call_id, str)
                or not call_id
                or call_id in prior_ids
                or raw_call.get("type") != "function"
                or not isinstance(function, Mapping)
                or set(function) != {"name", "arguments"}
                or not isinstance(function.get("name"), str)
                or not TOOL_FUNCTION_NAME.fullmatch(cast(str, function.get("name")))
                or not isinstance(function.get("arguments"), str)
            ):
                raise self.bad_request(f"{self._label} tool call is malformed.")
            try:
                arguments = json.loads(cast(str, function.get("arguments")))
            except (RecursionError, TypeError, ValueError):  # TASK-48414
                raise self.bad_request(f"{self._label} tool call arguments are invalid.") from None
            if not isinstance(arguments, dict) or not self.json_shape_is_bounded(arguments):
                raise self.bad_request(f"{self._label} tool call arguments are invalid.")
            prior_ids.add(call_id)
            calls.append(deepcopy(dict(raw_call)))
        return tuple(calls)

    def json_shape_is_bounded(self, value: object) -> bool:
        """Check a decoded value against the payload shape caps.

        Args:
            value: An already-decoded JSON value.

        Returns:
            True when depth, node count, string sizes, key types, and float
            finiteness are all within the shared payload caps.
        """
        stack: list[tuple[object, int]] = [(value, 1)]
        nodes = 0
        while stack:
            current, depth = stack.pop()
            nodes += 1
            if nodes > _PAYLOAD_MAX_JSON_NODES or depth > _PAYLOAD_MAX_JSON_DEPTH:
                return False
            if current is None or type(current) in {bool, int}:
                continue
            if isinstance(current, float):
                if not math.isfinite(current):
                    return False
                continue
            if isinstance(current, str):
                if len(current) > _PAYLOAD_MAX_JSON_STRING_CHARS:
                    return False
                continue
            if isinstance(current, Mapping):
                for key, item in current.items():
                    if not isinstance(key, str) or len(key) > _PAYLOAD_MAX_JSON_STRING_CHARS:
                        return False
                    stack.append((item, depth + 1))
                continue
            if isinstance(current, Sequence) and not isinstance(current, (str, bytes)):
                stack.extend((item, depth + 1) for item in current)
                continue
            return False
        return True




def _required_metadata(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or len(value) > _MAX_METADATA_CHARS:
        raise HostedChatProtocolError(f"Hosted Chat {label} is malformed.")
    return value


def _validate_reasoning(
    policy: HostedChatFinishPolicy,
    value: object,
) -> str | None:
    try:
        reasoning = policy.validate_reasoning_content(value)
    except (HostedChatProtocolError, ChatProviderError):
        raise
    except Exception:
        raise HostedChatProtocolError(
            "Hosted Chat reasoning metadata is malformed."
        ) from None
    if reasoning is not None and not isinstance(reasoning, str):
        raise HostedChatProtocolError("Hosted Chat reasoning metadata is malformed.")
    return reasoning


def _validate_finish(
    policy: HostedChatFinishPolicy,
    *,
    finish_reason: object,
    has_text: bool,
    has_calls: bool,
) -> str:
    try:
        normalized = policy.validate_finish(
            finish_reason=finish_reason,
            has_text=has_text,
            has_calls=has_calls,
        )
    except (HostedChatProtocolError, ChatProviderError):
        raise
    except Exception:
        raise HostedChatProtocolError(
            "Hosted Chat finish state is malformed."
        ) from None
    if not isinstance(normalized, str) or not normalized:
        raise HostedChatProtocolError("Hosted Chat finish state is malformed.")
    return normalized


def _tool_call_index_is_valid(value: object) -> bool:
    """An ``index`` on a tool-call item: an int (not a bool) in range."""
    return type(value) is int and 0 <= value < _MAX_TOOL_CALLS


#: Value rules for the keys a record may allow on a non-streaming
#: ``message.tool_calls`` item. OpenRouter numbers each call with ``index``,
#: as a stream delta does (TASK-34100.2 review F4). A key a record allows
#: without a rule here follows the scalar-or-mapping allowance rule.
_TOOL_CALL_ALLOWANCE_RULES: dict[str, Callable[[object], bool]] = {
    "index": _tool_call_index_is_valid,
}


def _normalize_tool_calls(
    value: object,
    *,
    tolerant_extras: bool = False,
    allowed_keys: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise HostedChatProtocolError("Hosted Chat tool calls are malformed.")
    if len(value) > _MAX_TOOL_CALLS:
        raise HostedChatProtocolError("Hosted Chat tool call limit was exceeded.")
    calls: list[dict[str, Any]] = []
    call_ids: set[str] = set()
    for raw_call in value:
        if not isinstance(raw_call, Mapping):
            raise HostedChatProtocolError("Hosted Chat tool call is malformed.")
        keys = set(raw_call)
        if not _REQUIRED_TOOL_CALL_KEYS <= keys:
            raise HostedChatProtocolError("Hosted Chat tool call is malformed.")
        if not tolerant_extras:
            # Tolerant profile (controller ruling a): call objects may carry
            # extra keys (ollama emits ``index``); id/type/function stay
            # mandatory and extras are dropped, never passed through. A strict
            # record may allow named extras (Fireworks: ``index``, ``name``;
            # OpenRouter: ``index``), each validated by its
            # ``_TOOL_CALL_ALLOWANCE_RULES`` rule, then dropped.
            _check_level_extras(
                raw_call,
                known=_REQUIRED_TOOL_CALL_KEYS,
                allowed=allowed_keys,
                tolerant=False,
                label="tool call is malformed",
                rules=_TOOL_CALL_ALLOWANCE_RULES,
            )
        call_id = _required_metadata(raw_call.get("id"), "tool ID")
        if raw_call.get("type") != "function" or call_id in call_ids:
            raise HostedChatProtocolError("Hosted Chat tool identity is malformed.")
        function = raw_call.get("function")
        if not isinstance(function, Mapping) or set(function) != {"name", "arguments"}:
            raise HostedChatProtocolError("Hosted Chat tool function is malformed.")
        name = _required_metadata(function.get("name"), "tool name")
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            raise HostedChatProtocolError("Hosted Chat tool arguments are malformed.")
        decoded_arguments = _strict_json_loads(arguments)
        if decoded_arguments is _JSON_DECODE_FAILED or not isinstance(
            decoded_arguments, Mapping
        ):
            raise HostedChatProtocolError("Hosted Chat tool arguments are malformed.")
        call_ids.add(call_id)
        calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
    return tuple(calls)


def _finish_stream_tools(
    states: Mapping[int, _StreamToolState],
) -> tuple[dict[str, Any], ...]:
    if not states:
        return ()
    if tuple(sorted(states)) != tuple(range(len(states))):
        raise HostedChatProtocolError("Hosted Chat stream tool indexes are incomplete.")
    return _normalize_tool_calls(
        [
            {
                "id": states[index].call_id,
                "type": "function",
                "function": {
                    "name": states[index].name,
                    "arguments": "".join(states[index].arguments),
                },
            }
            for index in range(len(states))
        ]
    )


def _tool_character_count(tool_calls: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        len(cast(str, call["id"]))
        + len(cast(str, cast(Mapping[str, Any], call["function"])["name"]))
        + len(cast(str, cast(Mapping[str, Any], call["function"])["arguments"]))
        for call in tool_calls
    )


def _build_turn(
    *,
    text: str,
    reasoning_content: str | None,
    tool_calls: tuple[dict[str, Any], ...],
    finish_reason: str,
    usage: dict[str, Any] | None,
) -> HostedChatTurn:
    assistant_message: dict[str, Any] = {"role": "assistant", "content": text}
    if reasoning_content is not None:
        assistant_message["reasoning_content"] = reasoning_content
    if tool_calls:
        assistant_message["tool_calls"] = deepcopy(list(tool_calls))
    return HostedChatTurn(
        text=text,
        tool_calls=deepcopy(tool_calls),
        assistant_message=assistant_message,
        finish_reason=finish_reason,
        reasoning_content=reasoning_content,
        usage=deepcopy(usage),
    )


def _best_effort_close(resource: object) -> None:
    try:
        cast(Any, resource).close()
    except Exception:
        pass


#: One JSON string (group 1 is its closing quote, absent while it is still
#: open where the text stops) or one bracket. Linear: the string's two inner
#: alternatives start on different characters, so nothing backtracks.
_JSON_STRUCTURE_RE = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*(")?|[\[\]{}]', re.DOTALL)
#: Characters of a bare JSON token: a number, ``true``, ``false`` or ``null``.
_BARE_TOKEN_CHARACTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.+-"
)
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
#: The most digits a ``Content-Length`` this module compares may have.
_MAX_LENGTH_DIGITS = 19


def _cut_short_or_unknown(response: object, body: object) -> bool:
    """:func:`_body_was_cut_short`, or True when the judgement itself fails.

    Re-review (2026-11-29): a judgement that raises (odd headers, a decoder
    error) must not leave the send as some other error. It keeps dev's
    answer, the transport's retried 502, and logs only the error's type.
    """
    try:
        return _body_was_cut_short(response, body)
    except Exception as exc:
        logger.warning(
            "Hosted Chat could not judge an unreadable body's framing ({}); "
            "treating it as cut off.",
            type(exc).__name__,
        )
        return True


def _body_was_cut_short(response: object, body: object) -> bool:
    """Whether a successful body that did not decode was cut off, not refused.

    TASK-34100.5.2 review r2: a response with neither ``Content-Length`` nor
    chunked ``Transfer-Encoding`` ends when the connection closes, so
    ``requests`` reads a body a server or proxy closed early as if it were
    whole. That body, and an empty one (the stream path's rule: an empty
    body is cut off too), stay the transport's retried 502, as on dev. A
    framed body that arrived whole is refused.

    Code review (2026-11-28): the framing is checked here, not trusted to
    the transport. urllib3 2.x raises on a body shorter than its
    ``Content-Length``, but urllib3 1.26 returns it, so the bytes that came
    over the wire are compared with the length the server declared.

    Args:
        response: The ``requests`` response the body was read from.
        body: Its bytes.

    Returns:
        True for an empty body, a body shorter than its ``Content-Length``,
        or an unframed one (or one whose wire length is unknown) that stops
        partway through its JSON.
    """
    if not isinstance(body, (bytes, bytearray)):
        return False
    if not body.strip():
        return True
    headers = cast(Any, response).headers
    if "chunked" in str(headers.get("Transfer-Encoding", "")).casefold():
        # urllib3 (1.26 and 2.x) raises on a chunked body that stops before
        # its last chunk, so one that was read arrived whole.
        return False
    declared = _declared_content_length(headers)
    if declared is not None:
        received = _wire_bytes_received(response, body, headers)
        if received is not None:
            return received < declared
    raw = bytes(body)
    # Decode by the bytes, as RFC 8259 and requests' own guess do, not by a
    # charset label that may be wrong; a BOM is stripped.
    encoding = requests.utils.guess_json_utf(raw) or "utf-8"
    return _json_text_ends_early(raw.decode(encoding, errors="replace"))


def _declared_content_length(headers: Any) -> int | None:
    """The ``Content-Length`` the server declared, or None if it framed none."""
    value = headers.get("Content-Length")
    if value is None:
        return None
    parts = {part.strip() for part in str(value).split(",")}
    if len(parts) != 1:
        # Conflicting lengths. urllib3 refuses them (InvalidHeader) before a
        # body is read, so this is defensive: no length to compare with.
        return None
    (part,) = parts
    # Re-review (2026-11-29): no real body needs more than 19 digits (2**63
    # has 19), and int() refuses a string past 4,300 digits with ValueError,
    # which would escape the send as a configuration error.
    if not (part.isascii() and part.isdigit()) or len(part) > _MAX_LENGTH_DIGITS:
        return None
    try:
        return int(part)
    except ValueError:
        return None


def _wire_bytes_received(response: object, body: bytes | bytearray, headers: Any) -> int | None:
    """How many body bytes came over the wire, or None when it cannot be told.

    urllib3's ``tell()`` counts the bytes before content decoding. Without
    it, the decoded length stands in only for a body sent unencoded.
    """
    tell = getattr(getattr(response, "raw", None), "tell", None)
    if callable(tell):
        try:
            count = tell()
        except Exception:
            count = None
        if type(count) is int:
            return count
    coding = str(headers.get("Content-Encoding", "identity")).strip().casefold()
    return len(body) if coding in ("", "identity") else None


def _json_text_ends_early(text: str) -> bool:
    """Whether ``text`` stops partway through a JSON value.

    True only when a non-empty ending makes ``text`` parse, so it is never
    true for a body that is whole, valid or not (an HTML page, extra data
    after the object, a bracket that closes nothing, a complete document).
    Every step is linear in the text (code review, 2026-11-28: a regex
    anchored at the end made it quadratic). A text nested deeper than the
    hosted parser accepts (``_MAX_JSON_DEPTH``) is not judged: even whole,
    that reply could not be read.

    Args:
        text: The decoded body.

    Returns:
        Whether ``text`` is a proper prefix of a JSON document.
    """
    closers: list[str] = []
    ending: str | None = None
    for match in _JSON_STRUCTURE_RE.finditer(text):
        token = match.group()
        if token in ("{", "["):
            closers.append("}" if token == "{" else "]")
            if len(closers) > _MAX_JSON_DEPTH:
                return False
        elif token in ("}", "]"):
            if not closers or closers.pop() != token:
                return False
        elif match.group(1) is None:  # a string still open where the text stops
            ending = _open_string_ending(token, lone_backslash=match.end() < len(text))
    if ending is None:
        start = len(text)
        while start and text[start - 1] in _BARE_TOKEN_CHARACTERS:
            start -= 1
        bare = text[start:]
        ending = next(
            (
                word[len(bare) :]
                for word in ("true", "false", "null")
                if bare and word.startswith(bare)
            ),
            "",
        )
        if bare and bare[0] in "-0123456789" and bare[-1] in ".eE+-":
            ending = "0"  # a number cut after its sign, point or exponent
    closing = "".join(reversed(closers))
    for filler in ("", "null", ":null", '"":null'):
        completion = ending + filler + closing
        if not completion:
            continue  # the text is already whole, so it is not cut short
        try:
            json.loads(text + completion)
        except (ValueError, RecursionError):
            continue
        return True
    return False


def _open_string_ending(token: str, *, lone_backslash: bool) -> str:
    """The characters that close a JSON string the text stops inside.

    Args:
        token: The open string, from its opening quote.
        lone_backslash: Whether the text stops after an unpaired backslash.

    Returns:
        A closing quote, after whatever finishes a cut escape.
    """
    if lone_backslash:
        return 'n"'
    digits = 0
    while digits < 4 and digits < len(token) and token[-1 - digits] in _HEX_DIGITS:
        digits += 1
    head = len(token) - digits  # index just past the would-be ``u``
    if digits < 4 and head >= 2 and token[head - 1] == "u":
        slashes = 0
        while slashes < head - 1 and token[head - 2 - slashes] == "\\":
            slashes += 1
        if slashes % 2:
            return "0" * (4 - digits) + '"'  # a \u escape cut before its digits
    return '"'


def _transport_error(
    provider: str,
    detail: str,
    *,
    status_code: int = 502,
    label: str | None = None,
) -> ChatProviderError:
    return ChatProviderError(
        provider=provider,
        message=f"{label or provider} {detail}.",
        status_code=status_code,
    )


def _raise_http_error(
    provider: str,
    status: int,
    *,
    label: str | None = None,
    response: object | None = None,
    known_credentials: tuple[str, ...] = (),
) -> Never:
    name = label or provider
    if status in {401, 403}:
        error: Exception = ChatAuthenticationError(
            provider=provider,
            message=f"{name} authentication failed. Check the API key.",
        )
    elif status == 429:
        error = ChatRateLimitError(
            provider=provider,
            message=f"{name} rate limit exceeded. Retry later.",
        )
    elif status == 404:
        # Usually an unknown model, or one this key cannot use: Fireworks,
        # SambaNova, Nous and GMI check the model before the key (probed
        # 2026-09-30, TASK-33640).
        error = ChatBadRequestError(
            provider=provider,
            message=(
                f"{name} could not find that model or endpoint (status 404). "
                "Check the model name and that your key can use it."
            ),
            status_code=404,
        )
    elif 400 <= status < 500:
        error = ChatBadRequestError(
            provider=provider,
            message=f"{name} rejected the request (status {status}).",
        )
    else:
        error = _transport_error(
            provider,
            f"service failed (status {status})",
            status_code=status,
            label=label,
        )
    # TASK-34100.5: keep the provider's own allowlisted sentence (error.message)
    # as data on the exception; the chain stays severed (no body in str()).
    from tldw_chatbook.Chat.provider_error_reason import attach_provider_reason

    raise attach_provider_reason(
        error, response, known_credentials=known_credentials
    ) from None


#: task-32805.4: an upper bound on a provider-supplied Retry-After. api_base_url
#: is user-configurable for these providers and time.sleep() runs on the
#: gateway worker thread that Stop cannot interrupt, so an unbounded value
#: (e.g. Retry-After: 99999999) pins the worker for an arbitrary time.
_MAX_RETRY_AFTER_SECONDS = 60.0


def _retry_delay(
    response: requests.Response,
    *,
    attempt: int,
    retry_delay: float,
) -> float:
    raw_value = response.headers.get("Retry-After")
    if raw_value is not None:
        try:
            if raw_value.strip().isdigit():
                # Bounded (TASK-32853): api_base_url is user-configurable for
                # every hosted provider, so a misbehaving endpoint can name
                # any delay -- and Stop cancels the task but cannot interrupt
                # this worker thread's sleep. Honour the header only up to
                # the cap; a longer demand still retries, after the cap.
                return min(
                    max(0.0, float(int(raw_value.strip()))),
                    _MAX_RETRY_AFTER_SECONDS,
                )
            from email.utils import parsedate_to_datetime

            parsed = parsedate_to_datetime(raw_value)
            return min(
                max(0.0, parsed.timestamp() - time.time()),
                _MAX_RETRY_AFTER_SECONDS,
            )
        except (OverflowError, TypeError, ValueError):
            pass
    return min(retry_delay * (2**attempt), _MAX_RETRY_AFTER_SECONDS)


def _invalid_base_url() -> HostedChatBaseURLValidationError:
    return HostedChatBaseURLValidationError("Hosted Chat API base URL is malformed.")


def _endpoint_markers(path: str) -> frozenset[tuple[int, str]]:
    segments = tuple(segment.casefold() for segment in path.strip("/").split("/"))
    markers = {
        (index, segment)
        for index, segment in enumerate(segments)
        if segment == "responses"
        or (segment == "models" and index == len(segments) - 1)
    }
    markers.update(
        (index, "chat/completions")
        for index in range(len(segments) - 1)
        if segments[index : index + 2] == ("chat", "completions")
    )
    return frozenset(markers)


def _terminal_chat_suffix_is_valid(path: str) -> bool:
    segments = tuple(path.strip("/").split("/"))
    markers = _endpoint_markers(path)
    if not markers:
        return True
    return markers == {(len(segments) - 2, "chat/completions")} and segments[-2:] == (
        "chat",
        "completions",
    )


def _validate_percent_encoded_path(path: str) -> None:
    validation_path = path
    markers = _endpoint_markers(validation_path)
    for _pass in range(_MAX_PATH_DECODE_PASSES):
        if _ENCODED_PATH_SEPARATOR_RE.search(validation_path):
            raise _invalid_base_url()
        try:
            decoded_path = unquote(validation_path, errors="strict")
        except UnicodeDecodeError as exc:
            raise _invalid_base_url() from exc
        if decoded_path == validation_path:
            break
        decoded_markers = _endpoint_markers(decoded_path)
        if (
            any(
                ord(character) < 32 or ord(character) == 127
                for character in decoded_path
            )
            or "\\" in decoded_path
            or any(segment in {".", ".."} for segment in decoded_path.split("/"))
            or decoded_markers - markers
        ):
            raise _invalid_base_url()
        validation_path = decoded_path
        markers = decoded_markers
    if _PERCENT_ESCAPE_RE.search(validation_path) is not None:
        raise _invalid_base_url()


def normalize_hosted_chat_base_url(value: object, *, default: str) -> str:
    """Return one structural hosted Chat API base without a request suffix.

    Args:
        value: Configured base URL. ``None`` selects ``default``.
        default: Provider-owned default base URL.

    Returns:
        The validated base URL without a trailing slash or terminal exact
        lowercase ``/chat/completions`` suffix.

    Raises:
        HostedChatBaseURLValidationError: If the URL is malformed, unsafe, or
            already names an ambiguous request/discovery endpoint.
    """
    candidate = default if value is None else value
    if (
        not isinstance(candidate, str)
        or not candidate
        or len(candidate) > _MAX_URL_LENGTH
        or candidate != candidate.strip()
        or any(character.isspace() for character in candidate)
        or any(ord(character) < 32 or ord(character) == 127 for character in candidate)
        or "\\" in candidate
        or "?" in candidate
        or "#" in candidate
    ):
        raise _invalid_base_url()

    try:
        parsed = urlsplit(candidate)
        port = parsed.port
    except ValueError as exc:
        raise _invalid_base_url() from exc
    if parsed.scheme.casefold() not in {"http", "https"} or not parsed.hostname:
        raise _invalid_base_url()
    if parsed.username is not None or parsed.password is not None:
        raise _invalid_base_url()
    if any(character in parsed.netloc for character in '\\%|^{}<>"`'):
        raise _invalid_base_url()
    if parsed.query or parsed.fragment:
        raise _invalid_base_url()
    if parsed.netloc.endswith(":") or (port is not None and not 0 < port < 65_536):
        raise _invalid_base_url()

    path = parsed.path
    if (
        "//" in path
        or re.search(r"%(?![0-9A-Fa-f]{2})", path) is not None
        or any(segment in {".", ".."} for segment in path.split("/"))
        or not _terminal_chat_suffix_is_valid(path)
    ):
        raise _invalid_base_url()
    _validate_percent_encoded_path(path)

    path = path.rstrip("/")
    suffix = "/chat/completions"
    if path.endswith(suffix):
        path = path[: -len(suffix)]
    return f"{parsed.scheme.casefold()}://{parsed.netloc}{path}".rstrip("/")
