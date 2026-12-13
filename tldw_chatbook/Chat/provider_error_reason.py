"""The provider's own reason for a failed request, made safe to show.

TASK-34100.5 AC#4 (gap-06). A failed first reply used to keep only a category
and a status ("authentication failed. Status: 401."), dropping the one
sentence the provider wrote for the user -- OpenRouter's "API key expired.",
Google's "This model ... is no longer available ... use models/<newer>".

Exactly one field is allowlisted: ``error.message`` of a JSON error body
(the OpenAI, OpenRouter, Anthropic and Google shapes all carry it). Nothing
else in the body -- headers echoed in metadata, request ids, types -- is
read. The text is capped at :data:`PROVIDER_REASON_MAX_CHARS`, stripped of
anything that looks like a key (including the masked ``sk-ab***cd`` echo
OpenAI returns), and escaped for Rich markup. Callers prefix it with the
provider's display name.

``error.param`` is also read, for classification only and never shown: the
name of the request field a 400 rejects, kept only when it is shaped like a
field path (:func:`param_from_error_body`, TASK-34100.28 review round r2).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Iterable

from rich.markup import escape as escape_markup

#: Hard cap on the provider's own sentence in user copy.
PROVIDER_REASON_MAX_CHARS = 200

#: Read at most this much of an error body; error JSON is small.
_MAX_BODY_BYTES = 65536

#: A key-shaped token: a known prefix (``-`` or ``_`` after it: Groq's
#: ``gsk_``, Hugging Face's ``hf_``), or any run with a masked middle.
_KEY_SHAPED = re.compile(
    r"(?:\b(?:sk|pk|rk|xai|gsk|hf|sk-ant|sk-or)[-_][A-Za-z0-9_\-*]{4,}"
    r"|\bAIza[0-9A-Za-z_\-]{10,}"
    r"|\b[A-Za-z0-9_\-]{2,}\*{3,}[A-Za-z0-9_\-*]*"
    r"|\b(?:Bearer|bearer)\s+[A-Za-z0-9_\-.=]{8,})"
)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")


def reason_from_error_body(body: object) -> str:
    """Return the allowlisted ``error.message`` from a provider error body.

    Args:
        body: The response body as text or bytes.

    Returns:
        The provider's message, or ``""`` when the body is not the expected
        JSON shape.
    """
    if isinstance(body, (bytes, bytearray)):
        body = bytes(body[:_MAX_BODY_BYTES]).decode("utf-8", "replace")
    if not isinstance(body, str) or not body.strip():
        return ""
    try:
        payload = json.loads(body[:_MAX_BODY_BYTES])
    except (TypeError, ValueError):
        return ""
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        payload = payload[0]  # Google can wrap the error object in a list.
    error = payload.get("error") if isinstance(payload, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return message if isinstance(message, str) else ""


#: A request field path as providers name it in ``error.param``
#: (``reasoning.effort``, ``max_tokens``, ``messages[0].content``).
_PARAM_SHAPED = re.compile(r"[A-Za-z_][A-Za-z0-9_.\[\]-]{0,63}")


def param_from_error_body(body: object) -> str | None:
    """Return the request field a provider's JSON error blames, if it names one.

    TASK-34100.28 review round r2 (V2-1): a 400 can name the rejected field
    only in ``error.param`` (OpenAI: "Unsupported value: 'low' is not
    supported with the 'gpt-5.2-pro' model.", param ``reasoning.effort``).
    It is a field of the request we sent, kept for classification only and
    never shown; anything that is not a field path is dropped.

    Args:
        body: The response body as text or bytes.

    Returns:
        The field path, or ``None``.
    """
    if isinstance(body, (bytes, bytearray)):
        body = bytes(body[:_MAX_BODY_BYTES]).decode("utf-8", "replace")
    if not isinstance(body, str) or not body.strip():
        return None
    try:
        payload = json.loads(body[:_MAX_BODY_BYTES])
    except (TypeError, ValueError):
        return None
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        payload = payload[0]
    error = payload.get("error") if isinstance(payload, dict) else None
    param = error.get("param") if isinstance(error, dict) else None
    if isinstance(param, str) and _PARAM_SHAPED.fullmatch(param):
        return param
    return None


def bounded_response_body(response: object) -> str:
    """Read at most :data:`_MAX_BODY_BYTES` of an HTTP error response body."""
    if response is None:
        return ""
    try:
        content = getattr(response, "_content", None)
        if isinstance(content, (bytes, bytearray)) and content:
            return bytes(content[:_MAX_BODY_BYTES]).decode("utf-8", "replace")
        iter_content = getattr(response, "iter_content", None)
        if callable(iter_content):
            chunks: list[bytes] = []
            size = 0
            for chunk in iter_content(chunk_size=8192):
                if not chunk:
                    continue
                chunks.append(chunk)
                size += len(chunk)
                if size >= _MAX_BODY_BYTES:
                    break
            return b"".join(chunks)[:_MAX_BODY_BYTES].decode("utf-8", "replace")
        text = getattr(response, "text", "")
        return text[:_MAX_BODY_BYTES] if isinstance(text, str) else ""
    except Exception:  # noqa: BLE001 -- the reason is optional copy
        return ""


def safe_provider_reason(reason: str, *, known_credentials: Iterable[str] = ()) -> str:
    """Cap, scrub and markup-escape one provider sentence.

    Args:
        reason: Raw provider text.
        known_credentials: Exact secrets that must never appear.

    Returns:
        Display-safe text, or ``""`` when nothing usable remains.
    """
    text = _CONTROL.sub(" ", reason or "")
    for credential in known_credentials:
        if credential and len(credential) >= 6:
            text = text.replace(credential, "(key hidden)")
    text = _KEY_SHAPED.sub("(key hidden)", text)
    text = " ".join(text.split())
    if len(text) > PROVIDER_REASON_MAX_CHARS:
        text = text[: PROVIDER_REASON_MAX_CHARS - 1].rstrip() + "…"
    return escape_markup(text) if text else ""


def provider_reason_for_exception(
    exc: BaseException, *, known_credentials: Iterable[str] = ()
) -> str:
    """Find the provider's own reason on an exception, made safe to show.

    An adapter can attach it as ``provider_reason``; otherwise the HTTP error
    the exception was raised from (``__cause__``, or an unsuppressed
    ``__context__``) is read for its body. ``raise ... from None`` is
    respected: a deliberately severed chain (the sensitive-request policy)
    yields nothing. A sensitive request yields nothing either, whatever its
    chain kept (TASK-33621.26): an OpenAI 400 is raised with the HTTP error
    as its context, and a stream raises it after ``chat_api_call`` returned,
    so neither passes through the rewrite that severs the chain.

    Args:
        exc: The provider failure.
        known_credentials: Exact secrets to scrub.

    Returns:
        Display-safe provider text, or ``""``.
    """
    from tldw_chatbook.Utils.sensitive_llm_logging import is_sensitive_llm_request

    if is_sensitive_llm_request():
        return ""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        explicit = getattr(current, "provider_reason", None)
        if isinstance(explicit, str) and explicit.strip():
            return safe_provider_reason(explicit, known_credentials=known_credentials)
        response: Any = getattr(current, "response", None)
        if response is not None:
            reason = reason_from_error_body(bounded_response_body(response))
            if reason:
                return safe_provider_reason(reason, known_credentials=known_credentials)
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return ""


#: llama.cpp's error type for a prompt longer than the server's context, and
#: the sentence its message carries (review round 2, V2-F3).
_CONTEXT_OVERFLOW_TYPES = frozenset({"exceed_context_size_error"})
_CONTEXT_OVERFLOW_TEXT = "exceeds the available context size"

#: The category and the fix a context overflow is reported with.
CONTEXT_OVERFLOW_CATEGORY = "this message doesn't fit the server's context"
CONTEXT_OVERFLOW_FIX = (
    " Start the server with a larger context size (llama.cpp: -c), or Set "
    "context size: add a context_window for this model under "
    "model_capabilities.models in config.toml so chatbook sizes requests to it."
)


def _body_is_context_overflow(body: str) -> bool:
    try:
        payload = json.loads(body[:_MAX_BODY_BYTES]) if body.strip() else None
    except (TypeError, ValueError):
        return False
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return False
    message = error.get("message")
    return error.get("type") in _CONTEXT_OVERFLOW_TYPES or (
        isinstance(message, str) and _CONTEXT_OVERFLOW_TEXT in message
    )


def is_context_overflow_error(exc: BaseException) -> bool:
    """Whether the server refused the request as longer than its context.

    Reads the error type for classification only (it is never shown). A
    ``context_overflow`` attribute set by an adapter counts too, so a copy
    built without the body (a sensitive request) still names the fix.

    Args:
        exc: The provider failure.

    Returns:
        True for a context-size refusal anywhere on the unsuppressed chain.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "context_overflow", False) is True:
            return True
        response: Any = getattr(current, "response", None)
        if response is not None and _body_is_context_overflow(
            bounded_response_body(response)
        ):
            return True
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return False


def rejected_sent_tool(
    exc: BaseException, tools: Sequence[Mapping[str, Any]] | None
) -> str | None:
    """Name the sent tool a provider's bad request blames (TASK-33621.26).

    A background run's sensitive policy drops the provider's text, so the
    Console's tool copy had nothing to match and its card could not say which
    tool to turn off (owner decision 2026-11-29). This reads the provider's
    bounded error body off the failure itself and keeps only what
    ``rejected_tool_name`` -- the normal send's rule -- returns: one of the
    names in ``tools`` exactly as sent, or nothing. No provider text is
    returned, logged or kept.

    The walk follows ``__cause__`` and an unsuppressed ``__context__`` through
    API errors only, and stops at the first HTTP response, as
    ``_note_provider_failure`` does. That keeps it off most unrelated errors,
    but it can still read an earlier request's answer: a failure raised
    ``from`` that request's HTTP error, or one with no response of its own
    raised while that request's API error was being handled. No production
    path raises either today, and the result is still only a name this
    request sent.

    Args:
        exc: The provider failure. One whose chain a rewrite has already
            severed carries this function's earlier answer as
            ``rejected_tool``.
        tools: The OpenAI-shape tool definitions the request sent.

    Returns:
        The blamed tool's sent name, or None.
    """
    from tldw_chatbook.Provider_Contract import ChatAPIError, ChatBadRequestError

    if not tools or not isinstance(exc, ChatBadRequestError):
        return None
    sent = {
        name
        for tool in tools
        if isinstance(tool, Mapping)
        for function in (tool.get("function"),)
        if isinstance(function, Mapping)
        for name in (function.get("name"),)
        if isinstance(name, str)
    }
    kept = getattr(exc, "rejected_tool", None)
    if kept is not None:
        return kept if isinstance(kept, str) and kept in sent else None
    from tldw_chatbook.Agents.native_tools import rejected_tool_name

    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response: Any = getattr(current, "response", None)
        if response is not None:
            return rejected_tool_name(bounded_response_body(response), tools)
        if current is not exc and not isinstance(current, ChatAPIError):
            return None
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    return None


def attach_provider_reason(
    exc: BaseException,
    response: object,
    *,
    known_credentials: Iterable[str] = (),
) -> BaseException:
    """Record a response's allowlisted reason on ``exc`` (returns ``exc``).

    Nothing is recorded for a sensitive request (the policy every other
    error-detail path honours), and the exact credentials the request
    carried are replaced before the reason is kept. The blamed request
    field, when the body names one, is kept as ``provider_param``.
    """
    from tldw_chatbook.Utils.sensitive_llm_logging import is_sensitive_llm_request

    if is_sensitive_llm_request():
        return exc
    body = bounded_response_body(response)
    reason = reason_from_error_body(body)
    param = param_from_error_body(body)
    if param is not None:
        try:
            exc.provider_param = param  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 -- slotted exception types
            pass
    try:
        status = getattr(response, "status_code", None)
        if type(status) is int and status in IMAGE_REFUSAL_STATUSES:  # noqa: E721 -- integer statuses exclude bool/coercions
            exc.image_input_rejected = _body_mentions_image(body)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 -- optional classification, no retained body
        pass
    for credential in known_credentials:
        if credential and len(credential) >= 6:
            reason = reason.replace(credential, "(key hidden)")
    if reason:
        try:
            exc.provider_reason = reason  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 -- slotted exception types
            pass
    return exc


#: Generic provider failures whose HTTP status has a plainer meaning than
#: "provider unavailable" (TASK-33621.5). 502/503 keep that default.
PROVIDER_STATUS_CATEGORIES = {
    408: "request timed out",
    500: "internal server error",
    504: "gateway timed out",
}


#: TASK-34100.5.2: the category of a successful reply the app could not read.
UNREADABLE_REPLY_CATEGORY = "the app could not read the reply"


def provider_error_category(exc: BaseException) -> str:
    """Name what one provider failure means, without any of its content.

    Args:
        exc: Exception raised by the provider adapter.

    Returns:
        A short lower-case category, e.g. "rate limit exceeded".
    """
    from tldw_chatbook.Provider_Contract import (
        ChatAuthenticationError,
        ChatBadRequestError,
        ChatConfigurationError,
        ChatProviderError,
        ChatRateLimitError,
        ChatUnreadableReplyError,
    )

    category = "unexpected provider error"
    if isinstance(exc, ChatAuthenticationError):
        category = "authentication failed"
    elif isinstance(exc, ChatRateLimitError):
        category = "rate limit exceeded"
    elif isinstance(exc, ChatBadRequestError):
        category = "bad request"
    elif isinstance(exc, ChatConfigurationError):
        category = "configuration error"
    elif isinstance(exc, ChatUnreadableReplyError):
        # TASK-34100.5.2: the provider answered; it is not "unavailable".
        category = UNREADABLE_REPLY_CATEGORY
    elif isinstance(exc, ChatProviderError):
        # TASK-33621.5 AC#1: a status with its own meaning says it; a 504
        # read "provider unavailable" although the gateway timed out.
        category = PROVIDER_STATUS_CATEGORIES.get(
            getattr(exc, "status_code", None), "provider unavailable"
        )
    if getattr(exc, "status_code", None) == 404 and not isinstance(
        exc, (ChatAuthenticationError, ChatRateLimitError)
    ):
        # TASK-34100.5 AC#4: a 404 is the model, whichever class carried it
        # (live: Gemini's retired-model 404 arrived as a provider error).
        category = "model or endpoint not found"
    if is_context_overflow_error(exc):
        category = CONTEXT_OVERFLOW_CATEGORY  # review round 2, V2-F3
    return category


#: TASK-33621.11 AC#3: the statuses a provider refuses an image input with.
#: Any other status (a 401, a 429, a 500 that happens to mention the image)
#: says nothing about whether the image can be read.
IMAGE_REFUSAL_STATUSES = frozenset({400, 413, 415, 422})
_IMAGE_INPUT_PATH = re.compile(
    r"(?:messages\.\d+\.content\.\d+\.(?:image\.source(?:\.[A-Za-z_]\w*)*"
    r"|image_url(?:\.url)?)|content\.\d+\.image\.source(?:\.[A-Za-z_]\w*)*)\Z"
)
_IMAGE_REJECTION_CLAUSE = re.compile(
    r"(?:image does not match the provided media type\b"
    r"|(?:invalid|unsupported) image format\b"
    r"|image exceeds\b[^\n]{0,200}\bmaximum\b"
    r"|image is too large\b"
    r"|unsupported media type for image input\b"
    r"|this model does not support (?:vision|image) input\b"
    r"|image input is not supported\b"
    r"|you uploaded an unsupported image\b)",
    re.IGNORECASE,
)


def _is_image_input_path(path: str) -> bool:
    """Accept only rooted input-content paths, including bracket indices."""
    path = re.sub(r"\[(\d+)\]", r".\1", path)
    return _IMAGE_INPUT_PATH.fullmatch(path) is not None


def _text_rejects_image_input(text: str) -> bool:
    """Require an initial rejection clause or an initial image field path."""
    text = text.strip()
    path, separator, _detail = text.partition(":")
    return bool(
        (separator and _is_image_input_path(path))
        or _IMAGE_REJECTION_CLAUSE.match(text)
    )


def _body_mentions_image(body: str) -> bool:
    """Classify bounded error evidence, never echoed schemas or metadata."""
    body = body[:_MAX_BODY_BYTES].strip()
    try:
        payload = json.loads(body) if body else None
    except (TypeError, ValueError):
        # A truncated/malformed JSON envelope is unknown, not plain text.
        return not body.startswith(("{", "[", '"')) and _text_rejects_image_input(body)
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        payload = payload[0]  # Google can wrap the error object in a list.
    if not isinstance(payload, dict):
        return False
    error = payload.get("error")
    if isinstance(error, dict):
        if any(
            isinstance(error.get(key), str)
            and error[key].lower() == "invalid_image_format"
            for key in ("code", "type")
        ):
            return True
        param = error.get("param")
        if isinstance(param, str) and _is_image_input_path(param):
            return True
        fields = [error.get("message")]
    else:
        fields = [error, payload.get("message"), payload.get("detail")]
    return any(
        isinstance(field, str) and _text_rejects_image_input(field) for field in fields
    )


def is_image_input_rejection(exc: BaseException) -> bool:
    """Whether the provider refused this request because of its image input.

    True only for a 400, 413, 415 or 422 with image-rejection evidence.
    The body is classification evidence only and is never
    shown. A gateway projection, whose body is gone, carries the verdict it
    reached from the original error as ``image_input_rejected``.

    Args:
        exc: The provider failure (any exception on its unsuppressed chain
            may carry the status, the response or the verdict).

    Returns:
        True for an image refusal; False otherwise, including when the
        status or the body is unknown. It never raises: it runs inside the
        failure paths (the gateway's error leg, the agent's run guard).
    """
    try:
        return _is_image_input_rejection(exc)
    except Exception:  # noqa: BLE001 -- classification is optional copy
        return False


def _is_image_input_rejection(exc: BaseException) -> bool:
    seen: set[int] = set()
    status: int | None = None
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "image_input_rejected", False) is True:
            return True
        response: Any = getattr(current, "response", None)
        raw_status = getattr(current, "status_code", None)
        if type(raw_status) is not int:  # noqa: E721 -- integer statuses exclude bool/coercions
            raw_status = getattr(response, "status_code", None)
        if status is None and type(raw_status) is int:  # noqa: E721 -- integer statuses exclude bool/coercions
            status = raw_status
        if status in IMAGE_REFUSAL_STATUSES:
            reason = getattr(current, "provider_reason", None)
            if isinstance(reason, str) and _text_rejects_image_input(reason):
                return True
            if response is not None and _body_mentions_image(
                bounded_response_body(response)
            ):
                return True
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return False
