"""D5's failure categories for setup's test message (TASK-34100.28 AC#7).

A setup probe is an ordinary Console turn, so a provider failure is reported
the way Console reports it. This module only names which of the spec's D5
categories a failure belongs to; the verdict lines, test-line copy and fix
buttons are TASK-34100.29's.

It builds on what TASK-34100.5 left: ``provider_error_category`` (auth, rate
limit, 404, bad request, context overflow, unreadable reply) and the
first-token ``StreamStallError``. It adds the four the spec asks for: the 429
``insufficient_quota`` split, a local model that is not downloaded, a 400
naming a parameter only the probe set, and a reply that was not saved.

API (consumed by ``console_setup_probe.py``, ``console_setup_probe_scope.py``
and TASK-34100.29):

* :class:`SetupProbeCategory` -- the outcome names.
* :func:`categorize_failure` -- a provider exception to its category.
* :func:`is_probe_parameter_rejection` -- whether a 400 names a parameter
  only the probe set; such a failure leaves shared readiness unchanged.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from enum import StrEnum
from typing import Any


class SetupProbeCategory(StrEnum):
    """How one setup probe ended (spec D5's table, plus the good ends)."""

    REPLIED = "replied"
    #: The model answered but used the whole test allowance thinking: no
    #: visible text by the length limit (D5: "empty visible text at the
    #: length limit counts as replied"; code review, IMPORTANT 1).
    REPLIED_THINKING_ONLY = "replied_thinking_only"
    STOPPED = "stopped"
    KEY_REJECTED = "key_rejected"
    NO_CREDIT = "no_credit"
    RATE_LIMITED = "rate_limited"
    MODEL_NOT_FOUND = "model_not_found"
    LOCAL_SERVER_NOT_ANSWERING = "local_server_not_answering"
    LOCAL_MODEL_NOT_DOWNLOADED = "local_model_not_downloaded"
    FIRST_TOKEN_TOO_SLOW = "first_token_too_slow"
    PROBE_PARAMETER_REJECTED = "probe_parameter_rejected"
    REPLY_NOT_SAVED = "reply_not_saved"
    OTHER = "other"


#: Error ``type``/``code`` values and message words that mean "no credit or
#: spending limit" rather than "slow down": OpenAI's ``insufficient_quota``
#: 429, Anthropic's low credit balance 400, OpenRouter's 402.
_QUOTA_CODES = frozenset(
    {"insufficient_quota", "billing_hard_limit_reached", "billing_not_active"}
)
_QUOTA_WORDS = re.compile(
    r"insufficient_quota|credit balance is too low|insufficient credits",
    re.IGNORECASE,
)
#: OpenAI's ``insufficient_quota`` message. The gateway keeps only the
#: provider's message (``console_copy``), not its code, so the words decide --
#: unless they come with a wait: Google says the same words for a per-minute
#: limit, with "Please retry in 59s".
_EXCEEDED_QUOTA = re.compile(r"exceeded your current quota", re.IGNORECASE)
_RETRY_HINT = re.compile(r"retry in|try again in|retry after", re.IGNORECASE)
#: What a local engine says when it is up but lacks the model: Ollama's
#: ``model "x" not found, try pulling it first`` (older and newer forms).
#: Only these phrases (review round r1, F3): a bare "not found" is in every
#: local 404's copy -- Console's own "model or endpoint not found" and the
#: generic "Not found." -- including a llama.cpp server reached on the wrong
#: path and a vLLM served-model-name mismatch, which are not "run ollama pull".
_NOT_DOWNLOADED_WORDS = re.compile(
    r"try pulling|pull it first|not downloaded|no such model|"
    r"model [\"'][^\"']+[\"'] not found",
    re.IGNORECASE,
)
#: llama.cpp's 404 for a path it does not serve (a base URL that doubles or
#: drops ``/v1``): the server answered, but not about any model.
_PATH_NOT_FOUND = re.compile(r"\bfile not found\b", re.IGNORECASE)


def _chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield ``exc`` and every exception it was raised from."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _status(exc: BaseException) -> int | None:
    for item in _chain(exc):
        status = getattr(item, "status_code", None)
        if type(status) is not int:
            status = getattr(getattr(item, "response", None), "status_code", None)
        if type(status) is int:
            return status
    return None


def _error_body(exc: BaseException) -> tuple[dict[str, Any], str]:
    """The provider's JSON ``error`` object and its message, when readable."""
    from .provider_error_reason import bounded_response_body

    for item in _chain(exc):
        response = getattr(item, "response", None)
        if response is None:
            continue
        text = bounded_response_body(response)
        try:
            payload = json.loads(text) if text else None
        except ValueError:
            payload = None
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            payload = payload[0]
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, dict):
            message = error.get("message")
            return error, message if isinstance(message, str) else ""
        if isinstance(error, str):
            return {}, error
        if text:
            return {}, text
    return {}, ""


def _words(exc: BaseException) -> str:
    """Every message on the chain plus the body's, for keyword checks."""
    _error, message = _error_body(exc)
    parts = [message]
    for item in _chain(exc):
        parts.append(str(item))
        # The gateway re-raises a sanitized error that keeps the provider's
        # own message only in its copy (TASK-34100.5 AC#4).
        for name in ("provider_reason", "console_copy"):
            text = getattr(item, name, None)
            if isinstance(text, str):
                parts.append(text)
    return " ".join(part for part in parts if part)


_CONNECTION_WORDS = re.compile(
    r"connection refused|all connection attempts failed|"
    r"failed to establish a new connection|could not connect",
    re.IGNORECASE,
)


def _is_connection_failure(exc: BaseException) -> bool:
    """Nothing answered: refused or unreachable (httpx, requests or the OS)."""
    for item in _chain(exc):
        if isinstance(item, ConnectionError):
            return True
        name = type(item).__name__.lower().replace("_", "")
        if "connect" in name and "timeout" not in name:
            return True
    return bool(_CONNECTION_WORDS.search(_words(exc)))


#: How providers name a request field in a 400's message: after "argument",
#: "parameter" or "field" (OpenAI's "Unrecognized request argument supplied:
#: reasoning_effort", "Unsupported parameter: 'x'"), in straight quotes or
#: backticks, or as the leading field path of a message (Anthropic's
#: "thinking.type: Input tag ..."). Request fields are lower-case paths.
_FIELD = r"[a-z_][a-z0-9_]*(?:\.[a-z0-9_\[\]]+)*"
_NAMED_PARAMETER = re.compile(
    rf"\b(?:argument|parameter|field)s?(?:\s+supplied)?\s*:?\s*['\"`]?({_FIELD})"
    rf"|['\"`]({_FIELD})['\"`]"
    rf"|(?:^|[“\"]|says:\s)({_FIELD}):\s"
)


def _named_parameters(text: str) -> set[str]:
    """The request fields ``text`` names in the providers' naming shapes."""
    return {
        name
        for match in _NAMED_PARAMETER.finditer(text)
        for name in match.groups()
        if name
    }


def is_thinking_capture_failure(exc: BaseException) -> bool:
    """Whether Console could not close a thinking block the reply opened.

    An inline ``<think>`` block still open when the stream ended (the length
    limit reached while thinking) is raised as ``ProviderThinkingCaptureError``
    (code review, IMPORTANT 1). Matched by name: the gateway is not imported.
    """
    return any(
        type(item).__name__ == "ProviderThinkingCaptureError" for item in _chain(exc)
    )


def is_probe_parameter_rejection(
    exc: BaseException, probe_parameters: Iterable[str]
) -> bool:
    """Whether a provider 400 names a parameter only the probe set.

    Args:
        exc: The provider failure.
        probe_parameters: Wire names of the fields the probe set differently
            from the session (``ProbeReplyPlan.changed_parameters``).

    Returns:
        True for an HTTP 400 whose ``error.param`` or message names one of
        ``probe_parameters``; False for anything else. A message names a
        parameter only in the providers' own naming shapes
        (:func:`_named_parameters`); a generic word such as "reasoning" in
        a sentence does not (code review, Minor 3). The param is read
        from the raw body or, once the gateway has made the error
        content-free, from the ``provider_param`` it keeps (review round
        r2, V2-1: OpenAI's "Unsupported value: 'low' is not supported with
        the 'gpt-5.2-pro' model." names it nowhere else).
    """
    names = {str(name).lower() for name in probe_parameters if name}
    if not names or _status(exc) != 400:
        return False
    error, _message = _error_body(exc)
    params = [error.get("param")]
    params.extend(getattr(item, "provider_param", None) for item in _chain(exc))
    if any(
        isinstance(param, str) and param.split(".")[0].lower() in names
        for param in params
    ):
        return True
    return any(
        candidate.split(".")[0] in names
        for candidate in _named_parameters(_words(exc))
    )


def categorize_failure(
    exc: BaseException,
    *,
    provider: str | None,
    probe_parameters: Iterable[str] = (),
) -> SetupProbeCategory:
    """Map one probe failure to D5's category.

    Args:
        exc: The provider failure the probe saw.
        provider: The provider key, to tell a local engine from a hosted one.
        probe_parameters: Wire names only the probe set.

    Returns:
        The category; :attr:`SetupProbeCategory.OTHER` when none fits.
    """
    from tldw_chatbook.Provider_Contract import (
        ChatAuthenticationError,
        ChatRateLimitError,
    )

    from .provider_error_reason import provider_error_category
    from .provider_readiness import is_self_hosted_provider

    if any(
        type(item).__name__ == "StreamStallError" and getattr(item, "first_token", False)
        for item in _chain(exc)
    ):
        return SetupProbeCategory.FIRST_TOKEN_TOO_SLOW
    if is_probe_parameter_rejection(exc, probe_parameters):
        return SetupProbeCategory.PROBE_PARAMETER_REJECTED
    status = _status(exc)
    error, _message = _error_body(exc)
    codes = {str(error.get(key) or "").lower() for key in ("type", "code")}
    words = _words(exc)
    quota = (
        bool(codes & _QUOTA_CODES)
        or bool(_QUOTA_WORDS.search(words))
        or bool(_EXCEEDED_QUOTA.search(words) and not _RETRY_HINT.search(words))
    )
    local = is_self_hosted_provider(provider)
    if status == 402 or (quota and status in {400, 403, 429}):
        return SetupProbeCategory.NO_CREDIT
    if status in {401, 403} or isinstance(exc, ChatAuthenticationError):
        return SetupProbeCategory.KEY_REJECTED
    if status == 429 or isinstance(exc, ChatRateLimitError):
        return SetupProbeCategory.RATE_LIMITED
    if local and status is None and _is_connection_failure(exc):
        return SetupProbeCategory.LOCAL_SERVER_NOT_ANSWERING
    if local and status in {400, 404, 500} and _NOT_DOWNLOADED_WORDS.search(words):
        return SetupProbeCategory.LOCAL_MODEL_NOT_DOWNLOADED
    if local and status == 404 and _PATH_NOT_FOUND.search(words):
        return SetupProbeCategory.OTHER
    if provider_error_category(exc) == "model or endpoint not found":
        return SetupProbeCategory.MODEL_NOT_FOUND
    return SetupProbeCategory.OTHER
