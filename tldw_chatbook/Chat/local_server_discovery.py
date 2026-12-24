"""Local LLM server discovery over localhost OpenAI-compatible endpoints.

Pure + async helpers used by the Console first-run setup card (task-188) and
the Console settings modal's "Discover models" affordance. Candidate probing
follows the ``console_provider_gateway`` precedent: short-timeout
``httpx.AsyncClient`` GETs against ``/v1/models`` (with an ``/api/tags``
fallback for Ollama-family candidates, which historically did not serve the
OpenAI-compatible route).

Automatic discovery (``discover_local_servers``) NEVER probes non-localhost
hosts: candidates are filtered strictly to ``127.0.0.1``/``localhost`` before
any request is made, so config typos or remote endpoints cannot trigger
background traffic. ``probe_models_endpoint`` is the explicit, user-initiated
single-URL probe used by the settings modal and carries no host filter.
"""

from __future__ import annotations

import asyncio
import errno
import json
import ssl
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from tldw_chatbook.Chat.console_provider_endpoints import (
    DEFAULT_LLAMACPP_BASE_URL,
    safe_endpoint_display,
)
from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
    normalize_provider_key_for_contract,
    resolve_provider_endpoint,
)
from tldw_chatbook.LLM_Calls import recovery_review as _provider_recovery
from tldw_chatbook.Utils.tls_trust import build_httpx_async_client

DISCOVERY_PROBE_TIMEOUT_SECONDS = 2.5
# TASK-32925: shared by local probes, the Settings endpoint probe and model
# discovery, which all read full provider catalogs. OpenRouter's measured
# 748,851 bytes (2026-09-23) sat at 71% of the old 1 MiB bound, past which the
# whole list failed closed. Sized for DISCOVERED_MODEL_MAX_COUNT live-sized
# (~1.8 KB) records; still a small per-read memory bound.
MODEL_PROBE_RESPONSE_MAX_BYTES = 8 * 1024 * 1024
DEFAULT_LLAMACPP_DISCOVERY_URL = "http://127.0.0.1:8080"
DEFAULT_OLLAMA_DISCOVERY_URL = "http://127.0.0.1:11434"
#: TASK-34100.6 (review provider-13): other engines' default loopback ports,
#: as (row, URL, engine). LM Studio and Jan serve the OpenAI API, and a
#: KoboldCpp that answers ``/v1/models`` does too, so each sets up the Custom
#: OpenAI-compatible row, named by its engine (the KoboldCpp row saves the
#: native route, which a ``/v1/models`` answer does not prove).
ENGINE_DISCOVERY_DEFAULTS: tuple[tuple[str, str, str], ...] = (
    ("custom", "http://127.0.0.1:1234", "LM Studio"),
    ("custom", "http://127.0.0.1:1337", "Jan"),
    ("custom", "http://127.0.0.1:5001", "KoboldCpp"),
)
#: api_settings sections whose configured endpoints are eligible candidates.
LOCAL_DISCOVERY_PROVIDER_KEYS = (
    "llama_cpp",
    "local_llamacpp",
    "ollama",
    "local_ollama",
    "vllm",
    "local_vllm",
    "koboldcpp",
    "oobabooga",
    "tabbyapi",
    "aphrodite",
    "custom",
    "custom_2",
)
#: The Ollama family's provider keys (one set; review r2).
OLLAMA_PROVIDER_KEYS = frozenset({"ollama", "local_ollama"})
_LOCALHOST_HOSTNAMES = frozenset({"127.0.0.1", "localhost"})
_ENDPOINT_CONFIG_KEYS = (
    "api_url",
    "api_base_url",
    "api_base",
    "base_url",
    "api_endpoint",
    "endpoint",
)


def normalize_probe_provider_key(provider: object) -> str:
    """Return the established provider config-key spelling for probe routing."""
    raw = str(provider or "").strip()
    direct = normalize_provider_key_for_contract(raw)
    if direct:
        return direct
    normalized = raw.lower().replace(" ", "_").replace("-", "_")
    return normalize_provider_key_for_contract(normalized)


def _error_chain(error: BaseException):
    """Yield an exception, its causes/contexts and exception-group members."""
    pending: list[BaseException] = [error]
    seen: set[int] = set()
    while pending:
        current: BaseException | None = pending.pop()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            yield current
            if isinstance(current, BaseExceptionGroup):
                pending.extend(current.exceptions)
            current = current.__cause__ or current.__context__


def connect_error_is_refused(error: BaseException) -> bool:
    """Return whether an exception chain contains ECONNREFUSED.

    A host name with several addresses (``localhost`` is ::1 and 127.0.0.1)
    fails as an exception group of per-address errors; those count too.
    """
    return any(
        isinstance(current, OSError) and current.errno == errno.ECONNREFUSED
        for current in _error_chain(error)
    )


def connect_error_is_untrusted_certificate(error: BaseException) -> bool:
    """Return whether a connection failed certificate verification.

    TASK-34100.6 (review coverage-19): a TLS-inspecting proxy or a
    self-signed server fails as ``ConnectError <- SSLCertVerificationError``
    (captured live against a self-signed llama-server). The server answered;
    its certificate is what is not trusted.
    """
    return any(
        isinstance(current, ssl.SSLCertVerificationError)
        for current in _error_chain(error)
    )


def connect_error_is_plain_http(error: BaseException) -> bool:
    """Return whether an https request reached a server that answered in plain HTTP.

    TASK-34100.6 (review provider-15): a plain-HTTP server that answers the
    TLS hello at once fails as ``SSLError(WRONG_VERSION_NUMBER)``. A timeout
    is never evidence on its own: anyio awaits every TLS read inside an
    ``except SSLWantReadError`` block, so EVERY https timeout (a stalled
    handshake, a slow cloud API) carries ``SSLWantReadError`` in its chain
    (review round 1, F2). ``classify_transport_failure`` confirms the
    llama-server case (it waits for a request line) with a plain-HTTP GET.
    """
    return any(
        isinstance(current, ssl.SSLError)
        and getattr(current, "reason", None) == "WRONG_VERSION_NUMBER"
        for current in _error_chain(error)
    )


#: Seconds the plain-HTTP confirmation of a stalled loopback handshake waits.
PLAIN_HTTP_CONFIRM_TIMEOUT_SECONDS = 1.0


def _plain_http_confirm_client() -> httpx.AsyncClient:
    """The client the plain-HTTP confirmation uses (a test seam).

    Loopback only and never proxied: the request goes to the host:port the
    user typed, with no credential.
    """
    return httpx.AsyncClient(
        timeout=PLAIN_HTTP_CONFIRM_TIMEOUT_SECONDS, trust_env=False, follow_redirects=False
    )


def https_on_loopback(url: str) -> bool:
    """Whether ``url`` is https on 127.0.0.1/localhost (plain HTTP can be confirmed)."""
    parsed = urlparse(url)
    return parsed.scheme == "https" and (parsed.hostname or "").lower() in _LOCALHOST_HOSTNAMES


async def loopback_answers_plain_http(url: str) -> bool:
    """Whether the loopback server behind an https ``url`` answers plain HTTP.

    Args:
        url: The https URL whose handshake stalled.

    Returns:
        True only when ``url`` is https on 127.0.0.1/localhost and a plain
        GET to the same host:port gets any HTTP response.
    """
    if not https_on_loopback(url):
        return False
    parsed = urlparse(url)
    try:
        async with _plain_http_confirm_client() as client:
            await client.get(f"http://{parsed.netloc}/")
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - no HTTP answer means no evidence.
        return False
    return True


async def classify_transport_failure(error: BaseException, url: str = "") -> str:
    """``transport_failure_category``, with a stalled loopback handshake confirmed.

    llama-server reads a request line before it answers, so https against it
    stalls the TLS handshake (``ConnectTimeout``). Only then, and only on
    loopback, one plain GET decides between 'speaks plain HTTP' and a real
    timeout; a read timeout after the handshake stays a timeout.

    Args:
        error: The transport exception a request raised.
        url: The URL requested; read from ``error.request`` when omitted.

    Returns:
        One of ``transport_failure_category``'s categories.
    """
    category = transport_failure_category(error)
    if category != "timeout" or not isinstance(error, httpx.ConnectTimeout):
        return category
    if not url:
        try:
            url = str(error.request.url)
        except RuntimeError:
            return category
    return "tls_plain_http" if await loopback_answers_plain_http(url) else category


def transport_failure_category(error: BaseException) -> str:
    """Name a failed request's cause, shared by every check and discovery.

    TASK-34100.6 (review coverage-19, provider-15): the Settings check, model
    discovery, the wizard and the Console all read this (through
    ``classify_transport_failure``), so a certificate problem is never
    reported as an outage and a timeout is never reported as plain HTTP.

    Args:
        error: The transport exception a request raised.

    Returns:
        ``"tls_untrusted"``, ``"tls_plain_http"``, ``"connection_refused"``,
        ``"timeout"`` or ``"connection_error"``.
    """
    if connect_error_is_untrusted_certificate(error):
        return "tls_untrusted"
    if connect_error_is_plain_http(error):
        return "tls_plain_http"
    if isinstance(error, httpx.TimeoutException):
        return "timeout"
    if connect_error_is_refused(error):
        return "connection_refused"
    return "connection_error"


class UnsupportedModelResponseEncoding(ValueError):
    """The peer ignored identity encoding for a bounded models response."""


async def read_bounded_model_response(
    response: httpx.Response, max_bytes: int = MODEL_PROBE_RESPONSE_MAX_BYTES
) -> bytes | None:
    """Read raw streamed bytes without allowing transparent decompression.

    Args:
        response: A streamed response whose body has not been decoded.
        max_bytes: Largest body accepted; a multi-page caller passes what is
            left of its whole-operation budget.

    Returns:
        The raw body, or None when it exceeds ``max_bytes``.

    Raises:
        UnsupportedModelResponseEncoding: The peer ignored identity encoding.
    """
    content_encoding = response.headers.get("content-encoding", "identity")
    if content_encoding.strip().casefold() not in {"", "identity"}:
        raise UnsupportedModelResponseEncoding
    content_length = response.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_bytes:
                return None
        except ValueError:
            pass

    body = bytearray()
    if response.is_stream_consumed:
        buffered = response.content
        return buffered if len(buffered) <= max_bytes else None
    async for chunk in response.aiter_raw():
        if len(body) + len(chunk) > max_bytes:
            return None
        body.extend(chunk)
    return bytes(body)


@dataclass(frozen=True)
class LocalServerCandidate:
    """One localhost endpoint eligible for a discovery probe.

    ``engine`` names the server for a well-known port whose row is generic
    (``"LM Studio"`` on :1234 sets up the Custom row); empty otherwise.
    """

    provider_key: str
    base_url: str
    engine: str = ""


@dataclass(frozen=True)
class DiscoveredLocalServer:
    """A local server that answered a models probe."""

    provider_key: str
    base_url: str
    model_ids: tuple[str, ...] = ()
    engine: str = ""


@dataclass(frozen=True)
class LocalModelProbeResult:
    """Outcome of probing one endpoint for its model list.

    ``ok`` is ``True`` only when the endpoint answered a models route with a
    2xx response; ``model_ids`` may still be empty when the payload listed no
    models. ``detail`` carries short, honest user-facing failure copy.
    """

    ok: bool
    base_url: str
    model_ids: tuple[str, ...] = ()
    detail: str = ""


def endpoint_display(base_url: str) -> str:
    """Return a safe, credential-free display form of an endpoint.

    Args:
        base_url: Raw endpoint value from config or user input.

    Returns:
        A display label suitable for status copy. Malformed values return a
        bounded sentinel and are never echoed verbatim.
    """
    return safe_endpoint_display(base_url)


def normalize_probe_base_url(base_url: object) -> str | None:
    """Normalize a candidate endpoint to an http(s) origin-plus-path root.

    Args:
        base_url: Raw endpoint value (may lack a scheme, carry a trailing
            slash, or point directly at an API path such as ``/v1``).

    Returns:
        The normalized URL string, or ``None`` when the value is not a usable
        http(s) endpoint.
    """
    resolution = resolve_provider_endpoint("llama_cpp", base_url)
    persisted = resolution.persisted_endpoint
    if persisted is None:
        return None
    if resolution.form == "origin" and persisted.endswith("/models"):
        legacy_resolution = resolve_provider_endpoint(
            "llama_cpp",
            persisted.removesuffix("/models"),
        )
        return legacy_resolution.persisted_endpoint
    return persisted


def is_localhost_url(base_url: str) -> bool:
    """Return whether a URL strictly targets ``127.0.0.1`` or ``localhost``.

    Args:
        base_url: Normalized endpoint URL.

    Returns:
        ``True`` only for the two loopback spellings automatic discovery is
        allowed to probe; any other host (including other loopback aliases)
        is rejected.
    """
    try:
        hostname = urlparse(base_url).hostname
    except ValueError:
        return False
    return (hostname or "").lower() in _LOCALHOST_HOSTNAMES


def build_local_server_candidates(
    app_config: Mapping[str, object],
) -> tuple[LocalServerCandidate, ...]:
    """Build the ordered, localhost-only candidate list for discovery.

    Candidates are the llama.cpp and Ollama well-known localhost defaults plus
    any endpoint values configured under local-provider ``api_settings``
    sections. Non-localhost endpoints are dropped, and duplicates (same
    normalized URL) keep only the first occurrence.

    Args:
        app_config: Application configuration mapping.

    Returns:
        Deduplicated localhost candidates in probe order (defaults first).
    """
    ordered: list[LocalServerCandidate] = []
    seen_urls: set[str] = set()

    def _add(provider_key: str, raw_url: object, engine: str = "") -> None:
        normalized = normalize_probe_base_url(raw_url)
        if not normalized or not is_localhost_url(normalized):
            return
        parts = urlparse(normalized)
        alternate_host = "localhost" if parts.hostname == "127.0.0.1" else "127.0.0.1"
        alternate_netloc = alternate_host + (
            f":{parts.port}" if parts.port is not None else ""
        )
        alternate = parts._replace(netloc=alternate_netloc).geturl()
        for base_url in (normalized, alternate):
            if base_url in seen_urls:
                continue
            seen_urls.add(base_url)
            ordered.append(
                LocalServerCandidate(
                    provider_key=provider_key, base_url=base_url, engine=engine
                )
            )

    # Two well-known llama.cpp candidates when nothing is configured: the
    # stock `llama-server` default port (8080), then the port Chatbook's docs
    # and defaults teach (9099). Configured endpoints are appended below and
    # deduped, so a user running either convention is found on first run.
    _add("llama_cpp", DEFAULT_LLAMACPP_DISCOVERY_URL)
    _add("llama_cpp", DEFAULT_LLAMACPP_BASE_URL)
    _add("ollama", DEFAULT_OLLAMA_DISCOVERY_URL)
    for provider_key, url, engine in ENGINE_DISCOVERY_DEFAULTS:
        _add(provider_key, url, engine)

    api_settings = (
        app_config.get("api_settings", {}) if isinstance(app_config, Mapping) else {}
    )
    if not isinstance(api_settings, Mapping):
        return tuple(ordered)
    for provider_key in LOCAL_DISCOVERY_PROVIDER_KEYS:
        section = api_settings.get(provider_key)
        if not isinstance(section, Mapping):
            continue
        for endpoint_key in _ENDPOINT_CONFIG_KEYS:
            _add(provider_key, section.get(endpoint_key))
    return tuple(ordered)


# PR #608 review: bound and sanitize server-supplied model ids at this single
# boundary so downstream Select labels/config writes never carry control
# characters or unbounded text.
MODEL_ID_MAX_CHARS = 120
MODEL_IDS_MAX_COUNT = 100


def _sanitize_model_id(raw: str) -> str:
    """Return a display/config-safe model id.

    Args:
        raw: Server-supplied model id string.

    Returns:
        Whitespace-collapsed id with control characters removed, capped at
        ``MODEL_ID_MAX_CHARS``; empty when nothing printable remains.
    """
    cleaned = "".join(ch for ch in raw if ch.isprintable())
    cleaned = " ".join(cleaned.split())
    return cleaned[:MODEL_ID_MAX_CHARS]


#: Declared model tasks that cannot serve `/v1/chat/completions`. Matched only
#: against an EXPLICIT task/type field: llama.cpp and most OpenAI-compatible
#: servers declare no task at all, so absence must always mean "assume chat"
#: or discovery would stop finding real chat servers.
NON_CHAT_MODEL_TASKS = frozenset(
    {
        "asr",
        "classification",
        "embed",
        "embedding",
        "embeddings",
        "image",
        "moderation",
        "rerank",
        "reranking",
        "speech",
        "stt",
        "transcription",
        "tts",
    }
)


def _entry_declares_non_chat_task(entry: object) -> bool:
    """Return whether a models-listing entry explicitly declares a non-chat task.

    Args:
        entry: One element of a models listing, of any shape.

    Returns:
        ``True`` only when the entry carries a recognizable task/type field
        naming a non-chat workload (``"task": "tts"`` and friends). Entries
        with no such field are never rejected.
    """
    if not isinstance(entry, Mapping):
        return False
    for key in ("task", "task_type", "model_type"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip().lower() in NON_CHAT_MODEL_TASKS:
            return True
    return False


def _payload_lists_only_non_chat_models(payload: object) -> bool:
    """Return whether a models listing contained entries, all of them non-chat.

    Args:
        payload: Decoded JSON payload of any shape.

    Returns:
        ``True`` when the payload is a recognizable models listing whose every
        entry explicitly declares a non-chat task; used to pick honest failure
        copy rather than the generic "unrecognized payload" message.
    """
    entries: object = payload
    if isinstance(payload, Mapping):
        data = payload.get("data")
        entries = data if isinstance(data, list) else payload.get("models")
    if not isinstance(entries, list) or not entries:
        return False
    return all(_entry_declares_non_chat_task(entry) for entry in entries)


def _model_ids_from_payload(payload: object) -> tuple[str, ...] | None:
    """Extract chat-capable model id strings from a models-endpoint payload.

    Accepts the OpenAI ``{"data": [{"id": ...}]}`` shape, the Ollama
    ``{"models": [{"name": ...}]}`` shape, and bare lists of entries. Entries
    that explicitly declare a non-chat task (TTS/STT/embedding/rerank/...) are
    dropped: a text-to-speech engine listening on the well-known llama.cpp port
    answers ``/v1/models`` with a perfectly valid 2xx listing but 404s every
    chat completion, and used to be offered as a detected chat server.

    Args:
        payload: Decoded JSON payload of any shape.

    Returns:
        Ordered unique sanitized chat-capable model ids (empty only for an
        actually empty listing) when the payload carries a recognizable models
        container, or ``None`` when it does not look like a models endpoint at
        all — a JSON page from some unrelated local service must not count as a
        detected LLM server (PR #608 review) — or when every listed model is
        explicitly non-chat.
    """
    entries: object = payload
    if isinstance(payload, Mapping):
        data = payload.get("data")
        entries = data if isinstance(data, list) else payload.get("models")
    if not isinstance(entries, list):
        return None
    if not entries:
        return ()

    model_ids: list[str] = []
    for entry in entries:
        if _entry_declares_non_chat_task(entry):
            continue
        sanitized = ""
        if isinstance(entry, Mapping):
            for field in ("id", "name", "model"):
                model_id = entry.get(field)
                if isinstance(model_id, str):
                    sanitized = _sanitize_model_id(model_id)
                    if sanitized:
                        break
        elif isinstance(entry, str):
            sanitized = _sanitize_model_id(entry)
        if not sanitized:
            continue
        if sanitized not in model_ids:
            model_ids.append(sanitized)
        if len(model_ids) >= MODEL_IDS_MAX_COUNT:
            break
    if not model_ids:
        # A non-empty listing is only evidence of a model API when at least one
        # chat-capable entry has a usable sanitized identifier.
        return None
    return tuple(model_ids)


def model_ids_from_payload(payload: object) -> tuple[str, ...] | None:
    """Return bounded chat-capable model IDs from a recognized listing."""
    return _model_ids_from_payload(payload)


async def _get_models_payload(
    http_client: httpx.AsyncClient,
    url: str,
    timeout: float,
    display: str,
) -> tuple[tuple[str, ...] | None, str]:
    """GET one models route and parse its payload.

    Args:
        http_client: Shared async HTTP client.
        url: Full route URL to fetch.
        timeout: Per-request timeout in seconds.
        display: Safe base-endpoint label used in failure copy.

    Returns:
        ``(model_ids, "")`` on a 2xx response whose payload is a recognizable
        models listing (ids possibly empty), or ``(None, detail)`` with short
        failure copy otherwise. Non-JSON or unrecognizable payloads are
        failures — a random local web server answering 200 on a default port
        must not register as a detected LLM server (PR #608 review).
    """
    try:
        async with http_client.stream(
            "GET",
            url,
            headers={"Accept-Encoding": "identity"},
            timeout=timeout,
            follow_redirects=False,
        ) as response:
            if response.status_code < 200 or response.status_code >= 300:
                return (
                    None,
                    f"No models endpoint at {display} (HTTP {response.status_code}).",
                )
            body = await read_bounded_model_response(response)
    except UnsupportedModelResponseEncoding:
        return None, "Compressed models responses are not supported."
    except httpx.TimeoutException:
        return None, f"Timed out contacting {display}."
    except httpx.HTTPError:
        return None, f"No models endpoint at {display}."
    except Exception:  # noqa: BLE001 - discovery must degrade for injected clients.
        return None, f"No models endpoint at {display}."
    if body is None:
        return None, "Models response is too large."
    try:
        payload = json.loads(body)
    except (RecursionError, UnicodeDecodeError, ValueError):
        return None, f"No models endpoint at {display} (not a JSON API)."
    model_ids = _model_ids_from_payload(payload)
    if model_ids is None:
        if _payload_lists_only_non_chat_models(payload):
            # Honest, specific copy: this IS a working model API, it just cannot
            # serve chat. Saying "unrecognized payload" would send the user
            # hunting for the wrong problem.
            return None, f"{display} serves no chat models (non-chat engine)."
        return None, f"No models endpoint at {display} (unrecognized API payload)."
    return model_ids, ""


@_provider_recovery.unqualified
async def probe_models_endpoint(
    base_url: str,
    *,
    provider_key: str = "",
    http_client: httpx.AsyncClient | None = None,
    timeout: float = DISCOVERY_PROBE_TIMEOUT_SECONDS,
) -> LocalModelProbeResult:
    """Probe one endpoint for its model list.

    Tries ``<base_url>/v1/models`` first; Ollama-family providers fall back to
    ``<base_url>/api/tags`` when the OpenAI-compatible route fails.

    Args:
        base_url: Endpoint root to probe (scheme optional; API paths such as
            ``/v1`` are stripped).
        provider_key: Provider config key of the candidate origin; enables the
            Ollama ``/api/tags`` fallback for ``ollama``/``local_ollama``.
        http_client: Optional shared client; when omitted a short-lived one is
            created and closed.
        timeout: Per-request timeout in seconds.

    Returns:
        Probe result with ``ok``/``model_ids`` on success or honest short
        failure copy in ``detail``.
    """
    normalized = normalize_probe_base_url(base_url)
    contract_provider = normalize_probe_provider_key(provider_key or "llama_cpp")
    if normalized is None:
        display = endpoint_display(base_url)
        return LocalModelProbeResult(
            ok=False,
            base_url="",
            detail=f"No models endpoint at {display}."
            if display
            else "Enter a base URL first.",
        )
    resolution = resolve_provider_endpoint(contract_provider, normalized)
    if resolution.models_url is None:
        return LocalModelProbeResult(
            ok=False,
            base_url=normalized,
            detail=f"No models endpoint at {endpoint_display(normalized)}.",
        )
    display = endpoint_display(normalized)
    owns_client = http_client is None
    client = http_client or build_httpx_async_client(timeout=timeout)
    try:
        model_ids, detail = await _get_models_payload(
            client,
            resolution.models_url,
            timeout,
            display,
        )
        if model_ids is None and contract_provider in OLLAMA_PROVIDER_KEYS:
            models_suffix = "/v1/models"
            root = resolution.models_url.removesuffix(models_suffix)
            fallback_ids, _fallback_detail = await _get_models_payload(
                client,
                f"{root}/api/tags",
                timeout,
                display,
            )
            if fallback_ids is not None:
                model_ids, detail = fallback_ids, ""
    finally:
        if owns_client:
            await client.aclose()
    if model_ids is None:
        return LocalModelProbeResult(ok=False, base_url=normalized, detail=detail)
    return LocalModelProbeResult(ok=True, base_url=normalized, model_ids=model_ids)


@_provider_recovery.unqualified
async def discover_local_servers(
    app_config: Mapping[str, object],
    *,
    http_client: httpx.AsyncClient | None = None,
    timeout: float = DISCOVERY_PROBE_TIMEOUT_SECONDS,
) -> tuple[DiscoveredLocalServer, ...]:
    """Probe localhost candidates and return every responding server.

    Args:
        app_config: Application configuration mapping (source of configured
            local-provider endpoints).
        http_client: Optional shared client; when omitted a short-lived one is
            created and closed.
        timeout: Per-request timeout in seconds.

    Returns:
        Responding servers in candidate order (well-known defaults first);
        empty when nothing answered. Never raises for network failures.
    """
    candidates = build_local_server_candidates(app_config)
    if not candidates:
        return ()
    owns_client = http_client is None
    client = http_client or build_httpx_async_client(timeout=timeout)
    try:
        results = await asyncio.gather(
            *(
                probe_models_endpoint(
                    candidate.base_url,
                    provider_key=candidate.provider_key,
                    http_client=client,
                    timeout=timeout,
                )
                for candidate in candidates
            ),
            return_exceptions=True,
        )
    finally:
        if owns_client:
            await client.aclose()
    discovered: list[DiscoveredLocalServer] = []
    for candidate, result in zip(candidates, results):
        if not isinstance(result, LocalModelProbeResult) or not result.ok:
            continue
        discovered.append(
            DiscoveredLocalServer(
                provider_key=candidate.provider_key,
                base_url=candidate.base_url,
                model_ids=result.model_ids,
                engine=candidate.engine,
            )
        )
    return one_server_per_port(discovered)


def one_server_per_port(servers: Sequence[DiscoveredLocalServer]) -> tuple:
    """Merge the loopback spellings of one server into one result.

    TASK-34100.6 (review provider-22): ``127.0.0.1`` and ``localhost`` are
    both probed -- a server bound to only one of them answers on only one --
    but one server is one row. The first that answered, in probe order, is
    kept.

    Args:
        servers: Responding servers in probe order.

    Returns:
        One server per (loopback host, port).
    """
    kept: list = []
    seen: set[tuple[str, int | None]] = set()
    for server in servers:
        try:
            parts = urlparse(str(getattr(server, "base_url", "")))
            host = (parts.hostname or "").lower()
            port = parts.port
        except ValueError:
            continue
        # Review r1: "0.0.0.0" (a server's bind address, saved as its URL)
        # merges too; it is never probed (``_LOCALHOST_HOSTNAMES``).
        if host in _LOCALHOST_HOSTNAMES or host in {"::1", "0.0.0.0"}:
            host = "127.0.0.1"
        if (host, port) in seen:
            continue
        seen.add((host, port))
        kept.append(server)
    return tuple(kept)
