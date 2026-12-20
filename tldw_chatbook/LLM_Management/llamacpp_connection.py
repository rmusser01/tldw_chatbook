"""Bounded, generation-fenced llama.cpp health and model evidence (ADR-114)."""

from __future__ import annotations

import asyncio
import json
import re
import unicodedata
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import RLock
from typing import Literal

import httpx

from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
    resolve_provider_endpoint,
)
from tldw_chatbook.Utils.input_validation import strict_json_loads
from tldw_chatbook.Utils.private_http_logs import private_http_logs

SERVED_MODEL_NAME = "chatbook-llamacpp"
DEFAULT_BASE_URL = "http://127.0.0.1:8080"
MAX_RESPONSE_BYTES = 64 * 1024
MAX_MODELS = 100
RuntimeOwner = Literal["lab_process", "external_server"]


def admissible_model_id(value: object) -> bool:
    """Accept exact printable model IDs without filesystem-identifying text."""
    if type(value) is not str or not 1 <= len(value) <= 120:
        return False
    if value != " ".join(value.split()) or not value.isprintable():
        return False
    if any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} for char in value):
        return False
    return not (
        value.casefold().startswith("file:")
        or value.startswith(("/", "./", "../", "~/", "\\\\", "//"))
        or re.match(r"^[A-Za-z]:[/\\]", value)
        or "\\" in value
        or value.casefold().endswith(".gguf")
        or any(part in {".", ".."} for part in value.split("/"))
    )


def canonical_base_url(value: str) -> str:
    """Normalize an explicit credential-free endpoint without adding defaults.

    Args:
        value: User-entered llama.cpp endpoint; may be blank or malformed.

    Returns:
        The persisted canonical base URL (scheme + host + port, no
        credentials, query, or fragment).

    Raises:
        ValueError: If ``value`` is not a non-blank string or does not
            resolve to a credential-free llama.cpp endpoint.
    """
    if type(value) is not str or not value.strip():
        raise ValueError("Enter a llama.cpp endpoint.")
    resolution = resolve_provider_endpoint("llama_cpp", value)
    if resolution.errors or not resolution.persisted_endpoint:
        raise ValueError("Enter a valid credential-free llama.cpp endpoint.")
    return resolution.persisted_endpoint


def context_per_slot_from_props(payload: object) -> int | None:
    """Read llama.cpp's serving window for one slot."""
    from tldw_chatbook.Utils.token_counter import positive_window

    settings = (
        payload.get("default_generation_settings")
        if isinstance(payload, dict)
        else None
    )
    return (
        positive_window(settings.get("n_ctx")) if isinstance(settings, dict) else None
    )


@dataclass(frozen=True, slots=True)
class LlamaCppConnectionTarget:
    """The only connection fields permitted across Lab's ownership boundary."""

    base_url: str
    model_id: str
    runtime_owner: RuntimeOwner
    verification_generation: int
    provider_key: Literal["llama_cpp"] = field(default="llama_cpp", init=False)

    def __post_init__(self) -> None:
        if canonical_base_url(self.base_url) != self.base_url:
            raise ValueError("Connection endpoint is not canonical.")
        if not admissible_model_id(self.model_id):
            raise ValueError("Server model ID is unsafe; configure a non-path --alias.")
        if self.runtime_owner not in {"lab_process", "external_server"}:
            raise ValueError("Invalid runtime owner.")
        if (
            type(self.verification_generation) is not int
            or self.verification_generation < 1
        ):
            raise ValueError("Invalid verification generation.")


@dataclass(frozen=True, slots=True, eq=False)
class LlamaCppProbeRequest:
    base_url: str
    model_id: str | None
    runtime_owner: RuntimeOwner
    generation: int
    live_check: Callable[[], bool] | None = field(default=None, repr=False)

    def process_alive(self) -> bool:
        """Require positive process evidence for locally owned launches."""
        if self.runtime_owner == "external_server":
            return True
        try:
            return self.live_check is not None and self.live_check() is True
        except Exception:  # noqa: BLE001 - uncertain liveness cannot authorize adoption
            return False


@dataclass(frozen=True, slots=True)
class LlamaCppProbeResult:
    request: LlamaCppProbeRequest
    code: str
    model_ids: tuple[str, ...] = ()
    selected_model: str | None = None


@dataclass(frozen=True, slots=True)
class LlamaCppConnectionSnapshot:
    request: LlamaCppProbeRequest | None = None
    state: str = "not_configured"
    code: str = "not_configured"
    model_ids: tuple[str, ...] = ()
    target: LlamaCppConnectionTarget | None = None


class LlamaCppConnectionOwner:
    """Retain evidence for exactly one current endpoint and launch generation."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._generation = 0
        self._snapshot = LlamaCppConnectionSnapshot()

    def begin(
        self,
        base_url: str,
        *,
        runtime_owner: RuntimeOwner,
        model_id: str | None = None,
        live_check: Callable[[], bool] | None = None,
    ) -> LlamaCppProbeRequest:
        base_url = canonical_base_url(base_url)
        if runtime_owner not in {"lab_process", "external_server"}:
            raise ValueError("Invalid runtime owner.")
        if runtime_owner == "lab_process":
            model_id = SERVED_MODEL_NAME
        if model_id is not None and not admissible_model_id(model_id):
            raise ValueError("Server model ID is unsafe; configure a non-path --alias.")
        with self._lock:
            self._generation += 1
            request = LlamaCppProbeRequest(
                base_url, model_id, runtime_owner, self._generation, live_check
            )
            self._snapshot = LlamaCppConnectionSnapshot(request, "checking", "checking")
            return request

    def invalidate(
        self, code: str = "target_changed", *, keep_models: bool = False
    ) -> None:
        with self._lock:
            self._generation += 1
            self._snapshot = LlamaCppConnectionSnapshot(
                state="not_configured",
                code=code,
                model_ids=self._snapshot.model_ids if keep_models else (),
            )

    def accept(self, result: LlamaCppProbeResult) -> bool:
        """Publish only evidence for the current exact request."""
        with self._lock:
            request = result.request
            if request is not self._snapshot.request:
                return False
            if not request.process_alive():
                result = LlamaCppProbeResult(request, "process_unavailable")
            target = None
            if result.code == "ready" and result.selected_model is not None:
                if result.selected_model not in result.model_ids or (
                    request.model_id is not None
                    and request.model_id != result.selected_model
                ):
                    return False
                target = LlamaCppConnectionTarget(
                    request.base_url,
                    result.selected_model,
                    request.runtime_owner,
                    request.generation,
                )
            if any(not admissible_model_id(model) for model in result.model_ids):
                return False
            state = (
                "ready"
                if target
                else "loading_model"
                if result.code == "loading_model"
                else "needs_attention"
            )
            self._snapshot = LlamaCppConnectionSnapshot(
                request, state, result.code, result.model_ids, target
            )
            return True

    def snapshot(self) -> LlamaCppConnectionSnapshot:
        with self._lock:
            request = self._snapshot.request
            if (
                self._snapshot.target is not None
                and request is not None
                and not request.process_alive()
            ):
                self.invalidate("process_unavailable")
            return self._snapshot

    def is_current(self, target: LlamaCppConnectionTarget) -> bool:
        return (
            type(target) is LlamaCppConnectionTarget
            and self.snapshot().target == target
        )

    @contextmanager
    def qualification_target(self, target: LlamaCppConnectionTarget) -> Iterator[bool]:
        """Hold connection generation authority across the final receipt replace."""
        with self._lock:
            yield self._snapshot.target == target


def model_ids_from_payload(payload: object, credential: str | None) -> tuple[str, ...]:
    """Read exact model IDs without retaining the rest of the response."""
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_MODELS:
        raise ValueError("Server model list is unavailable.")
    models: list[str] = []
    for entry in entries:
        model = entry.get("id") if isinstance(entry, dict) else None
        if (
            not isinstance(model, str)
            or not admissible_model_id(model)
            or (credential and credential in model)
        ):
            raise _UnsafeModelId("Server model ID is unsafe.")
        if model not in models:
            models.append(model)
    return tuple(models)


class _UnsafeModelId(ValueError):
    """The response contained a path, secret or structurally unsafe ID."""


async def probe_llamacpp_target(
    request: LlamaCppProbeRequest,
    *,
    credential: str | None = None,
    client: httpx.AsyncClient | None = None,
    timeout_seconds: float = 5.0,
) -> LlamaCppProbeResult:
    """Observe compatible health and safe model identity under one deadline.

    Args:
        request: Immutable exact target to verify.
        credential: Credential already resolved for this exact endpoint, never retained.
        client: Optional injected client for controlled transport tests.
        timeout_seconds: Positive aggregate deadline, at most thirty seconds.

    Returns:
        Bounded safe evidence; arbitrary response bodies and exceptions are omitted.
    """
    if not 0 < timeout_seconds <= 30:
        raise ValueError("Invalid probe deadline.")
    if not request.process_alive():
        return LlamaCppProbeResult(request, "process_unavailable")
    endpoints = resolve_provider_endpoint("llama_cpp", request.base_url)
    models_url = endpoints.models_url
    if endpoints.errors or not models_url or not models_url.endswith("/v1/models"):
        return LlamaCppProbeResult(request, "invalid_endpoint")
    health_url = models_url[: -len("/v1/models")] + "/health"
    headers = {"accept": "application/json", "accept-encoding": "identity"}
    if credential:
        headers["authorization"] = f"Bearer {credential}"
    session = client or httpx.AsyncClient(
        trust_env=False, follow_redirects=False, timeout=timeout_seconds
    )
    try:
        async with asyncio.timeout(timeout_seconds):
            async with session.stream(
                "GET", health_url, headers=headers, follow_redirects=False
            ) as response:
                if response.status_code in {401, 403}:
                    return LlamaCppProbeResult(request, "credential_required")
                if response.status_code == 503:
                    return LlamaCppProbeResult(request, "loading_model")
                if response.status_code != 200:
                    return LlamaCppProbeResult(request, "health_failed")
            if not request.process_alive():
                return LlamaCppProbeResult(request, "process_unavailable")
            body = bytearray()
            async with session.stream(
                "GET", models_url, headers=headers, follow_redirects=False
            ) as response:
                if response.status_code in {401, 403}:
                    return LlamaCppProbeResult(request, "credential_required")
                if response.status_code != 200:
                    return LlamaCppProbeResult(request, "invalid_models_response")
                if (
                    response.headers.get("content-encoding", "identity").lower()
                    != "identity"
                ):
                    return LlamaCppProbeResult(request, "invalid_models_response")
                async for chunk in response.aiter_bytes(chunk_size=8192):
                    if len(body) + len(chunk) > MAX_RESPONSE_BYTES:
                        return LlamaCppProbeResult(request, "invalid_models_response")
                    body.extend(chunk)
            payload = json.loads(body)
            try:
                models = model_ids_from_payload(payload, credential)
            except _UnsafeModelId:
                return LlamaCppProbeResult(request, "unsafe_model_id")
            except ValueError:
                return LlamaCppProbeResult(request, "invalid_models_response")
            selected = request.model_id
            if selected is not None and selected not in models:
                return LlamaCppProbeResult(request, "model_missing")
            if selected is None and len(models) == 1:
                selected = models[0]
            if not request.process_alive():
                return LlamaCppProbeResult(request, "process_unavailable")
            return LlamaCppProbeResult(
                request,
                "ready" if selected else "choose_model",
                models,
                selected,
            )
    except RecursionError:
        return LlamaCppProbeResult(request, "invalid_models_response")
    except (TimeoutError, httpx.TimeoutException):
        return LlamaCppProbeResult(request, "timeout")
    except (httpx.HTTPError, ValueError, UnicodeError):
        return LlamaCppProbeResult(request, "connection_failed")
    finally:
        if client is None:
            await session.aclose()


_MAX_QUALIFICATION_TOKENS = 8
_QUALIFICATION_TIMEOUT = 60.0
_QUALIFICATION_BUILD = re.compile(r"(b[0-9]{1,12})-([a-fA-F0-9]{7,64})")


class RuntimeInferenceError(RuntimeError):
    """A path-free refusal to issue or accept a qualification request."""


@dataclass(frozen=True, slots=True)
class RuntimeInference:
    """Safe evidence from one verified server after a bounded completion."""

    build: str
    context_size: int
    slots: int


async def _qualification_json(
    session: httpx.AsyncClient,
    method: str,
    url: str,
    headers: Mapping[str, str],
    *,
    payload: dict[str, object] | None = None,
) -> dict[str, object]:
    body = bytearray()
    with private_http_logs():
        async with session.stream(
            method, url, headers=headers, follow_redirects=False, json=payload
        ) as response:
            if response.status_code in {401, 403}:
                raise RuntimeInferenceError(
                    "Authentication is required for this exact server."
                )
            if (
                response.status_code != 200
                or response.headers.get("content-encoding", "identity").lower()
                != "identity"
            ):
                raise RuntimeInferenceError(
                    "The server refused qualification or returned an unsupported response."
                )
            async for chunk in response.aiter_bytes(chunk_size=8192):
                if len(body) + len(chunk) > MAX_RESPONSE_BYTES:
                    raise RuntimeInferenceError(
                        "The qualification response was too large."
                    )
                body.extend(chunk)
    result = strict_json_loads(body.decode("utf-8"))
    if not isinstance(result, dict):
        raise RuntimeInferenceError("The qualification response was invalid.")
    return result


async def check_runtime_inference(
    target: LlamaCppConnectionTarget,
    *,
    expected_model_path: str,
    current: Callable[[], bool],
    credential: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> RuntimeInference:
    """Require exact loaded-model properties and nonempty assistant output."""
    if target.runtime_owner != "lab_process" or target.model_id != SERVED_MODEL_NAME:
        raise RuntimeInferenceError(
            "Qualification requires the verified Lab-owned server."
        )
    if not current():
        raise RuntimeInferenceError("The verified connection changed. Check it again.")
    endpoints = resolve_provider_endpoint("llama_cpp", target.base_url)
    if endpoints.errors or not endpoints.chat_url or not endpoints.models_url:
        raise RuntimeInferenceError("The verified server endpoint is unavailable.")
    props_url = endpoints.models_url.removesuffix("/v1/models") + "/props"
    headers = {"accept": "application/json", "accept-encoding": "identity"}
    if credential:
        headers["authorization"] = f"Bearer {credential}"
    session = client or httpx.AsyncClient(
        trust_env=False, follow_redirects=False, timeout=_QUALIFICATION_TIMEOUT
    )
    try:
        async with asyncio.timeout(_QUALIFICATION_TIMEOUT):
            props = await _qualification_json(session, "GET", props_url, headers)
            build_info = props.get("build_info")
            build = (
                _QUALIFICATION_BUILD.fullmatch(build_info)
                if isinstance(build_info, str)
                else None
            )
            context = context_per_slot_from_props(props)
            slots = props.get("total_slots")
            if (
                props.get("model_path") != expected_model_path
                or props.get("model_alias", SERVED_MODEL_NAME) != SERVED_MODEL_NAME
                or build is None
                or context is None
                or type(slots) is not int
                or not 0 < slots <= 2**16
            ):
                raise RuntimeInferenceError(
                    "The server did not verify the launched model, build and slot settings."
                )
            if not current():
                raise RuntimeInferenceError(
                    "The verified connection changed. Check it again."
                )
            completed = await _qualification_json(
                session,
                "POST",
                endpoints.chat_url,
                headers,
                payload={
                    "model": SERVED_MODEL_NAME,
                    "messages": [
                        {"role": "user", "content": "Reply with one word: hello."}
                    ],
                    "max_tokens": _MAX_QUALIFICATION_TOKENS,
                    "temperature": 0,
                    "stream": False,
                },
            )
            if not current():
                raise RuntimeInferenceError(
                    "The verified connection changed. Check it again."
                )
            choices = completed.get("choices")
            choice = (
                choices[0] if isinstance(choices, list) and len(choices) == 1 else None
            )
            message = choice.get("message") if isinstance(choice, dict) else None
            usage = completed.get("usage")
            tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
            if (
                completed.get("model") != target.model_id
                or completed.get("system_fingerprint") != build_info
                or not isinstance(choice, dict)
                or choice.get("finish_reason") not in ("stop", "length")
                or not isinstance(message, dict)
                or message.get("role") != "assistant"
                or not isinstance(message.get("content"), str)
                or not message["content"].strip()
                or type(tokens) is not int
                or not 1 <= tokens <= _MAX_QUALIFICATION_TOKENS
            ):
                raise RuntimeInferenceError(
                    "The verified model did not return a usable qualification completion."
                )
            return RuntimeInference(f"{build[1]} ({build[2].lower()})", context, slots)
    except (TimeoutError, httpx.TimeoutException):
        raise RuntimeInferenceError("The qualification request timed out.") from None
    except (httpx.HTTPError, ValueError, RecursionError):
        raise RuntimeInferenceError(
            "The qualification response could not be verified."
        ) from None
    finally:
        if client is None:
            await session.aclose()


def connection_owner(app: object) -> LlamaCppConnectionOwner:
    """Lazily attach one process-local evidence owner to the application."""
    owner = getattr(app, "_llamacpp_connection_owner", None)
    if owner is None:
        owner = LlamaCppConnectionOwner()
        app._llamacpp_connection_owner = owner
    return owner


def local_launch_url(host: str, port: str) -> str:
    """Validate a local bind and return its client-facing endpoint."""
    import ipaddress

    if not port.isascii() or not port.isdigit() or not 1 <= int(port) <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    if host == "localhost":
        host = "127.0.0.1"
    address = ipaddress.ip_address(host)
    if address.is_unspecified:
        host = "::1" if address.version == 6 else "127.0.0.1"
    return f"http://{'[' + host + ']' if ':' in host else host}:{int(port)}"


def local_launch_target(
    host: str,
    port: str,
    arguments: tuple[str, ...],
    environment: Mapping[str, str],
) -> str | None:
    """Derive an exact readiness root, or decline ambiguous transport evidence.

    Args:
        host: Validated local bind address.
        port: Validated explicit port.
        arguments: Quote-parsed launch options, never retained or rendered here.
        environment: The frozen environment passed to this launch's child.

    Returns:
        A canonical credential-free root with its exact prefix, or None when
        automatic verification cannot safely represent the selected transport.
    """
    options = {
        "--api-prefix": "LLAMA_ARG_API_PREFIX",
        "--ssl-key-file": "LLAMA_ARG_SSL_KEY_FILE",
        "--ssl-cert-file": "LLAMA_ARG_SSL_CERT_FILE",
    }
    values = {flag: environment.get(key, "") for flag, key in options.items()}
    if any(
        key.startswith(("LLAMA_ARG_SSL", "LLAMA_ARG_TLS", "LLAMA_ARG_API_PREFIX"))
        and key not in options.values()
        for key in environment
    ):
        return None
    seen = set()
    index = 0
    while index < len(arguments):
        token = arguments[index]
        flag, attached, value = token.partition("=")
        if flag in options:
            if flag in seen:
                return None
            seen.add(flag)
            if not attached:
                index += 1
                if index == len(arguments) or arguments[index].startswith("-"):
                    return None
                value = arguments[index]
            values[flag] = value
        elif flag == "--" or flag.startswith(
            ("--ssl", "--tls", "--api-prefix", "--api_prefix")
        ):
            return None
        elif (
            re.match(r"-{1,2}[A-Za-z]", flag)
            and not attached
            and index + 1 < len(arguments)
        ):
            # Without knowing another option's arity, an option-looking value
            # might be a credential. Never promote it into an endpoint.
            if arguments[index + 1].startswith(
                ("--ssl", "--tls", "--api-prefix", "--api_prefix")
            ):
                return None
        index += 1
    if any(
        type(value) is not str or len(value) > 8192 or "\0" in value
        for value in values.values()
    ):
        return None
    key, certificate = values["--ssl-key-file"], values["--ssl-cert-file"]
    if bool(key) != bool(certificate):
        return None
    # llama.cpp registers the prefix as a route; escapes and regex syntax
    # are not literal paths after HTTP decoding and matching.
    prefix = values["--api-prefix"]
    if prefix and (
        len(prefix) > 1024
        or re.fullmatch(r"/[A-Za-z0-9_/-]+", prefix) is None
        or prefix.endswith("/")
        or "//" in prefix
    ):
        return None
    endpoint = local_launch_url(host, port)
    if key and certificate:
        endpoint = "https:" + endpoint.removeprefix("http:")
    endpoint += prefix
    try:
        # A prefix ending in /v1 (or an API route) is rewritten by the shared
        # endpoint contract. Decline it rather than verifying a different root.
        return endpoint if canonical_base_url(endpoint) == endpoint else None
    except ValueError:
        return None
