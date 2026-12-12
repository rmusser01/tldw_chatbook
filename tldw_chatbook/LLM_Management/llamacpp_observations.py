"""Read-only observation of one verified llama.cpp endpoint and model."""

from __future__ import annotations

import asyncio
import ipaddress
import math
import re
from collections.abc import Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from urllib.parse import urlsplit

import httpx
import psutil

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.LLM_Management.llamacpp_connection import (
    MAX_RESPONSE_BYTES,
    LlamaCppConnectionTarget,
    context_per_slot_from_props,
    model_ids_from_payload,
)
from tldw_chatbook.Utils.egress import (
    EgressBlockedError,
    check_url_or_raise,
    origin_set,
)
from tldw_chatbook.Utils.input_validation import strict_json_loads
from tldw_chatbook.Utils.local_process_pins import ProcessPin
from tldw_chatbook.Utils.private_http_logs import private_http_logs

from .llamacpp_diagnostics import DiagnosticSink, StartupFacts

_REFRESH_TIMEOUT = 4.0
_HTTP_TIMEOUT = 2.0
_MAX_SLOTS = 65_536
_MAX_COUNT = 2**63 - 1
_MAX_RATE = 1_000_000_000
_NUMBER = re.compile(rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_METRIC_NAMES = {
    b"llamacpp:prompt_tokens_seconds": "prompt_rate",
    b"llamacpp:predicted_tokens_seconds": "decode_rate",
    b"llamacpp:kv_cache_usage_ratio": "kv_usage",
    b"llamacpp:kv_cache_tokens": "kv_tokens",
}


@dataclass(frozen=True, slots=True)
class ServingProperties:
    """Numeric serving capacity for the selected model."""

    per_slot: int | None
    slots: int | None


def serving_properties(payload: object) -> ServingProperties | None:
    """Extract the supported capacity fields from bounded serving properties."""
    if not isinstance(payload, dict) or payload.get("role") == "router":
        return None
    slots = payload.get("total_slots")
    per_slot = context_per_slot_from_props(payload)
    slots = slots if type(slots) is int and 0 < slots <= _MAX_SLOTS else None
    if per_slot is None and slots is None:
        return None
    return ServingProperties(per_slot, slots)


@dataclass(frozen=True, slots=True)
class EffectiveLaunchSettings(StartupFacts):
    """Effective startup facts and capacity from the same owned child."""

    per_slot: int | None = None
    slots: int | None = None


def project_effective_settings(
    sink: DiagnosticSink, properties: ServingProperties | None
) -> EffectiveLaunchSettings:
    """Combine typed startup facts with already verified serving capacity."""
    facts = sink.startup_facts()
    per_slot = properties.per_slot if properties else None
    conflicted = facts.conflicted
    if per_slot is not None and (
        "context_per_slot" in conflicted
        or facts.context_per_slot not in (None, per_slot)
        or (facts.context_total is not None and per_slot > facts.context_total)
    ):
        per_slot = None
        conflicted = conflicted | {"context_per_slot"}
    values = {field.name: getattr(facts, field.name) for field in fields(facts)}
    values["conflicted"] = conflicted
    return EffectiveLaunchSettings(
        **values, per_slot=per_slot, slots=properties.slots if properties else None
    )


def owns_llamacpp_listener(
    marker: ProcessPin | None, base_url: str, *, require_exact_host: bool = False
) -> bool:
    """Require the exact recorded process to listen at the verified endpoint."""
    if marker is None or marker.child_pid is None or marker.child_birth is None:
        return False
    try:
        endpoint = urlsplit(base_url)
        host = ipaddress.ip_address(endpoint.hostname)
        if endpoint.scheme not in {"http", "https"}:
            return False
        port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
        process = psutil.Process(marker.child_pid)
        if process.create_time() != marker.child_birth:
            return False
        for connection in process.net_connections(kind="tcp"):
            if connection.status != psutil.CONN_LISTEN or not connection.laddr:
                continue
            address = ipaddress.ip_address(connection.laddr.ip)
            if (
                connection.laddr.port == port
                and address.version == host.version
                and (
                    address == host
                    or (
                        not require_exact_host
                        and address.is_unspecified
                        and host.is_loopback
                    )
                )
            ):
                return process.is_running()
    except (OSError, ValueError, psutil.Error):
        return False
    return False


@dataclass(frozen=True, slots=True)
class ServingMetrics:
    """Server-reported rates and optional KV occupancy at one scrape."""

    prompt_rate: float | None = None
    decode_rate: float | None = None
    kv_usage: float | None = None
    kv_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class RuntimeObservation:
    """A single, path-free Lab observation."""

    checked_at: datetime
    properties: ServingProperties | None
    metrics: ServingMetrics | None


def _properties(
    body: bytes, model_id: str
) -> tuple[ServingProperties | None, bool, bool]:
    """Project numeric props, metrics eligibility and legacy alias verification."""
    try:
        payload = strict_json_loads(body.decode("utf-8"))
    except (ValueError, RecursionError):
        return None, False, False
    if not isinstance(payload, dict) or payload.get("role") == "router":
        return None, False, False
    alias_missing = "model_alias" not in payload
    if not alias_missing and payload["model_alias"] != model_id:
        return None, False, False
    return (
        serving_properties(payload),
        payload.get("endpoint_metrics") is not False,
        alias_missing,
    )


def _metric_value(field: str, raw: bytes) -> float | int | None:
    if len(raw) > 32 or not _NUMBER.fullmatch(raw):
        return None
    if field == "kv_tokens":
        try:
            count = Decimal(raw.decode("ascii"))
        except InvalidOperation:
            return None
        if 0 <= count <= _MAX_COUNT and count == count.to_integral_value():
            return int(count)
        return None
    value = float(raw)
    limit = 1 if field == "kv_usage" else _MAX_RATE
    return value if math.isfinite(value) and 0 <= value <= limit else None


def _metrics(body: bytes) -> ServingMetrics | None:
    samples: dict[str, float | int | None] = {}
    seen: set[str] = set()
    for line in body.splitlines():
        if not line or line.startswith(b"#"):
            continue
        # Ignore labeled series and all unknown metric names. A duplicate
        # unlabeled sample is ambiguous, even if both values happen to agree.
        parts = line.split(maxsplit=2)
        if not parts or (field := _METRIC_NAMES.get(parts[0])) is None:
            continue
        samples[field] = (
            _metric_value(field, parts[1])
            if field not in seen and len(parts) == 2
            else None
        )
        seen.add(field)
    if not any(value is not None for value in samples.values()):
        return None
    return ServingMetrics(**samples)


async def _read(
    client: httpx.AsyncClient,
    url: str,
    *,
    target: LlamaCppConnectionTarget,
    headers: Mapping[str, str],
    current: Callable[[], bool],
) -> bytes | None:
    try:
        await asyncio.to_thread(
            check_url_or_raise, url, trusted_origins=origin_set(target.base_url)
        )
        if not current():
            return None
        request = httpx.Request(
            "GET",
            url,
            params={"model": target.model_id, "autoload": "false"},
            headers=headers,
            extensions={"timeout": httpx.Timeout(_HTTP_TIMEOUT).as_dict()},
        )
        # The endpoint and explicit credential own this read. A cookie set by
        # /props or defaults on a caller-owned client cannot change that scope.
        request.headers.pop("cookie", None)
        if "authorization" not in headers:
            request.headers.pop("authorization", None)
        async with aclosing(
            await client.send(request, auth=None, follow_redirects=False, stream=True)
        ) as response:
            if (
                response.status_code != 200
                or response.headers.get("Content-Encoding", "identity").lower()
                != "identity"
            ):
                return None
            length = response.headers.get("Content-Length", "")
            if length and (
                len(length) > 10
                or not (length.isascii() and length.isdecimal())
                or int(length) > MAX_RESPONSE_BYTES
            ):
                return None
            body = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=8192):
                if len(body) + len(chunk) > MAX_RESPONSE_BYTES or not current():
                    return None
                body.extend(chunk)
            return bytes(body)
    except (httpx.HTTPError, EgressBlockedError, RecoveryRequired, ValueError):
        return None


async def observe_owned_properties(
    target: LlamaCppConnectionTarget,
    marker: ProcessPin,
    *,
    credential: str | None = None,
    current: Callable[[], bool],
    client: httpx.AsyncClient | None = None,
) -> ServingProperties | None:
    """Read capacity from the exact local child and its verified model."""
    if target.runtime_owner != "lab_process" or not current():
        return None
    headers = {"accept-encoding": "identity"}
    if credential:
        headers["authorization"] = f"Bearer {credential}"
    session = client or httpx.AsyncClient(trust_env=False, follow_redirects=False)
    try:
        with private_http_logs():
            async with asyncio.timeout(_REFRESH_TIMEOUT):
                if not await asyncio.to_thread(
                    owns_llamacpp_listener, marker, target.base_url
                ):
                    return None
                properties, _ = await _observe_properties(
                    session, target, credential, headers, current
                )
                if (
                    properties is not None
                    and current()
                    and await asyncio.to_thread(
                        owns_llamacpp_listener, marker, target.base_url
                    )
                    and current()
                ):
                    return properties
    except TimeoutError:
        pass
    finally:
        if client is None:
            await session.aclose()
    return None


async def observe_runtime(
    target: LlamaCppConnectionTarget,
    *,
    credential: str | None,
    current: Callable[[], bool],
    client: httpx.AsyncClient | None = None,
) -> RuntimeObservation | None:
    """Return bounded read-only evidence while the caller's target is current.

    Args:
        target: Verified model and its canonical endpoint, including any prefix.
        credential: The credential used to verify this exact target.
        current: Whether the view, target and credential are still current.
        client: Optional caller-owned test transport.

    Returns:
        An observation even when fields are unavailable, or None after invalidation.
        Cancellation propagates to the caller.
    """
    if not current():
        return None
    headers = {"accept-encoding": "identity"}
    if credential:
        headers["authorization"] = f"Bearer {credential}"
    session = client or httpx.AsyncClient(trust_env=False, follow_redirects=False)
    with private_http_logs():
        try:
            return await _observe(session, target, credential, headers, current)
        finally:
            if client is None:
                await session.aclose()


async def _observe_properties(
    session: httpx.AsyncClient,
    target: LlamaCppConnectionTarget,
    credential: str | None,
    headers: Mapping[str, str],
    current: Callable[[], bool],
) -> tuple[ServingProperties | None, bool]:
    body = await _read(
        session,
        target.base_url + "/props",
        target=target,
        headers=headers,
        current=current,
    )
    if body is None or not current():
        return None, False
    properties, read_metrics, alias_missing = _properties(body, target.model_id)
    if not alias_missing:
        return properties, read_metrics
    if properties is not None:
        # Older single-model servers expose their selected ID in /v1/models.
        models = await _read(
            session,
            target.base_url + "/v1/models",
            target=target,
            headers=headers,
            current=current,
        )
        try:
            if models is not None and model_ids_from_payload(
                strict_json_loads(models.decode("utf-8")), credential
            ) == (target.model_id,):
                return properties, read_metrics
        except (ValueError, RecursionError):
            pass
    return None, False


async def _observe(
    session: httpx.AsyncClient,
    target: LlamaCppConnectionTarget,
    credential: str | None,
    headers: Mapping[str, str],
    current: Callable[[], bool],
) -> RuntimeObservation | None:
    properties = metrics = None
    try:
        async with asyncio.timeout(_REFRESH_TIMEOUT):
            properties, read_metrics = await _observe_properties(
                session, target, credential, headers, current
            )
            if read_metrics and current():
                body = await _read(
                    session,
                    target.base_url + "/metrics",
                    target=target,
                    headers=headers,
                    current=current,
                )
                if body is not None and current():
                    metrics = _metrics(body)
    except TimeoutError:
        pass
    if not current():
        return None
    return RuntimeObservation(datetime.now(timezone.utc), properties, metrics)
