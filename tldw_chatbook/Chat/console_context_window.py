"""Shared context limits and bounded, ephemeral serving-metadata discovery."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from time import monotonic
from typing import Any

import httpx
from loguru import logger

from tldw_chatbook.Utils.egress import (
    EgressBlockedError,
    check_url_or_raise_async,
    log_origin,
    origin_set,
)
from tldw_chatbook.Utils.token_counter import (
    ContextWindowResolution,
    positive_window,
    resolve_context_window,
)

from ..Provider_Contract.provider_endpoint_contract import resolve_provider_endpoint

METADATA_MAX_BYTES = 256 * 1024
METADATA_CHUNK_BYTES = 64 * 1024
METADATA_SUCCESS_TTL = 60
# TASK-32923: a 5 s failure TTL re-probed an unreachable or slow endpoint on
# nearly every send, each costing up to the 1 s timeout before the message left.
METADATA_FAILURE_TTL = METADATA_SUCCESS_TTL
#: TASK-47843 review: a server's last reported window is dropped after this
#: many consecutive re-probes failed or reported no window; a report resets
#: the count. Counted in probes, not time, so idle time never counts (PR #4319
#: review round 2: one failed probe and an idle gap dropped it).
STALE_WINDOW_PROBES = 3
#: Families whose metadata endpoint reports the server's own window, so the
#: probe needs no model id (llama.cpp and llamafile ``/props``).
PER_SERVER_WINDOW_FAMILIES = frozenset(
    {"llama_cpp", "local_llamacpp", "llamafile", "local_llamafile"}
)
#: The families whose server reports the loaded model's window to the probe
#: below. Settings reads it too: it prints no assumed size for them
#: (TASK-33007, review of #3057, R3 #4).
SERVER_REPORTED_WINDOW_FAMILIES = frozenset(
    {
        "strata",
        "polystrata",
        "llama_cpp",
        "local_llamacpp",
        "llamafile",
        "local_llamafile",
        "vllm",
        "local_vllm",
        "ollama",
        "local_ollama",
        "custom",
        "custom_2",
        "tabbyapi",
        "aphrodite",
        "koboldcpp",
        "oobabooga",
        # Not "openrouter": its model list (~750 KB) always exceeds
        # METADATA_MAX_BYTES, so the probe could only fail; the model
        # catalog resolves OpenRouter windows instead (TASK-32923).
    }
)

#: Flat model-record keys that may carry a serving context window.
_WINDOW_KEYS = (
    "max_model_len",
    "context_length",
    "context_window",
    "max_context_length",
)
#: Nested ``meta`` object keys (llama.cpp's /v1/models shape): the serving
#: window first, generic aliases, then the training bound (TASK-35079).
_META_WINDOW_KEYS = ("n_ctx",) + _WINDOW_KEYS + ("n_ctx_train",)


async def read_local_reasoning_metadata(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: Mapping[str, str] | None,
    model: str | None = None,
    observe_identity: Callable[[object, str | None, object], None] | None = None,
) -> tuple[str | None, bool]:
    """Read template text and the server's two required tool capability flags.

    Args:
        client: The gateway's existing HTTP client.
        url: Resolved metadata endpoint.
        headers: The gateway's resolved authorization headers.
        model: Selected model for servers with model-specific properties.
        observe_identity: Receiver for the server build, template and model path.

    Returns:
        Untrusted template text and whether both tool capability flags are true.

    Raises:
        TimeoutError: The complete read exceeds one second.
        httpx.HTTPError: The endpoint is unavailable or rejects the request.
        ValueError: The response exceeds its bound or contains invalid JSON.
    """
    async with asyncio.timeout(1.0):
        async with client.stream(
            "GET",
            url,
            headers=headers,
            params={"model": model, "autoload": "false"} if model is not None else None,
            timeout=1.0,
            **({"follow_redirects": False} if observe_identity is not None else {}),
        ) as response:
            response.raise_for_status()
            data = bytearray()
            async for chunk in response.aiter_bytes():
                data.extend(chunk)
                if len(data) > METADATA_MAX_BYTES:
                    raise ValueError("Template metadata exceeds size limit.")
            payload = json.loads(data)
    metadata = payload if isinstance(payload, dict) else {}
    raw_template = metadata.get("chat_template")
    template = raw_template if isinstance(raw_template, str) else None
    if observe_identity is not None:
        observe_identity(
            metadata.get("build_info"), template, metadata.get("model_path")
        )
    caps = metadata.get("chat_template_caps", {})
    if url.endswith("/props"):
        from tldw_chatbook.LLM_Management.llamacpp_connection import (
            context_per_slot_from_props,
        )

        from .console_provider_support import record_server_reasoning_caps

        record_server_reasoning_caps(
            url, caps, context_per_slot_from_props(metadata), model=model,
            router=metadata.get("role") == "router",
        )
    tools = (
        isinstance(caps, Mapping)
        and caps.get("supports_tool_calls") is True
        and caps.get("supports_tools") is True
    )
    return template, tools


@dataclass(frozen=True, slots=True)
class ContextWindowTarget:
    """An exact selected server/model, with credentials excluded from repr."""

    owner: str
    family: str
    endpoint: str
    model: str
    api_key: str | None = field(default=None, repr=False)

    @property
    def key(self) -> tuple[str, ...]:
        credential = hashlib.sha256((self.api_key or "").encode()).hexdigest()
        endpoint = resolve_provider_endpoint(
            "custom" if self.family == "openrouter" else self.family, self.endpoint
        )
        return (
            self.owner,
            self.family,
            endpoint.models_url or self.endpoint,
            self.model,
            credential,
        )


class ContextWindowCache:
    """Bounded cross-loop cache; callers own all in-flight async work."""

    def __init__(
        self,
        *,
        timeout: float = 1.0,
        max_entries: int = 64,
        success_ttl: float = METADATA_SUCCESS_TTL,
        failure_ttl: float = METADATA_FAILURE_TTL,
    ) -> None:
        self.timeout = timeout
        self.max_entries = max_entries
        self.success_ttl = success_ttl
        self.failure_ttl = failure_ttl
        self._lock = threading.Lock()
        # (fresh until, window, consecutive re-probes that did not confirm it)
        self._cache: OrderedDict[
            tuple[str, ...], tuple[float, int | None, int]
        ] = OrderedDict()
        self._pending: dict[tuple[str, ...], Future] = {}

    def needs_refresh(self, target: ContextWindowTarget | tuple[str, ...]) -> bool:
        """Report whether this target has no unexpired cached record.

        task-33081: the send path checks this before scheduling a background
        refresh so steady-state sends spawn no probe work at all.

        Args:
            target: Exact provider, endpoint, model, and credential identity,
                or its ``key`` (the warm keeps only keys, PR #4319 review).

        Returns:
            True when no unexpired record exists for ``target`` and a
            background refresh would perform real work; False when the
            cached record is still fresh, or a probe for it is in flight
            (another refresh would only join it).
        """
        key = target if isinstance(target, tuple) else target.key
        with self._lock:
            record = self._cache.get(key)
            if key in self._pending:
                return False
            return not (record and record[0] > monotonic())

    def cached(self, target: ContextWindowTarget) -> ContextWindowResolution:
        """Read current cached capacity without starting network work.

        TASK-47843: the last window this exact target's server reported stays
        in effect after its freshness TTL; ``needs_refresh`` still asks for a
        background re-probe. Dropping it at 60 s planned every later send of
        a long agent run against the unverified fallback. It is dropped only
        after ``STALE_WINDOW_PROBES`` consecutive re-probes failed or
        reported no window: probes run only on sends and selection, so any
        wall-clock bound dropped an idle chat's window (PR #4319 review).

        Args:
            target: Exact provider, endpoint, model, and credential identity.

        Returns:
            The last server-reported capacity, or the model/API/system
            fallback when the server never reported one or too many re-probes
            in a row have not confirmed it.
        """
        with self._lock:
            value = self._reported(self._cache.get(target.key))
        return resolve_context_window(target.family, target.model, server_tokens=value)

    def _reported(self, record: tuple[float, int | None, int] | None) -> int | None:
        """The record's window unless too many re-probes in a row missed it."""
        if record is None or record[2] >= STALE_WINDOW_PROBES:
            return None
        return record[1]

    async def resolve(
        self, target: ContextWindowTarget, client: httpx.AsyncClient
    ) -> ContextWindowResolution:
        """Resolve capacity with bounded, shared asynchronous metadata work.

        Args:
            target: Exact provider, endpoint, model, and credential identity.
            client: Caller-owned HTTP client; this method does not close it.

        Returns:
            Cached or discovered server capacity, falling back to the model,
            API, or system default when metadata is unavailable or denied.

        Raises:
            asyncio.CancelledError: If the caller cancels; shared waiters
                still settle without cancelling one another.
        """
        key = target.key
        with self._lock:
            record = self._cache.get(key)
            if record and record[0] > monotonic():
                self._cache.move_to_end(key)
                return resolve_context_window(
                    target.family, target.model, server_tokens=self._reported(record)
                )
            pending = self._pending.get(key)
            leader = pending is None
            if leader:
                # Bound concurrent identities as well as completed entries.
                if len(self._pending) >= self.max_entries:
                    return resolve_context_window(target.family, target.model)
                pending = self._pending[key] = Future()
        if not leader:
            value = await asyncio.shield(asyncio.wrap_future(pending))
            return resolve_context_window(
                target.family, target.model, server_tokens=value
            )
        value = None
        # task-33081: a probe that ran to completion -- whatever it answered
        # -- takes the success TTL: re-asking soon cannot change the answer.
        # Only transport-level failures (exception paths below) deserve the
        # shorter failure TTL. The shipped TTLs are currently equal
        # (TASK-32923); the distinction still governs injected test TTLs and
        # any future divergence.
        stable = True
        cancelled = False  # a cancelled probe got no answer, so it is no miss
        try:
            async with asyncio.timeout(self.timeout):
                value = await self._probe(target, client)
        except asyncio.CancelledError:
            # Qodo round: cancellation is not a completed answer. Settle
            # shared waiters with the fallback (the finally block below)
            # but under the SHORT failure TTL -- a cancelled leader must
            # not pin an unverified fallback for a full success TTL --
            # then propagate the cancellation.
            stable, cancelled = False, True
            raise
        except (httpx.HTTPError, TimeoutError, ValueError, TypeError):
            stable = False
        finally:
            with self._lock:
                now = monotonic()
                ttl = self.success_ttl if stable else self.failure_ttl
                record = (now + ttl, value, 0)
                # TASK-47843: a re-probe that finds no window (a restarting
                # server) keeps the window this exact server last reported.
                # Each such re-probe counts one miss; a report resets the
                # count (PR #4319 review round 2), and a cancelled one counts
                # none (review round 3).
                if value is None and (previous := self._cache.get(key)):
                    misses = previous[2] + (0 if cancelled else 1)
                    record = (now + ttl, previous[1], misses)
                self._cache[key] = record
                self._cache.move_to_end(key)
                while len(self._cache) > self.max_entries:
                    self._cache.popitem(last=False)
                self._pending.pop(key, None)
                value = self._reported(record)
                pending.set_result(value)
        return resolve_context_window(target.family, target.model, server_tokens=value)

    async def _probe(
        self, target: ContextWindowTarget, client: httpx.AsyncClient
    ) -> int | None:
        """One bounded probe, with a debug trail when it finds no window.

        TASK-35079: "context size not detected" reports were undiagnosable
        because every miss was silent; this line is TTL-throttled by the
        cache, credential-free, and never fires for unprobed families.
        """
        if target.family not in SERVER_REPORTED_WINDOW_FAMILIES:
            return None
        capacity = await self._fetch_capacity(target, client)
        if capacity is None:
            logger.debug(
                "Context-window metadata probe found no usable window "
                "(family={} endpoint={})",
                target.family,
                log_origin(target.endpoint),
            )
        return capacity

    async def _fetch_capacity(
        self, target: ContextWindowTarget, client: httpx.AsyncClient
    ) -> int | None:
        family = target.family
        if not target.endpoint or not (
            target.model or family in PER_SERVER_WINDOW_FAMILIES
        ):
            return None
        if family not in SERVER_REPORTED_WINDOW_FAMILIES:
            return None
        endpoint = resolve_provider_endpoint(
            "custom" if family == "openrouter" else family, target.endpoint
        )
        if endpoint.errors or not endpoint.models_url:
            return None
        root = endpoint.models_url.removesuffix("/v1/models")
        if family in PER_SERVER_WINDOW_FAMILIES:
            url = root + "/props"
        elif family in {"ollama", "local_ollama"}:
            url = root + "/api/ps"
        else:
            url = endpoint.models_url
        try:
            await check_url_or_raise_async(
                url, trusted_origins=origin_set(target.endpoint)
            )
        except EgressBlockedError:
            return None
        headers = (
            {"Authorization": f"Bearer {target.api_key}"} if target.api_key else {}
        )
        # llama.cpp router reads the selected model from this query; metadata
        # inspection must not load a model as a side effect.
        params = (
            {**({"model": target.model} if target.model else {}), "autoload": "false"}
            if url.endswith("/props")
            else None
        )
        async with client.stream(
            "GET",
            url,
            headers=headers,
            params=params,
            timeout=self.timeout,
            follow_redirects=False,
        ) as response:
            if response.status_code != 200:
                return None
            content_length = response.headers.get("Content-Length", "")
            if content_length.isdigit() and int(content_length) > METADATA_MAX_BYTES:
                # task-33081: declared-oversized payload -- abort before
                # downloading a body that can only be discarded.
                return None
            body = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=METADATA_CHUNK_BYTES):
                if len(body) + len(chunk) > METADATA_MAX_BYTES:
                    return None
                body.extend(chunk)
        try:
            payload = json.loads(body)
        except ValueError:
            # task-33081: a completed response with an unparseable body is an
            # answer, not a transport failure -- retrying it on the failure
            # TTL would re-download the same garbage.
            return None
        if not isinstance(payload, dict):
            return None
        if url.endswith("/props"):
            from tldw_chatbook.LLM_Management.llamacpp_connection import (
                context_per_slot_from_props,
            )

            from .console_provider_support import record_server_reasoning_caps

            window = context_per_slot_from_props(payload)
            record_server_reasoning_caps(
                url, payload.get("chat_template_caps"), window, model=target.model,
                router=payload.get("role") == "router",
            )
            return window
        records = payload.get("models" if url.endswith("/api/ps") else "data", [])
        if not isinstance(records, list):
            return None
        for record in records:
            if not isinstance(record, dict) or target.model not in (
                record.get("id"),
                record.get("name"),
                record.get("model"),
            ):
                continue
            for name in _WINDOW_KEYS:
                value = positive_window(record.get(name))
                if value is not None:
                    return value
            meta = record.get("meta")
            if not isinstance(meta, dict):
                continue
            # TASK-35079: llama.cpp reports the serving window as meta.n_ctx
            # (slot capacity) and the training bound as meta.n_ctx_train; the
            # serving value wins, and the bound still beats the 32k fallback
            # when only it is served (router mode, model not yet loaded).
            for name in _META_WINDOW_KEYS:
                value = positive_window(meta.get(name))
                if value is not None:
                    return value
        return None


_CONTEXT_CAPACITY_CACHE_ORIGINAL = (
    globals(), ContextWindowCache, ContextWindowCache.cached,
    ContextWindowCache.cached.__code__,
)


async def resolve_gateway_context_window(
    self, settings: Any
) -> ContextWindowResolution:
    """Refresh optional serving metadata without running a generation."""
    from tldw_chatbook.Chat import console_provider_gateway as gateway

    if isinstance(settings, gateway.ConsoleProviderResolution):
        from .console_context_window import ContextWindowTarget

        if (
            not settings.ready
            or settings.resolved_destination is None
            or settings.resolved_destination
            != gateway.resolve_console_destination(settings)
            or (
                settings.selected_provider
                and settings.selected_provider != settings.resolved_destination.provider
            )
        ):
            raise ValueError("review_metadata_target_changed")
        target = ContextWindowTarget(
            settings.selected_provider or settings.provider,
            settings.readiness_key or settings.provider,
            settings.base_url,
            settings.model or "",
            settings.api_key,
        )
    else:
        target = self._context_window_target(settings)
    return await self._get_context_windows().resolve(target, self._active_http_client())
