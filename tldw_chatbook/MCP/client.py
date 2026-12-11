"""
MCP Client implementation for tldw_chatbook

This module provides client functionality to connect to external MCP servers
and use their tools, resources, and prompts within tldw_chatbook.
"""

from __future__ import annotations

# subprocess supplies only PIPE constants; launches use an argument-vector API.
import asyncio
from collections.abc import Awaitable, Callable, Mapping
import json
import math
import re
import subprocess  # nosec B404
from itertools import count
from time import monotonic as _monotonic
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit
from uuid import uuid4

from loguru import logger

from tldw_chatbook.Backup_Recovery.runtime_producer_lifetime import (
    ProducerLifetime,
    producer_call,
)
from tldw_chatbook.Utils.timestamps import utc_now_iso

from .activation import client_guard, guarded, retain_admission, tool_client_guard, tool_guarded, tool_worker_isolation
from .local_store import TransportProfile

from .tool_results import (
    MAX_JSON_DEPTH,
    MAX_OUTPUT_LINE_BYTES,
    MAX_RESULT_BYTES,
    MCPDispatchObservation,
    MCPToolResult,
    current_dispatch,
    decode_protocol_frame,
    observe_dispatch,
    parse_tool_result,
    project_tool_result,
    transport_failure,
)

# ADR-097 boot ratchet: deferred off the boot path (loads on first use). (spawn_guard imports at the spawn-time check.)

_MCP_PROTOCOL_VERSION = "2025-03-26"
_REQUEST_TIMEOUT_SECONDS = 10.0
_TOOL_CALL_TIMEOUT_SETTING_DEFAULT_SECONDS = 60.0
_TERMINATE_TIMEOUT_SECONDS = 2.0
# TASK-38611: after teardown, wait at most this long for the child's actual
# exit before giving up (an unreapable child must not hang callers forever).
_SETTLE_EXIT_GRACE_SECONDS = 2.0
CONNECT_TIMEOUT_SECONDS = 30.0
CATALOG_TIMEOUT_SECONDS = 10.0
CLEANUP_TIMEOUT_SECONDS = 5.0
MAX_SCHEMA_BYTES = 262_144
MAX_SCHEMA_DEPTH = 32
MAX_DESCRIPTOR_STRING_LENGTH = 4096
MAX_DESCRIPTOR_NAME_LENGTH = 128
MAX_RESOURCE_NAME_LENGTH = 512
MAX_RESOURCE_URI_LENGTH = 2048
MAX_MIME_TYPE_LENGTH = 255
MAX_CATALOG_PAGES = 100
MAX_CATALOG_ITEMS = 10_000
_URI_SCHEME_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*\Z")


class MCPClientError(RuntimeError):
    """Bounded client-side validation failure."""


def _configured_request_timeout_seconds() -> float:
    """Resolve the stdio per-request deadline from the ``[mcp]`` settings.

    TASK-38582: ``[mcp] tool_call_timeout_seconds`` is the one knob that
    bounds a tool call end to end -- ``UnifiedMCPControlPlaneService
    ._tool_call_timeout`` (MCP/unified_control_plane_service.py) reads it to
    bound the outer execution, so the stdio session's wire deadline must
    honor the same value. Any configured timeout above this module's legacy
    10 s class default would otherwise fire at the wire first and tear down
    the server before the outer bound was ever reached. The import stays
    lazy to keep ``tldw_chatbook.config`` off the boot ratchet path
    (ADR-097); ``_REQUEST_TIMEOUT_SECONDS`` remains the class-level default
    for direct constructions that never pass through ``connect_to_server``.

    This knob is availability-only (a deadline, not a permission), so an
    unreadable config degrades to the default instead of failing the
    connect: the control plane's own timeout read still fails loudly on the
    execution path where admission must hold.
    """
    try:
        from tldw_chatbook.config import get_cli_setting

        return float(
            get_cli_setting(
                "mcp",
                "tool_call_timeout_seconds",
                _TOOL_CALL_TIMEOUT_SETTING_DEFAULT_SECONDS,
            )
        )
    except Exception:  # noqa: BLE001 -- a deadline knob never gates admission
        logger.debug("MCP request-timeout setting unreadable; using default")
        return _TOOL_CALL_TIMEOUT_SETTING_DEFAULT_SECONDS


def _remaining(deadline: float, message: str) -> float:
    remaining = deadline - _monotonic()
    if remaining <= 0:
        raise MCPClientError(message)
    return remaining


def _bounded_json_copy(
    value: Any,
    *,
    message: str,
    max_bytes: int = MAX_RESULT_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    mapping: bool = False,
) -> Any:
    def validate(item: Any, depth: int, ancestors: set[int]) -> None:
        if depth > max_depth:
            raise ValueError
        if isinstance(item, Mapping):
            if not all(isinstance(key, str) for key in item):
                raise ValueError
            identity = id(item)
            if identity in ancestors:
                raise ValueError
            ancestors.add(identity)
            try:
                for child in item.values():
                    validate(child, depth + 1, ancestors)
            finally:
                ancestors.remove(identity)
            return
        if isinstance(item, list):
            identity = id(item)
            if identity in ancestors:
                raise ValueError
            ancestors.add(identity)
            try:
                for child in item:
                    validate(child, depth + 1, ancestors)
            finally:
                ancestors.remove(identity)
            return
        if item is None or isinstance(item, (str, bool, int)):
            return
        if isinstance(item, float) and math.isfinite(item):
            return
        raise ValueError

    try:
        if mapping and not isinstance(value, Mapping):
            raise ValueError
        validate(value, 1, set())
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(encoded) > max_bytes:
            raise ValueError
        return json.loads(encoded)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise MCPClientError(message) from None


def _required_string(
    payload: Mapping[str, Any],
    key: str,
    *,
    maximum: int = MAX_DESCRIPTOR_STRING_LENGTH,
) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise ValueError
    return value


def _optional_string(
    payload: Mapping[str, Any],
    key: str,
    default: str = "",
    *,
    maximum: int = MAX_DESCRIPTOR_STRING_LENGTH,
) -> str:
    value = payload.get(key, default)
    if not isinstance(value, str) or len(value) > maximum:
        raise ValueError
    return value


def _descriptor_name(payload: Mapping[str, Any]) -> str:
    name = payload.get("name")
    if not isinstance(name, str):
        raise ValueError
    return name


def _resource_uri(payload: Mapping[str, Any]) -> str:
    uri = _required_string(payload, "uri", maximum=MAX_RESOURCE_URI_LENGTH)
    if any(character.isspace() or ord(character) < 32 for character in uri):
        raise ValueError
    try:
        parsed = urlsplit(uri)
        parsed.port
    except ValueError:
        raise ValueError from None
    if _URI_SCHEME_PATTERN.fullmatch(parsed.scheme) is None:
        raise ValueError
    if parsed.scheme.lower() in {"http", "https"} and not parsed.hostname:
        raise ValueError
    if parsed.username is not None or parsed.password is not None:
        raise ValueError
    return uri


def _annotations(payload: Mapping[str, Any], *, tool: bool = False) -> Dict[str, Any]:
    annotations = _bounded_json_copy(
        payload.get("annotations", {}),
        message="Invalid MCP catalog items",
        mapping=True,
    )
    audience = annotations.get("audience")
    if audience is not None and (
        not isinstance(audience, list)
        or not all(role in {"user", "assistant"} for role in audience)
    ):
        raise ValueError
    priority = annotations.get("priority")
    if priority is not None and (
        isinstance(priority, bool)
        or not isinstance(priority, (int, float))
        or not 0 <= priority <= 1
    ):
        raise ValueError
    if "lastModified" in annotations and not isinstance(
        annotations["lastModified"], str
    ):
        raise ValueError
    if tool:
        if "title" in annotations:
            _optional_string(annotations, "title")
        for field in (
            "readOnlyHint",
            "destructiveHint",
            "idempotentHint",
            "openWorldHint",
        ):
            if field in annotations and not isinstance(annotations[field], bool):
                raise ValueError
    return annotations


def _copy_resource_metadata(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    return _bounded_json_copy(
        value,
        message="Invalid MCP resource metadata",
        mapping=True,
    )


def _tool_from_payload(payload: Dict[str, Any]) -> SimpleNamespace:
    if not isinstance(payload, Mapping):
        raise ValueError
    input_schema = _bounded_json_copy(
        payload.get("inputSchema"),
        message="Invalid MCP catalog items",
        max_bytes=MAX_SCHEMA_BYTES,
        max_depth=MAX_SCHEMA_DEPTH,
        mapping=True,
    )
    if input_schema.get("type") != "object":
        raise ValueError
    return SimpleNamespace(
        name=_descriptor_name(payload),
        description=_optional_string(payload, "description"),
        inputSchema=input_schema,
        annotations=_annotations(payload, tool=True),
    )


def _resource_from_payload(payload: Dict[str, Any]) -> SimpleNamespace:
    if not isinstance(payload, Mapping):
        raise ValueError
    size = payload.get("size")
    if size is not None and (
        isinstance(size, bool) or not isinstance(size, int) or size < 0
    ):
        raise ValueError
    return SimpleNamespace(
        uri=_resource_uri(payload),
        name=_required_string(payload, "name", maximum=MAX_RESOURCE_NAME_LENGTH),
        description=_optional_string(payload, "description"),
        mimeType=(
            _required_string(payload, "mimeType", maximum=MAX_MIME_TYPE_LENGTH)
            if "mimeType" in payload
            else "text/plain"
        ),
        annotations=_annotations(payload),
        size=size,
    )


def _prompt_argument_from_payload(payload: Dict[str, Any]) -> SimpleNamespace:
    if not isinstance(payload, Mapping):
        raise ValueError
    required = payload.get("required", False)
    if not isinstance(required, bool):
        raise ValueError
    return SimpleNamespace(
        name=_required_string(payload, "name", maximum=MAX_DESCRIPTOR_NAME_LENGTH),
        description=_optional_string(payload, "description"),
        required=required,
    )


def _prompt_from_payload(payload: Dict[str, Any]) -> SimpleNamespace:
    if not isinstance(payload, Mapping):
        raise ValueError
    arguments = payload.get("arguments", [])
    if not isinstance(arguments, list):
        raise ValueError
    converted_arguments = [_prompt_argument_from_payload(arg) for arg in arguments]
    argument_names = [argument.name for argument in converted_arguments]
    if len(argument_names) != len(set(argument_names)):
        raise ValueError
    return SimpleNamespace(
        name=_descriptor_name(payload),
        description=_optional_string(payload, "description"),
        arguments=converted_arguments,
        annotations=_annotations(payload),
    )


def _resource_content_from_payload(payload: Dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        uri=payload.get("uri", ""),
        mimeType=payload.get("mimeType", "text/plain"),
        text=payload.get("text", ""),
        blob=payload.get("blob"),
    )


def _prompt_message_from_payload(payload: Dict[str, Any]) -> SimpleNamespace:
    content = payload.get("content", {}) or {}
    if isinstance(content, dict):
        content_value = SimpleNamespace(
            type=content.get("type", "text"),
            text=content.get("text", ""),
        )
    else:
        content_value = content

    return SimpleNamespace(
        role=payload.get("role", "user"),
        content=content_value,
    )


class _JSONRPCError(RuntimeError):
    def __init__(self, error: Dict[str, Any]):
        self.error = error
        super().__init__("MCP JSON-RPC error")


class _StdioJSONRPCConnection:
    client_name = "tldw_chatbook_client"
    _allow_negotiation = False

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        *,
        client_name: str,
        request_timeout_seconds: float = _REQUEST_TIMEOUT_SECONDS,
        on_transport_failure: Optional[Callable[[], Awaitable[None]]] = None,
        server_request_dispatcher: Optional[
            Callable[[str, Dict[str, Any]], Awaitable[Any]]
        ] = None,
    ) -> None:
        self._producer_lifetime = ProducerLifetime()
        self.process = process
        self.client_name = client_name
        self.request_timeout_seconds = request_timeout_seconds
        self.server_info: Dict[str, Any] = {}
        self.server_capabilities: Dict[str, Any] = {}
        self.protocol_version = ""
        from .protocol_profiles import protocol_profile

        self.profile = protocol_profile(_MCP_PROTOCOL_VERSION)

        self._request_ids = count(1)
        self._pending_requests: Dict[int, asyncio.Future[Dict[str, Any]]] = {}
        self._progress_observers: dict[str, tuple[Callable, float]] = {}
        self._progress_tokens: dict[int, str] = {}
        # TASK-26029/lane-6 I2: in-flight server-request handler tasks, run
        # off the read loop so a slow completion can't stall frame draining.
        self._dispatch_tasks: set[asyncio.Task[None]] = set()
        self._server_request_tasks: dict[int | str, asyncio.Task[None]] = {}
        self._write_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._reader_unavailable = False
        self._cleanup_complete = False
        self._on_transport_failure = on_transport_failure
        # TASK-26029: optional handler for server-initiated sampling/elicitation
        # requests. When None, such requests get method-not-found as before.
        self._server_request_dispatcher = server_request_dispatcher
        self._transport_cleanup_task: Optional[asyncio.Task[None]] = None
        # These streams and their server-initiated requests outlive the call
        # that opened the session. They cannot inherit its native admission.
        with tool_worker_isolation():
            self._read_task = asyncio.create_task(self._read_loop())
            self._stderr_task = (
                asyncio.create_task(self._stderr_loop())
                if getattr(process, "stderr", None) is not None
                else None
            )

    async def initialize(self) -> Dict[str, Any]:
        from .protocol_profiles import protocol_profile

        if self.profile.modern:
            try:
                result = await self.request("server/discover", {})
            except _JSONRPCError as exc:
                if exc.error.get("code") == -32022:
                    raise MCPClientError("mcp_protocol_unsupported") from None
                raise
            supported = result.get("supportedVersions")
            if not isinstance(supported, list) or self.profile.version not in supported:
                raise MCPClientError("mcp_protocol_unsupported")
        else:
            result = await self.request(
                "initialize",
                {
                    "protocolVersion": self.profile.version,
                    "capabilities": {},
                    "clientInfo": {"name": self.client_name, "version": "1.0.0"},
                },
            )
            offered = result.get("protocolVersion")
            try:
                selected = protocol_profile(offered)
            except (TypeError, ValueError):
                raise MCPClientError(
                    "mcp_protocol_unsupported"
                    if self._allow_negotiation
                    else "Unexpected MCP protocol version"
                ) from None
            if selected.modern or (
                not self._allow_negotiation and offered != self.profile.version
            ):
                raise MCPClientError(
                    "mcp_protocol_unsupported"
                    if self._allow_negotiation
                    else "Unexpected MCP protocol version"
                )
            self.profile = selected
        self.protocol_version = self.profile.version
        self.server_capabilities = _bounded_json_copy(
            result.get("capabilities"),
            message="Invalid MCP initialization metadata",
            mapping=True,
        )
        self.server_info = _bounded_json_copy(
            result.get("serverInfo", {}),
            message="Invalid MCP initialization metadata",
            mapping=True,
        )
        if not self.profile.modern:
            await self.notify("notifications/initialized")
        return result

    async def list_tools(self) -> SimpleNamespace:
        return SimpleNamespace(
            tools=await self._collect_catalog("tools/list", "tools", _tool_from_payload)
        )

    async def list_resources(self) -> SimpleNamespace:
        return SimpleNamespace(
            resources=await self._collect_catalog(
                "resources/list", "resources", _resource_from_payload
            )
        )

    async def list_prompts(self) -> SimpleNamespace:
        return SimpleNamespace(
            prompts=await self._collect_catalog(
                "prompts/list", "prompts", _prompt_from_payload
            )
        )

    async def _collect_catalog(
        self,
        method: str,
        item_key: str,
        converter: Callable[[Dict[str, Any]], SimpleNamespace],
    ) -> List[SimpleNamespace]:
        collected: List[SimpleNamespace] = []
        seen_cursors: set[str] = set()
        params: Dict[str, Any] = {}
        deadline = _monotonic() + CATALOG_TIMEOUT_SECONDS

        for page_number in range(1, MAX_CATALOG_PAGES + 1):
            result = await self.request(
                method,
                params,
                timeout_seconds=_remaining(deadline, "MCP catalog deadline exceeded"),
            )
            page_items = result.get(item_key)
            if not isinstance(page_items, list):
                raise MCPClientError("Invalid MCP catalog items")

            cursor = result.get("nextCursor")
            if cursor is not None:
                if not isinstance(cursor, str) or (
                    not cursor and not self.profile.modern
                ):
                    raise MCPClientError("Invalid MCP catalog cursor")
                if cursor in seen_cursors:
                    raise MCPClientError("Repeated MCP catalog cursor")

            if len(collected) + len(page_items) > MAX_CATALOG_ITEMS:
                raise MCPClientError("MCP catalog item limit exceeded")
            if cursor is not None and page_number == MAX_CATALOG_PAGES:
                raise MCPClientError("MCP catalog page limit exceeded")

            try:
                converted = [converter(item) for item in page_items]
            except Exception:
                raise MCPClientError("Invalid MCP catalog items") from None
            collected.extend(converted)

            if cursor is None:
                return collected
            seen_cursors.add(cursor)
            params = {"cursor": cursor}

        raise MCPClientError("MCP catalog page limit exceeded")

    @tool_guarded
    @producer_call
    async def call_tool(
        self, tool_name: str, arguments: Dict[str, Any]
    ) -> MCPToolResult:
        """Call a tool with ephemeral progress and exact typed dispatch evidence.

        Args:
            tool_name: Server tool to invoke.
            arguments: Arguments sent in the tools/call request.

        Returns:
            Validated typed result or a fixed transport failure; raw server bodies
            never enter diagnostics. Progress remains request-local display only.
        """
        observation = current_dispatch()
        from tldw_chatbook.Agents.tool_output import current_tool_output_sink

        sink = current_tool_output_sink()
        params = {"name": tool_name, "arguments": arguments}
        token = uuid4().hex if sink is not None else None
        observers = getattr(self, "_progress_observers", None)
        if observers is None:
            observers = self._progress_observers = {}
        if token is not None:
            params["_meta"] = {"progressToken": token}
            observers[token] = (sink, float("-inf"))
        from .tool_dispatch import ToolDispatchRefused

        try:
            raw = await self.request(
                "tools/call",
                params,
                _dispatch=observation,
            )
            if self.profile.modern and raw.get("resultType", "complete") != "complete":
                raise ValueError("mcp_capability_unsupported")
            result = parse_tool_result(raw)
        except _JSONRPCError:
            observation.state = "settled"
            return transport_failure("mcp_rpc_error", observation)
        except ToolDispatchRefused:
            return transport_failure("mcp_tool_authority_revoked", observation)
        except ValueError:
            return transport_failure("mcp_result_invalid", observation)
        except TimeoutError:
            # TASK-38582: a wire deadline with a live transport is a bounded
            # refuse (same kind the control plane's outer timeout reports),
            # never a transport failure -- the session stays connected. The
            # dispatch observation keeps its "uncertain" state: the request
            # was sent, so the server may still have executed the tool.
            return transport_failure("mcp_tool_timeout", observation)
        except Exception:  # noqa: BLE001 -- sanitized transport boundary
            return transport_failure("mcp_transport_unavailable", observation)
        finally:
            if token is not None:
                observers.pop(token, None)
        observation.state = "settled"
        result._dispatch_state = observation.state
        return result

    @guarded
    @producer_call
    async def read_resource(self, resource_uri: str) -> SimpleNamespace:
        result = await self.request(
            "resources/read",
            {
                "uri": resource_uri,
            },
        )
        return SimpleNamespace(
            contents=[
                _resource_content_from_payload(item)
                for item in result.get("contents", [])
            ],
            _meta=_copy_resource_metadata(result.get("_meta")),
        )

    @guarded
    @producer_call
    async def get_prompt(
        self,
        prompt_name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> SimpleNamespace:
        params: Dict[str, Any] = {"name": prompt_name}
        if arguments:
            params["arguments"] = arguments
        result = await self.request("prompts/get", params)
        return SimpleNamespace(
            messages=[
                _prompt_message_from_payload(message)
                for message in result.get("messages", [])
            ]
        )

    @guarded
    @producer_call
    async def request(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        timeout_seconds: Optional[float] = None,
        _dispatch: MCPDispatchObservation | None = None,
    ) -> Dict[str, Any]:
        if self._reader_unavailable or self._cleanup_complete:
            raise RuntimeError("Connection is closed")

        request_id = next(self._request_ids)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Dict[str, Any]] = loop.create_future()
        future.add_done_callback(
            lambda done: None if done.cancelled() else done.exception()
        )
        self._pending_requests[request_id] = future
        metadata = params.get("_meta", {}) if params is not None else {}
        token = metadata.get("progressToken") if isinstance(metadata, dict) else None
        progress_tokens = getattr(self, "_progress_tokens", None)
        if progress_tokens is None:
            progress_tokens = self._progress_tokens = {}
        if isinstance(token, str) and token in getattr(self, "_progress_observers", {}):
            progress_tokens[request_id] = token

        sent = False
        retained = False
        observation = _dispatch if _dispatch is not None else MCPDispatchObservation()
        timeout = self.request_timeout_seconds if timeout_seconds is None else timeout_seconds
        try:
            async with asyncio.timeout(timeout):
                await self._send_message(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "method": method,
                        "params": self.profile.params(params or {}, self.client_name),
                    },
                    _dispatch=observation,
                )
                sent = True
                return await asyncio.shield(future)
        except _JSONRPCError:
            # A valid server error completes this request like a result.
            raise
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            if not sent:
                # A cancelled lock acquisition wrote nothing. Once stdin.write
                # started, an interrupted drain leaves delivery uncertain.
                if observation.state == "uncertain":
                    await self._settle_failed_request()
                if isinstance(exc, TimeoutError):
                    raise TimeoutError(f"Timed out sending MCP request '{method}'") from exc
                raise
            shared = sent and self._shared_owned_request()
            if sent and method != "initialize" and self.process.stdin is not None:
                try:
                    async with asyncio.timeout(1.0):
                        await self.notify(
                            "notifications/cancelled", {"requestId": request_id}
                        )
                except (Exception, asyncio.CancelledError):  # noqa: BLE001
                    logger.debug("MCP cancellation notification could not be sent")
            if shared:
                return await self._retain_shared_request(future)
            if isinstance(exc, asyncio.TimeoutError) and self._deadline_transport_healthy():
                # TASK-38582: a deadline with a provably live transport fails
                # only THIS request; teardown is reserved for transport
                # uncertainty (reader dead, write errors).
                retained = self._retain_until_settled(future)
                raise TimeoutError(
                    f"Timed out waiting for MCP response to '{method}'"
                ) from exc
            await self._settle_failed_request()
            if isinstance(exc, asyncio.TimeoutError):
                raise TimeoutError(f"Timed out waiting for MCP response to '{method}'") from exc
            raise
        except (OSError, RuntimeError, ValueError):
            # TASK-38611: only requests that actually reached the wire may
            # settle/teardown. Failures before the send completed (profile
            # params validation, the embedded-newline guard, an already
            # closed connection) leave the transport's health untouched, so
            # the session stays up for the next request.
            if sent or observation.state == "uncertain":
                await self._settle_failed_request()
            raise
        finally:
            if not retained:
                self._pending_requests.pop(request_id, None)
                if not future.done():
                    future.cancel()
            completed_token = progress_tokens.pop(request_id, None)
            if completed_token is not None:
                self._progress_observers.pop(completed_token, None)

    def _retain_until_settled(self, future) -> bool:
        """Keep a timed-out request admitted until the server settles it.

        TASK-43105: after a TASK-38582 deadline the server may still be
        running the request, so a recovery maintenance must not start yet.
        The request stays pending; its late reply releases the hold, or the
        connection's end once the child has actually exited. A deadline never
        stops the server.
        """
        lease = retain_admission()
        if lease is None:
            return False

        async def hold() -> None:
            try:
                await asyncio.wait((future,))
                if self._reader_unavailable:
                    # Like the app's own maintenance, wait for actual exit,
                    # however long; no caller waits on this.
                    await self.process.wait()
            finally:
                lease.close()

        holds = getattr(self, "_retained_requests", None)
        if holds is None:
            holds = self._retained_requests = set()
        task = asyncio.create_task(hold())
        holds.add(task)
        task.add_done_callback(holds.discard)
        return True

    def _deadline_transport_healthy(self) -> bool:
        """Prove the transport is alive before keeping it after a deadline.

        TASK-38582: a request deadline alone must not tear the session down.
        Only positive liveness counts: the reader is still up, cleanup has not
        started, the child has not exited, and its stdin is still writable.
        Anything less certain keeps the teardown path (transport uncertainty).
        """
        if self._reader_unavailable or self._cleanup_complete:
            return False
        process = getattr(self, "process", None)
        if process is None or process.returncode is not None:
            return False
        stdin = getattr(process, "stdin", None)
        if stdin is None:
            return False
        is_closing = getattr(stdin, "is_closing", None)
        return not callable(is_closing) or not is_closing()

    def _shared_owned_request(self) -> bool:
        """Only the exact host-owned request may preserve another scope's peer."""
        from .connection_ownership import owned_invocation

        context = owned_invocation.get()
        if context is None:
            return False
        owner = context.ownership
        identity = owner._owner_id(context.snapshot)
        task = asyncio.current_task()
        with owner._lock:
            return any(
                connection.session is self
                and connection.key.session_isolation == "request_independent"
                and connection.owners - {identity}
                and any(
                    request.task is task and request.dispatched
                    for request in connection.requests.values()
                )
                for connection in owner.connections.values()
            )

    async def _retain_shared_request(self, future) -> dict[str, Any]:
        """Keep native/source custody until the original reply or child exit."""
        while True:
            try:
                return await asyncio.shield(future)
            except _JSONRPCError:
                raise
            except asyncio.CancelledError:
                if future.cancelled():
                    break
            except Exception:  # noqa: BLE001 -- transport failure is not exit
                break
        exit_deadline: float | None = None
        while self.process.returncode is None:
            # TASK-38611: bound the custody wait. An unreapable child must
            # surface the transport failure instead of hanging the caller.
            if exit_deadline is None:
                exit_deadline = _monotonic() + _SETTLE_EXIT_GRACE_SECONDS
            elif _monotonic() >= exit_deadline:
                logger.warning(
                    "MCP subprocess did not exit within {}s of a failed"
                    " shared request; giving up the custody wait",
                    _SETTLE_EXIT_GRACE_SECONDS,
                )
                break
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                pass
        raise RuntimeError("MCP transport unavailable")

    async def _settle_failed_request(self) -> None:
        """Keep each interrupted request admitted until its child has exited.

        Pending-future failure and cancelled callers do not settle native work.
        Reuse existing teardown once for concurrent requests. If termination
        fails, wait for actual exit rather than release their source leases --
        but only up to ``_SETTLE_EXIT_GRACE_SECONDS`` past teardown: an
        unreapable child returns control to the caller with the ORIGINAL
        failure instead of hanging (TASK-38611; the call_tool contract says
        settlement never waits unbounded).
        """
        process = getattr(self, "process", None)
        if process is None:
            return
        settlement = getattr(self, "_request_settlement", None)
        if settlement is None:
            self._reader_unavailable = True

            async def stop_and_settle() -> None:
                try:
                    cleanup = getattr(self, "_on_transport_failure", None)
                    if cleanup is not None:
                        await cleanup()
                    else:
                        await self.close()
                finally:
                    # asyncio's child watcher sets returncode on actual exit.
                    # Teardown can fail or lose its waiter; neither is exit.
                    exit_deadline: float | None = None
                    while process.returncode is None:
                        if exit_deadline is None:
                            exit_deadline = (
                                _monotonic() + _SETTLE_EXIT_GRACE_SECONDS
                            )
                        elif _monotonic() >= exit_deadline:
                            logger.warning(
                                "MCP subprocess did not exit within {}s of"
                                " settlement teardown; leaving it to the OS",
                                _SETTLE_EXIT_GRACE_SECONDS,
                            )
                            return
                        await asyncio.sleep(0.05)

            settlement = asyncio.create_task(stop_and_settle())
            self._request_settlement = settlement
        cancelled = False
        exit_deadline: float | None = None
        while not settlement.done() or process.returncode is None:
            try:
                if settlement.done():
                    # Normal loop shutdown can cancel settlement itself. Each
                    # request still owns its leases until the child exits.
                    if process.returncode is None:
                        # TASK-38611: the settlement finished (or failed) and
                        # the child still has not exited -- bound that wait.
                        if exit_deadline is None:
                            exit_deadline = (
                                _monotonic() + _SETTLE_EXIT_GRACE_SECONDS
                            )
                        elif _monotonic() >= exit_deadline:
                            logger.warning(
                                "MCP subprocess never reported exit after"
                                " settlement; returning the original failure",
                            )
                            break
                    await asyncio.sleep(0.05)
                else:
                    await asyncio.shield(settlement)
            except asyncio.CancelledError:
                cancelled = True
            except (OSError, RuntimeError):
                # A failed settlement cannot release a live native child.
                if process.returncode is not None:
                    break
        try:
            settlement.result()
        except asyncio.CancelledError:
            cancelled = True
        except (OSError, RuntimeError):
            # Preserve the original timeout/transport error after settlement.
            if cancelled:
                raise asyncio.CancelledError from None
            return
        if cancelled:
            raise asyncio.CancelledError

    @producer_call
    async def notify(
        self, method: str, params: Optional[Dict[str, Any]] = None
    ) -> None:
        await self._send_message(
            {
                "jsonrpc": "2.0",
                "method": method,
                **({"params": params} if params else {}),
            }
        )

    async def close(self) -> None:
        close_lock = getattr(self, "_close_lock", None)
        if close_lock is None:
            close_lock = self._close_lock = asyncio.Lock()
        async with close_lock:
            if self._cleanup_complete:
                return

            self._reader_unavailable = True
            self._fail_pending_requests(RuntimeError("MCP connection closed"))

            stdin = getattr(self.process, "stdin", None)
            if stdin is not None:
                try:
                    stdin.close()
                except Exception:
                    logger.warning("Failed to close MCP subprocess stdin")
                wait_closed = getattr(stdin, "wait_closed", None)
                if callable(wait_closed):
                    try:
                        await wait_closed()
                    except Exception:
                        logger.warning(
                            "Failed to wait for MCP subprocess stdin closure"
                        )

            if self.process.returncode is None:
                should_kill = False
                try:
                    self.process.terminate()
                except ProcessLookupError:
                    logger.debug("MCP subprocess exited before termination cleanup")
                except Exception:
                    logger.warning("Failed to terminate MCP subprocess cleanly")
                    should_kill = True

                if not should_kill:
                    try:
                        await asyncio.wait_for(
                            self.process.wait(), timeout=_TERMINATE_TIMEOUT_SECONDS
                        )
                    except asyncio.TimeoutError:
                        should_kill = True
                    except Exception:
                        logger.warning("Failed to wait for MCP subprocess termination")
                        should_kill = True

                if should_kill:
                    try:
                        self.process.kill()
                    except ProcessLookupError:
                        logger.debug("MCP subprocess exited before kill cleanup")
                    except Exception:
                        logger.warning("Failed to kill MCP subprocess cleanly")
                    else:
                        try:
                            await asyncio.wait_for(
                                self.process.wait(),
                                timeout=_TERMINATE_TIMEOUT_SECONDS,
                            )
                        except asyncio.TimeoutError:
                            logger.warning(
                                "Timed out reaping MCP subprocess after kill"
                            )
                        except Exception:
                            logger.warning("Failed to reap MCP subprocess after kill")

            current_task = asyncio.current_task()
            # getattr: helper-constructed doubles bypass __init__ (like the
            # _transport_cleanup_task access elsewhere).
            for dispatch_task in list(getattr(self, "_dispatch_tasks", ()) or ()):
                dispatch_task.cancel()
            dispatch_set = getattr(self, "_dispatch_tasks", None)
            if dispatch_set is not None:
                dispatch_set.clear()
            getattr(self, "_server_request_tasks", {}).clear()
            for task in (self._read_task, self._stderr_task):
                if task is None or task is current_task:
                    continue
                if task.done():
                    try:
                        await task
                    except asyncio.CancelledError:
                        logger.debug("MCP transport task was already cancelled")
                    except Exception:
                        logger.warning("MCP transport task failed before cleanup")
                    continue
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    logger.debug("MCP transport task cancelled during cleanup")
                except Exception:
                    logger.warning("MCP transport task failed during cleanup")

            self._cleanup_complete = self.process.returncode is not None

    async def _send_message(
        self,
        payload: Dict[str, Any],
        *,
        _dispatch: MCPDispatchObservation | None = None,
    ) -> None:
        stdin = getattr(self.process, "stdin", None)
        if stdin is None:
            raise RuntimeError("MCP subprocess stdin is unavailable")

        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if "\n" in serialized:
            raise ValueError("MCP JSON-RPC messages must not contain embedded newlines")

        encoded = serialized.encode("utf-8") + b"\n"
        async with self._write_lock:
            if _dispatch is not None:
                from .tool_dispatch import require_tool_dispatch

                await require_tool_dispatch(_dispatch)
            if self._reader_unavailable or self._cleanup_complete:
                raise RuntimeError("MCP connection closed")
            if _dispatch is not None:
                _dispatch.state = "uncertain"
            stdin.write(encoded)
            drain = getattr(stdin, "drain", None)
            if callable(drain):
                await drain()

    async def _read_loop(self) -> None:
        stdout = getattr(self.process, "stdout", None)
        if stdout is None:
            self._mark_reader_unavailable()
            return

        try:
            while True:
                line = await stdout.readline()
                if not line:
                    self._mark_reader_unavailable()
                    return
                if len(line) > MAX_OUTPUT_LINE_BYTES:
                    raise ValueError

                decoded_line = line.decode("utf-8").rstrip("\r\n")
                if not decoded_line:
                    continue

                payload = decode_protocol_frame(line)
                await self._handle_incoming_payload(payload)
        except asyncio.CancelledError:
            raise
        except Exception:
            self._mark_reader_unavailable()

    def _mark_reader_unavailable(self) -> None:
        self._reader_unavailable = True
        self._fail_pending_requests(RuntimeError("MCP transport unavailable"))
        logger.warning("MCP transport unavailable")
        cleanup_handler = getattr(self, "_on_transport_failure", None)
        cleanup_task = getattr(self, "_transport_cleanup_task", None)
        if cleanup_handler is not None and cleanup_task is None:
            self._transport_cleanup_task = asyncio.create_task(
                self._run_transport_failure_cleanup()
            )

    async def _run_transport_failure_cleanup(self) -> None:
        current_task = asyncio.current_task()
        try:
            await asyncio.sleep(0)
            cleanup_handler = self._on_transport_failure
            if cleanup_handler is not None:
                await cleanup_handler()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("MCP transport cleanup failed")
        finally:
            if self._transport_cleanup_task is current_task:
                self._transport_cleanup_task = None

    async def _stderr_loop(self) -> None:
        stderr = getattr(self.process, "stderr", None)
        if stderr is None:
            return

        try:
            while True:
                line = await stderr.readline()
                if not line:
                    break
                message = line.decode("utf-8", errors="replace").rstrip("\r\n")
                if message:
                    logger.debug("MCP server stderr: {}", message)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.opt(exception=True).debug("MCP stderr reader exited with error")

    async def _handle_incoming_payload(self, payload: Any) -> None:
        if isinstance(payload, list):
            if not self.profile.batches or not payload:
                raise MCPClientError("mcp_protocol_invalid")
            for item in payload:
                await self._handle_incoming_payload(item)
            return

        if not isinstance(payload, dict):
            logger.debug("Ignoring unexpected MCP payload")
            return

        if "method" in payload and "id" in payload:
            await self._handle_server_request(payload)
            return

        if "method" in payload:
            if payload["method"] == "notifications/progress":
                self._handle_progress(payload.get("params"))
                return
            if payload["method"] == "notifications/cancelled":
                self._handle_server_cancellation(payload.get("params"))
                return
            logger.debug("Ignoring MCP server notification")
            return

        if "id" in payload:
            self._handle_response(payload)
            return

        logger.debug("Ignoring unrecognized MCP payload")

    def _handle_server_cancellation(self, params: object) -> None:
        """Cancel only the referenced inbound server request, without replying.

        Args:
            params: Untrusted cancellation notification parameters.
        """
        if not isinstance(params, dict):
            return
        request_id = params.get("requestId")
        # bool/float IDs must not alias integer IDs; arrays/objects cannot be
        # dictionary keys. Opposite-direction requests use _pending_requests.
        if type(request_id) not in (int, str):
            return
        task = getattr(self, "_server_request_tasks", {}).get(request_id)
        if task is not None and not task.done():
            task.cancel()

    def _handle_progress(self, params: object) -> None:
        """Deliver valid progress only to its still-active request observer."""
        observers = getattr(self, "_progress_observers", {})
        if not observers:
            return
        from pydantic import ValidationError

        from tldw_chatbook.Agents.tool_output import MAX_TOOL_OUTPUT_CHARS
        from tldw_chatbook.Utils.input_validation import MCPProgressInput

        try:
            progress_input = MCPProgressInput.model_validate(params)
        except ValidationError:
            # Validator errors can contain server text; silently ignore them.
            return
        token = progress_input.progress_token
        observer = observers.get(token)
        progress, total = progress_input.progress, progress_input.total
        if observer is None or progress <= observer[1]:
            return
        observers[token] = (observer[0], progress)
        text = f"{progress:g}" + (f" / {total:g}" if total is not None else "")
        if progress_input.message:
            text += " — " + progress_input.message[:MAX_TOOL_OUTPUT_CHARS]
        try:
            observer[0]("progress", text)
        except Exception:  # noqa: BLE001, S110 — best-effort display, no body logging
            pass  # optional display must never settle or fail a request

    async def _handle_server_request(self, payload: Dict[str, Any]) -> None:
        request_id = payload.get("id")
        method = payload.get("method")

        if method == "ping":
            await self._send_message(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {},
                }
            )
            return

        # TASK-26029: sampling/elicitation via the injected dispatcher. A
        # dispatcher returns either a result mapping or a JsonRpcError; any
        # exception becomes an internal-error response so the server never
        # hangs waiting on a reply.
        dispatcher = self._server_request_dispatcher
        if dispatcher is not None:
            request_tasks = getattr(self, "_server_request_tasks", None)
            if request_tasks is None:
                request_tasks = {}
                self._server_request_tasks = request_tasks
            valid_id = type(request_id) in (int, str)
            if valid_id:
                previous = request_tasks.get(request_id)
                if previous is not None and not previous.done():
                    return  # a duplicate must not orphan the original owner
            params = payload.get("params")
            if not isinstance(params, dict):
                params = {}
            # lane-6 review I2: a sampling completion can take seconds; run the
            # handler as a tracked task so `_read_loop` keeps draining other
            # frames (incl. this client's own in-flight request responses)
            # instead of head-of-line blocking on it.
            task = asyncio.create_task(
                self._run_server_request_dispatch(
                    request_id, method, params, dispatcher
                )
            )
            dispatch_tasks = getattr(self, "_dispatch_tasks", None)
            if dispatch_tasks is None:
                dispatch_tasks = set()
                self._dispatch_tasks = dispatch_tasks
            dispatch_tasks.add(task)
            if valid_id:
                request_tasks[request_id] = task

            def forget_dispatch(done: asyncio.Task[None]) -> None:
                """Release a finished task without deleting a reused ID's owner.

                Args:
                    done: Completed or cancelled inbound dispatch task.
                """
                dispatch_tasks.discard(done)
                if valid_id and request_tasks.get(request_id) is done:
                    request_tasks.pop(request_id, None)

            task.add_done_callback(forget_dispatch)
            return

        await self._send_message(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": -32601,
                    "message": f"Method not found: {method}",
                },
            }
        )

    async def _run_server_request_dispatch(
        self,
        request_id: Any,
        method: str,
        params: Dict[str, Any],
        dispatcher: "Callable[[str, Dict[str, Any]], Awaitable[Any]]",
    ) -> None:
        """Run one server-initiated request handler and reply (lane-6 I2).

        Runs off the read loop as its own task. A dispatcher returns either a
        result mapping or a JsonRpcError; any exception becomes an internal
        -32603 reply so the server never hangs. Its own reply write is
        serialized by ``_send_message``'s write lock.
        """
        try:
            try:
                outcome = await dispatcher(method, params)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - must always reply
                logger.opt(exception=True).warning(
                    "MCP server request handler failed for {}", method
                )
                await self._send_message(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32603, "message": f"Internal error: {exc}"},
                    }
                )
                return
            error_payload = getattr(outcome, "to_payload", None)
            if error_payload is not None and hasattr(outcome, "code"):
                await self._send_message(
                    {"jsonrpc": "2.0", "id": request_id, "error": outcome.to_payload()}
                )
            else:
                await self._send_message(
                    {"jsonrpc": "2.0", "id": request_id, "result": outcome}
                )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a dead transport must not raise here
            logger.debug("MCP could not reply to server request {}", method)

    def _handle_response(self, payload: Dict[str, Any]) -> None:
        request_id = payload.get("id")
        if isinstance(request_id, bool) or not isinstance(request_id, int):
            logger.debug("Ignoring MCP response with invalid id")
            return

        token = getattr(self, "_progress_tokens", {}).pop(request_id, None)
        if token is not None:
            self._progress_observers.pop(token, None)
        future = self._pending_requests.pop(request_id, None)
        if future is None:
            logger.debug("Ignoring MCP response for unknown request id: {}", request_id)
            return

        if future.done():
            return

        if "error" in payload:
            error = payload["error"]
            if (
                "result" in payload
                or not isinstance(error, dict)
                or type(error.get("code")) is not int
                or not isinstance(error.get("message"), str)
            ):
                future.set_exception(MCPClientError("Invalid MCP response"))
                return
            future.set_exception(_JSONRPCError(error))
            return
        result = payload.get("result")
        if not isinstance(result, dict):
            future.set_exception(MCPClientError("Invalid MCP response"))
            return
        # Preserve the raw reader's exact result span, not a lossy dict copy.
        future.set_result(result)

    def _fail_pending_requests(self, exc: Exception) -> None:
        getattr(self, "_progress_observers", {}).clear()
        getattr(self, "_progress_tokens", {}).clear()
        for request_id, future in list(self._pending_requests.items()):
            self._pending_requests.pop(request_id, None)
            if future.done():
                continue
            future.set_exception(exc)


class _PendingConnection:
    """Private ownership of a spawned child until publication or reap."""

    def __init__(self, process: Any) -> None:
        self.process = process
        self.session: Optional[_StdioJSONRPCConnection] = None
        self.server: Dict[str, Any] = {}


class MCPClient:
    """MCP Client for connecting to external MCP servers."""

    def _maintenance_close_admission(self):
        """Fence new calls before lower storage admission closes."""
        self._producer_lifetime.close()

    @staticmethod
    def _maintenance_session_owned(session):
        """Qualify only our concrete subprocess or HTTP resource owners."""
        import httpx

        from .streamable_http import StreamableHTTPConnection

        if type(session) is _StdioJSONRPCConnection:
            return type(session.process) is asyncio.subprocess.Process
        return (
            type(session) is StreamableHTTPConnection
            and type(session._http) is httpx.AsyncClient
        )

    @staticmethod
    def _maintenance_session_settled(session):
        """Require native exit or completed pool cleanup, never a closed bit alone."""
        if type(session) is _StdioJSONRPCConnection:
            return session.process.returncode is not None
        return (
            MCPClient._maintenance_session_owned(session)
            and session._cleanup_complete
            and session._cleanup_task is not None
            and session._cleanup_task.done()
            and not session._cleanup_task.cancelled()
            and session._cleanup_task.exception() is None
        )

    async def _maintenance_drain(self, deadline):
        """Drain calls, then retire native children or HTTP pools with proof."""
        if not await self._producer_lifetime.drain(deadline):
            return False
        if self._maintenance_sessions is None:
            sessions = tuple(self.sessions.items())
            if (
                self._connect_reservations
                or not self.servers.keys() <= self.sessions.keys()
                or self.sessions.keys() & self._pending_connections.keys()
                or any(not self._maintenance_session_owned(session) for _, session in sessions)
                or any(
                    server_id not in self.servers
                    and not getattr(session, "_closed", False)
                    for server_id, session in sessions
                )
            ):
                return False
            pending = tuple(self._pending_connections.items())
            if any(
                type(owner) is not _PendingConnection
                or (
                    type(owner.process) is not asyncio.subprocess.Process
                    and not (
                        owner.process is None
                        and owner.session is not None
                        and self._maintenance_session_owned(owner.session)
                    )
                )
                or (
                    owner.session is not None
                    and (
                        not self._maintenance_session_owned(owner.session)
                        or getattr(owner.session, "process", None) is not owner.process
                    )
                )
                for _, owner in pending
            ):
                return False
            self._maintenance_sessions = sessions
            self._maintenance_pending = pending
            for _, owner in pending:
                if owner.session is not None:
                    owner.session._producer_lifetime.close()
            for _, session in sessions:
                session._producer_lifetime.close()
        # A failed initialization may retain a native child after the connect
        # call returned. Keep its fence until positive exit; do not kill pending
        # work to obtain capture. Only then retire its retained bookkeeping.
        for _, owner in self._maintenance_pending:
            if owner.process is not None and owner.process.returncode is None:
                return False
            if (
                owner.session is not None
                and not await owner.session._producer_lifetime.drain(deadline)
            ):
                return False
        for _, session in self._maintenance_sessions:
            if not await session._producer_lifetime.drain(deadline):
                return False
        if self._maintenance_cleanup is not None and self._maintenance_cleanup.done():
            try:
                self._maintenance_cleanup.result()
            except (asyncio.CancelledError, OSError, RuntimeError):
                if any(
                    not self._maintenance_session_settled(session)
                    for _, session in self._maintenance_sessions
                ):
                    return False
                # Failed termination remains fenced until actual native exit.
                # Once exit is known, retry bookkeeping with the same handles.
                self._maintenance_cleanup = None
        if self._maintenance_cleanup is None:

            async def cleanup():
                for server_id, session in self._maintenance_sessions:
                    await self._bounded_teardown_connection(server_id, session=session)
                for server_id, owner in self._maintenance_pending:
                    await self._bounded_teardown_connection(server_id, pending=owner)

            self._maintenance_cleanup = asyncio.create_task(cleanup())
        # A cancelled or timed-out maintenance waiter does not cancel teardown.
        while not self._maintenance_cleanup.done():
            remaining = deadline - _monotonic()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(0.01, remaining))
        try:
            self._maintenance_cleanup.result()
        except (asyncio.CancelledError, OSError, RuntimeError):
            return False
        return self._maintenance_children_exited()

    def _maintenance_children_exited(self):
        """Use retained native handles, never empty session maps as exit proof."""
        return (
            self._maintenance_sessions is not None
            and self._maintenance_pending is not None
            and all(
                (
                    owner.process.returncode is not None
                    if owner.process is not None
                    else self._maintenance_session_settled(owner.session)
                )
                for _, owner in self._maintenance_pending
            )
            and all(
                self._maintenance_session_settled(session)
                for _, session in self._maintenance_sessions
            )
            and not self.sessions
            and not self.servers
            and not self._pending_connections
            and not self._connect_reservations
        )

    def _maintenance_resume(self):
        """Reopen ordinary explicit connects; never replay saved definitions."""
        from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

        if self._maintenance_cleanup is not None:
            if not self._maintenance_cleanup.done():
                raise RecoveryRequired("runtime_work_not_settled")
            try:
                self._maintenance_cleanup.result()
            except (asyncio.CancelledError, OSError, RuntimeError):
                raise RecoveryRequired("runtime_work_not_settled") from None
            if not self._maintenance_children_exited():
                raise RecoveryRequired("runtime_work_not_settled")
        elif (
            self._maintenance_sessions is not None
            or self._maintenance_pending is not None
            or self.sessions
            or self.servers
            or self._pending_connections
            or self._connect_reservations
        ):
            raise RecoveryRequired("runtime_work_not_settled")
        self._producer_lifetime.resume()
        self._maintenance_sessions = None
        self._maintenance_pending = None
        self._maintenance_cleanup = None

    def __init__(self, name: str = "tldw_chatbook_client", *, credential_service=None):
        """Initialize the MCP client."""
        self._maintenance_sessions = None
        self._maintenance_pending = None
        self._maintenance_cleanup = None
        self._producer_lifetime = ProducerLifetime()
        self.name = name
        self.credential_service = credential_service
        self.sessions: Dict[str, _StdioJSONRPCConnection] = {}
        self.servers: Dict[str, Dict[str, Any]] = {}
        self.connection_diagnostics: dict[str, str] = {}
        self._pending_connections: Dict[str, _PendingConnection] = {}
        self._connect_reservations: Dict[str, object] = {}
        # TASK-26029: set by the app to enable server-initiated sampling/
        # elicitation; None keeps the method-not-found behavior.
        self._server_request_dispatcher: Optional[
            Callable[[str, Dict[str, Any]], Awaitable[Any]]
        ] = None
        # TASK-27019: preferred over the single dispatcher -- called with the
        # server_id at connect time so policy/budget are PER SERVER.
        self._server_request_dispatcher_factory: Optional[
            Callable[[str], Any]
        ] = None

        logger.info("MCP Client '{}' initialized", name)

    @producer_call
    @client_guard
    async def connect_profile(
        self,
        profile: TransportProfile,
        *,
        observe_connection=None,
        request_timeout_seconds: Optional[float] = None,
    ) -> bool:
        """Connect a validated direct transport through the existing readiness owner."""
        if not isinstance(profile, TransportProfile):
            raise ValueError("mcp_profile_invalid")  # noqa: TRY004
        return await self.connect_to_server(
            profile.profile_id,
            profile.command,
            list(profile.args),
            dict(profile.env) if profile.env is not None else None,
            request_timeout_seconds=request_timeout_seconds,
            _profile=profile,
            _observe_connection=observe_connection,
        )

    @producer_call
    @client_guard
    async def connect_to_server(
        self,
        server_id: str,
        command: str,
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
        *,
        request_timeout_seconds: Optional[float] = None,
        _profile: TransportProfile | None = None,
        _observe_connection=None,
    ) -> bool:
        """Connect to an MCP server via stdio.

        Args:
            server_id: Unique identifier for this server connection
            command: Command to run the server
            args: Optional command arguments
            env: Optional environment variables
            request_timeout_seconds: Per-request wire deadline for the stdio
                session. Defaults to ``[mcp] tool_call_timeout_seconds``
                (see :func:`_configured_request_timeout_seconds`) so the
                session deadline never fires below the configured outer
                tool-call bound.

        Returns:
            True if connection successful
        """
        # TASK-26013: the guard runs at SPAWN time too, so a config edited on
        # disk to a dangerous shape cannot bypass the save-time check.
        from tldw_chatbook.MCP.spawn_guard import screen_spawn_command  # ADR-097 boot ratchet: deferred off the boot path (loads on first use).

        is_http = _profile is not None and _profile.transport == "streamable_http"
        spawn_verdict = None if is_http else screen_spawn_command(command, args)
        if spawn_verdict is not None:
            logger.error(
                "MCP spawn refused for '{}': {} (rule: {})",
                server_id,
                spawn_verdict.reason,
                spawn_verdict.rule,
            )
            return False
        if server_id in self._connect_reservations:
            logger.warning("MCP connection attempt already in progress")
            return False
        reservation = object()
        self._connect_reservations[server_id] = reservation
        session = None
        pending = None
        deadline = _monotonic() + CONNECT_TIMEOUT_SECONDS
        try:
            if server_id in self.sessions or server_id in self._pending_connections:
                try:
                    await self._bounded_teardown_connection(server_id)
                except MCPClientError:
                    logger.warning("MCP connection cleanup incomplete before reconnect")
                    return False

            spawn_timeout = _remaining(deadline, "MCP connection deadline exceeded")
            if is_http:
                process = None
            else:
                process = await asyncio.wait_for(
                    asyncio.create_subprocess_exec(
                        command,
                        *(args or []),
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        env=env,
                        cwd=_profile.cwd if _profile is not None else None,
                        limit=MAX_OUTPUT_LINE_BYTES,
                    ),
                    timeout=spawn_timeout,
                )
            pending = _PendingConnection(process)
            if (
                self._connect_reservations.get(server_id) is not reservation
                or server_id in self.sessions
                or server_id in self._pending_connections
            ):
                try:
                    await self._bounded_teardown_connection(server_id, pending=pending)
                except MCPClientError:
                    logger.warning(
                        "MCP connection cleanup incomplete after ownership change"
                    )
                return False
            self._pending_connections[server_id] = pending

            async def cleanup_failed_transport() -> None:
                active_owner = (
                    session is not None and self.sessions.get(server_id) is session
                )
                pending_owner = self._pending_connections.get(server_id) is pending
                if active_owner or pending_owner:
                    await self._bounded_teardown_connection(
                        server_id, session=session, pending=pending
                    )

            connection_dispatcher = self._server_request_dispatcher
            if self._server_request_dispatcher_factory is not None:
                try:
                    per_server = self._server_request_dispatcher_factory(server_id)
                except Exception:  # noqa: BLE001 - factory failure = no handler
                    logger.opt(exception=True).warning(
                        "MCP server-request dispatcher factory failed; "
                        "server-initiated requests will get method-not-found"
                    )
                    per_server = None
                if per_server is not None:
                    connection_dispatcher = per_server.handle
            if is_http:
                from .streamable_http import StreamableHTTPConnection

                session = StreamableHTTPConnection(
                    _profile,
                    client_name=self.name,
                    credential_service=self.credential_service,
                )
            else:
                session = _StdioJSONRPCConnection(
                    process,
                    client_name=self.name,
                    request_timeout_seconds=(
                        request_timeout_seconds
                        if request_timeout_seconds is not None
                        else _configured_request_timeout_seconds()
                    ),
                    server_request_dispatcher=connection_dispatcher,
                )
                if _profile is not None:
                    from .protocol_profiles import protocol_profile

                    session.profile = protocol_profile(_profile.protocol_version)
                    session._allow_negotiation = True
            session._qualified_profile = _profile is not None
            session._definition_store = getattr(self, "_definition_store", None)
            pending.session = session
            if _observe_connection is not None:
                # Host custody observes the exact retained transport, including
                # failed initialization. Remote messages never supply this object.
                _observe_connection(session)
            session._on_transport_failure = cleanup_failed_transport
            initialize_timeout = _remaining(
                deadline, "MCP connection deadline exceeded"
            )
            async with asyncio.timeout(initialize_timeout):
                await session.initialize()

            pending.server = {
                "command": command,
                "transport": "streamable_http" if is_http else "stdio",
                "args": list(args or []),
                "connected_at": utc_now_iso(),
                "tools": [],
                "resources": [],
                "prompts": [],
                "protocol_version": session.protocol_version,
                "server_info": _bounded_json_copy(
                    session.server_info,
                    message="Invalid MCP initialization metadata",
                    mapping=True,
                ),
                "server_capabilities": _bounded_json_copy(
                    session.server_capabilities,
                    message="Invalid MCP initialization metadata",
                    mapping=True,
                ),
            }

            discovery_timeout = _remaining(deadline, "MCP connection deadline exceeded")
            async with asyncio.timeout(discovery_timeout):
                await self._discover_server_capabilities(server_id)
            if (
                self._connect_reservations.get(server_id) is not reservation
                or self._pending_connections.get(server_id) is not pending
                or server_id in self.sessions
            ):
                raise MCPClientError("MCP connection ownership changed")
            self.connection_diagnostics.pop(server_id, None)
            self.sessions[server_id] = session
            self.servers[server_id] = pending.server
            self._pending_connections.pop(server_id, None)

            logger.info("Successfully connected to MCP server: {}", server_id)
            return True

        except asyncio.CancelledError:
            try:
                await self._bounded_teardown_connection(
                    server_id, session=session, pending=pending
                )
            except MCPClientError:
                logger.warning("MCP connection cleanup incomplete after cancellation")
            raise
        except Exception as exc:
            self.connection_diagnostics[server_id] = (
                str(exc)
                if str(exc).startswith(
                    ("mcp_", "credential_", "unsupported_authentication")
                )
                and len(str(exc)) < 80
                else "mcp_connection_failed"
            )
            try:
                await self._bounded_teardown_connection(
                    server_id, session=session, pending=pending
                )
            except MCPClientError:
                logger.warning(
                    "MCP connection cleanup incomplete after connection failure"
                )
            logger.error("Failed to connect to MCP server")
            return False
        finally:
            if self._connect_reservations.get(server_id) is reservation:
                self._connect_reservations.pop(server_id, None)

    @producer_call
    async def disconnect_from_server(self, server_id: str) -> bool:
        """Disconnect from an MCP server.

        Args:
            server_id: Server identifier

        Returns:
            True if disconnection successful
        """
        try:
            if server_id in self.sessions or server_id in self._pending_connections:
                await self._bounded_teardown_connection(server_id)
                logger.info("Disconnected from MCP server: {}", server_id)
                return True
            else:
                logger.warning("Server {} not found", server_id)
                return False

        except Exception as e:
            logger.error("Error disconnecting from server {}: {}", server_id, e)
            return False

    async def _discover_server_capabilities(self, server_id: str) -> None:
        """Discover tools, resources, and prompts from a server.

        Args:
            server_id: Server identifier
        """
        session = self.sessions.get(server_id)
        server = self.servers.get(server_id)
        if session is None:
            pending = self._pending_connections.get(server_id)
            if pending is not None:
                session = pending.session
                server = pending.server
        if session is None or server is None:
            raise RuntimeError(f"Server session not found for {server_id}")

        diagnostics = []
        for capability, method in (
            ("tools", session.list_tools),
            ("resources", session.list_resources),
            ("prompts", session.list_prompts),
        ):
            if (
                getattr(session, "_qualified_profile", False)
                and capability not in session.server_capabilities
            ):
                server[capability] = []
                diagnostics.append("mcp_optional_" + capability + "_unavailable")
                continue
            response = await method()
            server[capability] = getattr(response, capability)
        server["diagnostics"] = sorted(
            set(diagnostics) | getattr(session, "diagnostics", set())
        )

        logger.info(
            "Discovered MCP capabilities: {} tools, {} resources, {} prompts",
            len(server["tools"]),
            len(server["resources"]),
            len(server["prompts"]),
        )

        if not (server["tools"] or server["resources"] or server["prompts"]):
            raise RuntimeError(
                f"Server {server_id} returned no discoverable capabilities"
            )

    @producer_call
    @tool_guarded
    async def call_tool_result(
        self, server_id: str, tool_name: str, arguments: dict[str, Any]
    ) -> MCPToolResult:
        """Call a tool without discarding protocol fields or host provenance."""
        observation = current_dispatch()
        session = self.sessions.get(server_id)
        if session is None:
            return transport_failure("mcp_server_not_connected", observation)

        def require_session():
            if self.sessions.get(server_id) is not session:
                raise PermissionError("mcp_session_changed")

        from .tool_dispatch import (
            ToolDispatchRefused,
            require_tool_dispatch,
            tool_dispatch_check,
        )

        try:
            with observe_dispatch(observation), tool_dispatch_check(current=require_session):
                if not isinstance(session, _StdioJSONRPCConnection):
                    # A foreign session owns its wire. Recheck at the last
                    # observable handoff, then preserve its uncertainty.
                    await require_tool_dispatch(observation)
                    observation.state = "uncertain"
                result = await session.call_tool(tool_name, arguments)
            if isinstance(result, MCPToolResult):
                return result
            # Compatible model/namespace sessions are deliberately unqualified.
            result = parse_tool_result(result)
            observation.state = "settled"
            result._dispatch_state = observation.state
            return result
        except ToolDispatchRefused:
            return transport_failure("mcp_tool_authority_revoked", observation)
        except Exception:  # noqa: BLE001 -- sanitized transport boundary
            logger.warning("MCP tool call failed")
            return transport_failure("mcp_transport_unavailable", observation)

    @producer_call
    @tool_client_guard
    async def call_tool(
        self, server_id: str, tool_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """Call a tool and explicitly project its legacy display shape."""
        return project_tool_result(
            await self.call_tool_result(server_id, tool_name, arguments)
        )

    @producer_call
    @client_guard
    async def read_resource(self, server_id: str, resource_uri: str) -> Dict[str, Any]:
        """Read a resource from a connected server.

        Args:
            server_id: Server identifier
            resource_uri: Resource URI

        Returns:
            Resource content
        """
        try:
            session = self.sessions.get(server_id)
            if not session:
                return {"error": f"Server {server_id} not connected"}

            result = await session.read_resource(resource_uri)

            return {
                "uri": resource_uri,
                "content": result.contents[0].text if result.contents else "",
                "mimeType": result.contents[0].mimeType
                if result.contents
                else "text/plain",
                "_meta": _copy_resource_metadata(getattr(result, "_meta", None)),
            }

        except Exception as e:
            logger.error(
                "Error reading resource {} from {}: {}", resource_uri, server_id, e
            )
            return {"error": str(e)}

    @producer_call
    @client_guard
    async def get_prompt(
        self,
        server_id: str,
        prompt_name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, str]]:
        """Get a prompt from a connected server.

        Args:
            server_id: Server identifier
            prompt_name: Name of the prompt
            arguments: Optional prompt arguments

        Returns:
            List of prompt messages
        """
        try:
            session = self.sessions.get(server_id)
            if not session:
                return [
                    {
                        "role": "user",
                        "content": f"Error: Server {server_id} not connected",
                    }
                ]

            result = await session.get_prompt(prompt_name, arguments or {})

            messages = []
            for msg in result.messages:
                messages.append(
                    {
                        "role": msg.role,
                        "content": msg.content.text
                        if hasattr(msg.content, "text")
                        else str(msg.content),
                    }
                )

            return messages

        except Exception as e:
            logger.error(
                "Error getting prompt {} from {}: {}", prompt_name, server_id, e
            )
            return [{"role": "user", "content": f"Error: {str(e)}"}]

    def list_connected_servers(self) -> List[Dict[str, Any]]:
        """List all connected servers and their capabilities.

        Returns:
            List of server information
        """
        servers = []
        for server_id, info in self.servers.items():
            servers.append(
                {
                    "id": server_id,
                    "command": info["command"],
                    "connected_at": info["connected_at"],
                    "tools_count": len(info["tools"]),
                    "resources_count": len(info["resources"]),
                    "prompts_count": len(info["prompts"]),
                }
            )
        return servers

    def get_server_tools(self, server_id: str) -> List[Dict[str, Any]]:
        """Get list of tools from a server.

        Args:
            server_id: Server identifier

        Returns:
            List of tool definitions
        """
        if server_id not in self.servers:
            return []

        tools = []
        for tool in self.servers[server_id]["tools"]:
            tools.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": _bounded_json_copy(
                        tool.inputSchema,
                        message="Invalid MCP catalog items",
                        max_bytes=MAX_SCHEMA_BYTES,
                        max_depth=MAX_SCHEMA_DEPTH,
                        mapping=True,
                    ),
                    "annotations": _bounded_json_copy(
                        getattr(tool, "annotations", {}),
                        message="Invalid MCP catalog items",
                        mapping=True,
                    ),
                }
            )
        return tools

    def get_server_resources(self, server_id: str) -> List[Dict[str, Any]]:
        """Get list of resources from a server.

        Args:
            server_id: Server identifier

        Returns:
            List of resource definitions
        """
        if server_id not in self.servers:
            return []

        resources = []
        for resource in self.servers[server_id]["resources"]:
            resources.append(
                {
                    "uri": resource.uri,
                    "name": resource.name,
                    "description": resource.description,
                    "mimeType": resource.mimeType,
                    "annotations": _bounded_json_copy(
                        getattr(resource, "annotations", {}),
                        message="Invalid MCP catalog items",
                        mapping=True,
                    ),
                    "size": getattr(resource, "size", None),
                }
            )
        return resources

    def get_server_prompts(self, server_id: str) -> List[Dict[str, Any]]:
        """Get list of prompts from a server.

        Args:
            server_id: Server identifier

        Returns:
            List of prompt definitions
        """
        if server_id not in self.servers:
            return []

        prompts = []
        for prompt in self.servers[server_id]["prompts"]:
            prompts.append(
                {
                    "name": prompt.name,
                    "description": prompt.description,
                    "arguments": [
                        {
                            "name": arg.name,
                            "description": arg.description,
                            "required": arg.required,
                        }
                        for arg in (prompt.arguments or [])
                    ],
                    "annotations": _bounded_json_copy(
                        getattr(prompt, "annotations", {}),
                        message="Invalid MCP catalog items",
                        mapping=True,
                    ),
                }
            )
        return prompts

    async def describe_server(self, server_id: str) -> Dict[str, Any]:
        """Describe a connected server using the cached discovery state."""
        info = self.servers.get(server_id)
        if info is None:
            raise KeyError(f"Unknown server_id: {server_id}")

        return {
            "server_id": server_id,
            "command": info.get("command"),
            "args": list(info.get("args") or []),
            "connected_at": info.get("connected_at"),
            "diagnostics": list(self.servers.get(server_id, {}).get("diagnostics", [])),
            "tools": self.get_server_tools(server_id),
            "resources": self.get_server_resources(server_id),
            "prompts": self.get_server_prompts(server_id),
        }

    @producer_call
    async def disconnect_all(self) -> None:
        """Disconnect from all servers."""
        server_ids = list(
            dict.fromkeys((*self.sessions.keys(), *self._pending_connections.keys()))
        )
        cancelled = False
        incomplete = False
        for server_id in server_ids:
            try:
                if not await self.disconnect_from_server(server_id):
                    incomplete = True
            except asyncio.CancelledError:
                cancelled = True
                if server_id in self.sessions or server_id in self._pending_connections:
                    incomplete = True
        if incomplete:
            logger.warning("MCP disconnect_all cleanup incomplete")
        elif not cancelled:
            logger.info("Disconnected from all MCP servers")
        if cancelled:
            raise asyncio.CancelledError

    async def _teardown_connection(
        self,
        server_id: str,
        *,
        session: Optional[_StdioJSONRPCConnection] = None,
    ) -> None:
        active_session = (
            session if session is not None else self.sessions.get(server_id)
        )

        if active_session is not None:
            try:
                await active_session.close()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Failed to close MCP connection during teardown")

    async def _force_stop_process(self, process: Any) -> bool:
        stdin = getattr(process, "stdin", None)
        if stdin is not None:
            try:
                stdin.close()
            except Exception:
                logger.warning(
                    "Failed to close MCP subprocess stdin during forced cleanup"
                )
        if process is None or getattr(process, "returncode", None) is not None:
            return True
        try:
            process.terminate()
        except Exception:
            logger.warning("Failed to terminate MCP subprocess during forced cleanup")
        try:
            await asyncio.wait_for(process.wait(), timeout=_TERMINATE_TIMEOUT_SECONDS)
            return True
        except asyncio.TimeoutError:
            logger.debug("MCP subprocess did not terminate before forced cleanup")
        except Exception:
            logger.warning(
                "Failed to wait for MCP subprocess termination during forced cleanup"
            )
        try:
            process.kill()
        except Exception:
            logger.warning("Failed to kill MCP subprocess during forced cleanup")
            return False
        try:
            await asyncio.wait_for(process.wait(), timeout=_TERMINATE_TIMEOUT_SECONDS)
            return True
        except asyncio.TimeoutError:
            logger.warning("Timed out reaping MCP subprocess after forced cleanup")
        except Exception:
            logger.warning("Failed to reap MCP subprocess after forced cleanup")
        return False

    async def _finish_connection_cleanup(
        self,
        server_id: str,
        cleanup_session: Optional[_StdioJSONRPCConnection],
        active_owner: Optional[_StdioJSONRPCConnection],
        pending_owner: Optional[_PendingConnection],
    ) -> None:
        from .streamable_http import StreamableHTTPConnection

        is_http = isinstance(cleanup_session, StreamableHTTPConnection)
        if cleanup_session is not None:
            if is_http and self.sessions.get(server_id) is cleanup_session:
                self.servers.pop(server_id, None)
            cleanup = asyncio.create_task(
                self._teardown_connection(server_id, session=cleanup_session)
            )
            try:
                await asyncio.wait_for(
                    asyncio.shield(cleanup), timeout=CLEANUP_TIMEOUT_SECONDS
                )
            except asyncio.TimeoutError:
                cleanup.cancel()
                await asyncio.gather(cleanup, return_exceptions=True)
        if is_http and not cleanup_session._cleanup_complete:
            # An admission-closed HTTP session still owns incomplete resources.
            # Keep it for later close attempts without advertising a live catalog.
            raise MCPClientError("MCP HTTP cleanup incomplete")
        process = (
            pending_owner.process
            if pending_owner is not None
            else getattr(cleanup_session, "process", None)
        )
        if process is not None and getattr(process, "returncode", None) is None:
            if not await self._force_stop_process(process):
                raise MCPClientError("MCP subprocess cleanup incomplete")
        if active_owner is not None and self.sessions.get(server_id) is active_owner:
            self.sessions.pop(server_id, None)
            self.servers.pop(server_id, None)
        if (
            pending_owner is not None
            and self._pending_connections.get(server_id) is pending_owner
        ):
            self._pending_connections.pop(server_id, None)
        if (
            cleanup_session is None
            and active_owner is None
            and pending_owner is None
            and server_id not in self.sessions
        ):
            self.servers.pop(server_id, None)

    async def _bounded_teardown_connection(
        self,
        server_id: str,
        *,
        session: Optional[_StdioJSONRPCConnection] = None,
        pending: Optional[_PendingConnection] = None,
    ) -> None:
        registered_active = self.sessions.get(server_id)
        registered_pending = self._pending_connections.get(server_id)
        active_owner = (
            registered_active
            if (session is None and pending is None) or registered_active is session
            else None
        )
        pending_owner = pending
        if pending_owner is None and active_owner is None:
            if registered_pending is not None and (
                session is None or registered_pending.session is session
            ):
                pending_owner = registered_pending
        cleanup_session = session
        if cleanup_session is None:
            cleanup_session = active_owner
        if cleanup_session is None and pending_owner is not None:
            cleanup_session = pending_owner.session
        cleanup = asyncio.create_task(
            self._finish_connection_cleanup(
                server_id, cleanup_session, active_owner, pending_owner
            )
        )
        cancelled = False
        cleanup_failure: Optional[Exception] = None
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:
                cleanup_failure = exc
        if cleanup_failure is None:
            try:
                cleanup.result()
            except Exception as exc:
                cleanup_failure = exc
        if cancelled:
            if cleanup_failure is not None:
                logger.warning("MCP connection cleanup incomplete after cancellation")
            raise asyncio.CancelledError
        if cleanup_failure is not None:
            raise cleanup_failure
