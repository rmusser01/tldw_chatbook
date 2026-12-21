""".mcp.json import, MCP Client OAuth 2.1 (PKCE + DCR), and MCP SSE transport framing (TASK-48311, ADR-428)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Any, Literal
from urllib.parse import urljoin, urlsplit

from tldw_chatbook.LLM_Calls.oauth_subscriptions import (
    OAuthKeyringUnavailableError,
    generate_pkce_pair,
)
from tldw_chatbook.LLM_Calls.provider_credentials_and_cooldown import (
    _is_usable_keyring_backend,
    _resolve_backend,
)

MCP_OAUTH_KEYRING_SERVICE = "tldw_chatbook.mcp_oauth"

_ENV_REF_RE = re.compile(r"^\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)$")
_HEADER_ENV_REF_RE = re.compile(
    r"^(?:Bearer\s+|Token\s+)?\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)$",
    re.IGNORECASE,
)
_SECRET_KEY_HINT_RE = re.compile(
    r"(?:KEY|SECRET|TOKEN|PASSWORD|PASSWD|AUTH|CREDENTIAL|BEARER)",
    re.IGNORECASE,
)
_SHELL_META_RE = re.compile(r"[;&|`$<>()\n\r]")


@dataclass(frozen=True, slots=True)
class ImportedMcpServerSpec:
    """Validated MCP server definition imported from a ``.mcp.json`` file."""

    name: str
    transport: Literal["stdio", "streamable_http", "sse"]
    command: tuple[str, ...] = ()
    url: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class McpImportRejection:
    """Structured rejection reason when a ``.mcp.json`` entry fails validation."""

    name: str
    reason: str


@dataclass(frozen=True, slots=True)
class McpJsonImportResult:
    """Outcome of parsing and validating one ``.mcp.json`` document."""

    imported: tuple[ImportedMcpServerSpec, ...]
    rejected: tuple[McpImportRejection, ...]


def _validate_secret_env_map(env_map: Mapping[str, Any]) -> tuple[dict[str, str] | None, str | None]:
    out: dict[str, str] = {}
    for k, v in env_map.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(v, str):
            return None, f"env entry {k!r} must map string to string"
        val = v.strip()
        if _SECRET_KEY_HINT_RE.search(k) and val and not _ENV_REF_RE.match(val):
            return (
                None,
                f"secret env var {k!r} must use $VAR or ${{VAR}} reference (plaintext secrets refused)",
            )
        out[k] = val
    return out, None


def _validate_headers_map(headers_map: Mapping[str, Any]) -> tuple[dict[str, str] | None, str | None]:
    out: dict[str, str] = {}
    for k, v in headers_map.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(v, str):
            return None, f"header {k!r} must map string to string"
        val = v.strip()
        if _SECRET_KEY_HINT_RE.search(k) and val and not _HEADER_ENV_REF_RE.match(val):
            return (
                None,
                f"secret header {k!r} must use $VAR / ${{VAR}} reference (plaintext secrets refused)",
            )
        out[k] = val
    return out, None


def _validate_stdio_command(
    command: str, args: Sequence[Any]
) -> tuple[tuple[str, ...] | None, str | None]:
    cmd = command.strip()
    if not cmd or _SHELL_META_RE.search(cmd):
        return None, "command contains disallowed shell metacharacters or is blank"
    argv: list[str] = [cmd]
    for item in args:
        if not isinstance(item, str):
            return None, "command args must be strings"
        argv.append(item)
    try:
        from tldw_chatbook.MCP.spawn_guard import validate_stdio_argv

        validate_stdio_argv(argv)
    except ImportError:
        pass
    except Exception as exc:
        return None, f"spawn_guard refused stdio command: {exc}"
    return tuple(argv), None


def import_mcp_json_servers(
    source: Path | Mapping[str, Any],
) -> McpJsonImportResult:
    """Import standard ``.mcp.json`` definitions with spawn_guard and ``$VAR``-only secret enforcement."""
    if isinstance(source, Path):
        raw_obj = json.loads(source.read_text(encoding="utf-8"))
    else:
        raw_obj = dict(source)
    servers_obj = raw_obj.get("mcpServers") if isinstance(raw_obj, Mapping) else None
    if not isinstance(servers_obj, Mapping):
        raise ValueError(".mcp.json must contain an 'mcpServers' object")

    imported: list[ImportedMcpServerSpec] = []
    rejected: list[McpImportRejection] = []

    for name, cfg in servers_obj.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(cfg, Mapping):
            rejected.append(McpImportRejection(str(name), "invalid server entry"))
            continue
        env_raw = cfg.get("env") or {}
        if not isinstance(env_raw, Mapping):
            rejected.append(McpImportRejection(name, "env must be an object"))
            continue
        env_clean, env_err = _validate_secret_env_map(env_raw)
        if env_err is not None or env_clean is None:
            rejected.append(McpImportRejection(name, env_err or "invalid env"))
            continue

        headers_raw = cfg.get("headers") or {}
        if not isinstance(headers_raw, Mapping):
            rejected.append(McpImportRejection(name, "headers must be an object"))
            continue
        headers_clean, hdr_err = _validate_headers_map(headers_raw)
        if hdr_err is not None or headers_clean is None:
            rejected.append(McpImportRejection(name, hdr_err or "invalid headers"))
            continue

        raw_url = cfg.get("url")
        raw_cmd = cfg.get("command")
        if isinstance(raw_url, str) and raw_url.strip():
            url = raw_url.strip()
            parsed = urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                rejected.append(McpImportRejection(name, f"invalid server URL: {url!r}"))
                continue
            raw_transport = str(cfg.get("transport") or cfg.get("type") or "").strip().lower()
            transport: Literal["streamable_http", "sse"] = (
                "sse" if raw_transport == "sse" or parsed.path.rstrip("/").endswith("/sse") else "streamable_http"
            )
            imported.append(
                ImportedMcpServerSpec(
                    name=name.strip(),
                    transport=transport,
                    url=url,
                    env=env_clean,
                    headers=headers_clean,
                )
            )
        elif isinstance(raw_cmd, str) and raw_cmd.strip():
            raw_args = cfg.get("args") or []
            if not isinstance(raw_args, list):
                rejected.append(McpImportRejection(name, "args must be a list"))
                continue
            argv, cmd_err = _validate_stdio_command(raw_cmd, raw_args)
            if cmd_err is not None or argv is None:
                rejected.append(McpImportRejection(name, cmd_err or "invalid command"))
                continue
            imported.append(
                ImportedMcpServerSpec(
                    name=name.strip(),
                    transport="stdio",
                    command=argv,
                    env=env_clean,
                    headers=headers_clean,
                )
            )
        else:
            rejected.append(
                McpImportRejection(name, "entry must specify either 'command' (stdio) or 'url' (http/sse)")
            )

    return McpJsonImportResult(imported=tuple(imported), rejected=tuple(rejected))


HttpGetFn = Callable[[str], tuple[int, Mapping[str, Any]]]
HttpPostFn = Callable[[str, Mapping[str, Any]], tuple[int, Mapping[str, Any]]]


@dataclass(frozen=True, slots=True)
class McpOAuthMetadata:
    """Discovered OAuth 2.1 authorization server metadata for one MCP server."""

    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    registration_endpoint: str | None = None
    scopes_supported: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class McpDynamicClientRegistration:
    """RFC 7591 dynamic client registration result."""

    client_id: str
    client_secret: str = field(default="", repr=False)
    redirect_uris: tuple[str, ...] = ()


@dataclass(frozen=True)
class McpOAuthToken:
    """Keyring-persisted MCP OAuth 2.1 access/refresh token bundle."""

    server_origin: str
    client_id: str
    access_token: str = field(repr=False)
    refresh_token: str = field(default="", repr=False)
    expires_at: float = 0.0
    scope: str = ""

    def is_expired(self, *, now: float | None = None, leeway_seconds: float = 60.0) -> bool:
        if self.expires_at <= 0.0:
            return False
        ts = time.time() if now is None else float(now)
        return ts + max(0.0, leeway_seconds) >= self.expires_at

    def __repr__(self) -> str:
        return (
            f"McpOAuthToken(origin={self.server_origin!r}, "
            f"has_refresh={bool(self.refresh_token)}, expires_at={self.expires_at:.0f})"
        )


class McpOAuth21Client:
    """MCP Client OAuth 2.1 (PKCE + Dynamic Client Registration) with fail-closed OS keyring storage."""

    def __init__(
        self,
        *,
        http_get: HttpGetFn | None = None,
        http_post: HttpPostFn | None = None,
        keyring_backend: Any | None = None,
    ) -> None:
        self._http_get = http_get
        self._http_post = http_post
        self._keyring_backend = keyring_backend

    def _require_keyring(self) -> Any:
        try:
            backend = _resolve_backend(self._keyring_backend)
        except Exception as exc:
            raise OAuthKeyringUnavailableError("OS keyring unavailable") from exc
        if not _is_usable_keyring_backend(backend):
            raise OAuthKeyringUnavailableError(
                "No secure OS keyring backend available for MCP OAuth tokens."
            )
        return backend

    @staticmethod
    def _origin_for(server_url: str) -> str:
        parsed = urlsplit(server_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid MCP server URL: {server_url!r}")
        port = f":{parsed.port}" if parsed.port else ""
        return f"{parsed.scheme}://{parsed.hostname.lower()}{port}"

    def discover_metadata(self, server_url: str) -> McpOAuthMetadata:
        if self._http_get is None:
            raise RuntimeError("http_get transport is required for OAuth metadata discovery")
        origin = self._origin_for(server_url)
        auth_base = origin
        pr_status, pr_body = self._http_get(f"{origin}/.well-known/oauth-protected-resource")
        if pr_status == 200 and isinstance(pr_body.get("authorization_servers"), list):
            servers = [s for s in pr_body["authorization_servers"] if isinstance(s, str) and s.strip()]
            if servers:
                auth_base = servers[0].rstrip("/")
        as_status, as_body = self._http_get(f"{auth_base}/.well-known/oauth-authorization-server")
        if as_status != 200:
            raise RuntimeError(f"OAuth authorization server metadata unavailable (HTTP {as_status})")
        auth_ep = str(as_body.get("authorization_endpoint") or "").strip()
        tok_ep = str(as_body.get("token_endpoint") or "").strip()
        if not auth_ep or not tok_ep:
            raise RuntimeError("OAuth metadata missing authorization_endpoint or token_endpoint")
        reg_ep = str(as_body.get("registration_endpoint") or "").strip() or None
        raw_scopes = as_body.get("scopes_supported")
        scopes = (
            tuple(str(s) for s in raw_scopes if isinstance(s, str) and s.strip())
            if isinstance(raw_scopes, list)
            else ()
        )
        return McpOAuthMetadata(
            issuer=str(as_body.get("issuer") or auth_base),
            authorization_endpoint=auth_ep,
            token_endpoint=tok_ep,
            registration_endpoint=reg_ep,
            scopes_supported=scopes,
        )

    def register_dynamic_client(
        self,
        metadata: McpOAuthMetadata,
        *,
        client_name: str = "tldw_chatbook",
        redirect_uris: Sequence[str] = ("http://127.0.0.1:8766/mcp/callback",),
    ) -> McpDynamicClientRegistration:
        if not metadata.registration_endpoint:
            raise RuntimeError("Authorization server does not advertise registration_endpoint")
        if self._http_post is None:
            raise RuntimeError("http_post transport is required for Dynamic Client Registration")
        status, body = self._http_post(
            metadata.registration_endpoint,
            {
                "client_name": client_name,
                "redirect_uris": list(redirect_uris),
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        if status not in (200, 201) or not isinstance(body.get("client_id"), str):
            raise RuntimeError(f"Dynamic client registration failed (HTTP {status})")
        return McpDynamicClientRegistration(
            client_id=str(body["client_id"]).strip(),
            client_secret=str(body.get("client_secret") or "").strip(),
            redirect_uris=tuple(redirect_uris),
        )

    def exchange_pkce_code(
        self,
        server_url: str,
        metadata: McpOAuthMetadata,
        *,
        client_id: str,
        code: str,
        code_verifier: str,
        redirect_uri: str,
        now: float | None = None,
    ) -> McpOAuthToken:
        if self._http_post is None:
            raise RuntimeError("http_post transport is required for token exchange")
        status, body = self._http_post(
            metadata.token_endpoint,
            {
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": code,
                "code_verifier": code_verifier,
                "redirect_uri": redirect_uri,
            },
        )
        if status != 200 or not isinstance(body.get("access_token"), str):
            raise RuntimeError(f"MCP OAuth token exchange failed (HTTP {status})")
        ts = time.time() if now is None else float(now)
        expires_in = body.get("expires_in")
        expires_at = (
            ts + max(1.0, float(expires_in))
            if isinstance(expires_in, (int, float)) and expires_in > 0
            else 0.0
        )
        token = McpOAuthToken(
            server_origin=self._origin_for(server_url),
            client_id=client_id,
            access_token=str(body["access_token"]).strip(),
            refresh_token=str(body.get("refresh_token") or "").strip(),
            expires_at=expires_at,
            scope=str(body.get("scope") or ""),
        )
        self.save_token(token)
        return token

    def save_token(self, token: McpOAuthToken) -> None:
        backend = self._require_keyring()
        payload = json.dumps(
            {
                "server_origin": token.server_origin,
                "client_id": token.client_id,
                "access_token": token.access_token,
                "refresh_token": token.refresh_token,
                "expires_at": token.expires_at,
                "scope": token.scope,
            },
            sort_keys=True,
        )
        backend.set_password(
            MCP_OAUTH_KEYRING_SERVICE, f"mcp:{token.server_origin}", payload
        )

    def load_token(self, server_url: str) -> McpOAuthToken | None:
        origin = self._origin_for(server_url)
        backend = self._require_keyring()
        raw = backend.get_password(MCP_OAUTH_KEYRING_SERVICE, f"mcp:{origin}")
        if not isinstance(raw, str) or not raw.strip():
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict) or not isinstance(data.get("access_token"), str):
            return None
        return McpOAuthToken(
            server_origin=str(data.get("server_origin") or origin),
            client_id=str(data.get("client_id") or ""),
            access_token=str(data["access_token"]),
            refresh_token=str(data.get("refresh_token") or ""),
            expires_at=float(data.get("expires_at") or 0.0),
            scope=str(data.get("scope") or ""),
        )


@dataclass(frozen=True, slots=True)
class McpSseEvent:
    """One parsed Server-Sent Events frame from an MCP SSE server."""

    event: str
    data: str
    event_id: str | None = None


def parse_sse_stream_lines(lines: Iterable[str]) -> list[McpSseEvent]:
    """Parse SSE wire lines into ``McpSseEvent`` records per the WHATWG SSE spec."""
    events: list[McpSseEvent] = []
    event_name = "message"
    data_lines: list[str] = []
    event_id: str | None = None

    def flush() -> None:
        nonlocal event_name, data_lines, event_id
        if data_lines:
            events.append(
                McpSseEvent(
                    event=event_name or "message",
                    data="\n".join(data_lines),
                    event_id=event_id,
                )
            )
        event_name = "message"
        data_lines = []
        event_id = None

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            flush()
            continue
        if line.startswith(":"):
            continue
        field_name, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if field_name == "event":
            event_name = value
        elif field_name == "data":
            data_lines.append(value)
        elif field_name == "id":
            event_id = value
    flush()
    return events


def resolve_sse_post_endpoint(sse_url: str, event: McpSseEvent) -> str:
    """Resolve the JSON-RPC POST URL advertised by an MCP SSE ``endpoint`` event."""
    if event.event != "endpoint" or not event.data.strip():
        raise ValueError("Expected an SSE 'endpoint' event with a non-empty target URL")
    resolved = urljoin(sse_url, event.data.strip())
    base_parsed = urlsplit(sse_url)
    target_parsed = urlsplit(resolved)
    # Fail closed against cross-origin endpoint hijacking:
    if (
        target_parsed.scheme != base_parsed.scheme
        or (target_parsed.hostname or "").lower() != (base_parsed.hostname or "").lower()
        or target_parsed.port != base_parsed.port
    ):
        raise ValueError(
            f"SSE endpoint event attempted cross-origin redirect to {resolved!r}"
        )
    return resolved


__all__ = [
    "ImportedMcpServerSpec",
    "MCP_OAUTH_KEYRING_SERVICE",
    "McpDynamicClientRegistration",
    "McpImportRejection",
    "McpJsonImportResult",
    "McpOAuth21Client",
    "McpOAuthMetadata",
    "McpOAuthToken",
    "McpSseEvent",
    "generate_pkce_pair",
    "import_mcp_json_servers",
    "parse_sse_stream_lines",
    "resolve_sse_post_endpoint",
]
