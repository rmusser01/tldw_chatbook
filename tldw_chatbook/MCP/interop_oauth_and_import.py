""".mcp.json import, MCP Client OAuth 2.1 (PKCE + DCR), and MCP SSE transport framing (TASK-48311, ADR-428)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import secrets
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
from tldw_chatbook.MCP.credential_bindings import endpoint_origin
from tldw_chatbook.MCP.spawn_guard import screen_spawn_command
from tldw_chatbook.Utils.input_validation import validate_url

MCP_OAUTH_KEYRING_SERVICE = "tldw_chatbook.mcp_oauth"

_ENV_REF_RE = re.compile(r"^\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)$")
_HEADER_ENV_REF_RE = re.compile(
    r"^(?:Bearer\s+|Token\s+|Basic\s+)?\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)$",
    re.IGNORECASE,
)
_SECRET_KEY_HINT_RE = re.compile(
    r"(?:KEY|SECRET|TOKEN|PASSWORD|PASSWD|AUTH|CREDENTIAL|BEARER|COOKIE|SESSION|DATABASE_URL|CONN_STR|CONNECTION_STRING)",
    re.IGNORECASE,
)
_URI_USERINFO_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://[^/\s@]+:[^/\s@]+@")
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
        if (_SECRET_KEY_HINT_RE.search(k) or _URI_USERINFO_RE.match(val)) and val and not _ENV_REF_RE.match(val):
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
        if (_SECRET_KEY_HINT_RE.search(k) or _URI_USERINFO_RE.match(val)) and val and not _HEADER_ENV_REF_RE.match(val):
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
        # Fail-closed spawn_guard screening (never catch ImportError to bypass).
        screen_spawn_command(cmd, argv[1:], raise_on_match=True)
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

    _CHUNK_SIZE = 1024

    def __init__(
        self,
        *,
        http_get: HttpGetFn | None = None,
        http_post: HttpPostFn | None = None,
        keyring_backend: Any | None = None,
    ) -> None:
        self._http_get = http_get or self._default_http_get
        self._http_post = http_post or self._default_http_post
        self._keyring_backend = keyring_backend

    @staticmethod
    def _default_http_get(url: str) -> tuple[int, Mapping[str, Any]]:
        import httpx

        with httpx.Client(timeout=15.0, follow_redirects=False) as client:
            resp = client.get(url, headers={"Accept": "application/json"})
            try:
                body = resp.json()
            except Exception:
                body = {}
            return resp.status_code, body if isinstance(body, Mapping) else {}

    @staticmethod
    def _default_http_post(url: str, payload: Mapping[str, Any]) -> tuple[int, Mapping[str, Any]]:
        import httpx

        use_form = "grant_type" in payload
        with httpx.Client(timeout=20.0, follow_redirects=False) as client:
            resp = client.post(
                url,
                data=dict(payload) if use_form else None,
                json=None if use_form else dict(payload),
                headers={"Accept": "application/json"},
            )
            try:
                body = resp.json()
            except Exception:
                body = {"error": f"http_{resp.status_code}"}
            return resp.status_code, body if isinstance(body, Mapping) else {}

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
        origin = endpoint_origin(server_url)
        if not origin:
            raise ValueError(f"Invalid MCP server URL: {server_url!r}")
        return origin

    @staticmethod
    def _validate_oauth_endpoint(url: str, *, label: str) -> str:
        cleaned = str(url or "").strip()
        parsed = urlsplit(cleaned)
        host = (parsed.hostname or "").lower()
        is_loopback = host in {"localhost", "127.0.0.1", "::1"}
        if parsed.scheme != "https" and not (parsed.scheme == "http" and is_loopback):
            raise ValueError(f"MCP OAuth {label} must use HTTPS (or loopback HTTP): {cleaned!r}")
        if not is_loopback and not validate_url(cleaned):
            raise ValueError(f"MCP OAuth {label} failed SSRF/URL validation: {cleaned!r}")
        return cleaned

    def discover_metadata(self, server_url: str) -> McpOAuthMetadata:
        origin = self._validate_oauth_endpoint(
            self._origin_for(server_url), label="server_url"
        ).rstrip("/")
        auth_base = origin
        pr_status, pr_body = self._http_get(f"{origin}/.well-known/oauth-protected-resource")
        if pr_status == 200 and isinstance(pr_body.get("authorization_servers"), list):
            servers = [s for s in pr_body["authorization_servers"] if isinstance(s, str) and s.strip()]
            if servers:
                auth_base = self._validate_oauth_endpoint(
                    servers[0].rstrip("/"), label="authorization_server"
                )
        as_status, as_body = self._http_get(f"{auth_base}/.well-known/oauth-authorization-server")
        if as_status != 200:
            raise RuntimeError(f"OAuth authorization server metadata unavailable (HTTP {as_status})")
        raw_issuer = as_body.get("issuer")
        if not isinstance(raw_issuer, str) or not raw_issuer.strip():
            raise RuntimeError("OAuth authorization server metadata missing required issuer")
        issuer = raw_issuer.strip().rstrip("/")
        if issuer != auth_base.rstrip("/"):
            raise RuntimeError(
                f"OAuth authorization server issuer mismatch ({issuer!r} != {auth_base!r})"
            )
        auth_ep = self._validate_oauth_endpoint(
            str(as_body.get("authorization_endpoint") or ""), label="authorization_endpoint"
        )
        tok_ep = self._validate_oauth_endpoint(
            str(as_body.get("token_endpoint") or ""), label="token_endpoint"
        )
        raw_reg = str(as_body.get("registration_endpoint") or "").strip()
        reg_ep = (
            self._validate_oauth_endpoint(raw_reg, label="registration_endpoint")
            if raw_reg
            else None
        )
        raw_scopes = as_body.get("scopes_supported")
        scopes = (
            tuple(str(s) for s in raw_scopes if isinstance(s, str) and s.strip())
            if isinstance(raw_scopes, list)
            else ()
        )
        return McpOAuthMetadata(
            issuer=issuer,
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
        expected_state: str | None = None,
        received_state: str | None = None,
        now: float | None = None,
    ) -> McpOAuthToken:
        if expected_state is not None:
            if not isinstance(received_state, str) or not secrets.compare_digest(
                expected_state, received_state
            ):
                raise RuntimeError("MCP OAuth callback state mismatch (CSRF check failed)")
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

    def refresh_access_token(
        self,
        server_url: str,
        metadata: McpOAuthMetadata,
        token: McpOAuthToken,
        *,
        now: float | None = None,
    ) -> McpOAuthToken:
        if not token.refresh_token:
            raise RuntimeError("MCP OAuth token has no refresh_token")
        status, body = self._http_post(
            metadata.token_endpoint,
            {
                "grant_type": "refresh_token",
                "client_id": token.client_id,
                "refresh_token": token.refresh_token,
            },
        )
        if status != 200 or not isinstance(body.get("access_token"), str):
            raise RuntimeError(f"MCP OAuth token refresh failed (HTTP {status})")
        ts = time.time() if now is None else float(now)
        expires_in = body.get("expires_in")
        expires_at = (
            ts + max(1.0, float(expires_in))
            if isinstance(expires_in, (int, float)) and expires_in > 0
            else 0.0
        )
        rotated = McpOAuthToken(
            server_origin=self._origin_for(server_url),
            client_id=token.client_id,
            access_token=str(body["access_token"]).strip(),
            refresh_token=str(body.get("refresh_token") or token.refresh_token).strip(),
            expires_at=expires_at,
            scope=str(body.get("scope") or token.scope),
        )
        self.save_token(rotated)
        return rotated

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
        acct = f"mcp:{token.server_origin}"
        if len(payload) <= self._CHUNK_SIZE:
            backend.set_password(MCP_OAUTH_KEYRING_SERVICE, acct, payload)
            return
        chunks = [
            payload[i : i + self._CHUNK_SIZE]
            for i in range(0, len(payload), self._CHUNK_SIZE)
        ]
        for idx, chunk in enumerate(chunks):
            backend.set_password(MCP_OAUTH_KEYRING_SERVICE, f"{acct}::chunk:{idx}", chunk)
        backend.set_password(
            MCP_OAUTH_KEYRING_SERVICE,
            acct,
            json.dumps({"chunked": True, "count": len(chunks)}),
        )

    def load_token(self, server_url: str) -> McpOAuthToken | None:
        origin = self._origin_for(server_url)
        backend = self._require_keyring()
        acct = f"mcp:{origin}"
        raw = backend.get_password(MCP_OAUTH_KEYRING_SERVICE, acct)
        if not isinstance(raw, str) or not raw.strip():
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if isinstance(data, dict) and data.get("chunked") is True and isinstance(data.get("count"), int):
            parts: list[str] = []
            for idx in range(data["count"]):
                piece = backend.get_password(MCP_OAUTH_KEYRING_SERVICE, f"{acct}::chunk:{idx}")
                if not isinstance(piece, str):
                    return None
                parts.append(piece)
            try:
                data = json.loads("".join(parts))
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


def iter_sse_stream_lines(lines: Iterable[str]) -> Iterator[McpSseEvent]:
    """Incrementally yield ``McpSseEvent`` records on each SSE blank-line boundary."""
    event_name = "message"
    data_lines: list[str] = []
    event_id: str | None = None

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data_lines:
                yield McpSseEvent(
                    event=event_name or "message",
                    data="\n".join(data_lines),
                    event_id=event_id,
                )
            event_name = "message"
            data_lines = []
            event_id = None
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
    if data_lines:
        yield McpSseEvent(
            event=event_name or "message",
            data="\n".join(data_lines),
            event_id=event_id,
        )


def parse_sse_stream_lines(lines: Iterable[str]) -> list[McpSseEvent]:
    """Parse SSE wire lines into ``McpSseEvent`` records per the WHATWG SSE spec."""
    return list(iter_sse_stream_lines(lines))


def resolve_sse_post_endpoint(sse_url: str, event: McpSseEvent) -> str:
    """Resolve the JSON-RPC POST URL advertised by an MCP SSE ``endpoint`` event."""
    if event.event != "endpoint" or not event.data.strip():
        raise ValueError("Expected an SSE 'endpoint' event with a non-empty target URL")
    resolved = urljoin(sse_url, event.data.strip())
    base_origin = endpoint_origin(sse_url)
    target_origin = endpoint_origin(resolved)
    if not base_origin or not target_origin or base_origin != target_origin:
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
    "iter_sse_stream_lines",
    "parse_sse_stream_lines",
    "resolve_sse_post_endpoint",
]
