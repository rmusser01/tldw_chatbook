"""Single-source-of-truth classifier for Console "one-way door" actions (ADR-419).

Pure, UI-free, lazily imported module classifying irreversible actions across
two layers:

* **Layer A (tool-level):** static metadata — ``ONE_WAY_DOOR_TAGS``
  (``destructive``/``irreversible``, including MCP ``destructiveHint``
  annotations propagated by ``hub_tool_catalog``), explicit
  ``ONE_WAY_DOOR_TOOLS`` registrations, and high-confidence destructive /
  external-publish verb prefixes on external MCP servers.
* **Layer B (invocation-level):** argument inspection evaluated on the final
  post-hook arguments — shell/CLI commands (``shell_exec`` / ``raw_shell`` /
  ``raw_cli``) and destructive SQL statements in tool arguments.

This module must never import Textual, Rich, or any ``UI``/``Widgets`` code,
and must never be imported at module top level by boot-path MCP modules.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Sequence
from urllib.parse import urlparse

from tldw_chatbook.MCP import permission_store as _permission_store
from tldw_chatbook.MCP.permission_store import (
    ONE_WAY_DOOR_TAGS,
    _EXTERNAL_ONE_WAY_DOOR_NAME_RE,
    _READ_ONLY_TAGS,
    _is_external_mcp_server,
)

ONE_WAY_DOOR_OPTIONS: tuple[str, str] = ("approve_once", "deny")
ONE_WAY_DOOR_REASON = "one_way_door"

OneWayDoorCategory = Literal[
    "destructive_tool",
    "destructive_delete",
    "git_irreversible",
    "database_destructive",
    "external_publish_or_send",
]

#: Extensible explicit registry of ``(server_key, tool_name)`` pairs always
#: classified as Layer-A one-way doors. Authoritative storage lives on
#: ``permission_store.ONE_WAY_DOOR_TOOLS`` so Layer-A lookups stay in parity.
ONE_WAY_DOOR_TOOLS: frozenset[tuple[str, str]] = _permission_store.ONE_WAY_DOOR_TOOLS

_MAX_SHELL_DEPTH = 3

_NESTED_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish"})
_SHRED_COMMANDS = frozenset({"shred", "wipe", "srm"})
_MAIL_COMMANDS = frozenset({"sendmail", "mail", "mailx"})
_DB_CLI_COMMANDS = frozenset(
    {
        "sqlite3",
        "psql",
        "mysql",
        "mariadb",
        "duckdb",
        "sqlcmd",
        "sqlplus",
        "isql",
        "clickhouse-client",
        "cockroach",
        "pgcli",
        "mycli",
        "litecli",
        "usql",
        "mongosh",
        "redis-cli",
    }
)
_PIPE_SQL_PRODUCERS = frozenset({"echo", "printf"})
_NON_SQL_TEXT_COMMANDS = frozenset(
    {"echo", "printf", "grep", "egrep", "fgrep", "rg", "ag", "ack", "pytest"}
)
_GIT_NON_SQL_SUBCOMMANDS = frozenset(
    {"commit", "tag", "log", "grep", "shortlog", "notes", "describe"}
)
_SHELL_TOOL_NAMES = frozenset({"shell_exec", "raw_shell", "raw_cli"})
_SQL_ARG_KEYS = ("sql", "statement")
_QUERY_ARG_KEYS = ("query",)
_CMD_ARG_KEYS = ("command", "cmd")
_SEARCH_TOOL_PREFIXES = (
    "search",
    "web_",
    "rag_",
    "library_",
    "note_search",
    "fs_grep",
    "fs_glob",
    "find_",
    "grep",
    "list_",
    "get_",
)

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MUTATING_HTTP_METHODS = frozenset({"POST", "PUT", "DELETE", "PATCH"})
_HTTP_METHODS = _MUTATING_HTTP_METHODS | frozenset({"GET", "HEAD", "OPTIONS"})

_XARGS_LONG_ARG_OPTIONS = frozenset(
    {
        "--replace",
        "--max-lines",
        "--max-args",
        "--max-procs",
        "--max-chars",
        "--eof",
        "--delimiter",
        "--arg-file",
        "--process-slot-var",
    }
)
_XARGS_SHORT_REQUIRED_ARG_CHARS = frozenset(
    {"I", "L", "n", "P", "s", "E", "a", "d", "J", "R", "S"}
)
_XARGS_SHORT_OPTIONAL_ARG_CHARS = frozenset({"i", "l", "e"})

_SHELL_VALUE_OPTIONS = frozenset(
    {"-o", "+o", "-O", "+O", "--rcfile", "--init-file"}
)

_ENV_ARG_OPTIONS = frozenset({"-u", "-C", "-P", "--unset", "--chdir"})

_NPM_GLOBAL_ARG_OPTIONS = frozenset(
    {"--prefix", "--workspace", "-w", "--registry", "--userconfig", "--cache", "-C"}
)
_PNPM_GLOBAL_ARG_OPTIONS = frozenset(
    {"--dir", "-C", "--filter", "-F", "--workspace-root"}
)
_YARN_GLOBAL_ARG_OPTIONS = frozenset({"--cwd", "--registry"})
_CARGO_GLOBAL_ARG_OPTIONS = frozenset(
    {"--manifest-path", "-C", "--target-dir", "--config", "-Z"}
)

_HTTPIE_COLON_SHORTHAND_RE = re.compile(r"^:(?:\d+)?(?:/.*)?$")
_HTTPIE_VALUE_OPTIONS = frozenset(
    {
        "-a",
        "--auth",
        "--auth-type",
        "-o",
        "--output",
        "--timeout",
        "--proxy",
        "--verify",
        "--cert",
        "--cert-key",
        "--session",
        "--session-read-only",
        "-p",
        "--print",
        "--style",
        "--format-options",
        "--max-redirects",
        "--max-headers",
        "--default-scheme",
        "--ciphers",
        "--ssl",
        "--response-charset",
        "--response-mime",
        "-m",
    }
)

_GIT_GLOBAL_ARG_OPTIONS = frozenset(
    {
        "-C",
        "-c",
        "--git-dir",
        "--work-tree",
        "--namespace",
        "--exec-path",
        "--super-prefix",
        "--config-env",
    }
)

_DOCKER_GLOBAL_ARG_OPTIONS = frozenset(
    {
        "-H",
        "--host",
        "-c",
        "--context",
        "--config",
        "-l",
        "--log-level",
        "--tlscacert",
        "--tlscert",
        "--tlskey",
    }
)

_KUBECTL_GLOBAL_ARG_OPTIONS = frozenset(
    {
        "-n",
        "--namespace",
        "--context",
        "--kubeconfig",
        "--cluster",
        "--user",
        "--server",
        "-s",
        "--token",
        "--as",
        "--as-group",
        "--certificate-authority",
        "--client-certificate",
        "--client-key",
    }
)

_AWS_GLOBAL_ARG_OPTIONS = frozenset(
    {"--profile", "--region", "--endpoint-url", "--output", "--color", "--ca-bundle"}
)

_GH_GLOBAL_ARG_OPTIONS = frozenset({"-R", "--repo", "--hostname"})

_CURL_DATA_LONG_OPTIONS = frozenset(
    {
        "--data",
        "--data-raw",
        "--data-binary",
        "--data-urlencode",
        "--data-ascii",
        "--json",
        "--form",
        "--form-string",
        "--upload-file",
    }
)
_CURL_NON_LOOPBACK_LONG_OPTIONS = frozenset(
    {
        "--resolve",
        "--connect-to",
        "--proxy",
        "--preproxy",
        "--socks4",
        "--socks4a",
        "--socks5",
        "--socks5-hostname",
    }
)
_CURL_LONG_VALUE_OPTIONS = (
    _CURL_DATA_LONG_OPTIONS
    | _CURL_NON_LOOPBACK_LONG_OPTIONS
    | frozenset(
        {
            "--request",
            "--url",
            "--header",
            "--user",
            "--user-agent",
            "--referer",
            "--output",
            "--write-out",
            "--cookie",
            "--cookie-jar",
            "--max-time",
            "--connect-timeout",
            "--cacert",
            "--cert",
            "--key",
            "--retry",
            "--config",
            "--interface",
            "--dns-servers",
            "--doh-url",
            "--proxy-user",
            "--dump-header",
        }
    )
)
_CURL_SHORT_VALUE_CHARS = frozenset(
    {
        "X",
        "d",
        "F",
        "T",
        "x",
        "u",
        "H",
        "o",
        "A",
        "e",
        "b",
        "c",
        "K",
        "m",
        "w",
        "U",
        "D",
        "E",
        "r",
        "y",
        "Y",
        "z",
        "C",
        "t",
    }
)

_EXTERNAL_PUBLISH_NAME_RE = re.compile(
    r"^(?:publish(?:[-_]|$)|send[-_]email(?:s|[-_]|$)|send[-_]message(?:s|[-_]|$)"
    r"|post[-_]tweet(?:s|[-_]|$)|create[-_]release(?:s|[-_]|$))",
    re.IGNORECASE,
)
_EXTERNAL_GIT_NAME_RE = re.compile(r"^force[-_]push(?:[-_]|$)", re.IGNORECASE)

_SQL_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_SQL_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_SQL_DROP_RE = re.compile(
    r"\bDROP\s+(?:TEMPORARY\s+)?(?:TABLE|DATABASE|SCHEMA|INDEX|VIEW)\b",
    re.IGNORECASE,
)
_SQL_TRUNCATE_TABLE_RE = re.compile(r"\bTRUNCATE\s+TABLE\b", re.IGNORECASE)
_SQL_TRUNCATE_LOOSE_RE = re.compile(
    r"\bTRUNCATE\s+(?:TABLE\s+)?[`\"'\[]?[A-Za-z_][A-Za-z0-9_.]*",
    re.IGNORECASE,
)
_SQL_DELETE_FROM_RE = re.compile(
    r"\bDELETE\s+FROM\s+[`\"'\[]?[A-Za-z_][A-Za-z0-9_.]*",
    re.IGNORECASE,
)
_SQL_WHERE_RE = re.compile(r"\bWHERE\b", re.IGNORECASE)


@dataclass(frozen=True)
class OneWayDoorMatch:
    """Structured explanation for a classified one-way-door tool or invocation."""

    category: OneWayDoorCategory
    reason: str
    scope: Literal["tool", "invocation"]
    label: str


def _plain_json_value(value: Any) -> Any:
    """Convert nested mappings/tuples into deterministic JSON-serializable values."""
    if isinstance(value, Mapping):
        return {str(key): _plain_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json_value(item) for item in value]
    return value


def one_way_door_call_fingerprint(
    tool_name: str, args: Mapping[str, Any] | None
) -> str:
    """Return a canonical SHA-256 hex digest binding a stamp to one exact call.

    Args:
        tool_name: Tool being invoked: its name, or its server-qualified id for MCP.
        args: Final post-hook tool arguments (or ``None``).

    Returns:
        64-character lowercase hex SHA-256 digest.
    """
    payload = {
        "tool": str(tool_name),
        "args": _plain_json_value(args) if isinstance(args, Mapping) else {},
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def format_one_way_door_warning(match: OneWayDoorMatch) -> str:
    """Format a concise Console approval-card warning for a one-way-door match."""
    return (
        f"One-way door ({match.label}): {match.reason}. "
        "Irreversible action — explicit per-call confirmation is required."
    )


def format_one_way_door_inspector_notice() -> str:
    """Return reusable Settings → Tools & MCP inspector explanation copy."""
    return (
        "One-way door floor: irreversible actions always require explicit "
        "per-call confirmation; profile, wildcard, session, and exact-input "
        "grants cannot auto-approve this tool."
    )


def coerce_one_way_door_verdict(verdict: Any) -> str:
    """Coerce standing approval verdicts to ``approve_once``; fail closed on unknown.

    Args:
        verdict: Raw approval verdict string (or arbitrary value).

    Returns:
        ``"approve_once"`` for any approving verdict, otherwise ``"deny"``.
    """
    if verdict in {"approve_once", "approve_session", "always_allow", "allow_matching"}:
        return "approve_once"
    if verdict == "deny":
        return "deny"
    return "deny"


class OneWayDoorStampStore:
    """Thread-safe, single-use, call-id + args-fingerprint stamp store (ADR-419).

    Every stamp is keyed by ``(run_id, call_id)`` and stores the coerced verdict
    (``"approve_once"`` or ``"deny"``), canonical SHA-256 fingerprint of
    ``(tool_name, args)`` (MCP passes the server-qualified tool id), and
    unanswered-provenance flag. ``pop_verified`` always pops on lookup and returns a verdict only when ``call_id`` is
    non-empty and the final call arguments match the recorded fingerprint.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, str], tuple[str, str, bool]] = {}

    def record(
        self,
        run_id: str,
        call_id: str,
        verdict: Any,
        tool_name: str,
        args: Mapping[str, Any] | None,
        *,
        unanswered: bool = False,
    ) -> None:
        """Record a single-use stamp bound to ``(run_id, call_id, tool_name, args)``."""
        if not isinstance(call_id, str) or not call_id.strip():
            return
        coerced = coerce_one_way_door_verdict(verdict)
        fingerprint = one_way_door_call_fingerprint(tool_name, args)
        with self._lock:
            self._entries[(str(run_id or ""), call_id)] = (
                coerced,
                fingerprint,
                bool(unanswered),
            )

    def pop_verified_detail(
        self,
        run_id: str,
        call_id: str,
        tool_name: str,
        args: Mapping[str, Any] | None,
    ) -> tuple[str, bool] | None:
        """Pop and verify a single-use stamp, returning ``(verdict, unanswered)`` or ``None``."""
        if not isinstance(call_id, str) or not call_id.strip():
            return None
        with self._lock:
            entry = self._entries.pop((str(run_id or ""), call_id), None)
        if entry is None:
            return None
        verdict, expected_fp, unanswered = entry
        if one_way_door_call_fingerprint(tool_name, args) != expected_fp:
            return None
        return verdict, unanswered

    def pop_verified(
        self,
        run_id: str,
        call_id: str,
        tool_name: str,
        args: Mapping[str, Any] | None,
    ) -> str | None:
        """Pop and verify a single-use stamp, returning its coerced verdict or ``None``."""
        detail = self.pop_verified_detail(run_id, call_id, tool_name, args)
        return detail[0] if detail is not None else None

    def discard_call(self, run_id: str, call_id: str) -> None:
        """Unconditionally consume any single-use stamp for ``(run_id, call_id)``."""
        if not isinstance(call_id, str) or not call_id.strip():
            return
        with self._lock:
            self._entries.pop((str(run_id or ""), call_id), None)

    def clear_run(self, run_id: str) -> None:
        """Drop all stamps belonging to ``run_id``."""
        target = str(run_id or "")
        with self._lock:
            self._entries = {
                key: value for key, value in self._entries.items() if key[0] != target
            }

    def clear_all(self) -> int:
        """Drop every stamp across all runs and return how many were removed."""
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            return count

    def snapshot_run(
        self, run_id: str, *, clear: bool = False
    ) -> dict[tuple[str, str], tuple[str, str, bool]]:
        """Capture ``run_id``'s stamps (optionally clearing them from the live map)."""
        target = str(run_id or "")
        with self._lock:
            saved = {
                key: value for key, value in self._entries.items() if key[0] == target
            }
            if clear:
                self._entries = {
                    key: value
                    for key, value in self._entries.items()
                    if key[0] != target
                }
            return saved

    def restore_run(
        self,
        run_id: str,
        saved: Mapping[tuple[str, str], tuple[str, str, bool]],
    ) -> None:
        """Replace ``run_id``'s live slice with a previously snapshotted slice."""
        target = str(run_id or "")
        with self._lock:
            self._entries = {
                key: value for key, value in self._entries.items() if key[0] != target
            }
            self._entries.update(saved)


def is_one_way_door_pending_row(row: Any) -> bool:
    """Return True when a pending approval row represents a one-way-door call."""
    if getattr(row, "reason", None) == ONE_WAY_DOOR_REASON:
        return True
    row_args = getattr(row, "captured_arguments", None)
    if row_args is None:
        row_args = getattr(row, "arguments", None)
    return (
        classify_invocation_one_way_door(
            str(getattr(row, "server_key", "") or ""),
            str(getattr(row, "tool_name", "") or getattr(row, "llm_name", "") or ""),
            row_args if isinstance(row_args, Mapping) else None,
        )
        is not None
    )


def split_one_way_door_rows(rows: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    """Partition pending rows into ``(ordinary_rows, one_way_door_rows)``."""
    ordinary: list[Any] = []
    owd: list[Any] = []
    for row in rows:
        if is_one_way_door_pending_row(row):
            owd.append(row)
        else:
            ordinary.append(row)
    return ordinary, owd


def stamp_one_way_door_rows(
    run_id: str,
    owd_rows: Sequence[Any],
    decision_for: Callable[[Any], str | None],
    stamp_fn: Callable[..., None] | None,
    *,
    unanswered_for: Callable[[Any], bool] | None = None,
    by_llm_name: bool = False,
) -> None:
    """Record per-``call_id`` single-use stamps for each one-way-door row.

    MCP callers pass ``by_llm_name=True``: two servers may share a raw tool
    name, and only the composed name says whose call was answered.
    """
    if not callable(stamp_fn):
        return
    for row in owd_rows:
        decision = decision_for(row)
        if decision is None:
            continue
        row_args = getattr(row, "captured_arguments", None)
        if row_args is None:
            row_args = getattr(row, "arguments", None)
        call_id = str(getattr(row, "call_id", "") or "")
        tool_name = str(
            (not by_llm_name and getattr(row, "tool_name", ""))
            or getattr(row, "llm_name", "")
            or ""
        )
        unanswered = bool(unanswered_for(row)) if callable(unanswered_for) else False
        stamp_fn(run_id, call_id, tool_name, row_args, decision, unanswered=unanswered)


_MCP_SCOPE_RANK: dict[str, int] = {
    "deny": 0,
    "approve_once": 1,
    "allow_matching": 2,
    "approve_session": 3,
    "always_allow": 4,
}


def stamp_mcp_review_batch(
    provider: Any,
    run_id: str,
    pending: Sequence[Any],
    decisions: Mapping[str, str],
) -> None:
    """Stamp ordinary MCP rows by ``llm_name`` (preserving provenance) and OWD rows per ``call_id``."""
    from tldw_chatbook.Agents.approval_provenance import (
        ApprovalDecisions,
        approval_key_unanswered,
        selected_approval_key,
    )

    ordinary, owd = split_one_way_door_rows(pending)

    def _selected_key(row: Any) -> str:
        return selected_approval_key(
            decisions,
            str(getattr(row, "call_id", "") or ""),
            str(getattr(row, "llm_name", "") or ""),
        )

    def _decision_for(row: Any) -> str | None:
        return decisions.get(_selected_key(row))

    def _unanswered_for(row: Any) -> bool:
        return approval_key_unanswered(decisions, _selected_key(row))

    if not owd:
        has_call_id_keys = any(
            getattr(row, "call_id", "")
            and getattr(row, "call_id", "") in decisions
            and getattr(row, "call_id", "") != getattr(row, "llm_name", "")
            for row in ordinary
        )
        if not has_call_id_keys:
            provider.apply_batch_decisions(run_id, decisions)
            return

    approvals: dict[str, str] = {}
    denied: set[str] = set()
    for row in ordinary:
        decision = _decision_for(row)
        if decision is None:
            continue
        llm_name = str(getattr(row, "llm_name", "") or "")
        if decision == "deny":
            denied.add(llm_name)
            continue
        current = approvals.get(llm_name)
        if current is None or _MCP_SCOPE_RANK.get(decision, 0) > _MCP_SCOPE_RANK.get(
            current, 0
        ):
            approvals[llm_name] = decision
    stamps = dict(approvals)
    for name in denied:
        stamps.setdefault(name, "deny")

    ordinary_decisions = ApprovalDecisions(stamps)
    ordinary_decisions.observation_contexts = dict(
        getattr(decisions, "observation_contexts", {})
    )
    ordinary_decisions.observation_aliases = dict(
        getattr(decisions, "observation_aliases", {})
    )
    ordinary_decisions.observation_legacy_keys = frozenset(
        getattr(decisions, "observation_legacy_keys", ())
    )
    ordinary_decisions.unresolved_keys = frozenset(
        str(getattr(row, "llm_name", "") or "")
        for row in ordinary
        if stamps.get(str(getattr(row, "llm_name", "") or "")) == "deny"
        and _decision_for(row) == "deny"
        and _unanswered_for(row)
    )
    provider.apply_batch_decisions(run_id, ordinary_decisions)
    if owd:
        stamp_one_way_door_rows(
            run_id,
            owd,
            _decision_for,
            getattr(provider, "stamp_one_way_door_call", None),
            unanswered_for=_unanswered_for,
            by_llm_name=True,
        )


def builtin_one_way_door_fields(
    server_key: str,
    tool_name: str,
    args: Mapping[str, Any] | None,
    tags: Sequence[str],
    default_reason: str,
) -> tuple[bool, str, tuple[str, ...], str]:
    """Return ``(is_owd, reason, options, warning)`` for a builtin review row."""
    match = classify_invocation_one_way_door(
        server_key, tool_name, args, tags=tags, source="builtin"
    )
    if match is None:
        return False, default_reason, ("approve_once", "approve_session", "deny"), ""
    return True, ONE_WAY_DOOR_REASON, ONE_WAY_DOOR_OPTIONS, format_one_way_door_warning(match)


def classify_tool_one_way_door(
    server_key: str,
    tool_name: str,
    tags: Sequence[str] = (),
    *,
    source: str = "",
) -> OneWayDoorMatch | None:
    """Evaluate Layer-A (static tool-level) one-way-door classification.

    Args:
        server_key: Stable server identifier (e.g. ``local:github``).
        tool_name: Advertised tool name.
        tags: Normalized or raw tool tags (including propagated ``destructive``).
        source: Optional catalog source (``local``, ``server``, ``builtin``).

    Returns:
        A ``OneWayDoorMatch`` with ``scope="tool"`` if classified, else ``None``.
    """
    normalized_tags = {str(tag).strip().lower() for tag in tags if tag}
    if normalized_tags & ONE_WAY_DOOR_TAGS:
        return OneWayDoorMatch(
            category="destructive_tool",
            reason="tool is tagged destructive/irreversible",
            scope="tool",
            label="Destructive tool",
        )
    if (server_key, tool_name) in _permission_store.ONE_WAY_DOOR_TOOLS or (
        server_key,
        tool_name,
    ) in ONE_WAY_DOOR_TOOLS:
        return OneWayDoorMatch(
            category="destructive_tool",
            reason=f"registered one-way-door tool '{tool_name}'",
            scope="tool",
            label="Destructive tool",
        )
    clean_name = tool_name.strip()
    if (
        _is_external_mcp_server(server_key, source)
        and not (normalized_tags & _READ_ONLY_TAGS)
        and _EXTERNAL_ONE_WAY_DOOR_NAME_RE.match(clean_name)
    ):
        if _EXTERNAL_GIT_NAME_RE.match(clean_name):
            return OneWayDoorMatch(
                category="git_irreversible",
                reason=f"external destructive git tool '{clean_name}'",
                scope="tool",
                label="Irreversible git action",
            )
        if _EXTERNAL_PUBLISH_NAME_RE.match(clean_name):
            return OneWayDoorMatch(
                category="external_publish_or_send",
                reason=f"external publish/send tool '{clean_name}'",
                scope="tool",
                label="External publish/send",
            )
        return OneWayDoorMatch(
            category="destructive_tool",
            reason=f"external destructive tool '{clean_name}'",
            scope="tool",
            label="Destructive tool",
        )
    return None


def _split_flags_and_positionals(
    args: Sequence[str],
    *,
    value_options: frozenset[str] = frozenset(),
    short_value_opts: frozenset[str] = frozenset(),
) -> tuple[str, set[str], list[str], list[str]]:
    """Split args around ``--`` into short letters, long flags, pre/post positionals."""
    short_letters: list[str] = []
    long_flags: set[str] = set()
    pre_pos: list[str] = []
    post_pos: list[str] = []
    after_double_dash = False
    index = 0
    while index < len(args):
        token = args[index]
        if after_double_dash:
            post_pos.append(token)
            index += 1
            continue
        if token == "--":
            after_double_dash = True
            index += 1
            continue
        if token.startswith("--"):
            long_flags.add(token)
            if token in value_options and index + 1 < len(args):
                index += 2
                continue
            index += 1
            continue
        if token.startswith("-") and len(token) > 1:
            if short_value_opts:
                consumed_next = False
                for pos, ch in enumerate(token[1:], start=1):
                    short_letters.append(ch)
                    if ch in short_value_opts:
                        if pos == len(token) - 1 and index + 1 < len(args):
                            consumed_next = True
                        break
                index += 2 if consumed_next else 1
                continue
            short_letters.append(token[1:])
            if token in value_options and index + 1 < len(args):
                index += 2
                continue
            index += 1
            continue
        pre_pos.append(token)
        index += 1
    return "".join(short_letters), long_flags, pre_pos, post_pos


def _skip_global_options(
    args: Sequence[str], arg_options: frozenset[str]
) -> tuple[str | None, list[str]]:
    """Skip leading command-wide options to surface ``(subcommand, subargs)``."""
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--":
            index += 1
            break
        if token in arg_options:
            index += 2
            continue
        if token.startswith("-"):
            index += 1
            continue
        return token, list(args[index + 1 :])
    if index < len(args):
        return args[index], list(args[index + 1 :])
    return None, []


def _classify_sql_text(
    text: str, *, strict_truncate: bool = True
) -> OneWayDoorMatch | None:
    """Classify destructive SQL DDL/DML statements in ``text``."""
    if not text or not text.strip():
        return None
    cleaned = _SQL_BLOCK_COMMENT_RE.sub(" ", text)
    cleaned = _SQL_LINE_COMMENT_RE.sub(" ", cleaned)
    if _SQL_DROP_RE.search(cleaned):
        return OneWayDoorMatch(
            category="database_destructive",
            reason="destructive SQL DROP statement",
            scope="invocation",
            label="Destructive database operation",
        )
    truncate_re = _SQL_TRUNCATE_TABLE_RE if strict_truncate else _SQL_TRUNCATE_LOOSE_RE
    if truncate_re.search(cleaned):
        return OneWayDoorMatch(
            category="database_destructive",
            reason="destructive SQL TRUNCATE statement",
            scope="invocation",
            label="Destructive database operation",
        )
    for statement in cleaned.split(";"):
        if _SQL_DELETE_FROM_RE.search(statement) and not _SQL_WHERE_RE.search(
            statement
        ):
            return OneWayDoorMatch(
                category="database_destructive",
                reason="unguarded SQL DELETE FROM without WHERE clause",
                scope="invocation",
                label="Destructive database operation",
            )
    return None


def _is_loopback_target(target: str, *, allow_httpie_colon: bool = False) -> bool:
    """Return True when ``target`` clearly resolves to a loopback host."""
    candidate = target.strip()
    if not candidate:
        return False
    if allow_httpie_colon and _HTTPIE_COLON_SHORTHAND_RE.fullmatch(candidate):
        # HTTPie shorthand ``:8000/path`` (strictly optional port + optional path)
        # targets localhost; reject ``:@evil.com`` and never allow for curl.
        return True
    if "://" not in candidate:
        candidate = f"http://{candidate}"
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return False
    host = (parsed.hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS


def _classify_curl(args: Sequence[str]) -> OneWayDoorMatch | None:
    """Classify non-loopback mutating ``curl`` invocations."""
    mutating = False
    non_loopback_override = False
    targets: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--":
            targets.extend(args[index + 1 :])
            break
        if token.startswith("--"):
            opt, has_eq, eq_val = token.partition("=")
            if opt == "--url":
                if has_eq:
                    if eq_val:
                        targets.append(eq_val)
                    index += 1
                else:
                    if index + 1 < len(args):
                        targets.append(args[index + 1])
                    index += 2
                continue
            if opt == "--request":
                val = eq_val if has_eq else (args[index + 1] if index + 1 < len(args) else "")
                if val.strip().upper() in _MUTATING_HTTP_METHODS:
                    mutating = True
                index += 1 if has_eq else 2
                continue
            if opt in _CURL_DATA_LONG_OPTIONS:
                mutating = True
                index += 1 if has_eq else 2
                continue
            if opt in _CURL_NON_LOOPBACK_LONG_OPTIONS or opt.startswith("--socks"):
                non_loopback_override = True
                index += 1 if has_eq else 2
                continue
            if opt in _CURL_LONG_VALUE_OPTIONS:
                index += 1 if has_eq else 2
                continue
            index += 1
            continue
        if token.startswith("-") and len(token) > 1:
            consumed_next = False
            for pos, ch in enumerate(token[1:], start=1):
                if ch not in _CURL_SHORT_VALUE_CHARS:
                    continue
                inline_val = token[pos + 1 :]
                if inline_val:
                    val = inline_val
                else:
                    val = args[index + 1] if index + 1 < len(args) else ""
                    consumed_next = True
                if ch == "X":
                    if val.strip().upper() in _MUTATING_HTTP_METHODS:
                        mutating = True
                elif ch in {"d", "F", "T"}:
                    mutating = True
                elif ch == "x":
                    non_loopback_override = True
                break
            index += 2 if consumed_next else 1
            continue
        targets.append(token)
        index += 1

    if not mutating:
        return None
    if (
        not non_loopback_override
        and targets
        and all(_is_loopback_target(target, allow_httpie_colon=False) for target in targets)
    ):
        return None
    return OneWayDoorMatch(
        category="external_publish_or_send",
        reason="non-loopback mutating HTTP request (curl)",
        scope="invocation",
        label="External publish/send",
    )


def _classify_httpie(args: Sequence[str]) -> OneWayDoorMatch | None:
    """Classify non-loopback mutating HTTPie (``http``/``https``) invocations."""
    non_loopback_override = False
    positionals: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--":
            positionals.extend(args[index + 1 :])
            break
        if token.startswith("--"):
            opt, has_eq, _ = token.partition("=")
            if opt == "--proxy":
                non_loopback_override = True
                index += 1 if has_eq else 2
                continue
            if opt in _HTTPIE_VALUE_OPTIONS:
                index += 1 if has_eq else 2
                continue
            index += 1
            continue
        if token.startswith("-") and len(token) > 1:
            if token in _HTTPIE_VALUE_OPTIONS:
                index += 2
                continue
            index += 1
            continue
        positionals.append(token)
        index += 1

    if not positionals:
        return None
    method = ""
    rest = positionals
    if positionals[0].upper() in _HTTP_METHODS:
        method = positionals[0].upper()
        rest = positionals[1:]
    if not rest:
        return None
    url = rest[0]
    items = rest[1:]
    has_data_item = any(
        ("=" in item and not item.startswith("==")) or "@" in item
        for item in items
        if not item.startswith(":")
    )
    effective_method = method or ("POST" if has_data_item else "GET")
    if effective_method not in _MUTATING_HTTP_METHODS:
        return None
    if not non_loopback_override and _is_loopback_target(url, allow_httpie_colon=True):
        return None
    return OneWayDoorMatch(
        category="external_publish_or_send",
        reason=f"non-loopback mutating HTTP {effective_method} request (http)",
        scope="invocation",
        label="External publish/send",
    )


def _classify_git(args: Sequence[str]) -> OneWayDoorMatch | None:
    """Classify irreversible ``git`` subcommands after skipping global flags."""
    subcmd, subargs = _skip_global_options(args, _GIT_GLOBAL_ARG_OPTIONS)
    if not subcmd:
        return None
    if subcmd == "push":
        short_flags, long_flags, pre_pos, post_pos = _split_flags_and_positionals(
            subargs,
            value_options=frozenset({"--push-option", "--repo", "--receive-pack", "--exec"}),
            short_value_opts=frozenset({"o"}),
        )
    elif subcmd == "clean":
        short_flags, long_flags, pre_pos, post_pos = _split_flags_and_positionals(
            subargs,
            value_options=frozenset({"--exclude"}),
            short_value_opts=frozenset({"e"}),
        )
    elif subcmd == "branch":
        short_flags, long_flags, pre_pos, post_pos = _split_flags_and_positionals(
            subargs,
            value_options=frozenset(
                {
                    "--set-upstream-to",
                    "--contains",
                    "--no-contains",
                    "--merged",
                    "--no-merged",
                    "--sort",
                    "--format",
                    "--points-at",
                }
            ),
            short_value_opts=frozenset({"u"}),
        )
    elif subcmd == "checkout":
        short_flags, long_flags, pre_pos, post_pos = _split_flags_and_positionals(
            subargs,
            value_options=frozenset({"--orphan", "--conflict", "--pathspec-from-file"}),
            short_value_opts=frozenset({"b", "B", "U"}),
        )
    elif subcmd == "restore":
        short_flags, long_flags, pre_pos, post_pos = _split_flags_and_positionals(
            subargs,
            value_options=frozenset({"--source", "--conflict", "--pathspec-from-file"}),
            short_value_opts=frozenset({"s"}),
        )
    else:
        short_flags, long_flags, pre_pos, post_pos = _split_flags_and_positionals(subargs)

    if subcmd == "push":
        if (
            "n" in short_flags
            or "--dry-run" in long_flags
            or "h" in short_flags
            or "--help" in long_flags
        ):
            return None
        is_force_or_delete = (
            "f" in short_flags
            or "d" in short_flags
            or bool(
                long_flags
                & {
                    "--force",
                    "--force-with-lease",
                    "--force-if-includes",
                    "--delete",
                    "--mirror",
                }
            )
            or any(flag.startswith("--force-with-lease=") for flag in long_flags)
            or any(
                ref.startswith(("+", ":")) for ref in (*pre_pos[1:], *post_pos)
            )
        )
        reason = (
            "destructive git push (force, delete, or mirror)"
            if is_force_or_delete
            else "git push publishes commits to a remote repository"
        )
        return OneWayDoorMatch(
            category="git_irreversible",
            reason=reason,
            scope="invocation",
            label="Irreversible git action",
        )

    if subcmd == "reset" and "--hard" in long_flags:
        return OneWayDoorMatch(
            category="git_irreversible",
            reason="git reset --hard discards uncommitted work",
            scope="invocation",
            label="Irreversible git action",
        )

    if subcmd == "clean":
        if ("f" in short_flags or "--force" in long_flags) and not (
            "n" in short_flags or "--dry-run" in long_flags
        ):
            return OneWayDoorMatch(
                category="git_irreversible",
                reason="git clean -f permanently deletes untracked files",
                scope="invocation",
                label="Irreversible git action",
            )

    if subcmd == "branch":
        if "D" in short_flags or (
            ("--delete" in long_flags or "d" in short_flags)
            and ("--force" in long_flags or "f" in short_flags)
        ):
            return OneWayDoorMatch(
                category="git_irreversible",
                reason="git branch -D force-deletes a branch",
                scope="invocation",
                label="Irreversible git action",
            )

    if subcmd == "checkout":
        if (
            "f" in short_flags
            or "--force" in long_flags
            or "." in post_pos
            or "." in pre_pos
        ):
            return OneWayDoorMatch(
                category="git_irreversible",
                reason="git checkout discards working-tree modifications",
                scope="invocation",
                label="Irreversible git action",
            )

    if subcmd == "restore":
        is_worktree_explicit = "W" in short_flags or "--worktree" in long_flags
        is_staged_only = "S" in short_flags or "--staged" in long_flags
        if is_worktree_explicit or (
            not is_staged_only and ("." in pre_pos or "." in post_pos)
        ):
            return OneWayDoorMatch(
                category="git_irreversible",
                reason="git restore overwrites working-tree files",
                scope="invocation",
                label="Irreversible git action",
            )

    return None


def _classify_external_cli(base: str, args: Sequence[str]) -> OneWayDoorMatch | None:
    """Classify cloud, package, container, and VCS external-publish CLIs."""
    if base in _MAIL_COMMANDS:
        return OneWayDoorMatch(
            category="external_publish_or_send",
            reason=f"external email send ({base})",
            scope="invocation",
            label="External publish/send",
        )

    if base == "curl":
        return _classify_curl(args)

    if base in {"http", "https"}:
        return _classify_httpie(args)

    if base == "gh":
        subcmd, subargs = _skip_global_options(args, _GH_GLOBAL_ARG_OPTIONS)
        action, _ = _skip_global_options(subargs, _GH_GLOBAL_ARG_OPTIONS)
        if subcmd == "pr" and action == "merge":
            return OneWayDoorMatch(
                category="external_publish_or_send",
                reason="gh pr merge merges a remote pull request",
                scope="invocation",
                label="External publish/send",
            )
        if subcmd == "release" and action in {"create", "delete"}:
            return OneWayDoorMatch(
                category="external_publish_or_send",
                reason=f"gh release {action} modifies remote releases",
                scope="invocation",
                label="External publish/send",
            )
        if subcmd == "repo" and action == "delete":
            return OneWayDoorMatch(
                category="external_publish_or_send",
                reason="gh repo delete permanently deletes a remote repository",
                scope="invocation",
                label="External publish/send",
            )
        return None

    if base in {"npm", "pnpm", "yarn"}:
        pkg_global_opts = {
            "npm": _NPM_GLOBAL_ARG_OPTIONS,
            "pnpm": _PNPM_GLOBAL_ARG_OPTIONS,
            "yarn": _YARN_GLOBAL_ARG_OPTIONS,
        }[base]
        subcmd, subargs = _skip_global_options(args, pkg_global_opts)
        if subcmd == "publish" and "--dry-run" not in subargs:
            return OneWayDoorMatch(
                category="external_publish_or_send",
                reason=f"{base} publish uploads a package to a registry",
                scope="invocation",
                label="External publish/send",
            )
        return None

    if base == "twine":
        subcmd, _ = _skip_global_options(args, frozenset())
        if subcmd == "upload":
            return OneWayDoorMatch(
                category="external_publish_or_send",
                reason="twine upload publishes distributions to a package index",
                scope="invocation",
                label="External publish/send",
            )
        return None

    if base == "cargo":
        subcmd, subargs = _skip_global_options(args, _CARGO_GLOBAL_ARG_OPTIONS)
        if subcmd == "publish" and "--dry-run" not in subargs:
            return OneWayDoorMatch(
                category="external_publish_or_send",
                reason="cargo publish publishes a crate to a registry",
                scope="invocation",
                label="External publish/send",
            )
        return None

    if base == "gem":
        subcmd, _ = _skip_global_options(args, frozenset())
        if subcmd == "push":
            return OneWayDoorMatch(
                category="external_publish_or_send",
                reason="gem push publishes a gem to a registry",
                scope="invocation",
                label="External publish/send",
            )
        return None

    if base in {"docker", "podman"}:
        subcmd, subargs = _skip_global_options(args, _DOCKER_GLOBAL_ARG_OPTIONS)
        if subcmd == "push":
            return OneWayDoorMatch(
                category="external_publish_or_send",
                reason=f"{base} push uploads an image to a registry",
                scope="invocation",
                label="External publish/send",
            )
        if subcmd in {"system", "volume", "image"}:
            action, _ = _skip_global_options(subargs, frozenset())
            if action == "prune":
                return OneWayDoorMatch(
                    category="external_publish_or_send",
                    reason=f"{base} {subcmd} prune removes containers/volumes/images",
                    scope="invocation",
                    label="External publish/send",
                )
        if subcmd == "rm":
            short_flags, long_flags, _, _ = _split_flags_and_positionals(subargs)
            if "f" in short_flags or "--force" in long_flags:
                return OneWayDoorMatch(
                    category="external_publish_or_send",
                    reason=f"{base} rm -f force-removes containers",
                    scope="invocation",
                    label="External publish/send",
                )
        return None

    if base == "kubectl":
        subcmd, _ = _skip_global_options(args, _KUBECTL_GLOBAL_ARG_OPTIONS)
        if subcmd in {"delete", "apply"}:
            return OneWayDoorMatch(
                category="external_publish_or_send",
                reason=f"kubectl {subcmd} mutates cluster resources",
                scope="invocation",
                label="External publish/send",
            )
        return None

    if base in {"terraform", "tofu"}:
        subcmd, _ = _skip_global_options(args, frozenset())
        if subcmd in {"destroy", "apply"}:
            return OneWayDoorMatch(
                category="external_publish_or_send",
                reason=f"{base} {subcmd} mutates infrastructure",
                scope="invocation",
                label="External publish/send",
            )
        return None

    if base == "aws":
        service, service_args = _skip_global_options(args, _AWS_GLOBAL_ARG_OPTIONS)
        if service == "s3":
            action, _ = _skip_global_options(service_args, _AWS_GLOBAL_ARG_OPTIONS)
            if action in {"rm", "rb"}:
                return OneWayDoorMatch(
                    category="external_publish_or_send",
                    reason=f"aws s3 {action} deletes remote S3 objects or buckets",
                    scope="invocation",
                    label="External publish/send",
                )
        return None

    return None


def _extract_nested_shell_command(args: Sequence[str]) -> str | None:
    """Extract the inline command string from ``sh/bash/zsh/fish -c|--command``."""
    saw_c = False
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--":
            if saw_c and index + 1 < len(args):
                return args[index + 1]
            return None
        if token.startswith("--command="):
            return token.split("=", 1)[1]
        if token == "--command":
            return args[index + 1] if index + 1 < len(args) else None
        if token in _SHELL_VALUE_OPTIONS:
            index += 2
            continue
        if token.startswith(("--rcfile=", "--init-file=")):
            index += 1
            continue
        if token.startswith("--"):
            index += 1
            continue
        if len(token) > 1 and token[0] in {"-", "+"}:
            if token[0] == "-" and "c" in token[1:]:
                saw_c = True
            if token[-1] in {"o", "O"}:
                index += 2
                continue
            index += 1
            continue
        return token if saw_c else None
    return None


def _extract_xargs_target(args: Sequence[str]) -> list[str]:
    """Strip ``xargs`` options (including combined short flags) and return target."""
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--":
            return list(args[index + 1 :])
        if token.startswith("--"):
            opt, has_eq, _ = token.partition("=")
            if opt in _XARGS_LONG_ARG_OPTIONS and not has_eq:
                index += 2
                continue
            index += 1
            continue
        if token.startswith("-") and len(token) > 1:
            consumed_next = False
            for pos, ch in enumerate(token[1:], start=1):
                if ch in _XARGS_SHORT_REQUIRED_ARG_CHARS:
                    if pos == len(token) - 1:
                        consumed_next = True
                    break
                if ch in _XARGS_SHORT_OPTIONAL_ARG_CHARS:
                    break
            index += 2 if consumed_next else 1
            continue
        return list(args[index:])
    return []


def _extract_env_split_string(tokens: Sequence[str]) -> str | None:
    """Detect ``env -S <payload>`` / ``env --split-string=<payload>`` before wrapper strip."""
    from tldw_chatbook.Tools.raw_cli_executor import (
        _HARDLINE_WRAPPERS,
        _WRAPPER_ARG_OPTIONS,
        _basename,
    )

    index = 0
    while index < len(tokens):
        token = tokens[index]
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", token):
            index += 1
            continue
        base = _basename(token).lower()
        if base == "env":
            env_idx = index + 1
            while env_idx < len(tokens):
                env_tok = tokens[env_idx]
                if env_tok == "--":
                    break
                if env_tok.startswith("--split-string="):
                    return env_tok.split("=", 1)[1]
                if env_tok in {"-S", "--split-string"}:
                    return tokens[env_idx + 1] if env_idx + 1 < len(tokens) else None
                if env_tok in _ENV_ARG_OPTIONS:
                    env_idx += 2
                    continue
                if env_tok.startswith("--"):
                    env_idx += 1
                    continue
                if env_tok.startswith("-") and len(env_tok) > 1:
                    for pos, ch in enumerate(env_tok[1:], start=1):
                        if ch == "S":
                            inline = env_tok[pos + 1 :]
                            if inline:
                                return inline
                            return (
                                tokens[env_idx + 1]
                                if env_idx + 1 < len(tokens)
                                else None
                            )
                        if ch in {"u", "C", "P"}:
                            if pos == len(env_tok) - 1:
                                env_idx += 1
                            break
                    env_idx += 1
                    continue
                break
            return None
        if base in _HARDLINE_WRAPPERS:
            arg_options = _WRAPPER_ARG_OPTIONS.get(base, frozenset())
            index += 1
            while index < len(tokens) and tokens[index].startswith("-"):
                opt = tokens[index]
                index += 1
                if opt in arg_options and index < len(tokens):
                    index += 1
            continue
        break
    return None


def _command_base(tokens: list[str]) -> str:
    """Return lowercased wrapper-stripped command basename for ``tokens``."""
    from tldw_chatbook.Tools.raw_cli_executor import _basename, _strip_wrappers

    stripped = _strip_wrappers(tokens)
    return _basename(stripped[0]).lower() if stripped else ""


def _classify_simple_command(
    tokens: list[str], *, depth: int, allow_echo_sql: bool = False
) -> OneWayDoorMatch | None:
    """Classify one wrapper-stripped simple shell command."""
    from tldw_chatbook.Tools.raw_cli_executor import _basename, _strip_wrappers

    if depth < _MAX_SHELL_DEPTH:
        env_split = _extract_env_split_string(tokens)
        if env_split:
            env_match = _classify_shell_text(env_split, depth=depth + 1)
            if env_match is not None:
                return env_match

    stripped = _strip_wrappers(tokens)
    if not stripped:
        return None
    base = _basename(stripped[0]).lower()
    args = stripped[1:]

    if depth < _MAX_SHELL_DEPTH:
        if base in _NESTED_SHELLS:
            nested_cmd = _extract_nested_shell_command(args)
            if nested_cmd:
                nested_match = _classify_shell_text(nested_cmd, depth=depth + 1)
                if nested_match is not None:
                    return nested_match
        if base == "eval" and args:
            eval_match = _classify_shell_text(" ".join(args), depth=depth + 1)
            if eval_match is not None:
                return eval_match
        if base == "xargs":
            target_tokens = _extract_xargs_target(args)
            if target_tokens:
                target_match = _classify_simple_command(target_tokens, depth=depth + 1)
                if target_match is not None:
                    return target_match

    if base == "rm":
        short_flags, long_flags, _, _ = _split_flags_and_positionals(args)
        if (
            "r" in short_flags
            or "R" in short_flags
            or "f" in short_flags
            or "--recursive" in long_flags
            or "--force" in long_flags
        ):
            return OneWayDoorMatch(
                category="destructive_delete",
                reason="recursive or forced file deletion (rm)",
                scope="invocation",
                label="Destructive delete",
            )

    if base in _SHRED_COMMANDS:
        return OneWayDoorMatch(
            category="destructive_delete",
            reason=f"irreversible file erasure ({base})",
            scope="invocation",
            label="Destructive delete",
        )

    if base == "find":
        if "-delete" in args:
            return OneWayDoorMatch(
                category="destructive_delete",
                reason="bulk deletion via find -delete",
                scope="invocation",
                label="Destructive delete",
            )
        if depth < _MAX_SHELL_DEPTH:
            for pos, flag in enumerate(args):
                if flag not in {"-exec", "-execdir"}:
                    continue
                exec_tokens: list[str] = []
                for tok in args[pos + 1 :]:
                    if tok in {";", "+"}:
                        break
                    exec_tokens.append(tok)
                if exec_tokens:
                    exec_match = _classify_simple_command(exec_tokens, depth=depth + 1)
                    if exec_match is not None:
                        return exec_match

    if base == "git":
        git_match = _classify_git(args)
        if git_match is not None:
            return git_match
        subcmd, _ = _skip_global_options(args, _GIT_GLOBAL_ARG_OPTIONS)
        if subcmd in _GIT_NON_SQL_SUBCOMMANDS:
            return None

    external_match = _classify_external_cli(base, args)
    if external_match is not None:
        return external_match

    if base in _DB_CLI_COMMANDS or (allow_echo_sql and base in _PIPE_SQL_PRODUCERS):
        for arg in args:
            sql_match = _classify_sql_text(arg, strict_truncate=False)
            if sql_match is not None:
                return sql_match
    elif base not in _NON_SQL_TEXT_COMMANDS:
        for arg in args:
            sql_match = _classify_sql_text(arg, strict_truncate=True)
            if sql_match is not None:
                return sql_match

    return None


def _classify_shell_text(command: str, *, depth: int) -> OneWayDoorMatch | None:
    """Split a shell command string into simple commands and classify each."""
    from tldw_chatbook.Tools.raw_cli_executor import _split_simple_commands

    if not isinstance(command, str) or not command.strip():
        return None
    simple_commands = _split_simple_commands(command)
    has_db_cli = any(_command_base(cmd) in _DB_CLI_COMMANDS for cmd in simple_commands)
    for simple_tokens in simple_commands:
        match = _classify_simple_command(
            simple_tokens, depth=depth, allow_echo_sql=has_db_cli
        )
        if match is not None:
            return match
    return None


def classify_shell_command_one_way_door(command: str) -> OneWayDoorMatch | None:
    """Classify a raw shell command string for Layer-B one-way-door effects.

    Args:
        command: Shell command text (after any hook argument transforms).

    Returns:
        A ``OneWayDoorMatch`` with ``scope="invocation"`` if classified, else ``None``.
    """
    return _classify_shell_text(command, depth=0)


def classify_invocation_one_way_door(
    server_key: str,
    tool_name: str,
    args: Mapping[str, Any] | None = None,
    *,
    tags: Sequence[str] = (),
    source: str = "",
) -> OneWayDoorMatch | None:
    """Evaluate Layer-A (tool) and Layer-B (final arguments) one-way-door checks.

    Args:
        server_key: Stable owning server key.
        tool_name: Advertised tool name.
        args: Final post-hook argument mapping (or ``None``).
        tags: Tool tags (including propagated MCP annotations).
        source: Optional catalog source (``local``, ``server``, ``builtin``).

    Returns:
        A ``OneWayDoorMatch`` if either layer classifies the call, else ``None``.
    """
    tool_match = classify_tool_one_way_door(
        server_key, tool_name, tags, source=source
    )
    if tool_match is not None:
        return tool_match

    if not isinstance(args, Mapping) or not args:
        return None

    tool_lower = tool_name.strip().lower()
    normalized_tags = {str(tag).strip().lower() for tag in tags if tag}

    if tool_lower in _SHELL_TOOL_NAMES:
        for key in _CMD_ARG_KEYS:
            value = args.get(key)
            if isinstance(value, str):
                match = classify_shell_command_one_way_door(value)
                if match is not None:
                    return match
        return None

    if normalized_tags & _READ_ONLY_TAGS:
        return None

    for key in _SQL_ARG_KEYS:
        value = args.get(key)
        if isinstance(value, str):
            sql_match = _classify_sql_text(value, strict_truncate=False)
            if sql_match is not None:
                return sql_match

    if not tool_lower.startswith(_SEARCH_TOOL_PREFIXES):
        for key in _QUERY_ARG_KEYS:
            value = args.get(key)
            if isinstance(value, str):
                sql_match = _classify_sql_text(value, strict_truncate=True)
                if sql_match is not None:
                    return sql_match

    is_shell_capable = (
        "shell" in tool_lower
        or "exec" in tool_lower
        or "process" in normalized_tags
    )
    for key in _CMD_ARG_KEYS:
        value = args.get(key)
        if not isinstance(value, str):
            continue
        if is_shell_capable:
            shell_match = classify_shell_command_one_way_door(value)
            if shell_match is not None:
                return shell_match
        else:
            sql_match = _classify_sql_text(value, strict_truncate=True)
            if sql_match is not None:
                return sql_match

    return None


def is_one_way_door_tool_call(
    classify_one_way_door: Callable[[Any], Any] | None,
    call: Any,
) -> bool:
    """Return True when runtime ``call`` matches ADR-419 Layer A or Layer B."""
    if classify_one_way_door is not None:
        return classify_one_way_door(call) is not None
    if classify_invocation_one_way_door("", call.name, call.args) is not None:
        return True
    if call.name.startswith("mcp__"):
        parts = call.name[5:].split("__", 1)
        if len(parts) == 2 and parts[0] and parts[1]:
            return (
                classify_invocation_one_way_door(
                    f"local:{parts[0]}", parts[1], call.args, source="local"
                )
                is not None
            )
    return False
