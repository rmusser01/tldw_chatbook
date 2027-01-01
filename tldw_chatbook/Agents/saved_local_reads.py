"""Private, independently revocable Console read grants (ADR-440)."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import portalocker
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from tldw_chatbook.MCP.permission_store import definition_hash
from tldw_chatbook.Tools.remote_root_types import is_remote, local_root_path
from tldw_chatbook.Utils.private_paths import (
    atomic_private_write_text,
    open_private_binary,
    open_private_lock_stream,
)

from .run_context import current_read_destination

if TYPE_CHECKING:
    from tldw_chatbook.MCP.hub_tool_catalog import HubTool
    from tldw_chatbook.MCP.permission_store import EffectiveToolState

    from .local_tool_provider import LocalToolProvider, _LocalGateDecision
    from .mcp_tool_provider import MCPPendingCall

LIFETIME = 30 * 86400
_MAX_BYTES = 2**20


class ReadScope(BaseModel):
    """Exact authority. Model and file contents deliberately do not participate."""

    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, str_min_length=1
    )
    workspace: str
    binding: str
    folder: str
    identity: str
    profile: str
    definition: str
    path: str
    provider: str
    endpoint: str


class ReadRequest(BaseModel):
    """Inclusive interval. A missing last line means all future lines as well."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    scope: ReadScope
    first: int = Field(gt=0)
    last: int | None

    @model_validator(mode="after")
    def ordered(self) -> ReadRequest:
        if self.last is not None and self.last < self.first:
            raise ValueError("inverted interval")
        return self

    @property
    def lines(self) -> str:
        return (
            f"{self.first}–{self.last}"
            if self.last is not None
            else f"{self.first} to end of file"
        )

    @property
    def description(self) -> str:
        s = self.scope
        return (
            f"Workspace {s.workspace} · Folder {s.folder} ({s.binding}) · Profile {s.profile}\n"
            f"File {s.path} · Lines {self.lines}\nDestination {s.provider} · {s.endpoint}"
        )

    @property
    def notice(self) -> str:
        future = " This includes lines added later." if self.last is None else ""
        return (
            f"{self.description}\n“Remember this read” allows 30 days of reads, including later edits and regular files "
            f"that replace this file at the same path.{future} Helpers sharing this workspace, "
            "folder, profile and destination can reuse it unless their own policy requires confirmation. "
            "Remove in Settings → Tools & MCP → Permissions."
        )


class Grant(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )
    id: str = Field(pattern="^[0-9a-f]{32}$")
    request: ReadRequest
    expires: float
    paused: bool = False


_GRANTS = TypeAdapter(list[Grant])


class ReadApprovals:
    """Store only local decisions. Read the latest file on each authorization."""

    def __init__(
        self, path: Path, profile: str, *, kill_switch: Callable[[], bool] | None = None
    ):
        self.path = path
        self.profile = profile
        self._kill_switch = kill_switch

    @classmethod
    def for_service(
        cls, service: Any, profile: str = "default"
    ) -> ReadApprovals | None:
        """Share the location between Console and the Settings workbench."""
        path = getattr(getattr(service, "permission_store", None), "path", None)
        if isinstance(path, Path):
            # The general invocation callback tolerates store errors. Reuse of
            # saved consent requires a successful, live check instead.
            return cls(
                path.with_name("local_read_approvals.json"),
                profile,
                kill_switch=lambda: service.get_kill_switch(),
            )
        return None

    def settings_rows(
        self, payload: dict, kill_switch: bool
    ) -> tuple[tuple[str, str], ...]:
        """Show all profiles so the Console link always reaches the contributing grants."""
        from tldw_chatbook.MCP.permission_store import resolve_effective_state_by_key

        rows = []
        now = time.time()
        for grant in self.list_grants():
            if grant.expires <= now:
                continue
            state = resolve_effective_state_by_key(
                payload,
                "local:__local__",
                "fs_read",
                profile_id=grant.request.scope.profile,
            )
            expires = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(grant.expires))
            status = (
                "Paused · "
                if grant.paused or kill_switch or state.state == "deny"
                else ""
            )
            rows.append(
                (grant.id, f"{status}Expires {expires}\n{grant.request.description}")
            )
        return tuple(rows)

    def list_grants(self) -> list[Grant]:
        try:
            with open_private_binary(self.path) as opened:
                data = opened.stream.read(_MAX_BYTES + 1)
        except FileNotFoundError:
            return []
        if len(data) > _MAX_BYTES:
            raise ValueError("read approval store too large")
        return _GRANTS.validate_json(data)

    def _update(self, *, add: Grant | None = None, remove: str | None = None) -> None:
        with open_private_lock_stream(self.path.with_suffix(".lock")) as lock:
            portalocker.lock(lock, portalocker.LOCK_EX | portalocker.LOCK_NB)
            grants = [
                g
                for g in self.list_grants()
                if g.id != remove and g.expires > time.time()
            ]
            if add:
                grants.append(add)
            data = _GRANTS.dump_json(grants)
            if (
                len(data) > _MAX_BYTES
                or not atomic_private_write_text(self.path, data.decode()).usable
            ):
                raise OSError("could not update read approvals")

    def remember(self, request: ReadRequest) -> None:
        self._update(
            add=Grant(
                id=uuid.uuid4().hex, request=request, expires=time.time() + LIFETIME
            )
        )

    def remove(self, grant_id: str) -> None:
        self._update(remove=grant_id)

    def coverage(
        self, request: ReadRequest, *, now: float | None = None
    ) -> tuple[ReadRequest, ...]:
        """Walk only the contiguous prefix, reporting each contributing range."""
        now = time.time() if now is None else now
        candidates = (
            g.request
            for g in self.list_grants()
            if not g.paused and now < g.expires and g.request.scope == request.scope
        )
        cursor = request.first
        used = []
        for row in sorted(candidates, key=lambda item: item.first):
            if row.first > cursor:
                break
            if row.last is not None and row.last < cursor:
                continue
            used.append(row)
            if row.last is None or (
                request.last is not None and row.last >= request.last
            ):
                return tuple(used)
            cursor = row.last + 1
        return ()

    def capture(
        self,
        owner: LocalToolProvider,
        args: dict,
        hub: HubTool,
        state: EffectiveToolState,
    ) -> ReadRequest | None:
        """Rebuild from the acting run and the provider's existing path policy."""
        from tldw_chatbook.Chat.approval_presentation import _looks_sensitive
        from tldw_chatbook.Chat.console_project_instructions import (
            canonical_provider_endpoint_identity,
        )
        from tldw_chatbook.MCP.permission_store import ALWAYS_ASK_TOOLS

        if (
            state.state != "ask"
            or (hub.server_key, hub.name) in ALWAYS_ASK_TOOLS
            or state.config_changed
            or state.risk_floored
            or state.one_way_door
            or state.origin not in {"global_default", "server_default", "tool_override"}
            or (
                self._kill_switch()
                if self._kill_switch
                else owner._kill_switch_engaged()
            )
            or not hasattr(os, "O_NOFOLLOW")
            or os.open not in os.supports_dir_fd
        ):
            return None
        destination = current_read_destination()
        if not destination:
            return None
        provider, url = destination
        if not provider or not url or any(c in url for c in "@?#"):
            return None
        endpoint = canonical_provider_endpoint_identity(url)
        root, clean = owner._select_admitted_root("fs_read", args)
        if (
            root is None
            or is_remote(root.root)
            or not owner._admitted_roots
            or owner._admitted_roots.get(root.alias) is not root
            or set(clean) - {"path", "offset", "limit"}
        ):
            return None
        path = clean.get("path")
        first, limit = clean.get("offset", 1), clean.get("limit")
        if (
            type(path) is not str
            or type(first) is not int
            or first < 1
            or ("limit" in clean and (type(limit) is not int or limit < 1))
        ):
            return None
        path = path.removeprefix("./")
        if (
            not path
            or "\\" in path
            or any(part in {"", ".", ".."} for part in path.split("/"))
        ):
            return None
        folder = local_root_path(root.root, site="remembered read")
        if root.exclusions_provider is not None:
            for excluded in root.exclusions_provider():
                if (folder / path).is_relative_to(folder / excluded):
                    return None
        (target,) = owner.path_targets("fs_read", args)
        if (
            target.path is None
            or target.path != folder / path
            or not target.path.is_file()
        ):
            return None
        current = folder
        for part in path.split("/"):
            current = current / part
            if current.is_symlink():
                return None
        identity = hashlib.sha256(
            json.dumps((root.locator_fingerprint, root.root_identity)).encode()
        ).hexdigest()
        scope = ReadScope(
            workspace=root.workspace_id,
            binding=root.binding_id,
            folder=str(folder),
            identity=identity,
            profile=self.profile,
            path=path,
            provider=provider,
            endpoint=endpoint,
            definition=definition_hash(hub.description, hub.input_schema),
        )
        for value in (
            scope.workspace,
            scope.binding,
            scope.folder,
            scope.profile,
            path,
            provider,
            endpoint,
        ):
            if (
                len(value) > 512
                or not value.isprintable()
                or _looks_sensitive("path", value)
            ):
                return None
        return ReadRequest(
            scope=scope, first=first, last=None if limit is None else first + limit - 1
        )


def ordinary_request(
    owner: LocalToolProvider, args: dict, hub: HubTool, state: EffectiveToolState
) -> ReadRequest | None:
    """An unavailable authority never expands the ordinary Ask decision."""
    try:
        return owner._read_approvals.capture(owner, args, hub, state)
    except Exception:  # noqa: BLE001 - binding or policy unavailable
        return None


def covered(owner: LocalToolProvider, request: ReadRequest) -> tuple[ReadRequest, ...]:
    try:
        return owner._read_approvals.coverage(request)
    except Exception:  # noqa: BLE001 - unreadable consent is absent
        return ()


def declined(owner: LocalToolProvider, run_id: str, args: dict) -> bool:
    """A run's refusal follows the bound path even if policy or destination changes."""
    with owner._stamps_lock:
        refusals = tuple(owner._read_declines.get(run_id, ()))
    if not refusals:
        return False
    try:
        root, clean = owner._select_admitted_root("fs_read", args)
        if root is None or is_remote(root.root):
            return False
        (target,) = owner.path_targets("fs_read", args)
        first = max(1, clean.get("offset", 1))
        limit = clean.get("limit")
        last = None if limit is None else first + limit - 1
    except Exception:  # noqa: BLE001 - cannot establish that the request is disjoint
        return True
    return any(
        other.scope.workspace == root.workspace_id
        and other.scope.binding == root.binding_id
        and Path(other.scope.folder) / other.scope.path == target.path
        and (other.last is None or other.last >= first)
        and (last is None or last >= other.first)
        for other in refusals
    )


def pending_read_gate(
    owner: LocalToolProvider,
    gate: MCPPendingCall,
    args: dict,
    hub: HubTool,
    state: EffectiveToolState,
    run_id: str,
) -> MCPPendingCall | None:
    """Use the same resolved policy for the card and its available decisions."""
    if declined(owner, run_id, args):
        return None
    if gate.reason != "ask" or gate.requires_individual_review:
        return gate
    request = ordinary_request(owner, args, hub, state)
    if not request:
        return gate
    if covered(owner, request):
        return None
    if not gate.call_id:
        return gate
    return replace(
        gate,
        read_request=request,
        options=("approve_once", "remember_read", *gate.options[1:]),
    )


def stamp_reads(
    owner: LocalToolProvider,
    run_id: str,
    rows: list[MCPPendingCall],
    decisions: dict[str, str],
) -> None:
    """Separate same-name calls, even when a sibling already has coverage."""
    from .approval_provenance import approval_key_unanswered

    with owner._stamps_lock:
        for row in rows:
            if row.llm_name != "fs_read" or not row.call_id:
                continue
            key = row.call_id
            decision = decisions.get(key)
            if approval_key_unanswered(decisions, key) or decision not in row.options:
                decision = "timeout"
            if decision == "remember_read" and not row.read_request:
                decision = "deny"
            if decision == "deny" and row.read_request:
                owner._read_declines.setdefault(run_id, set()).add(row.read_request)
            owner._read_calls[run_id, row.call_id] = (
                row.captured_arguments,
                decision,
                row.read_request,
            )


def read_verdict(
    owner: LocalToolProvider,
    args: dict,
    hub: HubTool,
    state: EffectiveToolState,
    run_id: str,
) -> _LocalGateDecision | None:
    """Consume one exact decision, or evaluate live saved coverage under Ask."""
    from .local_tool_provider import LocalToolInvocationReason, _LocalGateDecision
    from .run_context import current_tool_call_id

    refused = _LocalGateDecision(
        "deny", False, LocalToolInvocationReason.APPROVAL_REFUSED
    )
    with owner._stamps_lock:
        stamped = owner._read_calls.pop((run_id, current_tool_call_id()), None)
    if declined(owner, run_id, args):
        return refused
    request = ordinary_request(owner, args, hub, state)
    if stamped:
        captured, decision, approved = stamped
        if decision == "timeout":
            return _LocalGateDecision(
                "timeout", False, LocalToolInvocationReason.APPROVAL_TIMEOUT
            )
        if decision == "deny":
            return refused
        if (
            captured != args
            or decision
            not in {"approve_once", "remember_read", "always_allow", "approve_session"}
            or (approved is not None and request != approved)
        ):
            return _LocalGateDecision(
                "gate_error", False, LocalToolInvocationReason.PERMISSION_UNRESOLVED
            )
        if decision == "remember_read":
            return _LocalGateDecision(
                "allow", True, approval_decision="approved", remember=request
            )
        if decision in ("always_allow", "approve_session"):
            owner._persist_approval_safe(hub, decision)
        return _LocalGateDecision(
            "allow", decision == "approve_once", approval_decision="approved"
        )
    if request and (matches := covered(owner, request)):
        ranges = ", ".join(item.lines for item in matches)
        return _LocalGateDecision(
            "allow",
            False,
            approval_decision="approved",
            read_details=(
                f"Saved approval used · Requested lines {request.lines}\nSaved ranges {ranges}\n"
                f"Destination {request.scope.provider} · {request.scope.endpoint}"
            ),
        )
    return None
