"""Read-only projection of Console file authority and temporary permissions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from ..DB.base_db import operation_owned_connection
from ..Tools.remote_root_types import is_remote
from ..Workspaces.models import DEFAULT_WORKSPACE_ID
from ..Workspaces.registry_service import binding_exclusion_entries
from .console_chat_models import CONSOLE_GLOBAL_WORKSPACE_ID

if TYPE_CHECKING:
    from asyncio import AbstractEventLoop
    from collections.abc import Callable

    from ..Agents.local_tool_provider import RunAdmittedWorkspaceRoot
    from .console_project_instructions import ProjectInstructionControlState

UNKNOWN = "unavailable"


@dataclass(frozen=True, eq=False)
class RunAccess:
    """Borrow the actual admission for this stream only. Never invoke its guards."""

    profile: str
    roots: tuple[RunAdmittedWorkspaceRoot, ...] | None = field(repr=False)
    virtual: bool | None
    shell_available: bool | None
    local: bool | None = True
    selected: bool = False
    direct: bool = False
    owner: object = field(default_factory=object, repr=False)
    offered: tuple[tuple[str, ...], tuple[str, ...]] | None = field(
        default=None, repr=False
    )


def bind_request_tools(
    loop: AbstractEventLoop, runs: dict[str, RunAccess], session_id: str
) -> Callable[[tuple[str, ...], tuple[str, ...]], None]:
    """Bind worker notifications to one admission, even across same-chat retries."""
    owner = runs[session_id].owner

    def publish(runtime: tuple[str, ...], catalog: tuple[str, ...]) -> None:
        current = runs.get(session_id)
        if current is None or current.owner is not owner:
            return
        if current.offered != (runtime, catalog):
            runs[session_id] = replace(current, offered=(runtime, catalog))

    def observe(runtime: tuple[str, ...], catalog: tuple[str, ...]) -> None:
        loop.call_soon_threadsafe(publish, runtime, catalog)

    return observe


@dataclass(frozen=True)
class AccessRequest:
    """Session values detached on the UI thread before reading live services."""

    session_id: str
    workspace_id: str
    project_instruction_state: ProjectInstructionControlState
    run: RunAccess | None = None
    epoch: int = 0
    create_grants: int = 0
    agent_enabled: bool | None = True


@dataclass(frozen=True)
class AccessView:
    summary: str = "Access · unavailable"
    details: str = "Access details unavailable"
    changes: str = ""
    compact: tuple[str, ...] = ()
    profile_link: tuple[str, int | None, str] | None = field(default=None, repr=False)

    def permissions_context(self) -> dict[str, object]:
        """Open the grant owner only when its revision and digest are known."""
        context: dict[str, object] = {"category": "tools", "mode": "permissions"}
        if self.profile_link:
            profile, revision, digest = self.profile_link
            context.update(
                tool_policy_profile_id=profile,
                profile_revision=revision,
                profile_policy_digest=digest,
            )
        return context


def _name(value: str) -> str:
    return " ".join(value.split()) or UNKNOWN


@dataclass(frozen=True)
class _Folder:
    label: str
    connection: str
    writable: bool
    exclusions: int | None
    binding_id: str = field(repr=False)

    @property
    def mode(self) -> str:
        return "writable" if self.writable else "read only"

    def describe(self) -> str:
        count = self.exclusions
        excluded = (
            f"{count} exclusion{'' if count == 1 else 's'}"
            if count is not None
            else "exclusions unavailable"
        )
        return f"{self.label} · {self.connection} · {self.mode} · {excluded}"


def _folder(selection, admitted=None) -> _Folder:
    binding = selection.binding
    live = frozenset(item.path for item in binding_exclusion_entries(binding))
    count = len(live)
    if admitted is not None and admitted.exclusions_provider is not None:
        # Observe the runner's retained set without calling its mutating reader.
        counter = getattr(admitted.exclusions_provider, "effective_count", None)
        count = counter(live) if counter else None
    return _Folder(
        _name(binding.label or ""),
        "SSH" if is_remote(selection.root) else "Local",
        selection.allow_write,
        count,
        binding.binding_id,
    )


def _folders(request, registry):
    from .console_chat_controller import (
        _app_remote_binding_status_cache,
        list_project_instruction_bindings,
    )

    if request.workspace_id in {CONSOLE_GLOBAL_WORKSPACE_ID, DEFAULT_WORKSPACE_ID}:
        return (), ()
    if registry is None or not request.workspace_id:
        return None, None
    choices = list_project_instruction_bindings(
        request, registry, status_cache=_app_remote_binding_status_cache()
    )
    by_id = {item.binding.binding_id: item for item in choices}
    state = request.project_instruction_state
    scope = by_id
    if state.project_instructions_enabled and state.working_folder_binding_id:
        key = state.working_folder_binding_id
        item = by_id.get(key)
        scope = (
            {key: item}
            if item
            and item.locator_fingerprint == state.working_folder_locator_fingerprint
            else {}
        )
    upcoming = (
        None
        if state.project_instructions_enabled
        and (len(scope) > 1 or (state.working_folder_binding_id and not scope))
        else tuple(
            _folder(item) for _, item in sorted(scope.items()) if not item.degraded
        )
    )
    run = request.run
    if not run:
        return upcoming, upcoming
    if run.roots is None:
        return None, upcoming
    current = {}
    for root in run.roots:
        key = root.binding_id
        item = by_id.get(key)
        # A mode change invalidates the whole admitted authority, even for reads.
        if (
            item is None
            or item.degraded
            or root.workspace_id != request.workspace_id
            or item.root != root.root
            or item.locator_fingerprint != root.locator_fingerprint
            or item.allow_write != root.allow_write
            or (root.root_identity and root.root_identity != item.root_identity)
            or (
                run.selected
                and (
                    not state.project_instructions_enabled
                    or key != state.working_folder_binding_id
                    or key not in scope
                )
            )
        ):
            continue
        current[key] = _folder(item, root)
    return tuple(current[key] for key in sorted(current)), upcoming


def _degraded_ssh_statuses(request, registry) -> tuple[str, ...]:
    """Read-only degraded SSH binding status words for ``request.workspace_id``.

    Reads the process-wide remote-binding status cache only (never probes) and
    returns bounded display words (never hostnames, paths, or binding labels)
    for any ``ssh-filesystem`` binding whose cached state is degraded.
    """
    from ..Tools.remote_binding_locator import locator_string, parse_remote_locator
    from ..Tools.remote_binding_status import (
        BindingState,
        format_cached_status_display,
    )
    from .console_chat_controller import _app_remote_binding_status_cache
    from .console_project_instructions import fingerprint_canonical_locator

    if request.workspace_id in {CONSOLE_GLOBAL_WORKSPACE_ID, DEFAULT_WORKSPACE_ID}:
        return ()
    if registry is None or not request.workspace_id:
        return ()
    cache = _app_remote_binding_status_cache()
    if cache is None:
        return ()
    bindings = registry.list_runtime_bindings(request.workspace_id)
    degraded_states = {
        str(BindingState.BLOCKED),
        str(BindingState.MISSING),
        str(BindingState.STALE_IDENTITY),
    }
    state_filter = request.project_instruction_state
    selected_id = (
        state_filter.working_folder_binding_id
        if state_filter.project_instructions_enabled
        and state_filter.working_folder_binding_id
        else None
    )
    statuses: list[str] = []
    for binding in bindings:
        if getattr(binding, "workspace_id", request.workspace_id) != request.workspace_id:
            continue
        if getattr(binding, "import_review_required", False):
            continue
        kind = getattr(getattr(binding, "binding_kind", None), "value", None) or str(
            getattr(binding, "binding_kind", "")
        )
        if kind != "ssh-filesystem":
            continue
        binding_id = str(getattr(binding, "binding_id", "") or "")
        if not binding_id:
            continue
        if selected_id is not None:
            if binding_id != selected_id:
                continue
            try:
                parsed = parse_remote_locator(str(binding.locator))
                locator = locator_string(parsed)
            except (ValueError, TypeError, AttributeError):
                continue
            recorded = (getattr(binding, "metadata", None) or {}).get(
                "canonical_fingerprint"
            )
            fingerprint_source = (
                f"ssh-destination:{recorded}" if recorded else locator
            )
            if (
                fingerprint_canonical_locator(fingerprint_source)
                != state_filter.working_folder_locator_fingerprint
            ):
                continue
        cached = cache.status(binding_id)
        cached_state = (
            cached
            if isinstance(cached, str)
            else str(getattr(cached, "state", "") or BindingState.READY)
        )
        if cached_state in degraded_states:
            statuses.append(format_cached_status_display(cached))
    return tuple(statuses)


def _degraded_ssh_summary(degraded_ssh: tuple[str, ...]) -> str:
    if not degraded_ssh:
        return ""
    if len(degraded_ssh) == 1:
        return f"SSH {degraded_ssh[0]}"
    return f"{len(degraded_ssh)} SSH folders degraded"


def _degraded_ssh_details(degraded_ssh: tuple[str, ...]) -> str:
    if not degraded_ssh:
        return ""
    noun = "binding" if len(degraded_ssh) == 1 else "bindings"
    unique_reasons = tuple(dict.fromkeys(degraded_ssh))
    return (
        f"SSH folders degraded · {len(degraded_ssh)} {noun} "
        f"({', '.join(unique_reasons)})"
    )


def _profile(registry, workspace_id):
    if workspace_id in {CONSOLE_GLOBAL_WORKSPACE_ID, DEFAULT_WORKSPACE_ID}:
        return "default"
    record = registry.get_workspace(workspace_id)
    if record is None:
        return None
    profile = getattr(record.assistant_defaults, "tool_policy_profile_id", None)
    return (
        profile.strip() if isinstance(profile, str) and profile.strip() else "default"
    )


def _file_summary(folders):
    if folders is None:
        return "folders unavailable"
    if not folders:
        return "private scratch only"
    if len(folders) == 1:
        folder = folders[0]
        return f"{folder.label} ({folder.mode})"
    writable = sum(folder.writable for folder in folders)
    return f"{len(folders) - writable} read-only · {writable} writable"


def _folder_details(folders):
    if folders is None:
        return "Workspace folders unavailable"
    return "\n".join(folder.describe() for folder in folders) or "No workspace folders"


def _on(value):
    return UNKNOWN if value is None else "on" if value else "off"


def _request_tools(request: AccessRequest, killed: bool | None) -> list[str]:
    lines = [f"Agent runtime · {_on(request.agent_enabled)}"]
    run = request.run
    if run and run.direct:
        return [*lines, "Direct reply · no agent tools"]
    if killed:
        return [*lines, "Model tools off"]
    if killed is None or request.agent_enabled is None:
        return [*lines, "Tools unavailable"]
    if not run:
        return [*lines, "Tools selected on send"] if request.agent_enabled else lines
    if run.offered is None:
        return [*lines, "Tools unavailable"]
    runtime, catalog = run.offered
    lines.append("Latest main request")
    if not runtime and not catalog:
        return [*lines, "No tools offered"]
    for label, names in (("Runtime", runtime), ("Catalog", catalog)):
        display = ", ".join(_name(name) for name in names) or "none"
        lines.append(f"{label} tools · {display}")
    if "find_tools" in runtime and "load_tools" in runtime:
        lines.append("Discovery can replace catalog tools to fit the context budget.")
    lines.append("Tool permissions still apply.")
    return lines


def _read(reader):
    try:
        return reader()
    except Exception:  # A failed optional source must not conceal other warnings.
        return None


def _local_enabled() -> bool:
    from .console_chat_controller import coerce_bool_setting, get_cli_setting

    return coerce_bool_setting(
        get_cli_setting("console", "local_tools_enabled", False), False
    )


def _full_agent_tools_enabled() -> bool:
    from ..Agents.plain_chat_tool_surface import full_agent_tools_enabled

    return full_agent_tools_enabled()


def _profile_display_label(
    profile: str | None,
    payload: Mapping[str, Any] | None,
    workspace_id: str | None = None,
) -> str:
    """Resolve a human-readable profile label without leaking auto-provisioned slugs."""
    if not profile:
        return UNKNOWN
    if isinstance(payload, Mapping):
        profiles = payload.get("profiles")
        if isinstance(profiles, Mapping):
            entry = profiles.get(profile)
            if isinstance(entry, Mapping):
                for key in ("display_name", "label", "name"):
                    raw = entry.get(key)
                    if isinstance(raw, str) and raw.strip():
                        return _name(raw)
    if (workspace_id and profile == f"ws-{workspace_id}") or profile.startswith(
        "ws-workspace-"
    ):
        return "workspace policy"
    return _name(profile)


class AccessPolicyReader:
    """Reuse one immutable strict snapshot for display only, never for dispatch."""

    def __init__(self) -> None:
        self._key: tuple | None = None
        self._payload: Mapping[str, Any] | None = None

    def read(self, store: Any) -> Mapping[str, Any]:
        """Recheck store identity and recovery state on every visible poll."""
        from ..config import get_runtime_config_generation
        from ..MCP.permission_store import MCPPermissionStore
        from .console_run_start_tools import _admission_epoch, _stamp

        if type(store) is not MCPPermissionStore:
            return store.read_snapshot_strict().payload

        def key():
            return (
                store,
                store.path,
                _stamp(store.path),
                get_runtime_config_generation(),
                _admission_epoch(),
            )

        before = key()
        if before == self._key and self._payload is not None:
            return self._payload
        self._key = self._payload = None
        payload = store.read_snapshot_strict().payload
        if before == key():
            self._key, self._payload = before, payload
        return payload


def _permissions(service, reader):
    # The legacy store.load() may repair corrupt data. Inspection must never
    # create a file, rename one, or silently substitute a clean profile.
    store = getattr(service, "permission_store", None)
    if store is None:
        return service.get_kill_switch(), None
    payload = reader.read(store) if reader else store.read_snapshot_strict().payload
    return payload["kill_switch"], payload


def _profile_link(payload, profile):
    from ..MCP.permission_store import (
        profile_lifecycle_disposition,
        profile_policy_digest,
    )

    if not payload or profile not in payload["profiles"]:
        return None
    policy = payload["profiles"][profile]
    disposition = profile_lifecycle_disposition(policy)
    if disposition in {"tombstone", "invalid"}:
        return None
    digest = profile_policy_digest(policy)
    revision = None
    if disposition == "imported":
        lifecycle = policy["tool_pack_lifecycle"]
        if lifecycle["policy_digest"] != digest:
            return None
        revision = lifecycle["revision"]
    return profile, revision, digest


def _virtual_available(payload, profile):
    if payload is None:
        return True  # Lightweight services can only report provider availability.
    if not profile:
        return None
    from ..Agents.virtual_cli_provider import VIRTUAL_CLI_SERVER_KEY
    from ..Tools.virtual_cli_impls import VIRTUAL_CLI_COMMANDS
    from ..MCP.permission_store import resolve_effective_state_by_key

    return any(
        resolve_effective_state_by_key(
            payload, VIRTUAL_CLI_SERVER_KEY, name, profile_id=profile
        ).state
        != "deny"
        for name in VIRTUAL_CLI_COMMANDS
    )


def _shell_allowed(payload, profile):
    if payload is None or profile is None:
        return None
    from ..Agents.raw_shell_tool_provider import (
        RAW_SHELL_SERVER_KEY,
        RAW_SHELL_TOOL_NAME,
    )
    from ..MCP.permission_store import resolve_effective_state_by_key

    return (
        resolve_effective_state_by_key(
            payload, RAW_SHELL_SERVER_KEY, RAW_SHELL_TOOL_NAME, profile_id=profile
        ).state
        != "deny"
    )


def _comparison(pairs) -> str:
    changed = [row for row in pairs if row[1] != row[2] and None not in row]
    if not changed:
        return ""

    def compare(index):
        rows = []
        for row in changed:
            value = row[index]
            if row[0] == "Folders":
                rows.append(_folder_details(value))
            else:
                rows.append(
                    f"{row[0]} · {_on(value) if isinstance(value, bool) else _name(value)}"
                )
        return "\n".join(rows)

    return f"Current run\n{compare(1)}\n\nNext run\n{compare(2)}"


def _grants(
    service, runtime, profile, request, *, profile_label: str | None = None
) -> list[str]:
    details = ["Temporary grants"]
    grants = (
        _read(lambda: service.list_session_approvals(profile_id=profile))
        if profile
        else None
    )
    if grants is None:
        details.append("Profile grants unavailable")
    elif grants:
        shown_profile = profile_label or _name(profile)
        details.append(
            f"All chats using profile {shown_profile} · until revoked or Chatbook exits"
        )
        details.extend(f"• {_name(server)} / {_name(tool)}" for server, tool in grants)
        details.append(
            "Tools & MCP → Permissions → select the profile and tool → Revoke"
        )
    else:
        details.append("No profile grants")
    shell_grant = _read(lambda: runtime.model_session_granted(request.session_id))
    if shell_grant:
        details.append(
            "Host shell grant · this chat until disarm or exit · Privacy & Security → Disarm raw CLI"
        )
    elif shell_grant is None:
        details.append("Shell grants unavailable")
    if request.create_grants:
        details.append(
            f"Create chat · {request.create_grants} grants for this chat until it closes"
        )
    return details


def read_access(
    app: Any, request: AccessRequest, *, policy_reader: AccessPolicyReader | None = None
) -> AccessView:
    """Read live state off-loop. Return display strings without authority or paths."""
    from ..app_services import (
        read_mcp_service,
        read_raw_cli_runtime,
        read_workspace_registry,
    )

    registry = read_workspace_registry(app)
    service = read_mcp_service(app)
    runtime = read_raw_cli_runtime(app)
    run = request.run
    with operation_owned_connection(getattr(registry, "db", None)):
        upcoming_profile = _read(lambda: _profile(registry, request.workspace_id))
        folders, upcoming = _read(lambda: _folders(request, registry)) or (None, None)
        degraded_ssh = _read(lambda: _degraded_ssh_statuses(request, registry)) or ()
    profile = run.profile if run else upcoming_profile
    killed, payload = _read(lambda: _permissions(service, policy_reader)) or (
        None,
        None,
    )
    armed = _read(lambda: runtime.armed)
    permitted = armed and _read(lambda: runtime.permitted)
    local_setting = request.agent_enabled and _read(_local_enabled)
    full_agent_tools = _read(_full_agent_tools_enabled)
    enabled = False if killed else None if killed is None else local_setting
    if request.agent_enabled is False:
        upcoming = ()
        degraded_ssh = ()
        if not run:
            folders = ()
    next_virtual = enabled and (None if upcoming is None else bool(upcoming))
    if next_virtual:
        next_virtual = _read(lambda: _virtual_available(payload, upcoming_profile))
    next_shell = (
        enabled
        and permitted
        and _read(lambda: _shell_allowed(payload, upcoming_profile))
    )
    local = run.local if run and killed is False else enabled
    virtual = run.virtual if run and killed is False else next_virtual
    if folders == ():
        virtual = False
    elif virtual and run:
        virtual = _read(lambda: _virtual_available(payload, profile))
    shell = (
        run.shell_available
        and permitted
        and _read(lambda: _shell_allowed(payload, profile))
        if run and killed is False
        else next_shell
    )
    profile_label = _profile_display_label(profile, payload, request.workspace_id)
    upcoming_profile_label = _profile_display_label(
        upcoming_profile, payload, request.workspace_id
    )
    summary = ["Access", profile_label, _file_summary(folders)]
    if degraded_ssh:
        summary.append(_degraded_ssh_summary(degraded_ssh))
    if armed:
        summary.append("Host shell armed")
    if killed:
        summary.append("Model tools off")
    elif local is False:
        summary.append("Local tools off")
    source = "inherited default" if profile == "default" else "workspace default"
    if payload and profile and profile not in payload["profiles"]:
        source = "workspace profile missing, using default policy"
        summary[1] = "default"
    full_tools_line = (
        "Full agent tools · off (plain chat mode — workspace file/git tools locked)"
        if full_agent_tools is False
        else f"Full agent tools · {_on(full_agent_tools)}"
    )
    details = [
        f"Permission profile · {profile_label} ({source})"
        if profile
        else "Permission profile unavailable",
        "Private scratch · temporary, separate for this chat",
        _folder_details(folders),
        *([_degraded_ssh_details(degraded_ssh)] if degraded_ssh else ()),
        f"Local tools · {_on(local)}",
        full_tools_line,
        f"Virtual CLI · {_on(virtual)} · structured, read only",
        f"Host shell · {UNKNOWN if armed is None else 'armed' if armed else 'disarmed'} · model access {_on(shell)}",
        "Raw CLI commands can reach beyond workspace folders with your OS permissions. Individual tool rules still apply.",
        f"Model-tool kill switch · {_on(killed)}",
        *_grants(service, runtime, profile, request, profile_label=profile_label),
        *_request_tools(request, killed),
    ]
    changes = (
        _comparison(
            [
                ("Profile", profile_label if profile else None, upcoming_profile_label if upcoming_profile else None),
                ("Folders", folders, upcoming),
                ("Local tools", local, enabled),
                ("Virtual CLI", virtual, next_virtual),
                ("Model shell access", shell, next_shell),
            ]
        )
        if run
        else ""
    )
    if changes:
        summary.append("Changes next run")
    short = ["Access", summary[1]]
    if folders:
        writable = sum(item.writable for item in folders)
        short.append(f"{len(folders) - writable} RO {writable} RW")
    else:
        short.append("scratch" if folders == () else UNKNOWN)
    if degraded_ssh:
        short.append(
            "SSH degraded"
            if len(degraded_ssh) == 1
            else f"SSH {len(degraded_ssh)} degraded"
        )
    if armed:
        short.append("Shell armed")
    if killed:
        short.append("Tools off")
    elif local is False:
        short.append("Local off")
    if changes:
        short.append("Changes next run")
    return AccessView(
        " · ".join(summary),
        "\n".join(details),
        changes,
        tuple(short),
        _read(lambda: _profile_link(payload, profile)),
    )
