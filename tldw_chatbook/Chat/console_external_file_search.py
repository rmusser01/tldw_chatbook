"""Foreground Console tool authority and accounting for reviewed local files."""

from __future__ import annotations

import json
import threading
import time
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from tldw_chatbook.Agents.execution_capacity import (
    CapacityRefused,
    WorkOrigin,
    cleanup_unproven_result,
    current_execution_owner,
    current_ordinary_tree,
    current_tool_operation,
)
from tldw_chatbook.Agents.run_context import current_run_actor
from tldw_chatbook.Agents.tool_catalog import ToolResult
from tldw_chatbook.Chat.console_external_file_access import (
    ExternalFolderAccess,
    FolderAccessRequest,
    FolderPinProposal,
    ProviderRoute,
    display_value,
    review_directory,
)
from tldw_chatbook.Tools.external_file_scan import (
    DEFAULT_EXTERNAL_READ_BUDGET,
    EXTERNAL_WORK_LIMITS,
    PROPOSE_WORKSPACE_FOLDER,
    SEARCH_EXTERNAL_FILES,
    ExternalReadBudget,
    read_external_file,
    scan_external_files,
)
from tldw_chatbook.Tools.workspace_tool_executor import WorkspaceToolExecutionError
from tldw_chatbook.Utils.path_validation import fold_path_part
from tldw_chatbook.Utils.sensitive_llm_logging import scoped_provider_transport
from tldw_chatbook.Utils.sensitive_paths import SensitiveExclusion
from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID, RuntimeBindingKind
from tldw_chatbook.Workspaces.registry_service import WorkspaceRegistryServiceError
from tldw_chatbook.Workspaces.worktree_activity import WorktreeScope
from tldw_chatbook.app_services import (
    read_served_relay_publisher,
    read_workspace_registry,
)


class ExternalDeliveryRefused(RuntimeError):
    """The next provider request cannot carry the reviewed evidence."""


class ScopedProviderRoute:
    """Retain the actual primary destination and fence later scoped delivery."""

    def __init__(self) -> None:
        self.current: ProviderRoute | None = None
        self.evidence_route: ProviderRoute | None = None
        self._revision = 0
        self._lock = threading.Lock()

    def primary_destination(self) -> tuple[ProviderRoute | None, int]:
        with self._lock:
            return self.current, self._revision

    def before_send(self, resolution, *, primary: bool) -> None:
        from tldw_chatbook.provider_registry import RECORDS_BY_KEY

        provider = resolution.execution_key or resolution.provider
        record = RECORDS_BY_KEY.get(provider)
        endpoint = resolution.base_url or (record.default_base_url if record else None)
        if provider == "huggingface":
            from tldw_chatbook.Chat.console_provider_endpoints import (
                huggingface_router_chat_url,
            )

            endpoint = huggingface_router_chat_url(endpoint) or endpoint
        try:
            route = ProviderRoute.capture(provider, resolution.model, endpoint)
        except ValueError:
            route = None
        with self._lock:
            if self.evidence_route is not None and route != self.evidence_route:
                raise ExternalDeliveryRefused(
                    "External file evidence was withheld because the model destination changed."
                )
            if primary and route != self.current:
                self.current = route
                self._revision += 1

    def mark_evidence(self, route: ProviderRoute | None = None) -> None:
        with self._lock:
            if self.current is None or (route is not None and self.current != route):
                raise ExternalDeliveryRefused(
                    "External file evidence has no approved model destination."
                )
            self.evidence_route = self.current


def current_external_file_route(controller) -> ScopedProviderRoute | None:
    """Read the evidence destination of the originating ordinary turn."""
    tree = current_ordinary_tree(controller)
    return tree.external_file_route if tree is not None else None


def external_file_transport(controller, resolution) -> AbstractContextManager[None]:
    """Admit a post-generation helper only to the reviewed destination."""
    route = current_external_file_route(controller)
    if route is None:
        return nullcontext()
    route.before_send(resolution, primary=False)
    return scoped_provider_transport(route.evidence_route.endpoint)


class ConsoleExternalFiles:
    """One provider attachment, bound to the originating native turn."""

    def __init__(self, tree, registry, permissions, persona_verdict) -> None:
        self.tree = tree
        self.registry = registry
        self.permissions = permissions
        self.persona_verdict = persona_verdict
        self.route = ScopedProviderRoute()
        self.access: ExternalFolderAccess | None = None
        self.budget = DEFAULT_EXTERNAL_READ_BUDGET
        self.matches = {}
        self._exclusion_floor = frozenset()
        self.folders = {}
        self._operation = threading.Lock()
        controller = tree.controller
        self.cancel_event = controller._bind_round_cancel_signal(tree.session.id)
        self.visit_event = controller._bind_visit_cancel_signal()

    def current(self) -> bool:
        operation = current_tool_operation()
        if (
            (operation is not None and operation.stopping)
            or self.cancel_event is None
            or self.cancel_event.is_set()
            or self.visit_event.is_set()
            or self.tree.sealed
            or self.tree.runtime._disposed
        ):
            return False
        try:
            self.tree.check()
        except RuntimeError:
            return False
        return True

    def _exclusions(self) -> frozenset[Path]:
        return frozenset(
            Path(binding.locator) / entry.path
            for binding in self.registry.list_runtime_bindings(self.tree.workspace)
            if binding.binding_kind == RuntimeBindingKind.LOCAL_FILESYSTEM
            for entry in self.registry.list_binding_exclusions(binding.binding_id)
        )

    def _live_root_exclusions(self, directory, approved):
        self._exclusion_floor |= approved | self._exclusions()
        return self._root_exclusions(directory, self._exclusion_floor)

    def invoke(self, provider, name: str, args: dict) -> ToolResult:
        owner = self.tree.owner
        actor = current_run_actor()
        if (
            not self.current()
            or owner is None
            or current_execution_owner() is not owner
            or actor is None
            or actor.run_id != owner.run_id
            or actor.parent_run_id is not None
        ):
            return ToolResult.blocked(
                "External folders require the owning foreground Console turn."
            )
        if not self._operation.acquire(blocking=False):
            return ToolResult.blocked(
                "This turn already has a folder request in progress."
            )
        try:
            if name == PROPOSE_WORKSPACE_FOLDER:
                return self._propose_pin(provider, args)
            return self._invoke(provider, name, args)
        except CapacityRefused as error:
            from tldw_chatbook.Chat.console_ordinary_tree import activity_refusal_copy

            return ToolResult.blocked(activity_refusal_copy(error))
        except ExternalDeliveryRefused as error:
            return ToolResult.blocked(str(error))
        except (OSError, ValueError, WorkspaceRegistryServiceError):
            return ToolResult.blocked(
                "The external folder request or its file identity is unavailable."
            )
        finally:
            self._operation.release()

    def _invoke(self, provider, name: str, args: dict) -> ToolResult:
        mode = args.get("mode", "text")
        search = name == SEARCH_EXTERNAL_FILES
        reads_content = not search or mode == "text"
        if refusal := self._policy(provider, name, reads_content):
            return ToolResult.blocked(refusal)
        if search:
            query = args.get("query")
            expand = args.get("expand_scope", False)
            if (
                not isinstance(query, str)
                or not query.strip()
                or len(query) > 1024
                or mode not in ("text", "name")
                or type(expand) is not bool
                or set(args) - {"query", "mode", "expand_scope"}
            ):
                return ToolResult.blocked(
                    "Enter a literal query and choose name or text search."
                )
            if self._prepare_access() is None:
                return ToolResult.blocked(
                    "The owning workspace or model destination is unavailable."
                )
            if self.access.grant is None or expand:
                if not self.access.can_request_search:
                    return ToolResult.blocked(
                        "This turn cannot request additional external folder access."
                    )
                choice = self.tree.controller._interrupt_host.request_folder_access(
                    FolderAccessRequest(self.access, query)
                )
                if choice is None or choice.action != "allow_search":
                    return ToolResult.blocked("External search scope was not approved.")
        grant = self.access.grant if self.access else None
        if grant is None:
            return ToolResult.blocked(
                "Search approved folders in this turn before reading a match."
            )
        if search:
            directories = grant.directories
            match = None
        else:
            reference = args.get("match_id")
            start = args.get("start_line", 1)
            count = args.get("line_count", 200)
            if (
                not isinstance(reference, str)
                or type(start) is not int
                or start < 1
                or type(count) is not int
                or not 1 <= count <= 200
                or set(args) - {"match_id", "start_line", "line_count"}
            ):
                return ToolResult.blocked(
                    "Use a search match reference and a range of up to 200 lines."
                )
            observed = self.matches.get(reference)
            if observed is None:
                return ToolResult.blocked(
                    "The match is unavailable. Search the approved folders again."
                )
            directory, match = observed
            if directory not in grant.directories:
                return ToolResult.blocked(
                    "The match is unavailable. Search the approved folders again."
                )
            directories = (directory,)
        if refusal := self._policy(provider, name, reads_content):
            return ToolResult.blocked(refusal)
        scope_by_directory = {}
        partial = None
        for directory in directories:
            if self._reviewed_root_is_current(directory):
                try:
                    target = directory.canonical_root
                    if match is not None:
                        target = target / match.relative_path
                    scope_by_directory[directory] = WorktreeScope(
                        target, search, directory
                    )
                    continue
                except ValueError:
                    pass
            if not search:
                return ToolResult.blocked(
                    "A reviewed folder changed. Search the approved folders again."
                )
            partial = "unavailable_folders"
        observed = []
        with self.tree.external_read_scope(tuple(scope_by_directory.values())):
            for directory in scope_by_directory:
                if not self.current() or self.access.grant is not grant:
                    return ToolResult.blocked("External folder access expired.")
                if self.budget.seconds <= 0:
                    partial = "time_limit"
                    break
                if search and self.budget.entries <= 0:
                    partial = "entry_limit"
                    break
                if not self._reviewed_root_is_current(directory):
                    if search:
                        partial = partial or "unavailable_folders"
                        continue
                    return ToolResult.blocked(
                        "A reviewed folder changed. Search the approved folders again."
                    )
                floor = self._live_root_exclusions(directory, grant.exclusions)
                started = time.monotonic()
                try:
                    if search:
                        result = scan_external_files(
                            directory,
                            query=query,
                            mode=mode,
                            budget=self.budget,
                            exclusions=floor,
                        )
                    else:
                        result = read_external_file(
                            directory,
                            match,
                            start_line=start,
                            line_count=count,
                            budget=self.budget,
                            exclusions=floor,
                        )
                except WorkspaceToolExecutionError as error:
                    self.budget = ExternalReadBudget(0, 0, 0, 0, 0)
                    if error.code == "cleanup_unproven":
                        self.tree.owner.mark_cleanup_unproven()
                        return cleanup_unproven_result(name)
                    if search:
                        partial = (
                            "time_limit"
                            if error.code == "worker_timed_out"
                            else partial or "unavailable_folders"
                        )
                        break
                    return ToolResult.blocked(
                        "The reviewed folder changed or the local file worker could not finish."
                    )
                self.budget = replace(
                    self.budget,
                    entries=self.budget.entries - result.entries_visited,
                    input_bytes=self.budget.input_bytes - result.bytes_inspected,
                    seconds=max(0, self.budget.seconds - (time.monotonic() - started)),
                    output_bytes=self.budget.output_bytes - result.bytes_returned,
                    matches=self.budget.matches - len(result.matches),
                )
                if self._live_root_exclusions(directory, grant.exclusions) != floor:
                    return ToolResult.blocked(
                        "Workspace exclusions changed. Search the approved folders again."
                    )
                if refusal := self._policy(provider, name, reads_content):
                    return ToolResult.blocked(refusal)
                if not self.current() or self.access.grant is not grant:
                    return ToolResult.blocked("External folder access expired.")
                stopped = result.partial_reason in EXTERNAL_WORK_LIMITS
                if stopped or partial is None:
                    partial = result.partial_reason
                if search:
                    observed.append((directory, floor, result.matches))
                    if stopped:
                        break
                else:
                    if not self._reviewed_root_is_current(directory):
                        return ToolResult.blocked(
                            "A reviewed folder changed. Search the approved folders again."
                        )
                    if result.text:
                        self._mark_evidence(grant.route)
                    return ToolResult(
                        ok=True,
                        content=json.dumps(
                            {
                                "text": result.text,
                                "start_line": start,
                                "partial_reason": partial,
                            },
                            ensure_ascii=False,
                        ),
                    )
            self._exclusion_floor |= grant.exclusions | self._exclusions()
            valid_observations = []
            for directory, used_floor, matches in observed:
                if (
                    self._root_exclusions(directory, self._exclusion_floor)
                    != used_floor
                ):
                    return ToolResult.blocked(
                        "Workspace exclusions changed. Search the approved folders again."
                    )
                if self._reviewed_root_is_current(directory):
                    valid_observations.append((directory, matches))
                else:
                    partial = partial or "unavailable_folders"
            if not self.current() or self.access.grant is not grant:
                return ToolResult.blocked("External folder access expired.")
            if refusal := self._policy(provider, name, reads_content):
                return ToolResult.blocked(refusal)
            rows = [
                row
                for directory, matches in valid_observations
                for row in self._model_matches(directory, matches)
            ]
            scope = "The user already selected and approved the folders for this turn."
            if rows:
                self._mark_evidence(grant.route)
                scope += " Use read_external_match with a returned match_id for requested reads."
            elif (
                search
                and partial is None
                and len(query) > 2
                and query[0] + query[-1] in {'""', "''", "“”", "‘’"}
            ):
                scope += (
                    " The search included literal quote characters. If the quotes only "
                    "delimit a phrase, retry without them in the same approved folders."
                )
            return ToolResult(
                ok=True,
                content=json.dumps(
                    {
                        "scope": scope,
                        "matches": rows,
                        "partial_reason": partial,
                    },
                    ensure_ascii=False,
                ),
            )

    def _mark_evidence(self, route: ProviderRoute) -> None:
        self.route.mark_evidence(route)
        self.tree.external_file_route = self.route

    @staticmethod
    def _reviewed_root_is_current(directory) -> bool:
        try:
            return review_directory(directory.canonical_root) == directory
        except (OSError, RuntimeError, ValueError, WorkspaceRegistryServiceError):
            return False

    def _prepare_access(self):
        workspace = self.registry.get_workspace(self.tree.workspace)
        if workspace is None or workspace.archived:
            return None
        route, revision = self.route.primary_destination()
        if route is None:
            return None

        def reviewed_route() -> ProviderRoute | None:
            current, live_revision = self.route.primary_destination()
            return current if live_revision == revision else None

        if self.access is None:
            self.access = ExternalFolderAccess(
                self.tree.session.id,
                workspace.workspace_id,
                workspace.name,
                self.tree.owner.execution_id,
                route,
                current=self.current,
                current_route=reviewed_route,
                exclusions=self._exclusions,
            )
        elif self.access.current_route() != route:
            if not self.access.rebind_route(route, reviewed_route):
                return None
            self.matches.clear()
            self.folders.clear()
        return workspace

    def _propose_pin(self, provider, args: dict) -> ToolResult:
        from tldw_chatbook.Workspaces.change_review_consent import ChangeReviewState

        if refusal := self._policy(provider, PROPOSE_WORKSPACE_FOLDER, False):
            return ToolResult.blocked(refusal)
        reason = args.get("reason")
        targets = [
            (key, args[key]) for key in ("path", "folder_id", "match_id") if key in args
        ]
        if (
            not isinstance(reason, str)
            or not reason.strip()
            or len(reason) > 1024
            or len(targets) != 1
            or set(args) - {"reason", "path", "folder_id", "match_id"}
        ):
            return ToolResult.blocked("Give a reason and exactly one folder target.")
        key, reference = targets[0]
        if not isinstance(reference, str) or not reference or len(reference) > 4096:
            return ToolResult.blocked(
                "Give an absolute folder path or an active search reference."
            )
        workspace = self._prepare_access()
        if workspace is None:
            return ToolResult.blocked("The owning workspace is unavailable.")
        access = self.access
        path = self._pin_target(key, reference)
        refused = ToolResult.blocked("The folder proposal could not be approved.")
        if path is None or not path.is_absolute() or not access.can_propose_pin(path):
            return refused
        consent = self.registry.read_change_review_consent(workspace.workspace_id)
        if consent.state is ChangeReviewState.UNAVAILABLE:
            return ToolResult.blocked(
                "Workspace Change Review settings are unavailable."
            )
        try:
            directory = review_directory(path)
        except (ValueError, OSError, RuntimeError, WorkspaceRegistryServiceError):
            directory = None
        if directory is not None and not access.can_propose_pin(
            directory.canonical_root, directory=directory
        ):
            return refused
        proposal = FolderPinProposal(
            workspace,
            directory.canonical_root if directory else path,
            directory,
            consent,
            ""
            if directory
            else "This folder is unavailable or protected. Ask for another folder.",
        )
        decision = self.tree.controller._interrupt_host.request_folder_access(
            FolderAccessRequest(access, reason, pin=proposal)
        )
        if decision is not None and decision.action == "skip":
            return ToolResult.blocked(
                "The user skipped pinning this folder. Do not retry this turn, "
                "even with another path or reference to the same folder. "
                "Continue the remaining work without pinning it."
            )
        if decision is None or decision.action != "pin" or directory is None:
            return refused
        if refusal := self._policy(provider, PROPOSE_WORKSPACE_FOLDER, False):
            return ToolResult.blocked(refusal)
        try:
            result = self.registry.pin_reviewed_folder(
                workspace,
                directory,
                reviewed_consent=consent,
                admit=lambda: (
                    self.current()
                    and access.can_propose_pin(
                        directory.canonical_root, directory=directory
                    )
                    and not self._policy(
                        provider, PROPOSE_WORKSPACE_FOLDER, False, check_workspace=False
                    )
                ),
            )
        except WorkspaceRegistryServiceError as error:
            self._notify_pin(display_value(str(error)))
            return ToolResult.blocked(
                "The approved folder could not be saved. See Console for details."
            )
        writable = result.binding.metadata.get("access") == "rw"
        mode = "read/write" if writable else "read-only"
        detail = "Folder pinned" if result.inserted else "Folder already pinned"
        self._notify_pin(
            f"{detail} in {display_value(workspace.name)} ({mode}). Manage it in Settings → Workspaces."
        )
        return ToolResult(
            ok=True,
            content=f"{detail} ({mode}) for future turns in this workspace.",
        )

    def _pin_target(self, key: str, reference: str) -> Path | None:
        if key == "path":
            return Path(reference)
        grant = self.access.grant
        if grant is None:
            return None
        if key == "folder_id":
            return next(
                (
                    folder.canonical_root
                    for folder, (ref, _label) in self.folders.items()
                    if ref == reference and folder in grant.directories
                ),
                None,
            )
        observed = self.matches.get(reference)
        if observed is None:
            return None
        folder, match = observed
        if folder not in grant.directories:
            return None
        return (folder.canonical_root / match.relative_path).parent

    def _notify_pin(self, message: str) -> None:
        app = self.tree.app
        try:
            notify = app.notify
        except AttributeError:  # No app, or a double without one (TASK-46540).
            return
        if callable(notify):
            try:
                app.call_from_thread(notify, message, markup=False)
            except (RuntimeError, TypeError):
                pass  # The durable binding is still the authoritative outcome.

    @staticmethod
    def _root_exclusions(
        directory, exclusions: frozenset[Path]
    ) -> tuple[SensitiveExclusion, ...]:
        root_parts = tuple(map(fold_path_part, directory.canonical_root.parts))
        relative = set()
        for path in exclusions:
            parts = tuple(map(fold_path_part, path.parts))
            if parts[: len(root_parts)] == root_parts:
                remaining = Path(*path.parts[len(root_parts) :]).as_posix()
                relative.add(SensitiveExclusion("subtree", remaining))
            elif root_parts[: len(parts)] == parts:
                relative.add(SensitiveExclusion("subtree", "."))
        return tuple(sorted(relative))

    def _model_matches(self, directory, found) -> list[dict]:
        folder_id, label = self.folders.setdefault(
            directory, (uuid4().hex, f"Folder {len(self.folders) + 1}")
        )
        rows = []
        for entry in found:
            match_id = uuid4().hex
            self.matches[match_id] = (directory, replace(entry, excerpt=""))
            rows.append(
                {
                    "folder": label,
                    "folder_id": folder_id,
                    "relative_path": entry.relative_path,
                    "match_id": match_id,
                    "line": entry.line,
                    "excerpt": entry.excerpt,
                }
            )
        return rows

    def _policy(
        self, provider, name: str, reads_content: bool, *, check_workspace: bool = True
    ) -> str:
        from tldw_chatbook.MCP.permission_store import ALWAYS_ASK_TOOLS

        try:
            if not _enabled() or self.permissions.get_kill_switch():
                return "External folder access is Off."
            if check_workspace:
                workspace = self.registry.get_workspace(self.tree.workspace)
                if workspace is None or workspace.archived:
                    return "The owning workspace is unavailable."
            hubs = [provider.hub_tool_for(name)]
            if reads_content:
                hubs.append(provider.external_read_policy_tool())
            disabled = self.tree.session.tool_overrides.disabled_tools
            for hub in hubs:
                if f"local:{hub.name}" in disabled:
                    return f"{hub.name} is Off for this chat."
                persona = self.persona_verdict(hub.name)
                if not persona.advertised:
                    return (
                        f"{hub.name} is unavailable under the current persona policy."
                    )
                state = provider._resolve_state(hub)
                if state.state == "deny":
                    return f"{hub.name} is Off under the current tool policy."
                if state.state not in {"ask", "allow"}:
                    return "External folder permission could not be read."
                if name != PROPOSE_WORKSPACE_FOLDER and (
                    (hub.server_key, hub.name) in ALWAYS_ASK_TOOLS
                    or persona.requires_confirmation
                ):
                    return f"{hub.name} requires individual approval for each call."
        except Exception:
            return "External folder permission could not be read."
        return ""


def _enabled() -> bool:
    from tldw_chatbook.config import coerce_bool_setting, get_cli_setting

    return coerce_bool_setting(
        get_cli_setting("tools", "external_folder_access_enabled", True), True
    )


def compose_external_files(
    tree, service, persona_verdict
) -> ConsoleExternalFiles | None:
    """Advertise only from a foreground primary local workspace turn."""
    from tldw_chatbook.Chat.console_chat_models import CONSOLE_GLOBAL_WORKSPACE_ID

    if (
        tree is None
        or tree.origin != WorkOrigin.MANUAL
        or tree.light_surface
        or tree.workspace
        in {None, "", DEFAULT_WORKSPACE_ID, CONSOLE_GLOBAL_WORKSPACE_ID}
        or getattr(tree.session, "runtime_backend", "local") != "local"
        or read_served_relay_publisher(tree.app) is not None
        or not _enabled()
    ):
        return None
    registry = read_workspace_registry(tree.app)
    return (
        ConsoleExternalFiles(tree, registry, service, persona_verdict)
        if registry is not None
        else None
    )
