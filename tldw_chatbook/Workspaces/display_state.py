"""Pure display state for workspace-aware Console surfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from loguru import logger

from tldw_chatbook.Sync_Interop.sync_promotion_state import build_sync_promotion_state
from tldw_chatbook.Sync_Interop.sync_readiness import (
    DEFAULT_SYNC_ELIGIBILITY_REGISTRY,
    build_sync_readiness_report,
)

from .models import (
    DEFAULT_WORKSPACE_ID,
    RuntimeBindingKind,
    RuntimeBindingStatus,
    WorkspaceAuthority,
    WorkspaceMembership,
    WorkspaceOperation,
    WorkspaceRecord,
    WorkspaceRuntimeBinding,
    WorkspaceSyncStatus,
    WorkspaceTransferPolicy,
)
from .eligibility import evaluate_workspace_eligibility

if TYPE_CHECKING:
    from .conversation_browser_state import ConsoleConversationBrowserState
    from .workspace_tree_state import WorkspaceTreeWorkspace

logger = logger.bind(module="WorkspaceDisplayState")

LIBRARY_WORKSPACE_VISIBILITY_COPY = (
    "Browse/search: all Library and Notes items remain visible."
)
LIBRARY_WORKSPACE_COLLECTIONS_COPY = (
    "Collections: browse and organize; staging is read-only"
)
LIBRARY_WORKSPACE_IMPORT_EXPORT_COPY = "Import/Export: copy or reference sources"


@dataclass(frozen=True)
class ConsoleWorkspaceConversationRow:
    """One conversation row shown inside the Console workspace context tray."""

    conversation_id: str
    title: str
    status: str = ""
    selected: bool = False


CONSOLE_WORKSPACE_CONVERSATION_RESULT_LIMIT = 50
CONSOLE_WORKSPACE_CONVERSATION_MIN_VISIBLE_ROWS = 4
CONSOLE_WORKSPACE_CONVERSATION_MAX_VISIBLE_ROWS = 12
# Nominal (minimum) rail conversation-row height: one name line + the
# metadata line + the row's bottom margin. Rows whose names wrap to two
# lines render one line taller. This constant intentionally stays at the
# minimum: it only feeds the visible-row-count heuristic below, where a
# slight overestimate merely loads a row or two more than fits (the list
# scrolls); it must NOT be used for layout math (the tray derives real
# heights from the wrap result -- see console_workspace_context.py).
CONSOLE_WORKSPACE_CONVERSATION_ROW_HEIGHT = 3
CONSOLE_WORKSPACE_CONVERSATION_HEIGHT_RATIO = 0.45


@dataclass(frozen=True)
class ConsoleWorkspaceConversationSectionState:
    """Renderable state for the Console workspace Conversations subsection."""

    workspace_id: str
    collapsed: bool
    query: str
    selected_summary: str
    rows: tuple[ConsoleWorkspaceConversationRow, ...]
    workspace_total_count: int | None = None
    result_total_count: int | None = None
    result_limit: int = CONSOLE_WORKSPACE_CONVERSATION_RESULT_LIMIT
    status_copy: str = ""
    empty_copy: str = ""
    search_enabled: bool = True
    new_conversation_enabled: bool = True
    error_copy: str = ""


def console_workspace_conversation_visible_rows(body_height: int | None) -> int:
    """Return the adaptive visible row count for the conversation list.

    Args:
        body_height: Available Console body height, or ``None`` when the
            mounted body has not been measured yet.

    Returns:
        A clamped row count for the bounded workspace conversation list.
    """

    if body_height is None or body_height <= 0:
        return CONSOLE_WORKSPACE_CONVERSATION_MIN_VISIBLE_ROWS
    target_rows = int(
        (int(body_height) * CONSOLE_WORKSPACE_CONVERSATION_HEIGHT_RATIO)
        // CONSOLE_WORKSPACE_CONVERSATION_ROW_HEIGHT
    )
    return max(
        CONSOLE_WORKSPACE_CONVERSATION_MIN_VISIBLE_ROWS,
        min(CONSOLE_WORKSPACE_CONVERSATION_MAX_VISIBLE_ROWS, target_rows),
    )


def console_workspace_conversation_result_copy(
    *,
    query: str,
    result_total_count: int | None,
    result_limit: int = CONSOLE_WORKSPACE_CONVERSATION_RESULT_LIMIT,
) -> str:
    """Return explicit search result count copy for the conversation rail.

    Args:
        query: Current workspace conversation search text.
        result_total_count: Total number of scoped matches, or ``None`` when
            no search result count should be shown.
        result_limit: Maximum number of result rows rendered in the rail.

    Returns:
        Human-readable count copy for scoped search results, or an empty
        string when no count should be displayed.
    """

    if not str(query or "").strip() or result_total_count is None:
        return ""
    total = max(0, int(result_total_count))
    limit = max(1, int(result_limit))
    if total > limit:
        return f"Showing {limit} of {total} matches"
    return f"{total} match" if total == 1 else f"{total} matches"


@dataclass(frozen=True)
class ConsoleWorkspaceServerAdapterState:
    """Server adapter availability for future workspace hydration paths.

    Attributes:
        available: Whether a server workspace adapter is available for the
            active workspace context.
        detail: Human-readable readiness or recovery detail for the adapter.
    """

    available: bool
    detail: str = ""


@dataclass(frozen=True)
class ConsoleWorkspaceHandoffRow:
    """One source/conversation/artifact handoff eligibility row.

    Attributes:
        item_type: Type of item being considered for workspace handoff.
        item_id: Stable item identifier from the source registry.
        title: Display title shown in the Console workspace context.
        transfer_policy: Copy/reference/metadata/local-only handoff policy.
        handoff_label: User-facing policy label.
        portable: Whether the item can be staged into the active workspace.
        detail: Recovery or audit detail explaining the handoff state.
    """

    item_type: str
    item_id: str
    title: str
    transfer_policy: WorkspaceTransferPolicy
    handoff_label: str
    portable: bool
    detail: str


@dataclass(frozen=True)
class ConsoleWorkspaceACPHandoffState:
    """Visible readiness state for future ACP task/run package handoff.

    Attributes:
        status: Machine-readable readiness state such as unavailable, ready,
            blocked, or failed.
        detail: User-facing readiness or recovery copy.
        audit_detail: Audit summary for the last ACP package handoff attempt.
    """

    status: str = "unavailable"
    detail: str = "ACP task/run package handoff is not wired."
    audit_detail: str = "Audit: no ACP package was sent."


@dataclass(frozen=True)
class ConsoleWorkspaceContextState:
    """Renderable Console workspace context snapshot."""

    heading: str
    workspace_label: str
    authority_label: str
    sync_label: str
    runtime_label: str
    conversation_rows: tuple[ConsoleWorkspaceConversationRow, ...]
    conversation_empty_copy: str
    conversation_section: ConsoleWorkspaceConversationSectionState | None = field(
        default=None,
        kw_only=True,
    )
    conversation_browser: ConsoleConversationBrowserState | None = field(
        default=None,
        kw_only=True,
    )
    workspace_tree: tuple[WorkspaceTreeWorkspace, ...] = field(
        default=(),
        kw_only=True,
    )
    active_workspace_id: str = field(default="", kw_only=True)
    workspace_query: str = field(default="", kw_only=True)
    workspace_loading: bool = field(default=False, kw_only=True)
    workspace_error: str = field(default="", kw_only=True)
    workspace_retry_available: bool = field(default=False, kw_only=True)
    workspace_marks_available: bool = field(default=False, kw_only=True)
    change_workspace_enabled: bool
    change_workspace_recovery: str
    new_conversation_enabled: bool
    new_conversation_recovery: str
    recovery_copy: str
    workspace_name: str = ""
    #: Stable identity for non-activating workspace actions.  Display text is
    #: intentionally not used to address a workspace.
    workspace_id: str = ""
    scope_label: str = ""
    #: TASK-373: raw conversation identifier kept out of the primary
    #: Conversation row (RAG-45: renamed from "Scope"), surfaced only as a
    #: hover detail.
    scope_detail: str = ""
    new_workspace_enabled: bool = False
    #: Whether the workspace-level RAG retrieval-scope affordance (task-13)
    #: should be enabled. ``True`` only when the active workspace is a real
    #: registry row (``registry_service.get_active_workspace()`` returned a
    #: concrete ``WorkspaceRecord``, including the real built-in Default
    #: workspace) -- never for the "Local Default"/error/no-registry
    #: sentinel states below, which have no real ``workspace_id`` to scope.
    rag_scope_enabled: bool = False
    workspace_files_available: bool = False
    workspace_files_available_by_id: Mapping[str, bool] = field(
        default_factory=lambda: MappingProxyType({})
    )
    server_readiness_label: str = "Server: local fallback"
    server_readiness_detail: str = (
        "Local registry is authoritative. No background sync is running."
    )
    handoff_rows: tuple[ConsoleWorkspaceHandoffRow, ...] = ()
    acp_handoff_label: str = "ACP task/run: unavailable"
    acp_handoff_detail: str = "ACP task/run package handoff is not wired."
    acp_handoff_audit: str = "Audit: no ACP package was sent."

    def __post_init__(self) -> None:
        """Keep nested presentation maps immutable with the frozen snapshot."""
        object.__setattr__(
            self,
            "workspace_files_available_by_id",
            MappingProxyType(dict(self.workspace_files_available_by_id)),
        )


@dataclass(frozen=True)
class LibraryWorkspaceSourceRow:
    """One visible Library source row annotated with workspace-context authority."""

    item_type: str
    item_id: str
    title: str
    workspace_ids: tuple[str, ...]
    workspace_label: str
    visible: bool
    active_context_eligible: bool
    authority_label: str
    context_label: str
    recovery_copy: str = ""
    #: (task-32056) The rule's own reason code, so a consumer can render a
    #: short inline label and decide whether linking would resolve it,
    #: instead of pattern-matching ``recovery_copy``.
    reason_code: str = ""


@dataclass(frozen=True)
class LibraryWorkspaceDepthState:
    """Renderable Library workspace-depth snapshot."""

    heading: str
    workspace_label: str
    workspace_name: str
    visibility_label: str
    handoff_label: str
    context_handoff_enabled: bool
    context_handoff_tooltip: str
    source_authority_label: str
    collections_membership_label: str
    import_export_label: str
    source_rows: tuple[LibraryWorkspaceSourceRow, ...]
    recovery_copy: str = ""


#: TASK-36571.1: the workspace labels ``build_console_workspace_state`` gives
#: a missing or unreadable registry, and a registry with no active workspace.
CONSOLE_WORKSPACE_LABEL_UNAVAILABLE = "No workspace selected"
CONSOLE_WORKSPACE_LABEL_LOCAL_DEFAULT = "Workspace: Local Default"


def _console_active_workspace_label(active_workspace: WorkspaceRecord) -> str:
    return f"Workspace: {active_workspace.name}"


def console_workspace_label(registry_service: Any) -> str:
    """Return ``build_console_workspace_state``'s workspace label alone.

    TASK-36571.1: the label depends only on the registry's active workspace,
    so the surfaces that show nothing else of the build (the rail badge and
    the Inspector's conversation rows) read it with one display read instead
    of the whole Conversations browser build. A raised read gets the
    build's unreadable-registry label; the build logs that failure.

    Args:
        registry_service: The same registry service (or display-read view)
            the build reads.

    Returns:
        The label the build would show for this registry right now.
    """
    if registry_service is None:
        return CONSOLE_WORKSPACE_LABEL_UNAVAILABLE
    try:
        active_workspace = registry_service.get_active_workspace()
    except Exception:  # noqa: BLE001 - the build's degraded label; it logs.
        return CONSOLE_WORKSPACE_LABEL_UNAVAILABLE
    if active_workspace is None:
        return CONSOLE_WORKSPACE_LABEL_LOCAL_DEFAULT
    return _console_active_workspace_label(active_workspace)


def build_console_workspace_state(
    *,
    registry_service: Any,
    current_conversation: str | None,
    conversations: Iterable[ConsoleWorkspaceConversationRow] | None = None,
    server_adapter_state: ConsoleWorkspaceServerAdapterState | None = None,
    acp_handoff_state: ConsoleWorkspaceACPHandoffState | None = None,
    runtime_bindings_by_workspace: Mapping[
        str, Sequence[WorkspaceRuntimeBinding]
    ] | None = None,
) -> ConsoleWorkspaceContextState:
    """Build Console workspace display state from the local registry seam.

    Args:
        registry_service: Local workspace registry service used to read the
            active workspace, runtime bindings, and workspace memberships. A
            missing or failing service produces a safe degraded state.
        current_conversation: Active conversation id used to mark the selected
            conversation row, when it belongs to the active workspace.
        conversations: Optional prebuilt conversation rows. When omitted, rows
            are derived from `conversation` workspace memberships.
        server_adapter_state: Optional server adapter readiness snapshot used
            to render unavailable, ready, conflict, or remote-only workspace
            hydration states without starting sync.
        acp_handoff_state: Optional ACP task/run package handoff snapshot used
            to render unavailable, ready, failed, blocked, and audit states.
        runtime_bindings_by_workspace: Optional precomputed immutable runtime
            binding snapshot. When supplied, missing entries deliberately
            render as no bindings rather than reading the registry or
            filesystem on the caller's thread.

    Returns:
        Renderable Console workspace context state.
    """

    # TASK-373/387: the rail Conversation row (RAG-45: renamed from "Scope",
    # which collided with the unrelated RAG-retrieval-scope concept) showed
    # the raw conversation UUID (no user meaning, wrapped mid-token across
    # two lines). Show a human-readable label and keep the identifier as a
    # hover detail (below), not in the primary row.
    scope_label = "This conversation" if current_conversation else ""
    scope_detail = str(current_conversation or "")
    if registry_service is None:
        acp_state = _acp_handoff_state(acp_handoff_state)
        return ConsoleWorkspaceContextState(
            heading="Convos & Workspaces",
            workspace_label=CONSOLE_WORKSPACE_LABEL_UNAVAILABLE,
            workspace_name="",
            scope_label=scope_label,
            scope_detail=scope_detail,
            new_workspace_enabled=False,
            authority_label="Authority: unavailable",
            sync_label="Sync: unavailable",
            runtime_label="Runtime: unavailable",
            conversation_rows=(),
            conversation_empty_copy="Workspace conversations are unavailable.",
            conversation_section=None,
            change_workspace_enabled=False,
            change_workspace_recovery="Workspace service not ready.",
            new_conversation_enabled=False,
            new_conversation_recovery="Workspace service not ready.",
            recovery_copy="Workspace service not ready. Restart or open Settings if this persists.",
            server_readiness_label="Server: unavailable",
            server_readiness_detail=(
                "Workspace registry service is not ready. Server-backed hydration "
                "remains behind the workspace adapter boundary. No background sync "
                "is running."
            ),
            acp_handoff_label=acp_state[0],
            acp_handoff_detail=acp_state[1],
            acp_handoff_audit=acp_state[2],
        )

    try:
        active_workspace = registry_service.get_active_workspace()
    except Exception:
        logger.opt(exception=True).warning(
            "Failed to read active workspace for Console context rail",
        )
        acp_state = _acp_handoff_state(acp_handoff_state)
        return ConsoleWorkspaceContextState(
            heading="Convos & Workspaces",
            workspace_label=CONSOLE_WORKSPACE_LABEL_UNAVAILABLE,
            workspace_name="",
            scope_label=scope_label,
            scope_detail=scope_detail,
            new_workspace_enabled=False,
            authority_label="Authority: unavailable",
            sync_label="Sync: unavailable",
            runtime_label="Runtime: unavailable",
            conversation_rows=(),
            conversation_empty_copy="Workspace conversations are unavailable.",
            conversation_section=None,
            change_workspace_enabled=False,
            change_workspace_recovery="Workspace registry could not be read.",
            new_conversation_enabled=False,
            new_conversation_recovery="Workspace registry could not be read.",
            recovery_copy="Workspace registry could not be read. Check local workspace storage.",
            server_readiness_label="Server: unavailable",
            server_readiness_detail=(
                "Workspace registry could not be read. Server-backed hydration "
                "remains behind the workspace adapter boundary. No background sync "
                "is running."
            ),
            acp_handoff_label=acp_state[0],
            acp_handoff_detail=acp_state[1],
            acp_handoff_audit=acp_state[2],
        )

    if active_workspace is None:
        workspaces = _safe_workspaces(registry_service)
        can_switch = bool(workspaces)
        acp_state = _acp_handoff_state(acp_handoff_state)
        return ConsoleWorkspaceContextState(
            heading="Convos & Workspaces",
            workspace_label=CONSOLE_WORKSPACE_LABEL_LOCAL_DEFAULT,
            workspace_name="Local Default",
            scope_label=scope_label,
            scope_detail=scope_detail,
            new_workspace_enabled=True,
            authority_label="Authority: local registry ready",
            sync_label="Sync: not configured",
            runtime_label="Local file tools: Private scratch",
            conversation_rows=(),
            conversation_empty_copy="No active workspace conversations.",
            conversation_section=None,
            change_workspace_enabled=can_switch,
            change_workspace_recovery=(
                ""
                if can_switch
                else "Create one with the rail's New button or in Settings > Workspaces."
            ),
            new_conversation_enabled=True,
            new_conversation_recovery="",
            recovery_copy=("" if can_switch else "Workspace switching: locked"),
            server_readiness_label="Server: local fallback",
            server_readiness_detail=(
                "Local registry fallback is active. No background sync is running."
            ),
            acp_handoff_label=acp_state[0],
            acp_handoff_detail=acp_state[1],
            acp_handoff_audit=acp_state[2],
        )

    # Filesystem status belongs to the controller's off-loop snapshot worker.
    # A pure UI-loop state build must fail closed when no snapshot is ready.
    runtime_bindings = tuple(
        (runtime_bindings_by_workspace or {}).get(active_workspace.workspace_id, ())
    )
    missing_folder_count = _missing_folder_count(runtime_bindings)
    workspaces = _safe_workspaces(registry_service)
    can_switch = len(workspaces) > 1
    is_default_workspace = active_workspace.workspace_id == DEFAULT_WORKSPACE_ID
    memberships = _safe_memberships(registry_service, active_workspace)
    source_rows = (
        tuple(conversations)
        if conversations is not None
        else _conversation_rows_from_memberships(
            registry_service, active_workspace, memberships
        )
    )
    rows = tuple(_select_conversation(row, current_conversation) for row in source_rows)
    server_label, server_detail = _server_readiness(
        active_workspace,
        server_adapter_state,
    )
    acp_state = _acp_handoff_state(acp_handoff_state)
    return ConsoleWorkspaceContextState(
        heading="Convos & Workspaces",
        workspace_label=_console_active_workspace_label(active_workspace),
        workspace_name=active_workspace.name,
        active_workspace_id=str(active_workspace.workspace_id),
        workspace_id=active_workspace.workspace_id,
        scope_label=scope_label,
        scope_detail=scope_detail,
        new_workspace_enabled=True,
        rag_scope_enabled=True,
        workspace_files_available=any(
            getattr(binding, "binding_kind", None)
            is RuntimeBindingKind.LOCAL_FILESYSTEM
            and getattr(binding, "status", None) is RuntimeBindingStatus.READY
            for binding in runtime_bindings
        ),
        authority_label=f"Authority: {active_workspace.authority.value}",
        sync_label=_workspace_sync_label(active_workspace),
        runtime_label=(
            "Local file tools: Private scratch"
            if is_default_workspace
            else _runtime_label(runtime_bindings)
        ),
        conversation_rows=rows,
        conversation_empty_copy="No conversations in this workspace yet.",
        conversation_section=None,
        change_workspace_enabled=can_switch,
        change_workspace_recovery=(
            "" if can_switch else "Add another workspace before switching."
        ),
        new_conversation_enabled=True,
        new_conversation_recovery="",
        recovery_copy=_console_workspace_recovery_copy(
            can_switch=can_switch,
            is_default_workspace=is_default_workspace,
            missing_folder_count=missing_folder_count,
        ),
        server_readiness_label=server_label,
        server_readiness_detail=server_detail,
        handoff_rows=_handoff_rows_from_memberships(
            registry_service, active_workspace, memberships
        ),
        acp_handoff_label=acp_state[0],
        acp_handoff_detail=acp_state[1],
        acp_handoff_audit=acp_state[2],
    )


def build_library_workspace_depth_state(
    *,
    registry_service: Any,
    source_records: Mapping[str, Iterable[Mapping[str, Any]]],
) -> LibraryWorkspaceDepthState:
    """Build Library workspace depth state without filtering visible records.

    The Library remains a global browse/search/edit surface. Workspace context
    only changes whether a source can be staged into active Console/RAG/agent
    context.

    Args:
        registry_service: Workspace registry service used to read the active
            workspace, item memberships, and workspace labels. A missing or
            failing service produces a safe degraded state.
        source_records: Visible Library records grouped by source type. Records
            without a stable identifier remain globally visible elsewhere, but
            are omitted from workspace staging calculations.

    Returns:
        Renderable Library workspace-depth snapshot for the Library workbench.
    """

    if registry_service is None:
        rows = _library_source_rows_without_workspace(source_records)
        return LibraryWorkspaceDepthState(
            heading="Workspaces",
            workspace_label="Workspace: unavailable",
            workspace_name="unavailable",
            visibility_label=LIBRARY_WORKSPACE_VISIBILITY_COPY,
            handoff_label="Console/RAG handoff: blocked until workspace registry is ready",
            context_handoff_enabled=False,
            context_handoff_tooltip="Workspace registry is unavailable.",
            source_authority_label="Source authority: unavailable",
            collections_membership_label=LIBRARY_WORKSPACE_COLLECTIONS_COPY,
            import_export_label=LIBRARY_WORKSPACE_IMPORT_EXPORT_COPY,
            source_rows=rows,
            recovery_copy="Workspace registry is unavailable. Retry after local workspace storage is ready.",
        )

    try:
        active_workspace = registry_service.get_active_workspace()
    except Exception:
        logger.opt(exception=True).warning(
            "Failed to read active workspace for Library workspace depth",
        )
        rows = _library_source_rows_without_workspace(source_records)
        return LibraryWorkspaceDepthState(
            heading="Workspaces",
            workspace_label="Workspace: unavailable",
            workspace_name="unavailable",
            visibility_label=LIBRARY_WORKSPACE_VISIBILITY_COPY,
            handoff_label="Console/RAG handoff: blocked until workspace registry can be read",
            context_handoff_enabled=False,
            context_handoff_tooltip="Workspace registry could not be read.",
            source_authority_label="Source authority: unavailable",
            collections_membership_label=LIBRARY_WORKSPACE_COLLECTIONS_COPY,
            import_export_label=LIBRARY_WORKSPACE_IMPORT_EXPORT_COPY,
            source_rows=rows,
            recovery_copy="Workspace registry could not be read. Check local workspace storage.",
        )

    if active_workspace is None:
        rows = _library_source_rows_without_workspace(source_records)
        return LibraryWorkspaceDepthState(
            heading="Workspaces",
            workspace_label="Workspace: Local Default",
            workspace_name="Local Default",
            visibility_label=LIBRARY_WORKSPACE_VISIBILITY_COPY,
            handoff_label=(
                "Console/RAG handoff: local default source snapshot"
                if rows
                else "Console/RAG handoff: unavailable until sources exist"
            ),
            context_handoff_enabled=bool(rows),
            context_handoff_tooltip=(
                "Stage local Library source context in Console."
                if rows
                else "Add Library sources before staging context in Console."
            ),
            source_authority_label="Source authority: local default",
            collections_membership_label=LIBRARY_WORKSPACE_COLLECTIONS_COPY,
            import_export_label=LIBRARY_WORKSPACE_IMPORT_EXPORT_COPY,
            source_rows=rows,
            recovery_copy="Select a workspace to preview workspace-specific context eligibility.",
        )

    source_items: list[tuple[str, str, Mapping[str, Any]]] = []
    for source_type, records in source_records.items():
        item_type = _library_workspace_item_type(source_type)
        for record in records:
            item_id = _library_source_record_id(record)
            if item_id is not None:
                source_items.append((item_type, item_id, record))

    memberships_by_item = None
    read_memberships = getattr(registry_service, "get_memberships_for_items", None)
    if source_items and callable(read_memberships):
        try:
            memberships_by_item = read_memberships(
                (item_type, item_id) for item_type, item_id, _ in source_items
            )
        except Exception as exc:
            logger.bind(exception_type=type(exc).__name__).warning(
                "Grouped Library workspace membership read failed"
            )

    workspace_name_cache: dict[str, str] = {}
    rows: list[LibraryWorkspaceSourceRow] = []
    # TASK-34000.24: resolved BEFORE the row loop so every row's recovery
    # copy names the workspace the same way the panel heading does.
    workspace_display_name = library_workspace_display_name(active_workspace)
    row_workspace_name = (
        ""
        if workspace_display_name == NAMELESS_WORKSPACE_LABEL
        else workspace_display_name
    )
    for item_type, item_id, record in source_items:
        memberships = (
            _safe_item_memberships(registry_service, item_type, item_id)
            if memberships_by_item is None
            else memberships_by_item.get((item_type, item_id), ())
        )
        rows.append(
            _library_workspace_source_row(
                registry_service,
                active_workspace,
                item_type,
                item_id,
                record,
                memberships,
                workspace_name_cache,
                active_workspace_name=row_workspace_name,
            )
        )
    if not rows:
        return LibraryWorkspaceDepthState(
            heading="Workspaces",
            workspace_label=f"Workspace: {workspace_display_name}",
            workspace_name=workspace_display_name,
            visibility_label=LIBRARY_WORKSPACE_VISIBILITY_COPY,
            handoff_label="Console/RAG handoff: unavailable until sources exist",
            context_handoff_enabled=False,
            context_handoff_tooltip="Add Library sources before staging context in Console.",
            source_authority_label=f"Source authority: active workspace {active_workspace.workspace_id}",
            collections_membership_label=LIBRARY_WORKSPACE_COLLECTIONS_COPY,
            import_export_label=LIBRARY_WORKSPACE_IMPORT_EXPORT_COPY,
            source_rows=(),
            recovery_copy=(
                "Workspace switching changes context eligibility, not Library visibility."
            ),
        )
    eligible_count = sum(row.active_context_eligible for row in rows)
    blocked_count = len(rows) - eligible_count
    handoff_enabled = bool(rows) and blocked_count == 0
    tooltip = (
        "Stage active-workspace Library source context in Console."
        if handoff_enabled
        else (
            "Copy or link blocked Library sources into the active workspace before "
            "using them in Console."
        )
    )
    return LibraryWorkspaceDepthState(
        heading="Workspaces",
        workspace_label=f"Workspace: {workspace_display_name}",
        workspace_name=workspace_display_name,
        visibility_label=LIBRARY_WORKSPACE_VISIBILITY_COPY,
        handoff_label=(
            f"Console/RAG handoff: {eligible_count} eligible"
            + (f", {blocked_count} blocked" if blocked_count else "")
        ),
        context_handoff_enabled=handoff_enabled,
        context_handoff_tooltip=tooltip,
        source_authority_label=f"Source authority: active workspace {active_workspace.workspace_id}",
        collections_membership_label=LIBRARY_WORKSPACE_COLLECTIONS_COPY,
        import_export_label=LIBRARY_WORKSPACE_IMPORT_EXPORT_COPY,
        source_rows=tuple(rows),
        recovery_copy=(
            "Workspace switching changes context eligibility, not Library visibility."
        ),
    )


def _safe_runtime_bindings(
    registry_service: Any,
    active_workspace: WorkspaceRecord,
) -> tuple[WorkspaceRuntimeBinding, ...]:
    try:
        runtime_bindings = registry_service.list_runtime_bindings(
            active_workspace.workspace_id
        )
        if not runtime_bindings:
            return ()
        return tuple(
            _recompute_filesystem_binding_status(binding)
            for binding in runtime_bindings
        )
    except Exception:
        logger.opt(exception=True).warning(
            "Failed to read workspace runtime bindings for Console context rail",
        )
        return ()


def _recompute_filesystem_binding_status(
    binding: WorkspaceRuntimeBinding,
) -> WorkspaceRuntimeBinding:
    """Recompute a local-filesystem binding's status straight from disk.

    Stored ``status`` is display-only and is never trusted for
    local-filesystem bindings here: the bound folder may have been
    deleted, or replaced by a symlink/mount that resolves somewhere else,
    which would otherwise let the Console context rail keep reporting a
    widened root as "ready" (ADR-028). Non local-filesystem bindings are
    returned unchanged.

    Args:
        binding: The runtime binding to check.

    Returns:
        ``binding`` unchanged if it is not a local-filesystem binding or
        its recomputed status matches the stored one; otherwise a copy with
        ``status`` set to MISSING (folder gone, a symlink, or its resolved
        path no longer matches its own stored, already-resolved locator)
        or READY.
    """
    if str(binding.binding_kind) not in (
        "local-filesystem",
        str(RuntimeBindingKind.LOCAL_FILESYSTEM),
    ):
        return binding
    if binding.import_review_required:
        return binding
    folder = Path(binding.locator)
    is_missing = True
    if folder.is_dir() and not folder.is_symlink():
        try:
            is_missing = folder.resolve() != folder
        except OSError:
            is_missing = True
    status = RuntimeBindingStatus.MISSING if is_missing else RuntimeBindingStatus.READY
    if status == binding.status:
        return binding
    return WorkspaceRuntimeBinding(
        workspace_id=binding.workspace_id,
        binding_id=binding.binding_id,
        binding_kind=binding.binding_kind,
        label=binding.label,
        locator=binding.locator,
        status=status,
        metadata=binding.metadata,
        created_at=binding.created_at,
        updated_at=binding.updated_at,
    )


def _safe_workspaces(registry_service: Any) -> tuple[WorkspaceRecord, ...]:
    if registry_service is None:
        return ()
    try:
        workspaces = registry_service.list_workspaces()
    except Exception:
        logger.opt(exception=True).warning(
            "Failed to list workspaces for display state"
        )
        return ()
    return tuple(workspaces or ())


def _safe_memberships(
    registry_service: Any,
    active_workspace: WorkspaceRecord,
) -> tuple[Any, ...]:
    """Read this workspace's memberships once, failing closed to no rows.

    ``list_workspace_memberships`` is an unpaged ``SELECT *`` with no ``LIMIT``
    and this build runs on the Textual event loop, so the conversation and
    handoff rows share one read rather than issuing it twice (TASK-32901).
    """
    try:
        return tuple(
            registry_service.list_workspace_memberships(
                active_workspace.workspace_id
            )
            or ()
        )
    except Exception:
        logger.opt(exception=True).warning(
            "Failed to read workspace memberships for Console context rail",
        )
        return ()


def _conversation_rows_from_memberships(
    registry_service: Any,
    active_workspace: WorkspaceRecord,
    memberships: tuple[Any, ...] | None = None,
) -> tuple[ConsoleWorkspaceConversationRow, ...]:
    if memberships is None:
        memberships = _safe_memberships(registry_service, active_workspace)
    if not memberships:
        return ()
    conversation_memberships = tuple(
        membership
        for membership in memberships
        if membership.item_type == "conversation"
    )
    duplicate_titles = _duplicate_membership_titles(conversation_memberships)
    rows: list[ConsoleWorkspaceConversationRow] = []
    for membership in conversation_memberships:
        rows.append(
            ConsoleWorkspaceConversationRow(
                conversation_id=membership.item_id,
                title=_membership_display_title(membership, duplicate_titles),
                status=membership.role,
            )
        )
    return tuple(rows)


def _handoff_rows_from_memberships(
    registry_service: Any,
    active_workspace: WorkspaceRecord,
    memberships: tuple[Any, ...] | None = None,
) -> tuple[ConsoleWorkspaceHandoffRow, ...]:
    if memberships is None:
        memberships = _safe_memberships(registry_service, active_workspace)
    memberships_seq = tuple(memberships or ())
    duplicate_titles = _duplicate_membership_titles(memberships_seq)
    rows: list[ConsoleWorkspaceHandoffRow] = []
    for membership in memberships_seq:
        rows.append(_handoff_row_from_membership(membership, duplicate_titles))
    return tuple(rows)


def _handoff_row_from_membership(
    membership: WorkspaceMembership,
    duplicate_titles: set[str] | None = None,
) -> ConsoleWorkspaceHandoffRow:
    policy = membership.transfer_policy
    label = f"Handoff: {policy.value}"
    portable = policy != WorkspaceTransferPolicy.LOCAL_ONLY
    details = {
        WorkspaceTransferPolicy.COPY: (
            "Eligible by copying source content into an explicit handoff package."
        ),
        WorkspaceTransferPolicy.REFERENCE: (
            "Eligible by uploading a stable source reference or pointer."
        ),
        WorkspaceTransferPolicy.METADATA_ONLY: (
            "Eligible as metadata only; source content is not copied."
        ),
        WorkspaceTransferPolicy.LOCAL_ONLY: (
            "Local-only; not portable to server or ACP package handoff."
        ),
    }
    return ConsoleWorkspaceHandoffRow(
        item_type=membership.item_type,
        item_id=membership.item_id,
        title=_membership_display_title(membership, duplicate_titles or set()),
        transfer_policy=policy,
        handoff_label=label,
        portable=portable,
        detail=details[policy],
    )


def _duplicate_membership_titles(
    memberships: Iterable[WorkspaceMembership],
) -> set[str]:
    counts: dict[str, int] = {}
    for membership in memberships:
        title = _membership_base_title(membership)
        counts[title] = counts.get(title, 0) + 1
    return {title for title, count in counts.items() if count > 1}


def _membership_display_title(
    membership: WorkspaceMembership,
    duplicate_titles: set[str],
) -> str:
    title = _membership_base_title(membership)
    if title not in duplicate_titles:
        return title
    short_id = str(membership.item_id or "").strip()[:8]
    return f"{title} [{short_id}]" if short_id else title


def _membership_base_title(membership: WorkspaceMembership) -> str:
    return str(membership.title or membership.item_id).strip()


def _library_source_rows_without_workspace(
    source_records: Mapping[str, Iterable[Mapping[str, Any]]],
) -> tuple[LibraryWorkspaceSourceRow, ...]:
    rows: list[LibraryWorkspaceSourceRow] = []
    for source_type, records in source_records.items():
        for record in records:
            item_type = _library_workspace_item_type(source_type)
            item_id = _library_source_record_id(record)
            if not item_id:
                continue
            rows.append(
                LibraryWorkspaceSourceRow(
                    item_type=item_type,
                    item_id=item_id,
                    title=_library_source_record_title(record, item_id),
                    workspace_ids=(),
                    workspace_label="Unscoped",
                    visible=True,
                    active_context_eligible=True,
                    authority_label="Workspace: unscoped",
                    context_label="Console/RAG: local default",
                    reason_code="visible",
                )
            )
    return tuple(rows)


#: What a workspace with no name is called in user-facing copy (fix round 1,
#: M-5): a plain phrase, never the raw id. ``build_library_workspace_depth_
#: state`` hands the eligibility copy ``""`` for such a record so the shared
#: sentence reads "into the active workspace", not "into the the active
#: workspace workspace".
NAMELESS_WORKSPACE_LABEL = "the active workspace"


def library_workspace_display_name(workspace: WorkspaceRecord) -> str:
    """The name the Library shows for a workspace (TASK-34000.24).

    The built-in default is "Local Default" everywhere the Library names it
    (the depth-state heading, the hand-off receipts, the shared refusal
    copy); any other workspace is its own ``name``. Hoisted from the depth
    state builder so the link-on-use seam imports the rule instead of
    copying it. Never the raw id: a nameless record is called
    ``NAMELESS_WORKSPACE_LABEL``.

    Args:
        workspace: The workspace record.

    Returns:
        The display name.
    """
    if workspace.workspace_id == DEFAULT_WORKSPACE_ID:
        return "Local Default"
    return str(workspace.name or "").strip() or NAMELESS_WORKSPACE_LABEL


def _library_workspace_source_row(
    registry_service: Any,
    active_workspace: WorkspaceRecord,
    item_type: str,
    item_id: str,
    record: Mapping[str, Any],
    memberships: tuple[WorkspaceMembership, ...],
    workspace_name_cache: dict[str, str],
    *,
    active_workspace_name: str = "",
) -> LibraryWorkspaceSourceRow:
    title = _library_source_record_title(record, item_id)
    workspace_ids = tuple(membership.workspace_id for membership in memberships)
    decision = evaluate_workspace_eligibility(
        active_workspace_id=active_workspace.workspace_id,
        item_workspace_ids=workspace_ids,
        item_type=item_type,
        operation=WorkspaceOperation.STAGE_IN_CONSOLE,
        active_workspace_name=active_workspace_name,
    )
    return LibraryWorkspaceSourceRow(
        item_type=item_type,
        item_id=item_id,
        title=title,
        workspace_ids=workspace_ids,
        workspace_label=_library_source_workspace_label(
            registry_service,
            workspace_ids,
            workspace_name_cache,
        ),
        visible=decision.visible,
        active_context_eligible=decision.active_context_eligible,
        authority_label=_library_source_authority_label(workspace_ids),
        context_label=(
            "Console/RAG: eligible"
            if decision.active_context_eligible
            else "Console/RAG: blocked"
        ),
        recovery_copy=decision.recovery_copy,
        reason_code=decision.reason_code,
    )


def _safe_item_memberships(
    registry_service: Any,
    item_type: str,
    item_id: str | None,
) -> tuple[WorkspaceMembership, ...]:
    if not item_id:
        return ()
    get_item_memberships = getattr(registry_service, "get_item_memberships", None)
    if not callable(get_item_memberships):
        return ()
    try:
        memberships = get_item_memberships(item_type, item_id)
    except Exception:
        logger.opt(exception=True).warning(
            "Failed to read Library source workspace memberships",
            item_type=item_type,
            item_id=item_id,
        )
        return ()
    return tuple(memberships or ())


def library_item_context_handoff(
    state: LibraryWorkspaceDepthState,
    *,
    item_type: str,
    item_id: str,
) -> tuple[bool, str]:
    """Decide one item's Console/RAG handoff from its OWN row (TASK-15423).

    The aggregate `context_handoff_enabled` requires ``blocked_count == 0``
    across every visible Library row, which is the right policy for bulk
    staging but wrongly let one foreign-workspace item veto single-item
    actions ("Open in Console" on one conversation, "Use in Console" on the
    open media item) for fully eligible items. Per-row eligibility already
    exists; single-item actions consult it here.

    Args:
        state: The Library workspace depth snapshot.
        item_type: Canonical item type as rows carry it (``"conversation"``,
            ``"media"``, ``"note"``).
        item_id: Stable identifier of the selected item.

    Returns:
        ``(eligible, reason)`` — ``(True, "")`` for an eligible row;
        ``(False, <that row's recovery copy>)`` for a blocked row (falling
        back to the aggregate tooltip if the row carries none); and the
        aggregate decision unchanged for an item absent from the row model
        (no stable id, degraded registry), keeping the conservative policy
        for the cases per-row evidence cannot cover.
    """
    for row in state.source_rows:
        if row.item_type == item_type and row.item_id == item_id:
            if row.active_context_eligible:
                return True, ""
            return False, row.recovery_copy or state.context_handoff_tooltip
    return state.context_handoff_enabled, state.context_handoff_tooltip


def library_workspace_item_type(source_type: str) -> str:
    """Map a Library source type (``"notes"``, ``"media"``,
    ``"conversations"``) onto the canonical membership item type.

    Public since fix round 1 (I-2) so Search `u` uses this map rather than
    its own copy.
    """
    return {
        "notes": "note",
        "media": "media",
        "conversations": "conversation",
    }.get(source_type, source_type.rstrip("s") or "source")


_library_workspace_item_type = library_workspace_item_type


def _library_source_record_id(record: Mapping[str, Any]) -> str | None:
    for key in (
        "id",
        "uuid",
        "record_id",
        "backing_id",
        "source_id",
        "item_id",
        "media_id",
        "note_id",
        "conversation_id",
        "backing_media_id",
    ):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, int):
            return str(value)
    return None


def _library_source_record_title(record: Mapping[str, Any], fallback: str) -> str:
    for key in ("title", "name", "label"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return fallback


def _library_source_authority_label(workspace_ids: tuple[str, ...]) -> str:
    if not workspace_ids:
        return "Workspace: unassigned"
    return f"Workspace: {', '.join(workspace_ids)}"


def _library_source_workspace_label(
    registry_service: Any,
    workspace_ids: tuple[str, ...],
    workspace_name_cache: dict[str, str],
) -> str:
    if not workspace_ids:
        return "Unassigned"
    get_workspace = getattr(registry_service, "get_workspace", None)
    if not callable(get_workspace):
        return ", ".join(workspace_ids)
    labels: list[str] = []
    for workspace_id in workspace_ids:
        cached_label = workspace_name_cache.get(workspace_id)
        if cached_label is not None:
            labels.append(cached_label)
            continue
        try:
            workspace = get_workspace(workspace_id)
        except Exception:
            workspace = None
        workspace_name = getattr(workspace, "name", None)
        label = workspace_name if workspace_name else workspace_id
        workspace_name_cache[workspace_id] = label
        labels.append(label)
    return ", ".join(labels)


def _select_conversation(
    row: ConsoleWorkspaceConversationRow,
    current_conversation: str | None,
) -> ConsoleWorkspaceConversationRow:
    return ConsoleWorkspaceConversationRow(
        conversation_id=row.conversation_id,
        title=row.title,
        status=row.status,
        selected=bool(current_conversation)
        and row.conversation_id == current_conversation,
    )


def _runtime_label(bindings: tuple[WorkspaceRuntimeBinding, ...]) -> str:
    """Describe actual local-folder authority added to private scratch."""
    folder_bindings = tuple(
        binding
        for binding in bindings
        if str(binding.binding_kind)
        in ("local-filesystem", str(RuntimeBindingKind.LOCAL_FILESYSTEM))
    )
    ready_count = sum(
        binding.status == RuntimeBindingStatus.READY for binding in folder_bindings
    )
    if not ready_count:
        return "Local file tools: Private scratch"
    return (
        "Local file tools: Private scratch + "
        f"{ready_count} {_plural('folder', ready_count)}"
    )


def _missing_folder_count(bindings: tuple[WorkspaceRuntimeBinding, ...]) -> int:
    """Return how many explicit local folder bindings are currently missing."""
    return sum(
        str(binding.binding_kind)
        in ("local-filesystem", str(RuntimeBindingKind.LOCAL_FILESYSTEM))
        and binding.status == RuntimeBindingStatus.MISSING
        for binding in bindings
    )


def _console_workspace_recovery_copy(
    *,
    can_switch: bool,
    is_default_workspace: bool,
    missing_folder_count: int,
) -> str:
    """Build secondary Workspace diagnostics without weakening scratch status."""
    recovery: list[str] = []
    if not can_switch and not is_default_workspace:
        recovery.append("Workspace switching: only one workspace available.")
    if missing_folder_count:
        subject = (
            "1 bound folder is"
            if missing_folder_count == 1
            else f"{missing_folder_count} bound folders are"
        )
        recovery.append(
            f"{subject} missing. Rebind in Settings > Workspaces to restore access."
        )
    return " ".join(recovery)


def _server_readiness(
    active_workspace: WorkspaceRecord,
    server_adapter_state: ConsoleWorkspaceServerAdapterState | None,
) -> tuple[str, str]:
    no_sync = "No background sync is running."
    adapter_boundary = (
        "Server-backed hydration remains behind the workspace adapter boundary."
    )
    if server_adapter_state is not None and not server_adapter_state.available:
        detail = (
            server_adapter_state.detail.strip()
            or "No server workspace adapter is available."
        )
        return "Server: unavailable", f"{detail} {adapter_boundary} {no_sync}"

    authority = active_workspace.authority
    if authority == WorkspaceAuthority.REMOTE_ONLY:
        return (
            "Server: remote-only",
            f"Remote workspace is visible but not materialized locally. {adapter_boundary} {no_sync}",
        )
    if authority == WorkspaceAuthority.CONFLICT:
        return (
            "Server: conflict",
            f"Local and server workspace state disagree; review required. {no_sync}",
        )
    if authority == WorkspaceAuthority.RUNTIME_MISSING:
        return (
            "Server: runtime missing",
            f"Workspace metadata exists but the runtime binding cannot be restored. {no_sync}",
        )
    if authority in {
        WorkspaceAuthority.SERVER_BACKED,
        WorkspaceAuthority.SYNCING_FROM_SERVER,
    }:
        return (
            "Server: adapter ready",
            f"Server identity exists, but hydration still requires an explicit adapter action. {no_sync}",
        )
    if authority == WorkspaceAuthority.SYNCING_TO_SERVER:
        return (
            "Server: handoff pending",
            f"Workspace is marked for explicit handoff; automatic sync is not active. {no_sync}",
        )
    if authority == WorkspaceAuthority.DETACHED:
        return (
            "Server: detached",
            f"Workspace was previously server-backed but cannot verify server identity. {no_sync}",
        )
    return (
        "Server: local fallback",
        f"Local registry is authoritative for this workspace. {no_sync}",
    )


def _acp_handoff_state(
    state: ConsoleWorkspaceACPHandoffState | None,
) -> tuple[str, str, str]:
    if state is None:
        state = ConsoleWorkspaceACPHandoffState()
    status = str(state.status or "unavailable").strip().lower() or "unavailable"
    return (
        f"ACP task/run: {status}",
        state.detail.strip() or "ACP task/run package handoff is not wired.",
        state.audit_detail.strip() or "Audit: no ACP package was sent.",
    )


def _workspace_sync_label(active_workspace: WorkspaceRecord) -> str:
    sync_status = active_workspace.sync_status
    if sync_status == WorkspaceSyncStatus.NOT_CONFIGURED:
        return "Sync: not configured"
    if sync_status == WorkspaceSyncStatus.SYNCING:
        return "Sync: syncing"
    if sync_status == WorkspaceSyncStatus.BLOCKED:
        return "Sync: blocked"
    if sync_status == WorkspaceSyncStatus.CONFLICT:
        return "Sync: conflict review required"

    readiness = build_sync_readiness_report(
        domain="workspaces",
        server_profile_id=None,
        workspace_id=active_workspace.workspace_id,
        registry=DEFAULT_SYNC_ELIGIBILITY_REGISTRY,
    )
    source_authority = (
        "server"
        if active_workspace.authority
        in {
            WorkspaceAuthority.SERVER_BACKED,
            WorkspaceAuthority.SYNCING_FROM_SERVER,
            WorkspaceAuthority.REMOTE_ONLY,
        }
        else "local"
    )
    return build_sync_promotion_state(
        domain="workspaces",
        surface_label="Workspaces",
        readiness=readiness,
        source_authority=source_authority,
        workspace_id=active_workspace.workspace_id,
    ).sync_label


def _plural(label: str, count: int) -> str:
    return label if count == 1 else f"{label}s"


def normalized_console_workspace_id(
    workspace_id: str | None, *, global_workspace_id: str
) -> str:
    """Fold the "no explicit workspace" sentinels onto one identity.

    A Console session's default ``workspace_id`` (unset, or the explicit
    ``CONSOLE_GLOBAL_WORKSPACE_ID`` sentinel) and the registry's built-in
    Default workspace row (``DEFAULT_WORKSPACE_ID`` -- the resting state
    ``ensure_default_workspace`` establishes at boot and switch seams, and
    the id the read-only context resolution floors a missing active
    workspace to, TASK-21118) are THE SAME state on two layers (task-15120
    owner ruling, see ``_set_active_workspace_for_console_session``), not
    two different workspaces that happen to share a session. Any comparison between a
    session's ``workspace_id`` and a registry workspace id must normalize
    through this before comparing, or an aligned "global"/Default session
    reads as diverged purely because of which layer's spelling it carries.
    """
    normalized = str(workspace_id or "").strip()
    if not normalized or normalized == global_workspace_id:
        return DEFAULT_WORKSPACE_ID
    return normalized
