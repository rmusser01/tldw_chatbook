"""Qualify native Runs navigation against the live Server profile."""

from collections.abc import Mapping
import sqlite3

from ...app_services import read_server_context_provider

from ...Research_Workspace.contracts import QualifiedWorkspaceRef, WorkspaceDataSource
from ...Research_Workspace.deep_research_bridge import DeepResearchBridge
from ...runtime_policy.server_context import ServerContextError
from ...runtime_policy.server_event_scope import event_principal_id_from_active_context
from ...tldw_api.exceptions import APIConnectionError, APIResponseError


def research_run_retryable(exc: Exception) -> bool:
    """Whether the same run handoff could succeed on a later visit."""
    if isinstance(exc, sqlite3.OperationalError):
        code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
        return code in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
    if isinstance(exc, APIResponseError):
        return exc.status_code in {408, 425, 429, 500, 502, 503, 504}
    return isinstance(exc, (APIConnectionError, ConnectionError, TimeoutError))


def active_server_identity(app) -> tuple[str, str] | None:
    provider = read_server_context_provider(app)
    if provider is None:
        return None
    try:
        context = provider.get_active_context()
        principal = event_principal_id_from_active_context(context)
        if principal:
            return context.active_server_id, principal
    except (ServerContextError, TypeError, ValueError):
        pass
    return None


def active_server_workspace(app, workspace_id: str) -> QualifiedWorkspaceRef | None:
    if identity := active_server_identity(app):
        try:
            return QualifiedWorkspaceRef("server", workspace_id, *identity)
        except (TypeError, ValueError):
            pass
    return None


def research_run_target_current(app, ref: QualifiedWorkspaceRef) -> bool:
    return (
        ref.data_source is WorkspaceDataSource.LOCAL
        or active_server_workspace(app, ref.workspace_id) == ref
    )


def workspace_target_from_run(app, run):
    origin = None
    if isinstance(run, Mapping) and run.get("source") == "server":
        launch = run.get("workspace_launch")
        if isinstance(launch, Mapping) and isinstance(launch.get("workspace_id"), str):
            origin = active_server_workspace(app, launch["workspace_id"])
    return DeepResearchBridge.target_from_run(run, server_origin=origin)
