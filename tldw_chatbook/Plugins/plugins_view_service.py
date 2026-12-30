"""App-free, Textual-free Plugins destination view service (ADR-250 / ADR-385 Rule 5 Step 1).

Owns pure Plugins browse/detail/status/action derivation and host-side snapshot +
command execution for the Plugins (`F8`) workbench without importing Textual,
``UI.*``, ``Widgets.*``, ``rich``, or ``app.py``.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import unicodedata
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

#: Fixed page size matching Textual ``PluginsScreen``.
PAGE_SIZE = 25

#: Valid Plugins destination browse views.
VALID_PLUGINS_VIEWS: tuple[str, ...] = ("installed", "browse", "marketplaces")
VALID_PLUGINS_VIEWS_SET: frozenset[str] = frozenset(VALID_PLUGINS_VIEWS)

#: Default detail placeholder when no row is selected.
DEFAULT_PLUGINS_DETAIL_TEXT = "Select a plugin or source to inspect its details."

#: Default error status when plugin authority or metadata cannot be read.
PLUGINS_METADATA_UNAVAILABLE_STATUS = (
    "Plugin metadata unavailable. Unlock plugin authority or resolve recovery, then reopen this view."
)
PLUGINS_METADATA_UNAVAILABLE_DETAIL = (
    "No current details. Cached display state cannot authorize an operation."
)

_TERMINAL = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\|$)|\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-_]"
)


def accept_response(request_generation: int, current_generation: int) -> bool:
    """Return ``True`` only when an async response matches the active request generation."""
    return request_generation == current_generation


@dataclass
class PluginBrowseState:
    """In-session browsing state; identities never derive from row positions."""

    view: str = "installed"
    query: str = ""
    page: int = 0
    selected_source_id: str | None = None
    selected_installation_id: str | None = None
    selected_entry_id: str | None = None
    request_generation: int = 0
    workspace_id: str | None = None
    focus_id: str = "plugins-list"
    details_open: bool = False
    entry_action: str | None = None
    location: str = ""
    ref: str = "HEAD"
    import_app: str = "cursor"
    catalog_path: str = "auto"
    preview: object | None = None
    preview_workspace_id: str | None = None


def display_text(value: object, *, limit: int = 2000) -> str:
    """Return literal, bounded untrusted text with terminal escape/control chars removed."""
    text = _TERMINAL.sub("", str(value))
    text = "".join(
        char
        for char in text
        if char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cf", "Cs"}
    )
    return text if len(text) <= limit else text[: limit - 12] + " [truncated]"


def installed_details(row: Any) -> str:
    """Format literal untrusted details for an installed plugin row."""
    activation = "Enabled" if row.effective_active else "Disabled"
    selected = set(row.selected_components)
    ready = set(row.ready_components)
    lines = [
        display_text(row.alias, limit=256),
        "Installation on this device: Installed",
        f"Activation: {activation} · {row.override} (global default: {'enabled' if row.activation_default else 'disabled'})",
        f"Trust: {'reviewed' if row.trusted else 'needs review'}",
        f"{len(ready)} of {len(selected)} selected components eligible by recorded metadata",
        f"Installation ID: {row.installation_id}",
        f"Revision: {row.revision_digest}",
        f"Format: {row.dialect or 'unknown'}",
        f"Source ID: {row.source_id or 'direct selected package'}",
        "Origin: " + display_text(row.origin),
        f"Ref: {display_text(row.ref or 'local selected bytes')}\nCommit: {row.commit or 'not recorded'}",
        "\nComponents (recorded metadata; package bytes not reverified):",
    ]
    for item in row.components:
        state = (
            "eligible (recorded)"
            if item.component_id in ready
            else (
                "excluded"
                if item.component_id not in selected
                else (
                    "disabled"
                    if not row.effective_active
                    else (
                        "needs trust"
                        if not row.trusted
                        else "needs configuration / blocked"
                    )
                )
            )
        )
        evidence = (
            ", ".join(f"{entry.level} {entry.observed_at}" for entry in item.evidence)
            or "not authenticated; execution verifies retained bytes"
        )
        lines.extend(
            (
                f"{display_text(item.component_id, limit=256)} · {item.support} · {state}",
                "  Evidence: " + display_text(evidence),
            )
        )
        if item.dependencies:
            lines.append("  Requires: " + display_text(", ".join(item.dependencies)))
        if item.blockers:
            lines.append(
                "  Inspection constraints: " + display_text(", ".join(item.blockers))
            )
    return "\n".join(lines)


def source_details(row: Any) -> str:
    """Format literal untrusted details for a marketplace source row."""
    locator = row.locator
    return "\n".join(
        (
            "Marketplace source · untrusted display metadata",
            f"Source ID: {row.source_id}",
            "Origin: " + display_text(locator.url if locator else "unavailable"),
            "Ref: " + display_text(locator.ref if locator else "unknown"),
            "Catalog: "
            + display_text(row.catalog_path or "select on refresh if ambiguous"),
            "Last success: " + display_text(row.fetched_at or "never"),
            "Cache: "
            + (
                "last-good (stale)"
                if row.cached and row.refresh_error
                else "available" if row.cached else "not loaded"
            ),
            "Status: " + display_text(row.refresh_error or "ready"),
            "Refresh is explicit. Discovery does not install or activate plugins.",
        )
    )


def entry_details(row: Any) -> str:
    """Format literal untrusted details for a marketplace discovery entry row."""
    return "\n".join(
        (
            display_text(row.name, limit=256),
            "Discovery entry · compatibility unknown until inspection",
            f"Source ID: {row.source_id}\nEntry ID: {row.identity}",
            f"Catalog support: {row.support}",
            "Package: "
            + display_text(row.local_path or row.package_locator or "unavailable"),
            f"Entry digest: {row.digest}",
            "Diagnostics: "
            + display_text(", ".join(item.code for item in row.diagnostics) or "none"),
            "Preview acquires selected source bytes. It does not install, trust or enable them.",
        )
    )


def row_identity(row: Any) -> str:
    """Extract the canonical opaque identity of an installed, entry, or source row."""
    ident = (
        getattr(row, "installation_id", None)
        or getattr(row, "identity", None)
        or getattr(row, "source_id", None)
    )
    return str(ident or "")


def row_display_name(row: Any) -> str:
    """Extract the sanitized primary display name for any Plugins list row."""
    locator = getattr(row, "locator", None)
    raw = (
        getattr(row, "alias", None)
        or getattr(row, "name", None)
        or (locator.url if locator is not None else "Unavailable source")
    )
    return display_text(raw, limit=256)


def format_scope_line(workspace_display_name: str | None) -> str:
    """Build the canonical Plugins activation/installation scope banner."""
    label = (
        display_text(workspace_display_name, limit=256)
        if workspace_display_name
        else "Global default"
    )
    return f"Activation in: {label} | Installation: this device"


def format_details_for_row(view: str, row: Any | None) -> str:
    """Format the detail pane text for the selected row in ``view``."""
    if row is None:
        return DEFAULT_PLUGINS_DETAIL_TEXT
    if view == "installed":
        return installed_details(row)
    if view == "browse":
        return entry_details(row)
    return source_details(row)


def format_readme_section(text: str | None) -> str:
    """Format literal untrusted README text from a retained installed revision."""
    return "\nREADME · untrusted literal text\n" + display_text(
        text or "No README.md in this revision.", limit=65536
    )


def derive_status_message(
    rows: Sequence[Any],
    *,
    view: str,
    query: str,
    sources: Sequence[Any],
) -> tuple[str, bool]:
    """Return ``(status_line, stale_cache)`` matching Textual ``PluginsScreen`` rules."""
    stale = any(
        bool(getattr(item, "cached", False))
        and bool(getattr(item, "refresh_error", None))
        for item in sources
    )
    if rows:
        if view != "installed" and stale:
            return (
                "Showing stale cached results. Select a marketplace and Refresh.",
                True,
            )
        return (
            f"{len(rows)} results · Select with arrows and Enter",
            stale if view != "installed" else False,
        )
    if query:
        return ("No matches. Change or clear the search.", False)
    if view == "installed":
        return (
            "No plugins installed. Choose Repository, Import, or Add source above.",
            False,
        )
    if not sources:
        return (
            "No marketplace sources. Add a source or import a selected Cursor/Codex root.",
            False,
        )
    return (
        "No cached entries. Select Marketplaces to inspect status and refresh a source.",
        stale,
    )


def _row_badge(view: str, row: Any) -> str:
    if view == "installed":
        activation = "enabled" if getattr(row, "effective_active", False) else "disabled"
        trust = "reviewed" if getattr(row, "trusted", False) else "needs review"
        return f"{activation} · {trust}"
    if view == "browse":
        return display_text(getattr(row, "support", "unknown") or "unknown", limit=64)
    cached = bool(getattr(row, "cached", False))
    err = getattr(row, "refresh_error", None)
    if cached and err:
        return "stale cache"
    return "cached" if cached else "not loaded"


@dataclass(frozen=True, slots=True)
class PluginsListRow:
    """Projected immutable list row for the Plugins workbench."""

    item_id: str
    label: str
    source_id: str
    badge: str
    support: str
    effective_active: bool
    trusted: bool
    cached: bool
    stale: bool


@dataclass(frozen=True, slots=True)
class PluginsActionItem:
    """Projected action item for the active Plugins view."""

    action: str
    label: str
    enabled: bool
    visible: bool


@dataclass(frozen=True, slots=True)
class PluginsViewSnapshot:
    """Immutable host-owned snapshot of the Plugins (`F8`) workbench."""

    revision: int
    view: str
    query: str
    page: int
    has_previous: bool
    has_next: bool
    workspace_id: str | None
    workspace_label: str
    scope_line: str
    status_line: str
    authority_status: str
    stale_cache: bool
    rows: tuple[PluginsListRow, ...]
    selected_item_id: str | None
    detail_text: str
    readme_text: str
    actions: tuple[PluginsActionItem, ...]


@dataclass(frozen=True, slots=True)
class PluginsCommandResult:
    """Outcome of a single ``PluginsViewService`` command."""

    action: str
    accepted: bool
    status: str
    message: str
    severity: str
    snapshot: PluginsViewSnapshot
    reason: str | None = None


def _derive_view_actions(view: str, selected_row: Any | None) -> tuple[PluginsActionItem, ...]:
    """Derive honest protocol-backed actions for the current view and selection."""
    has_row = selected_row is not None
    return (
        PluginsActionItem(
            action="read_readme",
            label="Read README" if (view == "installed" and has_row) else "README — select installed",
            enabled=view == "installed" and has_row,
            visible=view == "installed",
        ),
        PluginsActionItem(
            action="refresh_source",
            label="Refresh source" if (view == "marketplaces" and has_row) else "Refresh — select source",
            enabled=view == "marketplaces" and has_row,
            visible=view == "marketplaces",
        ),
        PluginsActionItem(
            action="refresh",
            label="Refresh view",
            enabled=True,
            visible=True,
        ),
    )


async def _maybe_await(result: Any) -> Any:
    if inspect.isawaitable(result):
        return await result
    return result


class PluginsViewService:
    """App-free, Textual-free service projecting and driving the Plugins (`F8`) destination.

    Backed strictly by narrow async/sync callbacks (never imports Textual or ``app.py``).
    Preserves the Plugins security invariant that async README/source operations refuse
    to publish stale data if the active workspace changes mid-flight.
    """

    def __init__(
        self,
        *,
        read_active_workspace: Callable[[], Awaitable[tuple[str | None, str]] | tuple[str | None, str]],
        read_installed: Callable[[str | None, str, int, int], Awaitable[Sequence[Any]] | Sequence[Any]],
        load_cached: Callable[[], Awaitable[Any] | Any] | None = None,
        search_entries: Callable[[str, int, int], Awaitable[Sequence[Any]] | Sequence[Any]] | None = None,
        list_sources: Callable[[], Awaitable[Sequence[Any]] | Sequence[Any]] | None = None,
        refresh_source: Callable[[str], Awaitable[Any] | Any] | None = None,
        read_readme: Callable[[str, str, str | None], Awaitable[str | None] | str | None] | None = None,
        read_authority_status: Callable[[], Awaitable[str] | str] | None = None,
        page_size: int = PAGE_SIZE,
    ) -> None:
        self._read_active_workspace = read_active_workspace
        self._read_installed = read_installed
        self._load_cached = load_cached
        self._search_entries = search_entries
        self._list_sources = list_sources
        self._refresh_source = refresh_source
        self._read_readme = read_readme
        self._read_authority_status = read_authority_status
        self._page_size = max(1, int(page_size))

        self._lock = asyncio.Lock()
        self._browse = PluginBrowseState()
        self._raw_rows: tuple[Any, ...] = ()
        self._readme_for_key: tuple[str | None, str, str] | None = None
        self._readme_text: str = ""
        self._revision: int = 0
        self._last_fingerprint: str | None = None
        self._cached_snapshot: PluginsViewSnapshot | None = None

    @classmethod
    def from_source_service(
        cls,
        source_service: Any,
        *,
        read_active_workspace: Callable[[], Awaitable[tuple[str | None, str]] | tuple[str | None, str]]
        | None = None,
    ) -> PluginsViewService:
        """Build a ``PluginsViewService`` wired to an existing app-owned ``SourceService``."""

        async def _default_workspace() -> tuple[str | None, str]:
            return (None, "Global default")

        async def _read_installed(
            workspace_id: str | None, query: str, offset: int, limit: int
        ) -> Sequence[Any]:
            return await source_service.plugins.management_snapshot(
                workspace_id, query=query, offset=offset, limit=limit
            )

        async def _read_readme(
            installation_id: str, revision_digest: str, workspace_id: str | None
        ) -> str | None:
            return await source_service.plugins.management_readme(
                installation_id, revision_digest, workspace_id=workspace_id
            )

        async def _read_authority() -> str:
            status = await source_service.plugins.authority_status()
            return str(status or "unknown")

        def _search_entries(query: str, offset: int, limit: int) -> Sequence[Any]:
            return source_service.search(query, offset=offset, limit=limit)

        return cls(
            read_active_workspace=read_active_workspace or _default_workspace,
            read_installed=_read_installed,
            load_cached=source_service.load_cached,
            search_entries=_search_entries,
            list_sources=source_service.list_sources,
            refresh_source=source_service.refresh,
            read_readme=_read_readme,
            read_authority_status=_read_authority,
        )

    @property
    def revision(self) -> int:
        return self._revision

    def _selected_id_for_view(self, view: str) -> str | None:
        if view == "installed":
            return self._browse.selected_installation_id
        if view == "browse":
            return self._browse.selected_entry_id
        return self._browse.selected_source_id

    def _set_selected_id_for_view(self, view: str, item_id: str | None, row: Any | None = None) -> None:
        if view == "installed":
            self._browse.selected_installation_id = item_id
        elif view == "browse":
            self._browse.selected_entry_id = item_id
            if row is not None and getattr(row, "source_id", None):
                self._browse.selected_source_id = str(row.source_id)
        else:
            self._browse.selected_source_id = item_id

    def _clear_readme(self) -> None:
        self._readme_for_key = None
        self._readme_text = ""

    async def _resolve_workspace(self) -> tuple[str | None, str]:
        raw = await _maybe_await(self._read_active_workspace())
        if not raw or not isinstance(raw, tuple) or len(raw) != 2:
            return (None, "Global default")
        ws_id, ws_label = raw
        norm_id = str(ws_id) if ws_id is not None and str(ws_id) else None
        norm_label = (
            display_text(ws_label, limit=256)
            if ws_label is not None and str(ws_label).strip()
            else "Global default"
        )
        return (norm_id, norm_label)

    async def _read_authority(self) -> str:
        if self._read_authority_status is None:
            return "unknown"
        try:
            raw = await _maybe_await(self._read_authority_status())
        except (OSError, ValueError, PermissionError, RuntimeError):
            return "unavailable"
        text = display_text(raw or "unknown", limit=64).strip()
        return text or "unknown"

    def _project_list_row(self, view: str, row: Any) -> PluginsListRow:
        cached = bool(getattr(row, "cached", False))
        refresh_error = getattr(row, "refresh_error", None)
        return PluginsListRow(
            item_id=row_identity(row),
            label=row_display_name(row),
            source_id=str(getattr(row, "source_id", None) or ""),
            badge=_row_badge(view, row),
            support=display_text(getattr(row, "support", None) or "", limit=64),
            effective_active=bool(getattr(row, "effective_active", False)),
            trusted=bool(getattr(row, "trusted", False)),
            cached=cached,
            stale=bool(cached and refresh_error),
        )

    def _fingerprint_snapshot(
        self,
        *,
        view: str,
        query: str,
        page: int,
        has_previous: bool,
        has_next: bool,
        workspace_id: str | None,
        workspace_label: str,
        scope_line: str,
        status_line: str,
        authority_status: str,
        stale_cache: bool,
        rows: tuple[PluginsListRow, ...],
        selected_item_id: str | None,
        detail_text: str,
        readme_text: str,
        actions: tuple[PluginsActionItem, ...],
    ) -> str:
        material = {
            "view": view,
            "query": query,
            "page": page,
            "has_previous": has_previous,
            "has_next": has_next,
            "workspace_id": workspace_id,
            "workspace_label": workspace_label,
            "scope_line": scope_line,
            "status_line": status_line,
            "authority_status": authority_status,
            "stale_cache": stale_cache,
            "rows": [
                (
                    r.item_id,
                    r.label,
                    r.source_id,
                    r.badge,
                    r.support,
                    r.effective_active,
                    r.trusted,
                    r.cached,
                    r.stale,
                )
                for r in rows
            ],
            "selected_item_id": selected_item_id,
            "detail_text": detail_text,
            "readme_text": readme_text,
            "actions": [(a.action, a.label, a.enabled, a.visible) for a in actions],
        }
        return hashlib.sha256(
            json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    async def _build_snapshot_locked(self) -> PluginsViewSnapshot:
        ws_id, ws_label = await self._resolve_workspace()
        if ws_id != self._browse.workspace_id:
            self._browse.workspace_id = ws_id
            self._browse.request_generation += 1
            self._clear_readme()

        scope_line = format_scope_line(ws_label if ws_id is not None else None)
        authority_status = await self._read_authority()
        view = self._browse.view
        query = self._browse.query
        page = self._browse.page
        offset = page * self._page_size
        fetch_limit = self._page_size + 1

        try:
            sources: Sequence[Any] = ()
            if view == "installed":
                fetched = tuple(
                    await _maybe_await(
                        self._read_installed(ws_id, query, offset, fetch_limit)
                    )
                )
            else:
                if self._load_cached is not None:
                    await _maybe_await(self._load_cached())
                sources = (
                    tuple(await _maybe_await(self._list_sources()))
                    if self._list_sources is not None
                    else ()
                )
                if view == "browse":
                    fetched = (
                        tuple(
                            await _maybe_await(
                                self._search_entries(query, offset, fetch_limit)
                            )
                        )
                        if self._search_entries is not None
                        else ()
                    )
                else:
                    needle = query.casefold()
                    matched = [
                        row
                        for row in sources
                        if needle in str(getattr(row, "locator", "")).casefold()
                        or needle in str(getattr(row, "source_id", "")).casefold()
                    ]
                    fetched = tuple(matched[offset : offset + fetch_limit])

            has_next = len(fetched) > self._page_size
            visible_raw = fetched[: self._page_size]
            self._raw_rows = visible_raw
            projected_rows = tuple(
                self._project_list_row(view, row) for row in visible_raw
            )
            selected_id = self._selected_id_for_view(view)
            selected_raw = next(
                (row for row in visible_raw if row_identity(row) == selected_id),
                None,
            )
            effective_selected_id = (
                row_identity(selected_raw) if selected_raw is not None else None
            )
            detail_text = format_details_for_row(view, selected_raw)
            status_line, stale_cache = derive_status_message(
                visible_raw, view=view, query=query, sources=sources
            )
            actions = _derive_view_actions(view, selected_raw)

            # Retain README only if it matches the exact workspace + installation + revision.
            readme_text = ""
            if (
                view == "installed"
                and selected_raw is not None
                and self._readme_for_key
                == (
                    ws_id,
                    str(getattr(selected_raw, "installation_id", "")),
                    str(getattr(selected_raw, "revision_digest", "")),
                )
            ):
                readme_text = self._readme_text
            elif self._readme_for_key is not None:
                self._clear_readme()

        except (OSError, ValueError, PermissionError):
            self._raw_rows = ()
            self._clear_readme()
            has_next = False
            projected_rows = ()
            effective_selected_id = None
            status_line = PLUGINS_METADATA_UNAVAILABLE_STATUS
            detail_text = PLUGINS_METADATA_UNAVAILABLE_DETAIL
            readme_text = ""
            stale_cache = False
            actions = _derive_view_actions(view, None)

        has_previous = page > 0
        fp = self._fingerprint_snapshot(
            view=view,
            query=query,
            page=page,
            has_previous=has_previous,
            has_next=has_next,
            workspace_id=ws_id,
            workspace_label=ws_label,
            scope_line=scope_line,
            status_line=status_line,
            authority_status=authority_status,
            stale_cache=stale_cache,
            rows=projected_rows,
            selected_item_id=effective_selected_id,
            detail_text=detail_text,
            readme_text=readme_text,
            actions=actions,
        )
        if fp != self._last_fingerprint or self._revision == 0:
            self._revision += 1
            self._last_fingerprint = fp

        snap = PluginsViewSnapshot(
            revision=self._revision,
            view=view,
            query=query,
            page=page,
            has_previous=has_previous,
            has_next=has_next,
            workspace_id=ws_id,
            workspace_label=ws_label,
            scope_line=scope_line,
            status_line=status_line,
            authority_status=authority_status,
            stale_cache=stale_cache,
            rows=projected_rows,
            selected_item_id=effective_selected_id,
            detail_text=detail_text,
            readme_text=readme_text,
            actions=actions,
        )
        self._cached_snapshot = snap
        return snap

    async def snapshot(self, *, refresh: bool = False) -> PluginsViewSnapshot:
        """Return the current Plugins snapshot (rebuilding live when ``refresh`` or uninitialized)."""
        async with self._lock:
            if not refresh and self._cached_snapshot is not None:
                return self._cached_snapshot
            return await self._build_snapshot_locked()

    async def refresh(self) -> PluginsCommandResult:
        """Force a live snapshot refresh from underlying plugin/source services."""
        async with self._lock:
            snap = await self._build_snapshot_locked()
            return PluginsCommandResult(
                action="refresh",
                accepted=True,
                status="ok",
                message="Plugins view refreshed.",
                severity="information",
                snapshot=snap,
            )

    async def set_view(self, view: str) -> PluginsCommandResult:
        """Switch between ``installed``, ``browse``, and ``marketplaces`` views."""
        async with self._lock:
            if view not in VALID_PLUGINS_VIEWS_SET:
                snap = self._cached_snapshot or await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="set_view",
                    accepted=False,
                    status="declined",
                    message=f"Unknown Plugins view '{display_text(view, limit=64)}'.",
                    severity="warning",
                    snapshot=snap,
                    reason="invalid_plugins_view",
                )
            self._browse.view = view
            self._browse.page = 0
            self._browse.details_open = False
            self._browse.request_generation += 1
            self._clear_readme()
            snap = await self._build_snapshot_locked()
            return PluginsCommandResult(
                action="set_view",
                accepted=True,
                status="ok",
                message=f"Switched Plugins view to {view}.",
                severity="information",
                snapshot=snap,
            )

    async def set_query(self, query: str) -> PluginsCommandResult:
        """Update the search query and reset pagination to page 0."""
        async with self._lock:
            self._browse.query = query
            self._browse.page = 0
            self._browse.request_generation += 1
            self._clear_readme()
            snap = await self._build_snapshot_locked()
            return PluginsCommandResult(
                action="set_query",
                accepted=True,
                status="ok",
                message="Search filter updated." if query else "Search filter cleared.",
                severity="information",
                snapshot=snap,
            )

    async def set_page(self, page: int) -> PluginsCommandResult:
        """Switch to a 0-based page index."""
        async with self._lock:
            if page < 0:
                snap = self._cached_snapshot or await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="set_page",
                    accepted=False,
                    status="declined",
                    message="Page index must be non-negative.",
                    severity="warning",
                    snapshot=snap,
                    reason="invalid_plugins_page",
                )
            self._browse.page = page
            self._browse.request_generation += 1
            self._clear_readme()
            snap = await self._build_snapshot_locked()
            return PluginsCommandResult(
                action="set_page",
                accepted=True,
                status="ok",
                message=f"Showing page {page + 1}.",
                severity="information",
                snapshot=snap,
            )

    async def select_item(self, item_id: str | None) -> PluginsCommandResult:
        """Select a visible row by opaque identity (never by positional index)."""
        async with self._lock:
            if self._cached_snapshot is None:
                await self._build_snapshot_locked()
            view = self._browse.view
            if not item_id:
                self._set_selected_id_for_view(view, None)
                self._browse.details_open = False
                self._browse.request_generation += 1
                self._clear_readme()
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="select_item",
                    accepted=True,
                    status="ok",
                    message="Selection cleared.",
                    severity="information",
                    snapshot=snap,
                )
            row = next(
                (r for r in self._raw_rows if row_identity(r) == item_id),
                None,
            )
            if row is None:
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="select_item",
                    accepted=False,
                    status="declined",
                    message="Selected plugin or source is no longer on the current page.",
                    severity="warning",
                    snapshot=snap,
                    reason="item_not_found",
                )
            self._set_selected_id_for_view(view, item_id, row=row)
            self._browse.details_open = True
            self._browse.request_generation += 1
            self._clear_readme()
            snap = await self._build_snapshot_locked()
            return PluginsCommandResult(
                action="select_item",
                accepted=True,
                status="ok",
                message=f"Selected {row_display_name(row)}.",
                severity="information",
                snapshot=snap,
            )

    async def refresh_selected_source(
        self, source_id: str | None = None
    ) -> PluginsCommandResult:
        """Explicitly refresh a marketplace source and re-read the marketplaces view.

        Releases ``self._lock`` across network git I/O so concurrent snapshot reads
        are never blocked, and refuses to mutate state if the active workspace or
        browse generation changed while the refresh was in flight.
        """
        async with self._lock:
            if self._cached_snapshot is None:
                await self._build_snapshot_locked()
            if self._refresh_source is None:
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="refresh_source",
                    accepted=False,
                    status="declined",
                    message="Marketplace source refresh is unavailable.",
                    severity="warning",
                    snapshot=snap,
                    reason="refresh_unavailable",
                )
            target_id = source_id or self._browse.selected_source_id
            if not target_id:
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="refresh_source",
                    accepted=False,
                    status="declined",
                    message="Select a marketplace source before refreshing.",
                    severity="warning",
                    snapshot=snap,
                    reason="no_source_selected",
                )
            captured_ws_id, _ = await self._resolve_workspace()
            if captured_ws_id != self._browse.workspace_id:
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="refresh_source",
                    accepted=False,
                    status="declined",
                    message="Workspace changed. Reload and select again.",
                    severity="warning",
                    snapshot=snap,
                    reason="workspace_changed",
                )
            captured_gen = self._browse.request_generation
            refresh_cb = self._refresh_source

        # Perform potentially slow remote git fetch outside self._lock.
        refresh_result: Any = None
        refresh_exc: Exception | None = None
        try:
            refresh_result = await _maybe_await(refresh_cb(target_id))
        except (OSError, ValueError, PermissionError, RuntimeError) as exc:
            refresh_exc = exc

        async with self._lock:
            after_ws_id, _ = await self._resolve_workspace()
            if after_ws_id != captured_ws_id or not accept_response(
                captured_gen, self._browse.request_generation
            ):
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="refresh_source",
                    accepted=False,
                    status="declined",
                    message=(
                        "Workspace or selection changed during refresh. Reload and select again."
                    ),
                    severity="warning",
                    snapshot=snap,
                    reason=(
                        "workspace_changed"
                        if after_ws_id != captured_ws_id
                        else "selection_changed"
                    ),
                )
            if refresh_exc is not None:
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="refresh_source",
                    accepted=False,
                    status="error",
                    message=(
                        "Operation unavailable or source changed. Check the selected location, "
                        "unlock authority if needed, and retry."
                    ),
                    severity="error",
                    snapshot=snap,
                    reason="source_refresh_failed",
                )
            refresh_err = getattr(refresh_result, "refresh_error", None)
            if refresh_err:
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="refresh_source",
                    accepted=False,
                    status="error",
                    message=(
                        "Marketplace source refresh failed: "
                        + display_text(refresh_err, limit=256)
                    ),
                    severity="error",
                    snapshot=snap,
                    reason="source_refresh_failed",
                )
            if self._browse.view != "marketplaces":
                self._browse.view = "marketplaces"
                self._browse.page = 0
            self._browse.selected_source_id = target_id
            self._clear_readme()
            snap = await self._build_snapshot_locked()
            if snap.workspace_id != captured_ws_id:
                return PluginsCommandResult(
                    action="refresh_source",
                    accepted=False,
                    status="declined",
                    message="Workspace changed during refresh. Reload and select again.",
                    severity="warning",
                    snapshot=snap,
                    reason="workspace_changed",
                )
            return PluginsCommandResult(
                action="refresh_source",
                accepted=True,
                status="ok",
                message=f"Refreshed marketplace source {display_text(target_id, limit=128)}.",
                severity="information",
                snapshot=snap,
            )

    async def read_selected_readme(
        self, installation_id: str | None = None
    ) -> PluginsCommandResult:
        """Load literal untrusted README text for the selected installed revision.

        Releases ``self._lock`` across README I/O and refuses to publish stale README
        output if the active workspace or browse generation changes before or during
        the read (matching Textual ``PluginsScreen``).
        """
        async with self._lock:
            if self._cached_snapshot is None:
                await self._build_snapshot_locked()
            if self._read_readme is None:
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="read_readme",
                    accepted=False,
                    status="declined",
                    message="README reader is unavailable.",
                    severity="warning",
                    snapshot=snap,
                    reason="readme_unavailable",
                )
            if self._browse.view != "installed":
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="read_readme",
                    accepted=False,
                    status="declined",
                    message="Switch to Installed view and select a plugin to read its README.",
                    severity="warning",
                    snapshot=snap,
                    reason="not_installed_view",
                )
            captured_ws_id, _ = await self._resolve_workspace()
            if captured_ws_id != self._browse.workspace_id:
                self._clear_readme()
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="read_readme",
                    accepted=False,
                    status="declined",
                    message="Workspace changed. Reload and select again.",
                    severity="warning",
                    snapshot=snap,
                    reason="workspace_changed",
                )
            target_id = installation_id or self._browse.selected_installation_id
            row = next(
                (r for r in self._raw_rows if row_identity(r) == target_id),
                None,
            )
            if row is None or not target_id:
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="read_readme",
                    accepted=False,
                    status="declined",
                    message="Select an installed plugin before reading its README.",
                    severity="warning",
                    snapshot=snap,
                    reason="no_installation_selected",
                )
            captured_gen = self._browse.request_generation
            revision_digest = str(getattr(row, "revision_digest", ""))
            read_cb = self._read_readme

        # Perform README file read outside self._lock.
        raw_readme: str | None = None
        read_exc: Exception | None = None
        try:
            raw_readme = await _maybe_await(
                read_cb(target_id, revision_digest, captured_ws_id)
            )
        except (OSError, ValueError, PermissionError, RuntimeError) as exc:
            read_exc = exc

        async with self._lock:
            after_ws_id, _ = await self._resolve_workspace()
            if after_ws_id != captured_ws_id or not accept_response(
                captured_gen, self._browse.request_generation
            ):
                self._clear_readme()
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="read_readme",
                    accepted=False,
                    status="declined",
                    message=(
                        "Result belongs to an earlier workspace or selection. Select again to continue."
                    ),
                    severity="warning",
                    snapshot=snap,
                    reason=(
                        "workspace_changed"
                        if after_ws_id != captured_ws_id
                        else "selection_changed"
                    ),
                )
            if read_exc is not None:
                self._clear_readme()
                snap = await self._build_snapshot_locked()
                return PluginsCommandResult(
                    action="read_readme",
                    accepted=False,
                    status="error",
                    message=(
                        "Operation unavailable or source changed. Unlock authority if needed "
                        "and retry."
                    ),
                    severity="error",
                    snapshot=snap,
                    reason="readme_read_failed",
                )
            self._browse.selected_installation_id = target_id
            self._readme_for_key = (captured_ws_id, target_id, revision_digest)
            self._readme_text = format_readme_section(raw_readme)
            snap = await self._build_snapshot_locked()
            if snap.workspace_id != captured_ws_id:
                self._clear_readme()
                return PluginsCommandResult(
                    action="read_readme",
                    accepted=False,
                    status="declined",
                    message="Result belongs to an earlier workspace. Select again to continue.",
                    severity="warning",
                    snapshot=snap,
                    reason="workspace_changed",
                )
            return PluginsCommandResult(
                action="read_readme",
                accepted=True,
                status="ok",
                message="README loaded from the selected retained revision.",
                severity="information",
                snapshot=snap,
            )


__all__ = [
    "DEFAULT_PLUGINS_DETAIL_TEXT",
    "PAGE_SIZE",
    "PLUGINS_METADATA_UNAVAILABLE_DETAIL",
    "PLUGINS_METADATA_UNAVAILABLE_STATUS",
    "VALID_PLUGINS_VIEWS",
    "VALID_PLUGINS_VIEWS_SET",
    "PluginBrowseState",
    "PluginsActionItem",
    "PluginsCommandResult",
    "PluginsListRow",
    "PluginsViewService",
    "PluginsViewSnapshot",
    "accept_response",
    "derive_status_message",
    "display_text",
    "entry_details",
    "format_details_for_row",
    "format_readme_section",
    "format_scope_line",
    "installed_details",
    "row_display_name",
    "row_identity",
    "source_details",
]
