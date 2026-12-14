"""Unified Kanban board catalog aggregating Local SQLite and Backlog.md boards (ADR-383).

Kept intentionally lightweight for boot-budget compliance (ADR-097 / TASK-21107):
never imports ``Kanban_Interop`` package exports, ``ServerKanbanService``,
``tldw_api.kanban_schemas``, or ``tldw_chatbook.config`` at module import time.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

from .board_models import BoardRef, BoardSnapshot, CardView
from tldw_chatbook.Utils.path_validation import fold_path_part, validate_path
from tldw_chatbook.Utils.sensitive_paths import (
    find_root_binding_conflict,
    is_sensitive_path,
)

from .backlog_md_adapter import (
    _BACKLOG_BOARD_KEY_PREFIX,
    BacklogMdBoardAdapter,
    parse_backlog_config,
)
from .local_board_adapter import LocalKanbanBoardAdapter

logger = logging.getLogger(__name__)

_KANBAN_CONFIG_SECTION = "kanban"
_BACKLOG_PROJECTS_KEY = "backlog_projects"
_LAST_BOARD_KEY = "last_board_key"
_DEFAULT_WORKSPACE_ID = "workspace-default"

_PROTECTED_BACKLOG_TARGETS: tuple[tuple[str, ...], ...] = (
    ("backlog",),
    ("backlog", "tasks"),
    ("backlog", "config.yml"),
)


def _folded_path_parts(path: Path) -> tuple[str, ...]:
    """Return case/Unicode-folded path components for safe comparison."""
    return tuple(fold_path_part(part) for part in path.parts)


def _extract_exclusion_path(item: Any) -> str | None:
    """Extract a path string from a BindingExclusion, dict, Path, or str."""
    if isinstance(item, str):
        return item
    if isinstance(item, Path):
        return str(item)
    if isinstance(item, Mapping):
        raw = item.get("path")
        return raw if isinstance(raw, str) else None
    raw_attr = getattr(item, "path", None)
    return raw_attr if isinstance(raw_attr, str) else None


def _normalize_exclusion_parts(
    raw_path: str, resolved_root: Path
) -> tuple[str, ...] | None:
    """Normalize an exclusion path into folded parts relative to ``resolved_root``.

    Returns:
        ``()`` when the exclusion covers the entire root, a non-empty tuple of
        folded relative path segments when it targets a path under the root, or
        ``None`` when empty, invalid, or outside ``resolved_root``.
    """
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        return None
    if cleaned in {".", "./"}:
        return ()

    if Path(cleaned).is_absolute():
        try:
            resolved_excl = Path(cleaned).expanduser().resolve()
        except (OSError, RuntimeError, ValueError):
            return None
        root_key = _folded_path_parts(resolved_root)
        excl_key = _folded_path_parts(resolved_excl)
        if len(excl_key) <= len(root_key) and root_key[: len(excl_key)] == excl_key:
            return ()
        if len(excl_key) > len(root_key) and excl_key[: len(root_key)] == root_key:
            return excl_key[len(root_key) :]
        return None

    parts: list[str] = []
    for segment in cleaned.split("/"):
        if not segment or segment == ".":
            continue
        if segment == "..":
            if not parts:
                return None
            parts.pop()
            continue
        parts.append(fold_path_part(segment))
    return tuple(parts)


def _exclusions_hide_backlog(
    raw_exclusions: Iterable[Any], resolved_root: Path
) -> bool:
    """Return True if any binding exclusion hides ``backlog``, ``backlog/tasks``, or ``backlog/config.yml``."""
    for item in raw_exclusions:
        raw_path = _extract_exclusion_path(item)
        if not raw_path:
            continue
        excl_parts = _normalize_exclusion_parts(raw_path, resolved_root)
        if excl_parts is None:
            continue
        if len(excl_parts) == 0:
            return True
        for target in _PROTECTED_BACKLOG_TARGETS:
            if len(excl_parts) <= len(target) and target[: len(excl_parts)] == excl_parts:
                return True
    return False


def _extract_backlog_sub_exclusions(
    raw_exclusions: Iterable[Any], resolved_root: Path
) -> tuple[tuple[str, ...], ...]:
    """Extract normalized per-binding exclusions targeting paths under ``backlog/``."""
    sub_exclusions: set[tuple[str, ...]] = set()
    for item in raw_exclusions:
        raw_path = _extract_exclusion_path(item)
        if not raw_path:
            continue
        excl_parts = _normalize_exclusion_parts(raw_path, resolved_root)
        if excl_parts and excl_parts[0] == "backlog":
            sub_exclusions.add(excl_parts)
    return tuple(sorted(sub_exclusions))


def _binding_status_value(binding: Any) -> str:
    """Return normalized lower-case status string for a workspace binding."""
    status = getattr(binding, "status", None)
    if status is None:
        return "ready"
    return str(getattr(status, "value", status)).strip().lower()


def _binding_kind_value(binding: Any) -> str:
    """Return normalized lower-case kind string for a workspace binding."""
    kind = getattr(binding, "binding_kind", None)
    if kind is None:
        return "local-filesystem"
    return str(getattr(kind, "value", kind)).strip().lower()


def _binding_is_read_only(binding: Any) -> bool:
    """Determine whether a workspace folder binding is read-only (fail-safe)."""
    if _binding_status_value(binding) == "inspect-only":
        return True

    metadata = getattr(binding, "metadata", None)
    metadata_map = metadata if isinstance(metadata, Mapping) else None

    read_only_attr = getattr(binding, "read_only", None)
    if read_only_attr is not None:
        is_ro = bool(read_only_attr)
        if metadata_map is not None and "access" in metadata_map:
            if str(metadata_map["access"]).strip().lower() != "rw":
                is_ro = True
        return is_ro

    allow_write_attr = getattr(binding, "allow_write", None)
    if allow_write_attr is not None:
        return not bool(allow_write_attr)

    if metadata_map is not None:
        if "read_only" in metadata_map and metadata_map["read_only"] is not None:
            return bool(metadata_map["read_only"])
        return str(metadata_map.get("access", "ro")).strip().lower() != "rw"

    return True


def _collect_binding_exclusions(binding: Any, registry: Any) -> list[Any]:
    """Gather per-binding exclusions from both binding attributes/metadata and registry."""
    collected: list[Any] = []

    for attr_name in ("exclusions", "excluded_paths"):
        raw = getattr(binding, attr_name, None)
        if raw and not isinstance(raw, (str, bytes)):
            collected.extend(raw)

    metadata = getattr(binding, "metadata", None)
    if isinstance(metadata, Mapping):
        for meta_key in ("exclusions", "excluded_paths"):
            raw = metadata.get(meta_key)
            if raw and not isinstance(raw, (str, bytes)):
                collected.extend(raw)

    list_exclusions = getattr(registry, "list_binding_exclusions", None)
    binding_id = getattr(binding, "binding_id", None)
    if callable(list_exclusions) and binding_id:
        try:
            extra = list_exclusions(binding_id)
            if extra and not isinstance(extra, (str, bytes)):
                collected.extend(extra)
        except Exception:  # noqa: BLE001 - defensive against partial registry doubles
            logger.debug(
                "Could not query list_binding_exclusions for binding %s",
                binding_id,
                exc_info=True,
            )

    return collected


class KanbanBoardCatalog:
    """Unified catalog for Local SQLite and Backlog.md Kanban boards."""

    def __init__(
        self,
        *,
        local_service: Any = None,
        local_db_path: Path | str | None = None,
        local_service_getter: Callable[[], Any] | None = None,
        app_config_getter: Callable[[], Any] | None = None,
        workspace_registry_getter: Callable[[], Any] | None = None,
        lock_dir: Path | str | None = None,
        config_saver: Callable[[str, str, Any], Any] | None = None,
        config_reader: Callable[[str], Any] | None = None,
    ) -> None:
        self._local_adapter = LocalKanbanBoardAdapter(
            service=local_service,
            db_path=local_db_path,
            service_getter=local_service_getter,
        )
        self._app_config_getter = app_config_getter
        self._workspace_registry_getter = workspace_registry_getter
        self._lock_dir: Path | None = (
            Path(lock_dir).expanduser().resolve() if lock_dir is not None else None
        )
        self._config_saver = config_saver
        self._config_reader = config_reader
        self._adapter_lock = threading.RLock()
        self._backlog_adapters: dict[
            tuple[Path, tuple[tuple[str, ...], ...]], BacklogMdBoardAdapter
        ] = {}
        self._workspace_exclusions_by_root: dict[Path, tuple[tuple[str, ...], ...]] = {}

    @property
    def local_adapter(self) -> LocalKanbanBoardAdapter:
        """Return the single local SQLite Kanban board adapter."""
        return self._local_adapter

    # -- config persistence helpers (Home C4 contract) ------------------------

    def _get_app_config(self) -> Any:
        if self._app_config_getter is None:
            return None
        try:
            return self._app_config_getter()
        except Exception:  # noqa: BLE001 - defensive
            logger.debug("app_config_getter failed", exc_info=True)
            return None

    def _read_kanban_setting(self, key: str, default: Any = None) -> Any:
        app_config = self._get_app_config()
        if isinstance(app_config, Mapping):
            kanban_section = app_config.get(_KANBAN_CONFIG_SECTION)
            if isinstance(kanban_section, Mapping) and key in kanban_section:
                return kanban_section[key]

        if self._config_reader is not None:
            try:
                section_or_value = self._config_reader(_KANBAN_CONFIG_SECTION)
            except Exception:  # noqa: BLE001 - defensive
                logger.debug("config_reader('kanban') failed", exc_info=True)
                section_or_value = None
            if isinstance(section_or_value, Mapping):
                return section_or_value.get(key, default)
            if section_or_value is None:
                try:
                    dotted = self._config_reader(f"{_KANBAN_CONFIG_SECTION}.{key}")
                except Exception:  # noqa: BLE001 - defensive
                    dotted = None
                if dotted is not None:
                    return dotted
            return default

        from tldw_chatbook.config import get_cli_setting

        return get_cli_setting(_KANBAN_CONFIG_SECTION, key, default)

    def _persist_kanban_setting(self, key: str, value: Any) -> bool:
        persisted_value = list(value) if isinstance(value, list) else value
        if self._config_saver is not None:
            saved = self._config_saver(_KANBAN_CONFIG_SECTION, key, persisted_value)
        else:
            from tldw_chatbook.config import save_setting_to_cli_config

            saved = save_setting_to_cli_config(
                _KANBAN_CONFIG_SECTION, key, persisted_value
            )

        if saved is False:
            logger.warning(
                "Failed to persist [%s].%s to CLI config; leaving in-memory app_config unchanged",
                _KANBAN_CONFIG_SECTION,
                key,
            )
            return False

        app_config = self._get_app_config()
        if isinstance(app_config, dict):
            kanban_section = app_config.get(_KANBAN_CONFIG_SECTION)
            if not isinstance(kanban_section, dict):
                kanban_section = {}
                app_config[_KANBAN_CONFIG_SECTION] = kanban_section
            kanban_section[key] = (
                list(persisted_value)
                if isinstance(persisted_value, list)
                else persisted_value
            )
        return True

    def _read_configured_backlog_projects(self) -> list[str]:
        raw = self._read_kanban_setting(_BACKLOG_PROJECTS_KEY, [])
        if isinstance(raw, str):
            cleaned = raw.strip()
            return [cleaned] if cleaned else []
        if not isinstance(raw, (list, tuple)):
            return []
        result: list[str] = []
        for entry in raw:
            if isinstance(entry, (str, Path)):
                cleaned = str(entry).strip()
                if cleaned:
                    result.append(cleaned)
        return result

    # -- adapter caching ------------------------------------------------------

    def _get_or_create_backlog_adapter(
        self,
        resolved_root: Path,
        *,
        excluded_rel_paths: tuple[tuple[str, ...], ...] = (),
    ) -> BacklogMdBoardAdapter:
        canonical = resolved_root.expanduser().resolve()
        cache_key = (canonical, excluded_rel_paths)
        with self._adapter_lock:
            adapter = self._backlog_adapters.get(cache_key)
            if adapter is None:
                adapter = BacklogMdBoardAdapter(
                    canonical,
                    lock_dir=self._lock_dir,
                    excluded_rel_paths=excluded_rel_paths,
                )
                self._backlog_adapters[cache_key] = adapter
            return adapter

    # -- path validation ------------------------------------------------------

    def validate_backlog_project_path(self, raw_path: str | Path) -> Path:
        """Validate and canonicalize a Backlog.md project root directory.

        Expands ``~``, resolves symlinks, enforces ``sensitive_paths``
        protections, and verifies ``<root>/backlog/config.yml`` exists strictly
        inside ``<root>/backlog`` and is parseable YAML.

        Args:
            raw_path: User-supplied or configured project root path.

        Returns:
            Canonical resolved ``Path`` to the project root.

        Raises:
            ValueError: If the path is empty, missing, not a directory,
                sensitive/protected, escapes containment via symlink, or lacks
                a valid ``backlog/config.yml``.
        """
        raw_text = str(raw_path).strip() if raw_path is not None else ""
        if not raw_text:
            raise ValueError("Backlog.md project path must not be empty")
        if "\x00" in raw_text:
            raise ValueError("Backlog.md project path contains a null byte")

        try:
            resolved_root = Path(raw_text).expanduser().resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(
                f"Unable to resolve Backlog.md project path {raw_text!r}: {exc}"
            ) from exc

        if not resolved_root.exists() or not resolved_root.is_dir():
            raise ValueError(
                f"Backlog.md project folder does not exist or is not a directory: {resolved_root}"
            )

        conflict = find_root_binding_conflict(resolved_root)
        if conflict is not None:
            raise ValueError(
                f"Refusing to add sensitive or protected path {resolved_root} "
                f"(conflicts with {conflict})"
            )
        if is_sensitive_path(resolved_root):
            raise ValueError(
                f"Refusing to add sensitive path: {resolved_root}"
            )

        raw_backlog = resolved_root / "backlog"
        if raw_backlog.is_symlink():
            try:
                target = raw_backlog.resolve()
            except (OSError, RuntimeError) as exc:
                raise ValueError(
                    f"Backlog directory symlink cannot be resolved: {resolved_root}"
                ) from exc
            if not target.is_relative_to(resolved_root):
                raise ValueError(
                    f"Backlog directory symlink escapes project root: {resolved_root}"
                )

        try:
            backlog_dir = validate_path(raw_backlog, resolved_root, allow_hidden=True)
        except ValueError as exc:
            raise ValueError(
                f"Backlog directory escapes project root {resolved_root}: {exc}"
            ) from exc

        if not backlog_dir.is_dir():
            raise ValueError(
                f"Directory is missing a 'backlog/' folder: {resolved_root}"
            )

        raw_config = backlog_dir / "config.yml"
        if raw_config.is_symlink():
            try:
                cfg_target = raw_config.resolve()
            except (OSError, RuntimeError) as exc:
                raise ValueError(
                    f"backlog/config.yml symlink cannot be resolved: {resolved_root}"
                ) from exc
            if not cfg_target.is_relative_to(backlog_dir):
                raise ValueError(
                    f"backlog/config.yml symlink escapes backlog directory: {resolved_root}"
                )

        try:
            config_path = validate_path(raw_config, backlog_dir, allow_hidden=False)
        except ValueError as exc:
            raise ValueError(
                f"backlog/config.yml escapes backlog directory {backlog_dir}: {exc}"
            ) from exc

        if not config_path.is_file():
            raise ValueError(
                f"Directory does not contain a valid backlog/config.yml file: {resolved_root}"
            )

        if is_sensitive_path(config_path):
            raise ValueError(
                f"Refusing sensitive backlog/config.yml path: {config_path}"
            )

        try:
            parse_backlog_config(resolved_root)
        except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(
                f"Invalid backlog/config.yml in {resolved_root}: {exc}"
            ) from exc

        return resolved_root

    # -- Workspace discovery --------------------------------------------------

    def _iter_workspace_backlog_candidates(
        self,
    ) -> list[tuple[Path, bool, tuple[tuple[str, ...], ...]]]:
        """Discover valid, non-excluded Backlog.md roots from Workspace bindings."""
        if self._workspace_registry_getter is None:
            return []
        try:
            registry = self._workspace_registry_getter()
        except Exception:  # noqa: BLE001 - defensive
            logger.debug("workspace_registry_getter failed", exc_info=True)
            return []
        if registry is None:
            return []

        list_workspaces = getattr(registry, "list_workspaces", None)
        if not callable(list_workspaces):
            return []

        try:
            try:
                workspaces = list_workspaces(include_archived=False)
            except TypeError:
                workspaces = list_workspaces()
        except Exception:  # noqa: BLE001 - defensive
            logger.debug("Workspace registry list_workspaces failed", exc_info=True)
            return []

        list_folder_bindings = getattr(registry, "list_folder_bindings", None)
        list_runtime_bindings = getattr(registry, "list_runtime_bindings", None)

        candidates: list[tuple[Path, bool, tuple[tuple[str, ...], ...]]] = []
        for workspace in workspaces or ():
            if getattr(workspace, "archived", False):
                continue
            workspace_id = str(getattr(workspace, "workspace_id", "") or "").strip()
            if not workspace_id or workspace_id == _DEFAULT_WORKSPACE_ID:
                continue

            try:
                if callable(list_folder_bindings):
                    bindings = list_folder_bindings(workspace_id)
                elif callable(list_runtime_bindings):
                    bindings = list_runtime_bindings(workspace_id)
                else:
                    continue
            except Exception:  # noqa: BLE001 - defensive
                logger.debug(
                    "Workspace registry binding lookup failed for %s",
                    workspace_id,
                    exc_info=True,
                )
                continue

            for binding in bindings or ():
                if _binding_kind_value(binding) != "local-filesystem":
                    continue
                if _binding_status_value(binding) in {"missing", "blocked"}:
                    continue

                locator = getattr(binding, "locator", None)
                if not locator:
                    continue
                locator_path = Path(str(locator))
                if locator_path.is_symlink():
                    continue

                try:
                    resolved_root = self.validate_backlog_project_path(locator_path)
                except ValueError:
                    continue

                exclusions = _collect_binding_exclusions(binding, registry)
                if _exclusions_hide_backlog(exclusions, resolved_root):
                    continue
                sub_exclusions = _extract_backlog_sub_exclusions(
                    exclusions, resolved_root
                )

                candidates.append(
                    (resolved_root, _binding_is_read_only(binding), sub_exclusions)
                )

        return candidates

    def _is_workspace_referenced_root(self, target_root: Path) -> bool:
        return any(
            root == target_root
            for root, _read_only, _exclusions in self._iter_workspace_backlog_candidates()
        )

    # -- public catalog API ---------------------------------------------------

    def _list_backlog_boards(self) -> list[BoardRef]:
        """Discover and deduplicate Backlog.md boards (config then workspaces)."""
        seen_backlog_roots: set[Path] = set()
        config_boards: list[BoardRef] = []

        for raw_entry in self._read_configured_backlog_projects():
            try:
                resolved_root = self.validate_backlog_project_path(raw_entry)
            except ValueError as exc:
                logger.warning(
                    "Skipping invalid configured Backlog.md project %r: %s",
                    raw_entry,
                    exc,
                )
                continue
            if resolved_root in seen_backlog_roots:
                continue
            seen_backlog_roots.add(resolved_root)
            adapter = self._get_or_create_backlog_adapter(resolved_root)
            config_boards.append(
                adapter.make_board_ref(read_only=False, origin="config")
            )

        workspace_boards: list[BoardRef] = []
        fresh_workspace_exclusions: dict[Path, tuple[tuple[str, ...], ...]] = {}
        for (
            resolved_root,
            read_only,
            sub_exclusions,
        ) in self._iter_workspace_backlog_candidates():
            if resolved_root in seen_backlog_roots:
                continue
            seen_backlog_roots.add(resolved_root)
            fresh_workspace_exclusions[resolved_root] = sub_exclusions
            adapter = self._get_or_create_backlog_adapter(
                resolved_root, excluded_rel_paths=sub_exclusions
            )
            workspace_boards.append(
                adapter.make_board_ref(read_only=read_only, origin="workspace")
            )

        with self._adapter_lock:
            self._workspace_exclusions_by_root = fresh_workspace_exclusions

        return [*config_boards, *workspace_boards]

    async def list_boards(
        self, *, allow_lazy_local_skip: bool = False
    ) -> list[BoardRef]:
        """List all available boards in deterministic order.

        Order:
            1. Local SQLite boards (``origin="local_db"``)
            2. Explicit ``[kanban] backlog_projects`` (``origin="config"``)
            3. Workspace-discovered ``local-filesystem`` bindings with
               ``backlog/config.yml`` (``origin="workspace"``)

        Backlog.md boards are deduplicated by canonical resolved path; config
        entries take precedence over Workspace bindings.
        """
        local_boards = await self._local_adapter.list_boards(
            allow_lazy_skip=allow_lazy_local_skip
        )
        backlog_boards = await asyncio.to_thread(self._list_backlog_boards)
        return [*local_boards, *backlog_boards]

    async def first_default_board(
        self, *, allow_lazy_local_skip: bool = False
    ) -> BoardRef | None:
        """Return the first board in catalog order without scanning every local board.

        Preserves TASK-44714's O(1) default-board lookup: queries only the first
        active local board via ``LocalKanbanBoardAdapter.first_board()`` and
        falls back to discovered Backlog.md boards only when no local board exists.
        """
        local_first = await self._local_adapter.first_board(
            allow_lazy_skip=allow_lazy_local_skip
        )
        if local_first is not None:
            return local_first
        backlog_boards = await asyncio.to_thread(self._list_backlog_boards)
        return backlog_boards[0] if backlog_boards else None

    async def resolve_board(
        self, board_key: str, *, allow_lazy_local_skip: bool = False
    ) -> BoardRef | None:
        """Resolve ``board_key`` against the live catalog, or return ``None``."""
        cleaned = str(board_key or "").strip()
        if not cleaned:
            return None

        if cleaned.startswith("local:"):
            return await self._local_adapter.resolve_board(
                cleaned, allow_lazy_skip=allow_lazy_local_skip
            )

        normalized_backlog_key: str | None = None
        if cleaned.startswith(_BACKLOG_BOARD_KEY_PREFIX):
            raw_root = cleaned[len(_BACKLOG_BOARD_KEY_PREFIX) :].strip()
            if raw_root:
                try:
                    normalized_backlog_key = (
                        f"{_BACKLOG_BOARD_KEY_PREFIX}"
                        f"{Path(raw_root).expanduser().resolve()}"
                    )
                except (OSError, RuntimeError, ValueError):
                    normalized_backlog_key = None
            backlog_boards = await asyncio.to_thread(self._list_backlog_boards)
            for board in backlog_boards:
                if board.board_key == cleaned:
                    return board
                if (
                    normalized_backlog_key is not None
                    and board.board_key == normalized_backlog_key
                ):
                    return board
            return None

        boards = await self.list_boards(
            allow_lazy_local_skip=allow_lazy_local_skip
        )
        for board in boards:
            if board.board_key == cleaned:
                return board
        return None

    def adapter_for(
        self, board_ref: BoardRef
    ) -> LocalKanbanBoardAdapter | BacklogMdBoardAdapter:
        """Return the adapter backing ``board_ref`` (reusing cached Backlog.md adapters)."""
        if board_ref.source_kind == "local":
            return self._local_adapter
        if board_ref.source_kind == "backlog_md":
            raw_root = board_ref.project_root
            if not raw_root and board_ref.board_key.startswith(
                _BACKLOG_BOARD_KEY_PREFIX
            ):
                raw_root = board_ref.board_key[len(_BACKLOG_BOARD_KEY_PREFIX) :]
            if not raw_root:
                raise ValueError(
                    f"Backlog.md BoardRef is missing project_root: {board_ref!r}"
                )
            resolved_root = Path(raw_root).expanduser().resolve()
            excluded_rel_paths: tuple[tuple[str, ...], ...] = ()
            if board_ref.origin == "workspace":
                with self._adapter_lock:
                    excluded_rel_paths = self._workspace_exclusions_by_root.get(
                        resolved_root, ()
                    )
            return self._get_or_create_backlog_adapter(
                resolved_root, excluded_rel_paths=excluded_rel_paths
            )
        raise ValueError(
            f"Unsupported Kanban board source_kind: {board_ref.source_kind!r}"
        )

    async def load_snapshot(self, board_ref: BoardRef) -> BoardSnapshot:
        """Load the full column/card snapshot for ``board_ref``."""
        return await self.adapter_for(board_ref).load_snapshot(board_ref)

    async def load_card_detail(
        self, board_ref: BoardRef, card_id: str
    ) -> CardView | None:
        """Load full card details for ``card_id`` on ``board_ref``."""
        return await self.adapter_for(board_ref).load_card_detail(
            board_ref, card_id
        )

    def add_backlog_project(self, raw_path: str | Path) -> BoardRef:
        """Validate, persist, and return a ``BoardRef`` for a Backlog.md project."""
        resolved_root = self.validate_backlog_project_path(raw_path)
        canonical_str = str(resolved_root)

        existing = self._read_configured_backlog_projects()
        already_present = False
        for entry in existing:
            if entry == canonical_str:
                already_present = True
                break
            try:
                if Path(entry).expanduser().resolve() == resolved_root:
                    already_present = True
                    break
            except (OSError, RuntimeError, ValueError):
                continue

        if not already_present:
            updated = [*existing, canonical_str]
            if not self._persist_kanban_setting(_BACKLOG_PROJECTS_KEY, updated):
                raise RuntimeError(
                    f"Failed to persist Backlog.md project {canonical_str!r} to CLI config"
                )

        adapter = self._get_or_create_backlog_adapter(resolved_root)
        return adapter.make_board_ref(read_only=False, origin="config")

    def remove_backlog_project(self, raw_path: str | Path) -> bool:
        """Remove a configured Backlog.md project path and drop its cached adapter if unreferenced."""
        raw_text = str(raw_path).strip() if raw_path is not None else ""
        if not raw_text:
            return False

        target_root: Path | None = None
        try:
            target_root = Path(raw_text).expanduser().resolve()
        except (OSError, RuntimeError, ValueError):
            target_root = None

        existing = self._read_configured_backlog_projects()
        remaining: list[str] = []
        removed = False

        for entry in existing:
            matches = entry == raw_text
            if not matches and target_root is not None:
                if entry == str(target_root):
                    matches = True
                else:
                    try:
                        matches = Path(entry).expanduser().resolve() == target_root
                    except (OSError, RuntimeError, ValueError):
                        matches = False
            if matches:
                removed = True
            else:
                remaining.append(entry)

        if not removed:
            return False

        if not self._persist_kanban_setting(_BACKLOG_PROJECTS_KEY, remaining):
            raise RuntimeError(
                f"Failed to persist removal of Backlog.md project {raw_text!r} to CLI config"
            )

        if target_root is not None and not self._is_workspace_referenced_root(
            target_root
        ):
            with self._adapter_lock:
                stale_keys = [
                    key for key in self._backlog_adapters if key[0] == target_root
                ]
                for key in stale_keys:
                    self._backlog_adapters.pop(key, None)

        return True

    def get_last_board_key(self) -> str:
        """Return the last-selected Kanban board key, or ``""`` if unset."""
        value = self._read_kanban_setting(_LAST_BOARD_KEY, "")
        return value.strip() if isinstance(value, str) else ""

    def set_last_board_key(self, board_key: str) -> None:
        """Persist the last-selected Kanban board key."""
        cleaned = str(board_key or "").strip()
        self._persist_kanban_setting(_LAST_BOARD_KEY, cleaned)


__all__ = ["KanbanBoardCatalog"]
