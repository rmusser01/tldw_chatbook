"""Read-only source discovery and conservative coverage classification (ADR-126).

This is local source metadata, not archive validation or capture authorization.
Discovery never imports config bootstrap or opens a service-owned database.
"""

from __future__ import annotations

import hashlib
import json
import re
import stat
import tomllib
from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from tldw_chatbook.DB.private_sqlite_process import HelperTimeoutError
from tldw_chatbook.Utils.platform_files import os

from . import bootstrap, profile_paths
from .limits import _TraceReadLimit
from .models import (
    DISCOVERY_CONTEXT_KEY,
    DiscoveryContext,
    DiscoverySelections,
    Inventory,
    StorageItem,
    storage_logical_id,
)
from .owner_registry import registered


class _ProfileSelectors(BaseModel):
    """Strict TOML table boundary; owner-private data remains uninterpreted."""

    model_config = ConfigDict(strict=True, extra="allow")
    general: dict[str, object] = Field(default_factory=dict)
    paths: dict[str, object] = Field(default_factory=dict)
    Paths: dict[str, object] = Field(default_factory=dict)
    database: dict[str, object] = Field(default_factory=dict)
    notes: dict[str, object] = Field(default_factory=dict)
    console: dict[str, object] = Field(default_factory=dict)
    llm_management: dict[str, object] = Field(default_factory=dict)


STATUSES = frozenset(
    {
        "included",
        "included_directory",
        "intentionally_excluded",
        "unused",
        "intentionally_deleted",
        "unavailable",
        "unsupported",
        "missing_required",
    }
)
BLOCKING = frozenset({"unsupported", "unavailable", "missing_required"})

# These source cohorts contain additional configured/DB-referenced stores. Their
# exact producer symbols and unresolved locators are in the checked owner census.
UNRESOLVED_OWNERS = (
    "runtime.event_state",
    "runtime.sync_state",
    "notes.sync_state",
    "calendar.local",
    "kanban.local",
    "chat.dictionary_history",
    "personas",
    "chat.rag_context",
    "chat.grammars",
    "feedback",
    "audio.history",
    "mcp.local",
    "mcp.targets",
    "mcp.context",
    "skills",
    "workspaces.change_tracking",
    "chat.dictionaries",
    "agents.history",
    "notes.file_notes",
    "notes.sync_bindings",
    "tts.references",
    "tts.voices",
    "rag.projections",
    "rag.definitions",
    "models.artifacts",
    "persona.assets",
    "mcp.permissions",
    "config.history",
    "subscriptions.assets",
    "eval.definitions",
    "chat.attachments",
    "chat.prompts",
    "chunking.templates",
    "tokenizers.custom",
    "tamagotchi.config",
)

# Managed credentials are a staged cross-owner policy, not a missing filesystem
# store. Capture applies the installed credential policies to these owners and
# refuses unsupported formats or unacknowledged encrypted recovery omissions.


def _identity(path: Path) -> tuple[int, int]:
    value = os.stat(path)
    return value.st_dev, value.st_ino


# Installed owners whose tree holds one SQLite member among raw files.
_SQLITE_TREE_MEMBERS = {
    "recovered.media": "catalog.sqlite3",
    "plugins": "registry.sqlite3",
}


def sqlite_tree_member(item: StorageItem) -> bool:
    """Whether an item is its owner's SQLite store, not a raw member of its tree."""
    member = _SQLITE_TREE_MEMBERS.get(item.owner)
    if member is None:
        return True
    if item.metadata is not None:
        return item.metadata.relative_path == member
    return item.path is not None and item.path.name == member


def media_download_cache(database: Path, logical_prefix: str) -> tuple[StorageItem, ...]:
    """Recognize only the native Media owner's exact resumable transfer files."""
    import re

    from .file_inventory import _inventory_tree

    root = database.with_name(database.name + ".original-downloads")
    if not os.path.lexists(root):
        return ()
    entries = _inventory_tree(
        root, owner="db.media.primary", external=False, prune=lambda _: True
    )
    rows = []
    for entry in entries:
        filename = entry.path.name
        valid = (
            entry.path == root and entry.status == "included_directory"
            or entry.path.parent == root
            and entry.status == "included"
            and re.fullmatch(r"[0-9a-f]{64}", filename) is not None
        )
        rows.append(StorageItem(
            "db.media.primary",
            logical_prefix + ":original-downloads" + ("" if entry.path == root else ":" + filename),
            entry.path, "intentionally_excluded" if valid else "unsupported", (logical_prefix,),
        ))
    return tuple(rows)


def _sqlite_sidecars(declared, adapters):
    """Exclude exact SQLite transient files without hiding unknown lookalikes.

    WAL and SHM are declared even while absent so SQLite's ordinary WAL lifecycle
    cannot expand reviewed scope. The app constructs every installed
    schema-policy SQLite store at startup, so those owners' sidecars stay
    transient regardless of capture selection: each declared main path of such
    an owner is claimed, not just selected included stores. Sidecars without a
    registered schema-policy owner, and unsafe aliases, remain explicit
    blocking items. Existing library sync locks and Media transfer prefixes stay
    with their product owners so replacing a database preserves these paths.
    The Console execution lock is never unlinked, so it is claimed even when its
    run store is gone.
    """
    sqlite_owners = {
        adapter.owner_id
        for adapter in adapters
        if (policy := adapter.schema_policy()) is not None and policy.schema_sql
    }
    sidecars = []
    claimed = set()
    declared_paths = {item.path for item in declared if item.path is not None}
    legacy_execution_locks = {
        item.path
        for item in declared
        if item.owner == "db.agent_runs"
        and item.logical_id.endswith(":legacy-mobile-execution-lock")
    }

    def claim(item, *, absent=False):
        main_path, logical_prefix = item.path, item.logical_id
        regular = absent or stat.S_ISREG(
            os.stat(main_path, follow_symlinks=False).st_mode
        )
        if item.owner == "db.media.primary" and regular:
            sidecars.extend(media_download_cache(main_path, logical_prefix))
        paths = [
            (
                main_path.with_name(main_path.name + suffix),
                "sqlite.transient",
                ":sqlite" + suffix,
            )
            for suffix in (() if absent else ("-wal", "-shm"))
        ]
        if item.owner == "db.agent_runs":
            lock = main_path.with_name(f".{main_path.name}.execution.lock")
            # The legacy inventory already owns its exact lock disposition.
            if lock not in legacy_execution_locks:
                paths.append((lock, "recovery.control", ":execution-lock"))
        sync_suffix = profile_paths.PRODUCT_SYNC_LOCK_SUFFIXES.get(item.owner)
        if sync_suffix:
            paths.append((main_path.with_name(main_path.name + "." + sync_suffix), item.owner, ":" + sync_suffix))
        for path, owner, label in paths:
            sync_lock = owner == item.owner
            safe = regular and path not in declared_paths
            try:
                info = os.stat(path, follow_symlinks=False)
            except FileNotFoundError:
                if sync_lock or absent:
                    continue
            else:
                safe = (
                    safe
                    and stat.S_ISREG(info.st_mode)
                    and info.st_uid == os.geteuid()
                    and info.st_nlink == 1
                    and ((not sync_lock and owner != "recovery.control") or info.st_size == 0)
                )
            claimed.add(path)
            sidecars.append(
                StorageItem(
                    owner,
                    item.logical_id + label,
                    path,
                    "intentionally_excluded" if safe else "unsupported",
                    (item.logical_id,),
                )
            )

    for item in declared:
        if (
            item.owner not in sqlite_owners
            or item.status != "included"
            or item.path is None
        ):
            continue
        # These installed adapters own both a SQLite store and raw files.
        # Mirror their capture dispatch; payload names never confer SQLite scope.
        if not sqlite_tree_member(item):
            continue
        claim(item)
    # An unselected store is still constructed at startup, so its sidecars must
    # never resurface as unknown children: claim them from every declared main
    # path of a schema-policy owner that the included-selection pass missed.
    for item in declared:
        if item.owner not in sqlite_owners or item.path is None:
            continue
        if not sqlite_tree_member(item):
            continue
        if any(
            item.path.with_name(item.path.name + suffix) in claimed
            for suffix in ("-wal", "-shm")
        ):
            continue
        try:
            os.stat(item.path, follow_symlinks=False)
        except OSError as error:
            # An absent or unreadable main store gains no sidecar scope;
            # residual lookalikes beside it stay unknown-lookalike blockers.
            if item.owner == "db.agent_runs" and isinstance(error, FileNotFoundError):
                claim(item, absent=True)
            continue
        claim(item)
    return tuple(sidecars)


def classify_entries(items: tuple[StorageItem, ...]) -> Inventory:
    """Classify trusted installed-owner outputs; never trust archive evidence bits.

    deletion_validated is only local owner-validation output. Raw serialized
    records cannot become StorageItem authority; readers must obtain fresh owner
    validation. Task 3 supplies no tombstone validator and emits no such evidence.
    """
    from .mobile_preview_budget import current, path_cost

    scope = current()
    if scope is not None:
        scope.read_budget.reserve(2048 + 1024 * len(items))
        for item in items:
            scope.read_budget.value(item, text_copies=8)
            if item.path is not None:
                scope.read_budget.reserve(path_cost(item.path, copies=8))
    issues: set[str] = set()
    complete = all(item.status not in BLOCKING for item in items)
    if any(item.owner == "unknown" for item in items):
        complete = False
        issues.add("unsupported_owner")
    by_id: dict[str, StorageItem] = {}
    physical: dict[tuple[int, int], list[StorageItem]] = {}
    shared: dict[str, set[tuple[int, int]]] = {}
    roots: set[Path] = set()
    resolved_paths: dict[str, str] = {}
    for item in items:
        if item.status not in STATUSES:
            issues.add("invalid_status")
        if item.status in BLOCKING:
            issues.add(item.status)
        if item.logical_id in by_id:
            issues.add("duplicate_logical_id")
        by_id[item.logical_id] = item
        if item.status == "intentionally_deleted" and not item.deletion_validated:
            issues.add("unvalidated_deletion")
        if item.path is None:
            if item.status in {"included", "included_directory"} or item.shared_group:
                issues.add("missing_identity")
            continue
        if item.status in {"unused", "intentionally_excluded", "intentionally_deleted"}:
            continue
        try:
            identity = _identity(item.path)
            physical.setdefault(identity, []).append(item)
            if item.shared_group:
                shared.setdefault(item.shared_group, set()).add(identity)
            mode = os.stat(item.path).st_mode
            if (item.status == "included" and not stat.S_ISREG(mode)) or (
                item.status == "included_directory" and not stat.S_ISDIR(mode)
            ):
                issues.add("unsupported_path_kind")
            resolved = item.path.resolve(strict=True)
            roots.add(resolved)
            resolved_paths[item.logical_id] = str(resolved)
        except (OSError, RuntimeError):
            if item.status in {"included", "included_directory"} or item.shared_group:
                issues.add("missing_identity")
    for values in physical.values():
        if len(values) > 1 and (
            not values[0].shared_group
            or any(v.shared_group != values[0].shared_group for v in values)
        ):
            issues.add("undeclared_alias")
    if any(len(values) > 1 for values in shared.values()):
        issues.add("shared_identity_mismatch")
    # A tree's explicit same-owner/profile parent edges describe topology, not
    # competing root ownership. Any missing edge or cross-owner overlap refuses.
    by_path = {}
    for item in items:
        if item.logical_id in resolved_paths:
            by_path.setdefault(Path(resolved_paths[item.logical_id]), []).append(item)
    for child_path, children in by_path.items():
        for parent_path in child_path.parents:
            if parent_path not in by_path:
                continue
            for child in children:
                current = child
                prefix = current.logical_id.split(":")[:3]
                valid = (
                    len(prefix) == 3
                    and prefix[0] == "profile"
                    and prefix[2] == child.owner
                )
                visited = set()
                while valid and Path(resolved_paths[current.logical_id]) != parent_path:
                    if current.logical_id in visited:
                        valid = False
                        break
                    visited.add(current.logical_id)
                    expected_parent = Path(resolved_paths[current.logical_id]).parent
                    matches = [
                        by_id[key]
                        for key in current.dependencies
                        if key in by_id
                        and by_id[key].status == "included_directory"
                        and by_id[key].owner == child.owner
                        and by_id[key].logical_id.split(":")[:3] == prefix
                        and resolved_paths.get(key) == str(expected_parent)
                    ]
                    if len(matches) != 1:
                        valid = False
                        break
                    current = matches[0]
                if not valid or any(
                    parent.owner != child.owner for parent in by_path[parent_path]
                ):
                    issues.add("overlapping_owner_roots")
    for item in items:
        if item.status in {"unused", "intentionally_excluded"}:
            continue
        for dependency in item.dependencies:
            target = by_id.get(dependency)
            if (
                target is None
                or target.status in BLOCKING | {"unused", "intentionally_excluded"}
                or (
                    target.status == "intentionally_deleted"
                    and not target.deletion_validated
                )
            ):
                issues.add("dependency_unavailable")

    # Approved tree boundaries cover ordinary included descendants. Keep every
    # blocking/excluded/deleted record and explicit physical alias in scope; a
    # new owner, root, coverage choice or shared identity still requires review.
    def scope_id(item):
        metadata = item.metadata
        root = by_id.get(metadata.root_id) if metadata else None
        if (
            item.status in {"included", "included_directory"}
            and not item.shared_group
            and root is not None
            and root.owner == item.owner
            and root.status == "included_directory"
            and root.metadata is not None
            and root.metadata.root_id == root.logical_id
            and root.metadata.relative_path == ""
        ):
            return root.logical_id
        return item.logical_id

    # Stable scope, not payload or inode fingerprint: ordinary record growth and
    # atomic replacement inside an approved logical owner do not alter its scope.
    payload = sorted(
        (
            (
                item.owner,
                item.logical_id,
                str(item.path) if item.path else None,
                resolved_paths.get(item.logical_id),
                item.status,
                tuple(
                    sorted(
                        {
                            scope_id(by_id[key]) if key in by_id else key
                            for key in item.dependencies
                        }
                    )
                ),
                item.shared_group,
                item.deletion_validated,
                (
                    item.metadata.version,
                    item.metadata.root_id,
                    item.metadata.relative_path,
                    item.metadata.parent_id,
                    item.metadata.kind,
                    item.metadata.policy,
                )
                if item.metadata
                else None,
            )
            for item in items
            if scope_id(item) == item.logical_id
        ),
        key=lambda row: json.dumps(row),
    )
    digest = hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()
    return Inventory(
        tuple(items), complete and not issues, digest, tuple(sorted(issues))
    )


def _source_item(
    owner: str,
    logical_id: str,
    path: Path,
    dependencies: tuple[str, ...] = (),
    *,
    required: bool = False,
) -> StorageItem:
    from .mobile_preview_budget import path_cost, reserve

    reserve(512 + path_cost(path) + 32 * len(dependencies))
    try:
        value = os.stat(path, follow_symlinks=False)
        status = (
            "unsupported"
            if stat.S_ISREG(value.st_mode) or stat.S_ISDIR(value.st_mode)
            else "unavailable"
        )
    except FileNotFoundError:
        # Absence alone never proves an owner unused; optional owner adapters have
        # to establish that separately, including references and journals.
        status = "missing_required" if required else "unsupported"
    except OSError:
        status = "unavailable"
    return StorageItem(owner, logical_id, path, status, dependencies)


# The temporary name Utils/atomic_file_ops.py gives a file it is about to replace
# (``tempfile.mkstemp``: eight random characters). Discovery may not import that
# module, so tests take the name from the real helper to catch drift.
_ATOMIC_TEMPORARY = re.compile(r"\.(.+)\.[a-z0-9_]{8}\.tmp", re.DOTALL)


def _is_atomic_temporary(child: Path, known: set[Path]) -> bool:
    """Whether an entry is a declared file's unfinished atomic write (TASK-49280).

    Such a file lives for the instant of a save, or stays behind after a crash.
    Either way the declared file is the data, so the entry is no new content and
    no change of the reviewed scope. A folder, a link or a name with no declared
    file behind it stays unknown.
    """
    match = _ATOMIC_TEMPORARY.fullmatch(child.name)
    if match is None:
        return False
    declared = child.with_name(match[1])
    if declared not in known:
        return False
    for path in (child, declared):
        try:
            mode = os.stat(path, follow_symlinks=False).st_mode
        except FileNotFoundError:
            continue  # Already renamed into place, or the file's first save.
        except OSError:
            return False
        if not stat.S_ISREG(mode):
            return False
    return True


def _unknown_children(
    root: Path, known: set[Path], prefix: str
) -> tuple[StorageItem, ...]:
    try:
        from .mobile_preview_budget import current, path_cost

        scope = current()
        if scope is not None:
            from .native_files import pinned_directory

            scope.read_budget.reserve(1024 + path_cost(root, copies=2))
            with pinned_directory(root, _custody=scope.custody) as parent:
                names = bootstrap._bounded_names(
                    parent, 100_000, scope.read_budget, scope.custody
                )
            scope.read_budget.container(len(names))
            children = []
            for name in names:
                scope.read_budget.reserve(path_cost(root) + 16 * len(name) + 1024)
                children.append(root / name)
            return tuple(
                _source_item("unknown", prefix + ":unknown:" + child.name, child)
                for child in children
                if child not in known and not _is_atomic_temporary(child, known)
            )
        if any(path.is_symlink() for path in (root, *root.parents)):
            return (
                StorageItem(
                    "unknown", prefix + ":linked_root", root, "unavailable", ()
                ),
            )
        os.stat(root, follow_symlinks=False)
        return tuple(
            _source_item("unknown", prefix + ":unknown:" + child.name, child)
            for child in sorted(root.iterdir())
            if child not in known and not _is_atomic_temporary(child, known)
        )
    except FileNotFoundError:
        return ()
    except OSError:
        return (
            StorageItem(
                "unknown", prefix + ":unreadable_root", root, "unavailable", ()
            ),
        )


def _planned_output_exclusion(context, declared, data_root):
    """An absent output is a plan, never permission to omit existing bytes."""
    selected = context.selections.planned_output_root
    if selected is None:
        return ()
    from .bootstrap import pinned_directory

    output = profile_paths.lexical_path(selected)
    with pinned_directory(output.parent) as parent:
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise ValueError("output_root_not_new")
        for path in (
            data_root,
            *(
                item.path
                for item in declared
                if item.path is not None
                and item.status != "intentionally_excluded"
                and not item.owner.startswith("external.")
            ),
        ):
            if output == path or output in path.parents or path in output.parents:
                raise ValueError("output_overlaps_baseline")
    return (
        StorageItem(
            "recovery.output",
            storage_logical_id(context, "recovery.output"),
            output,
            "intentionally_excluded",
            (),
        ),
    )


def _fixed_control_exclusion(*, _budget=None, _custody=None) -> tuple[StorageItem, ...]:
    """Exclude only the installed fixed authority, never a directory lookalike.

    Discovery does not initialize admission, repair evidence, or follow control
    locators from configuration/archive data. Damaged local authority remains an
    explicit blocking item. Actual-session output protection is added separately
    by capture, with its own logical ID.
    """
    from .bootstrap import _control_records, _registry, default_bootstrap_root
    from .control_records import UNBOUND_NAMESPACE

    root = default_bootstrap_root()
    try:
        before = os.stat(root, follow_symlinks=False)
    except FileNotFoundError:
        return ()
    except OSError:
        status = "unavailable"
    else:
        try:
            _control_records(root, _budget=_budget, _custody=_custody)
            registry = _registry(root, _budget=_budget, _custody=_custody)
            marker = root / "unbound-owner"
            after = os.stat(root, follow_symlinks=False)
            if (
                registry is None
                or UNBOUND_NAMESPACE not in registry
                or registry[UNBOUND_NAMESPACE]["roots"] != [str(marker)]
                # Directory reads may update access time; identity/metadata
                # changes still invalidate this observation.
                or (after.st_dev, after.st_ino, after.st_ctime_ns)
                != (before.st_dev, before.st_ino, before.st_ctime_ns)
            ):
                raise ValueError("recovery_control_unverified")
            status = "intentionally_excluded"
        except _TraceReadLimit:
            raise
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            status = "unavailable"
    return (
        StorageItem(
            "recovery.control", "recovery.control:fixed-bootstrap", root, status, ()
        ),
    )


def _service_control_exclusion(
    *, _budget=None, _custody=None
) -> tuple[StorageItem, ...]:
    """Exclude recognized local service work, keeping unknown/damaged roots visible."""
    from .service_storage import default_control_root, verify_default_storage

    root = default_control_root().parent
    if _budget is not None:
        _budget.reserve(2048 + 16 * len(str(root)))
    try:
        os.stat(root, follow_symlinks=False)
    except FileNotFoundError:
        return ()
    try:
        verify_default_storage(_budget=_budget, _custody=_custody)
        status = "intentionally_excluded"
    except _TraceReadLimit:
        raise
    except (OSError, ValueError, TypeError, RuntimeError):
        status = "unavailable"
    return (
        StorageItem("recovery.control", "recovery.control:service", root, status, ()),
    )


def read_profile_config(selected: Path, *, _read_budget=None, _custody=None) -> dict:
    """Read the existing strict config-selection boundary without bootstrap."""
    from .mobile_preview_budget import read_options

    _read_budget, _custody = read_options(_read_budget, _custody)
    if _read_budget is not None:
        from .archive_reader import _identity
        from .bootstrap import MAX_RECORD
        from .native_files import _close_owned, pinned_directory

        if _custody is None:
            raise ValueError("mobile_native_custody_required")
        _read_budget.reserve(4096)
        with pinned_directory(selected.parent, _custody=_custody) as parent:
            fd = os.open(
                selected.name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=parent,
            )
            _custody.fds.append(fd)
            try:
                before = os.fstat(fd)
                if (
                    not stat.S_ISREG(before.st_mode)
                    or before.st_uid != os.geteuid()
                    or before.st_nlink != 1
                    or not 0 <= before.st_size <= MAX_RECORD
                ):
                    raise ValueError("config_unavailable")
                _read_budget.reserve(64 + before.st_size + 1)
                raw = os.read(fd, before.st_size + 1)
                if (
                    len(raw) != before.st_size
                    or _identity(before) != _identity(os.fstat(fd))
                    or _identity(before)
                    != _identity(
                        os.stat(selected.name, dir_fd=parent, follow_symlinks=False)
                    )
                ):
                    raise ValueError("mobile_selector_changed")
                return _parse_profile_config(raw, _read_budget=_read_budget)
            finally:
                _close_owned(fd, _custody)
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(selected, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("config_unavailable")
        return _parse_profile_config(stream.read())


def _parse_profile_config(payload: bytes, *, _read_budget=None) -> dict:
    """Apply the installed selector decoding/validation to already owned bytes."""
    if _read_budget is not None:
        from .mobile_runs_selector import _charge_toml

        _charge_toml(payload, _read_budget)
    raw_config = tomllib.loads(payload.decode("utf-8"))
    if _read_budget is not None:
        _read_budget.value(raw_config, text_copies=2)
        _read_budget.container(len(_ProfileSelectors.model_fields))
        for name, definition in _ProfileSelectors.model_fields.items():
            if name not in raw_config:
                if definition.default_factory is not dict:
                    raise ValueError("mobile_selector_default_unproved")
                _read_budget.value(name, text_copies=2)
                _read_budget.container()  # Native missing-field dictionary.
                _read_budget.container()  # Its later model_dump clone.
    if DISCOVERY_CONTEXT_KEY in raw_config:
        raise ValueError("reserved_context_key")
    parsed = _ProfileSelectors.model_validate(raw_config)
    if _read_budget is not None:
        _read_budget.value(raw_config, text_copies=2)
    return parsed.model_dump()


def discover(
    config_paths: tuple[Path, ...],
    *,
    selections: DiscoverySelections | None = None,
    _read_budget=None,
    _custody=None,
) -> Inventory:
    """Read only explicitly selected TOML sources and canonical app-owned roots.

    Empty selection means the canonical effective config, never fallback creation.
    Config parse failures produce no guessed profile/database targets. Installed
    adapters may extend declarations without importing optional engines here.
    """
    from .mobile_preview_budget import current

    native = current()
    if native is not None:
        if _read_budget is not native.read_budget:
            raise ValueError("mobile_preview_budget_changed")
        if _custody is None:
            _custody = native.custody
        _read_budget.reserve(4096 + 1024 * len(config_paths))
    if selections is None:
        selections = DiscoverySelections()
    if type(selections) is not DiscoverySelections:
        raise ValueError("invalid_discovery_selections")
    items: list[StorageItem] = []
    from .recovered_media import recovery_adapters

    adapters = registered()
    if not any(adapter.owner_id == "recovered.media" for adapter in adapters):
        adapters += recovery_adapters()
    selected_roots: set[Path] = set()
    discovered_profiles = []
    mobile_controls: dict[int, StorageItem] = {}
    for selected in config_paths or (profile_paths.effective_config_path(),):
        selected = profile_paths.lexical_path(selected)
        profile_id = hashlib.sha256(str(selected).encode()).hexdigest()[:24]
        prefix = "profile:" + profile_id
        context = DiscoveryContext(selected, profile_id, selections)
        config_id = storage_logical_id(context, "config")
        profile_start = len(items)
        item = _source_item("config", config_id, selected, required=True)
        items.append(item)
        try:
            config = read_profile_config(
                selected, _read_budget=_read_budget, _custody=_custody
            )
            config[DISCOVERY_CONTEXT_KEY] = context
            root = profile_paths.user_data_dir(config)
            selected_roots.add(root)
            declared = [item]
            for owner, key, _, _ in profile_paths.DATABASE_PATHS:
                path = profile_paths.database_path(config, key)
                declared.append(
                    _source_item(
                        owner,
                        storage_logical_id(context, owner),
                        path,
                        (config_id,),
                        required=True,
                    )
                )
            # Workflow authoring has no qualified backup adapter. Its default
            # file is caught by the child census; custom locations need an
            # explicit unsupported declaration so Complete cannot omit them.
            workflow_path = profile_paths.setting(
                config, "database", "workflows_db_path"
            )
            if workflow_path:
                if not isinstance(workflow_path, str):
                    raise ValueError("invalid_config_path")
                declared.append(
                    _source_item(
                        "workflows.local",
                        storage_logical_id(context, "workflows.local"),
                        profile_paths.lexical_path(workflow_path),
                        (config_id,),
                    )
                )
            # Resolvers/reference discovery not yet qualified for this source.
            declared.extend(
                StorageItem(
                    owner,
                    storage_logical_id(context, owner, "unresolved"),
                    None,
                    "unsupported",
                    (config_id,),
                )
                for owner in UNRESOLVED_OWNERS
            )
            for section, key, owner in (
                ("notes", "sync_directory", "external.notes"),
                ("console", "workspace_root", "external.workspace"),
                ("llm_management", "model_download_dir", "external.models"),
            ):
                raw = profile_paths.setting(config, section, key)
                if raw:
                    if not isinstance(raw, str):
                        raise ValueError("invalid_config_path")
                    declared.append(
                        StorageItem(
                            owner,
                            storage_logical_id(context, owner),
                            profile_paths.lexical_path(raw),
                            "intentionally_excluded",
                            (),
                        )
                    )
            declared.append(
                StorageItem(
                    "server.data",
                    storage_logical_id(context, "server.data"),
                    None,
                    "intentionally_excluded",
                    (),
                )
            )
            for adapter in adapters:
                if _read_budget is not None:
                    # dict(config) is a shallow adapter-local copy; values keep
                    # their original parsed representation.
                    _read_budget.container(len(config))
                    _read_budget.container(len(declared))
                extras = adapter.discover(dict(config))
                for extra in extras:
                    if extra.owner != adapter.owner_id or extra.deletion_validated:
                        # Until a qualified tombstone validator is installed there
                        # is no validated-deletion producer in this subsystem.
                        raise ValueError("invalid_owner_evidence")
                declared = [
                    entry for entry in declared if entry.owner != adapter.owner_id
                ]
                declared.extend(extras)
            for leaf, owner in (
                (profile_paths.LLAMACPP_RUNTIME_DIRECTORY, "llamacpp.runtimes"),
                (
                    profile_paths.LLAMACPP_ASSOCIATIONS_DIRECTORY,
                    "llamacpp.associations",
                ),
                (
                    profile_paths.LLAMACPP_COMPARISONS_DIRECTORY,
                    "llamacpp.comparisons",
                ),
            ):
                directory = root / leaf
                if not os.path.lexists(directory):
                    continue
                posture = directory.lstat()
                private = (
                    os.name == "posix"
                    and stat.S_ISDIR(posture.st_mode)
                    and posture.st_uid == os.geteuid()
                    and not posture.st_mode & 0o077
                )
                declared.append(
                    StorageItem(
                        owner,
                        storage_logical_id(context, owner),
                        directory,
                        "intentionally_excluded" if private else "unavailable",
                        (config_id,),
                    )
                )
            mobile_declared = any(
                adapter.owner_id == "db.agent_runs" for adapter in adapters
            ) and not any(path.is_symlink() for path in (root, *root.parents))
            if mobile_declared:
                from .mobile_consolidation import mobile_inventory

                existing_ids = {item.logical_id for item in declared}
                for item in mobile_inventory(config, _read_budget=_read_budget):
                    if item.logical_id not in existing_ids:
                        declared.append(item)
                        if (
                            item.owner == "recovery.control"
                            and item.status == "intentionally_excluded"
                        ):
                            mobile_controls[id(item)] = item
            declared.extend(_sqlite_sidecars(declared, adapters))
            declared.extend(_planned_output_exclusion(context, declared, root))
            items[profile_start:] = declared
            known = {entry.path for entry in declared if entry.path is not None}
            # The legacy subtree is enumerated by its exact mobile declarations.
            if mobile_declared:
                known.add(profile_paths.legacy_mobile_dir(config))
            discovered_profiles.append((context, config, root, prefix, known))
        except (tomllib.TOMLDecodeError, UnicodeError):
            items.append(
                StorageItem(
                    "config",
                    storage_logical_id(context, "config", "parse_failure"),
                    None,
                    "unavailable",
                    (config_id,),
                )
            )
        except (_TraceReadLimit, HelperTimeoutError):
            # A slow computer says nothing about the profile (TASK-49520).
            raise
        except (OSError, ValueError, TypeError, RuntimeError):
            items.append(
                StorageItem(
                    "config",
                    storage_logical_id(context, "config", "discovery_failure"),
                    None,
                    "unavailable",
                    (config_id,),
                )
            )
    from tldw_chatbook.MCP.recovery_activation import inventory_container

    if selections.external_roots:
        from .recovery_files import _RawDeclaration

        private_paths = {
            str(path).casefold()
            for root in selected_roots
            for path in profile_paths.local_server_private_roots(root)
        }
        for _, config, _, _, known in discovered_profiles:
            for selected_external in selections.external_roots:
                external = profile_paths.lexical_path(selected_external)
                if any(
                    str(path).casefold() in private_paths
                    for path in (external, *external.parents)
                ):
                    continue
                try:
                    entries = _RawDeclaration("external.files")._tree(
                        config,
                        external,
                        external=True,
                        prune=lambda relative, root=external: (
                            str(root / relative).casefold() in private_paths
                        ),
                    )
                except (OSError, ValueError, RuntimeError):
                    items.append(
                        StorageItem(
                            "external.files",
                            "external:unavailable:"
                            + hashlib.sha256(str(external).encode()).hexdigest(),
                            None,
                            "unavailable",
                            (),
                        )
                    )
                    continue
                entries = tuple(
                    item
                    for item in entries
                    if str(item.path).casefold() not in private_paths
                )
                known.update(item.path for item in entries if item.path is not None)
                items.extend(entries)
    for context, _, root, prefix, known in discovered_profiles:
        try:
            known.update(inventory_container(context, root))
            items.extend(_unknown_children(root, known, prefix))
        except (OSError, ValueError, RuntimeError):
            items.append(
                StorageItem(
                    "unknown",
                    prefix + ":discovery_failure",
                    None,
                    "unavailable",
                    (),
                )
            )
    # Known default namespaces only, never custom config parents or the home
    # tree. Unselected historical directories require a config locator/review.
    items.extend(
        _unknown_children(
            profile_paths.default_base_data_dir(), selected_roots, "profiles"
        )
    )
    items.extend(_fixed_control_exclusion(_budget=_read_budget, _custody=_custody))
    items.extend(_service_control_exclusion(_budget=_read_budget, _custody=_custody))
    items.extend(
        _unknown_children(
            profile_paths.default_config_path().parent,
            {entry.path for entry in items if entry.path is not None},
            "shared_config",
        )
    )
    # Same logical owner selected in multiple profiles can share verified bytes.
    # Cross-owner aliases require an installed explicit shared-group declaration.
    aliases: dict[tuple[str, tuple[int, int]], list[int]] = {}
    for index, entry in enumerate(items):
        if (
            entry.path is not None
            and entry.owner != "sqlite.transient"
            # Native claim creation must not add payload-sharing scope.
            and mobile_controls.get(id(entry)) is not entry
            and entry.shared_group is None
            and entry.status
            not in {
                "unavailable",
                "missing_required",
            }
        ):
            try:
                aliases.setdefault((entry.owner, _identity(entry.path)), []).append(
                    index
                )
            except (OSError, RuntimeError):
                pass
    for (owner, _), indexes in aliases.items():
        if len(indexes) > 1 and owner != "unknown":
            group = (
                "shared:"
                + hashlib.sha256(
                    "\0".join(sorted(items[i].logical_id for i in indexes)).encode()
                ).hexdigest()[:24]
            )
            for index in indexes:
                items[index] = replace(items[index], shared_group=group)
    from .config_adapter import _ChatbookRegistry

    items = _ChatbookRegistry.shared_dependencies(tuple(items))
    items, cohort_issues = _merge_chachanotes_cohort(items)
    items, tts_issues = _merge_chachanotes_cohort(items, cohort="tts")
    cohort_issues = (*cohort_issues, *tts_issues)
    result = classify_entries(tuple(items))
    issues = set(result.issues) | set(cohort_issues)
    if any(":legacy-mobile-issue-" in item.logical_id for item in items):
        # Unlike ordinary unavailable optional owners, legacy content may never
        # disappear through allow_partial capture. A fresh complete review is required.
        issues.add("mobile_review_required")
    if any(item.logical_id.endswith(":parse_failure") for item in items):
        issues.add("config_parse_failure")
    if any(item.logical_id.endswith(":discovery_failure") for item in items):
        issues.add("config_discovery_failure")
    if selections.data_groups is not None:
        from .group_selection import select_inventory

        result = select_inventory(
            replace(
                result,
                complete=result.complete and not issues,
                issues=tuple(sorted(issues)),
            ),
            selections.data_groups,
        )
        issues = set(result.issues)
    # After group selection: an unselected Tools group excludes the marker, so
    # live plugin writers never block a backup that leaves plugins out.
    if any(
        item.owner == "plugins"
        and item.logical_id.endswith(":writers_active")
        and item.status == "unavailable"
        for item in result.items
    ):
        issues.add("plugin_writers_active")
    # TASK-40134: likewise, a first link in flight refuses Personal Context by name.
    if any(
        item.owner == "personal_context.repository"
        and item.logical_id.endswith(":first_link")
        and item.status == "unavailable"
        for item in result.items
    ):
        issues.add("personal_context_first_link_in_progress")
    return replace(
        result,
        complete=result.complete and not issues,
        issues=tuple(sorted(issues)),
        scope_digest=_selection_scope_digest(result.scope_digest, selections),
    )


def _selection_scope_digest(scope_digest, selections):
    """Bind native coverage choices to the classified declaration digest."""
    return hashlib.sha256(
        json.dumps(
            (
                scope_digest,
                tuple(
                    str(profile_paths.lexical_path(p))
                    for p in selections.external_roots
                ),
                selections.model_ids,
                selections.temporary_media,
                selections.diagnostics,
                str(profile_paths.lexical_path(selections.planned_output_root))
                if selections.planned_output_root
                else None,
            ),
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def _merge_chachanotes_cohort(
    items: tuple[StorageItem, ...],
    *,
    cohort: str = "chachanotes",
) -> tuple[tuple[StorageItem, ...], tuple[str, ...]]:
    """Merge only installed shared declarations after checking original groups.

    Stable final logical IDs name each group. Physical identity is fresh proof,
    never part of the durable scope label. A mismatching original declaration is
    refused before any rewrite can hide it by splitting into different groups.
    """
    cohorts = {
        "chachanotes": {
            "db.chachanotes.primary",
            "study.local",
            "quiz.local",
            "notes.sync_bindings",
            "chat.attachments",
        },
        "tts": {"tts.profile_store", "tts.references"},
    }
    owners = cohorts[cohort]
    original = {}
    physical = {}
    try:
        for item in items:
            if item.shared_group and item.path is not None:
                original.setdefault(item.shared_group, set()).add(_identity(item.path))
        if any(len(identities) != 1 for identities in original.values()):
            return items, ("shared_identity_mismatch",)
        for index, item in enumerate(items):
            if item.logical_id.endswith(":legacy-mobile"):
                continue
            if item.owner not in owners or item.status != "included":
                continue
            if item.owner == "db.chachanotes.primary" and item.shared_group is None:
                # Unqualified default census rows are not installed declarations.
                continue
            parts = item.logical_id.split(":")
            if (
                len(parts) != 3
                or parts[0] != "profile"
                or parts[2] != item.owner
                or not parts[1]
            ):
                return items, ("invalid_shared_declaration",)
            expected = "shared:" + cohort + ":profile:" + parts[1]
            if item.shared_group != expected or item.path is None:
                return items, ("invalid_shared_declaration",)
            physical.setdefault(_identity(item.path), []).append(index)
    except (OSError, RuntimeError):
        return items, ("shared_identity_unavailable",)
    result = list(items)
    for indexes in physical.values():
        label = (
            "shared:"
            + cohort
            + ":"
            + hashlib.sha256(
                "\0".join(sorted(items[i].logical_id for i in indexes)).encode()
            ).hexdigest()[:24]
        )
        for index in indexes:
            result[index] = replace(items[index], shared_group=label)
    return tuple(result), ()
