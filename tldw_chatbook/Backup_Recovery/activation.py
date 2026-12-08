"""Local per-owner review requirements for restored generations (ADR-126)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from tldw_chatbook.Utils.platform_files import os

from . import bootstrap
from .admission import Admission
from .bootstrap import _read
from .native_files import create_private_directory, flush_directory, pinned_directory
from .native_platform import flush_file
from .profile_paths import lexical_path
from .qualification import qualified_for

if TYPE_CHECKING:
    from .storage_admission import StorageLease


def bind_activation(
    bootstrap_root: Path,
    operation_id: str,
    config_selector: Path,
    generation: str,
    owners: tuple[str, ...],
    *,
    session=None,
    plan=None,
) -> Path:
    """Associate local requirements under live matching maintenance and pending intent.

    Success proves paired durability only. The executor still owns installed
    validation, journal progression and fence completion.

    Initial profiles inherit the complete affected pending footprint, excluding
    guards held only by maintenance. For narrower multi-profile isolation, the
    executor must register separate affected scopes/pending records. Existing
    profiles retain their enrolled sources; a checked replacement plan may add
    only its verified per-selector publication destinations.
    """
    from .control_records import _bind_activation

    return _bind_activation(
        bootstrap_root, operation_id, config_selector, generation, owners, session, plan
    )


_STOCK_STARTUP_PERMISSION = bootstrap.startup_permission
_STOCK_STARTUP_FROM_RECORDS = bootstrap._startup_permission_from_records
_STOCK_RECORDS = bootstrap._records
_STOCK_CONTROL_RECORDS = bootstrap._control_records
_STOCK_REGISTRY = bootstrap._registry


def _control_readers_stock() -> bool:
    """True when bootstrap control/registry readers are unmodified stock functions."""
    return (
        bootstrap.startup_permission is _STOCK_STARTUP_PERMISSION
        and bootstrap._startup_permission_from_records is _STOCK_STARTUP_FROM_RECORDS
        and bootstrap._records is _STOCK_RECORDS
        and bootstrap._control_records is _STOCK_CONTROL_RECORDS
        and bootstrap._registry is _STOCK_REGISTRY
    )


def _activation_permission_with_records(
    owner: str,
    selected: Path,
    profiles: list[dict],
    associations: list[dict],
    registry: dict | None,
    *,
    namespaces: tuple[str, ...] | None = None,
    ordinary_only: bool = False,
) -> bool:
    """Evaluate one owner's activation permission from already-read records.

    Callers must supply ``profiles``/``associations``/``registry`` from a single
    fresh read made inside the current call; never pass cached or cross-call
    records (ADR-126 gates look now).
    """
    names = set()
    if namespaces is not None:
        names.update(Admission._names(namespaces))
        if registry is None or not names <= registry.keys():
            return False
    selected_profile = next(
        (p for p in profiles if p["selector"] == str(selected)), None
    )
    if selected_profile:
        names.update(selected_profile["namespaces"])
    candidates = {
        record["selector"]
        for record in profiles + associations
        if record["selector"] == str(selected)
        or names.intersection(record.get("activation", {}).get("namespaces", []))
        or any(
            bootstrap._overlap(selected, Path(p)) for p in record.get("roots", [])
        )
    }
    seen = {}
    for selector in candidates:
        profile = next((p for p in profiles if p["selector"] == selector), None)
        association = next(
            (a for a in associations if a["selector"] == selector), None
        )
        witness = profile.get("activation") if profile else None
        if witness is None and association is None:
            continue
        if ordinary_only:
            return False
        if association is None or witness != association["activation"]:
            return False
        if registry is None or any(
            n not in registry for n in witness["namespaces"]
        ):
            return False
        roots = sorted(
            {p for n in witness["namespaces"] for p in registry[n]["roots"]}
        )
        if roots != profile["roots"]:
            return False
        for namespace in witness["namespaces"]:
            if namespace in seen and not bootstrap._same_activation_generation(
                seen[namespace], witness
            ):
                return False
            seen[namespace] = witness
        store = ActivationStore(Path(witness["store_root"]))
        with (
            _private(store.root),
            _private(store._generation(witness["generation"])) as parent,
        ):
            if (
                store._required(parent, witness["generation"]).owners
                != witness["owners"]
            ):
                return False
        if not store.allowed(witness["generation"], owner):
            return False
    return True


def activation_permission(
    owner: str,
    *,
    config_selector: Path | None = None,
    bootstrap_root: Path | None = None,
    namespaces: tuple[str, ...] | None = None,
    ordinary_only: bool = False,
) -> bool:
    """Read paired history before config fingerprint fallback, without repair.

    Consumers supply their actual admitted namespaces from the retained storage
    admission hold, not UI or archive labels. With ``namespaces=None`` this checks
    only the selected profile and overlapping recorded roots; it cannot infer a
    separate shared store used by an unbound selector. Such consumers must pass
    the namespace group actually held by their storage admission.
    Intact ordinary authority with neither witness retains legacy behavior; loss
    of every independent local history record is outside this local guarantee.
    """
    try:
        _identifier(owner)
        selected = lexical_path(config_selector or bootstrap.effective_config_path())
        root = lexical_path(bootstrap_root or bootstrap.default_bootstrap_root())
        if _control_readers_stock():
            pending, profiles, associations = bootstrap._control_records(root)
            registry = bootstrap._registry(root)
            if not bootstrap._startup_permission_from_records(
                selected, root, pending, profiles, registry
            )[0]:
                return False
        else:
            if not bootstrap.startup_permission(selected, root)[0]:
                return False
            _, profiles, associations = bootstrap._control_records(root)
            registry = bootstrap._registry(root)
        return _activation_permission_with_records(
            owner,
            selected,
            profiles,
            associations,
            registry,
            namespaces=namespaces,
            ordinary_only=ordinary_only,
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError):
        return False


def _source_scope_admitted_with_records(
    root: Path,
    names: tuple[str, ...],
    path: Path,
    profiles: list[dict],
    associations: list[dict],
    read_registry: Callable[[], dict | None] | None = None,
) -> bool:
    """Evaluate restored shared-source admission from already-read records.

    ``read_registry`` is consulted only when restored namespaces are uncovered;
    it defaults to a fresh ``bootstrap._registry(root)`` read. Callers must not
    supply records or a registry reader that outlive the current call.
    """
    restored = {
        name
        for record in profiles + associations
        for name in record.get("activation", {}).get("namespaces", [])
    }
    uncovered = restored - set(names)
    if not uncovered:
        return True
    registry = (
        read_registry() if read_registry is not None else bootstrap._registry(root)
    )
    if registry is None or not uncovered <= registry.keys():
        return False
    selected = lexical_path(path)
    resolved = selected.resolve()
    try:
        info = os.stat(selected)
        inode = bootstrap.inode_token(info)
    except FileNotFoundError:
        inode = None
    for name in uncovered:
        entry = registry[name]
        if inode is not None and inode in bootstrap.identity_view(entry["historical"]):
            return False
        paths = entry["roots"] + [
            token[5:] for token in entry["historical"] if token.startswith("path:")
        ]
        if any(
            bootstrap._overlap(candidate, registered)
            for candidate in (selected, resolved)
            for p in paths
            for registered in (Path(p), Path(p).resolve())
        ):
            return False
    return True


def _source_scope_admitted(root: Path, names: tuple[str, ...], path: Path) -> bool:
    """Refuse restored shared sources outside the actual native admitted group.

    Ordinary capture can register sources without enrolling a restored profile;
    those historical source registrations alone never disable legacy execution.
    """
    _, profiles, associations = bootstrap._control_records(root)
    return _source_scope_admitted_with_records(
        root, names, path, profiles, associations
    )


@dataclass(slots=True)
class _RootSnapshot:
    """One fresh read of a bootstrap root's control evidence for a single call.

    Never stored beyond the ``_check_execution_scopes`` call that created it.
    """

    root: Path
    pending: list[dict]
    profiles: list[dict]
    associations: list[dict]
    registry_read: bool = False
    registry_value: dict | None = None
    startup_allowed: bool | None = None

    def registry(self) -> dict | None:
        """Read the registry at most once for this snapshot."""
        if not self.registry_read:
            self.registry_value = bootstrap._registry(self.root)
            self.registry_read = True
        return self.registry_value


def _check_execution_scopes(
    checks: Sequence[tuple[tuple[str, ...], Path | None, StorageLease]],
    *,
    selected: Path | None = None,
) -> bool:
    """Validate one call's retained execution scopes with one fresh read per root.

    Equivalent to, or stricter than, entering
    ``execution_scope(owners, path, retained=lease)`` for each check in order:
    one config selector is captured for the whole call, so a selector change
    between checks refuses. ``_control_records`` and ``_registry`` are read at
    most once per distinct bootstrap root within this single call. No result is
    kept across calls and no observation window is introduced.

    Args:
        checks: ``(owners, path, retained_lease)`` triples, all leases live.
        selected: Optional config selector captured at entry by the caller;
            defaults to ``bootstrap.effective_config_path()``.

    Returns:
        True only when every check is admitted; False on any refusal or on the
        same exceptions ``execution_scope`` treats as refusal.
    """
    from .storage_admission import StorageLease

    try:
        if selected is None:
            selected = bootstrap.effective_config_path()
        selected_lexical = lexical_path(selected)
        snapshots: dict[Path, _RootSnapshot] = {}
        verified_owners: set[tuple[Path, tuple[str, ...] | None, str]] = set()
        for owners, path, lease in checks:
            owners = tuple(owners)
            if type(lease) is not StorageLease:
                raise ValueError("execution_lease_invalid")
            root, names = lease.execution_context(path)
            if selected != bootstrap.effective_config_path():
                return False
            if path is None and not owners:
                continue
            root_key = lexical_path(root)
            snap = snapshots.get(root_key)
            if snap is None:
                pending, profiles, associations = bootstrap._control_records(root_key)
                snap = _RootSnapshot(root_key, pending, profiles, associations)
                snapshots[root_key] = snap
            if path is not None and not _source_scope_admitted_with_records(
                root_key,
                names or (),
                path,
                snap.profiles,
                snap.associations,
                snap.registry,
            ):
                return False
            if not owners:
                continue
            for owner in owners:
                _identifier(owner)
            registry = snap.registry()
            if snap.startup_allowed is None:
                snap.startup_allowed = bootstrap._startup_permission_from_records(
                    selected_lexical, root_key, snap.pending, snap.profiles, registry
                )[0]
            if not snap.startup_allowed:
                return False
            for owner in owners:
                # The result depends only on (owner, selector, snapshot, names);
                # the selector is fixed for this call and the snapshot per root.
                owner_key = (root_key, names, owner)
                if owner_key in verified_owners:
                    continue
                if not _activation_permission_with_records(
                    owner,
                    selected_lexical,
                    snap.profiles,
                    snap.associations,
                    registry,
                    namespaces=names,
                    ordinary_only=names is None,
                ):
                    return False
                verified_owners.add(owner_key)
        return True
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError):
        return False


@contextmanager
def execution_scope(
    owners: tuple[str, ...], path: Path | None = None, *, retained=None
):
    """Keep actual storage admission through an accepted execution effect.

    A false result permits local inspection only. Callers retain this context
    inside the real worker/child, not around a cancellable offload waiter.
    """
    from .storage_admission import StorageLease, acquire_storage

    lease = None
    allowed = False
    try:
        selected = bootstrap.effective_config_path()
        lease = acquire_storage(path) if retained is None else retained
        if type(lease) is not StorageLease:
            raise ValueError("execution_lease_invalid")
        if _execution_scope_readers_stock():
            allowed = _check_execution_scopes(
                ((owners, path, lease),), selected=selected
            )
        else:
            root, names = lease.execution_context(path)
            allowed = (
                selected == bootstrap.effective_config_path()
                and (path is None or _source_scope_admitted(root, names or (), path))
                and all(
                    activation_permission(
                        owner,
                        config_selector=selected,
                        bootstrap_root=root,
                        namespaces=names,
                        ordinary_only=names is None,
                    )
                    for owner in owners
                )
            )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError):
        allowed = False
    try:
        yield allowed
    finally:
        if lease is not None and retained is None:
            lease.close()


_STOCK_SOURCE_SCOPE_ADMITTED = _source_scope_admitted
_STOCK_ACTIVATION_PERMISSION = activation_permission
_STOCK_EXECUTION_SCOPE = execution_scope


def _execution_scope_readers_stock() -> bool:
    """True when execution_scope's underlying readers are unmodified stock functions."""
    return (
        _control_readers_stock()
        and _source_scope_admitted is _STOCK_SOURCE_SCOPE_ADMITTED
        and activation_permission is _STOCK_ACTIVATION_PERMISSION
    )


def execution_allowed(owners: tuple[str, ...], path: Path | None = None) -> bool:
    """Check before queueing; the eventual worker must retain its own scope."""
    with execution_scope(owners, path) as allowed:
        return allowed


class _Requirement(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    version: int = Field(ge=1, le=1)
    generation: str
    owners: list[str] = Field(min_length=1, max_length=4096)


class _Approval(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    version: int = Field(ge=1, le=1)
    generation: str
    owner: str


def _identifier(value: str) -> str:
    if type(value) is not str or not 0 < len(value) <= 256 or "\0" in value:
        raise ValueError("activation_identifier_invalid")
    return value


def _key(value: str) -> str:
    return hashlib.sha256(_identifier(value).encode("utf-8")).hexdigest()


@contextmanager
def _private(root: Path):
    from .mobile_preview_budget import current, path_cost

    scope = current()
    if scope is not None:
        scope.read_budget.reserve(1024 + path_cost(root))
    with pinned_directory(root, _custody=scope.custody if scope else None) as parent:
        info = os.fstat(parent)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("activation_root_unsafe")
        yield parent


def _write(parent: int, name: str, record: BaseModel) -> None:
    data = record.model_dump_json().encode("utf-8")
    if len(data) > 1048576:
        raise ValueError("activation_record_too_large")
    Admission._write_new_record(parent, name, data)
    flush_directory(parent)


def _flush_existing(parent: int, name: str, expected: BaseModel) -> None:
    """A complete earlier write may still have failed its durability barrier."""
    before = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if type(expected).model_validate(_read(parent, name)) != expected:
        raise ValueError("activation_record_changed")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    try:
        info = os.fstat(fd)
        if (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size) != (
            info.st_dev,
            info.st_ino,
            info.st_mtime_ns,
            info.st_size,
        ):
            raise ValueError("activation_record_changed")
        flush_file(fd)
        flush_directory(parent)
    finally:
        os.close(fd)


class ActivationStore:
    """Durable local requirements; construction and permission reads never write.

    The restore executor supplies a fresh generation and a private control root
    outside restored payloads. Existing local review owners call ``approve``;
    archive metadata and presentation reports must never call that method.
    Immutable requirements prevent later calls from dropping unreviewed owners.
    An interrupted initial write is retained as unavailable state, not repaired.
    """

    def __init__(self, root: Path):
        self.root = lexical_path(root)

    def _generation(self, generation: str) -> Path:
        return self.root / ("generation-" + _key(generation))

    def _required(self, parent: int, generation: str) -> _Requirement:
        from .mobile_preview_budget import current

        raw = _read(parent, "required.json")
        scope = current()
        if scope is not None:
            scope.read_budget.value(raw, text_copies=2)
        record = _Requirement.model_validate(raw)
        if record.generation != generation or record.owners != sorted(
            set(record.owners)
        ):
            raise ValueError("activation_requirements_invalid")
        for owner in record.owners:
            _identifier(owner)
        return record

    def require(self, generation: str, owners: tuple[str, ...]) -> None:
        """Durably require each owner, preserving reviews on an identical retry."""
        directory = self._generation(generation)
        if type(owners) is not tuple or not owners or len(owners) > 4096:
            raise ValueError("activation_owners_invalid")
        names = sorted({_identifier(owner) for owner in owners})
        record = _Requirement(version=1, generation=generation, owners=names)
        existing = self.root if self.root.exists() else self.root.parent
        allowed, reason = qualified_for("admission", existing)
        if not allowed:
            raise ValueError(reason)
        try:
            create_private_directory(self.root)
        except FileExistsError:
            pass
        with _private(self.root) as root:
            try:
                create_private_directory(directory)
                created = True
            except FileExistsError:
                created = False
            with _private(directory) as parent:
                if created:
                    _write(parent, "required.json", record)
                else:
                    previous = self._required(parent, generation)
                    if previous != record:
                        raise ValueError("activation_requirements_changed")
                    _flush_existing(parent, "required.json", record)
            flush_directory(root)
        with pinned_directory(self.root.parent) as parent:
            flush_directory(parent)

    def approve(self, generation: str, owner: str) -> None:
        """Record only the caller's explicitly reviewed owner for this generation."""
        name = "approved-" + _key(owner) + ".json"
        directory = self._generation(generation)
        try:
            with _private(self.root) as root, _private(directory) as parent:
                required = self._required(parent, generation)
                if owner not in required.owners:
                    raise ValueError("activation_owner_unknown")
                record = _Approval(version=1, generation=generation, owner=owner)
                try:
                    _write(parent, name, record)
                except FileExistsError:
                    previous = _Approval.model_validate(_read(parent, name))
                    if previous != record:
                        raise ValueError("activation_approval_invalid")
                    _flush_existing(parent, name, record)
                flush_directory(root)
        except (OSError, ValueError, RuntimeError):
            raise ValueError("activation_review_unavailable") from None

    def allowed(self, generation: str, owner: str) -> bool:
        """Return false for absent, malformed, unsafe or differently bound state."""
        try:
            name = "approved-" + _key(owner) + ".json"
            with _private(self.root), _private(self._generation(generation)) as parent:
                required = self._required(parent, generation)
                if owner not in required.owners:
                    return False
                record = _Approval.model_validate(_read(parent, name))
                return record.generation == generation and record.owner == owner
        except (OSError, ValueError, RuntimeError):
            return False


def replacement_installation_id() -> str | None:
    """Return the verified replacement installation, preserving the public seam."""
    identity = replacement_data_identity()
    return identity[0] if identity is not None else None


def replacement_data_identity() -> tuple[str, str] | None:
    """Read a committed replacement identity before ordinary config composition.

    Missing ordinary history retains legacy behavior. Any surviving restored pair
    requires its real journal and activation records; no service or config import.
    """
    from .journal import Journal, _evidence_digest, _Prepared

    selector = lexical_path(bootstrap.effective_config_path())
    root = bootstrap.default_bootstrap_root()
    allowed, reason = bootstrap.startup_permission(selector, root)
    if not allowed:
        raise bootstrap.RecoveryRequired(reason)
    _, profiles, associations = bootstrap._control_records(root)
    profile = next((row for row in profiles if row["selector"] == str(selector)), None)
    association = next(
        (row for row in associations if row["selector"] == str(selector)), None
    )
    witness = profile.get("activation") if profile else None
    if witness is None and association is None:
        return None
    if witness is None or association is None or association["activation"] != witness:
        raise bootstrap.RecoveryRequired("replacement_identity_unverified")
    control = Path(witness["store_root"]).parent
    operation = witness["operation_id"]
    if not (control / ("operation-" + bootstrap._key(operation))).is_dir():
        raise bootstrap.RecoveryRequired("replacement_identity_unverified")
    journal = Journal(control, operation)
    with journal._locked(exclusive=False) as parent:
        rows = journal._records(parent)
    if not rows or rows[-1].event not in {"committed", "rolled_back"}:
        raise bootstrap.RecoveryRequired("replacement_identity_unverified")
    prepared = _Prepared.model_validate(
        next(row.evidence for row in rows if row.event == "prepared")
    )
    if rows[-1].event == "rolled_back":
        return (
            _rollback_installation_id(selector, root, witness, profiles, rows, prepared),
            witness["generation"],
        )
    if prepared.isolated_profiles:
        # Explicit isolated launch selects its verified identity before this call.
        raise bootstrap.RecoveryRequired("isolated_profile_selector_required")
    if not prepared.replacement_profiles:
        if prepared.mode == "replace":
            raise bootstrap.RecoveryRequired("replacement_identity_unverified")
        return None
    expected = next(
        (row for row in prepared.replacement_profiles if row.config == str(selector)),
        None,
    )
    event = next((row for row in rows if row.event == "activation_recorded"), None)
    binding = bootstrap._binding(selector, profiles, bootstrap._registry(root))
    if (
        expected is None
        or binding is None
        or event is None
        or prepared.publication.bootstrap_root != str(root)
        or prepared.generation != witness["generation"]
        or witness["namespaces"] != binding["namespaces"]
        or not set(witness["namespaces"]) <= set(prepared.publication.namespaces)
        or str(selector) not in event.evidence["selectors"]
        or event.evidence["owners"] != witness["owners"]
        or rows[-1].evidence["activation_digest"] != _evidence_digest(event.evidence)
    ):
        raise bootstrap.RecoveryRequired("replacement_identity_unverified")
    store = ActivationStore(Path(witness["store_root"]))
    with _private(store._generation(prepared.generation)) as parent:
        if store._required(parent, prepared.generation).owners != witness["owners"]:
            raise bootstrap.RecoveryRequired("replacement_identity_unverified")
    return expected.installation_id, witness["generation"]


def _rollback_installation_id(selector, root, witness, profiles, rows, prepared):
    """Consume only the actual durable rollback terminal and fresh activation pair."""
    from .journal import _evidence_digest

    started = next(row for row in rows if row.event == "rollback_started")
    activation = next(
        row for row in reversed(rows) if row.event == "rollback_activation_recorded"
    )
    entry = next(
        (row for row in started.evidence["profiles"] if row["config"] == str(selector)),
        None,
    )
    binding = bootstrap._binding(selector, profiles, bootstrap._registry(root))
    if (
        entry is None
        or binding is None
        or prepared.publication.bootstrap_root != str(root)
        or witness["generation"] != started.evidence["generation"]
        or rows[-1].evidence["activation_digest"]
        != _evidence_digest(activation.evidence)
        or witness["namespaces"] != binding["namespaces"]
        or not set(witness["namespaces"]) <= set(prepared.publication.namespaces)
        or str(selector) not in activation.evidence["selectors"]
        or activation.evidence["owners"] != witness["owners"]
    ):
        raise bootstrap.RecoveryRequired("rollback_identity_unverified")
    store = ActivationStore(Path(witness["store_root"]))
    with _private(store._generation(witness["generation"])) as parent:
        if store._required(parent, witness["generation"]).owners != witness["owners"]:
            raise bootstrap.RecoveryRequired("rollback_identity_unverified")
    return entry["installation_id"]
