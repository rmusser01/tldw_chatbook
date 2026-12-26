"""Stable, cooperative cross-process admission outside managed data (ADR-126).

An admitted owner keeps its normal context until all connections/transactions are
retired. Cross-owner work declares its complete namespace set up front. Nested
admission is forbidden: retirement must never acquire another admission hold.
Legacy instance locks and arbitrary external editors do not implement this protocol.
"""

from __future__ import annotations

import hashlib
import math
import stat
import sys
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import ContextManager, Iterator

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tldw_chatbook.Utils.platform_files import fcntl, os

from . import bootstrap, native_files
from .native_files import create_private_directory, flush_directory, pinned_directory
from .native_platform import flush_file
from .qualification import _qualified_identity, native_identity, qualified_for


class AdmissionError(RuntimeError):
    """Sanitized refusal; callers retain drafts and drain normally."""


class AdmissionTimeout(AdmissionError):
    pass


class AdmissionCancelled(AdmissionError):
    pass


class _Entry(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    roots: list[str]
    historical: list[str] = Field(default_factory=list)
    pending: str | None = None
    proposed: list[str] = Field(default_factory=list)


class _Registry(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    version: int
    entries: dict[str, _Entry] = Field(default_factory=dict)


class _WriteIntent(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    version: int
    write_id: str
    before: _Registry | None
    after: _Registry


_REGISTRY_LIMIT = 1048576
_INTENT_LIMIT = 2 * _REGISTRY_LIMIT + 65536
_INTENT_NAME = "registry.pending.json"
_LOCK_POLL_INTERVAL_SECONDS = 0.01
_local = threading.local()


def _deleted_file_roots(
    registry: _Registry, *, _read_budget=None, _custody=None
) -> set[Path]:
    """TASK-42115's deleted file roots over a settled registry, else none.

    While any remap is pending or proposed, every missing root stays strict.
    """
    from .effective_roots import deleted_file_roots
    from .mobile_preview_budget import read_options

    _read_budget, _custody = read_options(_read_budget, _custody)
    if any(entry.pending or entry.proposed for entry in registry.entries.values()):
        return set()
    _price_record(registry, _read_budget)
    return deleted_file_roots(
        (root for entry in registry.entries.values() for root in entry.roots),
        (entry.model_dump() for entry in registry.entries.values()),
        _read_budget=_read_budget,
        _custody=_custody,
    )


def _price_record(value, budget):
    """Price a native registry-model copy without first dumping its tree."""
    if budget is None:
        return
    if type(value) in (_Entry, _Registry, _WriteIntent):
        budget.reserve(256)
        _price_record(value.__dict__, budget)
    elif isinstance(value, dict):
        budget.container(len(value))
        for key, child in value.items():
            budget.value(key)
            _price_record(child, budget)
    elif isinstance(value, (tuple, list)):
        budget.container(len(value))
        for child in value:
            _price_record(child, budget)
    else:
        budget.value(value)


def _price_serialization(value, budget):
    if budget is not None:
        from .mobile_runs_goal_budget import _serialization

        _price_record(value, budget)
        data = value.model_dump()
        _serialization(data, budget, encoded=True)


def _price_paths(values, budget, *, copies=1):
    if budget is not None:
        from .mobile_preview_budget import path_cost

        budget.container(len(values))
        for value in values:
            if isinstance(value, Path):
                budget.reserve(path_cost(value, copies=copies * (len(value.parts) + 1)))
            else:
                # Parsing, resolving and parent tuples are bounded by the actual
                # input's component count, including non-ASCII display strings.
                budget.reserve(
                    copies * (value.count("/") + 2) * (256 + 16 * len(value))
                )


def _close_registration(fd, custody):
    if custody is None:
        os.close(fd)
    else:
        from .native_files import _close_owned

        _close_owned(fd, custody)


class Admission:
    """Participating-owner leases with stable persistent lock objects."""

    def __init__(self, control_root: Path):
        self.control_root = control_root
        self._observed_gates: dict[str, tuple[int, int]] = {}
        self._observed_groups: dict[tuple[str, ...], tuple[str, ...]] = {}
        allowed, reason = qualified_for("admission", control_root.parent)
        if not allowed:
            raise AdmissionError(reason)
        created = False
        try:
            create_private_directory(control_root)
            created = True
        except FileExistsError:
            pass
        with self._directory() as fd:
            if created:
                self._create_lock(fd, "registry.lock")
                self._write(fd, _Registry(version=1), initial=True)
            # Never reconstruct missing state in an existing control root.
            with self._lock(fd, "registry.lock", fcntl.LOCK_SH):
                self._read(fd)
        self._identity = self._root_identity()

    @classmethod
    def open_existing(cls, control_root: Path) -> "Admission":
        """Open established authority without recreating lost control evidence."""
        authority = object.__new__(cls)
        authority.control_root = control_root
        authority._observed_gates = {}
        authority._observed_groups = {}
        with authority._directory() as parent:
            with authority._lock(parent, "registry.lock", fcntl.LOCK_SH):
                authority._read(parent)
                info = os.fstat(parent)
                authority._identity = (info.st_dev, info.st_ino)
        return authority

    def _root_identity(self) -> tuple[int, int]:
        with self._directory() as fd:
            info = os.fstat(fd)
            return info.st_dev, info.st_ino

    @contextmanager
    def _directory(self, *, _custody=None) -> Iterator[int]:
        with pinned_directory(self.control_root, _custody=_custody) as fd:
            allowed, reason = _qualified_identity("admission", native_identity(fd))
            if not allowed:
                raise AdmissionError(reason)
            info = os.fstat(fd)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise AdmissionError("control_root_not_private")
            expected = getattr(self, "_identity", None)
            if expected is not None and expected != (info.st_dev, info.st_ino):
                raise AdmissionError("control_root_changed")
            yield fd

    @staticmethod
    def _create_lock(
        parent: int, name: str, *, created: dict[str, int] | None = None
    ) -> None:
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=parent,
        )
        try:
            if created is not None:
                # Keep the native object held before either barrier can fail.
                created[name] = fd
            flush_file(fd)
        finally:
            if created is None or created.get(name) != fd:
                os.close(fd)
        flush_directory(parent)

    def _discard_unpublished_locks(
        self,
        parent: int,
        before: _Registry,
        created: dict[str, int],
        *,
        _read_budget=None,
        _custody=None,
    ) -> None:
        """Retire this attempt's private locks only before authority publication."""
        try:
            if (
                self._read(parent, _read_budget=_read_budget, _custody=_custody)
                != before
            ):
                return
        except (AdmissionError, OSError):
            # An intent, unreadable state or changed generation retains evidence.
            return
        removed = False
        try:
            for name, fd in created.items():
                held = os.fstat(fd)
                try:
                    current = os.stat(name, dir_fd=parent, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if (held.st_dev, held.st_ino) != (current.st_dev, current.st_ino) or any(
                    not stat.S_ISREG(info.st_mode)
                    or info.st_nlink != 1
                    or info.st_uid != os.geteuid()
                    or info.st_mode & 0o077
                    for info in (held, current)
                ):
                    continue
                os.unlink(name, dir_fd=parent)
                removed = True
        finally:
            if removed:
                flush_directory(parent)

    @staticmethod
    def _open(parent: int, name: str, flags: int, *, _custody=None) -> int:
        fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        if _custody is not None:
            _custody.fds.append(fd)
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
            ):
                raise AdmissionError("control_file_unsafe")
            return fd
        except BaseException:
            _close_registration(fd, _custody)
            raise

    @contextmanager
    def _lock(
        self,
        parent: int,
        name: str,
        mode: int,
        deadline: float | None = None,
        cancel: threading.Event | None = None,
        *,
        _custody=None,
    ) -> Iterator[int]:
        custody_options = {} if _custody is None else {"_custody": _custody}
        fd = self._open(parent, name, os.O_RDWR, **custody_options)
        try:
            if deadline is None and cancel is None:
                # An intentionally retained, uncancellable waiter can sleep in
                # the native lock instead of competing with its maintenance owner.
                fcntl.flock(fd, mode)
            else:
                while True:
                    self._check(deadline, cancel)
                    try:
                        fcntl.flock(fd, mode | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(_LOCK_POLL_INTERVAL_SECONDS)
            yield fd
        finally:
            _close_registration(fd, _custody)

    @staticmethod
    def _check(deadline: float | None, cancel: threading.Event | None) -> None:
        if cancel is not None and cancel.is_set():
            raise AdmissionCancelled("admission_cancelled")
        if deadline is not None and time.monotonic() >= deadline:
            raise AdmissionTimeout("admission_timeout")

    @staticmethod
    def _deadline(timeout: float) -> float:
        if (
            not isinstance(timeout, (float, int))
            or isinstance(timeout, bool)
            or not math.isfinite(timeout)
            or timeout < 0
        ):
            raise ValueError("invalid_admission_timeout")
        return time.monotonic() + timeout

    def _read_intent(
        self, parent: int, *, _read_budget=None, _custody=None
    ) -> _WriteIntent | None:
        custody_options = {} if _custody is None else {"_custody": _custody}
        try:
            fd = self._open(parent, _INTENT_NAME, os.O_RDONLY, **custody_options)
        except FileNotFoundError:
            return None
        try:
            if _read_budget is not None:
                _read_budget.reserve(64 + _INTENT_LIMIT + 1)
            raw = os.read(fd, _INTENT_LIMIT + 1)
            if len(raw) > _INTENT_LIMIT:
                raise ValueError("intent_too_large")
            if _read_budget is not None:
                _read_budget.json(raw)
            intent = _WriteIntent.model_validate_json(raw)
            states = (
                (intent.after,)
                if intent.before is None
                else (intent.before, intent.after)
            )
            if (
                intent.version != 1
                or len(intent.write_id) != 32
                or any(c not in "0123456789abcdef" for c in intent.write_id)
            ):
                raise ValueError("intent_invalid")
            for state in states:
                _price_serialization(state, _read_budget)
            if any(
                state.version != 1
                or len(state.model_dump_json().encode()) > _REGISTRY_LIMIT
                for state in states
            ):
                raise ValueError("intent_state_invalid")
            return intent
        except (ValidationError, ValueError):
            raise AdmissionError("registry_publication_recovery_required") from None
        finally:
            _close_registration(fd, _custody)

    def _read(self, parent: int, *, _read_budget=None, _custody=None) -> _Registry:
        custody_options = {} if _custody is None else {"_custody": _custody}
        if (
            self._read_intent(parent, _read_budget=_read_budget, **custody_options)
            is not None
        ):
            raise AdmissionError("registry_publication_recovery_required")
        fd = self._open(parent, "registry.json", os.O_RDONLY, **custody_options)
        try:
            if _read_budget is not None:
                _read_budget.reserve(64 + _REGISTRY_LIMIT + 1)
            data = os.read(fd, _REGISTRY_LIMIT + 1)
            if len(data) > _REGISTRY_LIMIT:
                raise AdmissionError("registry_too_large")
            if _read_budget is not None:
                _read_budget.json(data)
            result = _Registry.model_validate_json(data)
            if result.version != 1:
                raise AdmissionError("registry_version_unsupported")
            return result
        except (ValidationError, ValueError):
            raise AdmissionError("registry_invalid") from None
        finally:
            _close_registration(fd, _custody)

    @staticmethod
    @bootstrap.advances_admission_epoch
    def _write_new_record(
        parent: int, name: str, data: bytes, *, _read_budget=None, _custody=None
    ) -> None:
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=parent,
        )
        if _custody is not None:
            _custody.fds.append(fd)
        try:
            if _read_budget is not None:
                _read_budget.reserve(192)
            view = memoryview(data)
            while view:
                if _read_budget is not None:
                    _read_budget.reserve(256)
                count = os.write(fd, view)
                if _read_budget is not None and count <= 0:
                    raise OSError("registry_write_unavailable")
                view = view[count:]
            flush_file(fd)
        finally:
            _close_registration(fd, _custody)

    @bootstrap.advances_admission_epoch
    def _write(
        self,
        parent: int,
        registry: _Registry,
        *,
        initial: bool = False,
        _read_budget=None,
        _custody=None,
    ) -> None:
        """Journal local authority before replacement; ambiguous writes stay fenced."""
        try:
            before = self._read(parent, _read_budget=_read_budget, _custody=_custody)
        except FileNotFoundError:
            if not initial:
                raise
            before = None  # Only initial construction may publish the first registry.
        if initial and before is not None:
            raise AdmissionError("registry_initialization_conflict")
        if _read_budget is not None:
            _read_budget.reserve(2048)
            _price_record(registry, _read_budget)
            _price_record(before, _read_budget)
        write_id = uuid.uuid4().hex
        intent = _WriteIntent(
            version=1, write_id=write_id, before=before, after=registry
        )
        _price_serialization(registry, _read_budget)
        _price_serialization(intent, _read_budget)
        data = registry.model_dump_json().encode()
        intent_data = intent.model_dump_json().encode()
        if (
            registry.version != 1
            or len(data) > _REGISTRY_LIMIT
            or len(intent_data) > _INTENT_LIMIT
        ):
            raise AdmissionError("registry_too_large")
        # Exclusive creation refuses any existing intent, even if it looks stale.
        # A failed/partial intent write is deliberately retained and fails closed.
        if _read_budget is None and _custody is None:
            self._write_new_record(parent, _INTENT_NAME, intent_data)
        else:
            self._write_new_record(
                parent,
                _INTENT_NAME,
                intent_data,
                _read_budget=_read_budget,
                _custody=_custody,
            )
        flush_directory(parent)
        name = f"registry-{write_id}.tmp"
        if _read_budget is None and _custody is None:
            self._write_new_record(parent, name, data)
        else:
            self._write_new_record(
                parent, name, data, _read_budget=_read_budget, _custody=_custody
            )
        os.replace(name, "registry.json", src_dir_fd=parent, dst_dir_fd=parent)
        flush_directory(parent)
        # Only this successfully flushed generation permits intent retirement.
        # Cleanup failure either leaves evidence or exposes this durable mapping.
        if (
            self._read_intent(parent, _read_budget=_read_budget, _custody=_custody)
            != intent
        ):
            raise AdmissionError("registry_publication_recovery_required")
        os.unlink(_INTENT_NAME, dir_fd=parent)
        flush_directory(parent)

    @staticmethod
    def _names(namespaces: tuple[str, ...]) -> tuple[str, ...]:
        if (
            type(namespaces) is not tuple
            or not namespaces
            or any(
                type(n) is not str or not n or len(n) > 256 or "\x00" in n
                for n in namespaces
            )
        ):
            raise ValueError("invalid_namespaces")
        return tuple(sorted(set(namespaces)))

    @staticmethod
    def _key(namespace: str, kind: str) -> str:
        return hashlib.sha256(namespace.encode()).hexdigest() + "." + kind

    def _tokens(
        self, roots: tuple[Path, ...], *, _read_budget=None, _custody=None
    ) -> set[str]:
        if type(roots) is not tuple or not roots:
            raise ValueError("invalid_roots")
        _price_paths(roots, _read_budget, copies=8)
        result = set()
        for root in roots:
            if not root.is_absolute() or ".." in root.parts:
                raise AdmissionError("absolute_root_required")
            resolved = root.resolve(strict=True)
            with pinned_directory(resolved.parent, _custody=_custody) as parent:
                info = os.stat(resolved.name, dir_fd=parent, follow_symlinks=False)
                observed = os.stat(root)
                if (info.st_dev, info.st_ino) != (
                    observed.st_dev,
                    observed.st_ino,
                ) or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
                    raise AdmissionError("root_identity_unverified")
                if (
                    resolved == self.control_root
                    or resolved in self.control_root.parents
                    or self.control_root in resolved.parents
                ):
                    raise AdmissionError("control_root_overlaps_target")
                result.update(
                    (
                        "path:" + str(root),
                        "path:" + str(resolved),
                        bootstrap.inode_token(info),
                    )
                )
        return result

    def _absent_folder_tokens(self, roots: tuple[Path, ...]) -> set[str]:
        """Evidence for one folder a Replace creates in an existing folder."""
        from .effective_roots import folder_root_token, ismount

        (root,) = roots
        if not root.is_absolute() or ".." in root.parts:
            raise AdmissionError("absolute_root_required")
        folder = root.parent.resolve(strict=True)
        resolved = folder / root.name
        if self.control_root.is_relative_to(resolved) or resolved.is_relative_to(
            self.control_root
        ):
            raise AdmissionError("control_root_overlaps_target")
        # A mount point could later hide the folder without deleting it.
        if ismount(folder):
            raise AdmissionError("root_identity_unverified")
        with pinned_directory(folder) as parent:
            try:
                os.stat(root.name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise AdmissionError("root_identity_unverified")
            return {
                "path:" + str(root),
                "path:" + str(resolved),
                folder_root_token(os.fstat(parent), root),
            }

    def _groups(
        self,
        registry: _Registry,
        names: tuple[str, ...],
        recovery_journal=None,
        *,
        _read_budget=None,
        _custody=None,
    ) -> tuple[str, ...]:
        if any(n not in registry.entries for n in names):
            raise AdmissionError("namespace_unregistered")
        _price_record(registry, _read_budget)
        if _read_budget is not None:
            _read_budget.container(6 * len(registry.entries) + len(names))
            for entry in registry.entries.values():
                _price_paths(entry.roots, _read_budget, copies=5)
                _price_paths(entry.proposed, _read_budget, copies=3)
        omitted = set()
        if recovery_journal is None and not any(
            entry.pending or entry.proposed for entry in registry.entries.values()
        ):
            from .bootstrap import _records, effective_roots

            declared = {
                Path(root)
                for entry in registry.entries.values()
                for root in entry.roots
            }
            entries = tuple(entry.model_dump() for entry in registry.entries.values())
            if declared - set(
                effective_roots(
                    declared, entries, _read_budget=_read_budget, _custody=_custody
                )
            ):
                from .effective_roots import check_redundant_profiles

                # Only complete fixed records prove every referencing profile
                # already owns the independent native directory namespace.
                _, profiles = _records(
                    self.control_root.parent, _budget=_read_budget, _custody=_custody
                )
                omitted = check_redundant_profiles(
                    {
                        key: entry.model_dump()
                        for key, entry in registry.entries.items()
                    },
                    profiles,
                    _read_budget=_read_budget,
                    _custody=_custody,
                )
        tokens, missing = {}, {}
        deleted = None
        for name, entry in registry.entries.items():
            roots = tuple(
                Path(r) for r in entry.roots + entry.proposed if Path(r) not in omitted
            )
            tokens[name] = bootstrap.identity_view(entry.historical)
            try:
                if roots or not omitted.intersection(map(Path, entry.roots)):
                    # Malformed empty declarations remain invalid. Only a proved
                    # redundant alias contributes its unchanged history alone.
                    tokens[name].update(
                        self._tokens(
                            roots, _read_budget=_read_budget, _custody=_custody
                        )
                    )
            except FileNotFoundError:
                if deleted is None:
                    deleted = _deleted_file_roots(
                        registry, _read_budget=_read_budget, _custody=_custody
                    )
                for root in roots:
                    try:
                        tokens[name].update(
                            self._tokens(
                                (root,), _read_budget=_read_budget, _custody=_custody
                            )
                        )
                    except FileNotFoundError:
                        if recovery_journal is not None:
                            # The journal proves the roots it moved first.
                            missing.setdefault(root, set()).add(name)
                        elif root not in deleted:
                            raise
                        # TASK-42115: a deleted file root holds nothing; its
                        # history above still groups it.
        if recovery_journal is not None:
            from .replacement import _recovery_admission_aliases

            aliases = _recovery_admission_aliases(
                recovery_journal,
                self.control_root,
                names,
                tuple(missing),
                deleted=deleted or set(),
            )
            for root, (resolved, held) in aliases.items():
                recovered = self._tokens(
                    held, _read_budget=_read_budget, _custody=_custody
                ) | {
                    "path:" + str(root),
                    "path:" + str(resolved),
                }
                for name in missing[root]:
                    if (
                        root != resolved
                        and "path:" + str(resolved)
                        not in registry.entries[name].historical
                    ):
                        raise AdmissionError("recovery_root_alias_changed")
                    tokens[name].update(recovered)
        selected = set(names)
        while True:
            if _read_budget is not None:
                _read_budget.container(
                    len(selected) + sum(len(tokens[n]) for n in selected)
                )
                _read_budget.container(2 * len(tokens) + len(selected))
            shared = set().union(*(tokens[n] for n in selected))

            def overlaps(value: set[str], shared=shared) -> bool:
                if _read_budget is not None:
                    _read_budget.container(min(len(value), len(shared)))
                if value & shared:
                    return True
                _price_paths(value, _read_budget, copies=3)
                _price_paths(shared, _read_budget, copies=3)
                paths = [Path(t[5:]) for t in value if t.startswith("path:")]
                other_paths = [Path(t[5:]) for t in shared if t.startswith("path:")]
                return any(
                    a in b.parents or b in a.parents for a in paths for b in other_paths
                )

            expanded = selected | {n for n, value in tokens.items() if overlaps(value)}
            if expanded == selected:
                return tuple(sorted(selected))
            selected = expanded

    @contextmanager
    def _nonnested(self) -> Iterator[None]:
        if getattr(_local, "admitted", False):
            raise AdmissionError("nested_admission_forbidden")
        _local.admitted = True
        try:
            yield
        finally:
            _local.admitted = False

    def _publication_root(self, root):
        """Observe the kind and canonical name of one natively held root."""
        tokens = self._tokens((root,))
        resolved = root.resolve(strict=True)
        info = os.stat(root)
        if (
            "path:" + str(resolved) not in tokens
            or bootstrap.inode_token(info) not in tokens
        ):
            raise AdmissionError("root_identity_unverified")
        return resolved, stat.S_ISDIR(info.st_mode)

    def _publication_roots(self, roots, names, recovery_journal, registry):
        """Retain selected publication scope across this session's native moves."""
        from .effective_roots import is_created_folder_root

        observed, missing = set(), []
        deleted = None
        for root in roots:
            try:
                observed.add(self._publication_root(root))
            except FileNotFoundError:
                if deleted is None:
                    deleted = _deleted_file_roots(registry)
                if recovery_journal is None and root not in deleted:
                    raise
                missing.append(root)
        aliases = {}
        if missing and recovery_journal is not None:
            from .replacement import _recovery_admission_aliases

            # The journal proves the roots it moved first (TASK-42115).
            aliases = _recovery_admission_aliases(
                recovery_journal,
                self.control_root,
                names,
                tuple(missing),
                deleted=deleted,
            )
        entries = [entry.model_dump() for entry in registry.entries.values()]
        for root in missing:
            if root not in aliases:
                # TASK-42115: a deleted file root scopes exactly its own path,
                # so it can be published again; a folder a Replace registered
                # to create scopes what it will hold (TASK-50863).
                observed.add(
                    (
                        root.parent.resolve(strict=True) / root.name,
                        is_created_folder_root(root, entries),
                    )
                )
        if aliases:
            for resolved, held in aliases.values():
                kinds = [self._publication_root(path)[1] for path in held]
                # If a replacement changes kind, neither version can widen an
                # exact-file namespace to descendants during this operation.
                observed.add((resolved, all(kinds)))
        return tuple(sorted(observed))

    def register(
        self,
        namespace: str,
        roots: tuple[Path, ...],
        *,
        absent_folder: bool = False,
        _read_budget=None,
        _custody=None,
        cancel=None,
    ) -> None:
        """Register physically verified roots; busy alias introduction is refused.

        Args:
            namespace: Name of the new scope.
            roots: Existing files or folders it covers.
            absent_folder: ``roots`` is one folder that does not exist yet and
                that the caller's Replace creates (TASK-50863).
        """
        if _read_budget is not None:
            from tldw_chatbook.Backup_Recovery.models import _TraceReadBudget

            from .storage_admission import _CaptureFileDescriptors

            if (
                type(_read_budget) is not _TraceReadBudget
                or type(_custody) is not _CaptureFileDescriptors
            ):
                raise ValueError("capture_registration_accounting_changed")
            _read_budget.reserve(4096)
            _read_budget.value(namespace, text_copies=4)
        self._check(None, cancel)
        self._names((namespace,))
        with (
            self._nonnested(),
            self._directory(_custody=_custody) as parent,
            self._lock(
                parent, "registry.lock", fcntl.LOCK_EX, cancel=cancel, _custody=_custody
            ),
        ):
            before = self._read(parent, _read_budget=_read_budget, _custody=_custody)
            _price_record(before, _read_budget)
            registry = before.model_copy(deep=True)
            tokens = set()
            if not absent_folder:
                tokens = self._tokens(
                    roots, _read_budget=_read_budget, _custody=_custody
                )
            elif namespace not in registry.entries:
                tokens = self._absent_folder_tokens(roots)
            if namespace in registry.entries:
                if registry.entries[namespace].roots != [str(r) for r in roots]:
                    raise AdmissionError("remap_required")
                return
            from .effective_roots import file_root_tokens

            # TASK-42115: a file root also records the folder it sits in, so a
            # later deletion is told apart from a missing folder.
            _price_paths(roots, _read_budget, copies=5)
            if _read_budget is not None:
                _read_budget.container(len(tokens) + 3 * len(roots) + 4)
            registry.entries[namespace] = _Entry(
                roots=[str(r) for r in roots],
                historical=sorted(
                    tokens if absent_folder else tokens | file_root_tokens(roots)
                ),
            )
            group = self._groups(
                registry, (namespace,), _read_budget=_read_budget, _custody=_custody
            )
            with ExitStack() as stack:
                if _read_budget is not None:
                    _read_budget.reserve(2048 + 2048 * len(group))
                for name in group:
                    self._check(None, cancel)
                    if name == namespace:
                        continue
                    if registry.entries[name].pending:
                        raise AdmissionError("remap_recovery_required")
                    # No waiting while holding registry authority.
                    fd = self._open(parent, self._key(name, "gate"), os.O_RDWR)
                    if _custody is not None:
                        _custody.fds.append(fd)
                    stack.callback(_close_registration, fd, _custody)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        lease = self._open(parent, self._key(name, "lease"), os.O_RDWR)
                        if _custody is not None:
                            _custody.fds.append(lease)
                        stack.callback(_close_registration, lease, _custody)
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        raise AdmissionError("namespace_busy") from None
                self._check(None, cancel)
                created: dict[str, int] = {}
                try:
                    for kind in ("gate", "lease", "incompatible"):
                        self._create_lock(
                            parent, self._key(namespace, kind), created=created
                        )
                    self._write(
                        parent, registry, _read_budget=_read_budget, _custody=_custody
                    )
                except BaseException:
                    self._discard_unpublished_locks(
                        parent,
                        before,
                        created,
                        _read_budget=_read_budget,
                        _custody=_custody,
                    )
                    raise
                finally:
                    for fd in created.values():
                        if _custody is not None:
                            _custody.fds.append(fd)
                        stack.callback(_close_registration, fd, _custody)

    @contextmanager
    def _admit(
        self,
        namespaces: tuple[str, ...],
        maintenance: bool,
        deadline: float | None,
        cancel: threading.Event | None,
        incompatible: bool = False,
        recovery_journal=None,
        *,
        _custody=None,
    ) -> Iterator[None]:
        custody_options = {} if _custody is None else {"_custody": _custody}
        names = self._names(namespaces)
        with self._nonnested(), self._directory(**custody_options) as parent, ExitStack() as leases:
            # Gate acquisition never waits under registry lock: established owners
            # can retire without consulting either registry or gate.
            while True:
                self._check(deadline, cancel)
                trial = ExitStack()
                blocked_request = None
                try:
                    with self._lock(
                        parent, "registry.lock", fcntl.LOCK_SH, deadline, cancel,
                        **custody_options
                    ):
                        registry = self._read(parent, **custody_options)
                        if not maintenance and not any(
                            entry.pending for entry in registry.entries.values()
                        ):
                            # Every expanded group includes the requested names.
                            # A closed requested gate already prevents entry; do
                            # not compete with its maintenance owner by scanning
                            # all target roots before waiting. This probe grants
                            # no admission: release it before fresh group checks.
                            # Pending remaps still need immediate alias-aware
                            # refusal through the existing full group check.
                            if any(name not in registry.entries for name in names):
                                raise AdmissionError("namespace_unregistered")
                            with ExitStack() as requested:
                                for name in names:
                                    fd = self._open(
                                        parent, self._key(name, "gate"), os.O_RDWR, **custody_options
                                    )
                                    if _custody is None:
                                        requested.callback(os.close, fd)
                                    else:
                                        requested.callback(_close_registration, fd, _custody)
                                    self._observe_gate(parent, name, fd)
                                    try:
                                        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                                    except BlockingIOError:
                                        blocked_request = name
                                        raise
                                    self._observe_gate(parent, name, fd)
                        stock_group_reader = (
                            _custody is not None
                            and _custody.entry_reader_verified
                            and _pause_metadata_current(self, admission_entry=True)
                        )
                        try:
                            group = self._groups(
                                registry, names, recovery_journal, **custody_options
                            )
                        except BaseException as error:
                            if _custody is not None and _custody.entry_error is None:
                                _custody.entry_error = error
                                _custody.entry_reader_verified = stock_group_reader
                            raise
                        if any(registry.entries[n].pending for n in group):
                            raise AdmissionError("remap_recovery_required")
                        for name in group:
                            fd = self._open(parent, self._key(name, "gate"), os.O_RDWR, **custody_options)
                            if _custody is None:
                                trial.callback(os.close, fd)
                            else:
                                trial.callback(_close_registration, fd, _custody)
                            self._observe_gate(parent, name, fd)
                            fcntl.flock(
                                fd,
                                (fcntl.LOCK_EX if maintenance else fcntl.LOCK_SH)
                                | fcntl.LOCK_NB,
                            )
                            self._observe_gate(parent, name, fd)
                        if not maintenance:
                            self._observed_groups[names] = group
                            for name in group:
                                kind = "incompatible" if incompatible else "lease"
                                leases.enter_context(
                                    self._lock(
                                        parent,
                                        self._key(name, kind),
                                        fcntl.LOCK_SH,
                                        deadline,
                                        cancel,
                                        **custody_options,
                                    )
                                )
                    break
                except BlockingIOError:
                    trial.close()
                    if blocked_request is None:
                        time.sleep(_LOCK_POLL_INTERVAL_SECONDS)
                    else:
                        # Wait on one held native descriptor without registry
                        # authority or repeated filesystem/ACL reconstruction.
                        # This grants no admission: release the temporary gate
                        # before re-reading the registry and all target roots.
                        with self._lock(
                            parent,
                            self._key(blocked_request, "gate"),
                            fcntl.LOCK_SH,
                            deadline,
                            cancel,
                            **custody_options,
                        ) as fd:
                            self._observe_gate(parent, blocked_request, fd)
                except BaseException:
                    trial.close()
                    raise
            with trial:
                if maintenance:
                    for name in group:
                        fd = self._open(
                            parent, self._key(name, "incompatible"), os.O_RDWR, **custody_options
                        )
                        if _custody is None:
                            leases.callback(os.close, fd)
                        else:
                            leases.callback(_close_registration, fd, _custody)
                        try:
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            raise AdmissionError("known_incompatible_client") from None
                    for name in group:
                        leases.enter_context(
                            self._lock(
                                parent,
                                self._key(name, "lease"),
                                fcntl.LOCK_EX,
                                deadline,
                                cancel,
                                **custody_options,
                            )
                        )
                    # The final scope is immutable during exclusive capture, but
                    # the registry was not held while waiting for retirement.
                    leases.enter_context(
                        self._lock(
                            parent, "registry.lock", fcntl.LOCK_SH, deadline, cancel,
                            **custody_options
                        )
                    )
                    current = self._read(parent, **custody_options)
                    current_group = self._groups(current, names, recovery_journal, **custody_options)
                    if current_group != group or any(
                        current.entries[n].pending for n in group
                    ):
                        raise AdmissionError("admission_scope_changed")
                    self._check(deadline, cancel)
                    from .storage_admission import (
                        _failed_capture_holds,
                        _mint_maintenance_session,
                    )

                    recovery_roots = None
                    if recovery_journal is not None:
                        from .replacement import _recovery_staging_roots

                        recovery_roots = _recovery_staging_roots(
                            recovery_journal,
                            self.control_root,
                            names,
                            tuple(
                                Path(r)
                                for entry in current.entries.values()
                                for r in entry.roots
                            ),
                        )

                    session = _mint_maintenance_session(
                        (Path(r) for n in group for r in current.entries[n].roots),
                        (
                            Path(r)
                            for entry in current.entries.values()
                            for r in entry.roots
                        ),
                        self.control_root,
                        group,
                        self._identity,
                        root_entries=(current.entries[n].model_dump() for n in group),
                        all_root_entries=(entry.model_dump() for entry in current.entries.values()),
                        recovery_roots=recovery_roots,
                        publication_roots=self._publication_roots(
                            self._effective_publication_roots(current, group, recovery_journal),
                            names,
                            recovery_journal,
                            current,
                        ),
                    )
                    try:
                        yield session
                    finally:
                        try:
                            session._retire()
                        except BaseException:
                            # Transfer native ownership before context unwinding;
                            # an unresolved connection can still mutate storage.
                            _failed_capture_holds.append(
                                (trial.pop_all(), leases.pop_all(), session)
                            )
                            raise AdmissionError(
                                "capture_resources_not_retired"
                            ) from None
                else:
                    trial.close()
                    yield

    @staticmethod
    def _effective_publication_roots(registry, group, recovery_journal):
        from .bootstrap import effective_roots

        roots = tuple(Path(root) for name in group for root in registry.entries[name].roots)
        if recovery_journal is not None:
            return roots  # Preserve the existing journal-only missing-root proof.
        return effective_roots(
            roots, (registry.entries[name].model_dump() for name in group)
        )

    def normal(self, namespaces: tuple[str, ...]) -> ContextManager[None]:
        """Hold before opening owners, until transactions and connections retire."""
        return self._admit(namespaces, False, None, None)

    def pause_requested(self, namespaces: tuple[str, ...]) -> bool:
        """Probe native contention without waiting or granting capture authority.

        Registry contention defers this observation: registering source scopes
        is not a request to retire a live app. Only a validated contended gate
        requests pause. Missing, unsafe, replaced or pending evidence refuses.
        The holder must retain its normal
        lease until its actual producers and resources retire; this observation
        never acknowledges drain and creates no durable request/ack records.
        """
        names = self._names(namespaces)
        with self._directory() as parent, ExitStack() as descriptors:
            registry_fd = self._open(parent, "registry.lock", os.O_RDWR)
            descriptors.callback(os.close, registry_fd)
            try:
                fcntl.flock(registry_fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            from . import storage_admission as storage

            hold = storage._ordinary_hold(self)
            key = ("pause", names, str(bootstrap.effective_config_path()))
            before = storage._derived_before(hold, key)
            stock = _pause_metadata_current(self)
            reused, group = (
                storage._derived_reuse(hold, key, before) if stock else (False, None)
            )
            stock = stock and _pause_metadata_current(self)
            if not stock:
                reused = False
                storage._note_derived(hold, key, None, None, before)
            if not reused:
                registry = self._read(parent)
                group = self._groups(registry, names)
                if any(registry.entries[name].pending for name in group):
                    raise AdmissionError("remap_recovery_required")
            previous = self._observed_groups.setdefault(names, group)
            if previous != group:
                raise AdmissionError("admission_scope_changed")
            if not reused:
                evidence = storage._metadata_evidence(
                    hold,
                    registry={
                        name: row.model_dump() for name, row in registry.entries.items()
                    },
                )
                storage._note_derived(
                    hold, key,
                    evidence if stock and _pause_metadata_current(self) else None,
                    group, before,
                )
            contended = False
            for name in group:
                fd = self._open(parent, self._key(name, "gate"), os.O_RDWR)
                descriptors.callback(os.close, fd)
                self._observe_gate(parent, name, fd)
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    contended = True
                # Continue checking every gate, even when another is contended.
                self._observe_gate(parent, name, fd)
            return contended

    def _observe_gate(self, parent: int, name: str, fd: int) -> None:
        """Bind pause observations to the same pinned gates used for admission."""
        held = os.fstat(fd)
        current = os.stat(self._key(name, "gate"), dir_fd=parent, follow_symlinks=False)
        identity = held.st_dev, held.st_ino
        previous = self._observed_gates.setdefault(name, identity)
        if identity != previous or identity != (current.st_dev, current.st_ino):
            raise AdmissionError("admission_gate_changed")

    def maintenance(
        self,
        namespaces: tuple[str, ...],
        timeout: float,
        *,
        cancel: threading.Event | None = None,
    ) -> ContextManager[None]:
        """Close new admission, drain safely, then hold exclusive owner access."""
        return self._admit(namespaces, True, self._deadline(timeout), cancel)

    def _replacement_recovery(self, journal, timeout, *, cancel=None):
        """Hold the same stable locks across journal-proven rename gaps only."""
        from .replacement import _recovery_admission_record

        names, _, _ = _recovery_admission_record(journal, self.control_root)
        return self._admit(
            names, True, self._deadline(timeout), cancel, recovery_journal=journal
        )

    def incompatible(self, namespaces: tuple[str, ...]) -> ContextManager[None]:
        """Represent positively observed incompatible activity for its OS lifetime."""
        return self._admit(namespaces, False, None, None, incompatible=True)

    def remap(
        self,
        namespace: str,
        roots: tuple[Path, ...],
        timeout: float,
        *,
        cancel: threading.Event | None = None,
    ) -> None:
        """Reserve old/new aliases durably, drain without registry, publish mapping.

        Interrupted/failed remaps retain pending evidence and refuse admission until
        an explicit recovery owner reconciles them. Historical aliases are retained
        conservatively; no automatic stale-evidence cleanup or PID-based inference.
        """
        names = self._names((namespace,))
        deadline = self._deadline(timeout)
        self._check(deadline, cancel)
        with self._nonnested(), self._directory() as parent:
            with self._lock(parent, "registry.lock", fcntl.LOCK_EX, deadline, cancel):
                registry = self._read(parent)
                self._groups(registry, names)
                entry = registry.entries[namespace]
                if entry.pending:
                    raise AdmissionError("remap_recovery_required")
                tokens = self._tokens(roots)
                entry.proposed = [str(r) for r in roots]
                entry.historical = sorted(
                    set(entry.historical)
                    | self._tokens(tuple(Path(r) for r in entry.roots))
                    | tokens
                )
                group = self._groups(registry, names)
                if any(registry.entries[n].pending for n in group):
                    raise AdmissionError("remap_recovery_required")
                operation = uuid.uuid4().hex
                entry.pending = operation
                self._write(parent, registry)
            with ExitStack() as holds:
                for name in group:
                    holds.enter_context(
                        self._lock(
                            parent,
                            self._key(name, "gate"),
                            fcntl.LOCK_EX,
                            deadline,
                            cancel,
                        )
                    )
                for name in group:
                    incompatible_fd = self._open(
                        parent, self._key(name, "incompatible"), os.O_RDWR
                    )
                    holds.callback(os.close, incompatible_fd)
                    try:
                        fcntl.flock(incompatible_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        raise AdmissionError("known_incompatible_client") from None
                    holds.enter_context(
                        self._lock(
                            parent,
                            self._key(name, "lease"),
                            fcntl.LOCK_EX,
                            deadline,
                            cancel,
                        )
                    )
                with self._lock(
                    parent, "registry.lock", fcntl.LOCK_EX, deadline, cancel
                ):
                    registry = self._read(parent)
                    entry = registry.entries[namespace]
                    if (
                        entry.pending != operation
                        or self._groups(registry, names) != group
                        or self._tokens(roots) != tokens
                    ):
                        raise AdmissionError("remap_scope_changed")
                    self._check(deadline, cancel)
                    entry.roots, entry.proposed, entry.pending = (
                        entry.proposed,
                        [],
                        None,
                    )
                    self._write(parent, registry)


# One direct stock-query witness. No native result or permission is retained.
_ORDINARY_PAUSE_REQUEST_BINDING = (
    sys.modules[__name__],
    Admission,
    Admission.pause_requested,
    Admission.pause_requested.__code__,
    Admission.pause_requested.__globals__,
    Admission.pause_requested.__defaults__,
    Admission.pause_requested.__kwdefaults__,
    Admission.pause_requested.__closure__,
    vars(Admission).get("__getattribute__"),
    vars(Admission).get("__dict__"),
)


def _pause_metadata_current(authority, *, admission_entry=False):
    """Check native readers, and optionally the failed-entry admission path."""
    if any(owner.get(name) is not value for owner, name, value in _PAUSE_METADATA_BINDINGS):
        return False
    for cls, lookup, dictionary in _PAUSE_METADATA_CLASSES:
        if (vars(cls).get("__getattribute__") is not lookup
                or vars(cls).get("__dict__") is not dictionary):
            return False
    if type(authority) is not _PAUSE_METADATA_BINDINGS[0][2]:
        return False
    values = vars(authority)
    names = _PAUSE_METADATA_METHODS
    if admission_entry:
        names += _ADMISSION_ENTRY_METHODS
    if type(values) is not dict or any(name in values for name in names):
        return False
    for module, namespace, filename, spec, origin in _PAUSE_METADATA_MODULES:
        if (sys.modules.get(namespace["__name__"]) is not module
                or vars(module) is not namespace or namespace.get("__file__") != filename
                or namespace.get("__spec__") is not spec or getattr(spec, "origin", None) != origin):
            return False
    readers = _PAUSE_METADATA_READERS
    if admission_entry:
        readers += _ADMISSION_ENTRY_READERS
    return _metadata_readers_current(readers)


def _metadata_readers_current(readers):
    for owner, name, descriptor, original, code, namespace, defaults, keywords, items, closure, values in readers:
        if (owner.get(name) is not descriptor or original.__code__ is not code
                or original.__globals__ is not namespace or original.__defaults__ is not defaults
                or original.__kwdefaults__ is not keywords or original.__closure__ is not closure
                or keywords is not None and (len(keywords) != len(items)
                    or any(key not in keywords or keywords[key] is not value for key, value in items))
                or any(cell.cell_contents is not value for cell, value in values)):
            return False
    return True


# Exact readers skipped by this owner's optional derivation; no native authority.
_PAUSE_METADATA_BINDINGS = (
    (globals(), "Admission", Admission),
    (globals(), "bootstrap", bootstrap),
    (globals(), "_Registry", _Registry),
    (globals(), "_WriteIntent", _WriteIntent),
    (globals(), "_Entry", _Entry),
)
_PAUSE_METADATA_CLASSES = tuple(
    (cls, vars(cls).get("__getattribute__"), vars(cls).get("__dict__"))
    for cls in (Admission,)
)
def _bind_metadata_readers(sources):
    return tuple(
        (row_owner, row_name, descriptor, function, function.__code__, function.__globals__,
         function.__defaults__, function.__kwdefaults__, tuple((function.__kwdefaults__ or {}).items()),
         function.__closure__, tuple((cell, cell.cell_contents) for cell in function.__closure__ or ()))
        for owner, names in sources
        for name in names
        for original in (owner[name],)
        for callback in (original.__func__ if type(original) is staticmethod else original,)
        for row_owner, row_name, descriptor, function in (
            (owner, name, original, callback),
            *(((vars(callback), "__wrapped__", callback.__wrapped__, callback.__wrapped__),)
              if hasattr(callback, "__wrapped__") else ()),
        )
    )


_PAUSE_METADATA_METHODS = ("_read", "_read_intent", "_groups", "_tokens", "_open")
_ADMISSION_ENTRY_METHODS = (
    "_admit", "_directory", "_lock", "_nonnested", "_observe_gate", "_names", "_key", "_check",
)
_PAUSE_METADATA_READERS = _bind_metadata_readers((
    (vars(Admission), _PAUSE_METADATA_METHODS),
    (globals(), ("pinned_directory", "_pause_metadata_current")),
    (vars(bootstrap), (
        "_records", "_control_records", "_registry", "_registry_read_lock",
        "pinned_directory", "_read", "_strings", "_paths", "_key",
        "_activation_witness", "_validate_ancestry_record",
        "_open_verified_parent", "_native_close",
        "effective_roots", "identity_view", "inode_token", "inode_token_for",
    )),
))
_ADMISSION_ENTRY_READERS = _bind_metadata_readers((
    (vars(Admission), _ADMISSION_ENTRY_METHODS),
    (globals(), ("_close_registration",)),
    (vars(native_files), ("_close_owned",)),
))
_PAUSE_METADATA_MODULES = tuple(
    (module, vars(module), module.__file__, module.__spec__, getattr(module.__spec__, "origin", None))
    for name in dict.fromkeys(row[5]["__name__"] for row in _PAUSE_METADATA_READERS)
    for module in (sys.modules[name],)
)
