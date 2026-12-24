"""Installed persistence maintenance participants (ADR-126)."""

import inspect
import sqlite3
import sys
import threading
import time
import weakref
from contextlib import contextmanager
from functools import partial, wraps
from types import MethodType
from typing import Protocol

from tldw_chatbook import DB as store_registry

from .models import Inventory


def _methods_unchanged(instance, record):
    from .admission_runtime import (
        callable_source_current,
        direct_wrapped_callable,
    )

    owner, methods = record
    if (
        type(instance) is not owner
        or inspect.getattr_static(owner, "__getattribute__")
        is not object.__getattribute__
    ):
        return False
    for name, descriptor, function, versions, wrapped in methods:
        if (
            inspect.getattr_static(instance, name, None) is not descriptor
            or direct_wrapped_callable(function) is not wrapped
            or any(not callable_source_current(version) for version in versions)
        ):
            return False
    return True


def native_scratch_writer(writer):
    """Qualify the exact installed scratch manager and its original run writer."""
    from tldw_chatbook.Agents.run_log import _RUN_LOG_SCRATCH_ORIGINAL
    from tldw_chatbook.Chat.console_scratch_space import (
        _SCRATCH_ADMISSION_ORIGINAL,
        ConsoleScratchSnapshot,
    )

    from .admission_runtime import same_bound_callable

    if not _methods_unchanged(writer, _RUN_LOG_SCRATCH_ORIGINAL):
        return None
    access = inspect.getattr_static(writer, "_access_scope", None)
    if (
        type(access) is not partial
        or access.keywords
        or len(access.args) != 1
        or type(access.func) is not MethodType
    ):
        return None
    manager, snapshot = access.func.__self__, access.args[0]
    if (
        not _methods_unchanged(manager, _SCRATCH_ADMISSION_ORIGINAL)
        or not same_bound_callable(access.func, manager.lease)
        or type(snapshot) is not ConsoleScratchSnapshot
    ):
        return None
    manager._check_process()
    with manager._condition:
        record = manager._matching_record_locked(snapshot)
        if record is None or record.snapshot is not snapshot:
            return None
    if inspect.getattr_static(writer, "_explicit_root", None) != snapshot.root:
        return None
    return manager, snapshot


def native_prepared_scratch(manager, snapshot, session_id):
    """Qualify the original held scratch before its writer is created."""
    from tldw_chatbook.Chat.console_scratch_space import (
        _SCRATCH_ADMISSION_ORIGINAL,
        ConsoleScratchSnapshot,
    )

    if type(snapshot) is not ConsoleScratchSnapshot or not _methods_unchanged(
        manager, _SCRATCH_ADMISSION_ORIGINAL
    ):
        return False
    manager._check_process()
    with manager._condition:
        record = manager._matching_record_locked(snapshot)
        return (
            record is not None
            and record.snapshot is snapshot
            and record.session_id == session_id
            and record.leases > 0
            and manager._identity_matches(snapshot)
        )


class Participant(Protocol):
    owner_id: str

    def close_admission(self) -> None: ...

    def drain(self, deadline: float) -> bool: ...

    def resume(self) -> None: ...


def install_notes_restore_gate(repository, connection: sqlite3.Connection) -> None:
    """Apply the Notes owner's deletion witness to this native connection."""
    from tldw_chatbook.Notes.notes_purge_restore import install_restore_gate

    install_restore_gate(repository, connection)


def require_participant_coverage(
    inventory: Inventory, participants: tuple[Participant, ...]
) -> None:
    """Refuse uncovered paths; a capture adapter ID is not a participant.

    Passive sources currently have no exemption. Installed passive-source
    classifications require separate source evidence before relaxing this guard.
    """
    covered = {participant.owner_id for participant in participants}
    required = {item.owner for item in inventory.items if item.path is not None}
    if required - covered:
        raise ValueError("participant_missing")


_installed_repositories = weakref.WeakSet()


def _held(name, absent=None):
    """Call the held-connection owner once the platform or live state needs it."""
    module_name = f"{__package__}.held_connections"

    def call(*args, **kwargs):
        if sys.platform != "win32" and module_name not in sys.modules:
            return absent
        # The package publishes this binding after a successful import.
        owner = getattr(sys.modules[__package__], "held_connections", None)
        if owner is None:
            from . import held_connections as owner

        return getattr(owner, name)(*args, **kwargs)

    call.__name__ = name
    return call


# TASK-40608 D1: the DB layer reaches the held-handle owner through here.
hold_operation_connection = _held("hold_operation_connection", absent=False)
owned_call_entered = _held("owned_call_entered")
owned_call_left = _held("owned_call_left")
retire_held_connections = _held("retire_held_connections", absent=True)


def run_finite_local_worker(function, /, *args, **kwargs):
    """Retire only installed file-backed caches acquired by this finite worker.

    The caller owns the entire synchronous operation, including any private
    worker event loop. Existing, foreign-thread, custom and in-memory handles
    remain caller-owned. Cancellation of the awaiting UI task does not shorten
    this worker's lifetime or close a connection while its work is running.
    Retirement uses the store's ``finite_closer`` when it declares one.
    """
    from . import storage_admission as storage

    current = threading.current_thread()
    if current is threading.main_thread():
        return function(*args, **kwargs)
    with storage._lock:
        before = {
            lease
            for participant in tuple(_installed_repositories)
            for lease in participant.connections.values()
            if lease.resource_thread is current
        }
    try:
        return function(*args, **kwargs)
    finally:
        types = repository_types()
        with storage._lock:
            participants = tuple(_installed_repositories)
        for participant in participants:
            repository = participant.repository()
            declaration = store_registry.store_declarations.get(participant.owner_id)
            with storage._lock:
                connections = [
                    (connection, lease)
                    for connection, lease in participant.connections.items()
                    if lease.resource_thread is current
                ]
                if (
                    repository is None
                    or type(repository) not in types
                    or types[type(repository)] != participant.owner_id
                    or declaration is None
                    or declaration.closer is None
                    or not declaration.finite_worker
                    or repository.is_memory_db
                    or repository.db_path != participant.path
                    or repository._maintenance_participant is not participant
                    or not connections
                    or any(lease in before for _, lease in connections)
                    or any(
                        operation.participant is participant
                        and operation.thread is current
                        for operation in storage._operations
                    )
                ):
                    continue
            # A raw transaction can outlive the callback. Preserve it even
            # outside maintenance, when the ordinary close API permits close.
            for connection, _ in connections:
                try:
                    in_transaction = connection.in_transaction
                except sqlite3.ProgrammingError:
                    # Maintenance may have already closed this native handle.
                    in_transaction = False
                if in_transaction:
                    break
            else:
                # A store's finite closer skips the close-time checkpoint that
                # restarts the WAL under other deferred writes (N-24).
                closer = declaration.finite_closer or declaration.closer
                getattr(type(repository), closer)(repository)


def retire_current_thread_caches(pause) -> None:
    """Retire installed local caches after producer settlement and local fencing.

    This never qualifies runtime coverage or retires startup admission. Unknown,
    foreign-thread, borrowed and uncertain handles stay visible to pause.drain().
    """
    from . import storage_admission as storage

    if type(pause) is not storage._LocalPause:
        raise ValueError("local_pause_inactive")
    storage._LocalPause._check(pause)
    current = threading.current_thread()
    types = repository_types()
    with storage._lock:
        participants = tuple(_installed_repositories)
    for participant in participants:
        repository = participant.repository()
        declaration = store_registry.store_declarations.get(participant.owner_id)
        with storage._lock:
            storage._LocalPause._check(pause)
            if (
                repository is None
                or type(repository) not in types
                or types[type(repository)] != participant.owner_id
                or declaration is None
                or not (declaration.closer or declaration.thread_cache)
                or repository.is_memory_db
                or repository.db_path != participant.path
                or repository._maintenance_participant is not participant
                or any(
                    operation.participant is participant
                    for operation in storage._operations
                )
                or not any(
                    lease.resource_thread is current
                    for lease in participant.connections.values()
                )
            ):
                continue
        # Original owner API clears its own cache only after native close. Its
        # core_closing check retains transactions and uncertain retirement.
        if declaration.closer is None:
            _retire_service_thread_cache(repository, declaration.thread_cache)
        else:
            getattr(type(repository), declaration.closer)(repository)
    # TASK-40608 D1: owned calls keep their Console handles open on Windows.
    # The pause owner closes the idle ones here; one still in use stays
    # visible to pause.drain() and is closed by a later call.
    retire_held_connections()


def _retire_service_thread_cache(repository, thread_cache):
    """Retire a new held service cache without revoking foreign-thread borrowers."""
    connection = thread_cache(repository)
    if connection is None:
        return
    with core_closing(repository, connection) as allowed:
        if allowed:
            connection.close()
    # Getters clear the source cache only after the native wrapper proves close.
    # A failed close retains the original reference and its outstanding lease.


def close_settled_core_cache(repository):
    """Use an owner's explicit close only after its native borrowers settle.

    Runtime producers call this on their existing worker after draining intake.
    Fence the source while taking the census and closing, but never hold the
    coordinator lock across native close. Ordinary owner close semantics stay
    unchanged, and a failed native close remains visible to the storage gate.
    """
    if repository.is_memory_db:
        return True
    from . import storage_admission as storage

    retire_held_connections(repository)  # idle owned-call handles (TASK-40608)
    participant = repository_participant(repository)
    with storage._lock:
        if (
            participant.closed
            or participant.retiring_threads
            or storage._pause is not None
            or any(
                operation.participant is participant
                for operation in storage._operations
            )
        ):
            return False
        participant.closed = True
        connections = tuple(participant.connections)
    try:
        for connection in connections:
            try:
                if connection.in_transaction:
                    return False
            except sqlite3.ProgrammingError:
                pass  # Already-closed handles can be cleared by their owner.
        type(repository).close(repository)
        with storage._lock:
            return not participant.connections
    finally:
        with storage._changed:
            if storage._pause is None:
                participant.closed = False
            storage._changed.notify_all()


class _RepositoryParticipant:
    def __init__(self):
        raise TypeError("repository_participant_is_installed")

    def operation(self):
        from .storage_admission import _repository_operation

        return _repository_operation(self)

    def close_admission(self) -> None:
        from . import storage_admission as storage

        with storage._lock:
            self.closed = True

    def drain(self, deadline: float) -> bool:
        from . import storage_admission as storage

        with storage._changed:
            if not self.closed:
                raise RuntimeError("participant_admission_not_closed")
            while (
                self.connections
                or self.retiring_threads
                or any(
                    operation.participant is self for operation in storage._operations
                )
                or storage._pending_acquisitions
                or storage._retiring_holds
                or any(
                    lease.resource_path == self.path for lease in storage._live_leases
                )
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                storage._changed.wait(min(remaining, 0.05))
            # Unknown pending/retiring scopes conservatively block this cohort.
            # Neither a finished method nor zero operations retires a handle.
            return True

    def resume(self) -> None:
        from . import storage_admission as storage

        with storage._lock:
            if storage._pause is not None:
                raise RuntimeError("process_pause_still_active")
            self.closed = False


def repository_types():
    """Exact source-backed runtime declarations; subclasses confer no authority.

    Each store declares itself with ``@declare_store`` (``tldw_chatbook/DB/__init__.py``)
    when its module loads, so a type is here only once its source is loaded. The
    table is replaced per declaration, never rebuilt per call.
    """
    return store_registry.store_types


def repository_participant(repository):
    """Bind exact installed repository types to their actual selected paths."""
    from . import storage_admission as storage

    types = repository_types()
    if (
        type(repository) not in types
        or repository.is_memory_db
        or repository.db_path is None
    ):
        raise ValueError("repository_participant_not_installed")
    with storage._lock:
        participant = getattr(repository, "_maintenance_participant", None)
        if participant is None:
            participant = object.__new__(_RepositoryParticipant)
            participant.repository = weakref.ref(repository)
            participant.owner_id = types[type(repository)]
            participant.path = repository.db_path
            participant.read_only = getattr(repository, "_read_only", False)
            participant.closed = False
            participant.connections = {}
            participant.retiring_threads = set()
            _installed_repositories.add(participant)
            repository._maintenance_participant = participant
        if (
            participant not in _installed_repositories
            or participant.repository() is not repository
            or participant.path != repository.db_path
            or participant.read_only != getattr(repository, "_read_only", False)
        ):
            raise ValueError("repository_participant_not_installed")
        return participant


def core_access(repository):
    """Refuse a new cached-handle borrower while local admission is closed."""
    if repository.is_memory_db:
        return
    from . import storage_admission as storage
    from .bootstrap import RecoveryRequired

    if storage._mobile_repository_scope(repository) is not None:
        return
    participant = (
        repository_participant(repository)
        if type(repository) in repository_types()
        else None
    )
    with storage._lock:
        if participant is not None:
            _check_core_retirement(participant)
        operation = getattr(storage._operation_local, "operation", None)
        if operation is not None:
            if participant is None:
                raise RecoveryRequired("repository_participant_not_installed")
            storage._check_operation(operation, participant.path)
            if operation.participant is not participant:
                raise RecoveryRequired("operation_provenance_invalid")
        elif (
            participant is not None and participant.closed
        ) or storage._pause is not None:
            raise RecoveryRequired("storage_locally_paused")


@contextmanager
def core_operation(repository):
    """Count an installed core scope without revoking its native borrowers."""
    from . import storage_admission as storage

    if storage._mobile_repository_scope(repository) is not None:
        yield
    elif repository.is_memory_db or type(repository) not in repository_types():
        core_access(repository)
        yield
    else:
        with repository_participant(repository).operation():
            yield


def core_operation_active(repository):
    """Whether a counted core operation is running on this repository's file.

    Every same-file instance counts: the file's connection registry closes
    their handles together (TASK-39047).
    """
    if repository.is_memory_db or type(repository) not in repository_types():
        return False
    from . import storage_admission as storage

    with storage._lock:
        return any(
            operation.participant.path == repository.db_path
            for operation in storage._operations
        )


def core_transaction(function):
    @wraps(function)
    @contextmanager
    def counted(repository, *args, **kwargs):
        with core_operation(repository):
            with function(repository, *args, **kwargs) as native:
                yield native

    return counted


def _check_core_retirement(participant):
    from .bootstrap import RecoveryRequired

    if threading.current_thread() in participant.retiring_threads or (
        participant.retiring_threads
        and store_registry.store_declarations[participant.owner_id].shared_connection
    ):
        raise RecoveryRequired("core_connection_retiring")


@contextmanager
def core_closing(repository, connection):
    """Reserve a source cache before explicit native close, outside coordinator locks.

    This is not permission to revoke raw borrowers: the actual owner must call it
    only at its explicit close boundary. Live managed work or paused borrowed
    transactions cannot be discarded, and foreign-thread close is refused.
    """
    if repository.is_memory_db or type(repository) not in repository_types():
        yield True
        return
    from . import storage_admission as storage

    participant = repository_participant(repository)
    shared = store_registry.store_declarations[participant.owner_id].shared_connection
    current = threading.current_thread()
    with storage._lock:
        lease = participant.connections.get(connection)
        allowed = not (
            current in participant.retiring_threads
            or (lease is not None and lease.resource_thread is not current)
            or any(
                operation.participant is participant
                and (
                    shared
                    or lease is None
                    or operation.thread is lease.resource_thread
                )
                for operation in storage._operations
            )
        )
        reserved = allowed
        if reserved:
            participant.retiring_threads.add(current)
    try:
        if allowed and (storage._pause is not None or participant.closed):
            try:
                allowed = not connection.in_transaction
            except sqlite3.ProgrammingError:
                pass  # An already-closed cache may be explicitly cleared.
        yield allowed
    finally:
        with storage._changed:
            # Only the caller that reserved this close can retire the reservation.
            if reserved:
                participant.retiring_threads.discard(current)
            storage._changed.notify_all()


def register_core_connection(repository, connection):
    """Retain actual core native handles; caller names never confer authority."""
    if repository.is_memory_db or type(repository) not in repository_types():
        return connection
    from . import storage_admission as storage
    from .bootstrap import RecoveryRequired
    from tldw_chatbook.DB.private_sqlite import (
        _ordinary_connections,
        _validated_owner_policy,
    )

    participant = repository_participant(repository)
    with storage._lock:
        # Unwrapped native objects (including non-weakrefable Connection) are
        # never installed core provenance. Their ordinary leases still count.
        try:
            lease = _ordinary_connections.get(connection)
        except TypeError:
            lease = None
        policy_id = store_registry.store_declarations[participant.owner_id].policy_id(
            participant.read_only
        )
        mobile = storage._mobile_repository_scope(repository)
        if (
            lease is None
            or (
                lease not in storage._live_leases
                and not (
                    mobile is not None
                    and type(lease) is storage._CaptureLease
                    and lease.scope is mobile
                    and lease in mobile.resources
                )
            )
            or lease.resource_policy is not _validated_owner_policy(policy_id)
            or lease.resource_path != participant.path
            or lease.resource_thread is not threading.current_thread()
            or getattr(lease, "resource_participant", participant) is not participant
        ):
            raise RecoveryRequired("core_connection_provenance_invalid")
        participant.connections[connection] = lease
        lease.resource_participant = participant
    return connection


retired_core_connections = weakref.WeakSet()


def core_cached_connection(repository, connection):
    """Invalidate a cache only after the wrapper observed successful native close."""
    if repository.is_memory_db or type(repository) not in repository_types():
        return connection
    from . import storage_admission as storage

    with storage._lock:
        if connection in retired_core_connections:
            return None
    return connection


def core_getter(function):
    """A cross-instance raw getter cannot inherit another owner's operation."""

    @wraps(function)
    def accessed(repository, *args, **kwargs):
        from . import storage_admission as storage

        previous = getattr(storage._operation_local, "operation", None)
        if previous is not None and not repository.is_memory_db:
            with storage._lock:
                storage._check_operation(previous, previous.path)
                participant = repository_participant(repository)
                independent = previous.participant is not participant
            if independent:
                with participant.operation():
                    return function(repository, *args, **kwargs)
        return function(repository, *args, **kwargs)

    return accessed


# Private aliases for importers not yet migrated (TASK-36948.2). Remove once none remain.
_retire_current_thread_caches = retire_current_thread_caches
_close_settled_core_cache = close_settled_core_cache
_repository_participant = repository_participant
_core_operation = core_operation
_register_core_connection = register_core_connection
_core_cached_connection = core_cached_connection


# Private aliases for importers not yet migrated (TASK-36948.2). Remove once none remain.
_repository_types = repository_types
