"""Process-local lifetime counting over one predeclared cross-process lease.

Lease ownership lives in a dedicated thread, so connections may close on a worker
thread. A process never widens a live scope: config changes require retirement and
re-enrollment. Native-unqualified ordinary use is distinct from recovery admission.
"""

from __future__ import annotations

import asyncio
import atexit
import copy
import sqlite3
import stat
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
from pathlib import Path
from weakref import WeakKeyDictionary

from tldw_chatbook.Utils.platform_files import os

from . import bootstrap, control_records, profile_paths, qualification
from .admission import Admission, AdmissionCancelled, _local
from .control_records import UNBOUND_NAMESPACE, admission_authority
from .profile_paths import effective_config_path, lexical_path
from .qualification import qualified_for

if sys.platform == "win32":
    from tldw_chatbook.Utils.windows_files import (
        fresh_stats as _native_looks_now,
        is_pinned_root,
        pinned_start,
        volume_read_only,
    )
else:
    _native_looks_now = nullcontext

    def pinned_start(path):
        """No folder is pinned off Windows."""
        return None

    def is_pinned_root(path) -> bool:
        """No folder is pinned off Windows."""
        return False

_lock = threading.RLock()
_holds: dict[tuple[int, str], "_Hold"] = {}
# Last-token closes wait outside _lock. Keep their native lifetime observable
# until positive retirement; future maintenance drain must include this set.
_retiring_holds: set["_Hold"] = set()
_startups: dict[tuple[int, str], "StorageLease"] = {}
_forked_with_owners = False

# Native issuance history survives scope retirement and local marker removal.
_mobile_admissions = WeakKeyDictionary()


def _mobile_admission(session):
    session._check()
    state = _mobile_admissions.get(session)
    if state is None or state[0] is not session._scopes:
        raise bootstrap.RecoveryRequired("mobile_admission_registry_changed")
    if state[4] is not None:
        from tldw_chatbook.Chat.console_trace_read_budget import _mobile_budget_pair

        if not _mobile_budget_pair(state[4], state[2]):
            raise bootstrap.RecoveryRequired("mobile_budget_pair_changed")
    return state


def _attach_mobile_budgets(session, pair):
    from tldw_chatbook.Chat.console_trace_read_budget import _mobile_budget_pair

    state = _mobile_admission(session)
    if type(pair) is not tuple or len(pair) != 2 or not _mobile_budget_pair(*pair):
        raise bootstrap.RecoveryRequired("mobile_budget_pair_changed")
    if state[2] is not None or state[4] is not None:
        raise bootstrap.RecoveryRequired("mobile_budget_already_issued")
    state[2], state[4] = pair[1], pair[0]


def _mobile_coordinator_budget(session):
    """Return this actual admission's public envelope or its private default."""
    state = _mobile_admission(session)
    return state[4] if state[4] is not None else state[2]


# This local gate intentionally covers all roots: an acquisition may still be
# resolving its root. Native scopes remain individually bound to their holders.
_pending_acquisitions: set["_Acquisition"] = set()
_live_leases: set["StorageLease"] = set()
_operations: set["_Operation"] = set()
_raw_operations: set[object] = set()
_pause: "_LocalPause | None" = None
_changed = threading.Condition(_lock)
_operation_local = threading.local()


def _task_identity():
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


def _nofollow_any_flag() -> int:
    """``O_NOFOLLOW_ANY`` where the running kernel is known to honour it, else 0.

    macOS 11 (Darwin 20) refuses a symbolic link in any component of an open
    with this flag. The constant comes from the build SDK, and an older kernel
    may ignore an open flag it does not know, which would follow links.
    """
    if sys.platform != "darwin":
        return 0
    flag = getattr(os, "O_NOFOLLOW_ANY", 0)
    if not flag:
        return 0
    try:
        major = int(os.uname().release.split(".", 1)[0])
    except (AttributeError, ValueError):
        return 0
    return flag if major >= 20 else 0


_NOFOLLOW_ANY = _nofollow_any_flag()
#: TASK-40608 D1 (ADR-126 amendment 2026-11-21, owner decisions O1 and O3). On
#: Windows every stamp is a native handle open per path component, so a positive
#: re-observation of confirmed evidence stays valid for this long instead of
#: being repeated on every call. In-process changes still advance the admission
#: epoch at once, and a local pause discards the window. POSIX keeps the
#: per-call observation (0 disables the window).
_EVIDENCE_OBSERVATION_SECONDS = 1.0 if os.name == "nt" else 0.0
#: Path -> (time.monotonic() when resolving began, resolved path). Windows only.
_resolutions: dict[Path, tuple[float, Path]] = {}
_RESOLUTIONS_MAX = 1024
#: Path -> (time.monotonic() when the stat began, stat result or None when
#: absent). One observation window of checked stats shared by every evidence
#: entry, so a file many entries depend on is read once per window.
_observed_stats: dict[Path, tuple[float, object]] = {}
_OBSERVED_STATS_MAX = 4096
#: Advanced (under _lock) whenever every window is discarded. A look that
#: began before that is not kept afterwards: a backup or restore may have
#: changed what it saw.
_observation_generation = 0
#: ``verified_at`` of evidence no look has confirmed since it was published
#: or since the windows were last discarded.
_NEVER = float("-inf")


def _in_pinned_folder(path: Path) -> bool:
    """Whether ``path`` is in (or is) a folder this process holds pinned (Windows)."""
    try:
        return pinned_start(path) is not None
    except (OSError, ValueError):
        return False


def _resolved(path: Path) -> Path:
    """Return exactly ``path.resolve()``, in one kernel walk when no link is in it.

    TASK-33620.15.47: ``Path.resolve`` lstat()s one component per call, and each
    call releases the GIL. Every transaction entry resolves the participant path,
    the config selector and the acquired source several times, so a UI-loop entry
    waited for the scheduler dozens of times per resolution at high host load.

    An absolute, normalized path that has no link in any component resolves to
    itself. One ``O_NOFOLLOW_ANY`` open of its parent (the kernel refuses a link
    anywhere on the way) and an lstat of its leaf prove that. A link, any error,
    another path shape or a kernel without the flag runs ``path.resolve()``
    unchanged, so the result, links and refusals included, never differs.

    Only the parent directory is opened, never the leaf: the leaf is often a
    SQLite database, and closing any descriptor of it would drop every POSIX
    lock this process holds on that file.

    On Windows a resolution of a path in a pinned profile folder is reused
    inside the evidence observation window (TASK-40608 D1): each one opens the
    file to read its final path, and one Console turn asked for the same few
    paths thousands of times. A path outside the pinned folders resolves on
    every call, as before, and so does every path where there is no window
    (``_observation_window``).
    """
    # The generation is read before the window, here and at every other
    # reused look: a pause that begins after this line advances it, so the
    # look below is not kept, and one that began before it leaves no window.
    generation = _observation_generation
    window = _observation_window()
    if window and _in_pinned_folder(path):
        started = time.monotonic()
        with _lock:
            known = _resolutions.get(path)
            if known is not None and started - known[0] < window:
                return known[1]
        resolved = path.resolve()
        with _lock:
            if generation == _observation_generation:
                if len(_resolutions) >= _RESOLUTIONS_MAX:
                    _resolutions.clear()
                _resolutions[path] = (started, resolved)
        return resolved
    if _NOFOLLOW_ANY:
        text = str(path)
        if (
            text.startswith("/")
            and not text.startswith("//")
            and text != "/"
            and os.path.normpath(text) == text
        ):
            parent, name = os.path.split(text)
            try:
                descriptor = os.open(
                    parent,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | _NOFOLLOW_ANY,
                )
            except (OSError, ValueError):
                descriptor = -1
            if descriptor >= 0:
                try:
                    leaf = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                except FileNotFoundError:
                    leaf = None  # resolve() keeps an absent leaf as written
                except (OSError, ValueError):
                    leaf = False
                finally:
                    try:
                        os.close(descriptor)
                    except OSError:
                        pass  # a read-only directory descriptor holds nothing
                if leaf is None or (
                    leaf is not False and not stat.S_ISLNK(leaf.st_mode)
                ):
                    return path
    return path.resolve()


class _Operation:
    """Live installed producer lifetime with an exact bounded descendant scope."""

    def __init__(self):
        raise TypeError("operation_is_installed_owner_issued")

    def check(self, path=None):
        from .participants import _installed_repositories

        if (
            self not in _operations
            or self.participant not in _installed_repositories
            or self.participant.repository() is None
            or self.participant.read_only
            != getattr(self.participant.repository(), "_read_only", False)
            or self.participant.repository()._maintenance_participant
            is not self.participant
            or self.pid != os.getpid()
            or self.thread is not threading.current_thread()
            or self.task is not _task_identity()
            or self.lease is None
            or self.lease not in _live_leases
        ):
            raise bootstrap.RecoveryRequired("operation_provenance_invalid")
        if path is not None:
            selected = lexical_path(path)
            parent = _parent_stat(self.path.parent)
            if (
                selected != self.path
                or _resolved(selected) != self.resolved_path
                or (parent.st_dev, parent.st_ino) != self.parent_identity
                or self.participant.repository().db_path != self.path
            ):
                raise bootstrap.RecoveryRequired("operation_path_outside_scope")
        if _pause is not None:
            hold = _holds.get(self.lease._key)
            if (
                hold is None
                or hold is not self.hold
                or hold.key != self.key
                or not hold.ready.is_set()
                or hold.stop.is_set()
                or hold.error is not None
            ):
                raise bootstrap.RecoveryRequired("operation_native_scope_unqualified")


def _parent_stat(parent: Path):
    """Stat an operation's parent folder; a pinned folder once per window.

    Every check of a running operation compares the parent's identity again.
    A pinned profile folder cannot be renamed or replaced while its pin is
    held, so for it the comparison can only repeat itself, and on Windows each
    repeat is a security read (TASK-40608 D1). Any other parent is read on
    every check, so a replaced folder is still refused at once, and so is a
    pinned one where there is no window (``_observation_window``).
    """
    generation = _observation_generation
    window = _observation_window()
    if window and is_pinned_root(parent):
        _, info = _observed_stat(parent, time.monotonic(), window, generation)
        if info is not None:
            return info
    return os.stat(parent)


def _check_operation(operation, path=None):
    # Thread-local discovery is not authority. Never dispatch a caller-supplied
    # validation callback or an instance-shadowed method.
    if type(operation) is not _Operation:
        raise bootstrap.RecoveryRequired("operation_provenance_invalid")
    _Operation.check(operation, path)


@contextmanager
def _repository_operation(participant):
    from .participants import _check_core_retirement, _installed_repositories

    previous = getattr(_operation_local, "operation", None)
    with _changed:
        if previous is not None:
            _check_operation(previous, previous.path)
        reuse = previous is not None and previous.participant is participant
        if reuse:
            _check_operation(previous, participant.path)
        else:
            if (
                participant not in _installed_repositories
                or participant.repository() is None
            ):
                raise bootstrap.RecoveryRequired("repository_participant_not_installed")
            _check_core_retirement(participant)
            if participant.closed or _pause is not None:
                raise bootstrap.RecoveryRequired("storage_locally_paused")
            operation = object.__new__(_Operation)
            operation.participant = participant
            operation.pid = os.getpid()
            operation.thread = threading.current_thread()
            operation.task = _task_identity()
            operation.lease = None
            _operations.add(operation)
    if reuse:
        yield previous
        return
    try:
        # A different installed participant gets independent *ordinary* admission
        # while the gate is open. The outer scope stays counted but confers no
        # descendant authority on this new acquisition (ruling55).
        _operation_local.operation = None
        operation.path = participant.path
        operation.resolved_path = _resolved(participant.path)
        try:
            parent = _parent_stat(participant.path.parent)
        except FileNotFoundError:
            # Preserve the ordinary SQLite private-parent refusal contract.
            from tldw_chatbook.Utils.private_paths import (
                PrivatePathError,
                PrivatePathResult,
                PrivatePathStatus,
            )

            raise PrivatePathError(
                PrivatePathResult(
                    participant.path,
                    PrivatePathStatus.UNSAFE_PARENT,
                    reason="missing_parent",
                )
            ) from None
        operation.parent_identity = (parent.st_dev, parent.st_ino)
        operation.lease = acquire_storage(operation.path)
        with _changed:
            if _pause is not None or participant.closed:
                raise bootstrap.RecoveryRequired("storage_locally_paused")
            _check_core_retirement(participant)
            operation.key = operation.lease._key
            operation.hold = _holds.get(operation.key)
            _operation_local.operation = operation
        yield operation
    finally:
        _operation_local.operation = None
        try:
            # Its descendants retain independent tokens until positive close.
            if operation.lease is not None:
                operation.lease.close()
            with _changed:
                _operations.discard(operation)
                _changed.notify_all()
        finally:
            with _changed:
                if previous is not None:
                    _check_operation(previous, previous.path)
                _operation_local.operation = previous


class _Acquisition:
    def __init__(self):
        self.pid = os.getpid()
        self.thread = threading.current_thread()
        self.task = _task_identity()
        self.initializing_root = None
        self.scope_roots = None
        self.cancel = threading.Event()
        self.operation = getattr(_operation_local, "operation", None)
        with _lock:
            if self.operation is not None:
                _check_operation(self.operation)
            if _pause is not None and self.operation is None:
                raise bootstrap.RecoveryRequired("storage_locally_paused")
            _pending_acquisitions.add(self)

    def check(self, path=None):
        if self.cancel.is_set():
            raise bootstrap.RecoveryRequired("storage_locally_paused")
        if self.operation is not None:
            if path is None:
                raise bootstrap.RecoveryRequired("operation_path_outside_scope")
            _check_operation(self.operation, path)
        elif _pause is not None:
            raise bootstrap.RecoveryRequired("storage_locally_paused")

    @contextmanager
    def initializing(self, root, path):
        # The marker and native registration are a single same-process first-use
        # interval. Durable incomplete state from any other interval still refuses.
        with _changed:
            while True:
                self.check(path)
                if (
                    self not in _pending_acquisitions
                    or self.pid != os.getpid()
                    or self.thread is not threading.current_thread()
                    or self.task is not _task_identity()
                ):
                    raise bootstrap.RecoveryRequired("acquisition_provenance_invalid")
                leader = next(
                    (
                        other
                        for other in _pending_acquisitions
                        if other.initializing_root == root and other.pid == self.pid
                    ),
                    None,
                )
                if leader is None:
                    self.initializing_root = root
                    break
                if leader.thread is self.thread:
                    raise bootstrap.RecoveryRequired(
                        "recursive_authority_initialization"
                    )
                # Leader retirement and local pause both notify this condition.
                # Recheck fresh authority on wake, not every 10 ms under the
                # shared lock while another initializer still owns the turn.
                _changed.wait()
        try:
            yield
        finally:
            with _changed:
                self.initializing_root = None
                _changed.notify_all()

    def close(self):
        with _changed:
            _pending_acquisitions.discard(self)
            _changed.notify_all()


class _LocalPause:
    """Private local gate authority, NOT a native maintenance/capture capability.

    Startup retirement requires the installed runtime to settle its producers.
    Neither zero counts nor a source census alone grants native maintenance.
    """

    def __init__(self):
        raise TypeError("local_pause_is_coordinator_issued")

    def _check(self):
        if (
            _pause is not self
            or self.pid != os.getpid()
            or self.thread is not threading.current_thread()
            or self.task is not _task_identity()
        ):
            raise bootstrap.RecoveryRequired("local_pause_inactive")

    def drain(self, deadline: float) -> bool:
        """Wait only for observed retirement; never close another thread's owner."""
        with _changed:
            _LocalPause._check(self)
            while True:
                # Startup stays in place; unsupported-native startup also prevents
                # any claim that this local cohort has qualified native retirement.
                startups = set(_startups.values())
                if (
                    not _pending_acquisitions
                    and not _operations
                    and not _raw_operations
                    and not (_live_leases - startups)
                    and not _retiring_holds
                    and all(lease._key is not None for lease in startups)
                ):
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                _changed.wait(min(remaining, 0.05))
                _LocalPause._check(self)

    def require_runtime_coverage(self, runtime=None) -> None:
        _LocalPause._check(self)
        from .runtime_maintenance import RuntimeMaintenance

        if type(runtime) is not RuntimeMaintenance:
            raise bootstrap.RecoveryRequired("participant_runtime_coverage_incomplete")
        RuntimeMaintenance._require_storage_coverage(runtime, self)

    def retire_startup(self, runtime) -> None:
        """Yield process enrollment only after the installed app actually drains."""
        self.require_runtime_coverage(runtime)
        with _changed:
            _LocalPause._check(self)
            key = (os.getpid(), str(bootstrap.default_bootstrap_root()))
            if getattr(self, "_startup_retired", False) or set(_startups) != {key}:
                raise bootstrap.RecoveryRequired("runtime_startup_scope_unqualified")
            lease = _startups[key]
            hold = _holds.get(lease._key)
            if hold is None or hold.count != 1 or hold.key != key:
                raise bootstrap.RecoveryRequired("runtime_native_resources_not_settled")
            self._startup_source = (
                key,
                effective_config_path(),
                hold.names,
                hold.authority._identity,
            )
            _, profiles = bootstrap._records(bootstrap.default_bootstrap_root())
            previous = next(
                (r for r in profiles if r["selector"] == str(effective_config_path())),
                None,
            )
            self._startup_roots = (
                tuple(previous["roots"])
                if previous is not None and tuple(previous["namespaces"]) == hold.names
                else None
            )
            self._startup_retired = True
            self._startup_thread = None
            self._startup_error = None
            del _startups[key]
        lease.close()

    async def reacquire_startup(self) -> None:
        """Re-enroll under the native gate before reopening any ordinary owner."""
        _LocalPause._check(self)
        if not getattr(self, "_startup_retired", False):
            return
        if self._startup_thread is None:
            loop = asyncio.get_running_loop()
            completion = self._startup_completion = loop.create_future()

            def reacquire():
                try:
                    _reacquire_paused_startup(self)
                except BaseException as error:  # noqa: BLE001 - relay native cleanup failure.
                    self._startup_error = error
                finally:
                    loop.call_soon_threadsafe(completion.set_result, None)

            self._startup_thread = threading.Thread(
                target=reacquire,
                name="chatbook-startup-readmission",
                daemon=True,
            )
            self._startup_thread.start()
        # The caller owns this attempt through completion. Cancellation of an
        # outer UI waiter must not abandon native re-enrollment or open the gate.
        cancellation = None
        while not self._startup_completion.done():
            try:
                await asyncio.shield(self._startup_completion)
            except asyncio.CancelledError as error:
                cancellation = cancellation or error
        _LocalPause._check(self)
        if self._startup_error is not None:
            raise bootstrap.RecoveryRequired("startup_reacquisition_failed") from None
        with _changed:
            key = self._startup_source[0]
            lease = _startups.get(key)
            if lease is None or lease._key != key or _retiring_holds:
                raise bootstrap.RecoveryRequired("startup_reacquisition_failed")
            self._startup_retired = False
        if cancellation is not None:
            raise cancellation

    def resume(self) -> None:
        global _pause
        with _changed:
            _LocalPause._check(self)
            if getattr(self, "_startup_retired", False):
                raise bootstrap.RecoveryRequired("startup_reacquisition_required")
            _pause = None
            _changed.notify_all()
        _restore_folder_pins()


def local_pause_active() -> bool:
    """Whether this process holds a local storage pause (lock-free read).

    Read-only; a pause requested by another process is not seen here.
    """
    return _pause is not None


# TASK-40608 D1: on Windows the profile's data, config and recovery-bootstrap
# folders are pinned while the app runs, so checked walks below them start at
# the pin instead of the drive root (Utils/windows_files.py). Pins only speed
# up checked walks: any failure leaves the full walk in place. A local pause
# releases them, because backup and restore may replace these folders.


def pin_profile_roots() -> None:
    """Pin the current profile's data, config and recovery folders (Windows)."""
    if sys.platform != "win32":
        return
    try:
        from tldw_chatbook import config

        from ..Utils.windows_files import set_pinned_roots

        set_pinned_roots((
            config.get_user_data_dir(),
            effective_config_path().parent,
            bootstrap.default_bootstrap_root(),
        ))
    except Exception as error:  # noqa: BLE001 - pins only speed up checked walks
        from loguru import logger

        logger.info("profile folder pins unavailable; error_type={}", type(error).__name__)


def unpin_profile_roots() -> None:
    """Release every profile folder pin (Windows only)."""
    if sys.platform != "win32":
        return
    try:
        from ..Utils.windows_files import set_pinned_roots

        set_pinned_roots(())
    except Exception as error:  # noqa: BLE001 - shutdown continues either way
        from loguru import logger

        logger.info("profile folder pin release failed; error_type={}", type(error).__name__)


def _release_folder_pins() -> None:
    """A paused profile may be backed up or replaced: drop Windows folder pins."""
    if sys.platform != "win32":
        return
    try:
        from ..Utils.windows_files import release_pinned_roots

        release_pinned_roots()
    except Exception as error:  # noqa: BLE001 - a held pin only refuses renames
        from loguru import logger

        logger.info("profile folder pin release failed; error_type={}", type(error).__name__)


def _restore_folder_pins() -> None:
    """Take the configured Windows folder pins again after a pause ends.

    The same paths as before the pause. If a restore moved the data folder,
    the new folder is not pinned until the app starts again: walks to it are
    made in full (slower, nothing unchecked), and the old folder, if it still
    exists, is held open again. Asking the configuration for the folder here
    would run a storage admission from inside the resume itself.
    """
    if sys.platform != "win32":
        return
    try:
        from ..Utils.windows_files import restore_pinned_roots

        restore_pinned_roots()
    except Exception as error:  # noqa: BLE001 - pins only speed up checked walks
        from loguru import logger

        logger.info("profile folder pins not restored; error_type={}", type(error).__name__)


#: Called (off the coordinator lock) when a local pause begins, so owners of
#: idle helpers and remembered text outside storage can end or drop them
#: before backup or restore work starts (TASK-40608: the spare workspace tool
#: worker; the trace credential filter's remembered outputs). A listener must
#: not take storage, must not raise (a failure is ignored, the pause proceeds)
#: and must return promptly: the pause owner waits for it. The spare worker's
#: listener kills its process first, so its bounded wait only reaps it.
_pause_listeners: list = []


def _begin_local_pause() -> _LocalPause:
    global _pause
    with _changed:
        if _pause is not None:
            raise bootstrap.RecoveryRequired("local_pause_already_active")
        pause = object.__new__(_LocalPause)
        pause.pid = os.getpid()
        pause.thread = threading.current_thread()
        pause.task = _task_identity()
        _pause = pause
        for attempt in _pending_acquisitions:
            if attempt.operation is None:
                attempt.cancel.set()
        # A backup or restore may now change anything a stamp describes.
        _forget_observations()
        _changed.notify_all()
    # Native handle closes stay off the coordinator lock; the pause owner only
    # starts backup or restore work after this returns.
    try:
        _release_folder_pins()
        for listener in tuple(_pause_listeners):
            try:
                listener()
            except Exception:  # noqa: BLE001 - see _pause_listeners
                pass
    except BaseException:
        # Nothing was handed to a caller yet (an interrupt in a listener, for
        # example): a pause with no owner would refuse storage for good.
        with _changed:
            if _pause is pause:
                _pause = None
            _changed.notify_all()
        _restore_folder_pins()
        raise
    return pause


class _StartupReacquisition(_Acquisition):
    """The exact pause-owned readmission thread may acquire startup, nothing else."""

    def __init__(self, pause):
        self.pause = pause
        self.pid = os.getpid()
        self.thread = threading.current_thread()
        self.task = _task_identity()
        self.initializing_root = None
        self.cancel = threading.Event()
        self.operation = None
        with _changed:
            self.check()
            _pending_acquisitions.add(self)

    def check(self, path=None):
        if (
            path is not None
            or _pause is not self.pause
            or self.pause._startup_thread is not threading.current_thread()
            or not self.pause._startup_retired
            or self.pause._startup_source[0]
            != (os.getpid(), str(bootstrap.default_bootstrap_root()))
            or self.pause._startup_source[1] != effective_config_path()
        ):
            raise bootstrap.RecoveryRequired("startup_reacquisition_invalid")


def _reacquire_paused_startup(pause):
    attempt = None
    lease = None
    try:
        attempt = _StartupReacquisition(pause)
        key, _, names, identity = pause._startup_source
        authority = Admission.open_existing(Path(key[1]) / "admission")
        if authority._identity != identity:
            raise bootstrap.RecoveryRequired("startup_scope_changed")
        # A publishing isolated restore still has pending evidence while holding
        # the unbound gate. Wait behind its actual native finalization before
        # evaluating ordinary startup permission; surviving pending still refuses.
        with authority.normal(names):
            pass
        lease = _acquire_storage(None, attempt)
        with _changed:
            attempt.check()
            key, _, names, identity = pause._startup_source
            hold = _holds.get(lease._key)
            if (
                lease._key != key
                or hold is None
                or hold.names != names
                or hold.authority._identity != identity
                or key in _startups
            ):
                raise bootstrap.RecoveryRequired("startup_scope_changed")
            _startups[key] = lease
            lease = None
    except BaseException as error:
        pause._startup_error = error
    finally:
        if lease is not None:
            lease.close()
        if attempt is not None:
            attempt.close()


def _local_pause_requested() -> bool:
    """Probe the exact actual holders, including incomplete native retirement."""
    with _lock:
        holds = tuple(set(_holds.values()) | _retiring_holds)
    # Native filesystem probing must never run under the coordinator lock.
    requested = False
    for hold in holds:
        requested = hold.authority.pause_requested(hold.names) or requested
    return requested


class _Hold:
    def __init__(self, authority: Admission, names: tuple[str, ...], key):
        self.authority = authority
        self.key = key
        self.names = names
        self.count = 0
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.error: BaseException | None = None
        # PERF-07/08 (ADR-126 amendment 2026-09-29): process-local admission
        # evidence, discarded with this hold. Guarded by _lock.
        self.evidence: dict[str, _Evidence] = {}
        self.path_evidence: OrderedDict[tuple, _Evidence] = OrderedDict()
        self.derived_evidence: OrderedDict[tuple, tuple[_Evidence, object]] = OrderedDict()
        # TASK-40608 D1: control-record reads valid for one selector evidence.
        self.control_reads: OrderedDict[tuple, tuple[_Evidence, object]] = OrderedDict()
        self.thread = threading.Thread(
            target=self._run,
            args=(authority,),
            daemon=True,
            name="chatbook-storage-admission",
        )
        self.thread.start()

    def _run(self, authority: Admission) -> None:
        try:
            # A last pending token may cancel before native admission succeeds.
            # Waiting happens on this thread, never under the coordinator lock.
            with authority._admit(self.names, False, None, self.stop):
                self.ready.set()
                self.stop.wait()
        except BaseException as error:
            self.error = error
            self.ready.set()


def _execution_selection_for(path):
    root = bootstrap.default_bootstrap_root()
    selector = effective_config_path()
    source = lexical_path(path) if path is not None else None
    return (
        os.getpid(),
        root,
        selector,
        _resolved(selector),
        source,
        _resolved(source) if source is not None else None,
    )


class StorageLease:
    """Idempotent retirement token; successful close releases actual participation."""

    def __init__(self, key: tuple[int, str] | None):
        self._key = key
        self._execution_selection = None
        self.resource_policy = None
        self.resource_path = None
        self.resource_thread = None
        self.resource_close_failed = False
        with _changed:
            _live_leases.add(self)

    def _attach_sqlite(self, policy, path):
        # Policy comes from private_sqlite's validated installed registry.
        self.resource_policy = policy
        self.resource_path = lexical_path(path)
        self.resource_thread = threading.current_thread()

    def execution_scope(self) -> tuple[Path, tuple[str, ...]]:
        """Return only the namespace group protected by this live native hold."""
        with _lock:
            key = self._key
            hold = _holds.get(key)
            if (
                self not in _live_leases
                or key is None
                or key[0] != os.getpid()
                or hold is None
                or not hold.ready.is_set()
                or hold.error is not None
                or hold.stop.is_set()
            ):
                raise bootstrap.RecoveryRequired("execution_scope_not_admitted")
            names = hold.authority._observed_groups.get(hold.names)
            if not names:
                raise bootstrap.RecoveryRequired("execution_scope_not_admitted")
            return Path(key[1]), names

    def execution_context(self, path: Path | None):
        """Verify the exact acquisition selection before borrowing its authority.

        None namespaces describe a real unqualified ordinary acquisition, never
        native admission. Only independent ordinary-history checks may use it.
        """
        observed = _execution_selection_for(path)
        with _lock:
            if (
                self not in _live_leases
                or self._execution_selection is None
                or observed != self._execution_selection
            ):
                raise bootstrap.RecoveryRequired("execution_selection_changed")
            if self._key is None:
                return observed[1], None
            return self.execution_scope()

    def close(self) -> None:
        retired = None
        with _lock:
            key, self._key = self._key, None
            _live_leases.discard(self)
            _changed.notify_all()
            if key is None or key[0] != os.getpid():
                return
            hold = _holds[key]
            hold.count -= 1
            if hold.count == 0:
                hold.stop.set()
                del _holds[key]
                _retiring_holds.add(hold)
                retired = hold
        if retired is not None:
            retired.thread.join()
            with _lock:
                if retired.error is None or isinstance(
                    retired.error, AdmissionCancelled
                ):
                    _retiring_holds.discard(retired)
                _changed.notify_all()

    def __enter__(self) -> "StorageLease":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def _contains_owned_path(root: Path, selected: Path, *, _custody=None) -> bool:
    """Authorize exact objects or descendants of a declared directory, never parents."""
    if _custody is not None and (
        type(_custody) is not _CaptureFileDescriptors or _custody.close_failed
    ):
        raise ValueError("invalid_mobile_preservation_custody")
    pin = bootstrap.pinned_directory if _custody is None else _custody.pinned_directory
    try:
        resolved_root = root.resolve(strict=True)
        with pin(resolved_root.parent) as parent:
            info = os.stat(resolved_root.name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        # An absent root holds nothing (TASK-42000: e.g. a registered file a
        # Replace has since retired). Containment is only positive evidence,
        # so absence grants nothing beneath the root. A deleted file root
        # (TASK-42115) still scopes exactly its own path, as a present file
        # root scopes its object.
        return _deleted_file_root_scopes(root, selected, _custody=_custody)
    resolved_selected = selected.resolve()
    if stat.S_ISDIR(info.st_mode):
        return (
            resolved_selected == resolved_root
            or resolved_root in resolved_selected.parents
        )
    if not stat.S_ISREG(info.st_mode):
        return False
    try:
        selected_info = os.stat(resolved_selected)
    except FileNotFoundError:
        return False
    return (info.st_dev, info.st_ino) == (selected_info.st_dev, selected_info.st_ino)


def _deleted_file_root_scopes(root: Path, selected: Path, *, _custody=None) -> bool:
    """Whether ``selected`` is exactly ``root``, a deleted file root (TASK-42115).

    It always reads the registry under ``default_bootstrap_root()``: callers do
    not pass their authority, so under any other authority every absent root
    stays strict and holds nothing.
    """
    from .admission import _price_paths
    from .effective_roots import registered_deleted_file_roots
    from .mobile_preview_budget import read_options

    budget, _custody = read_options(custody=_custody)
    _price_paths((root, selected), budget, copies=4)
    try:
        if selected.resolve() != root.parent.resolve(strict=True) / root.name:
            return False
    except (OSError, RuntimeError):
        return False
    return root in registered_deleted_file_roots(
        bootstrap.default_bootstrap_root(), _read_budget=budget, _custody=_custody
    )


def _contains_capture_path(roots: Iterable[Path], selected: Path) -> bool:
    """Try likely roots first, retaining native checks and physical alias fallback."""
    candidates = {selected, *selected.parents}
    ordered = sorted(roots, key=lambda root: root not in candidates)
    return any(_contains_owned_path(root, selected) for root in ordered)


#: Fixed files beside a bound ``config.toml`` that are config companions,
#: never roots of their own: owner -> {local id: leaf}. TASK-42115: the pet
#: owner has two (its pet file and the seed-once marker).
_CONFIG_CAPTURE_LEAVES = {
    "ui.state": {"": "ui_state.toml"},
    "ui.emoji_recents": {"": "recent_emojis.json"},
    "runtime.source_state": {"": "runtime_policy.json"},
    "tamagotchi.config": {
        "": "tamagotchi_pets.json",
        "seeded": "tamagotchi_pets.seeded",
    },
}


#: Fixed leaves an owner lists only while they exist, so a missing target row
#: stands for absence (TASK-42115: the pet's seed-once marker).
_CONFIG_ROWLESS_LEAVES = frozenset({("tamagotchi.config", "seeded")})


def _rowless_config_leaf(owner, logical_id):
    """Whether ``logical_id`` is a leaf its owner lists only while it exists."""
    parts = logical_id.split(":", 3)
    return (
        _config_leaf(owner, logical_id) is not None
        and len(parts) == 4
        and (owner, parts[3]) in _CONFIG_ROWLESS_LEAVES
    )


def _config_leaf(owner, logical_id):
    """The fixed config leaf of ``owner``'s ``logical_id``, or None.

    Args:
        owner: A storage owner ID.
        logical_id: ``profile:<id>:<owner>``, plus ``:<local id>`` for a
            second leaf of the same owner.

    Returns:
        The leaf's file name, or None when the ID is not one of its leaves.
    """
    leaves = _CONFIG_CAPTURE_LEAVES.get(owner)
    parts = logical_id.split(":", 3)
    if leaves is None or len(parts) < 3 or parts[0] != "profile" or parts[2] != owner:
        return None
    return leaves.get(parts[3] if len(parts) == 4 else "")


def _mobile_discovery_pending(root, names, selected):
    """Allow passive generation reads only inside this operation's native scope."""
    scope = getattr(_local, "discovery_scope", None)
    if (
        type(scope) is not _DiscoveryScope
        or type(scope.session) is not MaintenanceSession
    ):
        return False
    if not any(issued is scope for issued in scope.session._scopes):
        return False
    scope.check()
    session = scope.session
    journal = getattr(session, "_mobile_journal", None)
    if journal is None or root != session._control.parent:
        return False
    from .journal import _mobile_state

    with journal._locked(exclusive=False) as fd:
        records = journal._records(fd)
    prepared, _ = _mobile_state(records)
    control_records._mobile_pending(session, journal, prepared)
    return str(selected) in {
        prepared.source_selector,
        prepared.target_selector,
    } and set(names or ()) <= set(prepared.namespaces) <= set(session._names)


def _config_capture_bindings(
    root, selectors, *, _mobile_session=None, _read_budget=None, _custody=None
):
    """Observe every bound selector that can write requested config siblings."""
    from .mobile_preview_budget import path_cost, read_options

    _read_budget, _custody = read_options(_read_budget, _custody)
    if _read_budget is not None:
        _read_budget.container(3 * len(selectors))
        for path in selectors:
            _read_budget.reserve(path_cost(path, copies=3))
    pending, profiles = bootstrap._records(
        root, _budget=_read_budget, _custody=_custody
    )
    if _read_budget is not None:
        _read_budget.container(3 * len(profiles))
        for row in profiles:
            _read_budget.reserve(1024 + 16 * len(row["selector"]))
    requested = {str(lexical_path(path)) for path in selectors}
    parents = {
        Path(row["selector"]).parent for row in profiles if row["selector"] in requested
    }
    if not parents:
        return ()
    if pending:
        if type(_mobile_session) is not MaintenanceSession:
            raise bootstrap.RecoveryRequired("capture_config_scope_changed")
        _mobile_session._check()
        journal = getattr(_mobile_session, "_mobile_journal", None)
        if journal is None:
            raise bootstrap.RecoveryRequired("mobile_native_preparation_required")
        from .journal import _mobile_state

        with journal._locked(exclusive=False) as fd:
            records = journal._records(fd)
        prepared, _ = _mobile_state(records)
        control_records._mobile_pending(_mobile_session, journal, prepared)
        if root != _mobile_session._control.parent or requested != {
            prepared.source_selector,
            prepared.target_selector,
        }:
            raise bootstrap.RecoveryRequired("capture_config_scope_changed")
    registry = bootstrap._registry(root, _budget=_read_budget, _custody=_custody)
    result = []
    for row in profiles:
        if _read_budget is not None:
            _read_budget.reserve(512 + 16 * len(row["selector"]))
        selector = Path(row["selector"])
        if selector.parent not in parents:
            continue
        if (
            bootstrap._binding(
                selector, profiles, registry, _budget=_read_budget, _custody=_custody
            )
            != row
        ):
            raise bootstrap.RecoveryRequired("capture_config_scope_changed")
        with (
            bootstrap.pinned_directory(selector.parent)
            if _custody is None
            else _custody.pinned_directory(selector.parent)
        ) as parent:
            info = os.fstat(parent)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise bootstrap.RecoveryRequired("capture_config_parent_unsafe")
            result.append((row, (info.st_dev, info.st_ino, info.st_mode)))
    return tuple(result)


def _config_capture_sources(
    root, selectors, bindings, *, _read_budget=None, _custody=None
):
    """Derive only installed fixed leaves; foreign registry aliases still refuse."""
    from .mobile_preview_budget import path_cost, read_options
    from .service_storage import default_control_root, work_root

    _read_budget, _custody = read_options(_read_budget, _custody)
    if _read_budget is not None:
        _read_budget.reserve(4096 + path_cost(root, copies=4))
        _read_budget.container(len(selectors) + len(bindings))
        for path in selectors:
            _read_budget.reserve(path_cost(path, copies=3))

    requested = {str(lexical_path(path)) for path in selectors}
    registry = bootstrap._registry(root, _budget=_read_budget, _custody=_custody)
    controls = (root, default_control_root(), work_root(default_control_root()))
    result = []
    for row, parent_identity in bindings:
        if _read_budget is not None:
            _read_budget.container(len(registry))
            _read_budget.reserve(1024 + 16 * len(row["selector"]))
            for raw in row["roots"]:
                _read_budget.reserve(512 + 16 * len(raw))
        if row["selector"] not in requested:
            continue
        # Related profiles are held for exclusion, never adopted as ownership.
        foreign = [
            entry for name, entry in registry.items() if name not in row["namespaces"]
        ]
        selector = Path(row["selector"])
        if not _contains_capture_path(map(Path, row["roots"]), selector):
            raise bootstrap.RecoveryRequired("capture_config_scope_changed")
        for owner, leaf in (
            (owner, leaf)
            for owner, leaves in _CONFIG_CAPTURE_LEAVES.items()
            for leaf in leaves.values()
        ):
            if _read_budget is not None:
                _read_budget.reserve(
                    path_cost(selector, copies=8) + 4096 + 64 * len(leaf)
                )
                for entry in foreign:
                    _read_budget.value(entry)
                    for raw in entry["roots"]:
                        _read_budget.reserve(512 + 32 * len(raw))
                    for token in entry["historical"]:
                        _read_budget.reserve(512 + 32 * len(token))
            path = selector.parent / leaf
            tokens = {"path:" + str(path), "path:" + str(path.resolve())}
            try:
                info = os.stat(path, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_nlink != 1
                    or info.st_uid != os.geteuid()
                    or info.st_mode & 0o077
                ):
                    raise bootstrap.RecoveryRequired("capture_config_source_unsafe")
                tokens.add(bootstrap.inode_token(info))
            if any(bootstrap._overlap(path, control) for control in controls) or any(
                tokens.intersection(bootstrap.identity_view(entry["historical"]))
                or any(bootstrap._overlap(path, Path(p)) for p in entry["roots"])
                or any(
                    bootstrap._overlap(path, Path(token[5:]))
                    for token in entry["historical"]
                    if token.startswith("path:")
                )
                for entry in foreign
            ):
                raise bootstrap.RecoveryRequired("capture_config_scope_changed")
            result.append((path, owner, selector, parent_identity))
    return tuple(result)


def _session_config_sources(session, inventory):
    """Fixed config leaves of the selectors a maintenance session holds bound.

    TASK-42115: a Replace or rollback session reads a leaf created after the
    binding (no root of its own) as a companion of its held selector. The
    session's exclusive namespaces are the authority; the leaf still refuses a
    foreign registry claim (``_config_capture_sources``).
    """
    root = session._control.parent
    _, profiles = bootstrap._records(root)
    selectors = {
        item.path
        for item in inventory.items
        if item.owner == "config" and item.status == "included"
    }
    bindings = tuple(
        (row, None)
        for row in profiles
        if Path(row["selector"]) in selectors
        and set(row["namespaces"]) <= set(session._names)
    )
    return _config_capture_sources(
        root, tuple(Path(row["selector"]) for row, _ in bindings), bindings
    )


def _config_capture_item(item, inventory, sources):
    """Require the installed rediscovered file's exact config dependency."""
    for path, owner, selector, _ in sources:
        if item.path != path or item.owner != owner:
            continue
        if _config_leaf(owner, item.logical_id) == path.name and any(
            row.owner == "config"
            and row.path == selector
            and item.dependencies == (row.logical_id,)
            and item.metadata is not None
            and item.metadata.kind == "file"
            and item.metadata.policy == "private"
            for row in inventory.items
        ):
            return True
    return False


def _config_capture_file(sources, selected, owner_id, info):
    """Read-only discovery checks the exact leaf and its observed private parent."""
    for path, owner, _, identity in sources:
        if selected != path or owner_id != owner:
            continue
        with bootstrap.pinned_directory(path.parent) as parent:
            current = os.fstat(parent)
            leaf = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if (
                (current.st_dev, current.st_ino, current.st_mode) != identity
                or not stat.S_ISREG(leaf.st_mode)
                or leaf.st_nlink != 1
                or leaf.st_uid != os.geteuid()
                or leaf.st_mode & 0o077
                or (leaf.st_dev, leaf.st_ino) != (info.st_dev, info.st_ino)
            ):
                raise bootstrap.RecoveryRequired("capture_config_source_changed")
        return True
    return False


# ---------------------------------------------------------------------------
# Reusable admission evidence (PERF-07/08; ADR-126 amendment, 2026-09-29).
#
# An ordinary acquisition may reuse the *allowed* result of an unmodified
# derivation while every stamp below is identical when re-observed on the same
# call. Posture stamps cover every path component the derivation walks; content
# stamps cover the records, registry, marker, selector and qualification file.
# Evidence becomes reusable only after two consecutive full derivations bracket
# identical stamps with content change times at least _EVIDENCE_SETTLE_NS old.
# Any mismatch runs the unmodified derivation, the only source of refusals.
# All evidence state is read and written under _lock; nothing relies on the
# GIL for atomicity (free-threaded builds, PEP 779).
# ---------------------------------------------------------------------------

#: Kill switch. The oracle test compares both settings after each mutation.
_EVIDENCE_REUSE = True
#: A content change must be this old before evidence over it is trusted.
_EVIDENCE_SETTLE_NS = 1_000_000_000
#: Per-path containment evidence kept per hold (LRU).
_EVIDENCE_PATHS_MAX = 256
#: Control-record reads kept per hold (see _control_snapshot).
_CONTROL_READS_MAX = 64
_NOT_BOOTSTRAP_RECORDS = ("admission", "unbound-owner", "projection-dependencies")
_QUALIFICATION_FILE = Path(__file__).with_name("native_qualification.json")


def _posture_of(info) -> tuple | None:
    if info is None:
        return None
    return (
        info.st_dev,
        info.st_ino,
        stat.S_IFMT(info.st_mode),
        stat.S_IMODE(info.st_mode),
        info.st_uid,
    )


def _content_of(info) -> tuple | None:
    if info is None:
        return None
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _posture(path: Path) -> tuple | None:
    """Identity and permission posture, or None when the path is absent."""
    try:
        info = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        return None
    return _posture_of(info)


def _content(path: Path) -> tuple | None:
    """Identity plus change stamps, or None when the path is absent."""
    try:
        info = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        return None
    return _content_of(info)


def _observed_stat(
    path: Path, now: float, window: float, generation: int
) -> tuple[float, object]:
    """One checked stat per path per observation window: ``(began, result)``.

    The stat is taken now by the native layer too (``_native_looks_now``):
    that layer would otherwise hand back a look at a folder above a pin up to
    a second old, and this window on top of it would make two seconds.
    ``generation`` is the one the caller read before it read ``window``.
    """
    with _lock:
        known = _observed_stats.get(path)
        if known is not None and now - known[0] < window:
            return known
    began = time.monotonic()
    try:
        with _native_looks_now():
            info = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        info = None
    with _lock:
        if generation == _observation_generation:
            if len(_observed_stats) >= _OBSERVED_STATS_MAX:
                _observed_stats.clear()
            _observed_stats[path] = (began, info)
    return began, info


def _chain(path: Path) -> tuple[Path, ...]:
    """Every component from the filesystem root down to ``path`` itself."""
    return (*reversed(path.parents), path)


class _Evidence:
    """Stamps over one derivation's inputs; immutable once published on a hold."""

    __slots__ = ("names", "posture", "content", "epoch", "confirmed", "verified_at")

    def __init__(self, names, posture_paths, content_paths):
        self.names = names
        self.posture = tuple((p, _posture(p)) for p in posture_paths)
        self.content = tuple((p, _content(p)) for p in content_paths)
        self.epoch = bootstrap._admission_epoch
        self.confirmed = False
        # time.monotonic() of the last observation that matched these stamps;
        # read and written under _lock (see _current_stamps).
        self.verified_at = _NEVER

    def dependencies(self) -> tuple:
        return (
            tuple(p for p, _ in self.posture),
            tuple(p for p, _ in self.content),
        )

    def stamps(self) -> tuple:
        return (
            tuple(s for _, s in self.posture),
            tuple(s for _, s in self.content),
        )

    def observe(self) -> tuple:
        return (
            tuple(_posture(p) for p, _ in self.posture),
            tuple(_content(p) for p, _ in self.content),
        )

    def settled_before(self, when_ns: int) -> bool:
        return all(
            s is None or s[4] <= when_ns - _EVIDENCE_SETTLE_NS for _, s in self.content
        )


_observing_now = threading.local()


@contextmanager
def fresh_observation():
    """On this thread, look now: no window of any kind inside this block.

    For a read that decides something that must not rest on a look up to a
    second old. Inside a window a record deleted or rewritten by anything but
    this process's own writers stays invisible for up to a second, and the
    OpenAI reconnect review, its approval and its per-request gate all
    accepted an activation record that had just been removed (TASK-40608,
    found 2026-11-22 by ``Tests/Backup_Recovery/test_activation_openai_reconnect.py``).

    Inside the block ``_observation_window()`` is 0, which every reused look
    of the storage layer asks (evidence stamps, control-record reads, path
    resolution, a pinned parent's identity, the volume's writable state, the
    qualification file, and the config posture, data-directory and
    default-root looks of ``profile_paths``), and the native layer stats the
    folders above a pin now and walks from the drive root
    (``windows_files.fresh_stats``). POSIX has no window to turn off.

    Who reads here: ``LLM_Calls.recovery_review._history`` (review, approval,
    each request), ``RAG_Search.generation.query_scope``, every caller of
    ``generation_witnesses._witnesses_now`` and
    ``config_participants.verified_user_data_directory``. The MCP and
    rollback gates and the next item of an admitted response stream keep the
    window (owner decision O3): observing them on every gate cost a Console
    turn 4-6 s on Windows (README 7.7 -> 11.5 s, approved edit 8.1 -> 14.6 s,
    measured 2026-11-22).
    """
    depth = getattr(_observing_now, "depth", 0)
    _observing_now.depth = depth + 1
    try:
        with _native_looks_now():
            yield
    finally:
        _observing_now.depth = depth


def _observation_window() -> float:
    """The window for a reused look on this thread now (0: look now).

    The one switch every reused look of the storage layer asks. There is no
    window inside ``fresh_observation()``, while a local pause is active (a
    backup or restore may be changing what a look would see), or with
    evidence reuse switched off (``_EVIDENCE_REUSE``, the kill switch).
    """
    if getattr(_observing_now, "depth", 0) or _pause is not None or not _EVIDENCE_REUSE:
        return 0.0
    return _EVIDENCE_OBSERVATION_SECONDS


def _current_stamps(entry: _Evidence) -> tuple:
    """Observe the inputs of ``entry`` now, or reuse a recent matching observation.

    With ``_EVIDENCE_OBSERVATION_SECONDS`` at 0 this is ``entry.observe()``.
    Otherwise an observation that matched the published stamps is reused until
    the window ends, so a change made by another process (a permission or owner
    change, or new record bytes) is seen within that window. The window starts
    when the matching observation began, never when it finished. Inside
    ``fresh_observation`` there is no window.
    """
    generation = _observation_generation
    window = _observation_window()
    if not window:
        return entry.observe()
    started = time.monotonic()
    with _lock:
        if started - entry.verified_at < window:
            return entry.stamps()
    # Entries share inputs (the registry, the records, the ancestor chain), so
    # each path is read once per window. The entry is only as fresh as the
    # oldest read it used.
    oldest = started
    posture, content = [], []
    for path, _ in entry.posture:
        began, info = _observed_stat(path, started, window, generation)
        oldest = min(oldest, began)
        posture.append(_posture_of(info))
    for path, _ in entry.content:
        began, info = _observed_stat(path, started, window, generation)
        oldest = min(oldest, began)
        content.append(_content_of(info))
    observed = (tuple(posture), tuple(content))
    if observed == entry.stamps():
        with _lock:
            if generation == _observation_generation and oldest > entry.verified_at:
                entry.verified_at = oldest
    return observed


#: Drive anchor -> time.monotonic() of its last writable observation (Windows).
_writable_volumes: dict[str, float] = {}


def _forget_observations() -> None:
    """Discard every window: each reused look is taken again on its next use.

    Call under _lock. Covers the storage layer's own tables and evidence, the
    config posture, data-directory and default-root looks (``profile_paths``)
    and the qualification file's. The native layer's are discarded with the
    folder pins. A look that began before this call is not kept after it
    (``_observation_generation``).
    """
    global _observation_generation
    _observation_generation += 1
    _writable_volumes.clear()
    _observed_stats.clear()
    _resolutions.clear()
    profile_paths.forget_windows()
    qualification.forget_window()
    for hold in (*_holds.values(), *_retiring_holds):
        for entry in hold.evidence.values():
            entry.verified_at = _NEVER
        for entry in hold.path_evidence.values():
            entry.verified_at = _NEVER
        for entry, _ in hold.derived_evidence.values():
            entry.verified_at = _NEVER


def _no_links(evidence: _Evidence) -> bool:
    """Evidence is never kept over a symlink component (or an absent ancestor)."""
    last = len(evidence.posture) - 1
    return all(
        (s is not None and not stat.S_ISLNK(s[2])) or (s is None and i == last)
        for i, (_, s) in enumerate(evidence.posture)
    )


def _selector_evidence(root, selector, names, roots) -> _Evidence | None:
    """Stamp every input the selector-level derivation read, or None if unsafe."""
    try:
        entries = os.listdir(root)
    except OSError:
        return None
    if any(n.startswith(("pending-", "activation-update-")) for n in entries):
        return None
    admission = root / "admission"
    # TASK34408 checks this fixed intent in each parent, including absence.
    # Permission/identity stamps alone do not notice a new sibling marker.
    ancestor_intents = {
        child.parent / control_records._DIRECTORY_CREATION_INTENT
        for child in (root, *root.parents)
        if child != Path(root.anchor)
    }
    content = [
        root,
        admission,
        admission / "registry.json",
        admission / "registry.lock",
        root / "unbound-owner",
        _QUALIFICATION_FILE,
        *sorted(ancestor_intents),
        *sorted(root / n for n in entries if n not in _NOT_BOOTSTRAP_RECORDS),
    ]
    # The selector is an input even when unbound: a profile whose fingerprint
    # stopped matching binds again once the selector is restored.
    walked = [root, admission, selector.parent]
    if names != (UNBOUND_NAMESPACE,):
        if roots is None or not all(os.path.lexists(r) for r in roots):
            return None  # absence-proved roots are never reused
        walked.extend(roots)
    posture = sorted({p for target in walked for p in _chain(Path(target))})
    evidence = _Evidence(names, posture, (*content, selector))
    posture_ok = all(
        s is not None and not stat.S_ISLNK(s[2]) for _, s in evidence.posture
    )
    # An absent selector is observed as absent; its appearance is a mismatch.
    content_ok = all(
        s is None if p in ancestor_intents else s is not None or p == selector
        for p, s in evidence.content
    )
    return evidence if posture_ok and content_ok else None


def _path_evidence(names, selected: Path) -> _Evidence | None:
    """Stamp the admitted path's chain (the containment check's only input)."""
    evidence = _Evidence(names, _chain(selected), ())
    return evidence if _no_links(evidence) else None


def _control_snapshot(root: Path, key: tuple, read):
    """Reuse one control-record read while its inputs are verified unchanged.

    TASK-40608 D1, Windows only. The registry and the bootstrap records are
    read by the admission derivation, by every activation check, by the config
    scopes and by the maintenance probe, each time through a verified folder
    walk. Their bytes, their folders and every ancestor are exactly the inputs
    the live hold's confirmed selector evidence stamps, so while that evidence
    is current (same epoch, stamps equal inside the observation window) a read
    returns a private copy of the previous result. Any other state reads the
    files: no serving hold, unconfirmed or changed evidence, a local pause, a
    maintenance thread, or the kill switch.

    Args:
        root: The bootstrap root the read is for.
        key: The reader and its options.
        read: The unmodified reader. Its exceptions are never kept.
    """
    if not _observation_window() or not _EVIDENCE_REUSE:
        return read()
    selector = str(effective_config_path())
    with _lock:
        hold = _holds.get((os.getpid(), str(root)))
        evidence = (
            hold.evidence.get(selector)
            if _pause is None
            and not getattr(_local, "admitted", False)
            and _hold_serving(hold)
            else None
        )
        if (
            evidence is None
            or not evidence.confirmed
            or evidence.epoch != bootstrap._admission_epoch
            or evidence.names != hold.names
        ):
            evidence = None
    if evidence is None:
        return read()
    try:
        current = _current_stamps(evidence) == evidence.stamps()
    except (OSError, ValueError):
        current = False
    if not current:
        return read()
    with _lock:
        known = hold.control_reads.get(key)
        if (
            known is not None
            and known[0] is evidence
            and evidence.epoch == bootstrap._admission_epoch
        ):
            hold.control_reads.move_to_end(key)
            return copy.deepcopy(known[1])
    value = read()
    with _lock:
        if (
            _holds.get(hold.key) is hold
            and hold.evidence.get(selector) is evidence
            and evidence.epoch == bootstrap._admission_epoch
            and _pause is None
        ):
            hold.control_reads[key] = (evidence, copy.deepcopy(value))
            hold.control_reads.move_to_end(key)
            while len(hold.control_reads) > _CONTROL_READS_MAX:
                hold.control_reads.popitem(last=False)
    return value


if os.name == "nt":
    bootstrap._control_snapshot = _control_snapshot


def _hold_serving(hold) -> bool:
    return (
        hold is not None
        and hold.ready.is_set()
        and hold.error is None
        and not hold.stop.is_set()
    )


def _mount_read_only(path: Path) -> bool:
    """Qualification refuses a read-only mount; the reuse path must too."""
    if os.name == "nt":
        # One drive-root open; reused inside the observation window like any
        # other positive stamp (a volume is not remounted under open handles).
        key = Path(path).anchor
        generation = _observation_generation
        window = _observation_window()
        started = time.monotonic()
        with _lock:
            known = _writable_volumes.get(key)
            if known is not None and started - known < window:
                return False
        try:
            read_only = volume_read_only(path)
        except (OSError, ValueError):
            # A look made now that fails ends the kept answer as well.
            with _lock:
                _writable_volumes.pop(key, None)
            return True
        with _lock:
            if read_only:
                _writable_volumes.pop(key, None)
            elif window and generation == _observation_generation:
                _writable_volumes[key] = started
        return read_only
    statvfs = getattr(os, "statvfs", None)
    if statvfs is None:
        return True
    try:
        return bool(statvfs(path).f_flag & getattr(os, "ST_RDONLY", 1))
    except OSError:
        return True


def _selected_paths(path, related_paths) -> tuple[Path, ...]:
    return tuple(
        selected
        for selected in ((lexical_path(path) if path is not None else None), *related_paths)
        if selected is not None
    )


def _ordinary_hold(authority=None, lease=None):
    """Select only an actual serving ordinary owner; never create authority."""
    with _lock:
        if (
            not _EVIDENCE_REUSE
            or _pause is not None
            or getattr(_local, "admitted", False)
        ):
            return None
        if lease is not None:
            if lease not in _live_leases:
                return None
            hold = _holds.get(lease._key)
        else:
            hold = next((h for h in _holds.values() if h.authority is authority), None)
        return hold if _hold_serving(hold) and hold.key[0] == os.getpid() else None


def _derived_before(hold, key):
    """Observe existing complete inputs before their next original derivation."""
    epoch = bootstrap._admission_epoch
    with _lock:
        item = hold.derived_evidence.get(key) if hold is not None else None
    if item is None:
        return epoch, None
    entry, _ = item
    try:
        return epoch, (entry, _current_stamps(entry), time.time_ns())
    except OSError:
        return epoch, None


def _derived_reuse(hold, key, before):
    """Borrow a defensive copy only after current full stamps and owner checks."""
    epoch, observed = before
    if hold is None or observed is None or _mount_read_only(Path(hold.key[1]).parent):
        return False, None
    entry, stamps, _ = observed
    with _lock:
        item = hold.derived_evidence.get(key)
        if (
            item is None
            or item[0] is not entry
            or not entry.confirmed
            or entry.names != hold.names
            or stamps != entry.stamps()
            or epoch != entry.epoch
            or epoch != bootstrap._admission_epoch
            or _ordinary_hold(hold.authority) is not hold
        ):
            return False, None
        hold.derived_evidence.move_to_end(key)
        return True, copy.deepcopy(item[1])


def _note_derived(hold, key, entry, value, before):
    """Keep existing evidence bounded and confirm two bracketed positive reads."""
    if hold is None:
        return
    epoch, observed = before
    with _lock:
        if _ordinary_hold(hold.authority) is not hold:
            return
        if entry is None:
            hold.derived_evidence.pop(key, None)
            return
        current = hold.derived_evidence.get(key)
        if (
            current is not None
            and current[0].confirmed
            and current[0].epoch == entry.epoch
            and current[0].names == entry.names
            and current[0].dependencies() == entry.dependencies()
            and current[0].stamps() == entry.stamps()
        ):
            # A concurrent cold reader cannot demote already-confirmed inputs.
            hold.derived_evidence.move_to_end(key)
            return
        previous, stamps, when = observed or (None, None, 0)
        entry.confirmed = (
            previous is not None
            and previous.epoch == entry.epoch
            and previous.names == entry.names
            and previous.dependencies() == entry.dependencies()
            and previous.stamps() == stamps == entry.stamps()
            and epoch == entry.epoch == bootstrap._admission_epoch
            and entry.settled_before(when)
        )
        hold.derived_evidence[key] = entry, copy.deepcopy(value)
        hold.derived_evidence.move_to_end(key)
        while len(hold.derived_evidence) > _EVIDENCE_PATHS_MAX:
            hold.derived_evidence.popitem(last=False)


def _metadata_evidence(hold, paths=(), *, registry=None, records=None):
    """Complete ordinary metadata inputs, including foreign and historical roots.

    Unknown/absent/aliased dependencies deliberately keep the original path fresh.
    This collector never proves admission: callers supply a positive derivation.
    """
    if hold is None:
        return None
    root, selector = Path(hold.key[1]), effective_config_path()
    try:
        registry = bootstrap._registry(root) if registry is None else registry
        pending, profiles, associations = (
            bootstrap._control_records(root) if records is None else records
        )
        if (
            pending
            or registry is None
            or any(
                row.get("pending") or row.get("proposed") for row in registry.values()
            )
        ):
            return None
        roots = {Path(p) for row in registry.values() for p in row["roots"]}
        roots.update(
            Path(p) for row in profiles + associations for p in row.get("roots", ())
        )
        historical = {
            Path(token[5:])
            for row in registry.values()
            for token in row.get("historical", ())
            if token.startswith("path:")
        }
        # Resolution is consulted by source-scope admission even with unchanged
        # registry bytes. Complete no-link chains, or no reusable evidence.
        walked = roots | historical | {Path(p) for p in paths}
        content = []
        for row in profiles + associations:
            witness = row.get("activation")
            if witness:
                from .activation import ActivationStore

                store = ActivationStore(Path(witness["store_root"]))
                generation = store._generation(witness["generation"])
                walked.update((store.root, generation))
                content.append(generation / "required.json")
        if not all(os.path.lexists(p) for p in roots | historical):
            return None
        base = _selector_evidence(root, selector, hold.names, tuple(roots))
        if base is None:
            return None
        posture = sorted(
            {p for target in walked for p in _chain(target)}
            | {p for p, _ in base.posture}
        )
        evidence = _Evidence(
            hold.names, posture, tuple(p for p, _ in base.content) + tuple(content)
        )
        # A selected source can have an absent leaf, but no missing ancestor or
        # historical chain may be silently omitted from the complete inputs.
        optional = {Path(p) for p in paths}
        if any(
            s is None and p not in optional or s is not None and stat.S_ISLNK(s[2])
            for p, s in evidence.posture
        ):
            return None
        # Only the fixed creation-intent absences validated by the selector
        # may be missing. Re-observation must still find each marker absent.
        ancestor_intents = {
            child.parent / control_records._DIRECTORY_CREATION_INTENT
            for child in (root, *root.parents)
            if child != Path(root.anchor)
        }
        if any(
            stamp is not None
            if dependency in ancestor_intents
            else stamp is None and dependency != selector
            for dependency, stamp in evidence.content
        ):
            return None
        return evidence
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _reuse_evidence(root, selector, path, related_paths, check, execution_selection):
    """Return a lease from confirmed evidence, or None to run the derivation.

    Like the derivation, the lease is counted before the final revalidation, so a
    drain that starts meanwhile sees it. Every stamp and the admission epoch are
    then observed again; any difference closes the lease and falls back.
    """
    key = (os.getpid(), str(root))
    selected = _selected_paths(path, related_paths)
    with _lock:
        hold = _holds.get(key)
        if not _hold_serving(hold):
            return None
        evidence = hold.evidence.get(str(selector))
        if (
            evidence is None
            or not evidence.confirmed
            or evidence.epoch != bootstrap._admission_epoch
            or evidence.names != hold.names
        ):
            return None
        bound = evidence.names != (UNBOUND_NAMESPACE,)
        per_path = []
        fresh_children = []
        for item in selected if bound else ():
            entry = hold.path_evidence.get((str(selector), str(item)))
            if (
                entry is None
                or not entry.confirmed
                or entry.epoch != bootstrap._admission_epoch
            ):
                # A new history temporary (or another fresh child) may borrow
                # ONLY a twice-derived directory containment proof. Its own
                # full current chain/leaf is observed again after counting.
                directory_key = ("directory", str(selector), str(item.parent))
                directory = hold.path_evidence.get(directory_key)
                if (
                    directory is None
                    or not directory.confirmed
                    or directory.epoch != bootstrap._admission_epoch
                ):
                    return None
                hold.path_evidence.move_to_end(directory_key)
                per_path.append(directory)
                fresh_children.append(item)
            else:
                hold.path_evidence.move_to_end((str(selector), str(item)))
                per_path.append(entry)
    # Snapshot only under _lock. New child stamps, like final observations,
    # perform filesystem work outside the coordinator lock.
    for item in fresh_children:
        try:
            entry = _path_evidence(hold.names, item)
        except (OSError, ValueError):
            if os.name != "nt":
                raise
            # A checked Windows stat refuses what lstat merely reports (a
            # reparse point, a non-NTFS volume): leave it to the derivation.
            return None
        if entry is None:
            return None
        per_path.append(entry)
    if _mount_read_only(root.parent):
        return None
    with _lock:
        check()
    if getattr(_local, "admitted", False):
        raise bootstrap.RecoveryRequired("maintenance_requires_owner_capability")
    with _lock:
        check()
        if (
            _holds.get(key) is not hold
            or not _hold_serving(hold)
            or hold.evidence.get(str(selector)) is not evidence
            or evidence.epoch != bootstrap._admission_epoch
        ):
            return None
        hold.count += 1
        token = StorageLease(key)
        token._execution_selection = execution_selection
    # Native filesystem observation never runs under the coordinator lock.
    try:
        unchanged = (
            _current_stamps(evidence) == evidence.stamps()
            and all(_current_stamps(entry) == entry.stamps() for entry in per_path)
            and evidence.epoch == bootstrap._admission_epoch
        )
    except BaseException as error:
        token.close()  # as the derivation does: a counted lease never leaks
        if os.name == "nt" and isinstance(error, (OSError, ValueError)):
            return None  # the derivation is the only source of refusals
        raise
    if not unchanged:
        token.close()
        return None
    return token


def _observe_candidates(root, selector, path, related_paths):
    """Before a derivation, re-observe the evidence it may confirm."""
    key = (os.getpid(), str(root))
    epoch = bootstrap._admission_epoch
    with _lock:
        hold = _holds.get(key)
        if hold is None:
            return epoch, {}
        wanted = {str(selector): hold.evidence.get(str(selector))}
        for item in _selected_paths(path, related_paths):
            wanted[(str(selector), str(item))] = hold.path_evidence.get(
                (str(selector), str(item))
            )
            directory_key = ("directory", str(selector), str(item.parent))
            wanted[directory_key] = hold.path_evidence.get(directory_key)
    now = time.time_ns()
    try:
        return epoch, {
            name: (entry, entry.observe(), now)
            for name, entry in wanted.items()
            if entry is not None
        }
    except (OSError, ValueError):
        if os.name != "nt":
            raise
        return epoch, {}  # nothing observed: this derivation confirms nothing


def _note_evidence(hold, root, selector, path, related_paths, names, roots, before):
    """Publish post-derivation stamps; confirm them if they bracket the derivation."""
    epoch_before, observations = before
    fresh = {str(selector): _selector_evidence(root, selector, names, roots)}
    if names != (UNBOUND_NAMESPACE,):
        items = _selected_paths(path, related_paths)
        for item in items:
            fresh[(str(selector), str(item))] = _path_evidence(names, item)
        if roots is not None:
            for parent in {item.parent for item in items}:
                # This is a separate original containment derivation for the
                # directory itself, never inference from a file-only root.
                if _contains_capture_path((*roots, selector), parent):
                    fresh[("directory", str(selector), str(parent))] = _path_evidence(
                        names, parent
                    )
    with _lock:
        if _holds.get(hold.key) is not hold or hold.names != names:
            return
        for name, entry in fresh.items():
            store = hold.evidence if isinstance(name, str) else hold.path_evidence
            if entry is None:
                store.pop(name, None)
                continue
            current = store.get(name)
            if (
                current is not None
                and current.confirmed
                and current.epoch == entry.epoch
                and current.names == entry.names
                and current.dependencies() == entry.dependencies()
                and current.stamps() == entry.stamps()
            ):
                # Concurrent derivations over unchanged inputs must not replace
                # confirmed evidence with a fresh, unconfirmed copy of itself.
                if store is hold.path_evidence:
                    store.move_to_end(name)
                continue
            # Sound when this derivation was bracketed by identical stamps over
            # the same inputs: observed before it, and observed again after.
            previous, observed, observed_at = observations.get(name, (None, None, 0))
            entry.confirmed = (
                bootstrap._admission_epoch == epoch_before == entry.epoch
                and previous is not None
                and previous.names == entry.names
                and previous.dependencies() == entry.dependencies()
                and previous.stamps() == observed == entry.stamps()
                and entry.settled_before(observed_at)
            )
            store[name] = entry
            if store is hold.path_evidence:
                store.move_to_end(name)
                while len(store) > _EVIDENCE_PATHS_MAX:
                    store.popitem(last=False)


def _scope(
    root: Path,
    selector: Path,
    path: Path | None,
    *,
    startup_attempt=None,
    authority=None,
    related_paths: tuple[Path, ...] = (),
) -> tuple[str, ...]:
    pending, profiles = bootstrap._records(root)
    registry = bootstrap._registry(root)
    binding = bootstrap._binding(selector, profiles, registry) if profiles else None
    if type(startup_attempt) is _StartupReacquisition:
        _StartupReacquisition.check(startup_attempt, path)
        pause = startup_attempt.pause
        if (
            startup_attempt not in _pending_acquisitions
            or authority is None
            or authority._identity != pause._startup_source[3]
        ):
            raise bootstrap.RecoveryRequired("startup_scope_changed")
        if pause._startup_roots is not None:
            previous = next(
                (r for r in profiles if r["selector"] == str(selector)), None
            )
            if (
                previous is None
                or tuple(previous["namespaces"]) != pause._startup_source[2]
                or tuple(previous["roots"]) != pause._startup_roots
            ):
                raise bootstrap.RecoveryRequired("startup_scope_changed")
            if binding is None and not pending:
                # Continue only the retired owner's unchanged mapping. This does
                # not update persisted enrollment or admit any ordinary caller.
                snapshot = dict(previous, fingerprint=bootstrap._fingerprint(selector))
                binding = bootstrap._binding(selector, [snapshot], registry)
    if binding is None and not pending:
        live = _holds.get((os.getpid(), str(root)))
        previous = next((r for r in profiles if r["selector"] == str(selector)), None)
        if (
            live is not None
            and previous is not None
            and live.names == tuple(previous["namespaces"])
        ):
            # Existing owners continue only inside their original verified mapping.
            # New process enrollment still requires the saved config fingerprint.
            snapshot = dict(previous, fingerprint=bootstrap._fingerprint(selector))
            binding = bootstrap._binding(selector, [snapshot], registry)
    if binding is None:
        if pending:
            raise bootstrap.RecoveryRequired("recovery_scope_uncertain")
        return (UNBOUND_NAMESPACE,)
    from .bootstrap import effective_roots

    roots = effective_roots(
        binding["roots"],
        (registry[name] for name in binding["namespaces"]),
    )
    if startup_attempt is not None:
        # The DECLARED roots, not the effective ones: effective_roots drops an
        # absence-proved alias, and that proof is no stamp -- the alias can
        # reappear (e.g. as a FIFO) without changing its parent's posture. An
        # absent declared root makes _selector_evidence refuse to record.
        startup_attempt.scope_roots = tuple(
            dict.fromkeys(Path(r) for r in binding["roots"])
        )
    for selected in (path, *related_paths):
        if selected is not None and not _contains_capture_path(
            (*roots, Path(binding["selector"])), selected
        ):
            raise bootstrap.RecoveryRequired("storage_scope_not_enrolled")
    return tuple(binding["namespaces"])


def acquire_storage(
    path: Path | None = None, *, related_paths: tuple[Path, ...] = ()
) -> StorageLease:
    """Admit every operation path under one native group, without creating files.

    Companion paths receive the same pre/post-lock scope checks as the primary.
    The returned lease's borrowable execution selection remains the primary path.
    """
    attempt = _Acquisition()
    try:
        return _acquire_storage(path, attempt, related_paths=related_paths)
    except bootstrap.RecoveryRequired:
        raise
    except (OSError, ValueError, RuntimeError):
        raise bootstrap.RecoveryRequired("storage_admission_unavailable") from None
    finally:
        attempt.close()


def _acquire_storage(
    path: Path | None, attempt: _Acquisition, *, related_paths: tuple[Path, ...] = ()
) -> StorageLease:
    """Check fixed evidence and hold declared scope before any owned open/write.

    An ordinary seam used inside maintenance refuses promptly; later capture owners
    need a separately validated capability, never a boolean bypass here.
    """
    if _forked_with_owners:
        raise bootstrap.RecoveryRequired("forked_owner_restart_required")
    root = bootstrap.default_bootstrap_root()
    selector = effective_config_path()
    related_paths = tuple(lexical_path(selected) for selected in related_paths)

    def check():
        for selected in (path, *related_paths):
            attempt.check(selected)

    execution_selection = _execution_selection_for(path)
    if execution_selection[1:3] != (root, selector):
        raise bootstrap.RecoveryRequired("execution_selection_changed")
    with _lock:
        check()
        if (
            attempt.operation is not None
            and attempt.operation.key is not None
            and attempt.operation.key != (os.getpid(), str(root))
        ):
            raise bootstrap.RecoveryRequired("operation_native_scope_changed")
    before = None
    if _EVIDENCE_REUSE and type(attempt) is _Acquisition:
        reused = _reuse_evidence(
            root, selector, path, related_paths, check, execution_selection
        )
        if reused is not None:
            return reused
        before = _observe_candidates(root, selector, path, related_paths)
    with attempt.initializing(root, path):
        check()
        allowed, reason = bootstrap.startup_permission(selector, root)
        if not allowed:
            raise bootstrap.RecoveryRequired(reason)
        if getattr(_local, "admitted", False):
            raise bootstrap.RecoveryRequired("maintenance_requires_owner_capability")
        existing = root.parent
        while not existing.exists():
            existing = existing.parent
        allowed, reason = qualified_for("admission", existing)
        if not allowed:
            # Preserve a positively disjoint startup decision, while still limiting
            # each owner path to its verified scope. Native unavailability is not a
            # conflict with an unrelated operation and never qualifies maintenance.
            _scope(
                root, selector, lexical_path(path) if path is not None else None,
                related_paths=related_paths,
            )
            allowed, reason = bootstrap.startup_permission(selector, root)
            if not allowed:
                raise bootstrap.RecoveryRequired(reason)
            with _lock:
                check()
                token = StorageLease(None)
                token._execution_selection = execution_selection
                return token
        # Opening existing authority can wait on the registry. Retiring unrelated
        # owners must remain possible while that or a native gate is contended.
        authority = admission_authority(root)
    with _lock:
        check()
        names = _scope(
            root,
            selector,
            lexical_path(path) if path is not None else None,
            startup_attempt=attempt,
            authority=authority,
            related_paths=related_paths,
        )
        key = (os.getpid(), str(root))
        hold = _holds.get(key)
        if hold is not None and names != hold.names:
            raise bootstrap.RecoveryRequired("close_owners_before_scope_change")
        if hold is None:
            hold = _Hold(authority, names, key)
            _holds[key] = hold
        hold.count += 1
        token = StorageLease(key)
        token._execution_selection = execution_selection
    # Count pending acquisitions before dropping the lock: a drain must see
    # them, and another acquiring thread must share this same native hold.
    try:
        while not hold.ready.wait(0.01):
            with _lock:
                check()
        if hold.error is not None:
            raise bootstrap.RecoveryRequired("storage_admission_unavailable")
        # Enrollment races an unbound selection. Revalidate after acquiring its
        # lease; never enter on a stale pre-enrollment decision.
        with _lock:
            check()
            allowed, reason = bootstrap.startup_permission(selector, root)
            if not allowed:
                raise bootstrap.RecoveryRequired(reason)
            if (
                _scope(
                    root,
                    selector,
                    lexical_path(path) if path is not None else None,
                    startup_attempt=attempt,
                    authority=authority,
                    related_paths=related_paths,
                )
                != names
            ):
                raise bootstrap.RecoveryRequired("storage_scope_changed")
        if before is not None:
            try:
                _note_evidence(
                    hold, root, selector, path, related_paths, names,
                    attempt.scope_roots, before,
                )
            except (OSError, ValueError):
                if os.name != "nt":
                    raise
                # Stamps are optional evidence. A checked Windows stat that
                # refuses (reparse point, non-NTFS, a path shape) publishes none.
        return token
    except BaseException:
        token.close()
        raise


def admit_startup() -> None:
    """Keep process enrollment from before runtime imports through process exit."""
    attempt = _Acquisition()
    try:
        _admit_startup(attempt)
    finally:
        attempt.close()


def _startup_refusal(error: bootstrap.RecoveryRequired) -> str:
    """Say which registered location is gone when that is why storage refused.

    TASK-34100.16.1 review v5r2: a folder a backup had registered, removed
    later, refused every start as a bare ``storage_admission_unavailable``.
    ADR-126 still refuses it (TASK-34100.16.1.4); this only names it.
    """
    text = "Recovery required: " + str(error)
    if str(error) != "storage_admission_unavailable":
        return text
    try:
        from .effective_roots import absent_strict_roots

        registry = bootstrap._registry(bootstrap.default_bootstrap_root())
        missing = absent_strict_roots(registry.values()) if registry else ()
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return text
    if not missing:
        return text
    return "\n".join(
        (
            text,
            "Chatbook registered these locations for its storage (backups and "
            "restores register the folders they use), and they no longer exist:"
            if len(missing) > 1
            else "Chatbook registered this location for its storage (backups and "
            "restores register the folders they use), and it no longer exists:",
            *("  " + str(path) for path in missing),
            "If it was a folder, create it again (an empty folder is enough), "
            "then start Chatbook again.",
        )
    )


def _admit_startup(attempt: _Acquisition) -> None:
    bootstrap.require_startup_permission()
    key = (os.getpid(), str(bootstrap.default_bootstrap_root()))
    with _lock:
        attempt.check()
        if key in _startups:
            return
    try:
        lease = acquire_storage()
    except bootstrap.RecoveryRequired as error:
        raise SystemExit(_startup_refusal(error)) from None
    try:
        with _lock:
            attempt.check()
            selected = _startups.setdefault(key, lease)
    except BaseException:
        lease.close()
        raise
    if selected is not lease:
        lease.close()


def _shutdown() -> None:
    for lease in list(_startups.values()):
        lease.close()
    _startups.clear()


def _after_fork() -> None:
    # Forked children cannot inherit a fictitious live lease thread/refcount.
    # Spawn imports establish their own leases before loading runtime modules.
    global _lock, _holds, _retiring_holds, _startups, _forked_with_owners
    global _pending_acquisitions, _live_leases, _operations, _raw_operations, _pause
    global _changed, _operation_local
    _forked_with_owners = bool(
        _holds
        or _retiring_holds
        or _pending_acquisitions
        or _operations
        or _raw_operations
        or _live_leases
    )
    _pending_acquisitions = set()
    _live_leases = set()
    _operations = set()
    _raw_operations = set()
    _pause = None
    _operation_local = threading.local()
    _lock = threading.RLock()
    _changed = threading.Condition(_lock)
    _holds = {}
    _retiring_holds = set()
    _startups = {}


atexit.register(_shutdown)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


class _CaptureLease:
    """A capture connection cannot outlive the native maintenance session."""

    def __init__(self, scope):
        budget = getattr(scope, "read_budget", None)
        if budget is not None:
            budget.reserve(512)
        self.scope = scope
        self.connection = None
        self.descriptor_outcome = None
        self.resource_close_failed = False
        self.resource_closed = False
        scope.resources.append(self)

    def attach(self, connection):
        self.connection = connection
        self.resource_closed = False
        if type(self.scope) is _MobileScope:
            self.scope.handed_off = True

    def native_closed(self):
        self.connection = None
        self.resource_closed = True

    def close(self):
        if self.resource_close_failed:
            raise bootstrap.RecoveryRequired("capture_resources_not_retired")
        if self in self.scope.resources:
            self.scope.resources.remove(self)

    def retire(self):
        outcome = self.descriptor_outcome
        if outcome is not None:
            if (
                outcome.connector_pending
                or outcome.connection_pending
                or outcome.duplicate_pending
                or outcome.duplicate is not None
                and not outcome.duplicate_closed
                or outcome.connection_close_attempted
                and not outcome.connection_closed
            ):
                self.resource_close_failed = True
            if outcome.connection is not None and not outcome.connection_closed:
                self.connection = outcome.connection
        if self.resource_close_failed:
            raise bootstrap.RecoveryRequired("capture_resources_not_retired")
        if self.connection is not None:
            # Retire the native handle before releasing its capture authority.
            closed = False
            try:
                if type(self.scope) is _MobileScope:
                    self.connection.close()
                else:
                    sqlite3.Connection.close(self.connection)
                closed = True
            finally:
                if not closed:
                    self.resource_close_failed = True
            if outcome is not None:
                outcome.connection_closed = True
            self.native_closed()
        self.close()


class _CaptureScope:
    def __init__(self, session, sources, staging, limits, byte_budget):
        self.session = session
        self.sources = sources
        self.staging = staging
        self.staging_identity = os.stat(staging)
        self.resources = []
        self.active = True
        self.limits = limits
        self.byte_budget = byte_budget
        self.copied_bytes = 0
        self.sqlite_snapshots = {}
        self.sqlite_targets = {}
        self.sqlite_directory = None
        self.sqlite_directory_identity = None
        self._digest_buffer = None

    def check(self):
        self.session._check()
        if not self.active or getattr(_local, "capture_scope", None) is not self:
            raise bootstrap.RecoveryRequired("capture_scope_inactive")
        current = os.stat(self.staging)
        if (current.st_dev, current.st_ino) != (
            self.staging_identity.st_dev,
            self.staging_identity.st_ino,
        ):
            raise bootstrap.RecoveryRequired("capture_staging_changed")

    def retire(self):
        try:
            if self.active and self.sqlite_snapshots:
                self.verify_sqlite_sources()
        finally:
            self.active = False
            self._digest_buffer = None
            for resource in tuple(self.resources):
                resource.retire()
            if self.sqlite_directory is not None:
                import shutil

                info = os.stat(self.sqlite_directory, follow_symlinks=False)
                if (info.st_dev, info.st_ino) != self.sqlite_directory_identity:
                    raise ValueError("capture_sqlite_staging_changed")
                shutil.rmtree(self.sqlite_directory)
                self.sqlite_directory = None

    @staticmethod
    def _sqlite_identity(info):
        return (
            info.st_dev,
            info.st_ino,
            info.st_mode,
            info.st_nlink,
            info.st_uid,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
        )

    def _sqlite_state(self, source):
        self.check()
        resources = _CaptureFileDescriptors(self)
        try:
            with resources.pinned_directory(source.parent) as parent:
                parent_info = os.fstat(parent)
                result = []
                for suffix in ("", "-wal", "-shm", "-journal"):
                    try:
                        info = os.stat(
                            source.name + suffix, dir_fd=parent, follow_symlinks=False
                        )
                    except FileNotFoundError:
                        result.append(None)
                        continue
                    if (
                        not stat.S_ISREG(info.st_mode)
                        or info.st_nlink != 1
                        or info.st_uid != os.geteuid()
                    ):
                        raise ValueError("capture_sqlite_source_changed")
                    result.append(self._sqlite_identity(info))
                if result[0] is None or (source, *result[0][:2]) not in self.sources:
                    raise ValueError("capture_sqlite_source_changed")
                if result[3] is not None and result[3][5]:
                    raise ValueError("capture_sqlite_hot_journal")
                return (self._sqlite_identity(parent_info), tuple(result))
        finally:
            resources.retire()

    def verify_sqlite_sources(self):
        for source, (before, target) in self.sqlite_snapshots.items():
            if self._sqlite_state(source) != before:
                raise ValueError("capture_sqlite_source_changed")
            if target is not None:
                self.verify_sqlite_target(target)

    def verify_sqlite_target(self, target):
        """Check materialized authority, excluding SQLite's private SHM work."""
        self.check()
        expected = self.sqlite_targets.get(target)
        if expected is None:
            return
        root = os.stat(self.sqlite_directory, follow_symlinks=False)
        if (root.st_dev, root.st_ino) != self.sqlite_directory_identity:
            raise ValueError("capture_sqlite_staging_changed")
        resources = _CaptureFileDescriptors(self)
        try:
            with resources.pinned_directory(target.parent) as parent:
                info = os.fstat(parent)
                if (info.st_dev, info.st_ino) != expected[0]:
                    raise ValueError("capture_sqlite_target_changed")
                for suffix, identity in zip(("", "-wal"), expected[1], strict=True):
                    try:
                        info = os.stat(
                            target.name + suffix, dir_fd=parent, follow_symlinks=False
                        )
                    except FileNotFoundError:
                        info = None
                    actual = None if info is None else self._sqlite_identity(info)
                    if actual != identity:
                        raise ValueError("capture_sqlite_target_changed")
        finally:
            resources.retire()

    def sqlite_target(self, owner_id, source, progress_guard=None):
        """Materialize only a native-qualified main/WAL set, never live SHM."""
        from tldw_chatbook.DB.private_sqlite import SQLITE_OWNER_REGISTRY

        from .space import require_capacity

        self.check()
        if not SQLITE_OWNER_REGISTRY[owner_id].recovery_capture_allowed:
            raise bootstrap.RecoveryRequired("capture_owner_not_registered")
        source = lexical_path(source)
        if self.staging in source.parents:
            self.verify_sqlite_target(source)
            return None
        if progress_guard is not None:
            progress_guard()
        before = self._sqlite_state(source)
        if source in self.sqlite_snapshots:
            original, target = self.sqlite_snapshots[source]
            if original != before:
                raise ValueError("capture_sqlite_source_changed")
            if target is None:
                raise ValueError("capture_sqlite_copy_incomplete")
            self.verify_sqlite_target(target)
            return target
        required = sum(info[5] for info in before[1][:2] if info is not None)
        if (
            any(
                info is not None and info[5] > self.limits.member_bytes
                for info in before[1][:2]
            )
            or self.copied_bytes + required > self.byte_budget
        ):
            raise ValueError("capture_sqlite_limit")
        require_capacity({self.staging: required * 2})
        resources = _CaptureFileDescriptors(self)
        try:
            if self.sqlite_directory is None:
                from uuid import uuid4

                name = "sqlite-sources-" + uuid4().hex
                with resources.pinned_directory(self.staging) as parent:
                    info = os.fstat(parent)
                    if (info.st_dev, info.st_ino) != (
                        self.staging_identity.st_dev,
                        self.staging_identity.st_ino,
                    ):
                        raise ValueError("capture_sqlite_staging_changed")
                    os.mkdir(name, mode=0o700, dir_fd=parent)
                    self.sqlite_directory = self.staging / name
                    created = os.stat(name, dir_fd=parent, follow_symlinks=False)
                    self.sqlite_directory_identity = created.st_dev, created.st_ino
            target_root = self.sqlite_directory / str(len(self.sqlite_snapshots))
            with resources.pinned_directory(self.sqlite_directory) as parent:
                info = os.fstat(parent)
                if (info.st_dev, info.st_ino) != self.sqlite_directory_identity:
                    raise ValueError("capture_sqlite_staging_changed")
                os.mkdir(target_root.name, mode=0o700, dir_fd=parent)
                created = os.stat(
                    target_root.name, dir_fd=parent, follow_symlinks=False
                )
                target_identity = created.st_dev, created.st_ino
            target = target_root / "source.sqlite3"
            # Failed attempts remain unqualified until scope retirement.
            self.sqlite_snapshots[source] = before, None
            private_identities = [None, None]
            wal_header = False
            main_header = bytearray()
            with resources.pinned_directory(source.parent) as parent:
                if self._sqlite_identity(os.fstat(parent)) != before[0]:
                    raise ValueError("capture_sqlite_source_changed")
                for suffix, expected in zip(("", "-wal"), before[1][:2], strict=True):
                    if expected is None and not (suffix == "-wal" and wal_header):
                        continue
                    if expected is not None:
                        descriptor = os.open(
                            source.name + suffix,
                            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                            dir_fd=parent,
                        )
                        resources.fds.append(descriptor)
                        if self._sqlite_identity(os.fstat(descriptor)) != expected:
                            raise ValueError("capture_sqlite_source_changed")
                    with resources.pinned_directory(target_root) as output_parent:
                        info = os.fstat(output_parent)
                        if (info.st_dev, info.st_ino) != target_identity:
                            raise ValueError("capture_sqlite_staging_changed")
                        output = os.open(
                            target.name + suffix,
                            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                            0o600,
                            dir_fd=output_parent,
                        )
                        resources.fds.append(output)
                    count = 0
                    while expected is not None:
                        if progress_guard is not None:
                            progress_guard()
                        self.check()
                        chunk = os.read(
                            descriptor, min(1024**2, expected[5] - count + 1)
                        )
                        if not chunk:
                            break
                        if not suffix and len(main_header) < 20:
                            # WAL-header databases need an empty WAL even when
                            # the original was cleanly checkpointed. Create and
                            # bind it now; never adopt a later replacement.
                            main_header.extend(chunk[: 20 - len(main_header)])
                            wal_header = (
                                main_header[:16] == b"SQLite format 3\x00"
                                and main_header[18:20] == b"\x02\x02"
                            )
                        count += len(chunk)
                        if count > expected[5]:
                            raise ValueError("capture_sqlite_source_changed")
                        view = memoryview(chunk)
                        while view:
                            written = os.write(output, view)
                            if not written:
                                raise OSError("capture_sqlite_write_failed")
                            view = view[written:]
                    if expected is not None and (
                        count != expected[5]
                        or self._sqlite_identity(os.fstat(descriptor)) != expected
                    ):
                        raise ValueError("capture_sqlite_source_changed")
                    current_parent = os.stat(target_root, follow_symlinks=False)
                    current = os.stat(
                        target_root / (target.name + suffix), follow_symlinks=False
                    )
                    held = os.fstat(output)
                    if (
                        current_parent.st_dev,
                        current_parent.st_ino,
                    ) != target_identity or (current.st_dev, current.st_ino) != (
                        held.st_dev,
                        held.st_ino,
                    ):
                        raise ValueError("capture_sqlite_staging_changed")
                    private_identities[bool(suffix)] = self._sqlite_identity(held)
        finally:
            try:
                self.verify_sqlite_sources()
            finally:
                resources.retire()
        self.copied_bytes += required
        self.sqlite_targets[target] = target_identity, tuple(private_identities)
        self.sqlite_snapshots[source] = before, target
        return target


def _capture_sqlite_target(owner_id, source):
    scope = getattr(_local, "capture_scope", None)
    discovery = getattr(_local, "discovery_scope", None)
    if discovery is not None:
        discovery.check()
        # Reuse selected images so read-only SQLite cannot mutate live SHM.
        # Other held owners remain discovery-only, outside capture authority.
        if scope is None or lexical_path(source) not in scope.sqlite_snapshots:
            return discovery.sqlite_target(owner_id, source)
    return None if scope is None else scope.sqlite_target(owner_id, source)


def _verify_capture_sqlite_target(target):
    scope = getattr(_local, "capture_scope", None)
    if scope is not None:
        scope.verify_sqlite_target(target)


@contextmanager
def _capture_sqlite_source(owner_id, source, progress_guard):
    scope = getattr(_local, "capture_scope", None)
    if scope is None:
        yield source
        return
    try:
        target = scope.sqlite_target(owner_id, source, progress_guard)
        yield source if target is None else target
    finally:
        scope.verify_sqlite_sources()


class _DiscoveryScope:
    """Read-only installed owner probes within an already native-held scope."""

    def __init__(
        self,
        session,
        *,
        private_sqlite=False,
        limits=None,
        byte_budget=None,
        read_budget=None,
    ):
        if read_budget is not None:
            read_budget.reserve(1024)
        self.session = session
        self.read_budget = read_budget
        self.config_sources = getattr(session, "_config_capture_sources", ())
        self.resources = []
        self.active = True
        self.custody = (
            _CaptureFileDescriptors(self) if read_budget is not None else None
        )
        self.sqlite_copies = (
            _PreviewScope(
                limits, byte_budget, native_scope=self, read_budget=read_budget
            )
            if private_sqlite
            else None
        )

    def check(self):
        self.session._check()
        if not self.active or getattr(_local, "discovery_scope", None) is not self:
            raise bootstrap.RecoveryRequired("discovery_scope_inactive")

    def sqlite_target(self, owner_id, source):
        """Copy only an installed reader's original native-held source."""
        from tldw_chatbook.DB.private_sqlite import SQLITE_OWNER_REGISTRY

        self.check()
        if self.sqlite_copies is None:
            return None
        if not SQLITE_OWNER_REGISTRY[owner_id].recovery_capture_allowed:
            raise bootstrap.RecoveryRequired("discovery_read_only_required")
        if not _contains_capture_path(self.session._roots, lexical_path(source)):
            raise bootstrap.RecoveryRequired("capture_source_outside_scope")
        return self.sqlite_copies.sqlite_target(source)

    def retire(self):
        try:
            if self.active and self.sqlite_copies is not None:
                self.sqlite_copies.verify_sources()
        finally:
            self.active = False
            for resource in tuple(self.resources):
                resource.retire()
            if self.sqlite_copies is not None:
                self.sqlite_copies.retire()


class _PreviewScope:
    """Bounded read probes over private SQLite copies, without live admission."""

    def __init__(self, limits, byte_budget, *, native_scope=None, read_budget=None):
        if read_budget is not None:
            read_budget.reserve(2048)
        self.read_budget = read_budget
        self.native_scope = native_scope
        self.pid = os.getpid()
        self.thread = threading.get_ident()
        self.resources = []
        self.active = True
        self.limits = limits
        self.byte_budget = byte_budget
        self.copied_bytes = 0
        self.directory = None
        self.snapshots = {}
        self.custody = (
            _CaptureFileDescriptors(self) if read_budget is not None else None
        )
        self.copy_buffer = None

    def check(self):
        if (
            not self.active
            or self.pid != os.getpid()
            or self.thread != threading.get_ident()
        ):
            raise bootstrap.RecoveryRequired("preview_scope_inactive")
        if self.native_scope is None:
            if getattr(_local, "preview_scope", None) is not self:
                raise bootstrap.RecoveryRequired("preview_scope_inactive")
        else:
            if (
                type(self.native_scope) is not _DiscoveryScope
                or self.native_scope.sqlite_copies is not self
            ):
                raise bootstrap.RecoveryRequired("discovery_scope_inactive")
            self.native_scope.check()

    def verify_sources(self):
        """Native-held discovery cannot reuse observations after a source change."""
        self.check()
        for source, (before, _) in self.snapshots.items():
            if self._source_state(source) != before:
                raise ValueError("preview_sqlite_changed")

    def _buffer(self):
        self.check()
        if self.read_budget is None or not hasattr(os, "readv"):
            raise ValueError("preview_copy_buffer_unavailable")
        if self.copy_buffer is None:
            self.read_budget.reserve(65536 + 1024)
            self.copy_buffer = memoryview(bytearray(65536))
        return self.copy_buffer

    def _source_state(self, source):
        if self.read_budget is not None:
            from .mobile_preview_budget import path_cost

            self.read_budget.reserve(2048 + path_cost(source, copies=3))
        result = []
        for suffix in ("", "-wal", "-journal"):
            path = source.with_name(source.name + suffix)
            try:
                info = os.stat(path, follow_symlinks=False)
            except FileNotFoundError:
                result.append(None)
                continue
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_uid != os.geteuid()
            ):
                raise ValueError("preview_sqlite_unavailable")
            result.append(
                (
                    info.st_dev,
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                )
            )
        if result[0] is None or result[2] is not None and result[2][2]:
            # A hot rollback journal needs recovery; preview never runs that on
            # the source or guesses a committed image from an incomplete copy.
            raise ValueError("preview_sqlite_unavailable")
        return tuple(result)

    def sqlite_target(self, source):
        """Copy a stable main/WAL set once; never open live SQLite to back it up."""
        import shutil
        import tempfile

        from .native_files import create_private_directory, create_private_file
        from .space import require_capacity

        self.check()
        if self.read_budget is not None:
            from .mobile_preview_budget import path_cost

            self.read_budget.reserve(4096 + path_cost(source, copies=5))
        source = lexical_path(source)
        if source in self.snapshots:
            previous, target = self.snapshots[source]
            if self.native_scope is not None and self._source_state(source) != previous:
                raise ValueError("preview_sqlite_changed")
            # Owners sharing this source inspect one verified image per preview.
            # Ordinary live commits cannot invalidate that private image; a
            # replaced or unsafe source path still cannot reuse its identity.
            with bootstrap.pinned_directory(
                source.parent,
                _close=self.custody.close_descriptor if self.custody else None,
            ) as parent:
                current = os.stat(source.name, dir_fd=parent, follow_symlinks=False)
                if (
                    not stat.S_ISREG(current.st_mode)
                    or current.st_nlink != 1
                    or current.st_uid != os.geteuid()
                    or (current.st_dev, current.st_ino) != previous[0][:2]
                ):
                    raise ValueError("preview_sqlite_changed")
            return target
        before = self._source_state(source)
        required = sum(state[2] for state in before[:2] if state is not None)
        if (
            any(
                state is not None and state[2] > self.limits.member_bytes
                for state in before[:2]
            )
            or self.copied_bytes + required > self.byte_budget
        ):
            raise ValueError("preview_sqlite_limit")
        temporary_parent = Path(tempfile.gettempdir()).resolve()
        require_capacity({temporary_parent: required * 2})
        if self.directory is None:
            self.directory = Path(
                tempfile.mkdtemp(prefix="chatbook-preview-", dir=temporary_parent)
            )
        target_root = self.directory / str(len(self.snapshots))
        create_private_directory(target_root)
        target = target_root / "source.sqlite3"
        try:
            with bootstrap.pinned_directory(
                source.parent,
                _close=self.custody.close_descriptor if self.custody else None,
            ) as parent:
                for suffix, expected in zip(("", "-wal"), before[:2], strict=True):
                    if expected is None:
                        continue
                    descriptor = os.open(
                        source.name + suffix,
                        os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                        dir_fd=parent,
                    )
                    if self.custody is not None:
                        self.custody.fds.append(descriptor)
                    try:
                        opened = os.fstat(descriptor)
                        if (
                            opened.st_dev,
                            opened.st_ino,
                            opened.st_size,
                            opened.st_mtime_ns,
                            opened.st_ctime_ns,
                        ) != expected:
                            raise ValueError("preview_sqlite_changed")
                        with create_private_file(
                            target.with_name(target.name + suffix),
                            _custody=self.custody,
                        ) as output:
                            if self.read_budget is not None:
                                self._buffer()
                            count = 0
                            while True:
                                size = min(1024**2, expected[2] - count + 1)
                                if self.read_budget is not None:
                                    self.read_budget.reserve(768)
                                    view = self.copy_buffer[: min(65536, size)]
                                    size = os.readv(descriptor, [view])
                                    chunk = view[:size]
                                else:
                                    chunk = os.read(descriptor, size)
                                if not chunk:
                                    break
                                count += len(chunk)
                                if count > expected[2]:
                                    raise ValueError("preview_sqlite_changed")
                                view = memoryview(chunk)
                                while view:
                                    if self.read_budget is not None:
                                        self.read_budget.reserve(256)
                                    written = os.write(output, view)
                                    if not written:
                                        raise OSError("preview_sqlite_write_failed")
                                    view = view[written:]
                            info = os.fstat(descriptor)
                            observed = (
                                info.st_dev,
                                info.st_ino,
                                info.st_size,
                                info.st_mtime_ns,
                                info.st_ctime_ns,
                            )
                            if count != expected[2] or observed != expected:
                                raise ValueError("preview_sqlite_changed")
                    finally:
                        if self.custody is None:
                            os.close(descriptor)
                        else:
                            from .native_files import _close_owned

                            _close_owned(descriptor, self.custody)
            if self._source_state(source) != before:
                raise ValueError("preview_sqlite_changed")
        except BaseException:
            shutil.rmtree(target_root)
            raise
        self.copied_bytes += required
        self.snapshots[source] = before, target
        return target

    def retire(self):
        import shutil

        self.active = False
        for resource in tuple(self.resources):
            resource.retire()
        if self.directory is not None:
            shutil.rmtree(self.directory)
            self.directory = None


def _preview_sqlite_target(source):
    scope = getattr(_local, "preview_scope", None)
    return None if scope is None else scope.sqlite_target(source)


@contextmanager
def _preview_reads(*, limits=None, byte_budget=None, _read_budget=None):
    """Keep installed read-only discovery from bootstrapping ordinary services."""
    from .limits import ArchiveLimits

    limits = ArchiveLimits() if limits is None else limits
    if type(limits) is not ArchiveLimits:
        raise TypeError("invalid_preview_limits")
    byte_budget = limits.expanded_bytes if byte_budget is None else byte_budget
    if type(byte_budget) is not int or not 0 < byte_budget <= limits.expanded_bytes:
        raise ValueError("invalid_preview_budget")
    if (
        getattr(_local, "preview_scope", None) is not None
        or getattr(_local, "maintenance_session", None) is not None
    ):
        raise bootstrap.RecoveryRequired("nested_preview_scope")
    if _read_budget is not None:
        from tldw_chatbook.Chat.console_trace_read_budget import _TraceReadBudget

        if type(_read_budget) is not _TraceReadBudget:
            raise TypeError("invalid_preview_materialization_budget")
    scope = _PreviewScope(limits, byte_budget, read_budget=_read_budget)
    _local.preview_scope = scope
    try:
        yield
    finally:
        try:
            scope.retire()
        finally:
            _local.preview_scope = None


def _mobile_witness(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return {"path": str(path), "device": None, "inode": None, "mode": None}
    if stat.S_ISLNK(info.st_mode) or (
        stat.S_ISREG(info.st_mode) and info.st_nlink != 1
    ):
        raise bootstrap.RecoveryRequired("mobile_unsafe_alias")
    return {
        "path": str(path),
        "device": info.st_dev,
        "inode": info.st_ino,
        "mode": info.st_mode,
    }


def _mobile_publish_creation(session, journal):
    """Finish only an empty native creation whose inode was durably witnessed."""
    from .journal import _mobile_state
    from .native_files import publish_new

    session._check()
    with journal._locked(exclusive=True) as parent:
        records = journal._records(parent)
        prepared, witnesses = _mobile_state(records)
        control_records._mobile_pending(session, journal, prepared)
        if records[-1].event != "mobile_path_staged":
            raise bootstrap.RecoveryRequired("mobile_transition_unsettled")
        evidence = records[-1].evidence
        target, temporary = (
            Path(evidence["target"]),
            Path(evidence["temporary"]["path"]),
        )
        expected = {**evidence["temporary"], "path": str(target)}
        if (
            any(
                _mobile_witness(Path(path)) != row
                for path, row in witnesses.items()
                if path != str(target)
            )
            or _mobile_witness(target.parent) != evidence["parent"]
        ):
            raise bootstrap.RecoveryRequired("mobile_object_changed")
        current, staged = _mobile_witness(target), _mobile_witness(temporary)
        if current["inode"] is None and staged == evidence["temporary"]:
            if temporary.is_dir():
                if any(temporary.iterdir()):
                    raise bootstrap.RecoveryRequired("mobile_creation_changed")
            elif temporary.stat().st_size:
                raise bootstrap.RecoveryRequired("mobile_creation_changed")
            journal._flush_records(parent)
            identity = (evidence["parent"]["device"], evidence["parent"]["inode"])
            publish_new(temporary, target, parent_identities=(identity, identity))
        elif current != expected or staged["inode"] is not None:
            raise bootstrap.RecoveryRequired("mobile_creation_ambiguous")
        if (
            _mobile_witness(target) != expected
            or _mobile_witness(temporary)["inode"] is not None
        ):
            raise bootstrap.RecoveryRequired("mobile_creation_ambiguous")
        # No constructor is allowed before this observation, so the witnessed
        # object must still be the native empty file/directory.
        if target.is_dir():
            if any(target.iterdir()):
                raise bootstrap.RecoveryRequired("mobile_creation_changed")
        elif target.stat().st_size:
            raise bootstrap.RecoveryRequired("mobile_creation_changed")
        journal._append(parent, "mobile_path_observed", {"after": expected})


def _mobile_create_path(session, journal, path, kind, witnesses):
    """Publish an empty fixed native target; unknown temporaries remain evidence."""
    import hashlib
    from uuid import uuid4

    from .native_files import flush_directory
    from .native_platform import flush_file

    session._check()
    temporary = path.with_name(
        ".mobile-create-"
        + hashlib.sha256(journal.operation_id.encode()).hexdigest()
        + "-"
        + uuid4().hex
    )
    custody = _CaptureFileDescriptors(None)
    session._scopes.append(custody)
    try:
        with journal._locked(exclusive=True) as journal_fd:
            journal._append(
                journal_fd,
                "mobile_path_intended",
                {
                    "before": witnesses[str(path)],
                    "kind": kind,
                    "temporary": str(temporary),
                },
            )
            with custody.pinned_directory(path.parent) as parent:
                if any(
                    _mobile_witness(Path(name)) != row
                    for name, row in witnesses.items()
                ):
                    raise bootstrap.RecoveryRequired("mobile_object_changed")
                info = os.fstat(parent)
                expected_parent = witnesses[str(path.parent)]
                if (info.st_dev, info.st_ino, info.st_mode) != (
                    expected_parent["device"],
                    expected_parent["inode"],
                    expected_parent["mode"],
                ):
                    raise bootstrap.RecoveryRequired("mobile_object_changed")
                if kind == "directory":
                    os.mkdir(temporary.name, mode=0o700, dir_fd=parent)
                    created = os.stat(
                        temporary.name, dir_fd=parent, follow_symlinks=False
                    )
                else:
                    fd = os.open(
                        temporary.name,
                        os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=parent,
                    )
                    custody.fds.append(fd)
                    created = os.fstat(fd)
                    flush_file(fd)
                    custody.close_descriptor(fd)
                    custody.fds.remove(fd)
                flush_directory(parent)
                observed = _mobile_witness(temporary)
                if (observed["device"], observed["inode"], observed["mode"]) != (
                    created.st_dev,
                    created.st_ino,
                    created.st_mode,
                ):
                    raise bootstrap.RecoveryRequired("mobile_object_changed")
                journal._append(
                    journal_fd,
                    "mobile_path_staged",
                    {
                        "target": str(path),
                        "temporary": observed,
                        "parent": expected_parent,
                    },
                )
    finally:
        custody.retire()
    _mobile_publish_creation(session, journal)


def _mobile_check_witnesses(records, witnesses, *, recovering_mode=False):
    pending = (
        records[-1].evidence if records[-1].event == "mobile_mode_intended" else None
    )
    for path, before in witnesses.items():
        current = _mobile_witness(Path(path))
        if current == before:
            continue
        if (
            recovering_mode
            and pending == before
            and current == {**before, "mode": stat.S_IFREG | 0o600}
        ):
            continue
        raise bootstrap.RecoveryRequired("mobile_object_changed")


class _MobileScope:
    """One native-constructed owner; a path string or copied grant grants nothing."""

    def __init__(self):
        raise TypeError("mobile_scope_is_native_issued")

    def check(self):
        _MobileScope._check(self)

    def check_for_lock(self):
        _MobileScope._check(self, recovering_mode=self.recovering_mode)

    def _check(self, *, recovering_mode=False):
        from .journal import _mobile_active_owner, _mobile_state

        session = getattr(self, "session", None)
        if (
            type(session) is not MaintenanceSession
            or session is not getattr(_local, "maintenance_session", None)
            or self not in session._scopes
            or not self.active
            or getattr(_local, "mobile_scope", None) is not self
            or self.journal is not getattr(session, "_mobile_journal", None)
        ):
            raise bootstrap.RecoveryRequired("mobile_scope_inactive")
        MaintenanceSession._check(session)
        if self.captured is not None:
            from .mobile_native_operation import _native_capture_check

            _native_capture_check(self.captured, self.captured.cancel)
        with self.journal._locked(exclusive=False) as parent:
            records = self.journal._records(parent)
        prepared, witnesses = _mobile_state(records)
        control_records._mobile_pending(self.session, self.journal, prepared)
        if (
            records[-1].event == "mobile_mode_intended"
            and not recovering_mode
            or _mobile_active_owner(records) != self.owner
        ):
            raise bootstrap.RecoveryRequired("mobile_journal_operation_changed")
        if witnesses != self.witnesses:
            raise bootstrap.RecoveryRequired("mobile_object_changed")
        _mobile_check_witnesses(records, witnesses, recovering_mode=recovering_mode)

    def recover_mode(self):
        """Settle the exact pre-constructor inode; Runs calls only after flock wins."""
        from .native_files import pinned_directory
        from .native_platform import flush_file

        if not self.recovering_mode:
            return
        _MobileScope.check_for_lock(self)
        if self.owner["owner_id"] == "db.agent_runs" and self.execution_stream is None:
            raise bootstrap.RecoveryRequired("mobile_execution_not_owned")
        with self.journal._locked(exclusive=True) as parent:
            records = self.journal._records(parent)
            if records[-1].event != "mobile_mode_intended":
                raise bootstrap.RecoveryRequired("mobile_transition_unsettled")
            before = records[-1].evidence
            expected = {**before, "mode": stat.S_IFREG | 0o600}
            evidence = (
                self.witnesses if before["path"] in self.witnesses else self.sidecars
            )
            if evidence.get(before["path"]) != before:
                raise bootstrap.RecoveryRequired("mobile_mode_unreviewed")
            cohort = self.witnesses | self.sidecars
            _mobile_check_witnesses(records, cohort, recovering_mode=True)
            path = Path(before["path"])
            with pinned_directory(path.parent) as directory:
                self.mode_fd = os.open(
                    path.name,
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=directory,
                )
                try:
                    info = os.fstat(self.mode_fd)
                    if (info.st_dev, info.st_ino, info.st_uid, info.st_nlink) != (
                        before["device"],
                        before["inode"],
                        os.geteuid(),
                        1,
                    ):
                        raise bootstrap.RecoveryRequired("mobile_object_changed")
                    _mobile_check_witnesses(records, cohort, recovering_mode=True)
                    self.journal._flush_records(parent)
                    os.fchmod(self.mode_fd, 0o600)
                    flush_file(self.mode_fd)
                    if _mobile_witness(path) != expected:
                        raise bootstrap.RecoveryRequired("mobile_object_changed")
                    _mobile_check_witnesses(records, cohort, recovering_mode=True)
                    self.journal._append(
                        parent, "mobile_mode_observed", {"after": expected}
                    )
                    evidence[str(path)] = expected
                finally:
                    try:
                        os.close(self.mode_fd)
                    except BaseException:
                        self.close_failed = True
                        raise
                    self.mode_fd = None
        self.recovering_mode = False
        _MobileScope.check(self)

    def sidecar_witnesses(self):
        from .mobile_consolidation import _sqlite_sidecars

        return {
            row[0]: dict(zip(("path", "device", "inode", "mode"), row, strict=True))
            for row in _sqlite_sidecars(Path(self.owner["path"]))
        }

    def observe_sidecars(self, phase):
        _MobileScope.check(self)
        observed = self.sidecar_witnesses()
        with self.journal._locked(exclusive=True) as parent:
            self.journal._append(
                parent,
                "mobile_sidecars_observed",
                {
                    "owner_id": self.owner["owner_id"],
                    "phase": phase,
                    "witnesses": list(observed.values()),
                },
            )
        self.sidecars = observed

    def harden_store(self):
        """Prepare only reviewed main/sidecar objects before native factory handoff."""
        _MobileScope.check(self)
        if self.sidecar_witnesses() != self.sidecars:
            raise bootstrap.RecoveryRequired("mobile_sidecar_changed")
        for path in (self.owner["path"], *self.sidecars):
            self._harden_path(Path(path))

    def _harden_path(self, path):
        """Journal one fixed private-mode transition on the bound generation."""
        from .native_files import pinned_directory
        from .native_platform import flush_file

        _MobileScope.check(self)
        evidence = self.witnesses if str(path) in self.witnesses else self.sidecars
        before = evidence[str(path)]
        if before["inode"] is None or stat.S_IMODE(before["mode"]) == 0o600:
            return
        with pinned_directory(path.parent) as parent:
            parent_info = os.fstat(parent)
            expected_parent = self.witnesses[str(path.parent)]
            if (parent_info.st_dev, parent_info.st_ino, parent_info.st_mode) != (
                expected_parent["device"],
                expected_parent["inode"],
                expected_parent["mode"],
            ):
                raise bootstrap.RecoveryRequired("mobile_object_changed")
            self.mode_fd = os.open(
                path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
            )
            try:
                info = os.fstat(self.mode_fd)
                _MobileScope.check(self)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_nlink != 1
                    or info.st_uid != os.geteuid()
                    or (info.st_dev, info.st_ino, info.st_mode)
                    != (before["device"], before["inode"], before["mode"])
                ):
                    raise bootstrap.RecoveryRequired("mobile_object_changed")
                with self.journal._locked(exclusive=True) as journal_fd:
                    self.journal._append(journal_fd, "mobile_mode_intended", before)
                    if any(
                        _mobile_witness(Path(name)) != row
                        for name, row in (self.witnesses | self.sidecars).items()
                    ):
                        raise bootstrap.RecoveryRequired("mobile_object_changed")
                    os.fchmod(self.mode_fd, 0o600)
                    flush_file(self.mode_fd)
                    expected = {**before, "mode": stat.S_IFREG | 0o600}
                    after = os.fstat(self.mode_fd)
                    if (
                        (
                            after.st_dev,
                            after.st_ino,
                            after.st_mode,
                            after.st_nlink,
                            after.st_uid,
                        )
                        != (
                            expected["device"],
                            expected["inode"],
                            expected["mode"],
                            1,
                            os.geteuid(),
                        )
                        or _mobile_witness(path) != expected
                        or any(
                            _mobile_witness(Path(name)) != row
                            for name, row in (self.witnesses | self.sidecars).items()
                            if name != str(path)
                        )
                    ):
                        raise bootstrap.RecoveryRequired("mobile_object_changed")
                    self.journal._append(
                        journal_fd, "mobile_mode_observed", {"after": expected}
                    )
                    evidence[str(path)] = expected
            finally:
                os.close(self.mode_fd)
                self.mode_fd = None
        _MobileScope.check(self)

    def require_repository(self, repository):
        _MobileScope.check(self)
        from .participants import _repository_types

        if (
            repository is not self.repository
            or _repository_types().get(type(repository)) != self.owner["owner_id"]
            or repository.db_path != Path(self.owner["path"])
            or getattr(repository, "_read_only", False)
        ):
            raise bootstrap.RecoveryRequired("mobile_repository_scope_invalid")

    def retire(self):
        if self.close_failed:
            raise bootstrap.RecoveryRequired("capture_resources_not_retired")
        # A failed native close retains both maintenance gates and execution ownership.
        try:
            for resource in tuple(self.resources):
                resource.retire()
            if self.mode_fd is not None:
                os.close(self.mode_fd)
                self.mode_fd = None
            if self.handed_off:
                self.observe_sidecars("retired")
                self.handed_off = False
            if self.execution_use is not None:
                self.execution_use.__exit__(None, None, None)
                self.execution_use = None
            if self.execution_owner is not None:
                self.execution_owner.close()
                if (
                    not self.execution_owner._stream.closed
                    or self.execution_owner._users
                ):
                    raise bootstrap.RecoveryRequired("mobile_execution_not_retired")
                self.execution_owner = None
            if self.execution_stream is not None:
                self.execution_stream.close()
                if not self.execution_stream.closed:
                    raise bootstrap.RecoveryRequired("mobile_execution_not_retired")
                self.execution_stream = None
                self.execution_fd = None
            elif self.execution_fd is not None:
                os.close(self.execution_fd)
                self.execution_fd = None
        except BaseException:
            self.close_failed = True
            raise
        finally:
            self.active = False


def _mobile_repository_scope(repository):
    scope = getattr(repository, "_mobile_consolidation_scope", None)
    current = getattr(_local, "mobile_scope", None)
    if scope is None and current is None:
        return None
    if type(scope) is not _MobileScope or scope is not current:
        raise bootstrap.RecoveryRequired("mobile_repository_scope_invalid")
    _MobileScope.require_repository(scope, repository)
    return scope


def _mobile_private_preparation(path):
    scope = getattr(_local, "mobile_scope", None)
    if scope is None:
        return False
    if type(scope) is not _MobileScope:
        raise bootstrap.RecoveryRequired("mobile_scope_inactive")
    _MobileScope.check(scope)
    if lexical_path(path) != Path(scope.owner["path"]):
        raise bootstrap.RecoveryRequired("mobile_connection_scope_invalid")
    if not scope.handed_off and scope.sidecar_witnesses() != scope.sidecars:
        raise bootstrap.RecoveryRequired("mobile_sidecar_changed")
    return True


def _acquire_mobile_storage(
    path, *, owner_id, factory, read_only=False, must_exist=False, immutable=False
):
    scope = getattr(_local, "mobile_scope", None)
    if scope is None:
        return None
    if type(scope) is not _MobileScope:
        raise bootstrap.RecoveryRequired("mobile_scope_inactive")
    _MobileScope.require_repository(scope, scope.repository)
    from tldw_chatbook.DB.base_db import _QuiescentSQLiteConnection

    expected_policy = (
        "db.chachanotes.primary"
        if scope.owner["owner_id"] == "db.chachanotes.primary"
        else "db.base"
    )
    expected_factory = (
        _QuiescentSQLiteConnection
        if expected_policy == "db.chachanotes.primary"
        else sqlite3.Connection
    )
    preflight_policy = {
        "db.chachanotes.primary": "db.chachanotes.read",
        "db.workspaces": "db.workspaces.preflight",
        "db.agent_runs": "db.agent_runs.read",
    }[scope.owner["owner_id"]]
    preflight = (
        owner_id == preflight_policy
        and read_only is True
        and must_exist is True
        and immutable is False
        and factory is sqlite3.Connection
    )
    if lexical_path(path) != Path(scope.owner["path"]) or not (
        preflight or (owner_id == expected_policy and factory is expected_factory)
    ):
        raise bootstrap.RecoveryRequired("mobile_connection_scope_invalid")
    lease = _CaptureLease(scope)
    from tldw_chatbook.DB.private_sqlite import SQLITE_OWNER_REGISTRY

    lease.resource_path = lexical_path(path)
    lease.resource_policy = SQLITE_OWNER_REGISTRY[owner_id]
    lease.resource_thread = threading.current_thread()
    return lease


class MaintenanceSession:
    """Opaque native-held executor authority; only Admission can mint a session.

    Captured sources are exact regular files. Staging is a precreated private
    directory, disjoint from all enrolled and control roots. Connection handles
    are retired before scope exit, even if a caller keeps a Python reference.
    """

    def __init__(self):
        raise TypeError("maintenance_session_is_native_issued")

    def _check(self):
        if (
            not self._active
            or self._pid != os.getpid()
            or self._thread != threading.get_ident()
            or getattr(_local, "maintenance_session", None) is not self
        ):
            raise bootstrap.RecoveryRequired("maintenance_session_inactive")

    def _refresh_roots(self):
        """Use held directory authority for a now-absent redundant alias."""
        from .bootstrap import effective_roots

        self._check()
        roots = effective_roots(self._declared_roots, self._root_entries)
        all_roots = effective_roots(self._declared_all_roots, self._all_root_entries)
        if not roots or not all_roots:
            raise bootstrap.RecoveryRequired("maintenance_roots_required")
        self._roots, self._all_roots = roots, all_roots

    def _discover_capture_inventory(
        self,
        config_paths,
        selections,
        approved_scope,
        *,
        config_bindings=None,
        _mobile_partition=None,
        private_sqlite=False,
    ):
        """Qualify first-use sources from installed discovery under native locks.

        Ordinary backup need not rewrite the live client's profile enrollment.
        Only files rediscovered here, within the held namespace roots, gain this
        session-local authority. A caller-supplied Inventory grants nothing.
        """
        from .inventory import discover
        from .models import DiscoverySelections

        self._check()
        if (
            type(config_paths) is not tuple
            or not config_paths
            or type(selections) is not DiscoverySelections
        ):
            raise ValueError("invalid_capture_selection")
        if UNBOUND_NAMESPACE not in self._names:
            raise bootstrap.RecoveryRequired("capture_unbound_admission_required")
        selectors = tuple(lexical_path(path) for path in config_paths)
        root = self._control.parent
        if _mobile_partition is not None:
            from .mobile_consolidation_apply import _MobileCapturePartition

            if (
                type(_mobile_partition) is not _MobileCapturePartition
                or _mobile_partition.session is not self
            ):
                raise ValueError("mobile_native_partition_required")
            _mobile_partition.check()
        bindings = _config_capture_bindings(
            root,
            selectors,
            _mobile_session=self if _mobile_partition is not None else None,
        )
        if (config_bindings is not None and bindings != config_bindings) or any(
            not set(row["namespaces"]) <= set(self._names) for row, _ in bindings
        ):
            raise bootstrap.RecoveryRequired("capture_config_scope_changed")
        self._config_capture_sources = _config_capture_sources(
            root, selectors, bindings
        )
        if any(not _contains_capture_path(self._roots, path) for path in selectors):
            raise bootstrap.RecoveryRequired("capture_source_outside_scope")
        coordinator = (
            _mobile_coordinator_budget(self)
            if _mobile_admission(self)[4] is not None
            and getattr(_local, "mobile_sqlite_scope", None) is None
            and (private_sqlite or _mobile_partition is not None)
            else None
        )
        with self._discovery_reads(
            private_sqlite=private_sqlite or _mobile_partition is not None,
            _read_budget=coordinator,
        ):
            current = discover(
                selectors, selections=selections, _read_budget=coordinator
            )
        if current.scope_digest != approved_scope and _mobile_partition is not None:
            from .mobile_native_history import _original_history_inventory

            current = _original_history_inventory(
                self, _mobile_partition, current, selections, approved_scope
            )
        if current.scope_digest != approved_scope:
            raise ValueError("scope_changed")
        sources = []
        for item in current.items:
            if item.status != "included" or item.path is None:
                continue
            path = lexical_path(item.path)
            if not _contains_capture_path(self._roots, path) and not _config_capture_item(
                item, current, self._config_capture_sources
            ):
                raise bootstrap.RecoveryRequired("capture_source_outside_scope")
            info = os.stat(path)
            if not stat.S_ISREG(info.st_mode):
                raise bootstrap.RecoveryRequired("capture_file_not_regular")
            sources.append((path.resolve(strict=True), info.st_dev, info.st_ino))
        self._discovered_sources = tuple(sources)
        return current

    @contextmanager
    def _discovery_reads(
        self, *, private_sqlite=False, limits=None, byte_budget=None, _read_budget=None
    ):
        """Allow installed reads, optionally using bounded private SQLite copies."""
        from .limits import ArchiveLimits

        self._check()
        if (_read_budget is not None) and (
            not private_sqlite or _mobile_coordinator_budget(self) is not _read_budget
        ):
            raise ValueError("mobile_preview_budget_changed")
        if getattr(_local, "discovery_scope", None) is not None:
            raise bootstrap.RecoveryRequired("nested_discovery_scope")
        if type(private_sqlite) is not bool:
            raise TypeError("invalid_discovery_copy_options")
        if private_sqlite:
            limits = ArchiveLimits() if limits is None else limits
            if type(limits) is not ArchiveLimits:
                raise TypeError("invalid_preview_limits")
            byte_budget = limits.expanded_bytes if byte_budget is None else byte_budget
            if type(byte_budget) is not int or not 0 < byte_budget <= limits.expanded_bytes:
                raise ValueError("invalid_preview_budget")
        elif limits is not None or byte_budget is not None:
            raise ValueError("invalid_discovery_copy_options")
        # Only this native issuer can bind its own private-copy child to the
        # current captured reader. Matching fields on a copied scope grant nothing.
        reader = getattr(_local, "mobile_sqlite_scope", None)
        binding_map = None
        if reader is not None and private_sqlite:
            from .mobile_captured_sqlite import _CapturedSQLite

            if type(reader) is not _CapturedSQLite or reader.session is not self:
                raise ValueError("mobile_native_reader_changed")
            reader.check()
            admission = _mobile_admission(self)
            if reader.read_budget is not None:
                if (
                    admission[2] is not reader.read_budget
                    or admission[3] is not reader.discovery_bindings
                ):
                    raise ValueError("mobile_sqlite_admission_changed")
                reader.read_budget.container(12)
                binding_map = reader.discovery_bindings
        scope = _DiscoveryScope(
            self,
            private_sqlite=private_sqlite,
            limits=limits,
            byte_budget=byte_budget,
            read_budget=_read_budget,
        )
        self._scopes.append(scope)
        if binding_map is not None:
            binding_map[scope] = (
                reader,
                scope.sqlite_copies,
                scope.resources,
                scope.sqlite_copies.resources,
            )
        _local.discovery_scope = scope
        try:
            yield
        finally:
            try:
                scope.retire()
            finally:
                _local.discovery_scope = None

    @contextmanager
    def capture_scope(
        self, sources: tuple[Path, ...], staging: Path, *, limits=None, byte_budget=None
    ):
        from .limits import ArchiveLimits

        limits = ArchiveLimits() if limits is None else limits
        if type(limits) is not ArchiveLimits:
            raise TypeError("invalid_capture_limits")
        byte_budget = limits.expanded_bytes if byte_budget is None else byte_budget
        if type(byte_budget) is not int or not 0 < byte_budget <= limits.expanded_bytes:
            raise ValueError("invalid_capture_budget")
        self._check()
        if getattr(_local, "capture_scope", None) is not None:
            raise bootstrap.RecoveryRequired("nested_capture_scope")
        if type(sources) is not tuple or not sources:
            raise bootstrap.RecoveryRequired("capture_sources_required")
        root = bootstrap.default_bootstrap_root()
        if self._control.resolve(strict=True) != (root / "admission").resolve(
            strict=True
        ):
            raise bootstrap.RecoveryRequired("conflicting_admission_authority")
        with bootstrap.pinned_directory(self._control) as control_fd:
            identity = os.fstat(control_fd)
            if (identity.st_dev, identity.st_ino) != self._control_identity:
                raise bootstrap.RecoveryRequired("capture_authority_changed")
        if UNBOUND_NAMESPACE not in self._names:
            raise bootstrap.RecoveryRequired("capture_unbound_admission_required")
        _, profiles = bootstrap._records(root)
        registry = bootstrap._registry(root)
        bindings = [
            binding
            for profile in profiles
            if (
                binding := bootstrap._binding(
                    Path(profile["selector"]), profiles, registry
                )
            )
            is not None
            and set(binding["namespaces"]) <= set(self._names)
        ]
        selected = []
        for source in sources:
            source = lexical_path(source)
            info = os.stat(source)
            discovered = (
                source.resolve(strict=True),
                info.st_dev,
                info.st_ino,
            ) in getattr(self, "_discovered_sources", ())
            if not stat.S_ISREG(info.st_mode) or (
                not discovered and not _contains_capture_path(self._roots, source)
            ):
                raise bootstrap.RecoveryRequired("capture_source_outside_scope")
            from .bootstrap import effective_roots

            bound = _contains_capture_path(
                (
                    owned
                    for binding in bindings
                    for owned in effective_roots(
                        binding["roots"],
                        (registry[name] for name in binding["namespaces"]),
                    )
                ),
                source,
            )
            if not bound and not discovered:
                raise bootstrap.RecoveryRequired("capture_source_binding_unverified")
            selected.append((source.resolve(strict=True), info.st_dev, info.st_ino))
        with self._capture_bound_sources(tuple(selected), staging, limits, byte_budget):
            yield

    @contextmanager
    def _replacement_capture_scope(
        self,
        plan,
        journal,
        staging,
        *,
        limits,
        byte_budget,
        _source_archive=None,
        _source_read_budget=None,
        _source_journal=None,
        cancel=None,
    ):
        """Bind only rechecked prepared local originals, including damaged config."""
        from .limits import ArchiveLimits
        from .replacement import _checked_originals

        self._check()
        if (
            type(limits) is not ArchiveLimits
            or type(byte_budget) is not int
            or not 0 < byte_budget <= limits.expanded_bytes
        ):
            raise ValueError("invalid_capture_budget")
        if getattr(_local, "capture_scope", None) is not None:
            raise bootstrap.RecoveryRequired("nested_capture_scope")
        source_options = {}
        if _source_read_budget is not None:
            _source_read_budget.reserve(512)
            source_options = {
                "_source_archive": _source_archive,
                "_source_read_budget": _source_read_budget,
                "_source_journal": _source_journal,
                "cancel": cancel,
            }
        originals = _checked_originals(plan, journal, self, **source_options)
        _, inventory = originals
        selected = []
        for item in inventory.items:
            if item.path is not None and item.path.is_file():
                info = os.stat(item.path)
                selected.append(
                    (item.path.resolve(strict=True), info.st_dev, info.st_ino)
                )
        if not selected:
            raise bootstrap.RecoveryRequired("capture_sources_required")
        with self._capture_bound_sources(tuple(selected), staging, limits, byte_budget):
            yield originals

    @contextmanager
    def _capture_bound_sources(self, selected, staging, limits, byte_budget):
        staging = lexical_path(staging)
        with bootstrap.pinned_directory(staging) as fd:
            info = os.fstat(fd)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise bootstrap.RecoveryRequired("capture_staging_not_private")
        staging = staging.resolve(strict=True)
        # Recovery can move these names while reading private credential material
        # under the journal lock. Preserve the admitted canonical source names
        # for this overlap check; source access still requires its own checked scope.
        protected = {
            *(self._recovery_roots or ()),
            *(path for path, _ in self._publication_roots),
        }
        deleted = None
        for root in self._all_roots + (self._control,):
            try:
                protected.add(root.resolve(strict=self._recovery_roots is None))
            except FileNotFoundError:
                from .effective_roots import registered_deleted_file_roots

                if deleted is None:
                    deleted = registered_deleted_file_roots(self._control.parent)
                if root not in deleted:
                    raise
                # TASK-42115: a deleted file root keeps its own name here.
                protected.add(root.parent.resolve(strict=True) / root.name)
        for root in protected:
            if root == staging or root in staging.parents or staging in root.parents:
                raise bootstrap.RecoveryRequired("capture_staging_overlaps_source")
        scope = _CaptureScope(self, tuple(selected), staging, limits, byte_budget)
        self._scopes.append(scope)
        _local.capture_scope = scope
        try:
            yield
        finally:
            try:
                scope.retire()
            finally:
                if getattr(_local, "capture_scope", None) is scope:
                    _local.capture_scope = None

    def prepare_mobile_consolidation(
        self,
        journal,
        *,
        source_config,
        target_config,
        selections,
        approved_scope,
        source_fingerprint,
        destination_witnesses,
        destination_sidecars,
        reviewed_preview,
    ):
        """Bind reviewed selectors under native gates, then persist the startup fence.

        This initial preparation grants no owner access. Reopening the same journal
        uses its typed witnesses and the same checked selectors; batch recovery is
        the importer owner's responsibility.
        """
        from dataclasses import replace

        from .inventory import read_profile_config
        from .journal import Journal, _mobile_state, _MobilePrepared
        from .mobile_consolidation import (
            CanonicalConsoleStores,
            MobileConsolidationPreview,
            _credential_review_evidence,
            _preview,
            _preview_selected_mobile,
            _selector_evidence,
        )
        from .profile_paths import canonical_console_paths, legacy_mobile_dir

        self._check()
        if type(journal) is not Journal:
            raise TypeError("mobile_native_journal_required")
        selectors = tuple(lexical_path(path) for path in (source_config, target_config))
        if (
            type(reviewed_preview) is not MobileConsolidationPreview
            or not reviewed_preview.selector_provenance
            or (reviewed_preview.source_selector, reviewed_preview.target_selector)
            != selectors
        ):
            raise ValueError("mobile_selector_review_required")
        reviewed_selectors = _selector_evidence(reviewed_preview)
        credential_review = _credential_review_evidence(reviewed_preview)
        root = self._control.parent
        if (
            root != bootstrap.default_bootstrap_root()
            or UNBOUND_NAMESPACE not in self._names
        ):
            raise bootstrap.RecoveryRequired("mobile_session_scope_changed")
        pending, profiles = bootstrap._records(root)
        registry = bootstrap._registry(root)
        bindings = [bootstrap._binding(path, profiles, registry) for path in selectors]
        if any(
            row is None or not set(row["namespaces"]) <= set(self._names)
            for row in bindings
        ):
            raise bootstrap.RecoveryRequired(
                "mobile_close_old_instance_enrollment_required"
            )
        with journal._locked(exclusive=False) as parent:
            records = journal._records(parent)
        if records:
            if records[0].event != "mobile_prepared":
                raise ValueError("mobile_journal_operation_changed")
            prepared, witnesses = _mobile_state(records)
            if pending or len(records) != 1:
                control_records._mobile_pending(self, journal, prepared)
            if selectors != (
                Path(prepared.source_selector),
                Path(prepared.target_selector),
            ):
                raise ValueError("mobile_selector_changed")
        else:
            if pending:
                raise bootstrap.RecoveryRequired("recovery_pending")
            self._discover_capture_inventory(
                tuple(dict.fromkeys(selectors)),
                selections,
                approved_scope,
                private_sqlite=True,
            )
        coordinator = (
            _mobile_coordinator_budget(self)
            if _mobile_admission(self)[4] is not None
            else None
        )
        with self._discovery_reads(private_sqlite=True, _read_budget=coordinator):
            current_review = _preview_selected_mobile(
                *selectors, review_destination=not records, _read_budget=coordinator
            )
        authoritative_review = replace(
            current_review,
            credential_acknowledgements=reviewed_preview.credential_acknowledgements,
        )
        if records:
            # Only journal-governed destination observations may have changed.
            # Their original/current witnesses are independently checked below.
            # Collision hints are advisory; source identity/mapping/count evidence
            # and every field that drives this lifecycle remain native-derived.
            authoritative_review = replace(
                authoritative_review,
                destination_witnesses=reviewed_preview.destination_witnesses,
                destination_sidecars=reviewed_preview.destination_sidecars,
                selector_provenance=reviewed_preview.selector_provenance,
                identity_conflicts=reviewed_preview.identity_conflicts,
            )
        current_selectors = _selector_evidence(current_review)
        if records:
            if [
                row.model_dump() for row in prepared.credential_review
            ] != credential_review:
                raise ValueError("mobile_credential_review_changed")
            if [
                row.model_dump() for row in prepared.selector_review
            ] != reviewed_selectors:
                raise ValueError("mobile_selector_review_changed")
            # Native owner transitions govern this destination; other candidates
            # retain their original strict physical review.
            for current, original in zip(current_selectors, reviewed_selectors):
                if (
                    current["destination_identity"]
                    == current_review.destination.identity
                ):
                    current["targets"] = original["targets"]
        if current_selectors != reviewed_selectors:
            raise ValueError("mobile_selector_review_changed")
        if (
            reviewed_preview != authoritative_review
            or reviewed_preview.destination_witnesses != destination_witnesses
            or reviewed_preview.destination_sidecars != destination_sidecars
        ):
            raise ValueError("mobile_preview_authority_changed")
        with self._discovery_reads(private_sqlite=True, _read_budget=coordinator):
            source = read_profile_config(selectors[0])
            target = CanonicalConsoleStores(
                *canonical_console_paths(read_profile_config(selectors[1]))
            )
            preview = _preview(
                legacy_mobile_dir(source),
                target,
                source,
                review_destination=False,
                _read_budget=coordinator,
            )
        if preview.issues or preview.source_fingerprint != source_fingerprint:
            raise ValueError("mobile_source_changed")
        for binding, paths in zip(
            bindings, (preview.capture_scope, target.paths), strict=True
        ):
            roots = bootstrap.effective_roots(
                binding["roots"], (registry[name] for name in binding["namespaces"])
            )
            if any(not _contains_capture_path(roots, path) for path in paths):
                raise bootstrap.RecoveryRequired("mobile_path_outside_scope")
        if records:
            reviewed_witnesses = tuple(
                (
                    row.witnesses[-1].path,
                    tuple(
                        (item.path, item.device, item.inode, item.mode)
                        for item in row.witnesses
                    ),
                )
                for row in prepared.targets
            )
            if (
                prepared.inventory_digest != approved_scope
                or reviewed_witnesses != destination_witnesses
            ):
                raise ValueError("mobile_review_changed")
            original_sidecars = tuple(
                (
                    row.witnesses[-1].path,
                    tuple(
                        (item.path, item.device, item.inode, item.mode)
                        for item in row.sidecars
                    ),
                )
                for row in prepared.targets
            )
            if original_sidecars != destination_sidecars:
                raise ValueError("mobile_review_changed")
            if prepared.source_fingerprint != source_fingerprint or tuple(
                row.witnesses[-1].path for row in prepared.targets
            ) != tuple(map(str, target.paths)):
                raise ValueError("mobile_review_changed")
            if records[-1].event == "mobile_path_staged":
                _mobile_publish_creation(self, journal)
                with journal._locked(exclusive=False) as parent:
                    records = journal._records(parent)
                prepared, witnesses = _mobile_state(records)
            _mobile_check_witnesses(records, witnesses, recovering_mode=True)
            if records[-1].event == "mobile_path_intended":
                raise bootstrap.RecoveryRequired("mobile_transition_unsettled")
        else:
            if (
                preview.destination_witnesses != destination_witnesses
                or preview.destination_sidecars != destination_sidecars
            ):
                raise ValueError("mobile_destination_changed")
            from .mobile_lineage import _prepared_predecessor

            prepared = _MobilePrepared(
                predecessor=_prepared_predecessor(self, journal, reviewed_preview),
                bootstrap_root=str(root),
                namespaces=sorted(
                    {name for row in bindings for name in row["namespaces"]}
                ),
                source_selector=str(selectors[0]),
                target_selector=str(selectors[1]),
                source_fingerprint=source_fingerprint,
                inventory_digest=approved_scope,
                selector_fingerprints=[row["fingerprint"] for row in bindings],
                selector_review=reviewed_selectors,
                credential_review=credential_review,
                targets=[
                    {
                        "owner_id": owner,
                        "sidecars": [
                            dict(
                                zip(
                                    ("path", "device", "inode", "mode"),
                                    item,
                                    strict=True,
                                )
                            )
                            for item in dict(destination_sidecars)[chain[-1][0]]
                        ],
                        "witnesses": [
                            dict(
                                zip(
                                    ("path", "device", "inode", "mode"),
                                    witness,
                                    strict=True,
                                )
                            )
                            for witness in chain
                        ],
                    }
                    for owner, (_, chain) in zip(
                        ("db.chachanotes.primary", "db.workspaces", "db.agent_runs"),
                        destination_witnesses,
                        strict=True,
                    )
                ],
            )
            with journal._locked(exclusive=True) as parent:
                journal._append(parent, "mobile_prepared", prepared.model_dump())
            control_records.register_pending(
                root,
                journal.operation_id,
                tuple(prepared.namespaces),
                journal.root.parent,
                tuple(dict.fromkeys(selectors)),
            )
        if records and not pending and len(records) == 1:
            if (
                prepared.bootstrap_root != str(root)
                or prepared.namespaces
                != sorted({name for row in bindings for name in row["namespaces"]})
                or prepared.selector_fingerprints
                != [row["fingerprint"] for row in bindings]
            ):
                raise bootstrap.RecoveryRequired("mobile_pending_scope_changed")
            # Only the prepared-before-effects gap can recreate the missing pair.
            with journal._locked(exclusive=True) as parent:
                journal._flush_record(parent, "000000.json", records[0].model_dump())
                control_records.register_pending(
                    root,
                    journal.operation_id,
                    tuple(prepared.namespaces),
                    journal.root.parent,
                    tuple(dict.fromkeys(selectors)),
                )
        control_records._mobile_pending(self, journal, prepared)
        self._mobile_journal = journal

    @contextmanager
    def mobile_consolidation_owner(self, journal, owner_id):
        """Construct one exact installed owner; retire physical handles before return."""
        from tldw_chatbook.Chat.console_execution_owner import ConsoleExecutionOwner
        from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
        from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

        from .journal import _mobile_active_owner, _mobile_sidecar_state, _mobile_state

        self._check()
        if journal is not getattr(self, "_mobile_journal", None) or any(
            getattr(_local, name, None) is not None
            for name in (
                "mobile_scope",
                "capture_scope",
                "discovery_scope",
                "mobile_history_scope",
                "mobile_sqlite_scope",
            )
        ):
            raise bootstrap.RecoveryRequired("mobile_native_preparation_required")
        from .mobile_native_operation import _require_readers_retired

        _require_readers_retired(self)
        from .mobile_consolidation_apply import _CapturedMobile
        from .mobile_native_operation import _native_preopen

        captured = None
        for candidate in self._scopes:
            if type(candidate) is _CapturedMobile and candidate.active:
                if captured is not None or candidate.journal is not journal:
                    raise ValueError("mobile_native_capture_cohort_changed")
                _native_preopen(candidate, candidate.cancel)
                captured = candidate
        classes = {
            "db.chachanotes.primary": CharactersRAGDB,
            "db.workspaces": WorkspaceDB,
            "db.agent_runs": AgentRunsDB,
        }
        if owner_id not in classes:
            raise ValueError("mobile_owner_scope_invalid")
        with journal._locked(exclusive=False) as parent:
            records = journal._records(parent)
        prepared, witnesses = _mobile_state(records)
        control_records._mobile_pending(self, journal, prepared)
        if records[-1].event not in {
            "mobile_prepared",
            "mobile_capture_verified",
            "mobile_history_verified",
            "mobile_path_observed",
            "mobile_owner_retired",
            "mobile_owner_opened",
            "mobile_mode_observed",
            "mobile_mode_intended",
            "mobile_sidecars_observed",
        }:
            raise bootstrap.RecoveryRequired("mobile_owner_not_retired")
        if (
            _mobile_active_owner(records) is not None
            and _mobile_active_owner(records)["owner_id"] != owner_id
        ):
            raise bootstrap.RecoveryRequired("mobile_owner_not_retired")
        recovering_owner = _mobile_active_owner(records) is not None
        target = next(row for row in prepared.targets if row.owner_id == owner_id)
        for witness in target.witnesses:
            _mobile_check_witnesses(records, witnesses, recovering_mode=True)
            current = witnesses[witness.path]
            if current["inode"] is not None:
                continue
            path = Path(witness.path)
            kind = "database" if witness is target.witnesses[-1] else "directory"
            _mobile_create_path(self, journal, path, kind, witnesses)
            witnesses[str(path)] = _mobile_witness(path)
        owner = {"owner_id": owner_id, "path": target.witnesses[-1].path}
        scope = object.__new__(_MobileScope)
        scope.session, scope.journal, scope.owner = self, journal, owner
        scope.captured = captured
        scope.witnesses, scope.resources = witnesses, []
        scope.sidecars = _mobile_sidecar_state(records, owner_id)
        scope.handed_off = False
        scope.recovering_owner = recovering_owner
        scope.recovering_mode = records[-1].event == "mobile_mode_intended"
        scope.active, scope.close_failed = True, False
        scope.execution_owner = None
        scope.mode_fd = None
        scope.execution_use = None
        scope.execution_stream = None
        scope.execution_fd = None
        scope.repository = object.__new__(classes[owner_id])
        scope.repository._mobile_consolidation_scope = scope
        self._scopes.append(scope)
        _mobile_admission(self)[1].append(scope)
        if not recovering_owner:
            with journal._locked(exclusive=True) as parent:
                journal._append(parent, "mobile_owner_opened", owner)
        _local.mobile_scope = scope
        owner_admitted = False
        try:
            kwargs = {}
            if owner_id == "db.agent_runs":
                scope.execution_owner = ConsoleExecutionOwner._acquire_consolidation(
                    scope
                )
                kwargs = {
                    "execution_owner": scope.execution_owner,
                    "reconcile_on_init": False,
                }
            if owner_id != "db.agent_runs":
                scope.recover_mode()
            owner_admitted = True
            if recovering_owner and owner_id != "db.agent_runs":
                scope.observe_sidecars("recovered")
            if recovering_owner:
                with journal._locked(exclusive=True) as parent:
                    journal._append(parent, "mobile_owner_retired", owner)
                    journal._append(parent, "mobile_owner_opened", owner)
            if owner_id != "db.agent_runs":
                scope.harden_store()
            classes[owner_id].__init__(
                scope.repository, Path(owner["path"]), "mobile-consolidation", **kwargs
            )
            yield scope.repository
        finally:
            try:
                scope.retire()
                if not recovering_owner or owner_admitted:
                    with journal._locked(exclusive=True) as parent:
                        if journal._records(parent)[-1].event != "mobile_mode_intended":
                            journal._append(parent, "mobile_owner_retired", owner)
            finally:
                _local.mobile_scope = None

    def mobile_history_files(self, captured, *, password, cancel):
        """Issue only the fixed imported-history capability of this live operation."""
        from .mobile_history_files import _history_files

        return _history_files(self, captured, password=password, cancel=cancel)

    def _retire(self):
        self._active = False
        for scope in self._scopes:
            scope.retire()
        _mobile_admissions.pop(self, None)
        if getattr(_local, "maintenance_session", None) is self:
            _local.maintenance_session = None


def _mint_maintenance_session(
    roots,
    all_roots,
    control,
    names,
    control_identity,
    *,
    root_entries=(),
    all_root_entries=(),
    recovery_roots=None,
    publication_roots=(),
):
    session = object.__new__(MaintenanceSession)
    session._declared_roots = tuple(roots)
    session._declared_all_roots = tuple(all_roots)
    session._root_entries = tuple(root_entries)
    session._all_root_entries = tuple(all_root_entries)
    session._control = control
    session._names = names
    session._control_identity = control_identity
    session._recovery_roots = recovery_roots
    session._publication_roots = publication_roots
    session._pid = os.getpid()
    session._thread = threading.get_ident()
    session._active = True
    session._scopes = []
    _mobile_admissions[session] = [session._scopes, [], None, None, None]
    session._mobile_attempted_journal = None
    _local.maintenance_session = session
    try:
        session._refresh_roots()
    except BaseException:
        session._active = False
        _local.maintenance_session = None
        raise
    return session


# A native-close failure must retain the actual locks until process exit. This is
# intentionally a conservative quarantine, never GC-driven retry or lock release.
_failed_capture_holds = []


def _acquire_capture_storage(path: Path, *, owner_id: str, read_only: bool):
    """Private-seam consumer of an installed native-held scope, not a bypass flag.

    Owner IDs are resolved through the installed SQLite registry; strings do not
    grant authority. Session identity, physical paths and direction are checked,
    and the returned lease tracks the actual connection lifetime.
    """
    scope = getattr(_local, "capture_scope", None)
    discovery = getattr(_local, "discovery_scope", None)
    if scope is None or discovery is not None:
        # Final discovery is read-only within the held native roots, which can
        # include owners deliberately omitted from the narrower payload scope.
        scope = discovery or getattr(_local, "preview_scope", None)
        if scope is None:
            return None
        scope.check()
        from tldw_chatbook.DB.private_sqlite import SQLITE_OWNER_REGISTRY

        if (
            not read_only
            or not SQLITE_OWNER_REGISTRY[owner_id].recovery_capture_allowed
        ):
            raise bootstrap.RecoveryRequired("discovery_read_only_required")
        selected = lexical_path(path)
        if type(scope) is _DiscoveryScope and not _contains_capture_path(
            scope.session._roots, selected
        ):
            raise bootstrap.RecoveryRequired("capture_source_outside_scope")
        return _CaptureLease(scope)
    scope.check()
    from tldw_chatbook.DB.private_sqlite import SQLITE_OWNER_REGISTRY

    if not SQLITE_OWNER_REGISTRY[owner_id].recovery_capture_allowed:
        raise bootstrap.RecoveryRequired("capture_owner_not_registered")
    selected = lexical_path(path).resolve()
    if read_only:
        try:
            info = os.stat(selected)
        except FileNotFoundError:
            info = None
        if info is not None and any(
            (info.st_dev, info.st_ino) == (device, inode)
            for _, device, inode in scope.sources
        ):
            return _CaptureLease(scope)
    if scope.staging not in selected.parents:
        raise bootstrap.RecoveryRequired("capture_path_outside_scope")
    if selected.exists():
        info = os.stat(selected)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or any(
                (info.st_dev, info.st_ino) == (device, inode)
                for _, device, inode in scope.sources
            )
        ):
            raise bootstrap.RecoveryRequired("capture_target_alias")
    return _CaptureLease(scope)


class _CaptureFileDescriptors:
    """Operation-private FDs with conservative unresolved-close quarantine."""

    def __init__(self, scope):
        budget = getattr(scope, "read_budget", None)
        if budget is not None:
            budget.reserve(512)
        self.scope = scope
        self.fds = []
        self.directory_iterators = []
        self.close_failed = False
        if scope is not None:
            scope.resources.append(self)

    def close_descriptor(self, fd: int) -> None:
        """Retire once, including parent traversal; ambiguity retains exclusion."""
        if self.close_failed:
            raise bootstrap.RecoveryRequired("capture_resources_not_retired")
        try:
            os.close(fd)
        except BaseException:
            # Never retry an FD number after an ambiguous native outcome,
            # including attempts by traversal's exception cleanup.
            self.close_failed = True
            raise bootstrap.RecoveryRequired("capture_resources_not_retired") from None

    def close_directory_iterator(self, iterator) -> None:
        """Retain an actual native iterator after any ambiguous close outcome."""
        if self.close_failed or not any(
            item is iterator for item in self.directory_iterators
        ):
            raise bootstrap.RecoveryRequired("capture_resources_not_retired")
        try:
            iterator.close()
        except BaseException:  # noqa: BLE001 -- Every uncertain close, including cancellation, retains custody.
            self.close_failed = True
            raise bootstrap.RecoveryRequired("capture_resources_not_retired") from None
        self.directory_iterators.remove(iterator)

    def pinned_directory(self, root: Path):
        return bootstrap.pinned_directory(root, _close=self.close_descriptor)

    def retire(self):
        if self.close_failed:
            raise bootstrap.RecoveryRequired("capture_resources_not_retired")
        while self.directory_iterators:
            self.close_directory_iterator(self.directory_iterators[-1])
        while self.fds:
            fd = self.fds[-1]
            self.close_descriptor(fd)
            self.fds.pop()
        if self.scope is not None and self in self.scope.resources:
            self.scope.resources.remove(self)


def _check_capture_file_identity(scope, selected, info, *, source_only=False, owner_id=None):
    scope.check()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise bootstrap.RecoveryRequired("capture_file_not_regular")
    if type(scope) is _DiscoveryScope:
        if not _contains_capture_path(scope.session._roots, selected) and not _config_capture_file(
            scope.config_sources, selected, owner_id, info
        ):
            raise bootstrap.RecoveryRequired("capture_source_outside_scope")
        return
    if type(scope) is _PreviewScope:
        return
    source_identity = any(
        (info.st_dev, info.st_ino) == (dev, ino) for _, dev, ino in scope.sources
    )
    if scope.staging in selected.parents and not source_only:
        if source_identity:
            raise bootstrap.RecoveryRequired("capture_target_alias")
        return
    if not source_identity:
        raise bootstrap.RecoveryRequired("capture_source_outside_scope")


# Explicit installed owners; identifiers grant no path or maintenance authority.
_RAW_RECOVERY_LIMITS = {
    "research.paste_staging": 64 * 1024,
    "collections.archives": 1,
    "rag.definitions": 16 * 1024**2,
    "rag.projections": 256 * 1024**3,
    "recovered.media": 512 * 1024**2,
    "plugins": 256 * 1024**3,
    "generation.assets": 256 * 1024**3,
    "diagnostics.logs": 256 * 1024**3,
    "tokenizers.custom": 256 * 1024**3,
    "skills": 256 * 1024**3,
    "persona.assets": 256 * 1024**3,
    "persona.actor_packs": 256 * 1024**3,
    "persona.visual_identity": 256 * 1024**3,
    "persona.visual_identity_builtin": 256 * 1024**3,
    "tts.voices": 256 * 1024**3,
    "models.artifacts": 256 * 1024**3,
    "config": 16 * 1024**2,
    "config.history": 16 * 1024**2,
    "personas": 256 * 1024**3,
    "chat.dictionary_history": 256 * 1024**3,
    "chat.rag_context": 256 * 1024**3,
    "chat.grammars": 256 * 1024**3,
    "feedback": 256 * 1024**3,
    "audio.history": 256 * 1024**3,
    "chat.prompt_history": 256 * 1024**3,
    "ui.state": 256 * 1024**3,
    "ui.emoji_recents": 256 * 1024**3,
    "ui.themes": 256 * 1024**3,
    "chatbooks.registry": 256 * 1024**3,
    "chatbooks.archives": 256 * 1024**3,
    "chat.dictionaries": 256 * 1024**3,
    "chunking.templates": 256 * 1024**3,
    "notes.templates": 256 * 1024**3,
    "chat.prompts": 256 * 1024**3,
    "generation.styles": 256 * 1024**3,
    "external.files": 256 * 1024**3,
    "eval.definitions": 1024**4,
    "mcp.local": 16 * 1024**2,
    "mcp.targets": 16 * 1024**2,
    "mcp.context": 16 * 1024**2,
    "mcp.permissions": 16 * 1024**2,
    "mcp.history": 256 * 1024**3,
    "runtime.source_state": 16 * 1024**2,
    "tamagotchi.config": 16 * 1024**2,
    "citations.records_choice": 16 * 1024**2,
    "workspaces.change_tracking": 256 * 1024**3,
    "agents.history": 256 * 1024**3,
    "subscriptions.assets": 256 * 1024**3,
}


def _recovery_file_limit(owner_id: str, max_bytes: int) -> None:
    if owner_id not in _RAW_RECOVERY_LIMITS:
        raise bootstrap.RecoveryRequired("capture_owner_not_registered")
    if (
        type(max_bytes) is not int
        or max_bytes <= 0
        or max_bytes > _RAW_RECOVERY_LIMITS[owner_id]
    ):
        raise ValueError("invalid_capture_byte_limit")


def _read_recovery_file(owner_id: str, candidate: Path, *, max_bytes: int) -> bytes:
    """Return bounded definition bytes only after positive reader retirement."""
    if type(max_bytes) is not int or max_bytes <= 0 or max_bytes > 16 * 1024**2:
        raise ValueError("invalid_capture_byte_limit")
    return _consume_recovery_file(
        owner_id, candidate, max_bytes=max_bytes, collect=True
    )


def _staged_credential_path(scope, candidate: Path, *, allow_missing=False):
    """Require a private staged regular file, distinct from captured sources."""
    scope.check()
    selected = lexical_path(candidate)
    if scope.staging not in selected.parents:
        raise bootstrap.RecoveryRequired("capture_path_outside_scope")
    try:
        info = os.stat(selected, follow_symlinks=False)
    except FileNotFoundError:
        if allow_missing:
            return selected, None
        raise
    _check_capture_file_identity(scope, selected, info)
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise bootstrap.RecoveryRequired("credential_staging_required")
    return selected, info


def _read_staged_credential_file(candidate: Path, *, max_bytes: int) -> bytes | None:
    """Read only a native-held staged copy; None selects ordinary staging I/O."""
    scope = getattr(_local, "capture_scope", None)
    if scope is None:
        return None
    selected, _ = _staged_credential_path(scope, candidate)
    return _consume_recovery_file(
        "config", selected, max_bytes=max_bytes, collect=True, private=True
    )


def _write_staged_credential_file(candidate: Path, data: str) -> bool:
    """Write private staged text under capture authority, preserving sources."""
    scope = getattr(_local, "capture_scope", None)
    if scope is None:
        return False
    if type(data) is not str:
        raise TypeError("credential_text_required")
    encoded = data.encode("utf-8")
    if len(encoded) > 16 * 1024**2:
        raise ValueError("credential_resource_limit")
    selected, original = _staged_credential_path(scope, candidate, allow_missing=True)
    import uuid

    temporary = ".credential-" + uuid.uuid4().hex
    resources = _CaptureFileDescriptors(scope)
    try:
        with resources.pinned_directory(selected.parent) as parent:
            fd = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=parent,
            )
            resources.fds.append(fd)
            try:
                view = memoryview(encoded)
                while view:
                    count = os.write(fd, view)
                    if count <= 0:
                        raise OSError("capture_write_unavailable")
                    view = view[count:]
                os.fsync(fd)
                _, current = _staged_credential_path(
                    scope, selected, allow_missing=True
                )
                held_parent, current_parent = os.fstat(parent), os.stat(selected.parent)
                current_identity = (
                    None if current is None else (current.st_dev, current.st_ino)
                )
                original_identity = (
                    None if original is None else (original.st_dev, original.st_ino)
                )
                if current_identity != original_identity or (
                    held_parent.st_dev,
                    held_parent.st_ino,
                ) != (current_parent.st_dev, current_parent.st_ino):
                    raise bootstrap.RecoveryRequired("capture_target_changed")
                if original is None:
                    os.link(
                        temporary,
                        selected.name,
                        src_dir_fd=parent,
                        dst_dir_fd=parent,
                        follow_symlinks=False,
                    )
                else:
                    os.replace(
                        temporary, selected.name, src_dir_fd=parent, dst_dir_fd=parent
                    )
                os.fsync(parent)
            finally:
                try:
                    os.unlink(temporary, dir_fd=parent)
                except FileNotFoundError:
                    pass
    finally:
        resources.retire()
    return True


def _check_recovery_file(
    owner_id: str,
    candidate: Path,
    *,
    max_bytes: int,
    cancel: threading.Event | None = None,
) -> None:
    """Check opaque bytes in bounded chunks without exposing a native handle."""
    _consume_recovery_file(
        owner_id, candidate, max_bytes=max_bytes, collect=False, cancel=cancel
    )


def _recovery_read_budget(scope, supplied):
    """Select accounting only; source admission remains with the native scope."""
    native = getattr(scope, "read_budget", None)
    if supplied is None:
        return native
    from tldw_chatbook.Chat.console_trace_read_budget import _TraceReadBudget

    from .mobile_preview_budget import current

    if type(supplied) is not _TraceReadBudget:
        raise TypeError("native_read_budget_required")
    active = current()
    expected = active.read_budget if active is not None else native
    if expected is not None and supplied is not expected:
        raise ValueError("mobile_preview_budget_changed")
    return supplied


def _digest_recovery_file(
    owner_id: str,
    candidate: Path,
    *,
    max_bytes: int,
    cancel: threading.Event | None = None,
    _read_budget=None,
) -> tuple[int, str]:
    """Return actual byte count/SHA256 only after positive native retirement."""
    return _consume_recovery_file(
        owner_id,
        candidate,
        max_bytes=max_bytes,
        collect=False,
        cancel=cancel,
        digest=True,
        _read_budget=_read_budget,
    )


def _consume_recovery_file(
    owner_id: str,
    candidate: Path,
    *,
    max_bytes: int,
    collect: bool,
    cancel: threading.Event | None = None,
    digest: bool = False,
    private: bool = False,
    _read_budget=None,
) -> bytes | tuple[int, str] | None:
    """Return bounded definition bytes after native reader retirement."""
    _recovery_file_limit(owner_id, max_bytes)
    # Final rediscovery may run inside capture_scope. Its bounded reads use the
    # explicitly held discovery namespace, not the narrower payload source set.
    scope = (
        getattr(_local, "discovery_scope", None)
        or getattr(_local, "capture_scope", None)
        or getattr(_local, "preview_scope", None)
    )
    native_budget = getattr(scope, "read_budget", None)
    read_budget = _recovery_read_budget(scope, _read_budget)
    if read_budget is not None:
        from .mobile_preview_budget import path_cost

        read_budget.reserve(2048 + path_cost(candidate, copies=2))
    selected = lexical_path(candidate)
    lease = acquire_storage(selected) if scope is None else None
    resources = _CaptureFileDescriptors(scope)
    try:
        if scope is not None:
            scope.check()
        with resources.pinned_directory(selected.parent) as parent:
            fd = os.open(
                selected.name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=parent,
            )
            resources.fds.append(fd)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise bootstrap.RecoveryRequired("capture_file_not_regular")
            if private and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
                raise bootstrap.RecoveryRequired("credential_staging_required")
            if scope is not None:
                _check_capture_file_identity(scope, selected, info, owner_id=owner_id)
            if read_budget is not None:
                if info.st_size > max_bytes:
                    raise ValueError("definition_byte_limit")
                read_budget.reserve(256 + (2 * info.st_size if collect else 0))
            chunks = []
            import hashlib

            hasher = hashlib.sha256() if digest else None
            total = 0
            digest_buffer = None
            while True:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("cancelled")
                if scope is not None:
                    scope.check()
                size = min(1024**2, max_bytes - total + 1)
                if read_budget is not None:
                    size = min(size, max(1, info.st_size - total + 1))
                    read_budget.reserve(768)
                if native_budget is not None and not collect:
                    copies = (
                        scope.sqlite_copies if type(scope) is _DiscoveryScope else scope
                    )
                    view = copies._buffer()[: min(size, 65536)]
                    length = os.readv(fd, [view])
                    chunk = view[:length]
                elif (
                    _read_budget is not None
                    and digest
                    and not collect
                    and hasattr(os, "readv")
                ):
                    if digest_buffer is None:
                        if type(scope) is _CaptureScope:
                            if scope._digest_buffer is None:
                                read_budget.reserve(65536 + 1024)
                                scope._digest_buffer = memoryview(bytearray(65536))
                            digest_buffer = scope._digest_buffer
                        else:
                            width = min(65536, max(1, info.st_size + 1))
                            read_budget.reserve(width + 1024)
                            digest_buffer = memoryview(bytearray(width))
                    view = digest_buffer[: min(size, len(digest_buffer))]
                    length = os.readv(fd, [view])
                    chunk = view[:length]
                else:
                    if _read_budget is not None:
                        read_budget.reserve(64 + size)
                    chunk = os.read(fd, size)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError("definition_byte_limit")
                if collect:
                    chunks.append(chunk)
                if hasher is not None:
                    hasher.update(chunk)
            if scope is not None:
                after = os.fstat(fd)
                _check_capture_file_identity(scope, selected, after, owner_id=owner_id)
                if private and (after.st_uid != os.geteuid() or after.st_mode & 0o077):
                    raise bootstrap.RecoveryRequired("credential_staging_required")
                current_parent = os.stat(selected.parent)
                held_parent = os.fstat(parent)
                if (current_parent.st_dev, current_parent.st_ino) != (
                    held_parent.st_dev,
                    held_parent.st_ino,
                ):
                    raise bootstrap.RecoveryRequired("capture_target_changed")
            if hasher is not None:
                if _read_budget is not None:
                    read_budget.reserve(512)
                return total, hasher.hexdigest()
            return b"".join(chunks) if collect else None
    finally:
        # If native retirement fails, ordinary admission is retained too. Never
        # release a lease around a potentially live descriptor.
        resources.retire()
        if lease is not None:
            lease.close()


def copy_capture_file(
    owner_id: str,
    source: Path,
    destination: Path,
    cancel: threading.Event,
    *,
    max_bytes: int,
    _read_budget=None,
) -> None:
    """Copy one enrolled regular file into private staging without exposed handles.

    The fixed native maintenance scope grants authority; the installed owner ID
    alone never does. Every acquired descriptor is retired before return, or its
    unresolved resource retains native exclusion through the existing quarantine.
    """
    _recovery_file_limit(owner_id, max_bytes)
    scope = getattr(_local, "capture_scope", None)
    if scope is None:
        raise bootstrap.RecoveryRequired("capture_requires_maintenance")
    scope.check()
    read_budget = _recovery_read_budget(scope, _read_budget)
    if _read_budget is not None:
        from .mobile_preview_budget import path_cost

        read_budget.reserve(
            2048 + path_cost(source, copies=2) + path_cost(destination, copies=2)
        )
    source = lexical_path(source)
    destination = lexical_path(destination)
    if scope.staging not in destination.parents:
        raise bootstrap.RecoveryRequired("capture_path_outside_scope")
    if cancel.is_set():
        raise InterruptedError("cancelled")
    resources = _CaptureFileDescriptors(scope)
    try:
        # Pinned no-follow parent traversal follows the established private-path
        # boundary. Native data descriptors stay tracked across every exception.
        with resources.pinned_directory(source.parent) as parent:
            fd = os.open(
                source.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
            )
            resources.fds.append(fd)
            info = os.fstat(fd)
            _check_capture_file_identity(scope, source, info, source_only=True)
        with resources.pinned_directory(destination.parent) as parent:
            destination_parent_identity = os.fstat(parent)
            scope.check()
            out = os.open(
                destination.name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=parent,
            )
            resources.fds.append(out)
            if not stat.S_ISREG(os.fstat(out).st_mode):
                raise bootstrap.RecoveryRequired("capture_target_alias")
        total = 0
        while True:
            scope.check()
            if cancel.is_set():
                raise InterruptedError("cancelled")
            width = min(1024**2, max_bytes - total + 1)
            if _read_budget is not None:
                read_budget.reserve(64 + width)
            chunk = os.read(fd, width)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("capture_byte_limit")
            if _read_budget is not None:
                read_budget.reserve(256)
            view = memoryview(chunk)
            while view:
                count = os.write(out, view)
                if count <= 0:
                    raise OSError("capture_write_unavailable")
                if _read_budget is not None:
                    read_budget.reserve(256)
                view = view[count:]
        os.fsync(out)
        scope.check()
        current_parent = os.stat(destination.parent)
        if (current_parent.st_dev, current_parent.st_ino) != (
            destination_parent_identity.st_dev,
            destination_parent_identity.st_ino,
        ):
            raise bootstrap.RecoveryRequired("capture_target_changed")
        current_target = os.stat(destination, follow_symlinks=False)
        held_target = os.fstat(out)
        if (current_target.st_dev, current_target.st_ino) != (
            held_target.st_dev,
            held_target.st_ino,
        ):
            raise bootstrap.RecoveryRequired("capture_target_changed")
    finally:
        resources.retire()
