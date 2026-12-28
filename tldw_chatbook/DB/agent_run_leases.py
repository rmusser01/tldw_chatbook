"""Cross-platform per-process advisory lock leases for multi-instance AgentRunsDB (TASK-48309, ADR-428)."""

from __future__ import annotations

import atexit
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import threading
import time
from typing import TypeVar
import uuid

from tldw_chatbook.Utils.timestamps import utc_now_iso

_RowT = TypeVar("_RowT")
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SAFE_OWNER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_PROCESS_START_NS = time.time_ns()


def _validate_owner_instance_id(owner_instance_id: str) -> str:
    if not isinstance(owner_instance_id, str) or not _SAFE_OWNER_ID_RE.match(
        owner_instance_id
    ):
        raise ValueError(f"Invalid owner_instance_id: {owner_instance_id!r}")
    return owner_instance_id


def _user_runtime_scope() -> str:
    if hasattr(os, "getuid"):
        return f"u{os.getuid()}"
    raw_user = os.environ.get("USERNAME") or os.environ.get("USER") or "user"
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", raw_user)[:32] or "user"
    return f"u_{safe}"


def owners_dir_for_db(db_path: str | Path) -> Path:
    """Return an OS-temp ephemeral owners directory keyed by resolved ``db_path``.

    Keeping advisory lease locks and run-claim markers outside the profile DB
    directory ensures whole-profile Backup & Restore never observes transient
    lock files and avoids Windows ``WinError 32`` folder-rename contention.
    """
    resolved = str(Path(db_path).resolve())
    digest = hashlib.sha256(resolved.encode("utf-8", errors="replace")).hexdigest()[:24]
    return Path(tempfile.gettempdir()) / f"tldw_chatbook_run_leases_{_user_runtime_scope()}" / digest


def _claim_filename(run_id: str) -> str:
    if _SAFE_RUN_ID_RE.match(run_id):
        return f"{run_id}.json"
    digest = hashlib.sha256(run_id.encode("utf-8", errors="replace")).hexdigest()
    return f"h-{digest}.json"


def _claim_path(owners_dir: Path, run_id: str) -> Path:
    return owners_dir / "runs" / _claim_filename(run_id)


def _acquire_nonblocking_fd_lock(fd: int) -> bool:
    """Try to acquire an exclusive non-blocking OS advisory lock on ``fd``."""
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                return False
            raise
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
            return False
        raise


def _release_fd_lock(fd: int) -> None:
    """Best-effort release of an OS advisory lock on ``fd``."""
    if sys.platform == "win32":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        return
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


@dataclass(frozen=True, slots=True)
class RunOwnerClaim:
    """Durable process-lease metadata recorded for one active agent run."""

    run_id: str
    owner_instance_id: str
    host_pid: int
    process_start_time_ns: int
    claimed_at: str


class ProcessRunLease:
    """OS-advisory-lock-backed process identity for one Chatbook instance."""

    def __init__(
        self,
        *,
        owners_dir: Path,
        owner_instance_id: str,
        host_pid: int,
        process_start_time_ns: int,
        lock_path: Path,
        fd: int,
    ) -> None:
        self.owners_dir = owners_dir
        self.owner_instance_id = owner_instance_id
        self.host_pid = host_pid
        self.process_start_time_ns = process_start_time_ns
        self.lock_path = lock_path
        self._fd: int | None = fd
        self._lock = threading.Lock()
        self._released = False

    @classmethod
    def acquire(
        cls,
        owners_dir: Path,
        *,
        owner_instance_id: str | None = None,
        register_atexit: bool = True,
    ) -> ProcessRunLease:
        """Create and lock ``<owners_dir>/<owner_instance_id>.lock``."""
        owners_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            for target_dir in (owners_dir.parent, owners_dir):
                try:
                    os.chmod(target_dir, 0o700)
                except OSError:
                    pass
        instance_id = (
            _validate_owner_instance_id(owner_instance_id)
            if owner_instance_id is not None
            else uuid.uuid4().hex
        )
        lock_path = owners_dir / f"{instance_id}.lock"
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(lock_path), flags, 0o600)
        try:
            if sys.platform == "win32":
                # Ensure at least 1 byte exists before msvcrt.locking locks byte 0.
                os.lseek(fd, 0, os.SEEK_END)
                if os.lseek(fd, 0, os.SEEK_CUR) == 0:
                    os.write(fd, b" ")
            if not _acquire_nonblocking_fd_lock(fd):
                raise RuntimeError(
                    f"Owner lease lock already held: {lock_path}"
                )
            host_pid = os.getpid()
            payload = json.dumps(
                {
                    "owner_instance_id": instance_id,
                    "host_pid": host_pid,
                    "process_start_time_ns": _PROCESS_START_NS,
                    "started_at": utc_now_iso(),
                },
                sort_keys=True,
            ).encode("utf-8")
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, payload)
            os.fsync(fd)
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

        lease = cls(
            owners_dir=owners_dir,
            owner_instance_id=instance_id,
            host_pid=host_pid,
            process_start_time_ns=_PROCESS_START_NS,
            lock_path=lock_path,
            fd=fd,
        )
        if register_atexit:
            atexit.register(lease.release)
        return lease

    @property
    def active(self) -> bool:
        with self._lock:
            return not self._released and self._fd is not None

    def release(self) -> None:
        """Unlock, close, and remove this process's advisory lock file."""
        with self._lock:
            if self._released:
                return
            self._released = True
            fd = self._fd
            self._fd = None
        if fd is not None:
            try:
                _release_fd_lock(fd)
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
        try:
            self.lock_path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def __enter__(self) -> ProcessRunLease:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


_PROCESS_LEASES_LOCK = threading.Lock()
_PROCESS_LEASES: dict[Path, ProcessRunLease] = {}


def get_or_acquire_process_lease(db_path: str | Path) -> ProcessRunLease:
    """Return this process's singleton lease for ``db_path``'s owners directory."""
    owners_dir = owners_dir_for_db(db_path)
    with _PROCESS_LEASES_LOCK:
        existing = _PROCESS_LEASES.get(owners_dir)
        if existing is not None and existing.active:
            return existing
        lease = ProcessRunLease.acquire(owners_dir, register_atexit=True)
        _PROCESS_LEASES[owners_dir] = lease
        return lease


def release_cached_process_lease(db_path: str | Path) -> None:
    """Release and drop this process's cached lease for ``db_path`` (used in cleanup/tests)."""
    owners_dir = owners_dir_for_db(db_path)
    with _PROCESS_LEASES_LOCK:
        lease = _PROCESS_LEASES.pop(owners_dir, None)
    if lease is not None:
        lease.release()


def claim_run(
    owners_dir: Path,
    run_id: str,
    lease: ProcessRunLease,
) -> RunOwnerClaim:
    """Atomically record ``(owner_instance_id, host_pid, process_start_time_ns)`` for a run."""
    runs_dir = owners_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    claim = RunOwnerClaim(
        run_id=run_id,
        owner_instance_id=lease.owner_instance_id,
        host_pid=lease.host_pid,
        process_start_time_ns=lease.process_start_time_ns,
        claimed_at=utc_now_iso(),
    )
    target = _claim_path(owners_dir, run_id)
    tmp_path = runs_dir / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    data = json.dumps(
        {
            "run_id": claim.run_id,
            "owner_instance_id": claim.owner_instance_id,
            "host_pid": claim.host_pid,
            "process_start_time_ns": claim.process_start_time_ns,
            "claimed_at": claim.claimed_at,
        },
        sort_keys=True,
    ).encode("utf-8")
    fd = os.open(str(tmp_path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    os.replace(tmp_path, target)
    return claim


def read_run_claim(owners_dir: Path, run_id: str) -> RunOwnerClaim | None:
    """Read the recorded lease claim for ``run_id``, or ``None`` if absent/corrupt."""
    path = _claim_path(owners_dir, run_id)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    owner_id = raw.get("owner_instance_id")
    host_pid = raw.get("host_pid")
    start_ns = raw.get("process_start_time_ns")
    claimed_at = raw.get("claimed_at")
    if (
        not isinstance(owner_id, str)
        or not _SAFE_OWNER_ID_RE.match(owner_id)
        or not isinstance(host_pid, int)
        or not isinstance(start_ns, int)
        or not isinstance(claimed_at, str)
    ):
        return None
    return RunOwnerClaim(
        run_id=str(raw.get("run_id") or run_id),
        owner_instance_id=owner_id,
        host_pid=host_pid,
        process_start_time_ns=start_ns,
        claimed_at=claimed_at,
    )


def release_run_claim(owners_dir: Path, run_id: str) -> None:
    """Best-effort delete a run's claim file once the run reaches a terminal state."""
    try:
        _claim_path(owners_dir, run_id).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


def is_owner_lease_live(
    owners_dir: Path,
    owner_instance_id: str,
    *,
    cleanup_stale: bool = True,
) -> bool:
    """Probe whether ``owner_instance_id`` still holds its OS advisory lock file."""
    if not isinstance(owner_instance_id, str) or not _SAFE_OWNER_ID_RE.match(
        owner_instance_id
    ):
        return False
    lock_path = owners_dir / f"{owner_instance_id}.lock"
    if not lock_path.exists():
        return False
    try:
        fd = os.open(str(lock_path), os.O_RDWR)
    except FileNotFoundError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True

    acquired = False
    try:
        acquired = _acquire_nonblocking_fd_lock(fd)
        if not acquired:
            return True
        _release_fd_lock(fd)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass

    if acquired and cleanup_stale:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass
    return False


def has_any_other_live_owner(
    owners_dir: Path,
    *,
    self_owner_id: str | None = None,
) -> bool:
    """Return True if any sibling owner holds a live advisory lock in ``owners_dir``."""
    if not owners_dir.is_dir():
        return False
    try:
        entries = list(owners_dir.glob("*.lock"))
    except OSError:
        return False
    for lock_file in entries:
        owner_id = lock_file.stem
        if self_owner_id and owner_id == self_owner_id:
            continue
        if is_owner_lease_live(owners_dir, owner_id, cleanup_stale=True):
            return True
    return False


def _extract_run_id(row: object) -> str:
    if isinstance(row, (sqlite3.Row, Mapping)):
        return str(row["id"])
    return str(row)


def filter_reconcilable_orphan_rows(
    rows: Iterable[_RowT],
    *,
    owners_dir: Path,
    self_owner_id: str | None = None,
    protect_self: bool = False,
) -> list[_RowT]:
    """Return only those ``running`` rows whose owning process is dead (or legacy unowned with no live siblings)."""
    row_list = list(rows)
    if not row_list:
        return []
    live_cache: dict[str, bool] = {}
    other_live_cached: bool | None = None
    reconcilable: list[_RowT] = []

    for row in row_list:
        run_id = _extract_run_id(row)
        claim = read_run_claim(owners_dir, run_id)
        if claim is None:
            if other_live_cached is None:
                other_live_cached = has_any_other_live_owner(
                    owners_dir, self_owner_id=self_owner_id
                )
            if not other_live_cached:
                reconcilable.append(row)
            continue

        owner_id = claim.owner_instance_id
        if self_owner_id and owner_id == self_owner_id:
            if not protect_self:
                reconcilable.append(row)
            continue

        is_live = live_cache.get(owner_id)
        if is_live is None:
            is_live = is_owner_lease_live(
                owners_dir, owner_id, cleanup_stale=True
            )
            live_cache[owner_id] = is_live
        if not is_live:
            reconcilable.append(row)

    return reconcilable


def init_db_lease(
    db_path_str: str,
    *,
    is_memory: bool,
    read_only: bool,
    owner_lease: ProcessRunLease | None = None,
) -> tuple[Path | None, ProcessRunLease | None]:
    """Resolve ``(owners_dir, process_lease)`` for an ``AgentRunsDB`` instance."""
    if is_memory or read_only:
        return None, None
    try:
        owners_dir = owners_dir_for_db(db_path_str)
    except (OSError, RuntimeError):
        return None, None
    if owner_lease is not None:
        return owners_dir, owner_lease
    try:
        return owners_dir, get_or_acquire_process_lease(db_path_str)
    except (OSError, RuntimeError):
        return owners_dir, None


def filter_orphan_rows(
    rows: Iterable[_RowT],
    *,
    owners_dir: Path | None,
    owner_lease: ProcessRunLease | None,
    force: bool = False,
) -> list[_RowT]:
    """Convenience wrapper around ``filter_reconcilable_orphan_rows`` for DB callers."""
    if owners_dir is None:
        return list(rows)
    return filter_reconcilable_orphan_rows(
        rows,
        owners_dir=owners_dir,
        self_owner_id=owner_lease.owner_instance_id if owner_lease else None,
        protect_self=force,
    )


def release_run_claims(owners_dir: Path | None, run_ids: Iterable[object]) -> None:
    """Best-effort remove per-run claim files for a sequence of reconciled IDs."""
    if owners_dir is None:
        return
    for run_id in run_ids:
        release_run_claim(owners_dir, str(run_id))


__all__ = [
    "ProcessRunLease",
    "RunOwnerClaim",
    "claim_run",
    "filter_orphan_rows",
    "filter_reconcilable_orphan_rows",
    "get_or_acquire_process_lease",
    "has_any_other_live_owner",
    "init_db_lease",
    "is_owner_lease_live",
    "owners_dir_for_db",
    "read_run_claim",
    "release_cached_process_lease",
    "release_run_claim",
    "release_run_claims",
]
