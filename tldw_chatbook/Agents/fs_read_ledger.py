"""TASK-28238 phase 1: per-run read-ledger for the fs stale-write guard.

Concurrent fleet children share ONE LocalToolProvider (that is why
RunToolPolicy keys its caps by (run_id, tool)); a per-provider ledger would
let one child's write mask a sibling's staleness. So entries key on
(run_id, canonical_path). The canonical path uses the SAME normalization as
the fs_write CAS lock (`os.path.normcase(str(p.absolute()))`,
Tools/local_tool_impls.py `_write_lock_for`) so the two mechanisms agree.

Bounded: at most ``max_paths_per_run`` entries per run_id, oldest evicted —
necessary because the MCP server provider (MCP/local_server_tools.py
build_server_local_provider) lives for the process with run_id always "".
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MAX_PATHS_PER_RUN = 512


def canonical_ledger_key(resolved: Path) -> str:
    """The ledger's path identity; byte-identical to the fs_write CAS lock key.

    Args:
        resolved: An already-resolved path (resolve_workspace_path output).

    Returns:
        ``os.path.normcase(str(resolved.absolute()))``.
    """
    return os.path.normcase(str(resolved.absolute()))


@dataclass(frozen=True)
class ReadStamp:
    """What this run last saw at a path: a whole-file hash, or absence."""

    sha256: str | None
    size: int

    @classmethod
    def absent(cls) -> "ReadStamp":
        """A stamp recording that the path did not exist when read.

        Returns:
            A ``ReadStamp`` with ``sha256=None`` and ``size=0``.
        """
        return cls(sha256=None, size=0)

    @property
    def is_absent(self) -> bool:
        """True when this stamp recorded a missing file.

        Returns:
            ``True`` if this stamp recorded absence (``sha256 is None``),
            ``False`` for a present-file stamp.
        """
        return self.sha256 is None


class ReadLedger:
    """Thread-safe (run_id, canonical_path) -> ReadStamp map with a per-run cap."""

    def __init__(self, max_paths_per_run: int = DEFAULT_MAX_PATHS_PER_RUN) -> None:
        """Create a ledger.

        Args:
            max_paths_per_run: Entry cap per run_id; oldest evicted on overflow.
        """
        self._max = max(1, int(max_paths_per_run))
        self._lock = threading.Lock()
        # run_id -> OrderedDict[canonical_path, ReadStamp] (insertion-ordered
        # for oldest-first eviction; move_to_end on re-record).
        self._by_run: dict[str, OrderedDict[str, ReadStamp]] = {}

    def _put(self, run_id: str, canonical_path: str, stamp: ReadStamp) -> None:
        with self._lock:
            entries = self._by_run.setdefault(str(run_id), OrderedDict())
            if canonical_path in entries:
                entries.move_to_end(canonical_path)
            entries[canonical_path] = stamp
            while len(entries) > self._max:
                entries.popitem(last=False)

    def record_present(
        self, run_id: str, canonical_path: str, sha256: str, size: int
    ) -> None:
        """Record that ``run_id`` read a present file with this content hash.

        Args:
            run_id: The run whose read this is.
            canonical_path: ``canonical_ledger_key`` output for the path.
            sha256: Whole-file content hash observed.
            size: File size in bytes observed.
        """
        self._put(run_id, canonical_path, ReadStamp(sha256=sha256, size=int(size)))

    def record_absent(self, run_id: str, canonical_path: str) -> None:
        """Record that ``run_id`` observed the path missing.

        Args:
            run_id: The run whose read this is.
            canonical_path: ``canonical_ledger_key`` output for the path.
        """
        self._put(run_id, canonical_path, ReadStamp.absent())

    def update_written(
        self, run_id: str, canonical_path: str, sha256: str, size: int
    ) -> None:
        """Record the content ``run_id`` itself just wrote (same as a fresh read).

        Args:
            run_id: The run that performed the write.
            canonical_path: ``canonical_ledger_key`` output for the path.
            sha256: Hash of the content actually written.
            size: Size in bytes of the content actually written.
        """
        self.record_present(run_id, canonical_path, sha256, size)

    def stamp_for(self, run_id: str, canonical_path: str) -> ReadStamp | None:
        """Return what ``run_id`` last saw at the path, or None if never read.

        Args:
            run_id: The run whose ledger to consult.
            canonical_path: ``canonical_ledger_key`` output for the path.

        Returns:
            The recorded ``ReadStamp``, or ``None`` if this run has never
            recorded an entry for the path.
        """
        with self._lock:
            entries = self._by_run.get(str(run_id))
            if entries is None:
                return None
            return entries.get(canonical_path)

    def observe_local(self, args: dict, root: Path, worker_result: str | None) -> None:
        """Use pinned worker stamps for direct reads and preflight other local reads."""
        import hashlib

        from tldw_chatbook.Agents.run_context import current_run_id
        from tldw_chatbook.Tools.local_tool_impls import (
            LocalToolError,
            _read_bounded_bytes,
            resolve_workspace_path,
        )

        raw = args.get("path")
        if not isinstance(raw, str) or not raw:
            return
        if worker_result is not None:
            # The pinned direct-read worker checked every lexical component.
            # A second resolution could follow a replacement link.
            from tldw_chatbook.Tools.remote_workspace_executor import (
                parse_fs_read_stamps,
            )

            stamps = parse_fs_read_stamps(worker_result)
            if stamps is not None and (run_id := current_run_id()):
                key = canonical_ledger_key(Path(root) / raw)
                self.record_present(run_id, key, *stamps)
            return
        try:
            resolved = resolve_workspace_path(raw, Path(root).resolve(), intent="read")
        except (LocalToolError, OSError, ValueError):
            return  # refused path: not an observation
        key = canonical_ledger_key(resolved)
        run_id = current_run_id()
        if not run_id:
            # Qodo #2: the process-lived MCP server provider
            # (MCP/local_server_tools.py build_server_local_provider) serves
            # MANY independent clients, all with an empty run_id -- keying
            # them into one shared "" bucket would let client B's write
            # refresh the stamp client A read, masking A's own stale
            # overwrite (the exact failure per-run keying exists to
            # prevent). No run identity -> no guard state, matching
            # pre-feature behavior for these callers.
            return
        try:
            present = resolved.is_file()
        except OSError:
            return  # e.g. EACCES on a parent dir -- not an observation
        if not present:
            self.record_absent(run_id, key)
            return
        try:
            data = _read_bounded_bytes(resolved)
        except (LocalToolError, OSError):
            return
        self.record_present(run_id, key, hashlib.sha256(data).hexdigest(), len(data))
