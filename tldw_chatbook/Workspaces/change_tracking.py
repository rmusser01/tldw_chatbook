"""Shadow-git change tracking for workspace roots (Agent Change Review).

TASK-1970, spec `Docs/superpowers/specs/2026-08-02-agent-change-review-design.md`.

One shadow repo per CANONICAL root path (symlinks resolved), `GIT_DIR` under
the app data dir, `core.worktree` pointing at the root — nothing named
``.git`` is ever created inside the user's tree, and the user's own git
state (repo, index, HEAD, stashes) is never touched.

Hardening that is not optional (each item is a real first-turn failure on a
real dev machine):

* local ``user.name``/``user.email`` — ``git commit`` fails outright without
  an identity;
* ``commit.gpgsign=false`` — a global ``gpgsign=true`` would try to sign (or
  prompt on) every snapshot;
* ``core.hooksPath`` pinned to an empty directory — global husky-style hooks
  must not fire on snapshots (``--no-verify`` is belt-and-braces on top);
* ``gc.auto=0`` — GC is scheduled by retention (TASK-1975), never mid-turn;
* every invocation passes explicit ``--git-dir``/``--work-tree``, scrubs
  ``GIT_*`` from the environment, and sets ``GIT_TERMINAL_PROMPT=0``.

All porcelain/diff parsing is ``-z`` NUL-delimited: paths containing spaces,
newlines, or arbitrary UTF-8 are data, and ``restore_paths`` executes file
operations from parsed paths.

Locking is a per-repo in-process lock plus a portable atomic-``mkdir``
lockdir (``flock`` does not exist on Windows and CI runs Windows lanes),
with stale-lock takeover so a crashed process cannot starve snapshots.
"""

from __future__ import annotations

import asyncio
import hashlib
import locale
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Sequence

from loguru import logger

from tldw_chatbook.Utils.path_validation import validate_path

#: Patterns for the shadow repo's ``info/exclude`` — noise no review should
#: carry. The user's own ``.gitignore`` files are additionally honored by git
#: itself (with the tool-touched force-add carve-out applied in TASK-1971).
FORCED_EXCLUDES: tuple[str, ...] = (
    # Both spellings: `.git/` (directory) and `.git` (the FILE a linked git
    # worktree carries). Git's own path special-casing already refuses to
    # track a top-level `.git` of either kind -- verified empirically -- so
    # these are belt-and-braces pinning the guarantee against future
    # exclude edits, not a live bug fix.
    ".git/",
    ".git",
    "node_modules/",
    ".venv/",
    "venv/",
    "__pycache__/",
    ".mypy_cache/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".tox/",
    "dist/",
    "build/",
)


def _exclude_pattern(rel_path: str) -> str:
    """Turn a root-relative path into an anchored, literal exclude pattern.

    Git exclude patterns treat ``* ? [ ] \\`` as globs and a trailing
    space as trimmable — paths are data, so each is escaped and the
    pattern anchored with a leading ``/``.

    Args:
        rel_path: POSIX-style path relative to the root.

    Returns:
        One ``info/exclude`` line matching exactly that path.
    """
    escaped = (
        rel_path.replace("\\", "\\\\")
        .replace("*", "\\*")
        .replace("?", "\\?")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )
    if escaped.endswith(" "):
        escaped = escaped[:-1] + "\\ "
    return "/" + escaped


def fold_name(name: str) -> str:
    """``name`` as a case- and accent-insensitive filesystem compares it.

    macOS opens ``Config.json`` for ``config.json`` and an NFC name for its
    NFD spelling, so two spellings with one fold can be one file.
    """
    return unicodedata.normalize("NFC", name).casefold()


#: A skip record ends in an empty token (no recorded path is empty), so a
#: record cut short by a crash reads as missing, never as "nothing skipped".
_SKIP_RECORD_END = b"\0"

#: Git's warning for a folder it could not list (it skips the folder).
_UNREADABLE_WARNING = re.compile(rb"^warning: could not open directory '(.*)': ", re.M)


def _unreadable_folders(stderr: bytes) -> list[str]:
    """Root-relative folders a Git walk reported it could not open."""
    return [
        m.decode("utf-8", "surrogateescape").rstrip("/")
        for m in _UNREADABLE_WARNING.findall(stderr or b"")
    ]


def _write_durably(path: Path, data: bytes) -> None:
    """Replace ``path`` with ``data`` via a synced sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f"{path.name}.tmp")
    with open(staging, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    staging.replace(path)


#: A lockdir older than this is treated as abandoned by a crashed process and
#: taken over. Snapshot operations are seconds, not minutes.
_STALE_LOCK_SECONDS = 300.0

_LOCK_TIMEOUT_SECONDS = 60.0
_LOCK_RETRY_SECONDS = 0.05

_GIT_TIMEOUT_SECONDS = 120.0

#: Maximum user-visible tracking-error length stored by this module.
_TRACKING_ERROR_MAX_CHARS = 400


class ChangeTrackingError(Exception):
    """A shadow-repo operation failed. Callers treat this as degradation,
    never as a reason to block an agent run (spec §2 failure posture)."""


class RevertRefusedError(ChangeTrackingError):
    """The revert was refused before touching anything (active run)."""


class ChangeTrackingUnavailableError(ChangeTrackingError):
    """No usable ``git`` binary — the feature is absent, honestly."""


@dataclass(frozen=True)
class ChangedFile:
    """One file's change between two snapshots.

    Attributes:
        path: Path relative to the root (the NEW path for renames).
        status: ``"A"``/``"M"``/``"D"``/``"R"`` (added/modified/deleted/
            renamed) for the overwhelmingly common cases; rarer git letters
            (``"T"`` typechange, ``"C"`` copy) pass through VERBATIM rather
            than being coerced into a lie -- consumers group unknown letters
            into an "other" bucket.
        adds: Added-line count (0 for binary).
        dels: Deleted-line count (0 for binary).
        old_path: The pre-rename path, or ``None``.
        binary: True when git's numstat reports the change as binary.
    """

    path: str
    status: str
    adds: int = 0
    dels: int = 0
    old_path: str | None = None
    binary: bool = False


#: In-process per-repo locks, keyed by git-dir string. Module-level so every
#: `ShadowRepo` instance for one root shares the same lock.
_REPO_LOCKS: dict[str, threading.Lock] = {}
_REPO_LOCKS_GUARD = threading.Lock()


def _in_process_lock(key: str) -> threading.Lock:
    with _REPO_LOCKS_GUARD:
        return _REPO_LOCKS.setdefault(key, threading.Lock())


class _NativeReviewResources:
    """Pin the original runtime resources without invoking cold getters."""

    def __init__(self, runtime):
        self.runtime = runtime
        self._capacity = runtime._execution_capacity
        self._activity = runtime._worktree_activity

    @property
    def capacity(self):
        if self._capacity is None:
            self._capacity = self.runtime.execution_capacity
        elif self.runtime._execution_capacity is not self._capacity:
            raise ValueError("native change-review capacity changed")
        return self._capacity

    @property
    def activity(self):
        if self._activity is None:
            self._activity = self.runtime.worktree_activity
        elif self.runtime._worktree_activity is not self._activity:
            raise ValueError("native change-review activity changed")
        return self._activity


class NativeUndoIssuer:
    """Runtime-owned observations of issued work, without another work queue."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.capacity = runtime._execution_capacity
        self.activity = runtime._worktree_activity
        self.pending = set()
        self.closed = False

    def begin_close(self):
        with self.runtime._execution_capacity_lock:
            self.closed = True
            calls = tuple(self.pending)
        for call in calls:
            call.prevent_start()

    async def drain(self):
        self.begin_close()
        with self.runtime._execution_capacity_lock:
            pending = tuple(self.pending)
        if not pending:
            return False
        from tldw_chatbook.Agents.execution_capacity import (
            wait_retired_unless_retained,
        )

        task = asyncio.create_task(
            asyncio.to_thread(wait_retired_unless_retained, pending)
        )
        cancelled = False
        while True:
            try:
                await asyncio.shield(task)
                return cancelled
            except asyncio.CancelledError:
                cancelled = True


class _NativeSnapshotIssuer(_NativeReviewResources):
    """One runtime's issuer; execution stays in the existing coordinator."""

    def __init__(self, runtime):
        super().__init__(runtime)
        self.coordinator = None

    def capture(
        self,
        bridge,
        *,
        session_id,
        conversation_id,
        origin,
        roots,
        owner=None,
        claim=None,
        workflow_wave=None,
    ):
        from tldw_chatbook.Agents.activation import _guard
        from tldw_chatbook.Agents.execution_capacity import WorkOrigin
        from tldw_chatbook.Utils.filesystem_identity import capture_directory_chain

        from .change_review_ownership import _SnapshotSource

        if (
            self.runtime._agent_bridge is not bridge
            or self.runtime._change_review_coordinator is not self.coordinator
            or bridge._change_finalization_coordinator is not self.coordinator
            or self.runtime._disposed
            or not isinstance(origin, WorkOrigin)
            or (owner is None) != (claim is None)
        ):
            raise ValueError("native change-review source unavailable")
        # Observe resources created since issuer construction without loading them.
        if self._capacity is None:
            self._capacity = self.runtime._execution_capacity
        if self._activity is None:
            self._activity = self.runtime._worktree_activity
        session = next(
            (s for s in bridge._store.sessions() if s.id == session_id), None
        )
        if session is None:
            raise ValueError("native change-review session unavailable")
        chains = tuple(capture_directory_chain(Path(root)) for root in roots)
        if tuple(str(c.canonical_root) for c in chains) != tuple(map(str, roots)):
            raise ValueError("native change-review root changed")
        persistence = getattr(bridge._store, "persistence", None)
        registry = getattr(persistence, "workspace_registry", None)
        databases = tuple(
            db
            for db in (
                bridge._db,
                getattr(persistence, "db", None),
                getattr(registry, "db", None),
            )
            if db is not None
        )
        from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

        tree = current_ordinary_tree()
        if tree is not None:
            owner, claim = tree.borrow(self.runtime), tree.claim
        source = _SnapshotSource(
            self,
            bridge,
            self.runtime._chat_controller,
            bridge._store,
            session,
            conversation_id,
            origin,
            chains,
            _guard.captured_sources(bridge),
            databases,
            owner,
            claim,
            tree,
            workflow_wave=workflow_wave,
        )
        if tree is not None:
            source.prepare_ordinary()
            tree.snapshot_sources.append(source)
        return source


class _NativeInitializationIssuer(_NativeReviewResources):
    """Original consent feature source; never impersonates a Chat or bridge."""

    def __init__(self, runtime, service, registry):
        super().__init__(runtime)
        self.app, self.service, self.registry = runtime._app, service, registry
        self.database = registry.db
        self.database_path = Path(registry.db.db_path)
        self.initializer = service._initialize_root
        self.capability_reader = service._capability_reader

    def identity_current(self) -> bool:
        """Compare only original object references, safe under the consent lock."""
        return (
            self.runtime._app is self.app
            and self.app.console_runtime is self.runtime
            and self.runtime._change_review_consent_service is self.service
            and self.app.change_review_consent_service is self.service
            and self.app.workspace_registry_service is self.registry
            and self.registry.db is self.database
            and self.registry._change_review_binding_owner is self.service
            and self.service._registry is self.registry
            and self.service._native is self
            and self.service._initialize_root is self.initializer
            and self.service._capability_reader is self.capability_reader
        )

    def check(self):
        if (
            not self.identity_current()
            or Path(self.database.db_path) != self.database_path
        ):
            raise ValueError("native initialization source changed")

    def capture(self, work):
        from tldw_chatbook.Backup_Recovery import bootstrap, profile_paths
        from tldw_chatbook.Backup_Recovery.activation import execution_scope
        from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
        from tldw_chatbook.config import load_settings
        from tldw_chatbook.Utils.filesystem_identity import capture_directory_chain

        from .change_review_ownership import _InitializationSource

        self.check()
        if self.runtime._disposed:
            raise ValueError("native initialization is closed")
        if self._capacity is None:
            self._capacity = self.runtime._execution_capacity
        if self._activity is None:
            self._activity = self.runtime._worktree_activity
        selector = bootstrap.effective_config_path()
        with execution_scope(("config",), selector) as allowed:
            if not allowed:
                raise ValueError("native initialization source unavailable")
            data = profile_paths.user_data_dir(load_settings())
        # Explicit metadata selection avoids get_user_data_dir's mkdir/hardening.
        shadow = ShadowRepoService(data_dir=data / "change_review")
        chain = capture_directory_chain(Path(work.root))
        if str(chain.canonical_root) != work.root:
            raise ValueError("native initialization root changed")
        return _InitializationSource(
            self,
            work,
            selector,
            data,
            shadow,
            chain,
            self.initializer,
            shadow._git,
            current_ordinary_tree(),
        )


class ShadowRepoService:
    """Factory/owner of per-root shadow repos.

    Constructing the service and probing :attr:`available` never raise —
    using an unavailable service raises :class:`ChangeTrackingUnavailableError`
    (a silent no-op snapshot would be this programme's canonical false-pass
    bug, so unavailability is loud at the call site and soft at the probe).
    """

    def __init__(
        self,
        data_dir: Path | None = None,
        git_executable: str | None = None,
    ) -> None:
        """Create the service.

        Args:
            data_dir: Base directory for shadow repos; defaults to the app
                data dir's ``change_review/`` subtree.
            git_executable: Override for tests; defaults to ``git`` on PATH.
        """
        if data_dir is None:
            from tldw_chatbook.Utils.paths import get_user_data_dir

            data_dir = get_user_data_dir() / "change_review"
        self._data_dir = Path(data_dir)
        if git_executable is None:
            from tldw_chatbook.Utils.path_programs import find_path_program

            # Git runs at the workspace root, which an agent can write to, so
            # neither a relative PATH entry nor the current directory, which
            # shutil.which searches first on Windows (TASK-43260), may answer.
            git_executable = find_path_program("git")
        self._git = git_executable

    @property
    def available(self) -> bool:
        """Whether a git binary is usable. Never raises."""
        if not self._git:
            return False
        return Path(self._git).exists() or shutil.which(self._git) is not None

    def repo_for_root(self, root: Path | str) -> "ShadowRepo":
        """Return the shadow repo for ``root``'s canonical path.

        Args:
            root: A workspace folder root; symlinks are resolved so every
                spelling of one directory shares one shadow repo.

        Raises:
            ChangeTrackingUnavailableError: No usable git binary.
        """
        if not self.available:
            raise ChangeTrackingUnavailableError(
                "change tracking needs git — install git to enable"
            )
        canonical = Path(root).expanduser().resolve()
        from tldw_chatbook.Workspaces.change_review_ownership import (
            native_snapshot_source,
        )

        source = native_snapshot_source()
        if source is not None:
            source.validate_root(canonical)
        from .change_revert_ownership import native_undo_call

        undo = native_undo_call()
        if undo is not None:
            undo.validate_root(canonical)
        if not canonical.is_dir():
            # Roots come from the workspace registry, not from agent input,
            # so this is a sanity guard rather than a security boundary --
            # but a vanished/mistyped root must fail HERE with a clear
            # message, not five calls later inside a git subprocess.
            raise ChangeTrackingError(
                f"change tracking root is not a directory: {canonical}"
            )
        key = hashlib.sha256(str(canonical).encode("utf-8")).hexdigest()[:16]
        repo_home = self._data_dir / key
        assert self._git is not None  # narrowed by `available`
        return ShadowRepo(
            root=canonical,
            git_dir=repo_home / "git",
            hooks_dir=repo_home / "hooks_empty",
            lock_dir=repo_home / "lock.d",
            git_executable=self._git,
        )


class ShadowRepo:
    """One root's shadow repo. All operations run under the per-repo lock."""

    def __init__(
        self,
        root: Path,
        git_dir: Path,
        hooks_dir: Path,
        lock_dir: Path,
        git_executable: str,
    ) -> None:
        self.root = root
        self.git_dir = git_dir
        self.hooks_dir = hooks_dir
        self.lock_dir = lock_dir
        self._git = git_executable
        #: Root-relative paths excluded as oversized by the LAST snapshot
        #: on this instance (TASK-1975 disclosure).
        self.last_oversize_excluded: tuple[str, ...] = ()
        #: Nested repos seen by the LAST snapshot's scan (TASK-1976).
        self.last_nested_repos: tuple[str, ...] = ()
        #: Folders the LAST snapshot's scan could not open (TASK-47905).
        self.last_unreadable: tuple[str, ...] = ()

    # -- plumbing ----------------------------------------------------------

    def _env(self) -> dict[str, str]:
        """Environment for git calls: ``GIT_*`` scrubbed, prompts disabled."""
        from .native_git import scrubbed_git_environment

        return scrubbed_git_environment()

    def _run(
        self,
        *args: str,
        check: bool = True,
        binary: bool = False,
        input_data: str | bytes | None = None,
    ) -> subprocess.CompletedProcess:
        from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

        with acquire_storage(self.git_dir):
            if input_data is not None and binary != isinstance(input_data, bytes):
                expected = "bytes" if binary else "str"
                raise TypeError(f"binary={binary} requires {expected} input_data")
            cmd = [
                self._git,
                "--git-dir",
                str(self.git_dir),
                "--work-tree",
                str(self.root),
                *args,
            ]
            from tldw_chatbook.Workspaces.change_review_ownership import (
                native_snapshot_source,
            )

            source = native_snapshot_source()
            from .change_revert_ownership import native_undo_call

            undo = native_undo_call()
            if undo is not None:
                undo.validate_root(self.root)
            env = self._env()
            if source is not None:
                source.validate_root(self.root)
                cmd = self._native_command(args, env, input_data)
            try:
                proc = self._run_process(cmd, env, input_data=input_data, binary=binary)
            except subprocess.TimeoutExpired as exc:
                raise ChangeTrackingError(
                    f"git {args[0]} timed out after {_GIT_TIMEOUT_SECONDS:.0f}s"
                ) from exc
            except OSError as exc:
                if source is not None:
                    raise ChangeTrackingUnavailableError(
                        "native change-review Git unavailable"
                    ) from exc
                raise ChangeTrackingUnavailableError(str(exc)) from exc
            if check and proc.returncode != 0:
                if source is not None:
                    raise ChangeTrackingError(
                        "native change-review Git operation failed"
                    )
                stderr = (
                    proc.stderr
                    if isinstance(proc.stderr, str)
                    else (proc.stderr.decode("utf-8", "replace") if proc.stderr else "")
                )
                raise ChangeTrackingError(
                    f"git {args[0]} failed ({proc.returncode}): "
                    f"{stderr.strip()[:_TRACKING_ERROR_MAX_CHARS]}"
                )
            return proc

    def _run_process(self, cmd, env, *, input_data=None, binary=False):
        from tldw_chatbook.Agents.execution_capacity import current_execution_owner
        from tldw_chatbook.Workspaces.change_review_ownership import (
            native_snapshot_source,
            native_snapshot_ticket,
        )

        source = native_snapshot_source()
        from .change_revert_ownership import native_undo_call

        undo = native_undo_call()
        if source is None and undo is None:
            return subprocess.run(
                cmd,
                cwd=str(self.root),
                capture_output=True,
                env=env,
                input=input_data,
                timeout=_GIT_TIMEOUT_SECONDS,
                text=not binary,
                check=False,
            )
        ticket = undo if undo is not None else native_snapshot_ticket()
        if (
            ticket is None
            or undo is None
            and ticket.source is not source
            or current_execution_owner() is not ticket.owner
        ):
            raise ChangeTrackingUnavailableError(
                "native change-review Git custody unavailable"
            )
        encoding = "utf-8" if sys.flags.utf8_mode else locale.getencoding()
        payload = (
            input_data.encode(encoding) if isinstance(input_data, str) else input_data
        )
        # Only process transport enters this loop; guarded storage stays synchronous.
        from .native_git import run_native_git

        with asyncio.Runner() as runner:
            returncode, stdout, stderr = runner.run(
                run_native_git(
                    ticket,
                    cmd,
                    env,
                    payload,
                    # The work tree, not the app's cwd: from a subdirectory, Git
                    # would scope `add -- .`, stdin paths and the filter check
                    # to that subdirectory (TASK-42101 review).
                    cwd=str(self.root),
                    timeout_seconds=_GIT_TIMEOUT_SECONDS,
                )
            )
        if not binary:
            stdout, stderr = (
                data.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")
                for data in (stdout, stderr)
            )
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

    def _native_command(self, args, env, input_data=None):
        """Apply the shared native policy to this actual shadow repository."""
        from .native_git import qualified_git_command

        return qualified_git_command(
            self._git,
            ["--git-dir", str(self.git_dir), "--work-tree", str(self.root)],
            args,
            env,
            self._run_process,
            ChangeTrackingUnavailableError,
            payload=input_data,
        )

    def _locked(self):
        """Context manager: in-process lock + portable cross-process lockdir."""
        repo = self

        class _Lock:
            def __enter__(self) -> None:
                self._thread_lock = _in_process_lock(str(repo.git_dir))
                if not self._thread_lock.acquire(timeout=_LOCK_TIMEOUT_SECONDS):
                    raise ChangeTrackingError(
                        "change-tracking lock timed out (in-process)"
                    )
                deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
                repo.lock_dir.parent.mkdir(parents=True, exist_ok=True)
                while True:
                    try:
                        repo.lock_dir.mkdir()
                        return
                    except FileExistsError:
                        try:
                            age = time.time() - repo.lock_dir.stat().st_mtime
                        except OSError:
                            continue  # holder released between mkdir and stat
                        if age > _STALE_LOCK_SECONDS:
                            # A crashed process must not starve snapshots
                            # forever. Takeover is logged, not silent.
                            logger.warning(
                                "change_tracking: taking over stale lock "
                                f"({age:.0f}s old) at {repo.lock_dir}"
                            )
                            try:
                                repo.lock_dir.rmdir()
                            except OSError:
                                pass
                            continue
                        if time.monotonic() > deadline:
                            self._thread_lock.release()
                            raise ChangeTrackingError(
                                "change-tracking lock timed out (cross-process)"
                            )
                        time.sleep(_LOCK_RETRY_SECONDS)

            def __exit__(self, *exc_info) -> None:
                try:
                    repo.lock_dir.rmdir()
                except OSError:
                    pass
                self._thread_lock.release()

        return _Lock()

    # -- lifecycle ---------------------------------------------------------

    def ensure_initialized(self) -> None:
        """Create + pin the shadow repo. Idempotent, self-healing (config and
        excludes rewritten every call — they are cheap, and drift heals)."""
        from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

        with acquire_storage(self.git_dir):
            if not (self.git_dir / "HEAD").exists():
                self.git_dir.parent.mkdir(parents=True, exist_ok=True)
                self._run("init", "--quiet")
            self.hooks_dir.mkdir(parents=True, exist_ok=True)
            pins = (
                ("user.name", "tldw-chatbook change review"),
                ("user.email", "change-review@tldw-chatbook.invalid"),
                ("commit.gpgsign", "false"),
                ("core.hooksPath", str(self.hooks_dir)),
                ("gc.auto", "0"),
                ("core.untrackedCache", "true"),
                ("core.worktree", str(self.root)),
            )
            for key, value in pins:
                self._run("config", key, value)
            exclude = self.git_dir / "info" / "exclude"
            exclude.parent.mkdir(parents=True, exist_ok=True)
            exclude.write_text(
                "# managed by tldw-chatbook change review (TASK-1970)\n"
                + "\n".join(FORCED_EXCLUDES)
                + "\n"
            )

    # -- snapshots ---------------------------------------------------------

    def tip(self) -> str | None:
        """Return the current snapshot tip.

        Returns:
            The tip commit sha, or ``None`` before the first snapshot.
        """
        proc = self._run("rev-parse", "--verify", "HEAD", check=False)
        if proc.returncode != 0:
            return None
        return str(proc.stdout).strip()

    def has_snapshot(self, sha: str) -> bool:
        """Whether a snapshot commit still exists in this shadow repo.

        Retention (TASK-1975) can reset a repo whose rows were pruned; a
        surviving history row must then render "pruned by retention"
        rather than erroring, and this probe is how callers tell.

        Args:
            sha: A snapshot commit sha.

        Returns:
            True when the commit object is present.
        """
        if not sha:
            return False
        proc = self._run("cat-file", "-e", f"{sha}^{{commit}}", check=False)
        return proc.returncode == 0

    def _exact_force_paths(self, paths: Sequence[str]) -> list[str]:
        """Return safe existing file paths relative to the root.

        Each path takes the spelling the file already has (TASK-47905): on
        a case- or accent-insensitive filesystem the request's spelling
        would stage a second index entry, which diffs as Added and which
        Undo would then delete -- through the user's own file.
        """
        exact_paths: list[str] = []
        indexed: dict[str, str] | None = None
        for raw in paths:
            if not raw or raw == ".":
                continue
            try:
                resolved = validate_path(
                    raw,
                    self.root,
                    redact_paths=True,
                    allow_hidden=True,
                )
                relative = resolved.relative_to(self.root)
            except ValueError:
                continue
            if relative == Path(".") or not resolved.exists():
                continue
            if resolved.is_dir():
                continue
            if self._nested_owner(resolved) is not None:
                continue
            try:
                spelled = self._disk_spelling(relative)
            except OSError:
                spelled = relative.as_posix()
            if indexed is None:
                tokens = self._z_tokens("ls-files", "-z", "--cached")
                indexed = {fold_name(token): token for token in tokens}
            stored = indexed.get(fold_name(spelled), spelled)
            try:
                if stored != spelled and os.path.samefile(
                    self.root / stored, self.root / spelled
                ):
                    spelled = stored
            except OSError:
                pass
            exact_paths.append(spelled)
        return exact_paths

    def _disk_spelling(self, relative: Path) -> str:
        """``relative`` with each component spelled as its folder lists it."""
        folder = self.root
        parts: list[str] = []
        for part in relative.parts:
            names = os.listdir(folder)
            if part not in names:
                part = next((n for n in names if fold_name(n) == fold_name(part)), part)
            parts.append(part)
            folder = folder / part
        return "/".join(parts)

    def _nested_owner(self, path: Path) -> str | None:
        """Return the nearest in-root ancestor carrying a Git marker."""
        ancestor = path.parent
        while ancestor != self.root:
            try:
                relative = ancestor.relative_to(self.root)
            except ValueError:
                return None
            marker = ancestor / ".git"
            if marker.is_file() or marker.is_dir():
                return relative.as_posix()
            ancestor = ancestor.parent
        return None

    def _update_index_exact_paths(self, option: str, paths: Sequence[str]) -> None:
        """Update exact index paths through Git's NUL-delimited stdin."""
        if not paths:
            return
        input_data = b"".join(os.fsencode(path) + b"\0" for path in paths)
        self._run(
            "update-index",
            option,
            "-z",
            "--stdin",
            binary=True,
            input_data=input_data,
        )

    def _validate_new_index_paths(
        self,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Remove nested-owned entries and unsafe or oversized new entries."""
        from tldw_chatbook.Workspaces.change_bounds import (
            DEFAULT_MAX_FILE_BYTES,
            change_review_setting,
        )

        cap = change_review_setting("max_file_bytes", DEFAULT_MAX_FILE_BYTES)
        tip = self.tip()
        tip_paths = set(
            self._z_tokens("ls-tree", "-r", "-z", "--name-only", tip) if tip else ()
        )
        stage_entries: list[tuple[str, str, str]] = []
        for entry in self._z_tokens("ls-files", "--stage", "-z"):
            metadata, separator, rel = entry.partition("\t")
            fields = metadata.split()
            if not separator or len(fields) != 3:
                raise ChangeTrackingError("git ls-files returned malformed output")
            mode, object_id, stage = fields
            if stage == "0":
                stage_entries.append((rel, object_id, mode))
        if not stage_entries:
            return (), ()

        new_entries = tuple(
            entry for entry in stage_entries if entry[0] not in tip_paths
        )
        nested_owners = {
            rel: owner
            for rel, _object_id, mode in stage_entries
            if (
                owner := (
                    rel if mode == "160000" else self._nested_owner(self.root / rel)
                )
            )
            is not None
        }
        regular_entries = tuple(
            entry for entry in new_entries if entry[2] in {"100644", "100755"}
        )
        safe = {
            rel
            for rel, _object_id, _mode in regular_entries
            if self._exact_force_paths((rel,)) == [rel]
        }
        for rel, _object_id, mode in new_entries:
            path = Path(rel)
            # Git stores a symlink's link text; do not resolve or read its target.
            if (
                mode == "120000"
                and rel
                and rel != "."
                and not path.is_absolute()
                and ".." not in path.parts
                and self._nested_owner(self.root / path) is None
            ):
                safe.add(rel)
        new_paths = {rel for rel, _object_id, _mode in new_entries}
        unsafe_entries = tuple(
            entry
            for entry in stage_entries
            if entry[0] in nested_owners
            or (entry[0] in new_paths and entry[0] not in safe)
        )
        unsafe = tuple(rel for rel, _object_id, _mode in unsafe_entries)
        if unsafe:
            self._update_index_exact_paths("--force-remove", unsafe)
        nested = tuple(
            dict.fromkeys(
                owner
                for rel, _object_id, _mode in unsafe_entries
                if (owner := nested_owners.get(rel)) is not None
            )
        )
        self.last_nested_repos = tuple(
            dict.fromkeys((*self.last_nested_repos, *nested))
        )

        object_ids = tuple(
            dict.fromkeys(
                object_id for rel, object_id, _mode in regular_entries if rel in safe
            )
        )
        sizes: dict[str, int] = {}
        if object_ids:
            proc = self._run(
                "cat-file",
                "--batch-check=%(objectname) %(objecttype) %(objectsize)",
                input_data="".join(f"{object_id}\n" for object_id in object_ids),
            )
            lines = str(proc.stdout).splitlines()
            if len(lines) != len(object_ids):
                raise ChangeTrackingError("git cat-file returned malformed output")
            for line in lines:
                fields = line.split()
                if len(fields) != 3 or fields[1] != "blob":
                    raise ChangeTrackingError("git cat-file returned malformed output")
                object_id, _object_type, size_text = fields
                sizes[object_id] = int(size_text)

        oversized = tuple(
            rel
            for rel, object_id, _mode in regular_entries
            if rel in safe and sizes.get(object_id, 0) > cap
        )
        if oversized:
            self._update_index_exact_paths("--force-remove", oversized)
        included = safe.difference(oversized)
        self.last_oversize_excluded = tuple(
            rel
            for rel in dict.fromkeys((*self.last_oversize_excluded, *oversized))
            if rel not in included
        )
        return unsafe, oversized

    def snapshot(self, message: str, *, force_paths: Sequence[str] = ()) -> str:
        """Stage everything and commit if anything changed; return the tip.

        A clean tree returns the existing tip without a new commit. The very
        first snapshot commits even an empty tree (``--allow-empty``) so a
        baseline tip always exists.

        TASK-1975: git cannot exclude by size, so every snapshot re-scans
        the root and appends files over ``max_file_bytes`` to
        ``info/exclude`` (``ensure_initialized`` rewrites the static block
        first, so entries never accumulate stale). The excluded set lands on
        :attr:`last_oversize_excluded` for disclosure. Limit: excludes only
        stop UNTRACKED files — a file committed while small that later grew
        stays tracked, which shows in diffs rather than lying by omission.

        Args:
            message: Commit message recorded on the snapshot (turn labels).
            force_paths: Existing root-relative paths to stage despite ignore
                rules before the ordinary snapshot add.

        Returns:
            The tip sha after the snapshot.

        Raises:
            ChangeTrackingError: A git step failed or produced no tip.
        """
        from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

        with acquire_storage(self.git_dir):
            import sys as _sys

            from tldw_chatbook.Workspaces.change_bounds import scan_root

            with self._locked():
                self.ensure_initialized()
                exact_paths = self._exact_force_paths(force_paths)
                if exact_paths:
                    self._update_index_exact_paths("--add", exact_paths)
                scan = scan_root(
                    self.root,
                    max_files=_sys.maxsize,
                    max_total_bytes=_sys.maxsize,
                )
                self.last_oversize_excluded = scan.oversized
                self.last_nested_repos = scan.nested_repos
                self.last_unreadable = scan.unreadable
                # info/exclude is line-oriented and has NO newline escaping --
                # a filename carrying \n would INJECT extra patterns (Qodo
                # #1251 finding 5). Such paths are unexcludable; they are
                # unstaged after add instead (argv is newline-safe).
                excludable = [
                    rel for rel in scan.oversized if "\n" not in rel and "\r" not in rel
                ]
                unexcludable = [rel for rel in scan.oversized if rel not in excludable]
                # TASK-1976: nested repos are excluded from tracking entirely.
                # This is not merely hygiene -- `git add -A` HARD-FAILS (128,
                # "does not have a commit checked out") on a commitless child
                # repo, which would kill tracking for the whole root; and a
                # committed child would land as a gitlink whose inner changes
                # are invisible anyway. Excluded + disclosed is the honest,
                # uniform behavior (test: nested-edit-invisible).
                nested_excludable = [
                    rel
                    for rel in scan.nested_repos
                    if "\n" not in rel and "\r" not in rel
                ]
                # Qodo #1254 finding 5: a newline-named nested repo cannot go
                # into info/exclude, and a commitless child makes `add -A`
                # FATAL -- exclude it at add time via pathspec magic instead
                # (argv is newline-safe; `literal` disables glob semantics).
                nested_unexcludable = [
                    rel for rel in scan.nested_repos if rel not in nested_excludable
                ]
                if excludable or nested_excludable:
                    exclude = self.git_dir / "info" / "exclude"
                    with exclude.open("a", encoding="utf-8") as fh:
                        fh.write(
                            "# oversize + nested (TASK-1975/1976), "
                            "rewritten per snapshot\n"
                        )
                        for rel in excludable:
                            fh.write(_exclude_pattern(rel) + "\n")
                        for rel in nested_excludable:
                            fh.write(_exclude_pattern(rel) + "/\n")
                add_args = ["add", "-A", "--", "."]
                add_args.extend(
                    f":(literal,exclude){rel}" for rel in nested_unexcludable
                )
                self._run(*add_args)
                for rel in unexcludable:
                    self._run(
                        "rm",
                        "--cached",
                        "--ignore-unmatch",
                        "--quiet",
                        "--",
                        rel,
                        check=False,
                    )
                if force_paths:
                    final_paths = self._exact_force_paths(force_paths)
                    if final_paths:
                        self._update_index_exact_paths("--add", final_paths)
                self._validate_new_index_paths()
                had_tip = self.tip() is not None
                if had_tip:
                    staged = self._run("diff", "--cached", "--quiet", check=False)
                    if staged.returncode == 0:
                        return self._record_skips(self.tip())  # type: ignore[arg-type]
                    if staged.returncode not in (0, 1):
                        raise ChangeTrackingError(
                            "git diff --cached failed while checking cleanliness"
                        )
                commit_args = ["commit", "--quiet", "--no-verify", "-m", message]
                if not had_tip:
                    commit_args.append("--allow-empty")
                self._run(*commit_args)
                new_tip = self.tip()
                if not new_tip:
                    raise ChangeTrackingError("snapshot commit produced no tip")
                return self._record_skips(new_tip)

    def _skips_path(self, sha: str) -> Path | None:
        """Where ``sha``'s skip-record pointer lives; ``None`` for a non-sha."""
        if not sha or not set(sha) <= set("0123456789abcdef"):
            return None
        return self.git_dir / "tldw-baseline-skips" / sha

    def _record_skips(self, sha: str) -> str:
        """Union the paths this snapshot left out into ``sha``'s record.

        TASK-47905: an existing file a snapshot leaves out -- ignored by the
        rules in force then (the root's ``.gitignore`` files, the global
        excludes, :data:`FORCED_EXCLUDES`), over the size cap, inside a
        nested repo, or in a folder nobody could open -- reads as Added once
        a turn makes it trackable, and Undo would delete it. Undo judges
        un-creates by this record, so a later change cannot change the
        answer. Folders are recorded as ``dir/``. One sha can be the
        baseline of several windows, so the record is the union over every
        snapshot that produced it: that only ever makes Undo refuse more.

        Records are stored once per content (``by-hash/<sha256>``, synced,
        with an end marker); ``<sha>`` holds the hash. Reuse refreshes the
        pointer's mtime for retention.

        Args:
            sha: The snapshot tip this call produced.

        Returns:
            ``sha``, unchanged.
        """
        pointer = self._skips_path(sha)
        if pointer is None:
            return sha
        proc = self._run(
            "ls-files",
            "-z",
            "--others",
            "--ignored",
            "--exclude-standard",
            "--directory",
            binary=True,
        )
        listed = [
            t.decode("utf-8", "surrogateescape")
            for t in (proc.stdout or b"").split(b"\0")
            if t
        ]
        # A folder holding only ignored files is listed too, beside its
        # files; only a folder its rules ignore whole stands for its content.
        folders = [rel for rel in listed if rel.endswith("/")]
        if folders:
            check = self._run(
                "check-ignore",
                "-z",
                "--stdin",
                binary=True,
                check=False,
                # `./` keeps a leading ':' from being read as pathspec magic.
                input_data=b"".join(os.fsencode(f"./{rel}") + b"\0" for rel in folders),
            )
            if check.returncode in (0, 1):
                ignored = {
                    os.fsdecode(token)[2:]
                    for token in check.stdout.split(b"\0")
                    if token
                }
                listed = [r for r in listed if not r.endswith("/") or r in ignored]
        # Git and the scan each skip a folder they cannot open, with only a
        # warning; its files were in no snapshot.
        folders_out = (
            *self.last_nested_repos,
            *self.last_unreadable,
            *_unreadable_folders(proc.stderr),
        )
        skipped = {
            *listed,
            *self.last_oversize_excluded,
            *(f"{rel}/" for rel in folders_out),
        }
        known = self.skipped_at(sha)
        if known is not None and skipped <= known:
            os.utime(pointer)
            return sha
        body = (
            b"".join(
                os.fsencode(rel) + b"\0" for rel in sorted(skipped | (known or set()))
            )
            + _SKIP_RECORD_END
        )
        digest = hashlib.sha256(body).hexdigest()
        record = pointer.parent / "by-hash" / digest
        try:
            intact = record.read_bytes() == body
        except OSError:
            intact = False
        if not intact:
            _write_durably(record, body)
        _write_durably(pointer, digest.encode("ascii"))
        return sha

    def skipped_at(self, sha: str) -> frozenset[str] | None:
        """Existing paths the snapshots that produced ``sha`` left out.

        Args:
            sha: A snapshot sha.

        Returns:
            Root-relative paths (folders end in ``/``), or ``None`` when no
            complete record exists (taken before TASK-47905, lost, damaged
            or cut short) -- callers must then assume anything was.
        """
        pointer = self._skips_path(sha)
        if pointer is None:
            return None
        try:
            digest = pointer.read_text("ascii")
            if not re.fullmatch("[0-9a-f]{64}", digest):
                return None
            raw = (pointer.parent / "by-hash" / digest).read_bytes()
        except (OSError, ValueError):
            return None
        body = raw[: -len(_SKIP_RECORD_END)]
        if (
            hashlib.sha256(raw).hexdigest() != digest
            or not raw.endswith(_SKIP_RECORD_END)
            or body
            and not body.endswith(b"\0")
        ):
            return None
        return frozenset(os.fsdecode(token) for token in body.split(b"\0") if token)

    def prune_skip_records(self, older_than: float, keep: Collection[str] = ()) -> None:
        """Drop pointers no row names and unused since ``older_than``, then
        orphaned records.

        Args:
            older_than: POSIX timestamp. A pointer written or reused since
                stays even if no row names it yet (a turn in progress).
            keep: Shas surviving rows name; their pointers always stay. A
                record goes once no remaining pointer names it.
        """
        folder = self.git_dir / "tldw-baseline-skips"
        if not folder.is_dir():
            return
        live: set[str] = set()
        for pointer in folder.iterdir():
            try:
                if not pointer.is_file():
                    continue
                if pointer.name not in keep and pointer.stat().st_mtime < older_than:
                    pointer.unlink()
                else:
                    live.add(pointer.read_text("ascii"))
            except ValueError:
                continue  # not ASCII, so not a digest: names no record
            except OSError:
                return  # an unread pointer may name any record; next pass
        records = folder / "by-hash"
        for record in records.iterdir() if records.is_dir() else ():
            if record.name not in live:
                try:
                    record.unlink()
                except OSError:
                    continue

    def tree_paths(self, commit: str) -> list[str]:
        """Every file and folder path in ``commit``'s tree.

        Args:
            commit: Snapshot sha.

        Returns:
            Root-relative paths.

        Raises:
            ChangeTrackingError: git could not list the tree.
        """
        return self._z_tokens("ls-tree", "-r", "-t", "-z", "--name-only", commit)

    # -- reading changes ---------------------------------------------------

    def changed_files(self, base: str, end: str) -> list[ChangedFile]:
        """The files changed between two snapshots, rename-aware.

        Merges ``--name-status -z`` (status/rename pairs) with
        ``--numstat -z`` (line counts, binary detection). Both streams are
        NUL-delimited; paths are data.

        Args:
            base: Older snapshot sha (exclusive).
            end: Newer snapshot sha (inclusive).

        Returns:
            One :class:`ChangedFile` per changed path, in git's diff order.
        """
        status_by_path: dict[str, tuple[str, str | None]] = {}
        ordered: list[str] = []
        tokens = self._z_tokens("diff", "-M", "--name-status", "-z", base, end)
        i = 0
        while i < len(tokens):
            raw_status = tokens[i]
            code = raw_status[:1]
            if code == "R":
                old, new = tokens[i + 1], tokens[i + 2]
                status_by_path[new] = ("R", old)
                ordered.append(new)
                i += 3
            else:
                path = tokens[i + 1]
                status_by_path[path] = (code, None)
                ordered.append(path)
                i += 2

        counts: dict[str, tuple[int, int, bool]] = {}
        tokens = self._z_tokens("diff", "-M", "--numstat", "-z", base, end)
        i = 0
        while i < len(tokens):
            head = tokens[i]
            adds_s, dels_s, rest = head.split("\t", 2)
            if rest == "":
                # Rename record: counts \t\0 old \0 new \0
                path = tokens[i + 2]
                i += 3
            else:
                path = rest
                i += 1
            binary = adds_s == "-"
            counts[path] = (
                0 if binary else int(adds_s),
                0 if binary else int(dels_s),
                binary,
            )

        out: list[ChangedFile] = []
        for path in ordered:
            code, old = status_by_path[path]
            adds, dels, binary = counts.get(path, (0, 0, False))
            out.append(
                ChangedFile(
                    path=path,
                    status=code,
                    adds=adds,
                    dels=dels,
                    old_path=old,
                    binary=binary,
                )
            )
        return out

    def _z_tokens(self, *args: str) -> list[str]:
        proc = self._run(*args, binary=True)
        raw: bytes = proc.stdout or b""
        return [t.decode("utf-8", "surrogateescape") for t in raw.split(b"\0") if t]

    def diff_text(self, base: str, end: str, path: str) -> str:
        """Return the unified diff for one file between two snapshots.

        Args:
            base: Older snapshot sha.
            end: Newer snapshot sha.
            path: Root-relative path to diff.

        Returns:
            Unified diff text (rename-aware), empty for no change.
        """
        proc = self._run("diff", "-M", base, end, "--", path)
        return str(proc.stdout)

    def file_bytes(self, commit: str, path: str) -> bytes | None:
        """Return a file's content at a snapshot.

        Args:
            commit: Snapshot sha to read from.
            path: Root-relative path.

        Returns:
            Raw bytes, or ``None`` when the path does not exist there.
        """
        proc = self._run("show", f"{commit}:{path}", check=False, binary=True)
        if proc.returncode != 0:
            return None
        return bytes(proc.stdout or b"")

    def force_add(self, paths: Sequence[str]) -> None:
        """Stage ``paths`` even when ignore rules would exclude them.

        TASK-1971's ``.gitignore`` carve-out: a WRITE tool's edit to an
        ignored file (``.env``) must surface in the turn's diff. Missing
        paths are skipped (the tool may have deleted its own file) rather
        than failing the snapshot.

        Args:
            paths: Root-relative paths to stage exactly despite ignore rules.
        """
        from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

        with acquire_storage(self.git_dir):
            if not paths:
                return
            with self._locked():
                self.ensure_initialized()
                exact_paths = self._exact_force_paths(paths)
                if exact_paths:
                    self._update_index_exact_paths("--add", exact_paths)
                    unsafe, oversized = self._validate_new_index_paths()
                    attempt_unsafe = tuple(rel for rel in unsafe if rel in exact_paths)
                    if attempt_unsafe:
                        paths_text = ", ".join(attempt_unsafe)
                        raise ChangeTrackingError(
                            (
                                "forced path is no longer safe at staging boundary: "
                                f"{paths_text}"
                            )[:_TRACKING_ERROR_MAX_CHARS]
                        )
                    attempt_oversized = tuple(
                        rel for rel in oversized if rel in exact_paths
                    )
                    if attempt_oversized:
                        paths_text = ", ".join(attempt_oversized)
                        raise ChangeTrackingError(
                            (
                                "forced path exceeds change-tracking size cap: "
                                f"{paths_text}"
                            )[:_TRACKING_ERROR_MAX_CHARS]
                        )

        # -- low-level restore (full revert semantics live in TASK-1974) -------

    def restore_paths(self, commit: str, paths: Sequence[str]) -> None:
        """Restore ``paths`` in the work tree to their state at ``commit``.

        Low-level primitive: every path must EXIST at ``commit`` (un-create —
        deleting a path absent from the snapshot — is TASK-1974's guarded
        delete, deliberately not hidden inside this call).

        Args:
            commit: Snapshot sha to restore from.
            paths: Root-relative paths, all present at ``commit``.

        Raises:
            ChangeTrackingError: The checkout failed (including any path
                absent from ``commit``).
        """
        from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

        with acquire_storage(self.git_dir):
            if not paths:
                return
            with self._locked():
                self._run("checkout", commit, "--", *paths)
