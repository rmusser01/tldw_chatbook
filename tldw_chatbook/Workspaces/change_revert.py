"""Revert engine for Agent Change Review (TASK-1974).

Restores files to their turn-baseline (**B**) state, with the guards the
spec demands:

* **Refusal during active runs** — the per-root lock serializes *git*
  operations, but the agent's own file tools do not take it; reverting under
  a writing agent would interleave clobbers. The caller injects the
  ``run_active`` probe and the refusal happens BEFORE any file is touched.
* **User-edit guard** — :func:`preflight_revert` names, per path, the files
  whose disk state differs from the turn's end (**E**): the user (or a later
  turn) changed them, and the confirm dialog must list them BY NAME before
  anything is overwritten.
* **Un-create is a guarded delete** — ``checkout B -- path`` errors on a
  path absent from B; a created file is removed explicitly, and only when B
  would have captured it had it existed (B's record of what it left out
  does not name it, and the name and folder on disk are the file's own).
  Otherwise it is kept, with the reason (TASK-47905).
* **Per-path outcomes** — one failing path reports itself and the rest
  complete; a partial failure is never silent.
* **History stays true** — every revert takes a fresh snapshot and updates
  the row's ``reverted`` field.
"""

from __future__ import annotations

import json
import os
import unicodedata
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Callable, Sequence

from loguru import logger

from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.Workspaces.change_tracking import (
    ChangeTrackingError,
    RevertRefusedError as RevertRefusedError,
    ShadowRepoService,
    fold_name,
)

#: Why Undo kept a file it can't prove the turn created (TASK-47905). Each
#: reads after "Kept <paths>:"; ``{it}`` becomes "it" or "them".
KEPT_SKIPPED = (
    "the turn's starting snapshot skipped {it} (ignored by Git, too large, "
    "inside another Git repository, or in a folder that couldn't be read), so "
    "there is no earlier copy and {it} may have existed before"
)
KEPT_NO_RECORD = (
    "Change review has no record of what the turn's starting snapshot "
    "skipped, so {it} may have existed before"
)
KEPT_SPELLING = (
    "a file from before the turn has the same name in other letter case or "
    "accents, so deleting could remove that file"
)
KEPT_LINK = (
    "the folder holding {it} is now a link to another place, so deleting "
    "could remove a different file"
)


#: A kept path is recorded in the row's ``reverted`` list behind this
#: prefix. Paths never hold NUL, so a reader that predates it matches none.
KEPT_PREFIX = "\0kept\0"

#: Per run id, moves whenever an Undo records reverted or kept paths on one
#: of the run's rows, so only that run's turn card reads its rows again.
_settled_runs: dict[str, int] = {}


def settled_revision(run_id: str) -> int:
    """How many Undos have recorded paths on ``run_id``'s rows."""
    return _settled_runs.get(str(run_id), 0)


def settled_paths(record: object) -> tuple[frozenset[str], frozenset[str]]:
    """Split a row's ``reverted`` record into reverted and kept paths.

    Args:
        record: The row's ``reverted`` value (a JSON list, or empty).

    Returns:
        ``(reverted, kept)``; an unreadable record settles nothing.
    """
    try:
        items = json.loads(record) if record else []
    except (TypeError, ValueError):
        items = []
    names = [str(item) for item in items] if isinstance(items, list) else []
    return (
        frozenset(n for n in names if not n.startswith(KEPT_PREFIX)),
        frozenset(n[len(KEPT_PREFIX) :] for n in names if n.startswith(KEPT_PREFIX)),
    )


class KeptFileError(ChangeTrackingError):
    """Undo keeps a file it can't prove the turn created."""

    def __init__(self, reason: str) -> None:
        super().__init__("kept: " + reason.format(it="it"))
        self.reason = reason


@dataclass(frozen=True)
class RevertOutcome:
    """One path's revert result.

    Attributes:
        path: Root-relative path.
        ok: Whether the restore landed.
        error: Failure copy when ``ok`` is False.
        settled: Required native history/bookkeeping is positively observed.
        kept_reason: When Undo kept a file it can't prove the turn created,
            the ``KEPT_*`` reason.
    """

    path: str
    ok: bool
    error: str = ""
    settled: bool = True
    kept_reason: str = ""

    @property
    def kept_for_good(self) -> bool:
        """Kept for a fact about the turn's start, so the row records it.

        Any other reason (an unreadable record, a link, a spelling) is disk
        state that can change, so the next Undo tries the file again.
        """
        return self.kept_reason == KEPT_SKIPPED


@dataclass(frozen=True)
class RevertPreflight:
    """What the confirm dialog needs to say before a revert.

    Attributes:
        edited_since: Paths whose CURRENT disk state differs from the
            turn's E snapshot — the user (or a later turn) changed them
            after this turn, and reverting will overwrite that work.
        disk_state: Stable content fingerprints for every path the revert
            may overwrite. A caller can compare a fresh preflight with the
            confirmation-time snapshot and refuse a stale confirmation.
    """

    edited_since: list[str] = field(default_factory=list)
    disk_state: dict[str, str] = field(default_factory=dict)


def _unsafe_reason(path: str) -> str | None:
    """Lexical traversal guard for caller-supplied paths.

    Git-relative paths — the only kind a turn's change set contains — are
    never absolute and never carry a ``..`` segment, so any such request
    is refused before ANY disk operation touches it.

    Args:
        path: The requested root-relative path.

    Returns:
        The refusal copy, or ``None`` when the path is lexically safe.
    """
    parts = Path(path)
    if parts.is_absolute() or ".." in parts.parts:
        return "absolute or traversal path refused"
    return None


def preflight_revert(
    service: ShadowRepoService,
    row: dict,
    paths: Sequence[str],
) -> RevertPreflight:
    """Compare each path's disk state against the turn's E snapshot.

    A rename's revert ALSO restores ``old_path`` from B, so its disk state
    is compared too — the requested (new) path alone is not the full
    overwrite set. Lexically unsafe paths are skipped: they will never be
    reverted, so they cannot overwrite anything.

    Args:
        service: Shadow-repo service.
        row: The turn's ``change_snapshots`` row.
        paths: Root-relative paths the user asked to revert.

    Returns:
        The preflight report; a diff/read failure on a path conservatively
        counts it as edited (better a spurious warning than a silent
        overwrite).
    """
    repo = service.repo_for_root(row["root"])
    root = Path(str(row["root"]))
    end = str(row["end_sha"])
    changed = {
        c.path: c
        for c in repo.changed_files(str(row["baseline_sha"]), str(row["end_sha"]))
    }
    edited: list[str] = []
    disk_state: dict[str, str] = {}

    def _check(path: str) -> None:
        if path in edited:
            return
        try:
            at_end = repo.file_bytes(end, path)
            target = root / path
            on_disk = target.read_bytes() if target.is_file() else None
            disk_state[path] = (
                "missing"
                if on_disk is None
                else f"sha256:{sha256(on_disk).hexdigest()}"
            )
            if at_end != on_disk:
                edited.append(path)
        except (OSError, ChangeTrackingError):
            disk_state[path] = "unreadable"
            edited.append(path)

    for path in paths:
        if _unsafe_reason(path) is not None:
            continue
        _check(path)
        change = changed.get(path)
        if change is not None and change.status == "R" and change.old_path:
            _check(change.old_path)
    return RevertPreflight(edited_since=edited, disk_state=disk_state)


def revert_paths(
    service: ShadowRepoService,
    db: AgentRunsDB,
    row: dict,
    paths: Sequence[str],
    *,
    run_active: Callable[[], bool],
) -> list[RevertOutcome]:
    """Restore ``paths`` to the turn's baseline state.

    Args:
        service: Shadow-repo service.
        db: Runs database (the row's ``reverted`` field is updated).
        row: The turn's ``change_snapshots`` row.
        paths: Root-relative paths to restore.
        run_active: Probe for an active run on this root's workspace; True
            refuses the whole revert before any file is touched.

    Returns:
        One :class:`RevertOutcome` per requested path, in order.

    Raises:
        RevertRefusedError: A run is active, or the original native call does not
            authorize this exact unconsumed selection.
    """
    from .change_revert_ownership import native_undo_call

    native = native_undo_call()
    if native is not None:
        native.require_revert(service, db, row, paths)
    if run_active():
        raise RevertRefusedError(
            "a run is active in this folder — finish or stop the run first"
        )
    repo = service.repo_for_root(row["root"])
    root = Path(str(row["root"]))
    baseline = str(row["baseline_sha"])
    end = str(row["end_sha"])
    changed = {c.path: c for c in repo.changed_files(baseline, end)}

    outcomes: list[RevertOutcome] = []
    reverted: list[str] = []
    attempted = False
    memo: dict = {}  # B's skip record and names, read once per call
    for path in paths:
        unsafe = _unsafe_reason(path)
        if unsafe is not None:
            outcomes.append(RevertOutcome(path=path, ok=False, error=unsafe))
            continue
        change = changed.get(path)
        if change is None:
            outcomes.append(
                RevertOutcome(
                    path=path,
                    ok=False,
                    error="not part of this turn's changes",
                )
            )
            continue
        try:
            attempted = True
            if native is not None:
                native.required_proven = False
            if change.status == "A":
                _guarded_uncreate(repo, root, baseline, path, memo)
            elif change.status == "R" and change.old_path:
                repo.restore_paths(baseline, [change.old_path])
                _guarded_uncreate(repo, root, baseline, path, memo)
            else:
                # M, D, and the verbatim rare letters all restore from B.
                repo.restore_paths(baseline, [path])
            outcomes.append(RevertOutcome(path=path, ok=True))
            reverted.append(path)
        except Exception as exc:  # Native partial effects require snapshot.
            if native is None and not isinstance(exc, (ChangeTrackingError, OSError)):
                raise
            kept = exc.reason if isinstance(exc, KeptFileError) else ""
            outcomes.append(
                RevertOutcome(
                    path=path, ok=False, error=str(exc)[:300], kept_reason=kept
                )
            )

    # Files kept for good are settled too: a reloaded card and a later Undo
    # All must not start over on them (TASK-47905).
    recorded = [*reverted, *(KEPT_PREFIX + o.path for o in outcomes if o.kept_for_good)]
    if recorded or native is not None and attempted:
        snapshot_proven = False
        try:
            snapshot_proven = bool(repo.snapshot("revert"))
        except Exception as exc:  # Report unknown native settlement.
            if native is None and not isinstance(exc, ChangeTrackingError):
                raise
            logger.opt(exception=True).warning(
                "change_review: post-revert snapshot failed"
            )
        try:
            if recorded:
                db.update_change_snapshot_reverted(int(row["id"]), recorded)
                run_id = str(row.get("run_id"))
                _settled_runs[run_id] = settled_revision(run_id) + 1
        except Exception:  # noqa: BLE001 -- bookkeeping must not undo the revert
            logger.opt(exception=True).warning(
                "change_review: could not record reverted paths"
            )
        if native is not None:
            native.required_proven = snapshot_proven and (
                not recorded or native.observe_reverted(row, recorded)
            )
            if not native.required_proven:
                from dataclasses import replace

                outcomes = [replace(outcome, settled=False) for outcome in outcomes]
    return outcomes


def revert_notice(outcomes: Sequence[RevertOutcome]) -> tuple[str, str]:
    """One notice for a revert that did not restore every path.

    Kept files are grouped by reason, one sentence each, instead of the
    same sentence per path (TASK-47905).

    Args:
        outcomes: The revert's outcomes.

    Returns:
        ``(message, severity)``: "warning" when every path Undo did not
        keep was reverted, else "error".
    """
    failed = [o for o in outcomes if not o.ok and not o.kept_reason]
    message = f"{sum(o.ok for o in outcomes)} file(s) reverted"
    if failed:
        detail = ", ".join(f"{o.path} ({o.error})" for o in failed[:5])
        message += f"; {len(failed)} file(s) not reverted: {detail}"
    kept: dict[str, list[str]] = {}
    for outcome in outcomes:
        if outcome.kept_reason:
            kept.setdefault(outcome.kept_reason, []).append(outcome.path)
    for reason, paths in kept.items():
        names = ", ".join(paths[:5])
        if len(paths) > 5:
            names += f" and {len(paths) - 5} more"
        it = "them" if len(paths) > 1 else "it"
        message += f". Kept {names}: {reason.format(it=it)}"
    return message + ".", "error" if failed else "warning"


def _uncreate_refusal(
    repo, root: Path, baseline: str, path: str, memo: dict
) -> str | None:
    """Why B's lack of ``path`` does not prove the turn created it.

    Absent at B proves a file new only when B would have captured it:
    B's own record of what it left out (ignored then, too large, nested
    repo, unreadable folder) must not name it or a folder above it --
    judged by the rules at B, not today's. And the delete must hit the file
    the row names: every component listed on disk as spelled (or composed,
    opening the same entry), no B name differing only in case or accents
    that opens the same entry, no folder on the way a link or junction.

    Args:
        repo: The root's shadow repo.
        root: The root directory.
        baseline: The B snapshot sha.
        path: Root-relative path absent at B and present on disk.
        memo: Per-revert cache of B's record and names.

    Returns:
        A ``KEPT_*`` reason, or ``None`` when deleting is safe.
    """
    parts = Path(path).parts
    folder = root
    for index, part in enumerate(parts):
        # Git on macOS reports a decomposed name composed; that spelling is
        # the row's own file when it opens the very entry listed.
        listed = os.listdir(folder)
        if part not in listed and not any(
            _nfc(name) == _nfc(part) and _same_entry(folder / name, folder / part)
            for name in listed
        ):
            return KEPT_SPELLING
        folder = folder / part
        if index < len(parts) - 1 and (
            folder.is_symlink() or os.path.isjunction(folder)
        ):
            return KEPT_LINK
    if not Path(os.path.realpath(folder.parent)).is_relative_to(os.path.realpath(root)):
        return KEPT_LINK
    if "skipped" not in memo:
        skipped = repo.skipped_at(baseline)
        memo["skipped"] = None if skipped is None else {_nfc(p) for p in skipped}
        names: dict[str, set[str]] = {}
        for name in repo.tree_paths(baseline):
            names.setdefault(fold_name(name), set()).add(name)
        memo["names"] = names
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    # A B name differing only in case or accents is a twin only where the
    # volume opens both names as one entry. Not ``core.ignorecase``: Git
    # sets that for the shadow repo's volume, not this folder's.
    if any(
        _same_entry(root / twin, root / p)
        for p in prefixes
        for twin in memo["names"].get(fold_name(p), set()) - {p}
    ):
        return KEPT_SPELLING
    skipped = memo["skipped"]
    if skipped is None:
        return KEPT_NO_RECORD
    if any(_nfc(p) in skipped or f"{_nfc(p)}/" in skipped for p in prefixes):
        return KEPT_SKIPPED
    return None


def _nfc(name: str) -> str:
    return unicodedata.normalize("NFC", name)


def _same_entry(first: Path, second: Path) -> bool:
    """Whether two names open one directory entry; absent is not the same."""
    try:
        return os.path.samestat(os.lstat(first), os.lstat(second))
    except (FileNotFoundError, NotADirectoryError):
        return False


def _guarded_uncreate(repo, root: Path, baseline: str, path: str, memo: dict) -> None:
    """Remove a turn-created file — explicitly, and only if absent at B.

    ``checkout B -- path`` errors on a B-absent path, so un-create is a
    delete; the guard makes it impossible to delete something the baseline
    actually contained (that case restores instead), or anything B's lack
    of it cannot prove new (:func:`_uncreate_refusal`). A directory now
    squatting the path is removed only when empty — a non-empty one raises
    (→ an honest per-path failure), never an rmtree of the user's data.

    Args:
        repo: The root's shadow repo.
        root: The root directory.
        baseline: The B snapshot sha.
        path: Root-relative path to un-create.
        memo: Per-revert cache of B's record and names.

    Raises:
        OSError: A non-empty directory occupies the path.
        KeptFileError: B cannot prove the path new; it is kept.
    """
    if repo.file_bytes(baseline, path) is not None:
        repo.restore_paths(baseline, [path])
        return
    target = root / path
    if not os.path.lexists(target):
        return
    refusal = _uncreate_refusal(repo, root, baseline, path, memo)
    if refusal is not None:
        raise KeptFileError(refusal)
    if target.is_dir() and not target.is_symlink():
        target.rmdir()
    elif target.is_file() or target.is_symlink():
        target.unlink()
