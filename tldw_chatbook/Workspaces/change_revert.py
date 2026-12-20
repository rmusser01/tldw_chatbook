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
  would have captured it had it existed (not ignored, not skipped, ignore
  rules unchanged). Otherwise it is kept, with the reason (TASK-47905).
* **Per-path outcomes** — one failing path reports itself and the rest
  complete; a partial failure is never silent.
* **History stays true** — every revert takes a fresh snapshot and updates
  the row's ``reverted`` field.
"""

from __future__ import annotations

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
)


@dataclass(frozen=True)
class RevertOutcome:
    """One path's revert result.

    Attributes:
        path: Root-relative path.
        ok: Whether the restore landed.
        error: Failure copy when ``ok`` is False.
        settled: Required native history/bookkeeping is positively observed.
    """

    path: str
    ok: bool
    error: str = ""
    settled: bool = True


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

    by_index: dict[int, RevertOutcome] = {}
    reverted: list[str] = []
    attempted = False
    # TASK-47905: ignore-rule files go first, so the un-create guard judges
    # the remaining paths by the rules as Undo leaves them; outcomes still
    # come back in request order.
    rules_memo: dict[str, bool] = {}
    order = sorted(range(len(paths)), key=lambda i: not _is_rule_file(paths[i]))
    for index in order:
        path = paths[index]
        unsafe = _unsafe_reason(path)
        if unsafe is not None:
            by_index[index] = RevertOutcome(path=path, ok=False, error=unsafe)
            continue
        change = changed.get(path)
        if change is None:
            by_index[index] = RevertOutcome(
                path=path,
                ok=False,
                error="not part of this turn's changes",
            )
            continue
        try:
            attempted = True
            if native is not None:
                native.required_proven = False
            if change.status == "A":
                _guarded_uncreate(repo, root, baseline, path, rules_memo)
            elif change.status == "R" and change.old_path:
                repo.restore_paths(baseline, [change.old_path])
                _guarded_uncreate(repo, root, baseline, path, rules_memo)
            else:
                # M, D, and the verbatim rare letters all restore from B.
                repo.restore_paths(baseline, [path])
            by_index[index] = RevertOutcome(path=path, ok=True)
            reverted.append(path)
        except Exception as exc:  # Native partial effects require snapshot.
            if native is None and not isinstance(exc, (ChangeTrackingError, OSError)):
                raise
            by_index[index] = RevertOutcome(path=path, ok=False, error=str(exc)[:300])
        if _is_rule_file(path):
            rules_memo.clear()
    outcomes = [by_index[index] for index in range(len(paths))]

    if reverted or native is not None and attempted:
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
            if reverted:
                db.update_change_snapshot_reverted(int(row["id"]), reverted)
        except Exception:  # noqa: BLE001 -- bookkeeping must not undo the revert
            logger.opt(exception=True).warning(
                "change_review: could not record reverted paths"
            )
        if native is not None:
            native.required_proven = snapshot_proven and (
                not reverted or native.observe_reverted(row, reverted)
            )
            if not native.required_proven:
                from dataclasses import replace

                outcomes = [replace(outcome, settled=False) for outcome in outcomes]
    return outcomes


def _is_rule_file(path: str) -> bool:
    """Whether ``path`` is an ignore-rule file the snapshot honors."""
    return Path(path).name == ".gitignore"


def _uncreate_refusal(repo, baseline: str, path: str, rules_memo: dict) -> str | None:
    """Why B's lack of ``path`` does not prove the turn created it.

    Absent at B proves a file new only when B would have captured it.
    Ignored paths never reach B; files over the size cap or inside a nested
    repo are skipped (recorded with B); and once the turn has edited the
    ignore rules, today's answers are not B's. Any of these refuses, so a
    pre-existing file is never deleted (TASK-47905).

    Args:
        repo: The root's shadow repo.
        baseline: The B snapshot sha.
        path: Root-relative path absent at B.
        rules_memo: Per-revert cache of the ignore-rule comparison.

    Returns:
        The refusal copy, or ``None`` when deleting is safe.
    """
    if repo.is_ignored(path):
        return (
            "kept: this file is ignored by Git, so Change review never saved "
            "a copy from before the turn and can't tell whether it existed. "
            "Delete it yourself if the agent created it"
        )
    skipped = repo.skipped_at(baseline)
    if skipped is None:
        return (
            "kept: Change review has no record of what this turn's starting "
            "snapshot left out, so it can't tell whether this file existed before"
        )
    if any(
        path == rel or (rel.endswith("/") and path.startswith(rel)) for rel in skipped
    ):
        return (
            "kept: the turn's starting snapshot skipped this file (too large, "
            "or inside another Git repository), so Change review has no copy "
            "and can't tell whether it existed before"
        )
    if "changed" not in rules_memo:
        rules_memo["changed"] = repo.ignore_rules_changed(baseline)
    if rules_memo["changed"]:
        return (
            "kept: this turn changed the folder's ignore rules, so Chatbook "
            "can't tell whether this file existed before"
        )
    return None


def _guarded_uncreate(
    repo, root: Path, baseline: str, path: str, rules_memo: dict
) -> None:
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
        rules_memo: Per-revert cache of the ignore-rule comparison.

    Raises:
        OSError: A non-empty directory occupies the path.
        ChangeTrackingError: B cannot prove the path new; it is kept.
    """
    if repo.file_bytes(baseline, path) is not None:
        repo.restore_paths(baseline, [path])
        return
    refusal = _uncreate_refusal(repo, baseline, path, rules_memo)
    if refusal is not None:
        raise ChangeTrackingError(refusal)
    target = root / path
    if target.is_dir() and not target.is_symlink():
        target.rmdir()
    elif target.is_file() or target.is_symlink():
        target.unlink()
