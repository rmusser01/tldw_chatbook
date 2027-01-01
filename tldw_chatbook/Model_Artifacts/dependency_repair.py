"""Which installed dependency artifacts an install has to replace (TASK-45163).

An install skips whatever is already installed. A dependency several models
share (the Silero voice detector every Parakeet model needs) therefore stayed
damaged for good: no reinstall of a model fetched it again. The acquisition
service asks here before it plans, and the store asks again, under its writer
leases, before it lets a verified download take the damaged files' place.

Only proof counts: files that were read and are wrong, or are not there. A
file that could not be read (a virus scan or a backup has it open) says nothing
about its contents: it is neither replaced nor taken for intact, and the
install stops with an error the user can retry.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_chatbook.Utils.atomic_file_ops import atomic_write_json

from .descriptors import ArtifactRole
from .leases import (
    ArtifactLeaseError,
    ArtifactLeaseKey,
    ArtifactLeaseTimeoutError,
    ArtifactOperationLease,
    LeaseMode,
)
from .maintenance import model_call

if TYPE_CHECKING:
    from .acquisition import PreflightReport
    from .descriptors import ArtifactDescriptor, ArtifactRef
    from .service import InstalledArtifact, ModelArtifactService


_UNFINISHED_RECORD_LEASE_KEY = ArtifactLeaseKey("!unfinished-installs", "1", "writer")


class DependencyState(StrEnum):
    """What a check of one installed dependency found."""

    INTACT = "intact"
    #: Read and wrong, or not there: an install replaces it.
    DAMAGED = "damaged"
    #: There, but another program or its permissions kept it from being read.
    UNREADABLE = "unreadable"
    #: Neither: for example its lease was not free.
    UNKNOWN = "unknown"


def _causes(error: BaseException | None) -> Iterator[BaseException]:
    while error is not None:
        yield error
        error = error.__cause__


def _is_read_failure(cause: BaseException) -> bool:
    return isinstance(cause, OSError) and not isinstance(
        cause, (FileNotFoundError, NotADirectoryError)
    )


def failed_state(error: BaseException) -> DependencyState:
    """What a failed check says about the files.

    Args:
        error: What checking an installed artifact raised.

    Returns:
        DAMAGED only for files that were read and are wrong or are missing.
        UNKNOWN for a lease that was not free, and for a valid manifest that
        describes something else.
    """
    from .service import ArtifactConflictError, ArtifactIntegrityError

    causes = tuple(_causes(error))
    if any(isinstance(cause, ArtifactLeaseError) for cause in causes):
        return DependencyState.UNKNOWN
    if any(_is_read_failure(cause) for cause in causes):
        return DependencyState.UNREADABLE
    if any(isinstance(cause, ArtifactIntegrityError) for cause in causes):
        return DependencyState.DAMAGED
    # A manifest that is missing or does not parse; one that parses but names
    # another artifact is a conflict and carries no cause of its own.
    if any(isinstance(cause, ArtifactConflictError) for cause in causes) and (
        isinstance(causes[-1], (OSError, ValueError, RecursionError))
    ):
        return DependencyState.DAMAGED
    return DependencyState.UNKNOWN


def look_at_dependency(
    core: ModelArtifactService, reference: ArtifactRef
) -> DependencyState:
    """``dependency_state`` without a lease, for status text on a screen.

    Args:
        core: The managed store.
        reference: The dependency.
    """
    from .service import ArtifactError

    try:
        if not core.artifact_path(reference).exists():
            return DependencyState.DAMAGED
        core._verify_installed(reference, ArtifactRole.DEPENDENCY)
    except (ArtifactError, OSError, TypeError, ValueError) as error:
        return failed_state(error)
    return DependencyState.INTACT


def dependency_state(
    core: ModelArtifactService,
    reference: ArtifactRef,
    *,
    read: Callable[[Callable[[], Any]], Any],
) -> DependencyState:
    """Check one dependency against its own manifest. Changes nothing.

    Hashes the files, so call it off the event loop.

    Args:
        core: The managed store.
        reference: The dependency.
        read: Runs one store call with the caller's maintenance admission.

    Returns:
        What the check found.
    """
    from .service import ArtifactError

    try:
        if not core.artifact_path(reference).exists():
            return DependencyState.DAMAGED
        read(partial(core.acquire_dependencies, (reference,))).close()
    except (ArtifactError, ArtifactLeaseError, OSError) as error:
        return failed_state(error)
    return DependencyState.INTACT


def dependency_states(
    core: ModelArtifactService,
    closure: Iterable[ArtifactDescriptor],
    *,
    read: Callable[[Callable[[], Any]], Any],
) -> dict[ArtifactRef, DependencyState]:
    """Check every dependency among the artifacts an install needs.

    Args:
        core: The managed store.
        closure: The artifacts.
        read: See ``dependency_state``.
    """
    return {
        descriptor.reference: dependency_state(core, descriptor.reference, read=read)
        for descriptor in closure
        if descriptor.role is ArtifactRole.DEPENDENCY
    }


def roots_to_repair(
    core: ModelArtifactService, installed: Iterable[InstalledArtifact]
) -> frozenset[ArtifactRef]:
    """Installed models that need a missing or damaged dependency replaced.

    For a list on screen: it hashes the files but takes no lease, so an install
    or a running model never holds the list up. The install itself looks again.

    Args:
        core: The managed store.
        installed: Its inventory.
    """
    needs = {
        item.descriptor.reference: item.descriptor.dependencies
        for item in installed
        if item.descriptor is not None and item.descriptor.dependencies
    }
    damaged = {
        reference
        for reference in {ref for refs in needs.values() for ref in refs}
        if look_at_dependency(core, reference) is DependencyState.DAMAGED
    }
    return frozenset(root for root, refs in needs.items() if damaged.intersection(refs))


def only_repairs(core: ModelArtifactService, report: PreflightReport) -> bool:
    """Whether an install only replaces files the stored model shares with others.

    Then it is a repair and not a choice of this model: a model folder of the
    user's own, or another active variant, stays the one in use. A model's own
    files are stored before the shared ones, so an install that stopped in
    between also finds the model there. Its ready mark does not tell the two
    apart: a managed copy never had one, and a check of the store takes it from
    every model that needs a damaged file. The install leaves a record instead
    (``remember_unfinished``). Ask before the install, which removes it.

    Args:
        core: The managed store.
        report: The plan the user agreed to.

    Returns:
        False for a first install and for finishing an interrupted one.
    """
    planned = any(
        entry.ref == report.root and entry.already_installed for entry in report.entries
    )
    return planned and not install_unfinished(core, report.root)


def _unfinished_path(core: ModelArtifactService, artifact_id: str) -> Path:
    return core.locks_path.parent / "unfinished" / core.active_path(artifact_id).name


def _unfinished_record(
    core: ModelArtifactService, artifact_id: str
) -> tuple[list[object], object]:
    """What the model's record lists, and the selection it was written under.

    Returns:
        An empty list when the record is missing or damaged, and what
        ``_selection_stamp`` gave at the time.

    Raises:
        OSError: There is a record, but it could not be read.
    """
    try:
        text = _unfinished_path(core, artifact_id).read_text(encoding="utf-8")
        record = json.loads(text)
    except (FileNotFoundError, ValueError):
        return [], None
    if not isinstance(record, dict) or not isinstance(record.get("roots"), list):
        return [], None
    return record["roots"], record.get("selection")


def _selection_stamp(core: ModelArtifactService, artifact_id: str) -> int | None:
    """When a version of the model was last selected; None when none is.

    Raises:
        OSError: It could not be told.
    """
    try:
        path = core.active_path(artifact_id)
        return path.stat(follow_symlinks=False).st_mtime_ns
    except FileNotFoundError:
        return None


def _selected(core: ModelArtifactService, artifact_id: str) -> ArtifactRef | None:
    """The version of a model that is selected, if that can be told."""
    from .service import ArtifactError

    try:
        return core._read_active(artifact_id)
    except ArtifactError:
        return None


def _selected_since(
    core: ModelArtifactService, artifact_id: str, recorded: object
) -> ArtifactRef | None:
    """The selected version, if it was selected after the record was written.

    A version stays selected when its files are deleted outside the app. That
    older selection says nothing about an install that stores the files again.

    Args:
        core: The managed store.
        artifact_id: The model.
        recorded: The selection that the record was written under.

    Raises:
        OSError: When it was selected could not be told.
    """
    if recorded == _selection_stamp(core, artifact_id):
        return None
    return _selected(core, artifact_id)


def _open_roots(core: ModelArtifactService, artifact_id: str) -> list[object]:
    """What the record lists, without the installs that a later one outranked.

    Selecting a version removes the record, unless the app is stopped in between
    or the file is in use. The record then still lists the version in use, and
    what it lists before that version is answered.

    Raises:
        OSError: The record or the time of the selection could not be read.
    """
    roots, recorded = _unfinished_record(core, artifact_id)
    selected = _selected_since(core, artifact_id, recorded)
    if selected is None or selected.to_dict() not in roots:
        return roots
    return roots[roots.index(selected.to_dict()) :]


@contextmanager
def unfinished_record_lease(self: ModelArtifactService) -> Iterator[None]:
    """Hold the record of unfinished installs while it is rewritten or removed.

    The store's lifecycle lease would make a choice of the user's wait for a whole
    install. This is a method of the store (``_unfinished_record_lease``), which
    ``maintenance.lease_lifetime()`` tells by the code and by the name ``self``:
    only a method's lease may share the admission its caller holds, so that an
    install can finish while a backup waits for it.

    Raises:
        ArtifactLeaseError: The lease could not be taken in time.
    """
    with ArtifactOperationLease(
        self.locks_path,
        _UNFINISHED_RECORD_LEASE_KEY,
        LeaseMode.EXCLUSIVE,
        timeout_seconds=self._lease_timeout_seconds,
    ):
        yield


def remember_unfinished(core: ModelArtifactService, root: ArtifactRef) -> None:
    """Record that the user chose a model whose install is not finished yet.

    Like the active selector there is one record per model. It lists every
    version and precision whose install stopped, because this one may not get
    stored either; a version that was selected since is finished and drops out.
    It is written before the model is stored: a retry skips a stored model, so
    nothing would record it later. An entry for a model that is not stored means
    nothing.

    This model can be selected already, when its files were deleted outside the
    app. It stays selected, so it works again as soon as its files are back. The
    record notes that selection, which finishes none of the installs it lists.

    Args:
        core: The managed store, which calls this under its writer leases.
        root: The model about to be stored.

    Raises:
        ArtifactStateError: The record could not be read or written. The
            download is kept, so the user can retry.
    """
    from .service import ArtifactError, ArtifactStateError

    path, chosen = _unfinished_path(core, root.artifact_id), root.to_dict()
    try:
        core._ensure_state_parent(path.parent.parent, path.parent)
        with core._unfinished_record_lease():
            _, recorded = _unfinished_record(core, root.artifact_id)
            finished = _selected_since(core, root.artifact_id, recorded)
            left_out = [chosen, finished.to_dict() if finished is not None else None]
            others = [
                item
                for item in _open_roots(core, root.artifact_id)
                if isinstance(item, dict) and item not in left_out
            ]
            record = {
                "schema_version": 1,
                "roots": [*others, chosen],
                "selection": _selection_stamp(core, root.artifact_id),
            }
            atomic_write_json(path, record)
    except (ArtifactError, ArtifactLeaseError, OSError) as error:
        raise ArtifactStateError("failed to record an unfinished install") from error


def _drop_unfinished(core: ModelArtifactService, artifact_id: str) -> None:
    from .service import ArtifactError

    path = _unfinished_path(core, artifact_id)
    try:
        core._assert_managed_path(path.parent, allow_missing=True)
        path.unlink(missing_ok=True)
    except (ArtifactError, OSError) as error:
        logger.warning(
            "Unfinished model install record was not removed: {}",
            type(error).__name__,
        )


@model_call
def forget_unfinished(core: ModelArtifactService, artifact_id: str) -> None:
    """Drop the record because the user has since chosen otherwise.

    An install that is adding itself to the record finishes that first: it would
    write back what it read before. The choice is made already, so the record
    also goes when that wait takes too long.

    Args:
        core: The managed store.
        artifact_id: The model, whatever its version or precision.
    """
    try:
        with core._unfinished_record_lease():
            _drop_unfinished(core, artifact_id)
    except ArtifactLeaseError:
        _drop_unfinished(core, artifact_id)


@contextmanager
def settle_unfinished(core: ModelArtifactService, root: ArtifactRef) -> Iterator[None]:
    """Drop the record that selecting a model answers, once it is selected.

    Selecting a version finishes its own install and outranks an interrupted one
    of another version. A repair activates the version that is selected already,
    which is no new choice: then the other one's record stays. So does every
    record when the write of the selector, the body of this context, fails.

    Args:
        core: The managed store, which calls this under its writer leases.
        root: The model that the body selects.
    """
    selected = _selected(core, root.artifact_id) == root
    answered = not selected or _is_unfinished(core, root)
    yield
    if answered:
        _drop_unfinished(core, root.artifact_id)


def _is_unfinished(core: ModelArtifactService, root: ArtifactRef) -> bool:
    from .service import ArtifactError

    try:
        return root.to_dict() in _open_roots(core, root.artifact_id)
    except (ArtifactError, OSError):
        return False


@model_call
def install_unfinished(core: ModelArtifactService, root: ArtifactRef) -> bool:
    """Whether an install of exactly this model stopped before it was activated.

    Args:
        core: The managed store.
        root: The model, version and precision to look for.

    Returns:
        False also when the record cannot be read: a repair then keeps what the
        user has in use.
    """
    return _is_unfinished(core, root)


def another_variant_active(core: ModelArtifactService, root: ArtifactRef) -> bool:
    """Whether a different version or precision of the same model is selected.

    Args:
        core: The managed store.
        root: The model.
    """
    return any(
        item.active
        and item.descriptor is not None
        and item.descriptor.reference.artifact_id == root.artifact_id
        and item.descriptor.reference != root
        for item in core.list_installed()
    )


def in_use(error: BaseException, reference: ArtifactRef) -> bool:
    """Whether a store call failed because something uses exactly this artifact.

    A timeout on another lease (the store's own, during a repair of the whole
    store) is not that.

    Args:
        error: What the call raised.
        reference: The artifact the call concerned.
    """
    from .service import ArtifactInUseError

    return any(
        isinstance(cause, ArtifactInUseError)
        or (
            isinstance(cause, ArtifactLeaseTimeoutError)
            and cause.key == reference.lease_key()
        )
        for cause in _causes(error)
    )


def is_damaged_dependency(
    core: ModelArtifactService, destination: Path, descriptor: ArtifactDescriptor
) -> bool:
    """Whether a verified download may take an installed artifact's place.

    Call with the artifact's writer leases held.

    Args:
        core: The managed store.
        destination: The installed artifact's directory.
        descriptor: The artifact that is to be installed there.

    Returns:
        False when the installed artifact is intact and stays.

    Raises:
        ArtifactUnreadableError: If a dependency's files could not be read.
        ArtifactError: If the installed artifact is neither intact nor a
            dependency that is proven damaged.
    """
    from .service import ArtifactError, ArtifactUnreadableError

    try:
        core._verify_existing_destination(destination, descriptor)
        return False
    except ArtifactError as error:
        if descriptor.role is not ArtifactRole.DEPENDENCY:
            raise
        failure, state = error, failed_state(error)
    if state is DependencyState.UNKNOWN:
        # Another version of the app may have described it differently. The
        # plan judged the files by the manifest they came with; so does this.
        try:
            core._verify_installed(descriptor.reference, ArtifactRole.DEPENDENCY)
        except ArtifactError as error:
            state = failed_state(error)
    if state is DependencyState.DAMAGED:
        return True
    if state is DependencyState.UNREADABLE:
        raise ArtifactUnreadableError("installed files could not be read") from failure
    raise failure
