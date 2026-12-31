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

from collections.abc import Callable, Iterable, Iterator
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .descriptors import ArtifactRole
from .leases import ArtifactLeaseError, ArtifactLeaseTimeoutError

if TYPE_CHECKING:
    from .acquisition import PreflightReport
    from .descriptors import ArtifactDescriptor, ArtifactRef
    from .service import InstalledArtifact, ModelArtifactService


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
    """Whether an install only replaces files a finished model shares with others.

    Then it is a repair and not a choice of this model: a model folder of the
    user's own, or another active variant, stays the one in use. A model's own
    files are stored before the shared ones, so an install that stopped in
    between also finds the model there; only one that was ready before was
    ever finished. Ask before the install, which makes the model ready.

    Args:
        core: The managed store.
        report: The plan the user agreed to.

    Returns:
        False for a first install and for finishing an interrupted one.
    """
    planned = any(
        entry.ref == report.root and entry.already_installed for entry in report.entries
    )
    return planned and any(
        item.ready
        and item.descriptor is not None
        and item.descriptor.reference == report.root
        for item in core.list_installed()
    )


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
