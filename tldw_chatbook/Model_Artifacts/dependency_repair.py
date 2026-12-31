"""Which installed dependency artifacts an install has to replace (TASK-45163).

An install skips whatever is already installed. A dependency several models
share (the Silero voice detector every Parakeet model needs) therefore stayed
damaged for good: no reinstall of a model fetched it again. The acquisition
service asks here before it plans, and the store asks again, under its writer
leases, before it lets a verified download take the damaged files' place.

Only proof counts: files that were read and are wrong, or are not there. A
file that could not be read (a virus scan or a backup has it open, a lock was
not free) says nothing about its contents and is left alone.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .descriptors import ArtifactRole
from .leases import ArtifactLeaseError

if TYPE_CHECKING:
    from .descriptors import ArtifactDescriptor, ArtifactRef
    from .service import ModelArtifactService


def _causes(error: BaseException | None) -> Iterator[BaseException]:
    while error is not None:
        yield error
        error = error.__cause__


def proves_damage(error: BaseException) -> bool:
    """Whether a failed check read the files and found them wrong or missing.

    Args:
        error: What checking an installed artifact raised.

    Returns:
        False for every failure that leaves the contents unknown, and for a
        valid manifest that describes something else.
    """
    from .service import ArtifactConflictError, ArtifactIntegrityError

    causes = tuple(_causes(error))
    if any(
        isinstance(cause, OSError)
        and not isinstance(cause, (FileNotFoundError, NotADirectoryError))
        for cause in causes
    ):
        return False
    if any(isinstance(cause, ArtifactIntegrityError) for cause in causes):
        return True
    # A manifest that is missing or does not parse; one that parses but names
    # another artifact is a conflict and carries no cause of its own.
    return any(isinstance(cause, ArtifactConflictError) for cause in causes) and (
        isinstance(causes[-1], (OSError, ValueError, RecursionError))
    )


def damaged_dependencies(
    core: ModelArtifactService,
    closure: Iterable[ArtifactDescriptor],
    *,
    read: Callable[[Callable[[], Any]], Any],
) -> frozenset[ArtifactRef]:
    """Return the closure's installed dependencies that are proven damaged.

    Changes nothing. Hashes every installed dependency, so call it off the
    event loop.

    Args:
        core: The managed store.
        closure: The artifacts an install needs.
        read: Runs one store call with the caller's maintenance admission.
    """
    from .service import ArtifactError

    damaged = set()
    for descriptor in closure:
        reference = descriptor.reference
        if (
            descriptor.role is not ArtifactRole.DEPENDENCY
            or not core.artifact_path(reference).exists()
        ):
            continue
        try:
            read(partial(core.acquire_dependencies, (reference,))).close()
        except (ArtifactError, ArtifactLeaseError, OSError) as error:
            if proves_damage(error):
                damaged.add(reference)
    return frozenset(damaged)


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
        ArtifactError: If the installed artifact is neither intact nor a
            dependency that is proven damaged.
    """
    from .service import ArtifactError

    try:
        core._verify_existing_destination(destination, descriptor)
    except ArtifactError as error:
        if descriptor.role is not ArtifactRole.DEPENDENCY or not proves_damage(error):
            raise
        return True
    return False
