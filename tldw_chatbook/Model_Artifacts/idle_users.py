"""Ask idle holders of a managed artifact to let go of it (TASK-45163).

The app's speech process keeps its model, and the lease on the model's files,
after dictation ends. An install that has to replace one of those files would
wait for a user who already stopped. The owner of such a process registers
here; the acquisition service asks before it reports the file as in use, so no
install screen has to know who the holders are.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from .descriptors import ArtifactRef

_lock = threading.Lock()
_releases: list[weakref.WeakMethod] = []


def register_idle_release(release: Callable[[ArtifactRef], bool]) -> None:
    """Register a bound method that frees one artifact when its holder is idle.

    The method is held weakly: it goes with its object. It is called on a
    worker thread, must leave a holder that is working alone, and returns True
    only when it freed the artifact.

    Args:
        release: The bound method.
    """
    method = weakref.WeakMethod(release)
    with _lock:
        _releases[:] = [known for known in _releases if known() is not None]
        if method not in _releases:
            _releases.append(method)


def release_idle_users(reference: ArtifactRef) -> bool:
    """Ask every registered holder to free one artifact. Blocks; not for the UI loop.

    Args:
        reference: The artifact something needs exclusively.

    Returns:
        True when at least one holder freed it.
    """
    with _lock:
        releases = [release for known in _releases if (release := known()) is not None]
    freed = False
    for release in releases:
        try:
            freed = release(reference) or freed
        except Exception as exc:
            logger.warning(
                "An idle model could not be released; error_type={}",
                type(exc).__name__,
            )
    return freed
