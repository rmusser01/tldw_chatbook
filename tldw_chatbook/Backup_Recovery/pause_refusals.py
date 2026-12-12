"""End an in-process Backup's pause wait when this app refuses to pause.

A Backup closes the native gates and waits, up to its admission deadline, for
the live app to settle and retire its storage. The app's maintenance monitor
(``runtime_maintenance.monitor_app``) may refuse instead, for a reason the user
has to act on: unsaved work (``needs_user_save_discard``) or a speech model in
use (``speech_model_in_use``). Until TASK-43700 the waiting capture never heard
of it: it waited out its whole deadline, the app kept its producers (screen
navigation included) closed meanwhile, and the Backup screen showed the generic
"could not pause background work in time" copy.

The monitor now publishes those refusals here, and a capture in the same
process that registered its wait stops at once and raises the refusal, with
the app-owned detail (the unsaved work's names, or the speech holder's reason).
Every other refusal is not published: that capture still times out with
``admission_timeout``. Nothing here crosses a process boundary.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from .admission import AdmissionCancelled, AdmissionTimeout
from .bootstrap import RecoveryRequired

#: Refusals that name what the user must do; any other keeps the timeout copy.
ACTIONABLE_REFUSALS = frozenset({"needs_user_save_discard", "speech_model_in_use"})

_lock = threading.Lock()
_waits: set[PauseWait] = set()


class PauseWait:
    """One in-process wait for the app to pause that a refusal may end."""

    def __init__(self, cancel: threading.Event) -> None:
        self.cancel = cancel
        self.code: str | None = None
        self.detail: str | None = None


def refused_pause(code: str, detail: str | None) -> RecoveryRequired:
    """The refusal a capture raises: its ``str()`` stays the bounded code.

    Args:
        code: One of ``ACTIONABLE_REFUSALS``.
        detail: App-owned copy naming the unsaved work or the busy holder.

    Returns:
        The error, with ``detail`` attached when it is text.
    """
    error = RecoveryRequired(code)
    if isinstance(detail, str):
        error.detail = detail
    return error


@contextmanager
def refusable_pause(cancel: threading.Event | None) -> Iterator[PauseWait | None]:
    """Let this app's refusal end a pause wait that ``cancel`` interrupts.

    Wrap the maintenance admission whose wait ``cancel`` interrupts. A
    published refusal sets ``cancel``; the interrupted wait then leaves as
    that refusal instead of ``AdmissionCancelled`` (or ``AdmissionTimeout``,
    should the deadline pass first). A user's own cancel or a timeout with no
    refusal recorded, and every other error, pass through unchanged.

    Args:
        cancel: The event the wrapped admission wait polls. Without one there
            is nothing to interrupt, and nothing is registered.

    Yields:
        The registered wait, or None.

    Raises:
        RecoveryRequired: ``needs_user_save_discard`` or ``speech_model_in_use``
            when the app refused while this wait was registered.
    """
    if cancel is None:
        yield None
        return
    wait = PauseWait(cancel)
    with _lock:
        _waits.add(wait)
    try:
        yield wait
    except (AdmissionCancelled, AdmissionTimeout, InterruptedError):
        if wait.code is None:
            raise
        raise refused_pause(wait.code, wait.detail) from None
    finally:
        with _lock:
            _waits.discard(wait)


def refuse_pause(code: str, detail: str | None) -> None:
    """End every registered wait with an actionable refusal; ignore any other.

    Called by the app's maintenance monitor on its event-loop thread.

    Args:
        code: The refusal the monitor recorded.
        detail: Its app-owned detail, or None.
    """
    if code not in ACTIONABLE_REFUSALS:
        return
    with _lock:
        waits = tuple(_waits)
    for wait in waits:
        if wait.code is None:
            # Recorded before the event is set: the woken wait reads it.
            wait.code, wait.detail = code, detail
        wait.cancel.set()
