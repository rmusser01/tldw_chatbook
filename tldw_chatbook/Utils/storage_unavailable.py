"""Reason codes and user copy for a feature whose database was refused at start.

TASK-47540: a bound (restored) profile may refuse subscriptions_db_path or
scheduled_tasks_db_path (database section) at start. The app starts
without that feature; this module names the refusal and the way back.
"""

from __future__ import annotations

from pathlib import Path

_MISSING = ("missing_parent", "missing_directory")
_OUTSIDE = "storage_scope_not_enrolled"
_WHERE = "Settings > Expert > Advanced Config, under the database section,"


class StorageUnavailableError(RuntimeError):
    """A runtime action needs a store that was refused at start; str() is the copy."""


def is_storage_refusal(exc: BaseException) -> bool:
    """Whether ``exc`` is a profile's refusal of a database (not a fault).

    Deliberately broad: any ``RecoveryRequired`` or ``PrivatePathError`` makes
    the store unusable for this run, whatever its reason code, so every one is
    reported as unavailable rather than as a crash.
    """
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Utils.private_paths import PrivatePathError

    return isinstance(exc, (RecoveryRequired, PrivatePathError))


def storage_refusal_reason(exc: BaseException) -> str:
    """Bounded reason code for a refused database open (never a path).

    Args:
        exc: The exception the database constructor raised.

    Returns:
        ``RecoveryRequired``'s code, a ``PrivatePathError``'s
        ``status[:reason]``, else the exception class name.
    """
    result = getattr(exc, "result", None)
    if result is not None and hasattr(result, "status"):
        status = getattr(result.status, "value", str(result.status))
        return f"{status}:{result.reason}" if result.reason else status
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

    return str(exc) if isinstance(exc, RecoveryRequired) else type(exc).__name__


def storage_unavailable_copy(
    feature: str, key: str, reason: str, db_path: Path | str | None
) -> str:
    """Plain-words explanation and way back for one refused store.

    Args:
        feature: ``"Watchlists"`` or ``"Schedules"``.
        key: The database-section setting, e.g. ``subscriptions_db_path``.
        reason: A code from ``storage_refusal_reason``.
        db_path: The configured database file (its folder is named).

    Returns:
        Plain text containing a path: show it with markup off.
    """
    if reason == _OUTSIDE:
        why = (
            f"{feature} is unavailable: its database is outside the folders this "
            "restored profile may use."
        )
        back = (
            f"To get {feature} back, set {key} in {_WHERE} to a file in an existing "
            "folder inside this profile's folder, then restart."
        )
    elif reason.rsplit(":", 1)[-1] in _MISSING:
        folder = Path(db_path).parent if db_path else "its folder"
        why = f"{feature} is unavailable: the folder for its database does not exist ({folder})."
        back = (
            f"To get {feature} back, create that folder, or set {key} in {_WHERE} "
            "to a file in an existing folder, then restart."
        )
    else:
        why = f"{feature} is unavailable: its database could not be opened ({reason})."
        back = (
            f"The file may be damaged or unreadable. To get {feature} back, restore it from a "
            f"backup, or set {key} in {_WHERE} to another file in an existing "
            "folder, then restart."
        )
    return f"{why} {back}"
