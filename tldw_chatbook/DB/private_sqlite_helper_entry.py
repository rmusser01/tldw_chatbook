"""Exec entry: python -I -S <installed absolute file>; no application startup."""

import os
import sys
from errno import EBADF


#: Upper limit for the existing fallback on platforms whose launcher has
#: already closed inherited descriptors.
_FALLBACK_DESCRIPTOR_LIMIT = 65536


def _close_inherited_descriptors() -> None:
    """Close every descriptor this process inherited across exec.

    On macOS the launcher spawns this entry with ``posix_spawn``
    (TASK-33620.15.55), which, unlike the earlier ``close_fds=True`` fork, keeps
    every inheritable parent descriptor open across exec. Python and SQLite open
    their descriptors close-on-exec, so normally this finds only descriptors the
    app itself inherited from its own launcher. Either way the helper then works
    with exactly its three pipes, as before. Only an inheritable descriptor can
    have crossed exec, so a close-on-exec one (anything this process opened) is
    never touched.

    Raises:
        SystemExit: macOS descriptor cleanup could not be verified, or a
            launcher with native descriptor closing has no bounded fallback.
    """
    macos = sys.platform == "darwin"
    directory = "/dev/fd" if macos else "/proc/self/fd"
    try:
        candidates = [int(name) for name in os.listdir(directory) if name.isdecimal()]
    except OSError:
        if macos:
            # A resource limit does not establish which descriptors are open.
            raise SystemExit(1) from None
        try:
            limit = os.sysconf("SC_OPEN_MAX")
        except (OSError, ValueError, OverflowError):
            limit = -1
        if not 3 <= limit <= _FALLBACK_DESCRIPTOR_LIMIT:
            raise SystemExit(1) from None
        candidates = range(3, limit)
    for descriptor in candidates:
        if descriptor <= 2:
            continue
        try:
            if os.get_inheritable(descriptor):
                os.close(descriptor)
        except OSError as error:
            if macos and error.errno != EBADF:
                raise SystemExit(1) from None
            # The listing may include its own descriptor, which is closed now.


if __name__ == "__main__":
    try:
        _close_inherited_descriptors()
    except BaseException:  # noqa: BLE001 - never emit a private startup traceback
        raise SystemExit(1) from None

# Imported only after the inherited-descriptor close above.
import time
from pathlib import Path
from types import ModuleType

#: Pauses between attempts to import the helper's own code (TASK-45990).
_IMPORT_RETRY_PAUSES = (0.05, 0.1, 0.2, 0.4, 0.8)


def _import_run():
    """Import the helper's serving loop, waiting out a refused read.

    On macOS a read under a protected folder such as ``~/Documents`` is now
    and then refused for a moment (``Operation not permitted``), and the
    import system remembers a refused directory listing as an empty one, so a
    single refusal would fail this and every later import of the process.
    Each failed attempt drops those cached listings and waits a little longer
    before the next. The helper has not read its request yet, and the parent's
    budget bounds the whole wait; the last attempt's failure propagates.

    The listings go by clearing ``sys.path_importer_cache``, which imports
    nothing. ``importlib.invalidate_caches()`` would load ``importlib.metadata``
    and with it ``tempfile`` and about 110 other modules this helper
    must not load, and an import failing inside this handler would end the
    retries early.
    """
    for pause in _IMPORT_RETRY_PAUSES:
        try:
            from tldw_chatbook.DB.private_sqlite_helper import run
        except (ImportError, OSError):
            sys.path_importer_cache.clear()
            time.sleep(pause)
        else:
            return run
    from tldw_chatbook.DB.private_sqlite_helper import run

    return run


def main() -> int:
    """Bootstrap only the fixed installed package namespaces, without __init__."""
    if not sys.flags.isolated or not sys.flags.no_site or len(sys.argv) != 1:
        return 1
    # Required launch-only metadata. Never adopt a parent discovered after
    # interpreter startup: a subreaper may already have inherited this child.
    parent_metadata = os.environ.pop("_TLDW_PRIVATE_SQLITE_PARENT_PID", None)
    if (
        parent_metadata is None
        or not 1 <= len(parent_metadata) <= 20
        or not parent_metadata.isascii()
        or not parent_metadata.isdecimal()
        or parent_metadata.startswith("0")
    ):
        return 1
    parent_pid = int(parent_metadata)
    if os.getppid() != parent_pid:
        return 1
    entry = Path(__file__).resolve(strict=True)
    package = entry.parent.parent
    if (
        entry.name != "private_sqlite_helper_entry.py"
        or entry.parent.name != "DB"
        or package.name != "tldw_chatbook"
    ):
        return 1
    for name, directory in (
        ("tldw_chatbook", package),
        ("tldw_chatbook.DB", package / "DB"),
        ("tldw_chatbook.Utils", package / "Utils"),
        ("tldw_chatbook.TTS", package / "TTS"),
        ("tldw_chatbook.TTS.migrations", package / "TTS" / "migrations"),
    ):
        namespace = ModuleType(name)
        namespace.__path__ = [str(directory)]
        namespace.__package__ = name
        sys.modules[name] = namespace
    return _import_run()(parent_pid)


if __name__ == "__main__":
    try:
        result = main()
    except BaseException:  # noqa: BLE001 - never emit a private startup traceback
        result = 1
    # 0 or 1 only: the parent reads 2 as "the interpreter never opened this
    # file" and starts the helper again (TASK-46140).
    raise SystemExit(result)
