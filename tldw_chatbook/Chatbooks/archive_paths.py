"""Name-only checks for chatbook archive member names and manifest paths.

A chatbook is a ZIP someone else made, so its member names and the paths its
manifest and conversation files name are untrusted text. These predicates
decide by name alone, so a caller can refuse a path before any filesystem
call touches it (TASK-46458). Both use Windows rules on every platform: a
bundle is refused for the same names wherever it is opened.
"""

from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath

#: Windows device names (Microsoft's "Naming Files, Paths, and Namespaces"
#: list, ``COM0``/``LPT0`` and the superscript digits included). A component
#: names the device in any directory when the part before its first dot,
#: trailing spaces ignored, is one of these in any case: ``NUL``, ``con.json``,
#: ``COM1 .txt``. Writing to one sends the bytes to the device; reading
#: ``CON`` or ``CONIN$`` waits on console input.
_WINDOWS_DEVICE_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{port}{digit}" for port in ("COM", "LPT") for digit in "0123456789¹²³"}
)


def is_anchored_path(text: str) -> bool:
    r"""Return whether ``text`` names a root, a drive, a share or a device.

    The rule PR #4157 applies to a note's manifest path (``is_absolute()``,
    ``drive`` or ``root``), checked under Windows and POSIX rules. It catches
    ``//host/share`` and ``\\host\share`` (a UNC open sends the user's
    Windows credentials to that host), a server-only ``\\host``, the ``\\?\``
    and ``\\.\`` prefixes, a rooted ``/x`` or ``\x`` and a drive-relative
    ``D:x``, none of which ``is_absolute()`` alone refuses on every platform.
    """
    for flavour in (PureWindowsPath, PurePosixPath):
        path = flavour(text)
        if path.is_absolute() or path.drive or path.root:
            return True
    return False


def is_unsafe_member_component(part: str) -> bool:
    """Return whether one path component is not a plain Windows file name.

    Refused: any colon (``D:dir`` joins as a drive and leaves the extraction
    directory; ``a:b`` names a drive or an alternate data stream), a trailing
    dot or space (Windows drops them, so two member names can open one file),
    and a device name.
    """
    if ":" in part or part.endswith((".", " ")):
        return True
    return part.split(".", 1)[0].rstrip(" ").upper() in _WINDOWS_DEVICE_STEMS
