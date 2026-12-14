"""Name-only checks for chatbook archive member names and manifest paths.

A chatbook is a ZIP someone else made, so its member names and the paths its
manifest and conversation files name are untrusted text. These predicates
decide by name alone, so a caller can refuse a path before any filesystem
call touches it (TASK-46458). All of them use Windows rules on every
platform, so a bundle is judged by the same names wherever it is opened.
"""

from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath

#: Windows device names (Microsoft's "Naming Files, Paths, and Namespaces"
#: list, ``COM0``/``LPT0`` and the superscript digits included). Writing to
#: one sends the bytes to the device; reading ``CON`` or ``CONIN$`` waits on
#: console input.
_WINDOWS_DEVICE_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{port}{digit}" for port in ("COM", "LPT") for digit in "0123456789¹²³"}
)

#: Characters Windows refuses in a file name, as CPython 3.13's
#: ``ntpath.isreserved`` lists them, less the separators (a component never
#: holds one) and the control characters. ``:`` also joins as a drive
#: (``D:dir``) or names a stream.
_REFUSED_NAME_CHARACTERS = frozenset('<>:"|?*')
_CONTROL_CHARACTERS = frozenset(map(chr, range(32)))
#: Shown as ``?`` when a warning echoes bundle text: C0 and C1 controls,
#: DEL, the line and paragraph separators, and the bidi marks (U+061C
#: included) and overrides, which can make a path read as a different one.
_WARNING_UNSAFE_CHARACTERS = dict.fromkeys(
    [*range(32), *range(0x7F, 0xA0), 0x061C, 0x200E, 0x200F, 0x2028, 0x2029]
    + [*range(0x202A, 0x202F), *range(0x2066, 0x206A)],
    "?",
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


def is_windows_device_name(name: str) -> bool:
    """Return whether Windows opens a device for the file name ``name``.

    The rule: strip trailing dots and spaces, take the part before the first
    ``.`` or ``:``, strip trailing spaces again, and match in any case.
    ``NUL``, ``con.json``, ``COM1 .txt`` and ``aux:x`` all name a device, in
    any directory. PR #4160 carries an equivalent rule; the two are to be
    consolidated once both land.
    """
    stem = name.rstrip(". ")
    for separator in ".:":
        stem = stem.split(separator, 1)[0]
    return stem.rstrip(" ").upper() in _WINDOWS_DEVICE_STEMS


def is_refused_member_component(part: str) -> bool:
    """Return whether a member component makes the whole bundle unsafe.

    A reserved character (``D:dir`` leaves the extraction directory; ``a:b``
    names a drive or a stream; ``<>"|?*`` fail part way through extraction)
    or a trailing dot or space (Windows drops it, so two member names open
    one file). No exporter writes one: the chatbook creator strips
    ``<>:"/\\|?*`` and ends every file name with its extension.
    """
    return part.endswith((".", " ")) or not _REFUSED_NAME_CHARACTERS.isdisjoint(part)


def is_unwritable_member_component(part: str) -> bool:
    """Return whether Windows cannot write a member component as a file.

    A device name (writing ``Aux.md`` writes to the AUX device) or a control
    character. The chatbook creator wrote both from note titles before
    TASK-46458, so the importer leaves such a member out rather than refusing
    the bundle.
    """
    return is_windows_device_name(part) or not _CONTROL_CHARACTERS.isdisjoint(part)


def is_unsafe_member_component(part: str) -> bool:
    """Return whether one path component is not a plain Windows file name."""
    return is_refused_member_component(part) or is_unwritable_member_component(part)


def has_unsafe_component(text: str) -> bool:
    """Return whether a bundle-relative path has an unsafe component.

    Checked before a reader resolves or opens the path: ``resolve()`` and
    ``stat`` open a device-named path such as ``content/notes/CONIN$``.
    Extraction never writes such a member, so this refuses no file the bundle
    delivered. ``.`` and ``..`` are left to the caller's own checks.
    """
    return any(
        part not in {".", ".."} and is_unsafe_member_component(part)
        for part in PureWindowsPath(text).parts
    )


def is_past_member_limits(
    text: str, max_bytes: int, max_depth: int, max_component_bytes: int
) -> bool:
    """Return whether a bundle path is longer or deeper than a member may be.

    In UTF-8 (``surrogatepass``), as PR #4160 counts. Checked by name: on
    Linux ``is_file()`` raises ENAMETOOLONG past these, naming the profile.
    Components are split as Windows splits them (at a backslash and ``/``)
    and as POSIX does (at ``/`` only), so a backslash cannot hide a long one.
    """
    windows_parts = PureWindowsPath(text).parts
    return (
        len(text.encode("utf-8", "surrogatepass")) > max_bytes
        or len(windows_parts) > max_depth
        or any(
            len(part.encode("utf-8", "surrogatepass")) > max_component_bytes
            for part in (*windows_parts, *PurePosixPath(text).parts)
        )
    )


def bundle_text_for_warning(text: str, limit: int = 200) -> str:
    """Return bundle text fit to echo in a warning: neutralized and bounded."""
    shown = text.translate(_WARNING_UNSAFE_CHARACTERS)
    return shown if len(shown) <= limit else f"{shown[: limit - 3]}..."


def skipped_members_warning(names: list[str]) -> str:
    """Return the bounded warning naming the members extraction left out."""
    shown = bundle_text_for_warning(", ".join(names[:3]), limit=300)
    more = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return f"Skipped bundle file(s) with a reserved Windows name: {shown}{more}"
