"""Name-level safety rules for untrusted chatbook bundle paths.

A chatbook's manifest is bundle text from whoever made the file. These
checks look at names only, so the importer can apply them before any
filesystem call: ``resolve()`` and ``is_file()`` open a handle to what they
are given, which for a Windows device name is the device (TASK-46457).
"""

from __future__ import annotations

import re

# A manifest item id is bundle text with no length limit; status messages
# quote at most this much of it.
MAX_REPORTED_ITEM_ID_CHARS = 120

# Linux allows no longer path component: ``is_file()`` on a longer one raises
# ``ENAMETOOLONG`` quoting the full path, which names the profile directory.
MAX_NAME_BYTES = 255

# Base names Windows maps to a device in any directory, whatever follows the
# first dot: ``NUL.json`` and ``CONIN$ .json`` are devices too.
WINDOWS_DEVICE_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {
        f"{port}{digit}"
        for port in ("COM", "LPT")
        for digit in "0123456789\u00b9\u00b2\u00b3"
    }
)


def bounded_item_id(item_id: object) -> str:
    """Return a manifest item id cut to a length a status message can quote.

    Args:
        item_id: The id as the manifest gave it (untrusted bundle text).

    Returns:
        The id, or its first characters followed by ``...``.
    """
    value = str(item_id)
    if len(value) <= MAX_REPORTED_ITEM_ID_CHARS:
        return value
    return value[: MAX_REPORTED_ITEM_ID_CHARS - 3] + "..."


def is_name_too_long(name: str) -> bool:
    """Return whether one path component is over ``MAX_NAME_BYTES`` in UTF-8.

    Args:
        name: One path component (untrusted bundle text).

    Returns:
        True when no Linux filesystem can hold the component.
    """
    return len(name.encode("utf-8", errors="surrogatepass")) > MAX_NAME_BYTES


def is_windows_device_name(name: str) -> bool:
    """Return whether Windows would open ``name`` as a device.

    Windows ignores trailing dots and spaces, then maps the part before the
    first ``.`` or ``:`` (trailing spaces dropped) to a device when it is a
    reserved name, in any case: ``nul``, ``NUL.json``, ``CON .json`` and
    ``CONIN$`` all name devices. ``validate_filename`` misses ``CONIN$``,
    ``CONOUT$``, ``COM0``, the superscript ports and a trailing space.

    Args:
        name: One path component.

    Returns:
        True when the component names a Windows device.
    """
    stem = re.split(r"[.:]", name.rstrip(". "), maxsplit=1)[0].rstrip(" ")
    return stem.upper() in WINDOWS_DEVICE_STEMS
