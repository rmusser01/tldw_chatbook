"""Name-level safety rules for untrusted chatbook bundle paths.

A chatbook's manifest is bundle text from whoever made the file. These
checks look at names only, so the importer can apply them before any
filesystem call: ``resolve()`` and ``is_file()`` open a handle to what they
are given, which for a Windows device name is the device (TASK-46457).
"""

from __future__ import annotations

# A manifest item id is bundle text with no length limit; status messages
# quote at most this much of it.
MAX_REPORTED_ITEM_ID_CHARS = 120

# Linux allows no longer path component: ``is_file()`` on a longer one raises
# ``ENAMETOOLONG`` quoting the full path, which names the profile directory.
MAX_NAME_BYTES = 255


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
