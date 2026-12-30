"""Portable attachment metadata shared by Console, history projections and sync."""

import unicodedata

from tldw_chatbook.Utils.path_validation import is_windows_device_name


def portable_name(name: object) -> bool:
    """Accept an unnamed legacy attachment or a filename portable on all peers."""
    return name is None or (
        isinstance(name, str)
        and 0 < len(name) <= 255
        and bool(name.strip())
        and not name.endswith((".", " "))
        and not is_windows_device_name(name)
        and not any(
            ch in '/\\<>:"|?*' or unicodedata.category(ch).startswith("C")
            for ch in name
        )
    )


def is_raster_image(mime_type: str | None) -> bool:
    """SVG originals stay downloadable documents; the native image picker rasterizes them."""
    return bool(
        mime_type and mime_type.startswith("image/") and mime_type != "image/svg+xml"
    )
