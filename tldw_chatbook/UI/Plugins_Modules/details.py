"""Compatibility re-export of literal Plugins detail formatters (canonicalized in ``Plugins/plugins_view_service.py``)."""

from tldw_chatbook.Plugins.plugins_view_service import (
    display_text,
    entry_details,
    installed_details,
    source_details,
)

__all__ = [
    "display_text",
    "entry_details",
    "installed_details",
    "source_details",
]
