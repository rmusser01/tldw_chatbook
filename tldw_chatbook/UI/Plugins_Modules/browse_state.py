"""Compatibility re-export of Plugins browse state (canonicalized in ``Plugins/plugins_view_service.py``)."""

from tldw_chatbook.Plugins.plugins_view_service import (
    PluginBrowseState,
    accept_response,
)

__all__ = ["PluginBrowseState", "accept_response"]
