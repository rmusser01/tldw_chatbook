"""Compatibility alias for core SQLite backup and restore adapters."""

import sys

from tldw_chatbook.Backup_Recovery import core_adapters as _implementation

sys.modules[__name__] = _implementation
