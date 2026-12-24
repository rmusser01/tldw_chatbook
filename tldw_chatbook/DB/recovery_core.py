"""Compatibility alias for core SQLite backup and restore adapters."""

import sys
from typing import TYPE_CHECKING

from tldw_chatbook.Backup_Recovery import core_adapters as _implementation

if TYPE_CHECKING:
    core_adapters = _implementation.core_adapters

sys.modules[__name__] = _implementation
