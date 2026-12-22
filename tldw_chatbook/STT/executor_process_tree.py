"""Contain one local worker generation and all of its descendants."""

from __future__ import annotations

import sys as _sys

from tldw_chatbook.Utils import process_tree as _canonical

_sys.modules[__name__] = _canonical
