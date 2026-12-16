"""Before its first show the host writes nothing to the terminal (ADR-385 Q8).

Import this before anything that may write. It points Python's ``sys.stdout``
and ``sys.stderr`` at the file the shell named in ``HANDOFF_START_LOG``, so
start log lines, warnings and a traceback go there and not to the terminal.
``sys.__stdout__`` and ``sys.__stdin__`` stay the console: Textual uses them
once it is shown.

This covers what goes through Python's two streams. A library or a child
process that writes to the console's handles itself is not covered.
"""

from __future__ import annotations

import os
import sys

PATH = os.environ.get("HANDOFF_START_LOG") or ""
FILE = None
if PATH:
    # Open for as long as the process lives.
    FILE = open(PATH, "a", encoding="utf-8", errors="replace", buffering=1)  # noqa: SIM115
    sys.stdout = sys.stderr = FILE
