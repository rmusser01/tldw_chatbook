"""Help pointers that Console failure messages end with (TASK-47902).

Each one names a short section of
``Docs/User_Guide/console/when-a-send-fails.md`` by its heading, as a plain
label: "Help: User Guide ▸ When a send fails ▸ <section>". These messages
reach plain-text system rows, tooltips and Markdown rows alike, and a raw URL
is ~150 characters that only one of those makes clickable, so none is shown.
``Tests/Chat/test_console_help_links.py`` resolves every section against the
page's real headings, so a renamed heading fails a test.

Constants only, no imports: callers import this lazily, so it stays off the
boot path.
"""

from __future__ import annotations

HELP_GUIDE = "Docs/User_Guide/console/when-a-send-fails.md"
_PREFIX = "Help: User Guide ▸ When a send fails ▸ "

CONTEXT_SECTION = "The message is too big for the context window"
AGENT_STOPPED_SECTION = "An agent run stopped or got stuck"
FOLDER_SECTION = "The agent cannot use your folder"
STALL_SECTION = "The provider stopped sending"

CONTEXT_HELP = _PREFIX + CONTEXT_SECTION
AGENT_STOPPED_HELP = _PREFIX + AGENT_STOPPED_SECTION
FOLDER_HELP = _PREFIX + FOLDER_SECTION
STALL_HELP = _PREFIX + STALL_SECTION
