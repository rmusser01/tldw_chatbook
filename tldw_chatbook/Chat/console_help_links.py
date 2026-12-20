"""Help links that Console failure messages end with (TASK-47902).

Each one names the published copy of a short section in
``Docs/User_Guide/console/when-a-send-fails.md``. The wheel ships no
``Docs/``, so a link is the guide's URL anchored at the section, as
``Utils/launch_options.SECOND_MACHINE_URL`` does. In a transcript row the
URL renders as a link that opens in the browser.
``Tests/Chat/test_console_help_links.py`` resolves every anchor against the
page's real headings, so a renamed heading fails a test.

Constants only, no imports: callers import this lazily, so it stays off the
boot path.
"""

from __future__ import annotations

HELP_GUIDE = "Docs/User_Guide/console/when-a-send-fails.md"
_HELP_URL = f"https://github.com/rmusser01/tldw_chatbook/blob/main/{HELP_GUIDE}"

CONTEXT_HELP = f"Help: {_HELP_URL}#the-message-is-too-big-for-the-context-window"
AGENT_STOPPED_HELP = f"Help: {_HELP_URL}#an-agent-run-stopped-or-got-stuck"
FOLDER_HELP = f"Help: {_HELP_URL}#the-agent-cannot-use-your-folder"
STALL_HELP = f"Help: {_HELP_URL}#the-provider-stopped-sending"
