#!/usr/bin/env python3
"""Regenerate Docs/User_Guide/images/console/approval-card.svg (task-32290).

Mounts the real ``ChatApprovalCard`` with the real app stylesheets and one
captured local file row, then exports the screenshot Rich/Textual produces,
without its cdnjs font URLs (TASK-38969).

Run it against the worktree holding the card you want pictured::

    PYTHONPATH=<worktree> .venv/bin/python scripts/regen_approval_card_svg.py \
        Docs/User_Guide/images/console/approval-card.svg
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from textual.app import ComposeResult

import tldw_chatbook.css.Themes.themes  # noqa: F401 - register theme variables for standalone capture

from scripts.capture_user_guide import write_guide_svg
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
from tldw_chatbook.Chat.approval_presentation import (
    capture_approval_view,
    profile_authority,
)
from tldw_chatbook.Utils.path_validation import validate_path
from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import ChatApprovalCard

#: This script's own location fixes the allowed root regardless of cwd --
#: the destination must stay under the repo's Docs/ tree (Qodo #2, task-32290).
_DOCS_ROOT = Path(__file__).resolve().parent.parent / "Docs"

CALL = {
    "llm_name": "fs_edit",
    "tool_name": "fs_edit",
    "server_key": "local:__local__",
    "server_label": "Local tools",
    "arguments": {
        "path": "src/settings.py",
        "old_string": "timeout = 15",
        "new_string": "timeout = 30",
    },
    "effects": ("mutates_local",),
    "rationale": "Give slow connections 30 seconds to respond.",
    "call_id": "call_1",
    "reason": "ask",
    "options": ("approve_once", "approve_session", "always_allow", "deny"),
}


class _CardApp(ConsolidatedCSSApp):
    TITLE = "tldw chatbook"
    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def compose(self) -> ComposeResult:
        yield ChatApprovalCard(id="chat-approval-card")


def main() -> int:
    """Render the approval card and write its screenshot to the requested path.

    Resolves ``sys.argv[1]`` and validates it stays under this repository's
    ``Docs/`` directory (via ``path_validation.validate_path``) before mounting
    the app and writing anything, so a traversal or out-of-tree destination is
    rejected instead of silently escaping the docs tree.

    Returns:
        Process exit status: ``0`` on success, ``1`` when the requested
        destination is outside the allowed ``Docs/`` root.
    """
    try:
        out = validate_path(sys.argv[1], _DOCS_ROOT)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    async def _run() -> None:
        app = _CardApp()
        async with app.run_test(size=(82, 19)) as pilot:
            card = app.query_one(ChatApprovalCard)
            card.display = True
            pending = MCPPendingCall(
                **CALL,
                presentation_authority=profile_authority(
                    "local", "Writer", "Chat scratch", "tool_name"
                ),
            )
            view = capture_approval_view(
                [pending],
                round_id="round-1",
                session_id="demo-chat",
                run_id="demo-run",
                revision=1,
            )
            card.set_batch(
                [CALL],
                timeout_seconds=0,
                round_id=view.round_id,
                view=view,
                presentation_revision=view.revision,
            )
            async with asyncio.timeout(10):
                while not card._information_ready:
                    await pilot.pause()
            card.focus_first_decision()
            await pilot.pause()
            write_guide_svg(out, app.export_screenshot())

    asyncio.run(_run())
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
