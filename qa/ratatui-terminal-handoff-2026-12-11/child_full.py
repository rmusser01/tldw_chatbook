"""Full-app child for the terminal-handoff spike: the real Chatbook app.

Runs ``TldwCli`` itself, through the app's own ``python -m tldw_chatbook.app``
entry, in a private profile, with the handoff mixin added on top. The only
settings written are the ones a user could set (see ``private_profile.py``).

Usage: python child_full.py --profile <private profile dir> --provider-url http://127.0.0.1:<port>
"""

# Profile selection must precede imports that read Chatbook configuration.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path

SPIKE = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE.parents[1]))  # the repository root
sys.path.insert(0, str(SPIKE))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--profile", type=Path, required=True)
parser.add_argument("--provider-url", required=True)
parser.add_argument("--model", default="stub-model")
parser.add_argument("--set", action="append", default=[], metavar="SECTION:KEY=JSON",
                    help="one more config value to save before the app starts")
args = parser.parse_args()
if os.environ.get("TERM") == "dumb":
    os.environ.pop("TERM")

import private_profile

private_profile.enter(args.profile)
os.environ["HANDOFF_WINRESIZE"] = "0"  # the production driver adapter must do this itself

from handoff_child import GUARD, QUIT_MODE, HandoffMixin, log

log(kind="start", guard=GUARD, quit_mode=QUIT_MODE, pid=os.getpid(), app="full",
    main_thread=threading.main_thread().native_id)

# Importing the app admits startup (ADR-126) and loads configuration.
import tldw_chatbook.app as app_module
from tldw_chatbook import app_entry

saved, sections = private_profile.save_settings(args.provider_url, args.model, args.set)
log(kind="config_saved", ok=saved, sections=sections)

from textual.binding import Binding


class HandoffTldwCli(HandoffMixin, app_module.TldwCli):
    BINDINGS = [Binding("ctrl+b", "to_shell", "Back to shell", priority=True)]

    def on_mount(self) -> None:
        # Textual also runs TldwCli.on_mount: handlers on every class run.
        self.set_interval(0.05, self.handoff_beat)
        self.handoff_start()


if __name__ == "__main__":
    app_entry.TldwCli = HandoffTldwCli
    sys.argv = [sys.argv[0], "--no-splash"]
    try:
        app_entry._run_module_main()
    finally:
        log(kind="exit")
