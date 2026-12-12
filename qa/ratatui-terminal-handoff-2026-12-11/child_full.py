"""Full-app child for the terminal-handoff spike: the real Chatbook app.

Runs ``TldwCli`` itself, through the app's own ``python -m tldw_chatbook.app``
entry, in a private profile, with the handoff mixin added on top. The only
settings written are the ones a user could set: setup marked complete, the
splash off, and the llama.cpp provider pointed at a loopback stand-in.

Usage: python child_full.py --profile <private profile dir> --provider-url http://127.0.0.1:<port>
"""

# Profile selection must precede imports that read Chatbook configuration.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SPIKE = Path(__file__).resolve().parent
REPO = SPIKE.parents[1]
sys.path.insert(0, str(REPO))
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

from tldw_chatbook.Utils import platform_files

PROFILE = args.profile.resolve()
HOME = PROFILE / "home"
CONFIG = PROFILE / "config" / "config.toml"
DATA = PROFILE / "data"
for folder in (PROFILE, HOME, CONFIG.parent, DATA):
    if not folder.exists():
        platform_files.os.mkdir(folder, 0o700)
os.environ.update(
    HOME=str(HOME),
    USERPROFILE=str(HOME),
    XDG_CONFIG_HOME=str(CONFIG.parent),
    XDG_DATA_HOME=str(DATA),
    TLDW_CONFIG_PATH=str(CONFIG),
    PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
    HANDOFF_WINRESIZE="0",  # the production driver adapter must do this itself
)
for name in ("XDG_CACHE_HOME", "XDG_STATE_HOME", "LLAMA_CPP_API_KEY"):
    os.environ.pop(name, None)

from handoff_child import GUARD, QUIT_MODE, HandoffMixin, log
from tldw_chatbook.Backup_Recovery import profile_paths

# Refuse to go on if any profile path still resolves outside the private
# profile (the same check Helper_Scripts/library_probe_sandbox.py makes).
for path in (
    Path.home(),
    profile_paths.effective_config_path(),
    profile_paths.default_config_path(),
    profile_paths.selected_default_base_data_dir(),
):
    if not path.resolve().is_relative_to(PROFILE):
        raise SystemExit(f"refusing to run: {path} is outside the private profile")

log(kind="start", guard=GUARD, quit_mode=QUIT_MODE, pid=os.getpid(), app="full")

# Importing the app admits startup (ADR-126) and loads configuration.
import tldw_chatbook.app as app_module
from tldw_chatbook import app_entry, config

config.load_cli_config_and_ensure_existence()
settings: dict[str, dict[str, object]] = {
    "first_run": {"setup_completed": True},
    "splash_screen": {"enabled": False},
    "api_settings.llama_cpp": {"api_url": args.provider_url, "model": args.model,
                               "streaming": True},
    "chat_defaults": {"provider": "llama_cpp", "model": args.model, "streaming": True},
}
for item in args.set:
    target, _, value = item.partition("=")
    section, _, key = target.rpartition(":")
    settings.setdefault(section, {})[key] = json.loads(value)
saved = config.save_settings_to_cli_config(settings)
log(kind="config_saved", ok=bool(saved), sections=sorted(settings))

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
