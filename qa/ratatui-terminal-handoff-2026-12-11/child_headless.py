"""Headless child: the app's own Console engine with no Textual application.

Builds ``MobileChatService`` the way ``Web_Server/serve.py`` does for the
mobile companion (the real controller, store, agent bridge and provider
gateway), in a private profile, and runs turns on command. It answers the
question "what does a turn cost when no terminal UI exists at all".

Commands arrive one per line on stdin: ``send <text>``, ``quit``.
Events go to the JSON-lines file named by ``--log``.

Usage: python child_headless.py --profile <dir> --provider-url http://127.0.0.1:<port> --log <file>
"""

# Profile selection must precede imports that read Chatbook configuration.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path

SPIKE = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE.parents[1]))  # the repository root
sys.path.insert(0, str(SPIKE))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--profile", type=Path, required=True)
parser.add_argument("--provider-url", required=True)
parser.add_argument("--log", required=True)
parser.add_argument("--model", default="stub-model")
parser.add_argument("--set", action="append", default=[], metavar="SECTION:KEY=JSON")
args = parser.parse_args()

_log_lock = threading.Lock()


def log(**record: object) -> None:
    record["t"] = time.time_ns()
    with _log_lock, open(args.log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


import private_profile

private_profile.enter(args.profile)
log(kind="start", pid=os.getpid(), app="headless",
    main_thread=threading.main_thread().native_id)

# Importing the package admits startup (ADR-126), as the served entry does.
import tldw_chatbook.Web_Server  # noqa: F401

saved, sections = private_profile.save_settings(args.provider_url, args.model, args.set)
log(kind="config_saved", ok=saved, sections=sections)

from tldw_chatbook.Chat.console_capture_policy import runtime_capture_policy
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
from tldw_chatbook.Utils.paths import get_user_data_dir
from tldw_chatbook.Web_Server.mobile_service import MobileChatService, profile_config_snapshot

TERMINAL = {"run_completed", "run_failed"}


def _stdin_lines(loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[str]) -> None:
    for line in sys.stdin:
        loop.call_soon_threadsafe(queue.put_nowait, line.rstrip("\r\n"))
    loop.call_soon_threadsafe(queue.put_nowait, "quit")


async def main() -> int:
    # The same construction as serve.py::_build_production_mobile_provider_gateway
    # and _get_mobile_service, without importing the web server module.
    gateway = ConsoleProviderGateway(
        config_provider=profile_config_snapshot,
        normalized_writes_enabled=lambda: runtime_capture_policy().normalized_writes_enabled,
    )
    service = MobileChatService(data_dir=get_user_data_dir() / "mobile", provider_gateway=gateway)
    session = await service.create_session(title="floor")
    session_id = session["id"]
    finished = asyncio.Event()
    deltas = {"count": 0, "chars": 0}

    async def watch() -> None:
        async for event in service.events():
            if event.type == "delta":
                deltas["count"] += 1
                deltas["chars"] += len(str(event.payload.get("text") or ""))
                continue
            log(kind="event", type=event.type, payload=event.payload)
            if event.type in TERMINAL and event.session_id == session_id:
                finished.set()

    watcher = asyncio.create_task(watch())
    commands: asyncio.Queue[str] = asyncio.Queue()
    threading.Thread(target=_stdin_lines, args=(asyncio.get_running_loop(), commands),
                     daemon=True).start()
    textual = sorted(name for name in sys.modules if name.split(".")[0] == "textual")
    log(kind="ready", session=session_id, modules=len(sys.modules),
        textual_modules=len(textual), textual_app_loaded="textual.app" in sys.modules)
    turn = 0
    while True:
        command = await commands.get()
        if command == "quit":
            break
        if command.startswith("send "):
            turn += 1
            finished.clear()
            deltas.update(count=0, chars=0)
            log(kind="send", turn=turn)
            await service.send(session_id, command[5:])
            await finished.wait()
            log(kind="turn_done", turn=turn, delta_events=deltas["count"],
                delta_chars=deltas["chars"])
    messages = await service.session_messages(session_id)
    log(kind="messages", value=_brief(messages))
    watcher.cancel()
    await service.shutdown()
    log(kind="exit")
    return 0


def _brief(messages: object) -> object:
    """Roles and lengths only: enough to check the reply arrived whole."""
    rows = messages.get("messages") if isinstance(messages, dict) else messages
    out = []
    for row in rows or []:
        text = str(row.get("content") or row.get("text") or "") if isinstance(row, dict) else ""
        out.append({"role": row.get("role") if isinstance(row, dict) else None,
                    "chars": len(text), "tail": text[-24:]})
    return out


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
