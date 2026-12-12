"""Host child for the ratatui Console view: the headless engine behind a channel.

The same engine as ``child_headless.py`` (``MobileChatService``, built the way
``Web_Server/serve.py`` builds it) in a private profile. Instead of reading
stdin it serves the one client that started it, over the loopback channel that
client opened (``HANDOFF_ADDR``, ``HANDOFF_TOKEN``).

Frames are framed as ``Canvas/control_protocol.py`` frames them: a 4-byte
big-endian length, then a JSON body. The message types are the spike's own;
that module's envelope checks, bounds and broker are not used here.

    client -> host   {"type": "send", "id": 1, "text": "..."}   {"type": "quit"}
    host -> client   hello, ready, receipt, then the engine's events as it
                     emits them: run_started, delta, message_done,
                     run_completed, run_failed

``--delta-interval`` sets how often the engine's delta pump scans the turn
(its own value is 0.5 s). It is a module constant, changed here for the run.

``--trace`` times a reply's text at each stage on its way through the host:
the HTTP library handing over a line, the tool-call fence gate taking it and
releasing it, and the delta sent to the client. It wraps two library methods
and the fence gate's ``feed``; it changes nothing they return. Use it for
times only: it adds work to every chunk.

Usage: python child_host.py --profile <dir> --provider-url http://127.0.0.1:<port>
"""

# Profile selection must precede imports that read Chatbook configuration.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import struct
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
parser.add_argument("--log", default=os.environ.get("HANDOFF_CHILD_LOG"))
parser.add_argument("--model", default="stub-model")
parser.add_argument("--delta-interval", type=float, default=None)
parser.add_argument("--trace", action="store_true")
parser.add_argument("--set", action="append", default=[], metavar="SECTION:KEY=JSON")
args = parser.parse_args()

ADDR = os.environ.get("HANDOFF_ADDR", "")
TOKEN = os.environ.get("HANDOFF_TOKEN", "")
MAX_FRAME_BYTES = 1024 * 1024
MAX_DRAFT_CHARS = 100_000
TERMINAL = {"run_completed", "run_failed"}
_log_lock = threading.Lock()


def log(**record: object) -> None:
    if not args.log:
        return
    record["t"] = time.time_ns()
    with _log_lock, open(args.log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def frame(message: dict) -> bytes:
    body = json.dumps(message, separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(body)) + body


async def read_frame(reader: asyncio.StreamReader) -> dict | None:
    """One frame, or None when the client has gone or sent something unusable."""
    try:
        size = struct.unpack(">I", await reader.readexactly(4))[0]
        if size > MAX_FRAME_BYTES:
            return None
        message = json.loads(await reader.readexactly(size))
    except (asyncio.IncompleteReadError, ConnectionError, ValueError):
        return None
    return message if isinstance(message, dict) else None


import private_profile

private_profile.enter(args.profile)
log(kind="start", pid=os.getpid(), app="host",
    main_thread=threading.main_thread().native_id)

# Importing the package admits startup (ADR-126), as the served entry does.
import tldw_chatbook.Web_Server  # noqa: F401

saved, sections = private_profile.save_settings(args.provider_url, args.model, args.set)
log(kind="config_saved", ok=saved, sections=sections)

from tldw_chatbook.Chat.console_capture_policy import runtime_capture_policy
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
from tldw_chatbook.Utils.paths import get_user_data_dir
from tldw_chatbook.Web_Server import mobile_service
from tldw_chatbook.Web_Server.mobile_service import (
    MobileChatService,
    MobileSendRefused,
    profile_config_snapshot,
)

if args.delta_interval is not None:
    mobile_service._POLL_INTERVAL_SECONDS = args.delta_interval

TRACE: dict[str, list] = {"http": [], "gate": [], "emit": [], "library": []}


def _content_chars(line: object) -> int | None:
    """Characters of reply text in one server-sent line, or None if it has no data."""
    text = line.decode("utf-8", "replace") if isinstance(line, bytes) else str(line)
    if not text.startswith("data:"):
        return None
    try:
        delta = json.loads(text[5:])["choices"][0].get("delta") or {}
        return len(delta.get("content") or "")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None


def _install_trace() -> None:
    import httpx
    import requests

    from tldw_chatbook.Agents.agent_stream import StreamGate

    def seen(library: str, line: object) -> None:
        chars = _content_chars(line)
        if chars is not None:
            TRACE["http"].append((time.time_ns(), chars))
            if library not in TRACE["library"]:
                TRACE["library"].append(library)

    httpx_lines = httpx.Response.aiter_lines

    async def aiter_lines(self):  # noqa: ANN001, ANN202 - the library's signature
        async for line in httpx_lines(self):
            seen("httpx", line)
            yield line

    httpx.Response.aiter_lines = aiter_lines
    requests_lines = requests.models.Response.iter_lines

    def iter_lines(self, *positional, **named):  # noqa: ANN001, ANN002, ANN003, ANN202
        for line in requests_lines(self, *positional, **named):
            seen("requests", line)
            yield line

    requests.models.Response.iter_lines = iter_lines
    gate_feed = StreamGate.feed

    def feed(self, chunk):  # noqa: ANN001, ANN202
        taken = time.time_ns()
        visible = gate_feed(self, chunk)
        TRACE["gate"].append((taken, len(chunk) if isinstance(chunk, str) else 0, len(visible)))
        return visible

    StreamGate.feed = feed


if args.trace:
    _install_trace()


async def main() -> int:
    host, _, port = ADDR.rpartition(":")
    reader, writer = await asyncio.open_connection(host, int(port))
    writer.get_extra_info("socket").setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sent = {"frames": 0, "bytes": 0}

    def emit(type_: str, **fields: object) -> None:
        data = frame({"v": 1, "type": type_, "t": time.time_ns(), **fields})
        sent["frames"] += 1
        sent["bytes"] += len(data)
        writer.write(data)

    emit("hello", token=TOKEN, pid=os.getpid(), app="host")
    await writer.drain()

    # The same construction as serve.py::_build_production_mobile_provider_gateway
    # and _get_mobile_service, without importing the web server module.
    gateway = ConsoleProviderGateway(
        config_provider=profile_config_snapshot,
        normalized_writes_enabled=lambda: runtime_capture_policy().normalized_writes_enabled,
    )
    service = MobileChatService(data_dir=get_user_data_dir() / "mobile", provider_gateway=gateway)
    session = await service.create_session(title="ratatui client")
    session_id = session["id"]
    turn = {"n": 0, "deltas": 0, "chars": 0}

    async def watch() -> None:
        async for event in service.events():
            wire = event.to_wire()
            emit(wire["type"], session_id=wire["session_id"], seq=wire["seq"],
                 payload=wire["payload"])
            await writer.drain()
            if event.type == "delta":
                turn["deltas"] += 1
                turn["chars"] += len(str(event.payload.get("text") or ""))
                if args.trace:
                    TRACE["emit"].append((time.time_ns(), int(event.payload.get("offset") or 0),
                                          len(str(event.payload.get("text") or ""))))
                continue
            log(kind="event", type=event.type, payload=event.payload)
            if event.type in TERMINAL and event.session_id == session_id:
                log(kind="turn_done", turn=turn["n"], delta_events=turn["deltas"],
                    delta_chars=turn["chars"])
                if args.trace:
                    log(kind="trace", turn=turn["n"], library=list(TRACE["library"]),
                        http=list(TRACE["http"]), gate=list(TRACE["gate"]),
                        emit=list(TRACE["emit"]))

    watcher = asyncio.create_task(watch())
    textual = sorted(name for name in sys.modules if name.split(".")[0] == "textual")
    log(kind="ready", session=session_id, modules=len(sys.modules),
        textual_modules=len(textual), textual_app_loaded="textual.app" in sys.modules,
        delta_interval=mobile_service._POLL_INTERVAL_SECONDS)
    emit("ready", session_id=session_id, delta_interval=mobile_service._POLL_INTERVAL_SECONDS)
    await writer.drain()

    while True:
        message = await read_frame(reader)
        if message is None or message.get("type") == "quit":
            break
        if message.get("type") != "send":
            continue
        # The host checks what the client sends; the client is not trusted to.
        text, command_id = message.get("text"), message.get("id")
        if (not isinstance(text, str) or not text.strip() or len(text) > MAX_DRAFT_CHARS
                or not isinstance(command_id, int)):
            emit("receipt", id=command_id if isinstance(command_id, int) else None, ok=False,
                 reason="refused: not a usable send command")
            await writer.drain()
            continue
        turn.update(n=turn["n"] + 1, deltas=0, chars=0)
        for marks in (TRACE["http"], TRACE["gate"], TRACE["emit"]):
            marks.clear()
        log(kind="send", turn=turn["n"], id=command_id)
        try:
            await service.send(session_id, text)
        except MobileSendRefused as error:
            emit("receipt", id=command_id, ok=False, reason=str(error))
        else:
            emit("receipt", id=command_id, ok=True)
        await writer.drain()

    messages = await service.session_messages(session_id)
    log(kind="messages", value=_brief(messages))
    watcher.cancel()
    await service.shutdown()
    log(kind="exit", frames_sent=sent["frames"], bytes_sent=sent["bytes"])
    writer.close()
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
