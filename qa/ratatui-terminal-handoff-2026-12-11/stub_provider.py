"""A loopback stand-in for a llama.cpp server, for the live-turn runs.

It answers the OpenAI-compatible chat endpoint with a paced stream and logs
every request, so the driver can count what reached the provider and when.

    python stub_provider.py --log <jsonl> --port-file <file> [--tokens 400] [--interval 0.05]

``--chunked`` streams with ``Transfer-Encoding: chunked``, one HTTP chunk per
event. Without it the stream has no length and ends when the connection
closes, which is how every run before the trace was made; a client that reads
such a body in fixed-size pieces gets the words late and in groups.
``--nodelay`` sets TCP_NODELAY on each connection. ``--log-chunks`` adds each
word's send time to the ``done`` record.

Modes, chosen per request from the conversation it receives:
    text   stream ``--tokens`` words, one per ``--interval`` seconds, then a sentinel
           (12 words when the user's message contains ``[short]``)
    tool   when ``--tool-name`` is set and the last message is the user's:
           stream one call to that tool; after its result arrives, stream text

Nothing here leaves the machine: it binds 127.0.0.1 only.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SENTINEL = "STREAM-END-7F3A"
_log_lock = threading.Lock()
ARGS: argparse.Namespace


def log(**record: object) -> None:
    record["t"] = time.time_ns()
    with _log_lock, open(ARGS.log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def chunk(delta: dict, finish: str | None = None) -> bytes:
    body = {
        "id": "chatcmpl-stub",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": ARGS.model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(body)}\n\n".encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: object) -> None:  # silence the default stderr log
        return

    def _json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802 - http.server's name
        log(kind="get", path=self.path)
        if self.path.startswith("/v1/models") or self.path.startswith("/models"):
            self._json(200, {"object": "list",
                             "data": [{"id": ARGS.model, "object": "model", "owned_by": "stub"}]})
        elif self.path.startswith("/props"):
            # A llama.cpp server whose chat template can call tools says so here;
            # the app offers native tools only when both flags are true.
            self._json(200, {"default_generation_settings": {"n_ctx": 32768},
                             "model_path": f"{ARGS.model}.gguf", "total_slots": 1,
                             "chat_template_caps": {"supports_tools": True,
                                                    "supports_tool_calls": True}})
        elif self.path.startswith("/health"):
            self._json(200, {"status": "ok"})
        else:
            self._json(404, {"error": {"message": "not found", "type": "not_found"}})

    def do_POST(self) -> None:  # noqa: N802 - http.server's name
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {}
        messages = body.get("messages") or []
        tools = [tool.get("function", {}).get("name") for tool in body.get("tools") or []]
        last_role = messages[-1].get("role") if messages else None
        has_tool_result = any(message.get("role") == "tool" for message in messages)
        last_user = next((message.get("content") for message in reversed(messages)
                          if message.get("role") == "user"), "")
        short = has_tool_result or "[short]" in str(last_user)
        request_no = self.server.next_request()  # type: ignore[attr-defined]
        log(kind="post", path=self.path, n=request_no, stream=bool(body.get("stream")),
            messages=len(messages), last_role=last_role, tools=tools,
            has_tool_result=has_tool_result, model=body.get("model"), bytes=length)
        if "chat/completions" not in self.path:
            self._json(404, {"error": {"message": "not found", "type": "not_found"}})
            return
        wants_tool = bool(ARGS.tool_name) and ARGS.tool_name in tools and not has_tool_result
        if not body.get("stream"):
            text = f"non-streamed reply {SENTINEL}-{request_no}"
            self._json(200, {"id": "chatcmpl-stub", "object": "chat.completion", "model": ARGS.model,
                             "choices": [{"index": 0, "finish_reason": "stop",
                                          "message": {"role": "assistant", "content": text}}],
                             "usage": {"prompt_tokens": 1, "completion_tokens": 3,
                                       "total_tokens": 4}})
            log(kind="done", n=request_no, mode="plain")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        if ARGS.chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Connection", "close")
        self.end_headers()
        try:
            self._event(chunk({"role": "assistant", "content": ""}))
            self.wfile.flush()
            if wants_tool:
                self._stream_tool_call(request_no)
            else:
                self._stream_text(request_no, short=short)
            self._event(b"data: [DONE]\n\n")
            if ARGS.chunked:
                self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionError) as error:
            log(kind="client_gone", n=request_no, error=type(error).__name__)
        self.close_connection = True

    def _event(self, data: bytes) -> None:
        """Write one server-sent event, as its own HTTP chunk when chunking."""
        if ARGS.chunked:
            data = f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n"
        self.wfile.write(data)

    def _stream_text(self, request_no: int, short: bool) -> None:
        count = 12 if short else ARGS.tokens
        log(kind="first_chunk", n=request_no, mode="text", tokens=count)
        sent: list[int] = []
        for index in range(count):
            sent.append(time.time_ns())
            self._event(chunk({"content": f"w{index} "}))
            self.wfile.flush()
            if index % 20 == 0:
                log(kind="progress", n=request_no, sent=index + 1)
            time.sleep(ARGS.interval)
        # The request number makes each reply's last line unique on screen.
        self._event(chunk({"content": f"\n\n{SENTINEL}-{request_no}"}))
        self._event(chunk({}, finish="stop"))
        self.wfile.flush()
        extra = {"chunk_t": sent} if ARGS.log_chunks else {}
        log(kind="done", n=request_no, mode="text", tokens=count, **extra)

    def _stream_tool_call(self, request_no: int) -> None:
        if ARGS.tool_delay:
            time.sleep(ARGS.tool_delay)  # time for the driver to leave the app first
        log(kind="first_chunk", n=request_no, mode="tool", tool=ARGS.tool_name)
        call = {"index": 0, "id": "call_stub_1", "type": "function",
                "function": {"name": ARGS.tool_name, "arguments": ARGS.tool_args}}
        self._event(chunk({"tool_calls": [call]}))
        self._event(chunk({}, finish="tool_calls"))
        self.wfile.flush()
        log(kind="done", n=request_no, mode="tool")


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._count = 0
        self._count_lock = threading.Lock()

    def next_request(self) -> int:
        with self._count_lock:
            self._count += 1
            return self._count


def main() -> int:
    global ARGS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True)
    parser.add_argument("--port-file", required=True)
    parser.add_argument("--model", default="stub-model")
    parser.add_argument("--tokens", type=int, default=400)
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--tool-name", default="")
    parser.add_argument("--tool-args", default="{}")
    parser.add_argument("--tool-delay", type=float, default=0.0)
    parser.add_argument("--nodelay", action="store_true")
    parser.add_argument("--chunked", action="store_true")
    parser.add_argument("--log-chunks", action="store_true")
    ARGS = parser.parse_args()
    Handler.disable_nagle_algorithm = ARGS.nodelay  # read by socketserver's setup()
    server = Server(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    with open(ARGS.port_file, "w", encoding="utf-8") as handle:
        handle.write(str(port))
    log(kind="listening", port=port, nodelay=ARGS.nodelay, chunked=ARGS.chunked)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
