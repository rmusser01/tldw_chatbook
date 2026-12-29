#!/usr/bin/env python3
"""ADR-385 Rule 9 benchmark: Q6 event-on-append vs timer-poll reply delivery latency.

Measures end-to-end wall-clock latency from ``ConsoleChatStore.append_stream_chunk()``
to client receipt of the appended delta over the real loopback
``CanvasControlBroker`` + ``CanvasControlClient`` + ``ServedRelayPublisher`` +
``ConsoleRemoteProjection.read_reply_tail()`` path:

- **Q6 event-on-append arm:** ``ServedRelayPublisher`` with live
  ``attach_reply_append_stream()`` (immediate ``console.changed`` push ->
  ``console.reply_tail.request``).
- **Timer-poll baseline arm:** ``ServedRelayPublisher`` with reply-append stream
  disabled and ``poll_interval = 0.5 s`` (matching pre-Q6 ADR-244 cadence).

Prints a deterministic JSON summary (plus optional human table) so Rule 9
before/after evidence is reproducible on any named machine with zero profile I/O.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tldw_chatbook.Canvas.control_protocol import (
    CanvasControlBroker,
    CanvasControlClient,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore, ConsoleMessageRole
from tldw_chatbook.Chat.console_remote_models import (
    ConsoleEventBuffer,
    ConsoleHostIdentity,
    ConsoleTarget,
)
from tldw_chatbook.Chat.console_remote_projection import ConsoleRemoteProjection
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Web_Server.served_console_app import _handle_served_control_request
from tldw_chatbook.Web_Server.served_relay_publisher import ServedRelayPublisher


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


async def _measure_arm(
    *,
    q6_event_on_append: bool,
    chunks: int,
    chunk_interval_ms: float,
    timer_poll_interval_s: float,
) -> dict[str, Any]:
    store = ConsoleChatStore()
    session = store.create_session(title="Q6 Latency Bench")
    store.active_session_id = session.id
    controller = ConsoleChatController(store=store, provider_gateway=None)
    runtime = ConsoleRuntime(SimpleNamespace())  # type: ignore[arg-type]
    runtime._chat_store = store
    runtime._chat_controller = controller

    snapshot_id = "f" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    try:
        child_id = "bench-q6" if q6_event_on_append else "bench-timer"
        launch = broker.issue_child(child_id)

        fake_app = SimpleNamespace(
            console_runtime=runtime,
            served_canvas_control=None,
            served_canvas_handler=None,
        )

        async def _handler(req):
            return await _handle_served_control_request(fake_app, req)

        client = CanvasControlClient(
            launch.environment,
            runtime_snapshot_id=snapshot_id,
            handler=_handler,
        )
        await client.start()
        try:
            await broker.wait_connected(child_id, timeout=5.0)
            fake_app.served_canvas_control = client
            identity = ConsoleHostIdentity.model_validate(client.host_identity)
            events = ConsoleEventBuffer(limit=128)
            projection = ConsoleRemoteProjection(runtime, identity, events)
            runtime._remote_projection = projection

            if not q6_event_on_append:
                # Baseline arm: disable Q6 event-on-append subscription to measure timer-only polling.
                projection.attach_reply_append_stream = lambda loop=None: False  # type: ignore[method-assign]

            publisher = ServedRelayPublisher(
                client, poll_interval=timer_poll_interval_s
            )
            publisher.attach(projection_source=lambda: projection)
            try:
                # Allow initial attach/poll to settle before timing chunks.
                await asyncio.sleep(0.03)
                # Drain any initial baseline console.changed event.
                while True:
                    try:
                        await broker.next_event(child_id, timeout=0.02)
                    except Exception:
                        break

                msg = store.append_message(
                    session.id, role=ConsoleMessageRole.ASSISTANT, content=""
                )
                target = ConsoleTarget(
                    server_epoch=identity.server_epoch,
                    console_id=identity.console_id,
                    session_id=session.id,
                    incarnation_id=session.incarnation_id,
                ).model_dump(exclude_none=True)

                latencies_ms: list[float] = []
                offset = 0
                prefix_sha: str | None = None

                for idx in range(chunks):
                    token = f"w{idx} "
                    t0 = time.perf_counter()
                    store.append_stream_chunk(msg.id, token)

                    # Wait for `console.changed` push then fetch delta via `console.reply_tail.request`.
                    evt = await broker.next_event(child_id, timeout=5.0)
                    assert evt.message_type == "console.changed"
                    req_body: dict[str, Any] = {
                        "target": target,
                        "message_id": msg.id,
                        "after_offset": offset,
                        "max_chars": 2048,
                    }
                    if prefix_sha is not None:
                        req_body["expected_prefix_sha256"] = prefix_sha
                    resp = await broker.request(
                        child_id,
                        "console.reply_tail.request",
                        {"request": req_body},
                        timeout=5.0,
                    )
                    tail = resp.payload["tail"]
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    assert tail["delta"] == token
                    offset += len(tail["delta"])
                    prefix_sha = tail["prefix_sha256"]
                    latencies_ms.append(elapsed_ms)

                    if chunk_interval_ms > 0:
                        await asyncio.sleep(chunk_interval_ms / 1000.0)

                return {
                    "arm": "q6_event_on_append" if q6_event_on_append else "timer_poll_baseline",
                    "chunks": chunks,
                    "poll_interval_s": timer_poll_interval_s,
                    "median_ms": round(statistics.median(latencies_ms), 2),
                    "p95_ms": round(_percentile(latencies_ms, 95), 2),
                    "max_ms": round(max(latencies_ms), 2),
                    "min_ms": round(min(latencies_ms), 2),
                }
            finally:
                await publisher.aclose()
                projection.close()
        finally:
            await client.aclose()
    finally:
        await broker.aclose()


async def run_benchmark(
    *,
    chunks: int = 10,
    chunk_interval_ms: float = 10.0,
    timer_poll_interval_s: float = 0.25,
) -> dict[str, Any]:
    q6 = await _measure_arm(
        q6_event_on_append=True,
        chunks=chunks,
        chunk_interval_ms=chunk_interval_ms,
        timer_poll_interval_s=timer_poll_interval_s,
    )
    timer = await _measure_arm(
        q6_event_on_append=False,
        chunks=chunks,
        chunk_interval_ms=chunk_interval_ms,
        timer_poll_interval_s=timer_poll_interval_s,
    )
    speedup = round(timer["median_ms"] / max(q6["median_ms"], 0.01), 1)
    return {
        "machine": platform.node() or platform.platform(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "q6_event_on_append": q6,
        "timer_poll_baseline": timer,
        "median_speedup_x": speedup,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure ADR-385 Rule 9 / Q6 reply-append delivery latency."
    )
    parser.add_argument("--chunks", type=int, default=10, help="Number of streamed chunks per arm.")
    parser.add_argument(
        "--chunk-interval-ms",
        type=float,
        default=10.0,
        help="Delay between chunks in milliseconds.",
    )
    parser.add_argument(
        "--timer-poll-s",
        type=float,
        default=0.25,
        help="Timer poll interval (seconds) for the baseline arm.",
    )
    args = parser.parse_args(argv)
    result = asyncio.run(
        run_benchmark(
            chunks=max(1, args.chunks),
            chunk_interval_ms=max(0.0, args.chunk_interval_ms),
            timer_poll_interval_s=max(0.05, args.timer_poll_s),
        )
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
