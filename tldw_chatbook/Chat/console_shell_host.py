"""Opt-in standalone Console shell host for ADR-385 Step 3 loopback.

Serves ``console.snapshot``, ``console.reply_tail`` (Q6), ``console.events``,
``console.ticket``, ``console.command``, and ``console.receipt`` over
:class:`LogsShellHostBridge` using the real ``ConsoleChatStore``,
``ConsoleChatController``, ``ConsoleRuntime``, ``ConsoleRemoteProjection``,
``ConsoleRemoteCommands``, ``ConsoleRemoteReceipts``, and
``ConsoleCommandReceiptRepository`` (in-memory SQLite in ``--seed-demo`` mode,
zero profile I/O, zero Textual ``App`` instantiation).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import os
import sqlite3
import sys
from collections.abc import Iterator, Mapping
from types import SimpleNamespace
from typing import Any

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    ControlMessage,
    ControlProtocolError,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore, ConsoleMessageRole
from tldw_chatbook.Chat.console_remote_commands import ConsoleRemoteCommands
from tldw_chatbook.Chat.console_remote_models import (
    ConsoleEventBuffer,
    ConsoleHostIdentity,
    ConsoleTarget,
)
from tldw_chatbook.Chat.console_remote_projection import ConsoleRemoteProjection
from tldw_chatbook.Chat.console_remote_receipts import (
    ConsoleRemoteReceipts,
    ExpiredConsoleCommand,
)
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.DB.console_command_receipts import (
    COMMAND_RECEIPT_MIGRATION,
    ConsoleCommandReceiptRepository,
)
from tldw_chatbook.Logs.shell_host_bridge import (
    LogsShellHostBridge,
    _build_demo_logs_service,
)


class _InMemoryReceiptsDB:
    """Minimal ``AgentRunsDB`` connection/transaction adapter over ``sqlite3(':memory:')``."""

    def __init__(self) -> None:
        self._conn = sqlite3.connect(":memory:", isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self.transaction(immediate=True) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)"
            )
            for statement in COMMAND_RECEIPT_MIGRATION:
                conn.execute(statement)

    @contextlib.contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        yield self._conn

    @contextlib.contextmanager
    def transaction(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        self._conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
        try:
            yield self._conn
        except BaseException:
            self._conn.rollback()
            raise
        else:
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class _DemoConsoleCommands(ConsoleRemoteCommands):
    """In-memory demo command executor for zero-profile loopback tests.

    Validates host identity, session incarnation, and all five native
    ``expected_revisions`` via the real ``ConsoleRemoteCommands`` checks, then
    appends the user prompt and streams a deterministic UTF-8 reply in chunks
    so Q6 ``console.changed`` + ``console.reply_tail`` are exercised end to end.
    """

    def __init__(
        self,
        runtime: ConsoleRuntime,
        host_identity: ConsoleHostIdentity,
    ) -> None:
        super().__init__(runtime, host_identity)
        self._stream_tasks: set[asyncio.Task[None]] = set()

    async def send(
        self,
        target: ConsoleTarget,
        text: str,
        command_id: str,
        *,
        expected_revisions: dict[str, int],
    ) -> str:
        store, _controller, session = self._resolve(target)
        if target.handle_id is not None or target.round_id is not None:
            raise ValueError("Send requires a chat target.")
        self._revisions(session, expected_revisions)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Send text must be a non-empty string.")
        store.append_message(session.id, role=ConsoleMessageRole.USER, content=text)
        reply = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content=""
        )
        store.append_stream_chunk(reply.id, "Echo — ")

        async def _stream_reply() -> None:
            for chunk in (f"{text} ", "🌍 [ok]"):
                await asyncio.sleep(0.05)
                store.append_stream_chunk(reply.id, chunk)
            store.finish_stream_message(reply.id)

        task = asyncio.create_task(_stream_reply())
        self._stream_tasks.add(task)
        task.add_done_callback(self._stream_tasks.discard)
        return command_id

    async def aclose(self) -> None:
        pending = list(self._stream_tasks)
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._stream_tasks.clear()


class DemoConsoleHost:
    """In-memory ADR-244 + ADR-385 Q6 Console authority wired for loopback testing."""

    def __init__(
        self,
        host_identity: ConsoleHostIdentity,
        *,
        seed_demo: bool = True,
    ) -> None:
        self.host_identity = host_identity
        self.store = ConsoleChatStore()
        self.session = self.store.create_session(title="Live Console Chat")
        self.store.active_session_id = self.session.id
        self.controller = ConsoleChatController(
            store=self.store, provider_gateway=None
        )
        self.runtime = ConsoleRuntime(SimpleNamespace())  # type: ignore[arg-type]
        self.runtime._chat_store = self.store
        self.runtime._chat_controller = self.controller
        self.events = ConsoleEventBuffer(limit=128)
        self.projection = ConsoleRemoteProjection(
            self.runtime, host_identity, self.events
        )
        self.runtime._remote_projection = self.projection
        self._db = _InMemoryReceiptsDB()
        self._repo = ConsoleCommandReceiptRepository(self._db)  # type: ignore[arg-type]
        self.commands = _DemoConsoleCommands(self.runtime, host_identity)
        self.receipts = ConsoleRemoteReceipts(
            self.commands, self._repo, host_identity
        )
        self.runtime._remote_receipts = self.receipts
        self.seed_message_id: str | None = None
        if seed_demo:
            self.store.append_message(
                self.session.id,
                role=ConsoleMessageRole.USER,
                content="Hello from demo seed",
            )
            assistant_msg = self.store.append_message(
                self.session.id,
                role=ConsoleMessageRole.ASSISTANT,
                content="",
            )
            self.store.append_stream_chunk(assistant_msg.id, "Initial — ")
            self.seed_message_id = assistant_msg.id

    async def handle_control_message(self, request: ControlMessage) -> ControlMessage:
        """Dispatch ``console.*`` RPCs with the exact wire contract of ``served_console_app``."""
        reply_type = request.message_type.removesuffix(".request") + ".response"

        def reply(payload: dict[str, Any]) -> ControlMessage:
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                reply_type,
                request.request_id,
                None,
                payload,
            )

        data = request.payload.get("request")
        if not isinstance(data, Mapping):
            raise ControlProtocolError("invalid_console_request")

        try:
            if request.message_type == "console.snapshot.request":
                if set(data) - {"target", "cursor", "limit", "receipt_cursor"}:
                    raise ValueError("Unexpected snapshot fields.")
                target = (
                    ConsoleTarget.model_validate(data["target"])
                    if data.get("target") is not None
                    else None
                )
                snapshot = self.projection.snapshot(
                    target,
                    cursor=data.get("cursor"),
                    limit=data.get("limit", 50),
                    receipt_cursor=data.get("receipt_cursor"),
                )
                snapshot["execution_admitted"] = True
                return reply({"snapshot": snapshot})

            if request.message_type == "console.reply_tail.request":
                allowed = {
                    "target",
                    "message_id",
                    "after_offset",
                    "max_chars",
                    "expected_prefix_sha256",
                }
                if set(data) - allowed or not {"target", "message_id"} <= set(data):
                    raise ValueError("Unexpected reply tail fields.")
                target = ConsoleTarget.model_validate(data["target"])
                tail_kwargs: dict[str, Any] = {}
                for field in ("after_offset", "max_chars", "expected_prefix_sha256"):
                    if field in data:
                        tail_kwargs[field] = data[field]
                tail = self.projection.read_reply_tail(
                    target, data["message_id"], **tail_kwargs
                )
                return reply({"tail": tail})

            if request.message_type == "console.events.request":
                def _serialize_batch(after_sequence: int) -> dict[str, Any]:
                    ev_batch = self.projection.subscribe(after_sequence)
                    return {
                        "sequence": ev_batch.sequence,
                        "reset_required": ev_batch.reset_required,
                        "events": list(ev_batch.events),
                    }

                operation = data.get("operation", "read")
                if operation == "read" and set(data) <= {"operation", "after_sequence"}:
                    return reply(
                        {"batch": _serialize_batch(data.get("after_sequence", 0))}
                    )
                if operation in {"register", "disconnect"} and set(data) == {
                    "operation",
                    "client_id",
                }:
                    method = (
                        self.projection.register_client
                        if operation == "register"
                        else self.projection.disconnect_client
                    )
                    method(data["client_id"])
                elif operation == "acknowledge" and set(data) == {
                    "operation",
                    "sequence",
                }:
                    self.projection.acknowledge_snapshot(data["sequence"])
                elif operation == "answerable" and set(data) == {
                    "operation",
                    "client_id",
                    "target",
                    "answerable",
                }:
                    self.projection.set_answerable(
                        data["client_id"],
                        ConsoleTarget.model_validate(data["target"]),
                        answerable=data["answerable"],
                    )
                else:
                    raise ValueError("Invalid Console subscription operation.")
                return reply(
                    {"batch": _serialize_batch(self.projection.events.sequence)}
                )

            if request.message_type == "console.ticket.request":
                if set(data) != {"action", "target", "payload"} or not isinstance(
                    data["payload"], dict
                ):
                    raise ValueError("Unexpected ticket fields.")
                target_raw = data["target"]
                if not isinstance(target_raw, Mapping):
                    raise ValueError("Invalid target.")
                parsed_target: ConsoleHostIdentity | ConsoleTarget = (
                    ConsoleTarget.model_validate(target_raw)
                    if "session_id" in target_raw
                    else ConsoleHostIdentity.model_validate(target_raw)
                )
                ticket = self.receipts.issue(
                    data["action"], parsed_target, dict(data["payload"])
                )
                return reply(
                    {
                        "ticket": {
                            "token": ticket.token,
                            "command_id": ticket.command_id,
                        }
                    }
                )

            if request.message_type == "console.command.request":
                if set(data) != {"ticket", "payload"} or not isinstance(
                    data["payload"], dict
                ):
                    raise ValueError("Unexpected command fields.")
                receipt = await self.receipts.submit(
                    data["ticket"], dict(data["payload"])
                )
                return reply(
                    {
                        "receipt": dict(
                            receipt.public(),
                            payload_fingerprint=receipt.payload_fingerprint,
                        )
                    }
                )

            if request.message_type == "console.receipt.request":
                if set(data) != {"command_id"} or not isinstance(
                    data["command_id"], str
                ):
                    raise ValueError("Unexpected receipt fields.")
                receipt = self.receipts.query(data["command_id"])
                return reply(
                    {
                        "receipt": (
                            dict(
                                receipt.public(),
                                payload_fingerprint=receipt.payload_fingerprint,
                            )
                            if receipt is not None
                            else None
                        )
                    }
                )

            raise ControlProtocolError("authority_unavailable")
        except ExpiredConsoleCommand as error:
            raise ControlProtocolError("command_expired") from error
        except (ValueError, TypeError, KeyError) as error:
            raise ControlProtocolError("invalid_console_request") from error
        except (RuntimeError, PermissionError) as error:
            raise ControlProtocolError("authority_unavailable") from error

    async def aclose(self) -> None:
        self.projection.close()
        self.events.close()
        await self.commands.aclose()
        self._db.close()


async def _run_standalone_console_host(
    *,
    seed_demo: bool,
    emit_after_ms: int | None,
) -> int:
    logs_service, _records = _build_demo_logs_service()
    snapshot_id = hashlib.sha256(
        f"console-shell-host-{os.getpid()}".encode("utf-8")
    ).hexdigest()

    host_holder: dict[str, DemoConsoleHost] = {}

    async def _console_handler(request: ControlMessage) -> ControlMessage:
        host = host_holder.get("host")
        if host is None:
            raise ControlProtocolError("authority_unavailable")
        return await host.handle_control_message(request)

    bridge = LogsShellHostBridge.from_environment(
        os.environ,
        logs_service=logs_service,
        runtime_snapshot_id=snapshot_id,
        console_handler=_console_handler,
    )
    if bridge is None:
        print(
            "console_shell_host requires CHATBOOK_CANVAS_CONTROL_* environment variables.",
            file=sys.stderr,
        )
        return 2

    await bridge.start()
    host: DemoConsoleHost | None = None
    publisher: Any | None = None
    emitter_task: asyncio.Task[None] | None = None
    try:
        raw_identity = bridge.client.host_identity
        if raw_identity is None:
            return 1
        identity = ConsoleHostIdentity.model_validate(raw_identity)
        host = DemoConsoleHost(identity, seed_demo=seed_demo)
        host_holder["host"] = host

        # Wire immediate Q6 event-on-append -> coalesced `console.changed` push via
        # the real ServedRelayPublisher over `bridge.client`.
        from tldw_chatbook.Web_Server.served_relay_publisher import ServedRelayPublisher

        publisher = ServedRelayPublisher(bridge.client, poll_interval=0.5)
        publisher.attach(projection_source=lambda: host.projection)

        if emit_after_ms is not None and emit_after_ms >= 0 and host.seed_message_id:

            async def _emit_later() -> None:
                assert host is not None and host.seed_message_id is not None
                await asyncio.sleep(emit_after_ms / 1000.0)
                host.store.append_stream_chunk(host.seed_message_id, "🌍 live tail!")
                host.store.finish_stream_message(host.seed_message_id)

            emitter_task = asyncio.create_task(_emit_later())

        await bridge.wait_until_done()
    finally:
        if emitter_task is not None and not emitter_task.done():
            emitter_task.cancel()
            await asyncio.gather(emitter_task, return_exceptions=True)
        if publisher is not None:
            await publisher.aclose()
        if host is not None:
            await host.aclose()
        await bridge.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tldw_chatbook.Chat.console_shell_host",
        description="Run the opt-in ADR-385 Step 3 Console host bridge for tldw-shell.",
    )
    parser.add_argument(
        "--seed-demo",
        action="store_true",
        help="Seed deterministic in-memory sample Console chat (zero profile I/O).",
    )
    parser.add_argument(
        "--emit-after-ms",
        type=int,
        default=None,
        help="Optional test hook: append a live UTF-8 stream chunk after N milliseconds.",
    )
    args = parser.parse_args(argv)
    try:
        return asyncio.run(
            _run_standalone_console_host(
                seed_demo=bool(args.seed_demo),
                emit_after_ms=args.emit_after_ms,
            )
        )
    except ControlProtocolError as err:
        print(f"console host bridge protocol error: {err.code}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
