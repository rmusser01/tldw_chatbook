"""Canonical JSON fixture exporter for the ADR-385 Console protocol surface.

Generates deterministic ``Canvas/control_protocol.py`` (v3) wire envelopes for
the ADR-244 + ADR-385 Q6 Console protocol shared by Python host tests and Rust
``shell-rs`` deserialization tests.

Run ``python -m tldw_chatbook.Chat.console_protocol_fixtures`` to regenerate
``Tests/fixtures/protocol/console/``.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    ControlMessage,
    decode_control_frame,
    encode_control_frame,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_remote_models import (
    ConsoleEventBuffer,
    ConsoleHostIdentity,
    ConsoleTarget,
)
from tldw_chatbook.Chat.console_remote_projection import ConsoleRemoteProjection
from tldw_chatbook.DB.console_command_receipts import ConsoleCommandReceipt

FIXTURE_REQUEST_DEADLINE_MS = 1_900_000_000_000

_FIXTURE_SERVER_EPOCH = "epoch-fixture-1"
_FIXTURE_CONSOLE_ID = "console-fixture-1"
_FIXTURE_SESSION_ID = "sess-fixture-1"
_FIXTURE_INCARNATION_ID = "inc-fixture-1"
_FIXTURE_TICKET_TOKEN = "ticket-fixture-token-0123456789abcdef"
_FIXTURE_COMMAND_ID = "cmd-fixture-1"
_FIXTURE_ISSUED_NS = 1_766_900_000_000_000_000
_FIXTURE_EXPIRES_NS = 1_766_900_300_000_000_000
_FIXTURE_UPDATED_AT = "2026-12-28T00:00:01+00:00"
# Prefix includes a multi-byte UTF-8 em-dash (8 Unicode scalar chars, 10 UTF-8 bytes)
# and the delta starts with a 4-byte emoji so char-vs-byte offset parity is pinned.
_FIXTURE_REPLY_PREFIX = "Hello — "
_FIXTURE_REPLY_DELTA = "🌍, world!"


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _envelope_dict(
    message_type: str,
    request_id: str,
    payload: dict[str, Any],
    *,
    deadline_ms: int | None = None,
) -> dict[str, Any]:
    msg = ControlMessage(
        CONTROL_PROTOCOL_VERSION,
        message_type,
        request_id,
        deadline_ms,
        payload,
    )
    decoded = decode_control_frame(encode_control_frame(msg)[4:])
    return {
        "version": decoded.version,
        "type": decoded.message_type,
        "request_id": decoded.request_id,
        "deadline_ms": decoded.deadline_ms,
        "payload": dict(decoded.payload),
    }


def _build_fixture_projection() -> tuple[ConsoleRemoteProjection, ConsoleTarget, str]:
    ids = iter(
        [
            uuid.UUID(f"00000000-0000-4000-8000-{idx:012d}")
            for idx in range(1, 20)
        ]
    )
    with patch(
        "tldw_chatbook.Chat.console_chat_store.uuid4",
        side_effect=lambda: next(ids),
    ):
        store = ConsoleChatStore()
        session = store.create_session(
            session_id=_FIXTURE_SESSION_ID,
            title="Fixture Chat",
        )
        session.incarnation_id = _FIXTURE_INCARNATION_ID

        user_msg = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="Hello from fixture",
        )
        user_msg.created_at = "2026-12-28T00:00:00+00:00"

        assistant_msg = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="",
        )
        assistant_msg.created_at = _FIXTURE_UPDATED_AT
        store.append_stream_chunk(assistant_msg.id, _FIXTURE_REPLY_PREFIX)

    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    controller = ConsoleChatController(store=store, provider_gateway=None)
    runtime = ConsoleRuntime(SimpleNamespace())  # type: ignore[arg-type]
    runtime._chat_store = store
    runtime._chat_controller = controller
    identity = ConsoleHostIdentity(
        server_epoch=_FIXTURE_SERVER_EPOCH,
        console_id=_FIXTURE_CONSOLE_ID,
    )
    projection = ConsoleRemoteProjection(runtime, identity, ConsoleEventBuffer())
    projection.attach_reply_append_stream()
    store.append_stream_chunk(assistant_msg.id, _FIXTURE_REPLY_DELTA)
    # Pin timestamps after streaming so regenerated fixtures are byte-deterministic.
    session.created_at = "2026-12-28T00:00:00+00:00"
    session.updated_at = _FIXTURE_UPDATED_AT
    target = ConsoleTarget(
        server_epoch=_FIXTURE_SERVER_EPOCH,
        console_id=_FIXTURE_CONSOLE_ID,
        session_id=session.id,
        incarnation_id=session.incarnation_id,
    )
    return projection, target, assistant_msg.id


def build_console_protocol_fixtures() -> dict[str, Any]:
    """Build all canonical Console protocol golden fixtures (positive & negative)."""
    projection, target, message_id = _build_fixture_projection()
    target_dict = {
        "server_epoch": target.server_epoch,
        "console_id": target.console_id,
        "session_id": target.session_id,
        "incarnation_id": target.incarnation_id,
    }
    snapshot = projection.snapshot(target, limit=50)
    snapshot["execution_admitted"] = True

    # Discovery snapshot (target=None) including both a live chat and a saved non-live chat
    # matching ConsoleRemoteProjection._discovery_rows() exactly.
    discovery_snapshot = projection.snapshot(None, limit=50)
    discovery_snapshot["execution_admitted"] = True
    discovery_snapshot["chats"].append(
        {
            "conversation_id": "conv-saved-1",
            "title": "Saved Conversation",
            "live": False,
            "scope_type": "global",
            "workspace_id": None,
            "workspace_name": None,
            "last_modified": None,
        }
    )

    # Saved-history message page matching ConsoleRemoteProjection._saved_snapshot().
    saved_page_snapshot = dict(
        snapshot,
        messages=[
            {
                "message_id": "saved-msg-1",
                "role": "assistant",
                "content": "Archived reply body",
                "offset": 0,
                "complete": True,
                "revision": 3,
                "session_id": target.session_id,
            }
        ],
    )

    prefix_chars = len(_FIXTURE_REPLY_PREFIX)
    prefix_sha = hashlib.sha256(_FIXTURE_REPLY_PREFIX.encode("utf-8")).hexdigest()
    tail = projection.read_reply_tail(
        target,
        message_id,
        after_offset=prefix_chars,
        max_chars=512,
        expected_prefix_sha256=prefix_sha,
    )
    tail_reset = projection.read_reply_tail(
        target,
        message_id,
        after_offset=prefix_chars,
        max_chars=512,
        expected_prefix_sha256="f" * 64,
    )
    events_batch = projection.subscribe(0)
    batch_dict = {
        "sequence": events_batch.sequence,
        "reset_required": events_batch.reset_required,
        "events": list(events_batch.events),
    }

    # Build receipt from real ConsoleCommandReceipt.public() + payload_fingerprint
    # (matching served_console_app.py:224-245 verbatim).
    receipt = ConsoleCommandReceipt(
        command_id=_FIXTURE_COMMAND_ID,
        server_epoch=_FIXTURE_SERVER_EPOCH,
        console_id=_FIXTURE_CONSOLE_ID,
        action="send",
        target=target,
        payload_fingerprint=hashlib.sha256(b'{"text":"Hello"}').hexdigest(),
        state="accepted",
        issued_ns=_FIXTURE_ISSUED_NS,
        expires_ns=_FIXTURE_EXPIRES_NS,
        native_id="turn-fixture-1",
        reason=None,
        updated_at=_FIXTURE_UPDATED_AT,
    )
    receipt_dict = dict(
        receipt.public(),
        payload_fingerprint=receipt.payload_fingerprint,
    )

    fixtures: dict[str, Any] = {
        "console_snapshot_request.json": _envelope_dict(
            "console.snapshot.request",
            "console-snap-1",
            {"request": {"target": target_dict, "limit": 50}},
            deadline_ms=FIXTURE_REQUEST_DEADLINE_MS,
        ),
        "console_snapshot_response.json": _envelope_dict(
            "console.snapshot.response",
            "console-snap-1",
            {"snapshot": snapshot},
        ),
        "console_snapshot_discovery_response.json": _envelope_dict(
            "console.snapshot.response",
            "console-snap-disc-1",
            {"snapshot": discovery_snapshot},
        ),
        "console_snapshot_saved_page_response.json": _envelope_dict(
            "console.snapshot.response",
            "console-snap-saved-1",
            {"snapshot": saved_page_snapshot},
        ),
        "console_reply_tail_request.json": _envelope_dict(
            "console.reply_tail.request",
            "console-tail-1",
            {
                "request": {
                    "target": target_dict,
                    "message_id": message_id,
                    "after_offset": prefix_chars,
                    "max_chars": 512,
                    "expected_prefix_sha256": prefix_sha,
                }
            },
            deadline_ms=FIXTURE_REQUEST_DEADLINE_MS,
        ),
        "console_reply_tail_response.json": _envelope_dict(
            "console.reply_tail.response",
            "console-tail-1",
            {"tail": tail},
        ),
        "console_reply_tail_reset_response.json": _envelope_dict(
            "console.reply_tail.response",
            "console-tail-2",
            {"tail": tail_reset},
        ),
        "console_events_request.json": _envelope_dict(
            "console.events.request",
            "console-events-1",
            {"request": {"operation": "read", "after_sequence": 0}},
            deadline_ms=FIXTURE_REQUEST_DEADLINE_MS,
        ),
        "console_events_response.json": _envelope_dict(
            "console.events.response",
            "console-events-1",
            {"batch": batch_dict},
        ),
        "console_ticket_request.json": _envelope_dict(
            "console.ticket.request",
            "console-ticket-1",
            {
                "request": {
                    "action": "send",
                    "target": target_dict,
                    "payload": {"text": "Hello"},
                }
            },
            deadline_ms=FIXTURE_REQUEST_DEADLINE_MS,
        ),
        "console_ticket_response.json": _envelope_dict(
            "console.ticket.response",
            "console-ticket-1",
            {
                "ticket": {
                    "token": _FIXTURE_TICKET_TOKEN,
                    "command_id": _FIXTURE_COMMAND_ID,
                }
            },
        ),
        "console_command_request.json": _envelope_dict(
            "console.command.request",
            "console-cmd-1",
            {
                "request": {
                    "ticket": _FIXTURE_TICKET_TOKEN,
                    "payload": {"text": "Hello"},
                }
            },
            deadline_ms=FIXTURE_REQUEST_DEADLINE_MS,
        ),
        "console_command_response.json": _envelope_dict(
            "console.command.response",
            "console-cmd-1",
            {"receipt": receipt_dict},
        ),
        "console_receipt_request.json": _envelope_dict(
            "console.receipt.request",
            "console-rcpt-1",
            {"request": {"command_id": _FIXTURE_COMMAND_ID}},
            deadline_ms=FIXTURE_REQUEST_DEADLINE_MS,
        ),
        "console_receipt_response.json": _envelope_dict(
            "console.receipt.response",
            "console-rcpt-1",
            {"receipt": receipt_dict},
        ),
        "console_receipt_null_response.json": _envelope_dict(
            "console.receipt.response",
            "console-rcpt-null-1",
            {"receipt": None},
        ),
        "console_changed_event.json": _envelope_dict(
            "console.changed",
            "console-evt-1",
            {"sequence": 1},
        ),
        "console_changed_reset_event.json": _envelope_dict(
            "console.changed",
            "console-evt-2",
            {"sequence": 2, "reset_required": True},
        ),
        "console_invalid_messages.json": {
            "cases": [
                {
                    "name": "reply_tail_missing_message_id",
                    "message_type": "console.reply_tail.request",
                    "payload": {"request": {"target": target_dict}},
                    "expected_error": "invalid_console_request",
                },
                {
                    "name": "reply_tail_negative_offset",
                    "message_type": "console.reply_tail.request",
                    "payload": {
                        "request": {
                            "target": target_dict,
                            "message_id": message_id,
                            "after_offset": -1,
                        }
                    },
                    "expected_error": "invalid_console_request",
                },
                {
                    "name": "reply_tail_null_after_offset",
                    "message_type": "console.reply_tail.request",
                    "payload": {
                        "request": {
                            "target": target_dict,
                            "message_id": message_id,
                            "after_offset": None,
                        }
                    },
                    "expected_error": "invalid_console_request",
                },
                {
                    "name": "reply_tail_null_max_chars",
                    "message_type": "console.reply_tail.request",
                    "payload": {
                        "request": {
                            "target": target_dict,
                            "message_id": message_id,
                            "max_chars": None,
                        }
                    },
                    "expected_error": "invalid_console_request",
                },
                {
                    "name": "reply_tail_max_chars_zero",
                    "message_type": "console.reply_tail.request",
                    "payload": {
                        "request": {
                            "target": target_dict,
                            "message_id": message_id,
                            "max_chars": 0,
                        }
                    },
                    "expected_error": "invalid_console_request",
                },
                {
                    "name": "reply_tail_max_chars_too_large",
                    "message_type": "console.reply_tail.request",
                    "payload": {
                        "request": {
                            "target": target_dict,
                            "message_id": message_id,
                            "max_chars": 8193,
                        }
                    },
                    "expected_error": "invalid_console_request",
                },
                {
                    "name": "reply_tail_bad_prefix_digest",
                    "message_type": "console.reply_tail.request",
                    "payload": {
                        "request": {
                            "target": target_dict,
                            "message_id": message_id,
                            "expected_prefix_sha256": "not-a-sha256",
                        }
                    },
                    "expected_error": "invalid_console_request",
                },
                {
                    "name": "reply_tail_non_hex_64_prefix_digest",
                    "message_type": "console.reply_tail.request",
                    "payload": {
                        "request": {
                            "target": target_dict,
                            "message_id": message_id,
                            "expected_prefix_sha256": "G" * 64,
                        }
                    },
                    "expected_error": "invalid_console_request",
                },
                {
                    "name": "reply_tail_unknown_field",
                    "message_type": "console.reply_tail.request",
                    "payload": {
                        "request": {
                            "target": target_dict,
                            "message_id": message_id,
                            "extra": True,
                        }
                    },
                    "expected_error": "invalid_console_request",
                },
                {
                    "name": "reply_tail_bad_target_dotdot",
                    "message_type": "console.reply_tail.request",
                    "payload": {
                        "request": {
                            "target": {**target_dict, "session_id": ".."},
                            "message_id": message_id,
                        }
                    },
                    "expected_error": "invalid_console_request",
                },
                {
                    "name": "snapshot_null_limit",
                    "message_type": "console.snapshot.request",
                    "payload": {"request": {"target": target_dict, "limit": None}},
                    "expected_error": "invalid_console_request",
                },
                {
                    "name": "console_changed_unknown_field",
                    "message_type": "console.changed",
                    "payload": {"sequence": 1, "content": "leaked"},
                    "expected_error": "unknown_payload_field",
                },
                {
                    "name": "console_changed_null_reset_required",
                    "message_type": "console.changed",
                    "payload": {"sequence": 1, "reset_required": None},
                    "expected_error": "invalid_payload_field",
                },
                {
                    "name": "console_changed_negative_sequence",
                    "message_type": "console.changed",
                    "payload": {"sequence": -1},
                    "expected_error": "invalid_payload_field",
                },
            ]
        },
    }
    return fixtures


def export_console_protocol_fixtures(output_dir: Path) -> list[Path]:
    """Write all canonical Console protocol JSON fixtures to ``output_dir`` (LF-only)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, data in sorted(build_console_protocol_fixtures().items()):
        path = output_dir / filename
        path.write_bytes(_canonical_json(data).encode("utf-8"))
        written.append(path)
    readme = output_dir / "README.md"
    readme.write_bytes(
        (
            "# Console Protocol Fixtures (ADR-385 Rule 4/5/8 & ADR-244)\n\n"
            "Canonical JSON fixtures shared by Python host tests "
            "(`Tests/Chat/test_console_q6_protocol.py`) and Rust `shell-rs` "
            "client tests (`shell-rs/tests/console_protocol_fixtures.rs`).\n\n"
            "## Serialization & Framing Notes\n\n"
            "- Every positive fixture is a complete `Canvas/control_protocol.py` (v3) "
            "`ControlMessage` envelope (`version`, `type`, `request_id`, `deadline_ms`, "
            "`payload`) encoded with canonical sorted keys and LF line endings.\n"
            "- Request fixtures carry `FIXTURE_REQUEST_DEADLINE_MS = 1900000000000`; "
            "responses and push events carry `deadline_ms: null`.\n"
            "- `console.changed` push events are strictly content-free (carrying only "
            "`sequence` and optional `reset_required`); clients fetch appended reply "
            "text via `console.reply_tail.request` -> `console.reply_tail.response`.\n"
            "- `after_offset`, `offset`, `max_chars`, and `total_chars` are counted in "
            "Unicode scalar values (Python `len(str)` / Rust `str::chars().count()`), "
            "not UTF-8 byte lengths; the Q6 fixtures include multi-byte UTF-8 text "
            "(`\"Hello — 🌍, world!\"`) to pin this boundary.\n\n"
            "## Regenerating\n\n"
            "```bash\n"
            "python -m tldw_chatbook.Chat.console_protocol_fixtures\n"
            "```\n"
        ).encode("utf-8")
    )
    written.append(readme)
    return written


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[2]
    export_console_protocol_fixtures(
        repo_root / "Tests" / "fixtures" / "protocol" / "console"
    )
