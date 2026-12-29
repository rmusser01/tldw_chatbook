"""Bounded, inert Console reads over the retained native owners (ADR-244)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import re
import threading
from typing import TYPE_CHECKING

from tldw_chatbook.Chat.console_remote_models import ConsoleEventBatch

from .console_remote_commands import REVISION_FIELDS, ConsoleRemoteCommands
from .console_remote_models import ConsoleHostIdentity, ConsoleTarget

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_remote_models import ConsoleEventBuffer

    from .console_runtime import ConsoleRuntime

PAGE_BYTES = 64 * 1024
LATEST_MESSAGE_BYTES = 8 * 1024
LATEST_MESSAGE_CHARS = 2000
MAX_CLIENTS = 64


def _encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True).encode("utf-8")


class ConsoleRemoteProjection:
    """Project native state without constructing an engine or changing selection."""

    def __init__(
        self,
        runtime: ConsoleRuntime,
        host_identity: ConsoleHostIdentity,
        events: ConsoleEventBuffer,
    ) -> None:
        self.runtime = runtime
        self.host_identity = host_identity
        self.events = events
        self._commands = ConsoleRemoteCommands(runtime, host_identity)
        self._last_change_token = None
        self._captured_boundary = None
        self._clients: set[str] = set()
        self._answerable_clients: dict[ConsoleTarget, set[str]] = {}
        self._workspace_name_cache_key: tuple[int, object] | None = None
        self._workspace_name_cache: dict[str, str | None] = {}
        self._reply_append_lock = threading.Lock()
        self._reply_append_store: object | None = None
        self._reply_append_unsub: object | None = None
        self._reply_append_loop: asyncio.AbstractEventLoop | None = None
        self._reply_append_thread_id: int | None = None
        self._pending_reply_appends: set[tuple[str, str]] = set()
        self._reply_append_drain_scheduled = False

    def _require_target(self, target: ConsoleTarget):
        store, controller, session = self._commands._resolve(target)
        if (
            target.turn_id is not None
            and controller._current_control_turn_id(session.id) != target.turn_id
        ):
            raise ValueError("Console target turn changed.")
        if target.round_id is not None:
            if target.handle_id is not None or not any(
                row["round_id"] == target.round_id and row["run_id"] == target.run_id
                for row in controller._interrupt_host.remote_rounds(session.id)
            ):
                raise ValueError("Console target decision changed.")
        elif target.handle_id is not None:
            bridge = self.runtime.agent_bridge
            if (
                bridge is None
                or not session.persisted_conversation_id
                or not target.run_id
                or not any(
                    handle.handle_id == target.handle_id
                    and handle.run_id == target.run_id
                    for handle in bridge.fleet_snapshot(
                        session.persisted_conversation_id
                    )
                )
            ):
                raise ValueError("Console target worker changed.")
        elif (
            target.run_id is not None
            and controller._current_primary_run_id(session.id) != target.run_id
        ):
            raise ValueError("Console target run changed.")
        return store, controller, session

    def register_client(self, client_id: str) -> None:
        """Register a parent-issued authenticated live subscription, never a device row."""
        from .console_turn_preparation import _validate_identifier

        _validate_identifier(client_id, "subscription ID")
        if client_id not in self._clients and len(self._clients) >= MAX_CLIENTS:
            raise ValueError("Console subscription capacity reached.")
        self._clients.add(client_id)

    def disconnect_client(self, client_id: str) -> None:
        """Release only this live subscription's exact rendered-round claims."""
        self._clients.discard(client_id)
        for target, clients in tuple(self._answerable_clients.items()):
            clients.discard(client_id)
            if not clients:
                self._answerable_clients.pop(target)
                self._publish_round_answerability(target, False)

    def close(self) -> None:
        """Retire projection claims without cancelling native work."""
        self.detach_reply_append_stream()
        for client_id in tuple(self._clients):
            self.disconnect_client(client_id)

    def attach_reply_append_stream(
        self, loop: asyncio.AbstractEventLoop | None = None
    ) -> bool:
        """Subscribe to live reply stream appends for immediate content-free invalidations (ADR-385 Q6).

        Handles lazy store creation and store replacement (re-attaching when
        ``runtime.chat_store`` changes). Off-loop chunks from worker threads are
        coalesced and marshaled back onto the serving ``loop`` so
        ``ConsoleEventBuffer`` and ``asyncio.Event`` are never mutated off-loop.
        """
        store = self.runtime.chat_store
        if store is None or not hasattr(store, "_stream_chunk_observers"):
            return False
        if self._reply_append_unsub is not None and self._reply_append_store is store:
            return True
        if self._reply_append_unsub is not None:
            self.detach_reply_append_stream()
        if loop is None:
            with contextlib.suppress(RuntimeError):
                loop = asyncio.get_running_loop()
        with self._reply_append_lock:
            self._reply_append_loop = loop
            self._reply_append_thread_id = threading.get_ident()
            self._reply_append_store = store

        from .console_setup_probe_observer import subscribe_all_stream_chunks

        def _on_chunk(session_id: str | None, message_id: str, _chunk: str) -> None:
            if not session_id or not message_id:
                return
            self.notify_reply_appended(session_id, message_id)

        self._reply_append_unsub = subscribe_all_stream_chunks(store, _on_chunk)
        return True

    def detach_reply_append_stream(self) -> None:
        """Unsubscribe from live reply stream appends."""
        unsub = self._reply_append_unsub
        self._reply_append_unsub = None
        with self._reply_append_lock:
            self._reply_append_store = None
            self._reply_append_loop = None
            self._reply_append_thread_id = None
            self._pending_reply_appends.clear()
            self._reply_append_drain_scheduled = False
        if callable(unsub):
            with contextlib.suppress(Exception):
                unsub()

    def notify_reply_appended(self, session_id: str, message_id: str) -> int | None:
        """Publish an immediate content-free ``console.changed`` event on reply text append (ADR-385 Q6).

        Never includes message content in the event payload; clients fetch the
        appended text via :meth:`read_reply_tail`. Coalesces bursts from worker
        threads before marshaling onto the serving loop and never mutates
        ``ConsoleEventBuffer`` from a non-serving thread.
        """
        if self.runtime._disposed or self.events.closed:
            return None
        with self._reply_append_lock:
            loop = self._reply_append_loop
            owner_thread = self._reply_append_thread_id
        if loop is not None:
            if loop.is_closed():
                return None
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is not loop:
                with self._reply_append_lock:
                    self._pending_reply_appends.add((session_id, message_id))
                    should_schedule = not self._reply_append_drain_scheduled
                    if should_schedule:
                        self._reply_append_drain_scheduled = True
                if should_schedule:
                    try:
                        loop.call_soon_threadsafe(self._drain_pending_reply_appends)
                    except RuntimeError:
                        with self._reply_append_lock:
                            self._reply_append_drain_scheduled = False
                            self._pending_reply_appends.clear()
                return None
            return self._publish_reply_append_on_loop(session_id, message_id)

        # No serving event loop captured: only publish synchronously on the
        # owning thread to protect ConsoleEventBuffer / asyncio.Event.
        if owner_thread is not None and threading.get_ident() != owner_thread:
            return None
        return self._publish_reply_append_on_loop(session_id, message_id)

    def _drain_pending_reply_appends(self) -> None:
        with self._reply_append_lock:
            pending = tuple(self._pending_reply_appends)
            self._pending_reply_appends.clear()
            self._reply_append_drain_scheduled = False
        for session_id, message_id in pending:
            self._publish_reply_append_on_loop(session_id, message_id)

    def _publish_reply_append_on_loop(
        self, session_id: str, message_id: str
    ) -> int | None:
        if self.runtime._disposed or self.events.closed:
            return None
        self._last_change_token = None
        sequence = self.events.publish_coalesced(
            "console.changed",
            {
                "reason": "reply_append",
                "session_id": session_id,
                "message_id": message_id,
            },
            coalesce_key=("reply_append", session_id, message_id),
        )
        self.events.note_changed(sequence)
        return sequence

    def read_reply_tail(
        self,
        target: ConsoleTarget,
        message_id: str,
        *,
        after_offset: int = 0,
        max_chars: int = LATEST_MESSAGE_CHARS,
        expected_prefix_sha256: str | None = None,
    ) -> dict:
        """Target-checked bounded tail read for a live streaming reply (ADR-385 Rule 4 & 8 Q6).

        Captures ``events.sequence`` before reading, scans newest-first (``O(1)``
        for active tail replies), verifies ``expected_prefix_sha256`` so equal-or-longer
        in-place body replacements signal ``reset_required=True``, and re-verifies
        both target and message quarantine state after encoding.
        """
        if self.runtime._disposed:
            raise RuntimeError("Console owner is shutting down.")
        if type(after_offset) is not int or after_offset < 0:
            raise ValueError("Invalid reply tail offset.")
        if type(max_chars) is not int or not 1 <= max_chars <= 8192:
            raise ValueError("Reply tail max_chars must be between 1 and 8192.")
        if expected_prefix_sha256 is not None and (
            not isinstance(expected_prefix_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected_prefix_sha256) is None
        ):
            raise ValueError("Invalid reply tail prefix digest.")
        from tldw_chatbook.Canvas.limits import validate_opaque_identifier

        validate_opaque_identifier(message_id, field_name="message ID")

        store, _controller, session = self._require_target(target)
        # Capture sequence BEFORE reading store (matching snapshot() boundary semantics).
        pre_sequence = self.events.sequence
        iter_newest = getattr(store, "iter_read_only_messages_newest_first", None)
        messages_iter = (
            iter_newest(session.id)
            if callable(iter_newest)
            else reversed(store.read_only_messages_for_session(session.id))
        )
        matched = next(
            (
                msg
                for msg in messages_iter
                if msg.id == message_id
                and msg.role in {"user", "assistant", "tool"}
                and not msg.generation_projection_quarantined
            ),
            None,
        )
        if matched is None:
            raise ValueError("Console target message changed.")

        content = matched.content or ""
        total_chars = len(content)
        reset_required = after_offset > total_chars
        if (
            not reset_required
            and after_offset > 0
            and expected_prefix_sha256 is not None
        ):
            actual_prefix = hashlib.sha256(
                content[:after_offset].encode("utf-8")
            ).hexdigest()
            if actual_prefix != expected_prefix_sha256:
                reset_required = True
        effective_offset = 0 if reset_required else after_offset
        remaining = content[effective_offset : effective_offset + max_chars]

        base = {
            **self.host_identity.model_dump(),
            "session_id": session.id,
            "incarnation_id": session.incarnation_id,
            "message_id": matched.id,
            "role": matched.role,
            "status": matched.status,
            "offset": effective_offset,
            "total_chars": total_chars,
            "delta": "",
            "has_more": False,
            "reset_required": reset_required,
            "prefix_sha256": "0" * 64,
            "sequence": pre_sequence,
        }
        low, high = 0, len(remaining)
        while low < high:
            length = (low + high + 1) // 2
            candidate = dict(
                base,
                delta=remaining[:length],
                has_more=(effective_offset + length) < total_chars,
            )
            if len(_encoded(candidate)) <= LATEST_MESSAGE_BYTES:
                low = length
            else:
                high = length - 1
        delta = remaining[:low] if low else ""
        prefix_sha256 = hashlib.sha256(
            content[: effective_offset + len(delta)].encode("utf-8")
        ).hexdigest()
        result = dict(
            base,
            delta=delta,
            has_more=(effective_offset + len(delta)) < total_chars,
            prefix_sha256=prefix_sha256,
        )

        # Post-read TOCTOU check: verify target AND message quarantine/active branch.
        store_after, _ctrl_after, session_after = self._require_target(target)
        iter_after = getattr(store_after, "iter_read_only_messages_newest_first", None)
        after_iter = (
            iter_after(session_after.id)
            if callable(iter_after)
            else reversed(store_after.read_only_messages_for_session(session_after.id))
        )
        still_live = next(
            (
                msg
                for msg in after_iter
                if msg.id == message_id
                and msg.role in {"user", "assistant", "tool"}
                and not msg.generation_projection_quarantined
            ),
            None,
        )
        if still_live is None:
            raise ValueError("Console target message changed.")
        return result

    def set_answerable(
        self, client_id: str, target: ConsoleTarget, *, answerable: bool
    ) -> None:
        """Mark a supported exact round rendered by a currently authenticated client."""
        _store, controller, _session = self._require_target(target)
        if client_id not in self._clients or type(answerable) is not bool:
            raise ValueError("An authenticated live subscription is required.")
        host = controller._interrupt_host
        row = next(
            (
                row
                for row in host.remote_rounds(target.session_id)
                if row["round_id"] == target.round_id and row["run_id"] == target.run_id
            ),
            None,
        )
        if row is None or not row["supported"]:
            raise ValueError("Decision is no longer remotely answerable.")
        self._prune_answerability()
        if (
            target not in self._answerable_clients
            and len(self._answerable_clients) >= 100
        ):
            raise ValueError("Console rendered-decision capacity reached.")
        clients = self._answerable_clients.setdefault(target, set())
        if answerable:
            clients.add(client_id)
        else:
            clients.discard(client_id)
        self._publish_round_answerability(target, bool(clients))
        if not clients:
            self._answerable_clients.pop(target, None)

    def _publish_round_answerability(
        self, target: ConsoleTarget, answerable: bool
    ) -> None:
        controller = self.runtime.chat_controller
        if controller is not None:
            controller._interrupt_host.set_remote_answerable(
                target, answerable=answerable
            )

    def subscribe(self, after_sequence: int) -> ConsoleEventBatch:
        """Read bounded independent invalidations, retaining loss until reconciliation."""
        if type(after_sequence) is not int or after_sequence < 0:
            raise ValueError("Invalid Console event cursor.")
        return self.events.read(after_sequence)

    def acknowledge_snapshot(self, sequence: int) -> None:
        """Acknowledge only a completed native capture, never a parent transport cursor."""
        if type(sequence) is not int or sequence < 0:
            raise ValueError("Invalid native snapshot boundary.")
        if sequence == self._captured_boundary:
            self.events.acknowledge_snapshot(sequence)

    def _native_token(self) -> str:
        """Read revision witnesses through native owners, without widget state."""
        store, controller = self.runtime.chat_store, self.runtime.chat_controller
        tokens = []
        for session in store.sessions() if store is not None else ():
            tokens.append(
                (
                    session.id,
                    session.incarnation_id,
                    session.title,
                    session.workspace_id,
                    session.updated_at,
                    getattr(controller, "_active_assistant_message_ids", {}).get(
                        session.id
                    )
                    if controller
                    else None,
                    store.display_projection_revision(session.id),
                    store.session_fingerprint(session.id),
                    tuple(getattr(session, key) for key in REVISION_FIELDS),
                    controller._lifecycle_revision_for(session.id)
                    if controller
                    else None,
                    controller._interrupt_host.remote_rounds(session.id)
                    if controller
                    else (),
                    self.runtime.remote_project_decisions(session.id),
                    tuple(
                        (
                            handle.handle_id,
                            handle.run_id,
                            handle.status,
                            getattr(handle, "queued_steering", 0),
                            getattr(handle, "undelivered_steering", 0),
                            str(getattr(handle, "task", ""))[:200],
                            str(getattr(handle, "result", ""))[:1000],
                            str(getattr(handle, "error", ""))[:1000],
                        )
                        for handle in self.runtime.agent_bridge.fleet_snapshot(
                            session.persisted_conversation_id
                        )
                    )
                    if self.runtime.agent_bridge is not None
                    and session.persisted_conversation_id
                    else (),
                )
            )
        registry = self._workspace_registry()
        tokens.append(getattr(registry, "mutation_generation", None))
        return hashlib.sha256(_encoded(tokens)).hexdigest()

    def poll_changes(self) -> int | None:
        """Read native revision witnesses at the existing publisher cadence."""
        token = self._native_token()
        self._prune_answerability()
        if token == self._last_change_token:
            return None
        self._last_change_token = token
        sequence = self.events.publish_coalesced(
            "console.changed",
            {},
            coalesce_key=("poll_changes",),
        )
        self.events.note_changed(sequence)
        return sequence

    def _prune_answerability(self) -> None:
        controller = self.runtime.chat_controller
        if controller is None:
            self._answerable_clients.clear()
            return
        for target in tuple(self._answerable_clients):
            rows = controller._interrupt_host.remote_rounds(target.session_id)
            if not any(
                row["round_id"] == target.round_id and row["run_id"] == target.run_id
                for row in rows
            ):
                self._answerable_clients.pop(target, None)
                self._publish_round_answerability(target, False)

    def _workspace_registry(self):
        # Read only already-wired services; a lazy app getter can construct stores.
        ready = vars(self.runtime.app)
        return ready.get("workspace_registry_service") or ready.get(
            "_workspace_registry_service"
        )

    def _chat_metadata(self, workspace_id, last_modified) -> dict:
        from tldw_chatbook.Canvas.limits import validate_opaque_identifier
        from tldw_chatbook.Workspaces.registry_service import (
            WorkspaceRegistryServiceError,
        )

        workspace = workspace_id if workspace_id not in (None, "global") else None
        if workspace is not None:
            workspace = validate_opaque_identifier(workspace, field_name="workspace ID")
        name = None
        registry = self._workspace_registry()
        if workspace is not None and registry is not None:
            cache_key = (id(registry), getattr(registry, "mutation_generation", None))
            if cache_key != self._workspace_name_cache_key:
                self._workspace_name_cache_key = cache_key
                self._workspace_name_cache.clear()
            if workspace in self._workspace_name_cache:
                name = self._workspace_name_cache[workspace]
            else:
                try:
                    record = registry.get_workspace(workspace)
                    name = str(record.name)[:160] if record is not None else None
                    self._workspace_name_cache[workspace] = name
                except (ValueError, RuntimeError, WorkspaceRegistryServiceError):
                    pass  # Missing/unreadable names remain unavailable, never guessed.
        return {
            "scope_type": "workspace" if workspace is not None else "global",
            "workspace_id": workspace,
            "workspace_name": name,
            "last_modified": str(last_modified)[:64]
            if last_modified is not None
            else None,
        }

    def _discovery_rows(self, window: int) -> tuple[list, int | None]:
        rows = self._rows(None) if window == 0 else []
        store = self.runtime.chat_store
        live = (
            {session.persisted_conversation_id for session in store.sessions()}
            if store
            else set()
        )
        try:
            service = self.runtime.app.local_chat_conversation_service
        except AttributeError:
            service = None
        if service is None:
            return rows, None
        saved = service.list_library_conversations(
            limit=100, offset=window, archive_scope="all"
        )
        rows.extend(
            (
                "chats",
                {
                    "conversation_id": row["id"],
                    "title": str(row["title"])[:160],
                    "live": False,
                    **self._chat_metadata(
                        row.get("workspace_id"), row.get("last_modified")
                    ),
                },
            )
            for row in saved["items"]
            if row["id"] not in live
        )
        following = window + len(saved["items"])
        return rows, following if saved["items"] and following < saved[
            "total"
        ] else None

    def _rows(self, target: ConsoleTarget | None) -> list[tuple[str, dict]]:
        runtime = self.runtime
        store, controller = runtime.chat_store, runtime.chat_controller
        if target is not None:
            store, controller, session = self._require_target(target)
            sessions = [session]
        else:
            sessions = store.sessions() if store is not None else []
        rows = []
        for session in sessions:
            if not store.saved_session_ready(session):
                continue
            scope = dict(
                self.host_identity.model_dump(),
                session_id=session.id,
                incarnation_id=session.incarnation_id,
            )
            state = controller.run_state_for(session.id) if controller else None
            status = getattr(state, "status", None)
            rounds = (
                controller._interrupt_host.remote_rounds(session.id)
                if controller is not None
                else ()
            )
            project_decisions = runtime.remote_project_decisions(session.id)
            rows.append(
                (
                    "chats",
                    dict(
                        scope,
                        conversation_id=session.persisted_conversation_id,
                        title=str(session.title)[:160],
                        pending_decision_count=min(
                            100,
                            len(rounds) + len(project_decisions),
                        ),
                        live=True,
                        **self._chat_metadata(session.workspace_id, session.updated_at),
                        status=getattr(status, "value", status),
                        run_id=controller._current_primary_run_id(session.id)
                        if controller
                        else None,
                        turn_id=controller._current_control_turn_id(session.id)
                        if controller
                        else None,
                        expected_revisions={
                            key: getattr(session, key) for key in REVISION_FIELDS
                        },
                    ),
                )
            )
            if target is None:
                continue
            bridge = runtime.agent_bridge
            if bridge is not None and session.persisted_conversation_id:
                for handle in bridge.fleet_snapshot(session.persisted_conversation_id):
                    rows.append(
                        (
                            "fleet",
                            dict(
                                scope,
                                handle_id=handle.handle_id,
                                run_id=handle.run_id,
                                status=handle.status,
                                live=handle.status
                                not in {
                                    "done",
                                    "error",
                                    "stuck",
                                    "cancelled",
                                    "superseded",
                                },
                                agent=str(getattr(handle, "agent", None) or "Worker")[
                                    :160
                                ],
                                task=str(getattr(handle, "task", ""))[:200],
                                activity=str(
                                    getattr(handle, "error", "")
                                    or getattr(handle, "result", "")
                                )[:1000],
                                queued_steering=max(
                                    0,
                                    min(1000000, getattr(handle, "queued_steering", 0)),
                                ),
                                undelivered_steering=max(
                                    0,
                                    min(
                                        1000000,
                                        getattr(handle, "undelivered_steering", 0),
                                    ),
                                ),
                            ),
                        )
                    )
            for row in rounds:
                rows.append(("decisions", dict(scope, **row)))
            for row in project_decisions:
                rows.append(("decisions", dict(scope, **row)))
            recovery = store.dispatch_recovery_for_presentation(session.id)
            if recovery is not None:
                rows.append(
                    ("recoveries", dict(scope, pending=True, action="open_terminal"))
                )
            for message in store.read_only_messages_for_session(session.id):
                if (
                    message.role not in {"user", "assistant", "tool"}
                    or message.generation_projection_quarantined
                ):
                    continue
                rows.append(
                    (
                        "messages",
                        dict(
                            scope,
                            message_id=message.id,
                            role=message.role,
                            status=message.status,
                            content=message.content,
                            offset=0,
                        ),
                    )
                )
        return rows

    def _latest_message(self, rows: list, target: ConsoleTarget) -> dict | None:
        messages = [row for section, row in rows if section == "messages"]
        if not messages:
            return None
        active = getattr(
            self.runtime.chat_controller, "_active_assistant_message_ids", {}
        ).get(target.session_id)
        original = next(
            (
                row
                for row in messages
                if row["message_id"] == active and row["role"] == "assistant"
            ),
            messages[-1],
        )
        content = original["content"]
        preview = dict(
            original, content="", offset=len(content), total_chars=len(content)
        )
        if len(_encoded(preview)) > LATEST_MESSAGE_BYTES:
            return None
        low, high = 0, min(LATEST_MESSAGE_CHARS, len(content))
        while low < high:
            length = (low + high + 1) // 2
            preview.update(content=content[-length:], offset=len(content) - length)
            if len(_encoded(preview)) <= LATEST_MESSAGE_BYTES:
                low = length
            else:
                high = length - 1
        preview.update(content=content[-low:] if low else "", offset=len(content) - low)
        return preview

    def _receipt_fields(self, cursor: str | None) -> dict:
        receipts = self.runtime._remote_receipts
        result = {"command_receipts": [], "next_receipt_cursor": None}
        if receipts is None:
            return result
        page = receipts.repository.list_unresolved(cursor=cursor, limit=20)
        encoded_bytes = 2  # "[]"
        for receipt in page.items:
            row = receipt.public()
            row_bytes = len(_encoded(row))
            sep = 2 if result["command_receipts"] else 0
            # Reserve most of the existing frame budget for native projection.
            if encoded_bytes + sep + row_bytes > 16 * 1024:
                break
            result["command_receipts"].append(row)
            encoded_bytes += sep + row_bytes
        if len(result["command_receipts"]) < len(page.items):
            result["next_receipt_cursor"] = result["command_receipts"][-1]["command_id"]
        else:
            result["next_receipt_cursor"] = page.next_cursor
        return result

    @staticmethod
    def _continue_receipts(page: dict, receipt_cursor: str | None) -> None:
        # A keyset end remains resumable while native content is still paging.
        if page["next_cursor"] is not None and page["next_receipt_cursor"] is None:
            page["next_receipt_cursor"] = (
                page["command_receipts"][-1]["command_id"]
                if page["command_receipts"]
                else receipt_cursor
            )

    def _complete_capture(self, page: dict, token: str) -> dict:
        if self._native_token() != token:
            sequence = self.events.publish("console.changed", {"reset_required": True})
            self.events.note_changed(sequence)
            page["reset_required"] = True
        elif page["next_cursor"] is None and page["next_receipt_cursor"] is None:
            self._captured_boundary = page["sequence"]
        return page

    def _saved_scope_revision(self, target: ConsoleTarget) -> str | None:
        store, _controller, session = self._require_target(target)
        try:
            service = self.runtime.app.local_chat_conversation_service
        except AttributeError:
            service = None
        if (
            service is None
            or not session.persisted_conversation_id
            or store.message_count(session.id)
        ):
            return None
        scope = dict(
            target.model_dump(), conversation_id=session.persisted_conversation_id
        )
        return hashlib.sha256(_encoded([scope, self._rows(target)])).hexdigest()

    def _saved_cursor(self, target: ConsoleTarget) -> str | None:
        scope_revision = self._saved_scope_revision(target)
        if scope_revision is None:
            return None
        return base64.urlsafe_b64encode(
            _encoded(
                {
                    "saved": True,
                    "scope": scope_revision,
                    "offset": 0,
                    "char_start": 0,
                    "revision": None,
                }
            )
        ).decode()

    def _saved_snapshot(
        self, target, prior, boundary, receipt_fields, receipt_cursor
    ):
        """Continue canonical history after native metadata; never hydrate to read."""
        _store, _controller, session = self._require_target(target)
        try:
            service = self.runtime.app.local_chat_conversation_service
        except AttributeError:
            service = None
        scope_revision = self._saved_scope_revision(target)
        if scope_revision is None or service is None:
            return None
        offset, char_start, expected = 0, 0, None
        reset = boundary.reset_required
        if prior is not None:
            try:
                if set(prior) != {"saved", "scope", "offset", "char_start", "revision"}:
                    raise ValueError
                if prior["scope"] != scope_revision:
                    return None
                elif (
                    type(prior["offset"]) is int
                    and 0 <= prior["offset"] <= 1000000
                    and type(prior["char_start"]) is int
                    and 0 <= prior["char_start"] <= 100000000
                ):
                    offset, char_start, expected = (
                        prior["offset"],
                        prior["char_start"],
                        prior["revision"],
                    )
                else:
                    raise ValueError
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError("Invalid saved-history cursor.") from error
        saved = service.get_library_conversation_messages(
            session.persisted_conversation_id,
            message_offset=offset,
            message_limit=1,
            max_chars=2000,
            char_start=char_start,
        )
        if saved is None:
            raise ValueError("Saved conversation is no longer available.")
        revision = f"{saved['version']}:{saved['message_epoch']}"
        if expected is not None and expected != revision:
            return None  # Restart with native metadata, not a partial history reset.
        page = dict(
            self.host_identity.model_dump(),
            sequence=boundary.sequence,
            reset_required=reset,
            **receipt_fields,
            chats=[],
            messages=[],
            fleet=[],
            decisions=[],
            recoveries=[],
            next_cursor=None,
        )
        if saved["messages"]:
            message = saved["messages"][0]
            if message["sender"] in {"user", "assistant", "tool"}:
                page["messages"].append(
                    {
                        "message_id": message["id"],
                        "role": message["sender"],
                        "content": message["text"],
                        "offset": char_start,
                        "complete": not message["has_more"],
                        "revision": message["revision"],
                        "session_id": session.id,
                    }
                )
                if message["has_more"]:
                    char_start += message["returned_chars"]
                else:
                    offset, char_start = offset + 1, 0
            else:
                offset, char_start = offset + 1, 0
        if (
            char_start
            or offset < saved["message_total"]
            or page["next_receipt_cursor"] is not None
        ):
            page["next_cursor"] = base64.urlsafe_b64encode(
                _encoded(
                    {
                        "saved": True,
                        "scope": scope_revision,
                        "offset": offset,
                        "char_start": char_start,
                        "revision": revision,
                    }
                )
            ).decode()
        self._continue_receipts(page, receipt_cursor)
        self._require_target(target)
        return page

    def snapshot(
        self,
        target: ConsoleTarget | None,
        *,
        cursor: str | None = None,
        limit: int = 50,
        receipt_cursor: str | None = None,
    ) -> dict:
        """Capture after registering a cursor; never acknowledge a concurrent change."""
        if self.runtime._disposed:
            raise RuntimeError("Console owner is shutting down.")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Console page limit must be between 1 and 100.")
        if target is not None:
            self._require_target(target)
        # This pre-capture boundary remains the answer even when native capture publishes.
        boundary = self.events.read(self.events.sequence)
        token = self._native_token()
        receipt_fields = self._receipt_fields(receipt_cursor)
        cursor_reset = False
        decoded_cursor = None
        if cursor is not None:
            if not isinstance(cursor, str) or len(cursor) > 2048:
                raise ValueError("Invalid Console page cursor.")
            try:
                decoded_cursor = json.loads(base64.urlsafe_b64decode(cursor))
            except (ValueError, TypeError) as error:
                raise ValueError("Invalid Console page cursor.") from error
        if (
            target is not None
            and isinstance(decoded_cursor, dict)
            and "saved" in decoded_cursor
        ):
            saved = self._saved_snapshot(
                target, decoded_cursor, boundary, receipt_fields, receipt_cursor
            )
            if saved is not None:
                return self._complete_capture(saved, token)
            decoded_cursor, cursor_reset = None, True
        prior = None
        if decoded_cursor is not None:
            try:
                prior = decoded_cursor
                if (
                    type(prior) is not dict
                    or set(prior) != {"revision", "index", "offset", "window"}
                    or any(
                        type(prior[key]) is not int or prior[key] < 0
                        for key in ("index", "offset", "window")
                    )
                    or (
                        prior["revision"] is not None
                        and not isinstance(prior["revision"], str)
                    )
                    or prior["window"] > 1000000
                    or (target is not None and prior["window"])
                ):
                    raise ValueError
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError("Invalid Console page cursor.") from error
        window = prior["window"] if prior else 0
        if target is None:
            rows, next_window = self._discovery_rows(window)
        else:
            rows, next_window = self._rows(target), None
        scope = (
            self.host_identity.model_dump() if target is None else target.model_dump()
        )
        revision = hashlib.sha256(_encoded([scope, rows])).hexdigest()
        index, offset = 0, 0
        reset = boundary.reset_required or cursor_reset
        if prior is not None:
            if prior["revision"] == revision or (
                prior["revision"] is None and target is None
            ):
                index, offset = prior["index"], prior["offset"]
                if index > len(rows) or (
                    offset
                    and (
                        index == len(rows)
                        or rows[index][0] != "messages"
                        or offset > len(rows[index][1]["content"])
                    )
                ):
                    raise ValueError("Invalid Console page cursor.")
            else:
                reset = True
        page = dict(
            self.host_identity.model_dump(),
            sequence=boundary.sequence,
            reset_required=reset,
            **receipt_fields,
            chats=[],
            messages=[],
            next_cursor=None,
            fleet=[],
            decisions=[],
            recoveries=[],
        )
        if target is not None:
            page["latest_message"] = self._latest_message(rows, target)
        page_bytes = len(_encoded(page))
        count = 0
        while index < len(rows) and count < limit:
            section, original = rows[index]
            row = dict(original)
            sep = 2 if page[section] else 0
            if section == "messages":
                content = original["content"]
                remaining = content[offset:]
                row.update(content=remaining, offset=offset, complete=True)
                full_bytes = len(_encoded(row))
                if page_bytes + sep + full_bytes <= PAGE_BYTES - 544:
                    row_bytes = full_bytes
                else:
                    budget_for_row = (PAGE_BYTES - 544) - page_bytes - sep
                    low, high = 0, len(remaining)
                    while low < high:
                        length = (low + high + 1) // 2
                        row.update(
                            content=content[offset : offset + length],
                            offset=offset,
                            complete=False,
                        )
                        if len(_encoded(row)) <= budget_for_row:
                            low = length
                        else:
                            high = length - 1
                    if low == 0 and remaining:
                        break
                    row.update(
                        content=content[offset : offset + low],
                        offset=offset,
                        complete=offset + low == len(content),
                    )
                    row_bytes = len(_encoded(row))
            else:
                row_bytes = len(_encoded(row))
            if page_bytes + sep + row_bytes > PAGE_BYTES - 512:
                break
            page[section].append(row)
            page_bytes += sep + row_bytes
            count += 1
            if section == "messages" and not row["complete"]:
                offset += len(row["content"])
                break
            index, offset = index + 1, 0
        if index < len(rows):
            page["next_cursor"] = base64.urlsafe_b64encode(
                _encoded(
                    {
                        "revision": revision,
                        "index": index,
                        "offset": offset,
                        "window": window,
                    }
                )
            ).decode()
        elif next_window is not None:
            page["next_cursor"] = base64.urlsafe_b64encode(
                _encoded(
                    {"revision": None, "index": 0, "offset": 0, "window": next_window}
                )
            ).decode()
        if target is not None:
            self._require_target(target)
            if page["next_cursor"] is None:
                page["next_cursor"] = self._saved_cursor(target)
        if page["next_cursor"] is None and page["next_receipt_cursor"] is not None:
            page["next_cursor"] = base64.urlsafe_b64encode(
                _encoded(
                    {
                        "revision": revision,
                        "index": index,
                        "offset": offset,
                        "window": window,
                    }
                )
            ).decode()
        self._continue_receipts(page, receipt_cursor)
        # Reading a page is not an acknowledgement of an entire paginated snapshot.
        return self._complete_capture(page, token)
