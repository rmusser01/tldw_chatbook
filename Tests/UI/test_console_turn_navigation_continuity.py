"""Mounted proof that accepted Console turns survive real screen navigation.

These tests deliberately cross the production ownership boundary instead of
calling ``ChatScreen`` teardown helpers.  A real ``TldwCli`` mounts Console,
the runtime accepts the turn, ``NavigateToScreen`` hides the view (the route
keeps its screen, TASK-31520), and the same app-owned store/controller finish
the work before the returning Console reconciles it.
"""

from __future__ import annotations

import asyncio
import threading
import time
import traceback
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from loguru import logger

from Tests.Chat.test_console_fleet_wake import _quiet, _settle
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_console_fleet_wake_wiring import _attach_real_dbs
from Tests.UI.test_console_headless_approval import (
    _arm,
    _armed_round_ids,
    _risk_row,
    _wait_for_round,
)
from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from Tests.UI.test_console_store_continuity import (
    _StallingWakeGateway,
    _db_chain,
    _navigate,
    _rendered_text,
    _seed_console,
)
from tldw_chatbook.Agents.agent_models import (
    RUN_DONE,
    STEP_SPAWN,
    STEP_TOOL_RESULT,
    AgentStep,
    RunOutcome,
)
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch
from tldw_chatbook.Chat.message_metadata import terminal_receipt_id_for_message
from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest
from tldw_chatbook.Character_Chat.Character_Chat_Lib import (
    export_conversation_to_json,
)
from tldw_chatbook.UI.Console_Modules.wiring import (
    _admit_console_turn_to_runtime,
    _capture_console_configuration_async,
    _precapture_turn_authority,
)
from tldw_chatbook.UI.Navigation.screen_state_store import RuntimeIdentity
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.Widgets.Console.console_transcript import ConsoleTranscript

# These mount the real app, which reads the config chosen at collection.
pytestmark = pytest.mark.bootstrap_profile

# Only a hang guard, for a loaded machine too; no test asserts a speed.
_STEP_SECONDS = 60


@dataclass
class _DetachedViewCounters:
    dom_queries: int = 0
    searches: list[str] = field(default_factory=list)
    transcript_polls: int = 0
    shell_updates: int = 0


class _TwoChunkGateway(_StallingWakeGateway):
    """Direct-provider double with barriers after each streamed delta."""

    def __init__(self) -> None:
        super().__init__()
        self.chunk_one = ""
        self.chunk_two = ""
        self.two_chunk_mode = False
        self.first_chunk = asyncio.Event()
        self.release_second = asyncio.Event()
        self.second_chunk = asyncio.Event()
        self.release_terminal = asyncio.Event()

    def arm_two_chunks(self, marker: str) -> None:
        self.chunk_one = f"{marker}-A"
        self.chunk_two = f"{marker}-B"
        self.two_chunk_mode = True
        self.first_chunk = asyncio.Event()
        self.release_second = asyncio.Event()
        self.second_chunk = asyncio.Event()
        self.release_terminal = asyncio.Event()

    async def stream_chat(self, resolution, messages, **kwargs):
        self.payloads.append([dict(message) for message in messages])
        if not self.two_chunk_mode:
            yield self.reply
            return
        yield self.chunk_one
        self.first_chunk.set()
        await self.release_second.wait()
        yield self.chunk_two
        self.second_chunk.set()
        await self.release_terminal.wait()


class _TwoChunkAgentReply:
    """Agent reply that blocks on the worker thread between deltas."""

    def __init__(
        self,
        store,
        marker: str,
        *,
        two_chunk_mode: bool,
        steps: tuple[AgentStep, ...] = (),
    ) -> None:
        self.store = store
        self.marker = marker
        self.two_chunk_mode = two_chunk_mode
        self.first_chunk = threading.Event()
        self.release_second = threading.Event()
        self.second_chunk = threading.Event()
        self.release_terminal = threading.Event()
        self.calls: list[dict[str, Any]] = []
        self.steps = steps
        self.last_outcome: RunOutcome | None = None

    def run_reply(self, **kwargs):
        self.calls.append(dict(kwargs))
        message_id = kwargs["assistant_message_id"]
        first = f"{self.marker}-A"
        second = f"{self.marker}-B"
        if not self.two_chunk_mode:
            self.store.append_stream_chunk(message_id, first)
            self.store.append_stream_chunk(message_id, second)
            self.last_outcome = RunOutcome(
                status=RUN_DONE,
                steps=list(self.steps),
                final_text=first + second,
            )
            return "run-navigation", self.last_outcome
        self.store.append_stream_chunk(message_id, first)
        self.first_chunk.set()
        if not self.release_second.wait(_STEP_SECONDS):
            raise TimeoutError("test never released the agent's second delta")
        self.store.append_stream_chunk(message_id, second)
        self.second_chunk.set()
        if not self.release_terminal.wait(_STEP_SECONDS):
            raise TimeoutError("test never released agent terminalization")
        self.last_outcome = RunOutcome(
            status=RUN_DONE,
            steps=list(self.steps),
            final_text=first + second,
        )
        return "run-navigation", self.last_outcome


class _WorkerTerminalReply:
    """Agent reply that enters terminal persistence on its worker thread."""

    def __init__(self, store, final_content: str) -> None:
        self.store = store
        self.final_content = final_content
        self.calls = 0

    def run_reply(self, **kwargs):
        self.calls += 1
        message_id = kwargs["assistant_message_id"]
        self.store.append_stream_chunk(message_id, self.final_content)
        self.store.mark_message_complete(message_id)
        return "run-terminal-transaction", RunOutcome(
            status=RUN_DONE,
            steps=[],
            final_text=self.final_content,
        )


def _answer_with(monkeypatch, app, chat, controller, reply) -> None:
    """Turn the agent route on and replace only what its bridge answers.

    The stock bridge owns the turn's sources (11d71e5db5). With another object
    in its place no agent turn retires: the next send stays refused and the
    app cannot exit.
    """
    app.app_config["console"]["agent_runtime"] = True
    bridge = chat._ensure_console_agent_bridge()
    monkeypatch.setattr(bridge, "run_reply", reply.run_reply)
    controller.update_agent_runtime(enabled=True, bridge=bridge)


def _answer_from_the_provider(app, controller) -> None:
    """Turn the agent route off, also where the screen's refresh reads it."""
    app.app_config["console"]["agent_runtime"] = False
    controller._agent_runtime_enabled = False


def _build_navigation_app(tmp_path):
    """Build a production-shaped app with isolated file-backed data."""
    from tldw_chatbook.config import get_user_data_dir

    app = _build_test_app(user_data_dir=get_user_data_dir())
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)
    gateway = _TwoChunkGateway()
    app.console_provider_gateway_factory = lambda: gateway
    app.app_config.setdefault("console", {})["agent_runtime"] = False
    # Keep the injected test snapshot authoritative rather than reloading a
    # developer profile after the mounted app begins refreshing settings.
    app.app_config.pop("logging", None)
    return app, gateway


async def _admit_turn(chat, draft, session_id):
    """Admit a turn as a send does: read its authority off the UI loop first."""
    # The reply before this one is painted a little before its turn has retired.
    runtime = chat._console_runtime()
    await _settle(lambda: not runtime.has_custodied_turns(session_id), _STEP_SECONDS)
    preparation = await _precapture_turn_authority(chat, session_id)
    with preparation():
        turn_id = _admit_console_turn_to_runtime(chat, draft, session_id)
    chat._start_console_transcript_sync_timer()  # So does a send: leaving must stop it.
    return turn_id


async def _return_to_fresh_console(app, pilot, monkeypatch):
    """Return to a new Console view.

    The route keeps its screen (TASK-31520) and drops it only when the runtime
    identity changed while away (TASK-39161).
    """
    flipped = RuntimeIdentity(active_source="server", active_server_id="fresh-view")
    monkeypatch.setattr(app, "_current_runtime_identity", lambda: flipped)
    return await _navigate(app, pilot, "chat", expect="ChatScreen")


def _install_detached_view_counters(monkeypatch, app):
    """Count forbidden work against the outgoing, already hidden view."""
    state: dict[str, Any] = {
        "outgoing": None,
        "detached": False,
    }
    counters = _DetachedViewCounters()

    original_query = ChatScreen.query
    original_query_one = ChatScreen.query_one
    original_sync = ChatScreen._sync_native_console_chat_ui

    def count_query(selector: Any) -> None:
        counters.dom_queries += 1
        callers = [frame.name for frame in traceback.extract_stack(limit=9)[:-2]]
        counters.searches.append(f"{selector} <- {' <- '.join(reversed(callers))}")

    def counted_query(screen, *args, **kwargs):
        if state["detached"] and screen is state["outgoing"]:
            count_query(args[:1])
        return original_query(screen, *args, **kwargs)

    def counted_query_one(screen, *args, **kwargs):
        if state["detached"] and screen is state["outgoing"]:
            count_query(args[:1])
        return original_query_one(screen, *args, **kwargs)

    async def counted_sync(screen, *args, **kwargs):
        if state["detached"] and screen is state["outgoing"]:
            counters.transcript_polls += 1
        return await original_sync(screen, *args, **kwargs)

    monkeypatch.setattr(ChatScreen, "query", counted_query)
    monkeypatch.setattr(ChatScreen, "query_one", counted_query_one)
    monkeypatch.setattr(ChatScreen, "_sync_native_console_chat_ui", counted_sync)

    original_projection = app.set_console_attention_projection

    def counted_projection(needs_attention: bool) -> None:
        if state["detached"]:
            counters.shell_updates += 1
        original_projection(needs_attention)

    monkeypatch.setattr(app, "set_console_attention_projection", counted_projection)
    return state, counters


async def _wait_until_quiet(screen) -> None:
    """Let the Console the user left end what it began; nothing may begin after.

    A running paint can reload the conversation list, and that can start one
    more worker. There are short gaps between them, so quiet has to last.
    """

    def busy() -> bool:
        return any(
            work.startswith(("sync in progress", "worker "))
            for work in screen.console_pending_startup_work()
        )

    deadline = time.monotonic() + _STEP_SECONDS
    while not await _quiet(busy):
        assert time.monotonic() < deadline, screen.console_pending_startup_work()
        await _settle(lambda: not busy(), _STEP_SECONDS)


async def _count_hidden_work(screen, state, counters) -> None:
    """Count polls from the moment the user left, and the rest from quiet on.

    Until then a running paint searches, and the next screen publishes once.
    """
    state["detached"] = True
    await _wait_until_quiet(screen)
    counters.dom_queries = counters.shell_updates = 0
    counters.searches.clear()


async def _wait_for_paint_and_read(screen, marks_service, mark, content) -> None:
    """A returned view paints, then acknowledges, on its own workers.

    The callers' assertions judge the outcome, also when this runs out.
    """
    await _settle(
        lambda: (
            content in _rendered_text(screen)
            and mark not in marks_service.list_console_unseen_marks()
        ),
        _STEP_SECONDS,
    )


async def _reach(barrier, task) -> None:
    """Wait for a point inside the turn; a turn that ends before it says why."""
    await _settle(lambda: barrier.is_set() or task.done(), _STEP_SECONDS)
    assert barrier.is_set(), task.result() if task.done() else "not reached yet"


def _unique_terminal_rows(store, session_id: str, content: str):
    return [
        message
        for message in store.messages_for_session(session_id)
        if message.content == content
    ]


async def _assert_hidden_turn_reconciles_all_four_layers(
    *,
    app,
    pilot,
    controller,
    store,
    runtime,
    gateway,
    session_id: str,
    conversation_id: str,
    final_content: str,
    submit_follow_up: bool = True,
):
    """Assert live, mounted, durable, and continuation evidence separately."""
    terminal_rows = _unique_terminal_rows(store, session_id, final_content)
    assert len(terminal_rows) == 1, [
        (message.role.value, message.status, message.content)
        for message in store.messages_for_session(session_id)
    ]
    receipt_id = terminal_receipt_id_for_message(terminal_rows[0])
    assert receipt_id
    marks_service = runtime._console_local_marks_service()
    assert (conversation_id, receipt_id) in marks_service.list_console_unseen_marks()
    assert [row[2] for row in _db_chain(app.chachanotes_db, conversation_id)].count(
        final_content
    ) == 1

    reopened = await _navigate(app, pilot, "chat", expect="ChatScreen")
    await _wait_for_paint_and_read(
        reopened, marks_service, (conversation_id, receipt_id), final_content
    )
    assert _rendered_text(reopened).count(final_content) == 1
    assert (conversation_id, receipt_id) not in (
        marks_service.list_console_unseen_marks()
    )

    if not submit_follow_up:
        provider_payload = controller._provider_messages_for_session(session_id)
        payload_text = "\n".join(
            str(entry.get("content", "")) for entry in provider_payload
        )
        assert payload_text.count(final_content) == 1
        return reopened

    _answer_from_the_provider(app, controller)
    gateway.two_chunk_mode = False
    gateway.stall = False
    gateway.stall_stream = False
    gateway.reply = "PHASE-FOLLOW-UP"
    gateway.payloads.clear()
    follow_up = await controller.submit_draft(
        "continue the same phase-tested lineage",
        session_id=session_id,
    )
    assert follow_up.accepted
    payload_text = "\n".join(
        str(entry.get("content", "")) for entry in gateway.payloads[-1]
    )
    assert payload_text.count(final_content) == 1
    return reopened


@pytest.mark.asyncio
async def test_pre_durable_custody_does_not_publish_sensitive_inputs(
    tmp_path,
    monkeypatch,
):
    """Navigation exposes only opaque custody and sanitized shell state."""
    app, gateway = _build_navigation_app(tmp_path)
    notifications: list[str] = []
    log_records: list[str] = []
    sink_ids: list[int] = []

    try:
        async with app.run_test(size=(160, 48), notifications=True) as pilot:
            chat, _controller, store, session_id, conversation_id = await _seed_console(
                app, pilot, gateway
            )
            # The app removes every log sink while it starts; add this one after.
            sink_ids.append(
                logger.add(
                    lambda message: log_records.append(str(message)),
                    level="DEBUG",
                    format="{message} {extra}",
                )
            )
            runtime = chat._console_runtime()
            monkeypatch.setattr(
                app,
                "notify",
                lambda message, *args, **kwargs: notifications.append(str(message)),
            )

            secrets = (
                "PRIVACY-PROMPT-CANARY",
                "/private/PRIVACY-ATTACHMENT-PATH-CANARY.bin",
                "PRIVACY-ATTACHMENT-NAME-CANARY.bin",
                "PRIVACY-ATTACHMENT-BYTES-CANARY",
                "PRIVACY-RAG-CONTEXT-CANARY",
                "PRIVACY-TOOL-ARGUMENT-CANARY",
                "PRIVACY-TOOL-RESULT-CANARY",
                "PRIVACY-CREDENTIAL-CANARY",
                "PRIVACY-EXCEPTION-BODY-CANARY",
            )
            attachment = PendingAttachment(
                file_path=secrets[1],
                display_name=secrets[2],
                file_type="binary",
                insert_mode="attachment",
                data=secrets[3].encode(),
                mime_type="application/octet-stream",
                original_size=len(secrets[3]),
                processed_size=len(secrets[3]),
                attachment_id=str(uuid4()),
            )
            assert store.add_pending_attachment(session_id, attachment)

            staged_evidence = ConsoleLiveWorkLaunch.from_values(
                source=secrets[4],
                title=secrets[2],
                payload={
                    "tool_arguments": secrets[5],
                    "tool_result": secrets[6],
                    "exception": secrets[8],
                },
            )
            runtime.stage_console_staged_evidence(staged_evidence)
            base_configuration = await _capture_console_configuration_async(
                chat, session_id
            )
            configuration = replace(
                base_configuration,
                provider_selection=replace(
                    base_configuration.provider_selection,
                    system_prompt=secrets[7],
                ),
                rag_defaults={"context": secrets[4]},
                tool_configuration={
                    "arguments": secrets[5],
                    "result": secrets[6],
                },
                provider_payload_settings={
                    "credential": secrets[7],
                    "exception": secrets[8],
                },
            )
            request = ConsoleTurnCustodyRequest(
                turn_id=str(uuid4()),
                session_id=session_id,
                draft=secrets[0],
                configuration=configuration,
                attachment_ids=(attachment.attachment_id,),
                staged_evidence_launch=staged_evidence,
            )

            entered_custody = asyncio.Event()
            release_custody = asyncio.Event()

            async def hold_before_durable_acceptance(*_args, **_kwargs):
                entered_custody.set()
                await release_custody.wait()
                return None

            monkeypatch.setattr(
                runtime,
                "_run_custodied_turn",
                hold_before_durable_acceptance,
            )
            connection = app.chachanotes_db.get_connection()
            connection.execute("DELETE FROM sync_log")
            connection.commit()
            gateway.payloads.clear()
            notifications.clear()
            log_records.clear()

            turn_id = runtime.accept_turn(request)
            task = runtime._turn_custody[turn_id].task
            assert task is not None
            await asyncio.wait_for(entered_custody.wait(), timeout=_STEP_SECONDS)

            try:
                await _navigate(
                    app,
                    pilot,
                    "library",
                    expect="LibraryScreen",
                    allow_confirmation=False,
                )
                record = runtime._turn_custody[turn_id]
                nav_labels = [str(button.label) for button in app.query(".nav-button")]
                exported = export_conversation_to_json(
                    app.chachanotes_db,
                    conversation_id,
                )
                assert exported is not None
                assert gateway.payloads == []
                assert log_records, "the log check below would see nothing"
                owner_surfaces = "\n".join(
                    (
                        repr(request),
                        repr(record),
                        repr(record.inputs),
                        repr(runtime._turn_custody),
                        repr(log_records),
                        repr(notifications),
                        repr(nav_labels),
                        repr(app.chachanotes_db.get_sync_log_entries()),
                        exported,
                        repr(gateway.payloads),
                    )
                )
                for secret in secrets:
                    assert secret not in owner_surfaces
            finally:
                release_custody.set()
                await asyncio.wait_for(task, timeout=_STEP_SECONDS)
    finally:
        for sink_id in sink_ids:
            logger.remove(sink_id)


@pytest.mark.parametrize("origin", ["ordinary", "main_agent"])
@pytest.mark.parametrize("race", ["before_task", "during_stream"])
@pytest.mark.asyncio
async def test_accepted_turn_survives_both_outer_navigation_races(
    tmp_path,
    monkeypatch,
    origin,
    race,
):
    """Every accepted outer path finishes once with no detached view work."""
    app, gateway = _build_navigation_app(tmp_path)
    counter_state, counters = _install_detached_view_counters(monkeypatch, app)

    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        chat, controller, store, session_id, conversation_id = await _seed_console(
            app, pilot, gateway
        )
        runtime = chat._console_runtime()
        marker = f"NAV-{origin.upper()}-{race.upper()}"
        final_content = f"{marker}-A{marker}-B"
        agent_reply = None
        if origin == "main_agent":
            agent_reply = _TwoChunkAgentReply(
                store,
                marker,
                two_chunk_mode=race == "during_stream",
            )
            _answer_with(monkeypatch, app, chat, controller, agent_reply)
        else:
            gateway.reply = final_content
            if race == "during_stream":
                gateway.arm_two_chunks(marker)

        pretask_entered = asyncio.Event()
        pretask_release = asyncio.Event()
        if race == "before_task":
            original_run = runtime._run_custodied_turn

            async def hold_before_domain_task(*args, **kwargs):
                pretask_entered.set()
                await pretask_release.wait()
                return await original_run(*args, **kwargs)

            monkeypatch.setattr(runtime, "_run_custodied_turn", hold_before_domain_task)

        turn_id = await _admit_turn(chat, marker, session_id)
        custody = runtime._turn_custody[turn_id]
        task = custody.task
        assert task is not None
        if race == "before_task":
            await _reach(pretask_entered, task)
        elif origin == "ordinary":
            await _reach(gateway.first_chunk, task)
        else:
            assert agent_reply is not None
            await _reach(agent_reply.first_chunk, task)

        counter_state["outgoing"] = chat
        await _navigate(
            app,
            pilot,
            "library",
            expect="LibraryScreen",
            allow_confirmation=False,
        )
        assert not runtime.has_answerable_view()
        assert runtime.chat_store is store
        assert runtime.chat_controller is controller
        assert not task.done()
        await _count_hidden_work(chat, counter_state, counters)

        if race == "before_task":
            pretask_release.set()
        elif origin == "ordinary":
            gateway.release_second.set()
            await _reach(gateway.second_chunk, task)
            assert counters.shell_updates == 0, (
                "a detached stream delta drove shell navigation state"
            )
            gateway.release_terminal.set()
        else:
            assert agent_reply is not None
            agent_reply.release_second.set()
            await _reach(agent_reply.second_chunk, task)
            assert counters.shell_updates == 0, (
                "a detached agent delta drove shell navigation state"
            )
            agent_reply.release_terminal.set()

        outcome = await asyncio.wait_for(task, timeout=_STEP_SECONDS)
        assert outcome.accepted
        await pilot.pause()
        await _wait_until_quiet(chat)

        # Layer 1: the app-owned store advanced while there was no Console.
        terminal_rows = _unique_terminal_rows(store, session_id, final_content)
        assert len(terminal_rows) == 1, (
            [
                (message.role.value, message.status, message.content)
                for message in store.messages_for_session(session_id)
            ],
            len(agent_reply.calls) if agent_reply is not None else None,
        )
        assert counters.dom_queries == 0, counters.searches
        assert counters.transcript_polls == 0
        # A terminal receipt may publish one coalesced attention transition;
        # the delta assertions above prove tokens themselves publish none.
        assert counters.shell_updates <= 1

        # Layer 3a: hidden terminalization committed one durable row and one
        # exact local-only receipt before a returning view acknowledged it.
        db_rows = _db_chain(app.chachanotes_db, conversation_id)
        assert [row[2] for row in db_rows].count(final_content) == 1
        marks_service = runtime._console_local_marks_service()
        hidden_marks = marks_service.list_console_unseen_marks()
        receipt_id = terminal_receipt_id_for_message(terminal_rows[0])
        assert receipt_id
        assert (conversation_id, receipt_id) in hidden_marks

        # Layer 2: a new screen, not a cached one, renders the identified row
        # once and acknowledges only the matching receipt after it mounted.
        counter_state["detached"] = False
        reopened = await _return_to_fresh_console(app, pilot, monkeypatch)
        assert reopened is not chat
        await _wait_for_paint_and_read(
            reopened, marks_service, (conversation_id, receipt_id), final_content
        )
        rendered = _rendered_text(reopened)
        assert rendered.count(final_content) == 1
        assert (conversation_id, receipt_id) not in (
            marks_service.list_console_unseen_marks()
        )

        # Layer 4: the next provider request continues the same lineage and
        # narrates the prior terminal reply exactly once.
        _answer_from_the_provider(app, controller)
        gateway.two_chunk_mode = False
        gateway.reply = "FOLLOW-UP-ACK"
        gateway.payloads.clear()
        follow_up = await controller.submit_draft(
            f"follow after {marker}",
            session_id=session_id,
        )
        assert follow_up.accepted
        assert gateway.payloads
        payload_text = "\n".join(
            str(entry.get("content", "")) for entry in gateway.payloads[-1]
        )
        assert payload_text.count(final_content) == 1


@pytest.mark.asyncio
async def test_return_during_live_turn_keeps_fresh_view_reconciling(
    tmp_path, monkeypatch
):
    """A view mounted mid-turn keeps polling through terminalization.

    Regression for the live hidden-approval journey: Console was reopened
    while the turn waited for a decision, but the fresh screen never armed
    its transcript sync timer.  After approval, the app-owned store and DB
    completed while that mounted view stayed stuck on ``Thinking`` until a
    second navigation forced another initial reconciliation.
    """
    app, gateway = _build_navigation_app(tmp_path)

    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        outgoing, controller, store, session_id, _conversation_id = await _seed_console(
            app, pilot, gateway
        )
        runtime = outgoing._console_runtime()
        marker = "RETURN-DURING-LIVE-TURN"
        final_content = f"{marker}-A{marker}-B"
        gateway.arm_two_chunks(marker)

        turn_id = await _admit_turn(
            outgoing,
            "continue after returning to Console",
            session_id,
        )
        task = runtime._turn_custody[turn_id].task
        assert task is not None
        await _reach(gateway.first_chunk, task)

        await _navigate(
            app,
            pilot,
            "library",
            expect="LibraryScreen",
            allow_confirmation=False,
        )
        reopened = await _return_to_fresh_console(app, pilot, monkeypatch)
        await pilot.pause()
        assert reopened is not outgoing
        assert runtime.view is reopened
        assert not task.done()

        gateway.release_second.set()
        await _reach(gateway.second_chunk, task)
        # The turn still runs, so only this view's own refresh can show this.
        assert await _settle(
            lambda: final_content in _rendered_text(reopened), _STEP_SECONDS
        )
        assert not task.done()
        gateway.release_terminal.set()
        result = await asyncio.wait_for(task, timeout=_STEP_SECONDS)
        assert result.accepted
        assert len(_unique_terminal_rows(store, session_id, final_content)) == 1

        await _settle(
            lambda: _rendered_text(reopened).count(final_content) == 1, _STEP_SECONDS
        )
        assert _rendered_text(reopened).count(final_content) == 1
        assert controller.in_flight_run_count() == 0


@pytest.mark.parametrize("phase", ["async_preparation", "provider_readiness"])
@pytest.mark.asyncio
async def test_ordinary_turn_survives_navigation_during_async_interior_phase(
    tmp_path,
    monkeypatch,
    phase,
):
    """Preparation and readiness remain owned by the detached runtime task."""
    app, gateway = _build_navigation_app(tmp_path)

    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        chat, controller, store, session_id, conversation_id = await _seed_console(
            app, pilot, gateway
        )
        runtime = chat._console_runtime()
        entered = asyncio.Event()
        release = asyncio.Event()
        final_content = f"INTERIOR-{phase.upper()}"
        gateway.reply = final_content

        if phase == "provider_readiness":
            original_resolve = gateway.resolve_for_send

            async def hold_provider_readiness(selection):
                entered.set()
                await release.wait()
                return await original_resolve(selection)

            monkeypatch.setattr(gateway, "resolve_for_send", hold_provider_readiness)
        else:
            # An admitted turn captures the evidence it froze (TASK-33940.4).
            original_capture = controller._capture_frozen_rag_context

            async def hold_async_preparation(*args, **kwargs):
                entered.set()
                await release.wait()
                return await original_capture(*args, **kwargs)

            monkeypatch.setattr(
                controller,
                "_capture_frozen_rag_context",
                hold_async_preparation,
            )

        turn_id = await _admit_turn(chat, phase, session_id)
        task = runtime._turn_custody[turn_id].task
        assert task is not None
        await _reach(entered, task)

        await _navigate(
            app,
            pilot,
            "library",
            expect="LibraryScreen",
            allow_confirmation=False,
        )
        assert not runtime.has_answerable_view()
        assert not task.done()
        release.set()
        result = await asyncio.wait_for(task, timeout=_STEP_SECONDS)
        assert result.accepted
        await pilot.pause()

        await _assert_hidden_turn_reconciles_all_four_layers(
            app=app,
            pilot=pilot,
            controller=controller,
            store=store,
            runtime=runtime,
            gateway=gateway,
            session_id=session_id,
            conversation_id=conversation_id,
            final_content=final_content,
        )


@pytest.mark.parametrize(
    ("work_kind", "step_kind", "tool_name"),
    [
        ("tool", STEP_TOOL_RESULT, "fs_read"),
        ("image", STEP_TOOL_RESULT, "generate_image"),
        ("video", STEP_TOOL_RESULT, "generate_video"),
        ("delegated", STEP_SPAWN, ""),
    ],
)
@pytest.mark.asyncio
async def test_agent_interior_work_survives_real_navigation_with_origin_evidence(
    tmp_path,
    monkeypatch,
    work_kind,
    step_kind,
    tool_name,
):
    """Each worker origin crosses navigation with its own trace evidence."""
    app, gateway = _build_navigation_app(tmp_path)
    counter_state, counters = _install_detached_view_counters(monkeypatch, app)

    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        chat, controller, store, session_id, conversation_id = await _seed_console(
            app, pilot, gateway
        )
        runtime = chat._console_runtime()
        marker = f"WORK-{work_kind.upper()}"
        final_content = f"{marker}-A{marker}-B"
        step = AgentStep(
            1,
            step_kind,
            summary=f"{work_kind} completed",
            tool_name=tool_name,
            result=f"{work_kind}-result",
        )
        reply = _TwoChunkAgentReply(
            store,
            marker,
            two_chunk_mode=True,
            steps=(step,),
        )
        _answer_with(monkeypatch, app, chat, controller, reply)

        turn_id = await _admit_turn(chat, work_kind, session_id)
        task = runtime._turn_custody[turn_id].task
        assert task is not None
        await _reach(reply.first_chunk, task)

        counter_state["outgoing"] = chat
        await _navigate(
            app,
            pilot,
            "library",
            expect="LibraryScreen",
            allow_confirmation=False,
        )
        await _count_hidden_work(chat, counter_state, counters)
        assert not runtime.has_answerable_view()
        reply.release_second.set()
        await _reach(reply.second_chunk, task)
        assert counters.dom_queries == 0, counters.searches
        assert counters.transcript_polls == 0
        assert counters.shell_updates == 0
        reply.release_terminal.set()

        result = await asyncio.wait_for(task, timeout=_STEP_SECONDS)
        assert result.accepted
        assert reply.last_outcome is not None
        assert [(item.kind, item.tool_name) for item in reply.last_outcome.steps] == [
            (step_kind, tool_name)
        ]
        await pilot.pause()

        counter_state["detached"] = False
        await _assert_hidden_turn_reconciles_all_four_layers(
            app=app,
            pilot=pilot,
            controller=controller,
            store=store,
            runtime=runtime,
            gateway=gateway,
            session_id=session_id,
            conversation_id=conversation_id,
            final_content=final_content,
        )


@pytest.mark.asyncio
async def test_claimed_queued_continuation_drains_while_console_is_hidden(
    tmp_path,
    monkeypatch,
):
    """A real FIFO claim crosses the runtime handoff with no mounted view."""
    app, gateway = _build_navigation_app(tmp_path)

    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        chat, controller, store, session_id, conversation_id = await _seed_console(
            app, pilot, gateway
        )
        runtime = chat._console_runtime()
        gateway.arm_two_chunks("QUEUE-INITIAL")
        first_turn_id = await _admit_turn(
            chat,
            "first turn owns the chain",
            session_id,
        )
        first_task = runtime._turn_custody[first_turn_id].task
        assert first_task is not None
        await _reach(gateway.first_chunk, first_task)

        queue_snapshot = controller.prompt_queue_registry.snapshot(session_id)
        queued = await controller.queue_prompt(
            session_id,
            text="queued continuation survives navigation",
            expected_revision=queue_snapshot.revision,
        )
        assert queued.applied
        assert queued.entry_id

        queued_claimed = asyncio.Event()
        release_queued_handoff = asyncio.Event()
        original_submit_queued = runtime._submit_queued_turn

        async def hold_claimed_queue_handoff(*args, **kwargs):
            queued_claimed.set()
            await release_queued_handoff.wait()
            return await original_submit_queued(*args, **kwargs)

        monkeypatch.setattr(
            runtime,
            "_submit_queued_turn",
            hold_claimed_queue_handoff,
        )
        controller.prompt_queue_coordinator.bind_runtime_submitter(
            runtime._submit_queued_turn
        )

        await _navigate(
            app,
            pilot,
            "library",
            expect="LibraryScreen",
            allow_confirmation=False,
        )
        assert not runtime.has_answerable_view()
        gateway.release_second.set()
        await _reach(gateway.second_chunk, first_task)
        gateway.release_terminal.set()
        await _reach(queued_claimed, first_task)
        claimed_snapshot = controller.prompt_queue_registry.snapshot(session_id)
        assert claimed_snapshot.claimed_count == 1
        assert claimed_snapshot.waiting_count == 0
        assert not first_task.done()

        queued_final = "QUEUED-CONTINUATION-FINAL"
        gateway.two_chunk_mode = False
        gateway.reply = queued_final
        release_queued_handoff.set()
        result = await asyncio.wait_for(first_task, timeout=_STEP_SECONDS)
        assert result.accepted
        assert controller.prompt_queue_registry.snapshot(session_id).total_count == 0
        await pilot.pause()

        await _assert_hidden_turn_reconciles_all_four_layers(
            app=app,
            pilot=pilot,
            controller=controller,
            store=store,
            runtime=runtime,
            gateway=gateway,
            session_id=session_id,
            conversation_id=conversation_id,
            final_content=queued_final,
        )


@pytest.mark.asyncio
async def test_navigation_during_terminal_row_and_receipt_transaction_commits_once(
    tmp_path,
    monkeypatch,
):
    """Navigation may land after the live row mutates but before SQLite commits."""
    app, gateway = _build_navigation_app(tmp_path)

    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        chat, controller, store, session_id, conversation_id = await _seed_console(
            app, pilot, gateway
        )
        runtime = chat._console_runtime()
        final_content = "TERMINAL-TRANSACTION-NAVIGATION"
        reply = _WorkerTerminalReply(store, final_content)
        _answer_with(monkeypatch, app, chat, controller, reply)

        transaction_entered = threading.Event()
        release_transaction = threading.Event()
        persistence = store.persistence
        assert persistence is not None
        dispatch_repository = persistence.console_dispatch_repository
        assert dispatch_repository is not None
        original_settle = dispatch_repository.settle_with_assistant

        def hold_atomic_terminal_update(settlement):
            if (
                settlement.terminal_receipt_id
                and settlement.terminal_state == "complete"
                and settlement.content == final_content
            ):
                live_rows = _unique_terminal_rows(store, session_id, final_content)
                assert len(live_rows) == 1
                assert live_rows[0].status == "complete"
                transaction_entered.set()
                if not release_transaction.wait(_STEP_SECONDS):
                    raise TimeoutError("test never released terminal persistence")
            return original_settle(settlement)

        monkeypatch.setattr(
            dispatch_repository,
            "settle_with_assistant",
            hold_atomic_terminal_update,
        )

        turn_id = await _admit_turn(
            chat,
            "navigate during terminal commit",
            session_id,
        )
        task = runtime._turn_custody[turn_id].task
        assert task is not None
        await _reach(transaction_entered, task)
        assert not task.done()
        assert [row[2] for row in _db_chain(app.chachanotes_db, conversation_id)].count(
            final_content
        ) == 0

        try:
            await _navigate(
                app,
                pilot,
                "library",
                expect="LibraryScreen",
                allow_confirmation=False,
            )
            assert not runtime.has_answerable_view()
        finally:
            release_transaction.set()

        result = await asyncio.wait_for(task, timeout=_STEP_SECONDS)
        assert result.accepted
        assert reply.calls == 1
        await pilot.pause()

        await _assert_hidden_turn_reconciles_all_four_layers(
            app=app,
            pilot=pilot,
            controller=controller,
            store=store,
            runtime=runtime,
            gateway=gateway,
            session_id=session_id,
            conversation_id=conversation_id,
            final_content=final_content,
            submit_follow_up=False,
        )


async def _console_with_a_read_reply(app, pilot, gateway):
    """A Console at rest: its reply is painted and marked as read."""
    chat, _controller, store, session_id, conversation_id = await _seed_console(
        app, pilot, gateway
    )
    marks_service = chat._console_runtime()._console_local_marks_service()
    reply = store.messages_for_session(session_id)[-1]
    receipt_id = terminal_receipt_id_for_message(reply)
    assert receipt_id
    mark = (conversation_id, receipt_id)
    chat._start_console_transcript_sync_timer()
    await _wait_for_paint_and_read(chat, marks_service, mark, reply.content)
    assert mark not in marks_service.list_console_unseen_marks()
    assert await _settle(
        lambda: chat._console_transcript_sync_timer is None, _STEP_SECONDS
    )

    def mark_unread() -> None:
        marks_service.set_mark(
            conversation_id, marks_service.console_unseen_mark_type(receipt_id)
        )
        assert mark in marks_service.list_console_unseen_marks()

    return chat, marks_service, mark, reply.content, mark_unread


@pytest.mark.parametrize("paint_during_the_read", [False, True])
@pytest.mark.asyncio
async def test_a_mark_written_after_its_reply_was_painted_is_still_cleared(
    tmp_path, paint_during_the_read
):
    """The Console can paint a reply before the turn's commit writes its mark."""
    app, gateway = _build_navigation_app(tmp_path)

    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        (
            chat,
            marks_service,
            mark,
            content,
            mark_unread,
        ) = await _console_with_a_read_reply(app, pilot, gateway)
        runtime = chat._console_runtime()
        assert await _settle(
            lambda: (
                runtime._attention_refresh_task is None
                or runtime._attention_refresh_task.done()
            ),
            _STEP_SECONDS,
        )
        mark_unread()
        runtime.request_console_attention_refresh()
        if paint_during_the_read:
            assert not runtime._attention_refresh_task.done()
            runtime.acknowledge_rendered_terminal_receipts(
                (mark,),
                view=chat,
                attachment_generation=chat._console_runtime_attachment_generation,
            )

        await _wait_for_paint_and_read(chat, marks_service, mark, content)
        assert mark not in marks_service.list_console_unseen_marks()


@pytest.mark.asyncio
async def test_a_paint_during_a_mark_read_keeps_another_chats_news(tmp_path):
    """A first paint voids the read under way, so the runtime has to read again."""
    app, gateway = _build_navigation_app(tmp_path)

    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        chat, marks_service, mark, *_ = await _console_with_a_read_reply(
            app, pilot, gateway
        )
        runtime = chat._console_runtime()
        await _settle(lambda: not runtime.console_needs_attention, _STEP_SECONDS)
        assert runtime.console_needs_attention is False
        # As when the user opens an old chat: its receipts are new to the runtime.
        runtime._acknowledged_receipt_pairs.clear()

        marks_service.set_mark(
            "another-chat", marks_service.console_unseen_mark_type(str(uuid4()))
        )
        runtime.request_console_attention_refresh()
        assert not runtime._attention_refresh_task.done()
        runtime.acknowledge_rendered_terminal_receipts(
            (mark,),
            view=chat,
            attachment_generation=chat._console_runtime_attachment_generation,
        )
        assert await _settle(lambda: runtime.console_needs_attention, _STEP_SECONDS)


@pytest.mark.asyncio
async def test_a_paint_that_ends_after_the_user_left_keeps_the_mark(
    tmp_path, monkeypatch
):
    """Nobody saw that paint, so the reply stays unread until the user returns."""
    app, gateway = _build_navigation_app(tmp_path)

    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        (
            chat,
            marks_service,
            mark,
            content,
            mark_unread,
        ) = await _console_with_a_read_reply(app, pilot, gateway)
        # As for a reply that was never marked as read before.
        chat._console_runtime()._acknowledged_receipt_pairs.clear()
        painted = asyncio.Event()
        release = asyncio.Event()
        original_paint = ConsoleTranscript.refresh_messages

        async def hold_painted(transcript, *args, **kwargs):
            result = await original_paint(transcript, *args, **kwargs)
            painted.set()
            await release.wait()
            return result

        monkeypatch.setattr(ConsoleTranscript, "refresh_messages", hold_painted)
        chat._last_native_transcript_refresh_key = None
        chat._console_transcript_sync_token = None
        paint = asyncio.create_task(chat._sync_native_console_transcript())
        await _reach(painted, paint)

        await _navigate(
            app,
            pilot,
            "library",
            expect="LibraryScreen",
            allow_confirmation=False,
        )
        mark_unread()
        release.set()
        await asyncio.wait_for(paint, timeout=_STEP_SECONDS)
        assert mark in marks_service.list_console_unseen_marks()

        reopened = await _navigate(app, pilot, "chat", expect="ChatScreen")
        await _wait_for_paint_and_read(reopened, marks_service, mark, content)
        assert mark not in marks_service.list_console_unseen_marks()


@pytest.mark.asyncio
async def test_late_requests_do_not_wake_a_hidden_console(tmp_path, monkeypatch):
    """A background read or the runtime can ask for a redraw after the user left."""
    app, gateway = _build_navigation_app(tmp_path)
    counter_state, counters = _install_detached_view_counters(monkeypatch, app)

    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        chat, *_ = await _console_with_a_read_reply(app, pilot, gateway)
        counter_state["outgoing"] = chat
        await _navigate(
            app,
            pilot,
            "library",
            expect="LibraryScreen",
            allow_confirmation=False,
        )
        await _count_hidden_work(chat, counter_state, counters)

        chat._request_console_control_bar_sync(delayed=True)
        chat.request_transcript_sync()
        assert await _settle(
            lambda: not chat._console_control_bar_sync_scheduled, _STEP_SECONDS
        )
        await pilot.pause(0.5)
        assert counters.dom_queries == 0, counters.searches
        assert counters.transcript_polls == 0

        # The return makes up for the control bar.
        counter_state["detached"] = False
        drawn = []
        draw = chat._sync_console_control_bar
        monkeypatch.setattr(
            chat, "_sync_console_control_bar", lambda: (drawn.append(1), draw())[1]
        )
        assert await _navigate(app, pilot, "chat", expect="ChatScreen") is chat
        assert await _settle(lambda: bool(drawn), _STEP_SECONDS)


@pytest.mark.asyncio
async def test_stale_attachment_generation_cannot_detach_successor(
    tmp_path, monkeypatch
):
    """A delayed outgoing teardown cannot clear a newly attached view."""
    app, gateway = _build_navigation_app(tmp_path)

    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        (
            outgoing,
            _controller,
            _store,
            _session_id,
            _conversation_id,
        ) = await _seed_console(app, pilot, gateway)
        runtime = outgoing._console_runtime()
        stale_generation = outgoing._console_runtime_attachment_generation

        await _navigate(
            app,
            pilot,
            "library",
            expect="LibraryScreen",
            allow_confirmation=False,
        )
        successor = await _return_to_fresh_console(app, pilot, monkeypatch)
        successor_generation = successor._console_runtime_attachment_generation
        assert successor is not outgoing
        assert successor_generation != stale_generation
        assert runtime.view is successor

        detached = await runtime.leave_console(outgoing, stale_generation)
        assert detached is False
        assert runtime.view is successor
        assert runtime._attached_generation == successor_generation


@pytest.mark.asyncio
async def test_hidden_completion_and_background_approval_reconcile_by_session(
    tmp_path,
):
    """Two concurrent sessions keep outcomes, cards, and attention isolated."""
    app, gateway = _build_navigation_app(tmp_path)
    approval_thread = None
    approval_round_id = None

    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        chat, controller, store, turn_session_id, conversation_id = await _seed_console(
            app, pilot, gateway
        )
        runtime = chat._console_runtime()
        approval_session = controller.new_session(title="Approval session")
        controller.switch_session(turn_session_id)
        assert store.active_session_id == turn_session_id

        gateway.arm_two_chunks("SESSION-A")
        final_content = "SESSION-A-ASESSION-A-B"
        turn_id = await _admit_turn(
            chat,
            "complete while another session waits",
            turn_session_id,
        )
        turn_task = runtime._turn_custody[turn_id].task
        assert turn_task is not None
        await _reach(gateway.first_chunk, turn_task)

        await _navigate(
            app,
            pilot,
            "library",
            expect="LibraryScreen",
            allow_confirmation=False,
        )
        assert not runtime.has_answerable_view()

        approval_thread, _approval_box = _arm(
            controller,
            approval_session.id,
            call=_risk_row(),
        )
        assert await _wait_for_round(
            controller, approval_session.id, seconds=_STEP_SECONDS
        )
        approval_round_id = _armed_round_ids(controller, approval_session.id)[0]
        # The marker is read off the UI loop, then published.
        await _settle(lambda: app.console_needs_attention, _STEP_SECONDS)
        assert runtime.console_needs_attention is True
        assert app.console_needs_attention is True

        gateway.release_second.set()
        await _reach(gateway.second_chunk, turn_task)
        gateway.release_terminal.set()
        result = await asyncio.wait_for(turn_task, timeout=_STEP_SECONDS)
        assert result.accepted

        terminal_rows = _unique_terminal_rows(
            store,
            turn_session_id,
            final_content,
        )
        assert len(terminal_rows) == 1
        receipt_id = terminal_receipt_id_for_message(terminal_rows[0])
        assert receipt_id
        marks_service = runtime._console_local_marks_service()
        assert (conversation_id, receipt_id) in (
            marks_service.list_console_unseen_marks()
        )

        reopened = await _navigate(app, pilot, "chat", expect="ChatScreen")
        await _wait_for_paint_and_read(
            reopened, marks_service, (conversation_id, receipt_id), final_content
        )
        assert store.active_session_id == turn_session_id
        assert _rendered_text(reopened).count(final_content) == 1
        assert not any(card.display for card in reopened.query("#chat-approval-card"))
        assert (conversation_id, receipt_id) not in (
            marks_service.list_console_unseen_marks()
        )
        # Visiting A acknowledges only A's terminal receipt. B's unresolved
        # review continues to own the app-wide marker.
        assert controller.has_pending_approval_round(approval_session.id)
        assert runtime.console_needs_attention is True
        assert app.console_needs_attention is True

        controller.switch_session(approval_session.id)
        await reopened._sync_native_console_chat_ui()

        def shown_text() -> str:
            # The previous chat's transcript stays mounted, but hidden.
            shown = [t for t in reopened.query(ConsoleTranscript) if t.display]
            assert len(shown) == 1
            return _rendered_text(SimpleNamespace(query=lambda _kind: shown))

        # That sync leaves the work to a paint already running, if any.
        await _settle(lambda: final_content not in shown_text(), _STEP_SECONDS)
        assert final_content not in shown_text()
        # A worker draws the card.
        await _settle(
            lambda: any(c.display for c in reopened.query("#chat-approval-card")),
            _STEP_SECONDS,
        )
        assert any(card.display for card in reopened.query("#chat-approval-card"))

        controller.resolve_pending_approval(
            {"builtin__write_file": "deny"},
            round_id=approval_round_id,
        )
        await asyncio.to_thread(approval_thread.join, _STEP_SECONDS)
        assert not approval_thread.is_alive()
        approval_round_id = None
        assert not controller.has_pending_approval_round(approval_session.id)
        assert runtime.recompute_console_attention(force_projection=True) is False
        await _settle(lambda: not app.console_needs_attention, _STEP_SECONDS)
        assert app.console_needs_attention is False

    if approval_thread is not None and approval_thread.is_alive():
        if approval_round_id is not None:
            controller.resolve_pending_approval(
                {"builtin__write_file": "deny"},
                round_id=approval_round_id,
            )
        await asyncio.to_thread(approval_thread.join, _STEP_SECONDS)
