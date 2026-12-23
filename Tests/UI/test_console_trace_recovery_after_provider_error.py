"""TASK-33621.5/.6: a provider error, then the automatic retry's trace fails.

The send goes out once, the provider answers HTTP 429, and the agent's
in-place retry then cannot reserve its trace call, so it pauses on the
"Trace capture blocked" card before anything else is sent. It also holds the
ordinary send route's prompt mix-in tests (TASK-42655). Every test but the
copy table's mounts the real ``ChatScreen`` with its real controller, store,
agent loop, gateway, provider adapter and durable trace runtime on a
file-backed database. Only the HTTP response is fake, and only the retry's
reservation is made to fail, in one of the two ways it fails in the app:

* ``unknown``: SQLite refuses the reservation transaction ("database is
  locked", reproduced live by holding a write lock across the retry). The
  outcome of the reservation is unknown to the gateway.
* ``refused``: the reservation transaction itself refuses the retry
  (``trace_tool_chain_unavailable``, the refusal the review recorded) and
  rolls back, so nothing was reserved.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from textual.widgets import Button, Static

from Tests.UI.test_console_blocked_send_recovery import (
    _assistant_texts,
    _frame_rows,
    _mounted_console,
    _send,
    _settle_workers,
    _until,
    _until_completed,
)
from Tests.UI.test_console_provider_error_copy import (
    HTTP_REPLY,
    answer_http,
    real_provider_adapter,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_DISPATCH_NOT_HELD_REASON,
    CONSOLE_DISPATCH_UNREADABLE_REASON,
    CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON,
    ConsoleMessageRole,
    ConsoleRunStatus,
    console_dispatch_recovery_from_checkpoint,
)
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleDispatchCheckpointState,
)
from tldw_chatbook.Chat.console_prompt_queue import PromptQueueMode
from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError
from tldw_chatbook.Chat.console_trace_native_reader import ConsoleTraceNativeReader
from tldw_chatbook.Chat.console_trace_repository import ConsoleTraceRepository
from tldw_chatbook.UI.Console_Modules.provider_continuation_recovery import (
    TraceCallRecoveryCallout,
)
from tldw_chatbook.Widgets.Console.console_send_authority_summary import (
    project_console_send_authority,
)
from Tests.Chat.console_controller_factory import bound_app

pytestmark = pytest.mark.bootstrap_profile

DRAFT = "Name one color"


def fail_the_retry_reservation(
    h, monkeypatch, kind: str, nth: tuple[int, ...] = (2,)
) -> list[object]:
    """Make the ``nth`` trace reservations (the agent's retry) fail as ``kind``."""
    gateway = h.controller.provider_gateway
    factory = gateway._trace_call_boundary_factory
    routes: list[object] = []
    refusing = SimpleNamespace(active=False)
    original_lookup = ConsoleTraceRepository.get_call_by_logical_identity

    def lookup(self, *args, **kwargs):
        # Inside the reservation transaction: the retry finds no previous
        # call, which the factory refuses as ``trace_tool_chain_unavailable``.
        return None if refusing.active else original_lookup(self, *args, **kwargs)

    monkeypatch.setattr(ConsoleTraceRepository, "get_call_by_logical_identity", lookup)

    def flaky(request, resolution, route):
        routes.append(route)
        if len(routes) not in nth:
            return factory(request, resolution, route)
        if kind == "unknown":
            raise sqlite3.OperationalError("database is locked")
        if kind == "dispatch_unknown":
            # A reservation whose dispatch read-back failed: the request may
            # have gone out, so this one is the genuine unknown delivery.
            raise TraceCallPersistenceError(
                boundary=SimpleNamespace(dispatch_outcome="unknown")
            )
        refusing.active = True
        try:
            return factory(request, resolution, route)
        finally:
            refusing.active = False

    monkeypatch.setattr(gateway, "_trace_call_boundary_factory", flaky)
    return routes


async def paused_after_429(h, monkeypatch, kind: str, posts: list[str]):
    real_provider_adapter(h, monkeypatch)
    answer_http(monkeypatch, [429, 200], posts)
    routes = fail_the_retry_reservation(h, monkeypatch, kind)
    await _send(h, DRAFT)
    callout = h.console.query_one(TraceCallRecoveryCallout)
    await _until(
        h.pilot,
        lambda: callout.display,
        timeout=30.0,
        what=f"no recovery card: {h.controller.run_state}",
    )
    assert len(posts) == 1, posts  # the 429; the retry was never sent
    assert len(routes) == 2, routes
    return callout


def visible_text(h) -> str:
    return " ".join(" ".join(_frame_rows(h.host)).split())


def record_bodies(monkeypatch, hold=None) -> list[str]:
    """Record each provider request's body; ``hold`` waits out the first one."""
    import requests

    bodies: list[str] = []
    answered = requests.adapters.HTTPAdapter.send

    def record(self, request, **kwargs):
        body = request.body or b""
        bodies.append(body.decode() if isinstance(body, bytes) else body)
        if hold is not None and len(bodies) == 1:
            # Longer than the waits below take under load; the test releases it.
            hold.wait(120)
        return answered(self, request, **kwargs)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", record)
    return bodies


def _request(body: str) -> dict:
    """A request body without its workspace note.

    A Send reads the note from the app's workspace registry and a Retry from
    the process-wide one. They are one database in the app but not here, so a
    workspace another test left in the shared profile made the notes differ.
    """
    request = json.loads(body)
    system = request["messages"][0]
    assert system["role"] == "system"
    system["content"] = system["content"].partition("Note: This session is ")[0]
    return request


async def unknown_delivery(h, text: str = DRAFT) -> None:
    """Send ``text`` and wait for the unknown-delivery card."""
    await _send(h, text)
    await _until(
        h.pilot,
        lambda: h.store.dispatch_recovery_for_presentation(h.session.id) is not None,
        timeout=30.0,
        what=f"no unknown-delivery owner: {h.controller.run_state}",
    )
    await h.console._sync_native_console_chat_ui()
    await h.pilot.pause(0.3)


async def press(h, callout, action: str) -> None:
    button = callout.query_one(f"#console-trace-{action}", Button)
    button.focus()
    await h.pilot.pause(0.2)
    await h.pilot.press("enter")
    await _settle_workers(h)
    await h.console._sync_native_console_chat_ui()
    await h.pilot.pause(0.3)


def header_label(h) -> str:
    return h.console._build_console_workbench_state(
        h.console._build_console_control_state(None)
    ).header.status_label


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["unknown", "refused"])
async def test_the_card_leads_with_the_provider_error_it_follows(
    tmp_path, monkeypatch, kind
):
    """.5 AC#1/#2/#4: status and meaning first, the trace problem second."""
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        callout = await paused_after_429(h, monkeypatch, kind, posts)

        text = visible_text(h)
        assert "provider was not contacted" not in text
        assert "OpenAI returned HTTP 429 (rate limit exceeded)" in text
        assert "Impact: OpenAI was contacted" in text
        assert "the automatic retry was not sent" in text
        retry = callout.query_one("#console-trace-retry", Button)
        assert retry.display and str(retry.label) == "Retry"
        assert retry.variant == "primary"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["unknown", "refused"])
async def test_send_without_capture_dispatches_the_turn(tmp_path, monkeypatch, kind):
    """.6 AC#2/#3: no false unknown-delivery panel; the turn is answered."""
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        callout = await paused_after_429(h, monkeypatch, kind, posts)

        await press(h, callout, "send-without")
        await _until(
            h.pilot,
            lambda: h.controller.run_state.status is ConsoleRunStatus.COMPLETED,
            timeout=30.0,
            what=f"the send did not complete: {h.controller.run_state}",
        )
        await h.console._sync_native_console_chat_ui()
        await h.pilot.pause(0.3)

        assert len(posts) == 2, posts
        assert _assistant_texts(h) == [HTTP_REPLY]
        assert h.store.dispatch_recovery_for_presentation(h.session.id) is None
        assert "delivery status is unknown" not in visible_text(h)


@pytest.mark.asyncio
async def test_retry_reruns_capture_when_nothing_was_reserved(tmp_path, monkeypatch):
    """.6 AC#2: Retry capture re-runs the captured send and it is answered."""
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        callout = await paused_after_429(h, monkeypatch, "refused", posts)

        await press(h, callout, "retry")
        await _until(
            h.pilot,
            lambda: h.controller.run_state.status is ConsoleRunStatus.COMPLETED,
            timeout=30.0,
            what=f"the retry did not complete: {h.controller.run_state}",
        )
        await h.console._sync_native_console_chat_ui()
        await h.pilot.pause(0.3)

        assert len(posts) == 2, posts
        assert _assistant_texts(h) == [HTTP_REPLY]
        assert "delivery status is unknown" not in visible_text(h)
        with h.database.transaction() as cursor:
            states = [
                row[0]
                for row in cursor.execute(
                    "SELECT state FROM console_trace_calls ORDER BY created_at"
                ).fetchall()
            ]
        assert states == ["error", "complete"], states


@pytest.mark.asyncio
async def test_retry_reshows_the_capture_error_when_the_reservation_is_unknown(
    tmp_path, monkeypatch
):
    """.6 AC#2: an unconfirmed reservation keeps the card, never 'unknown delivery'."""
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        callout = await paused_after_429(h, monkeypatch, "unknown", posts)

        await press(h, callout, "retry")

        assert len(posts) == 1, posts
        assert callout.display
        status = str(callout.query_one("#console-trace-status", Static).render())
        assert "could not be confirmed" in status, status
        assert h.store.dispatch_recovery_for_presentation(h.session.id) is None
        assert "delivery status is unknown" not in visible_text(h)
        assert header_label(h) == "Blocked"
        # Review follow-up: Capture-On Retry cannot succeed from here, so
        # the action the status line names leads instead.
        retry = callout.query_one("#console-trace-retry", Button)
        send_without = callout.query_one("#console-trace-send-without", Button)
        assert retry.variant != "primary"
        assert send_without.variant == "primary"

        await press(h, callout, "send-without")
        await _until(
            h.pilot,
            lambda: h.controller.run_state.status is ConsoleRunStatus.COMPLETED,
            timeout=30.0,
            what=f"the send did not complete: {h.controller.run_state}",
        )
        assert len(posts) == 2, posts


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["unknown", "refused"])
async def test_cancel_send_discards_the_turn_and_returns_the_draft(
    tmp_path, monkeypatch, kind
):
    """.6 AC#1: Cancel works even when the reservation status is unknown."""
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        callout = await paused_after_429(h, monkeypatch, kind, posts)
        h.console._console_composer_or_none().load_draft("")

        await press(h, callout, "cancel")

        assert not callout.display
        assert "Trace reservation status is unavailable" not in visible_text(h)
        assert h.console._console_composer_or_none().draft_text() == DRAFT
        assert len(posts) == 1
        assert h.controller.trace_call_recovery_preparation() is None
        assert h.store.dispatch_recovery_for_presentation(h.session.id) is None
        assert h.controller.run_state.status is ConsoleRunStatus.STOPPED
        assert header_label(h) != "Blocked"


@pytest.mark.asyncio
async def test_an_unknown_delivery_reads_as_local_and_blocks_the_header(
    tmp_path, monkeypatch
):
    """.6 AC#3/#4: a genuine unknown delivery after a 429.

    The retry's dispatch read-back failed, so it may have gone out: this is
    the one case the duplicate-request warning is for. The session is local,
    so the panel never says "on the source device", and the header chip
    says Blocked with the composer, rail and Inspect handle. (Its Retry
    anyway's busy state is pinned in ``test_console_dispatch_recovery.py``;
    pressing it is the next test.)
    """
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [429, 200], posts)
        fail_the_retry_reservation(h, monkeypatch, "dispatch_unknown")
        await unknown_delivery(h)

        text = visible_text(h)
        assert "Response delivery status is unknown." in text
        assert "may send a duplicate request" in text
        assert "on the source device" not in text
        assert "Send blocked — resolve response recovery first" in text
        assert header_label(h) == "Blocked"
        assert project_console_send_authority(
            h.console._build_console_inspector_state(None)
        ).run.startswith("Blocked")


@pytest.mark.asyncio
async def test_retry_anyway_redispatches_a_genuine_unknown_delivery(
    tmp_path, monkeypatch
):
    """.6 AC#5 / .70 AC#1, AC#3: Retry anyway after a 429 and an unknown delivery.

    The composer send changed no row on its way out, so its request can be
    rebuilt exactly and Retry anyway is offered enabled. Pressing it sends
    exactly the same request once and the reply arrives. The trace holds it as
    a call of the turn, and the next messages are captured (.171).
    """
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [429, 200], posts)
        bodies = record_bodies(monkeypatch)
        fail_the_retry_reservation(h, monkeypatch, "dispatch_unknown")
        await unknown_delivery(h)
        assert len(posts) == 1, posts  # only the 429 went out

        retry = h.console.query_one("#console-dispatch-recovery-retry_anyway", Button)
        assert retry.display and not retry.disabled, visible_text(h)
        assert CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON not in str(retry.tooltip)
        retry.focus()
        await h.pilot.pause(0.2)
        await h.pilot.press("enter")
        await _until(
            h.pilot,
            lambda: h.controller.run_state.status is ConsoleRunStatus.COMPLETED,
            timeout=30.0,
            what=f"Retry anyway did not complete: {h.controller.run_state}",
        )
        await h.console._sync_native_console_chat_ui()
        await h.pilot.pause(0.3)

        assert len(posts) == 2, posts
        assert _request(bodies[1]) == _request(bodies[0])
        assert _assistant_texts(h) == [HTTP_REPLY]
        assert h.store.dispatch_recovery_for_presentation(h.session.id) is None
        assert "delivery status is unknown" not in visible_text(h)
        assert _traced_messages(h) == _request(bodies[1])["messages"][1:]
        await _the_next_messages_are_captured(h, "error", "complete")


def _call_states(h) -> list[str]:
    with h.database.transaction() as cursor:
        return [
            row[0]
            for row in cursor.execute(
                "SELECT state FROM console_trace_calls ORDER BY rowid"
            ).fetchall()
        ]


def _traced_messages(h) -> list[dict]:
    """The latest trace call's rebuilt request, without the system prompt."""
    with h.database.transaction() as cursor:
        (turn,) = cursor.execute(
            "SELECT turn_id FROM console_trace_calls ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    calls = ConsoleTraceNativeReader(h.database).read_calls(turn)
    return [dict(row) for row in calls[-1].capture.request["messages_payload"]]


async def _settled_calls(h, *states: str) -> None:
    """The trace settles a call just after its run completes."""
    await _until(
        h.pilot,
        lambda: _call_states(h) == list(states),
        timeout=30.0,
        what=f"the trace calls are {_call_states(h)}, not {states}",
    )


async def _the_next_messages_are_captured(h, *states: str) -> None:
    """Two more messages complete, each with its own trace call."""
    await _settled_calls(h, *states)
    for text in ("And another", "And one more"):
        await _send(h, text)
        await _until_completed(h)
        states = (*states, "complete")
        await _settled_calls(h, *states)


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["reservation", "binding"])
async def test_a_refused_retry_anyway_shows_why_and_can_be_pressed_again(
    tmp_path, monkeypatch, how
):
    """.171: the trace refuses a Retry anyway before dispatch: nothing is sent,
    the card stays, a notice says how to send, and the next press answers,
    traced."""
    from Tests.Chat.test_console_trace_action_calls import (
        _refuse_next_binding,
        _refuse_next_reservation,
    )
    from tldw_chatbook.Chat.console_action_capture import ACTION_NOT_SENT_COPY

    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [429, 200], posts)
        with monkeypatch.context() as patch:
            fail_the_retry_reservation(h, patch, "dispatch_unknown")
            await unknown_delivery(h)
        notices = _notices(h, monkeypatch)

        async def press_retry_anyway():
            retry = h.console.query_one(
                "#console-dispatch-recovery-retry_anyway", Button
            )
            assert retry.display and not retry.disabled, visible_text(h)
            retry.focus()
            await h.pilot.pause(0.2)
            await h.pilot.press("enter")

        with monkeypatch.context() as patch:
            (_refuse_next_reservation if how == "reservation" else _refuse_next_binding)(
                patch
            )
            await press_retry_anyway()
            await _until(
                h.pilot,
                lambda: h.controller.run_state.visible_copy == ACTION_NOT_SENT_COPY,
                timeout=30.0,
                what=f"no refusal: {h.controller.run_state}",
            )
            await _settle_workers(h)
        await h.console._sync_native_console_chat_ui()
        await h.pilot.pause(0.3)
        assert len(posts) == 1, posts
        assert "delivery status is unknown" in visible_text(h)
        assert notices == [ACTION_NOT_SENT_COPY]

        await press_retry_anyway()
        await _until_completed(h)

        assert len(posts) == 2, posts
        assert _assistant_texts(h) == [HTTP_REPLY]
        await _the_next_messages_are_captured(
            h, "error", *["not_dispatched"] * (how == "binding"), "complete"
        )


def select_a_mixin(h, monkeypatch):
    """Select one literal mix-in through the app's real mix-in service.

    Returns its stub Library scope and the record the mix-in comes from.
    """
    from Tests.Chat.test_console_prompt_mixin_admission import A, Scope
    from tldw_chatbook.Chat.console_prompt_mixins import (
        MixinPreferences,
        MixinSelection,
    )

    scope = Scope()
    scope.release.set()
    scope.records[A.record_uuid]["prompt_definition"]["body"] = "body A"
    from Tests.Chat.console_controller_factory import bind_app

    app = bound_app(h.controller)
    monkeypatch.setattr(app, "prompt_scope_service", scope, raising=False)
    bind_app(h.controller, app)
    service = h.controller.prompt_mixin_service()
    service.replace_preferences(
        h.session.id,
        expected_revision=service.preferences(h.session.id).revision,
        value=MixinPreferences(entries=(MixinSelection(A, True, "A", "before"),)),
    )
    return scope, scope.records[A.record_uuid]


def search_automatically(h) -> list[str]:
    """Put the chat on Automatic Library, returning the seeded notes in turn.

    Returns the queries searched for. A found text is a saved note's, which the
    app's own evidence capture authorizes.
    """
    from Tests.Chat.test_console_automatic_library_preparation import _row
    from Tests.UI.app_factory import swap_app_aliases
    from tldw_chatbook.Chat.console_library_policy import (
        ConsoleAssistantLibraryAccess,
        ConsoleAutoRetrieve,
        ConsoleLibraryPolicyCandidate,
    )

    remaining = [
        [] if text is None else [_row(text, note_id)]
        for text, note_id in h.seeded_evidence
    ]
    queries: list[str] = []

    async def search(query, *_args, **_kwargs):
        queries.append(query)
        return {"runtime_backend": "local", "results": remaining.pop(0)}

    swap_app_aliases(
        bound_app(h.controller),
        chachanotes_db=h.database,
        library_rag_search_service=SimpleNamespace(search=search),
    )
    h.store.stage_session_library_policy(
        h.session.id,
        ConsoleLibraryPolicyCandidate(
            auto_retrieve=ConsoleAutoRetrieve.AUTOMATIC,
            assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
        ),
    )
    return queries


#: What a send can change on its way out, and its mark in the request.
REQUEST_CHANGES = {
    "mixin": "body A",
    "mixin-ordinary-route": "body A",
    "skill": "SKILL-BODY",
    "chat-dictionary": "Name one shade",
    "world-info": "WORLD-INFO",
    "file-reference": "FILE-TEXT",
    "automatic-mixin": "body A",
    "automatic-chat-dictionary": "Name one shade",
}


def _change_the_request(h, monkeypatch, how: str) -> None:
    """Make the next send change its rows on the way to the provider.

    Every change is applied where the app applies it. A chat dictionary that
    swaps a word for one of the same length changes neither the row count nor
    the request's size.
    """
    if how.startswith("mixin"):
        select_a_mixin(h, monkeypatch)
        if how == "mixin-ordinary-route":
            _ordinary_route(h, monkeypatch)
    elif how == "chat-dictionary":
        h.controller._chat_dictionary_applier = lambda _chat, text, *_frozen: (
            text.replace("color", "shade")
        )
    elif how == "world-info":
        h.controller._world_info_applier = lambda _chat, text, *_rest: (
            f"{text}\n\nWORLD-INFO"
        )
    elif how == "skill":
        apply = h.controller._apply_skill_substitution

        async def substituted(rows, *args, **kwargs):
            rows, *rest = await apply(rows, *args, **kwargs)
            rows = [*rows[:-1], {**rows[-1], "content": "SKILL-BODY"}]
            return (rows, *rest)

        monkeypatch.setattr(h.controller, "_apply_skill_substitution", substituted)


@pytest.mark.asyncio
@pytest.mark.parametrize("how", list(REQUEST_CHANGES))
async def test_retry_anyway_is_disabled_when_the_send_changed_its_rows(
    tmp_path, monkeypatch, how
):
    """.70 (owner decision 2026-11-28): Retry is offered only for exact rebuilds.

    Retry rebuilds the saved rows alone, so it used to resend the turn without
    its mix-ins, skill, chat dictionaries, world info or ``@file``. The button
    is now disabled with its reason, for the never-sent card's Retry response
    too, which a restart rebuilds the same way. Evidence an Automatic Library
    search found beside one of them changes nothing.
    """
    from tldw_chatbook.Tools.workspace_file_roots import run_file_sandbox

    (tmp_path / "colors.txt").write_text("FILE-TEXT")
    draft = f"{DRAFT} from @colors.txt" if how == "file-reference" else DRAFT
    automatic = how.startswith("automatic-")
    evidence = ("EVIDENCE", "EVIDENCE") if automatic else ()
    async with _mounted_console(tmp_path, monkeypatch, (160, 52), evidence_notes=evidence) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        how_changed = how
        if automatic:
            how_changed = how.removeprefix("automatic-")
            search_automatically(h)
        # A dictionary or world book applies once the chat has been saved.
        saved = how_changed in ("chat-dictionary", "world-info")
        answer_http(monkeypatch, [200] * saved + [429, 200], posts)
        bodies = record_bodies(monkeypatch)
        if saved:
            await _send(h, "Hello")
            await _until_completed(h)
        _change_the_request(h, monkeypatch, how_changed)
        await h.pilot.pause(0.3)
        fail_the_retry_reservation(h, monkeypatch, "dispatch_unknown")
        with run_file_sandbox(tmp_path):
            await unknown_delivery(h, draft)
        assert REQUEST_CHANGES[how] in bodies[-1]
        assert ("EVIDENCE" in bodies[-1]) is automatic
        sent = len(posts)

        retry = h.console.query_one("#console-dispatch-recovery-retry_anyway", Button)
        assert retry.display and retry.disabled, visible_text(h)
        assert str(retry.tooltip) == CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON
        result = await h.controller.retry_dispatch_recovery(h.session.id)
        assert (result.accepted, result.visible_copy) == (
            False,
            CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON,
        )
        assert len(posts) == sent, posts
        checkpoint = h.store.dispatch_recovery_for_session(h.session.id).checkpoint
        never_sent = console_dispatch_recovery_from_checkpoint(
            replace(checkpoint, state=ConsoleDispatchCheckpointState.ACCEPTED)
        )
        response, discard = never_sent.actions
        assert (response.label, response.enabled) == ("Retry response", False)
        assert discard.enabled
        with h.database.transaction() as cursor:  # what a restart reads
            saved_flags = cursor.execute(
                "SELECT reconstructability_json FROM console_dispatch_checkpoints"
            ).fetchone()[0]
        assert json.loads(saved_flags)["evidence_reconstructable"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["FIRST-EVIDENCE", None], ids=["found", "no-match"])
async def test_retry_anyway_searches_an_automatic_library_again(
    tmp_path, monkeypatch, first
):
    """.70 (owner decision 2026-11-29): Automatic evidence never disables Retry.

    The button is enabled whether or not the first search found anything, and
    pressing it searches the Library again: the request carries what that
    search finds, and nothing of the first one's.
    """
    async with _mounted_console(
        tmp_path, monkeypatch, (160, 52), evidence_notes=(first, "SECOND-EVIDENCE")
    ) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [429, 200], posts)
        bodies = record_bodies(monkeypatch)
        queries = search_automatically(h)
        fail_the_retry_reservation(h, monkeypatch, "dispatch_unknown")
        await unknown_delivery(h)
        assert (queries, len(posts)) == ([DRAFT], 1)
        assert bodies[0].count("FIRST-EVIDENCE") == (first is not None)

        retry = h.console.query_one("#console-dispatch-recovery-retry_anyway", Button)
        assert retry.display and not retry.disabled, visible_text(h)
        assert CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON not in str(retry.tooltip)
        retry.focus()
        await h.pilot.pause(0.2)
        await h.pilot.press("enter")
        await _until_completed(h)

        assert (queries, len(posts)) == ([DRAFT] * 2, 2)
        assert bodies[1].count("SECOND-EVIDENCE") == 1
        assert "FIRST-EVIDENCE" not in bodies[1]
        assert bodies[1].count(DRAFT) == bodies[0].count(DRAFT)
        assert _assistant_texts(h) == [HTTP_REPLY]
        # .171: the trace holds that request as a call of the turn.
        await _settled_calls(h, "error", "complete")
        assert _traced_messages(h) == _request(bodies[1])["messages"][1:]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "draft",
    ["/notacommand hi", "$x costs", ""],
    ids=["slash", "skill-sigil", "image-only"],
)
async def test_retry_anyway_never_searches_for_what_a_send_does_not(
    tmp_path, monkeypatch, draft
):
    """.70: a message starting with ``/`` or ``$``, or with no text, is never
    searched for in an Automatic chat, so its Retry does not search either.

    (The control, plain text that is searched for again, is the test above.)
    """
    async with _mounted_console(
        tmp_path, monkeypatch, (160, 52), evidence_notes=("EVIDENCE", "EVIDENCE")
    ) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [429, 200], posts)
        bodies = record_bodies(monkeypatch)
        queries = search_automatically(h)
        fail_the_retry_reservation(h, monkeypatch, "dispatch_unknown")
        if not draft:
            from Tests.Chat.test_console_automatic_library_preparation import (
                _pending_image,
            )
            from Tests.UI.test_console_library_stop_received_send import _one_pixel_png
            from tldw_chatbook.Chat import (
                console_chat_controller,
                console_configuration_capture,
            )

            for module in (console_chat_controller, console_configuration_capture):
                monkeypatch.setattr(module, "is_vision_capable", lambda *_args: True)
            image = _pending_image("photo.png", _one_pixel_png())
            assert h.store.add_pending_attachment(h.session.id, image)
        await h.controller.submit_draft(draft, session_id=h.session.id)
        await h.console._sync_native_console_chat_ui()
        await h.pilot.pause(0.3)
        assert (queries, len(posts)) == ([], 1)

        retry = h.console.query_one("#console-dispatch-recovery-retry_anyway", Button)
        assert retry.display and not retry.disabled, visible_text(h)
        result = await h.controller.retry_dispatch_recovery(h.session.id)

        assert result.accepted, result.visible_copy
        assert (queries, len(posts)) == ([], 2)
        assert "EVIDENCE" not in bodies[1]
        assert _request(bodies[1]) == _request(bodies[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_is", "mixin"),
    [
        ("held", True),
        ("held", False),
        ("gone", True),
        ("gone", False),
        ("another controller's", True),
        ("another controller's", False),
    ],
    ids=["held", "plain-held", "gone", "plain-gone", "elsewhere", "plain-elsewhere"],
)
async def test_retry_response_resumes_the_request_the_app_still_holds(
    tmp_path, monkeypatch, request_is, mixin
):
    """.70: Retry of a never-sent turn is exact while its request is held.

    The turn was accepted and its dispatch failed to start, so nothing was
    sent. The app still holds the request as it was accepted, mix-ins and all,
    and Retry response sends that one. Once the request is gone (the chat was
    closed, the app restarted) Retry would rebuild it, so it is disabled unless
    the send was plain. It is disabled for any send while a controller that is
    not the chat's current one holds the request: its Retry would be refused.
    """
    offered = request_is == "held" or (request_is, mixin) == ("gone", False)
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [200], posts)
        bodies = record_bodies(monkeypatch)
        if mixin:
            select_a_mixin(h, monkeypatch)
            await h.pilot.pause(0.3)
        repository = h.store.persistence.console_dispatch_repository
        start = repository.cas_state
        failures = [RuntimeError("dispatch did not start")]

        def cas_state(*args, **kwargs):
            if failures:
                raise failures.pop()
            return start(*args, **kwargs)

        monkeypatch.setattr(repository, "cas_state", cas_state)
        await unknown_delivery(h)
        assert (posts, failures) == ([], [])
        assert "Response accepted; waiting for dispatch." in visible_text(h)
        recovery = h.store.dispatch_recovery_for_session(h.session.id)
        controller = h.controller
        if request_is == "gone":
            controller._retire_live_recovery_continuation(recovery)
        elif request_is != "held":
            controller = ConsoleChatController(
                store=h.store, provider_gateway=controller.provider_gateway
            )
        await h.console._sync_native_console_chat_ui()
        await h.pilot.pause(0.3)

        def retry_button():
            return h.console.query_one(
                "#console-dispatch-recovery-retry_response", Button
            )

        retry = retry_button()
        assert retry.display and retry.disabled is not offered, visible_text(h)
        if not offered:
            reason = (
                CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON
                if request_is == "gone"
                else CONSOLE_DISPATCH_NOT_HELD_REASON
            )
            assert str(retry.tooltip) == reason
            result = await controller.retry_dispatch_recovery(h.session.id)
            assert (result.accepted, result.visible_copy) == (False, reason)
            assert posts == []
            if request_is == "gone":
                return
            if mixin:  # Discard is refused there too, as on dev
                result = await controller.discard_dispatch_recovery(h.session.id)
                assert (result.accepted, result.visible_copy) == (False, reason)
                return
            # Its ledger goes: the plain send is rebuilt, so it is offered again.
            h.controller._retire_live_recovery_continuation(recovery)
            await h.console._sync_native_console_chat_ui()
            await h.pilot.pause(0.3)
            retry = retry_button()
            assert retry.display and not retry.disabled, visible_text(h)
        retry.focus()
        await h.pilot.pause(0.2)
        await h.pilot.press("enter")
        await _until_completed(h)

        assert len(posts) == 1, posts
        assert ("body A" in bodies[0]) is mixin and DRAFT in bodies[0]
        # A rebuilt request is an attempt of its own.
        assert _attempt_items(h) == [int(mixin)] * (1 + (request_is != "held"))
        assert h.store.dispatch_recovery_for_presentation(h.session.id) is None


@pytest.mark.asyncio
async def test_retry_anyway_can_be_tried_again_when_its_check_fails(
    tmp_path, monkeypatch
):
    """.70: a record that cannot be read sends nothing and says to try again."""
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [429, 200], posts)
        fail_the_retry_reservation(h, monkeypatch, "dispatch_unknown")
        await unknown_delivery(h)
        h.session.prompt_mixin_attempts.clear()  # as after a restart
        persistence = h.store.persistence
        read = persistence.get_conversation_mixin_attempt

        def locked(*_args, **_kwargs):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(persistence, "get_conversation_mixin_attempt", locked)
        result = await h.controller.retry_dispatch_recovery(h.session.id)
        assert (result.accepted, result.visible_copy) == (
            False,
            CONSOLE_DISPATCH_UNREADABLE_REASON,
        )
        assert "Try again" in result.visible_copy
        assert len(posts) == 1, posts

        monkeypatch.setattr(persistence, "get_conversation_mixin_attempt", read)
        retried = await h.controller.retry_dispatch_recovery(h.session.id)
        assert retried.accepted, retried.visible_copy
        assert len(posts) == 2, posts


@pytest.mark.asyncio
async def test_retry_anyway_keeps_focus_when_the_console_restores_focus(
    tmp_path, monkeypatch
):
    """A late focus restore moved the keyboard from Retry anyway to the composer.

    The Console restores focus when it finishes attaching and on each return
    to it. The recovery card belonged to no pane, so on a slow start Enter on
    Retry anyway sent the empty draft instead (red in CI on 2026-12-24).
    """
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [429], posts)
        fail_the_retry_reservation(h, monkeypatch, "dispatch_unknown")
        await unknown_delivery(h)

        retry = h.console.query_one("#console-dispatch-recovery-retry_anyway", Button)
        h.console.set_focus(retry)
        h.console._restore_console_workbench_focus()
        await h.pilot.pause(0.2)

        assert h.console.focused is retry


@pytest.mark.asyncio
async def test_a_retry_anyway_that_stopped_before_its_reply_can_be_pressed_again(
    tmp_path, monkeypatch
):
    """.70: a Retry anyway that fails after it saved its attempt, with no reply.

    The retry's attempt is saved on the reply's row before the provider is
    entered. Putting the recovery card back restored the row's old attempt in
    memory, so the next press refused ("The original request could not be
    checked") until the chat was reopened. Capture is off and no mix-in is
    selected: neither the trace nor a mix-in is involved.
    """
    from tldw_chatbook.Chat.console_chat_store import ConsoleDispatchSettlementError

    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [200], posts)
        h.store.replace_session_trace_privacy_override(
            h.session.id,
            capture_enabled=False,
            pii_redaction_enabled=None,
            expected_policy_revision=h.controller.capture_policy_snapshot(
                h.session.id
            ).policy_revision,
        )
        run_agent_reply = h.controller._run_agent_reply
        failures = ["the send", "the retry"]

        async def stop_before_the_reply(*args, **kwargs):
            if not failures:
                return await run_agent_reply(*args, **kwargs)
            if failures.pop(0) == "the send":
                await kwargs["before_provider_dispatch"]()  # delivery now unknown
            else:
                # What the failed attempt changed on the row does not outlive it.
                row = h.store._message_or_raise(kwargs["assistant_message_id"])
                row.metadata = replace(row.metadata, engine="leaked")
                row.evidence_source_count = 7
            raise ConsoleDispatchSettlementError("settlement failed")

        monkeypatch.setattr(h.controller, "_run_agent_reply", stop_before_the_reply)
        await unknown_delivery(h)
        recovery = h.store.dispatch_recovery_for_session(h.session.id)
        reply_id = recovery.assistant_message_id
        before = h.store.get_message(reply_id)
        first = before.metadata.mixin_attempt_id
        assert (first, failures) == (recovery.checkpoint.attempt_id, ["the retry"])

        async def press_retry_anyway():
            retry = h.console.query_one(
                "#console-dispatch-recovery-retry_anyway", Button
            )
            assert retry.display and not retry.disabled, visible_text(h)
            retry.focus()
            await h.pilot.pause(0.2)
            await h.pilot.press("enter")

        await press_retry_anyway()
        await _until(
            h.pilot, lambda: not failures, timeout=30.0, what="the retry did not start"
        )
        await _settle_workers(h)
        await h.console._sync_native_console_chat_ui()
        await h.pilot.pause(0.3)

        # The card is back, and the row is as it was but for its saved attempt.
        assert "delivery status is unknown" in visible_text(h)
        after = h.store.get_message(reply_id)
        retried = after.metadata.mixin_attempt_id
        assert after == replace(
            before, metadata=replace(before.metadata, mixin_attempt_id=retried)
        )
        with h.database.transaction() as cursor:
            saved = cursor.execute(
                "SELECT metadata_json FROM messages WHERE id = ?", (reply_id,)
            ).fetchone()[0]
        assert retried == json.loads(saved)["mixin_attempt_id"] != first
        assert posts == []

        await press_retry_anyway()
        await _until_completed(h)

        assert len(posts) == 1, posts
        assert _assistant_texts(h) == [HTTP_REPLY]
        assert h.store.dispatch_recovery_for_presentation(h.session.id) is None
        with h.database.transaction() as cursor:  # each replaces the one before it
            attempts = cursor.execute(
                "SELECT retry_of_attempt_id FROM console_prompt_mixin_attempts "
                "ORDER BY rowid"
            ).fetchall()
        assert [row[0] for row in attempts] == [None, first, retried]


@pytest.mark.asyncio
async def test_a_checkpoint_that_calls_a_mixin_send_rebuildable_is_not_retried(
    tmp_path, monkeypatch
):
    """A checkpoint an earlier build saved can call a mix-in send rebuildable.

    Its Retry is refused when it is pressed, so it never records an empty
    replacement that a later Retry of the reply would read as the original.
    """
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [429, 200], posts)
        select_a_mixin(h, monkeypatch)
        await h.pilot.pause(0.3)
        fail_the_retry_reservation(h, monkeypatch, "dispatch_unknown")
        await unknown_delivery(h)
        recovery = h.store.dispatch_recovery_for_session(h.session.id)
        checkpoint = recovery.checkpoint
        h.store._dispatch_recoveries_by_session[h.session.id] = (
            console_dispatch_recovery_from_checkpoint(
                replace(
                    checkpoint,
                    reconstructability=replace(
                        checkpoint.reconstructability, evidence_reconstructable=True
                    ),
                )
            )
        )

        result = await h.controller.retry_dispatch_recovery(h.session.id)

        assert (result.accepted, result.visible_copy) == (
            False,
            CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON,
        )
        assert len(posts) == 1, posts
        assert _attempt_items(h) == [1]
        original = await h.controller.prompt_mixin_service().retry_snapshot(
            h.session.id, assistant_message_id=recovery.assistant_message_id
        )
        assert [item.definition.body for item in original.items] == ["body A"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mixin", "regenerate"),
    [(False, "traced"), (True, "traced"), (True, None), (True, "capture-off")],
    ids=[
        "no-mixin-regenerate",
        "mixin-regenerate",
        "mixin-next-turn",
        "mixin-regenerate-capture-off",
    ],
)
async def test_a_recovered_retry_keeps_regenerate_and_the_next_turn_captured(
    tmp_path, monkeypatch, mixin, regenerate
):
    """.6 AC#2: a turn recovered by Retry stays usable with capture on.

    Retry answers in a second run of the turn's one mix-in attempt, which
    keeps its first (failed) trace call. With a mix-in selected, the next
    turn's trace admission must still prove the recovered answer: through
    the turn's surface lineage, and after a Regenerate sent with capture off
    (the one-time choice), through the attempt binding the Retry kept (an
    operational replacement). A traced Regenerate (TASK-42560) re-records the
    turn, so the next turn is planned from its run instead.
    """
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        if mixin:
            select_a_mixin(h, monkeypatch)
            await h.pilot.pause(0.3)
        posts: list[str] = []
        callout = await paused_after_429(h, monkeypatch, "refused", posts)
        await press(h, callout, "retry")
        await _until(
            h.pilot,
            lambda: h.controller.run_state.status is ConsoleRunStatus.COMPLETED,
            timeout=30.0,
            what=f"the retry did not complete: {h.controller.run_state}",
        )
        if regenerate == "capture-off":
            h.controller.set_next_trace_privacy(
                h.session.id,
                capture_enabled=False,
                pii_redaction_enabled=None,
                expected_policy_revision=h.controller.capture_policy_snapshot(
                    h.session.id
                ).policy_revision,
            )
        if regenerate:
            reply = [
                m
                for m in h.store.messages_for_session(h.session.id)
                if m.role is ConsoleMessageRole.ASSISTANT
            ][-1]
            assert (await h.controller.regenerate_message(reply.id)).accepted
        await _send(h, "Name another color")
        await _until(
            h.pilot,
            lambda: h.controller.run_state.status is ConsoleRunStatus.COMPLETED,
            timeout=30.0,
            what=f"the next turn did not complete: {h.controller.run_state}",
        )

        # 429, Retry, [Regenerate,] next turn: the next turn was sent.
        assert len(posts) == (4 if regenerate else 3), posts
        with h.database.transaction() as cursor:
            states = [
                row[0]
                for row in cursor.execute(
                    "SELECT state FROM console_trace_calls ORDER BY created_at"
                ).fetchall()
            ]
            attempts = cursor.execute(
                "SELECT replaces_attempt_id IS NOT NULL, expected_item_count "
                "FROM console_prompt_mixin_attempts ORDER BY rowid"
            ).fetchall()
        # The next turn was captured: its call is the last, complete. Since
        # TASK-42560 (ADR-337 amendment 2026-11-26) a captured Regenerate is
        # traced too, so it adds a complete call before the next turn's; one
        # sent with capture off adds none.
        traced = 3 if regenerate == "traced" else 2
        assert states == ["error"] + ["complete"] * traced, states
        assert sum(row[0] for row in attempts) == int(bool(regenerate))
        assert {row[1] for row in attempts} == {int(mixin)}, attempts


def _ordinary_route(h, monkeypatch) -> list[object]:
    """Send down the ordinary route, as before the stop's arrival read lands."""
    from tldw_chatbook.UI.Console_Modules import emergency_stop_hold

    declined: list[object] = []
    monkeypatch.setattr(
        emergency_stop_hold,
        "received_send_held",
        lambda screen: declined.append(screen) or True,
    )
    return declined


async def _press_send(h, text: str) -> None:
    """Press Send without waiting for the turn to retire (it may queue)."""
    h.console._session._sync_console_session_draft()
    h.console._console_composer_or_none().load_draft(text)
    await asyncio.wait_for(
        h.console._send_console_message_from_visible_action(
            session_id=h.store.active_session_id
        ),
        10,
    )


def _notices(h, monkeypatch) -> list[str]:
    notices: list[str] = []
    notify = h.console.app_instance.notify

    def record(message, *args, **kwargs):
        notices.append(str(message))
        return notify(message, *args, **kwargs)

    monkeypatch.setattr(h.console.app_instance, "notify", record)
    return notices


def _attempt_items(h) -> list[int]:
    with h.database.transaction() as cursor:
        return [
            row[0]
            for row in cursor.execute(
                "SELECT expected_item_count FROM console_prompt_mixin_attempts "
                "ORDER BY rowid"
            ).fetchall()
        ]


def _nothing_was_sent_or_saved(h, posts: list[str]) -> None:
    assert posts == []
    assert h.store.messages_for_session(h.session.id) in ([], ())
    with h.database.transaction() as cursor:
        for table in (
            "messages",
            "console_prompt_mixin_attempts",
            "console_trace_calls",
            "console_dispatch_checkpoints",
        ):
            count = cursor.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            assert count == 0, (table, count)


def _cold_skill_trust(h) -> None:
    """Forget the skill trust service, so the capture defers its skill read."""
    app = h.console.app_instance
    vars(app)["_local_skill_trust_service"] = None
    vars(app._skills_scope_service.local_service)["_trust_service"] = None


async def _prepare_skill_trust(h, trust: str) -> None:
    """Finish startup before selecting the capture path for this send."""
    from tldw_chatbook.Chat.console_configuration_preparation import (
        publish_cold_skill_trust,
    )

    await publish_cold_skill_trust(h.console.app_instance)
    if trust == "cold":
        _cold_skill_trust(h)


def _layout(h) -> tuple[int, list[str]]:
    """The chat's preference revision and its mix-ins' placements."""
    preferences = h.controller.prompt_mixin_service().preferences(h.session.id)
    return preferences.revision, [row.placement for row in preferences.entries]


def _captures(monkeypatch) -> list[bool]:
    """Record whether each ordinary-route capture deferred its skill read."""
    from tldw_chatbook.Chat import console_configuration_preparation as preparation

    adopt = preparation.adopt_configuration_copy
    deferred: list[bool] = []

    def recorded(configuration, **changes):
        if "prompt_mixins" in changes:
            deferred.append(configuration.skill_capture_pending)
        return adopt(configuration, **changes)

    monkeypatch.setattr(preparation, "adopt_configuration_copy", recorded)
    return deferred


@pytest.mark.asyncio
@pytest.mark.parametrize("trust", ["warm", "cold"])
async def test_a_send_the_received_route_declines_keeps_its_mixins(
    tmp_path, monkeypatch, trust
):
    """ADR-286 decision 5: a manual send composes its mix-ins on either route.

    The visible Send leaves the received-intent route while the emergency-stop
    arrival read has not landed (``received_send_held``, TASK-33620.1 AC#7),
    as it does when Send is pressed right after the Console opens. That route
    brought a configuration with no mix-in snapshot, so the turn went out
    without its mix-ins; this file's mix-in tests then failed about one run in
    twenty, whenever their first send beat the arrival read (TASK-33621.6).

    With a cold skill trust service the capture defers its skill read and
    admits only its own original or the copy it adopted (a plain copy was
    refused as "custody changed"). The mix-in was moved to ``after`` in the
    Library, and the accepted send publishes that layout, as a received one.
    """
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        _, record = select_a_mixin(h, monkeypatch)
        record["prompt_definition"]["placement"] = "after"
        await h.pilot.pause(0.3)
        declined = _ordinary_route(h, monkeypatch)
        real_provider_adapter(h, monkeypatch)
        posts: list[str] = []
        answer_http(monkeypatch, [200], posts)
        bodies = record_bodies(monkeypatch)
        deferred = _captures(monkeypatch)
        await _prepare_skill_trust(h, trust)
        await _send(h, DRAFT)
        await _until_completed(h)

        assert declined  # the received route was left, as before the arrival read
        assert deferred == [trust == "cold"]
        assert len(posts) == 1, posts
        assert f"{DRAFT}\\n\\nbody A" in bodies[0]
        assert _attempt_items(h) == [1]
        assert _layout(h) == (2, ["after"])


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["ordinary", "received"])
async def test_the_first_plugin_build_during_a_send_does_not_refuse_it(
    tmp_path, monkeypatch, route
):
    """TASK-49240: opening Tools just before the first send refused it.

    The Inspector's Tools inventory reads ``plugin_service`` on a worker thread,
    for the first time in the process. When that landed while the send was being
    captured, the send was refused with "Chat or settings changed while
    preparing Send" although nothing was changed.
    """
    from tldw_chatbook.Chat import console_configuration_preparation as preparation
    from tldw_chatbook.UI.Console_Modules import tools_inspector_wiring as wiring

    inventory_started, build = threading.Event(), threading.Event()
    owned_plugins = wiring._owned_plugin_profile_ids

    def wait_then_read_plugins(*args):
        inventory_started.set()
        assert build.wait(60)
        return owned_plugins(*args)

    monkeypatch.setattr(wiring, "_owned_plugin_profile_ids", wait_then_read_plugins)
    async with _mounted_console(tmp_path, monkeypatch, (200, 60)) as h:
        try:
            if route == "ordinary":
                _ordinary_route(h, monkeypatch)
            else:
                await _until(
                    h.pilot,
                    lambda: not _received_send_held(h),
                    timeout=30.0,
                    what="the emergency-stop arrival read did not land",
                )
            real_provider_adapter(h, monkeypatch)
            posts: list[str] = []
            answer_http(monkeypatch, [200], posts)
            notices = _notices(h, monkeypatch)
            await _prepare_skill_trust(h, "warm")
            await h.console.action_toggle_console_inspector_rail()
            await _until(
                h.pilot,
                lambda: h.console.query("#console-tools-section-toggle"),
                timeout=30.0,
                what="the Inspector did not show its Tools section",
            )
            h.console.query_one("#console-tools-section-toggle", Button).press()
            await _until(
                h.pilot,
                inventory_started.is_set,
                timeout=30.0,
                what="opening Tools did not read the Tools inventory",
            )
            # Both toggles save the rail on a worker, and a config save landing
            # during the send refuses it for a reason of its own.
            rail_save = type(h.console)._save_console_rail_preferences.__name__
            await _until(
                h.pilot,
                lambda: all(
                    worker.is_finished
                    for worker in h.console.workers
                    if worker.name == rail_save
                ),
                timeout=30.0,
                what="the Inspector's rail state was not saved",
            )
            local = h.console.app_instance._skills_scope_service.local_service
            assert local._plugin_service is None
            read = preparation.run_preparation_read
            built: list[bool] = []

            async def build_first(callback, *args, **kwargs):
                if not built and kwargs.get("creator") is h.controller:
                    built.append(False)
                    build.set()
                    async with asyncio.timeout(30):
                        while local._plugin_service is None:
                            await asyncio.sleep(0.01)
                    built[0] = True
                return await read(callback, *args, **kwargs)

            monkeypatch.setattr(preparation, "run_preparation_read", build_first)
            composer = h.console._console_composer_or_none()
            composer.load_draft(DRAFT)
            composer.focus()
            await h.pilot.pause()
            await h.pilot.press("enter")
            await _until(
                h.pilot,
                lambda: posts or any("Your draft was kept" in n for n in notices),
                timeout=30.0,
                what="the send was neither answered nor refused",
            )

            assert built == [True]
            assert len(posts) == 1, notices
            await _until_completed(h)
        finally:
            build.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("trust", ["warm", "cold"])
async def test_a_ui_queued_prompt_keeps_the_mixins_it_captured_at_enqueue(
    tmp_path, monkeypatch, trust
):
    """ADR-286 decision 5 (TASK-42655): queue entries capture at enqueue.

    A Send pressed while a reply is running is queued by the Console's own
    queue, with the configuration the ordinary route builds. That
    configuration carried no mix-in snapshot, so the drained prompt went out
    without its mix-ins. Here the mix-in is turned off after the prompt is
    queued: the drained prompt still sends the body it captured. The queue's
    admission publishes the layout it captured (the mix-in moved to ``after``
    before the prompt was queued); the drain publishes nothing. With a cold
    skill trust service the queued capture is deferred; its drain does not
    require the mix-in choices the prompt already froze.
    """
    from tldw_chatbook.Chat.console_prompt_mixins import MixinPreferences

    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        _, source = select_a_mixin(h, monkeypatch)
        await h.pilot.pause(0.3)
        declined = _ordinary_route(h, monkeypatch)
        real_provider_adapter(h, monkeypatch)
        posts: list[str] = []
        answer_http(monkeypatch, [200], posts)
        release = threading.Event()
        bodies = record_bodies(monkeypatch, hold=release)
        deferred = _captures(monkeypatch)
        registry = h.controller.prompt_queue_registry
        # The first turn only holds the provider. Select the trust path for
        # the queued turn independently after this one reaches the adapter.
        await _prepare_skill_trust(h, "warm")
        try:
            await _press_send(h, DRAFT)
            await _until(
                h.pilot,
                lambda: len(bodies) == 1,
                timeout=30.0,
                what="the first send did not reach the provider",
            )
            assert _layout(h) == (1, ["before"])
            source["prompt_definition"]["placement"] = "after"
            await _prepare_skill_trust(h, trust)
            await _press_send(h, "Name another color")
            await _until(
                h.pilot,
                lambda: registry.snapshot(h.session.id).total_count == 1,
                timeout=10.0,
                what="the second send was not queued",
            )
            assert deferred[-1] is (trust == "cold")
            assert _layout(h) == (2, ["after"])
            service = h.controller.prompt_mixin_service()
            current = service.preferences(h.session.id)
            service.replace_preferences(
                h.session.id,
                expected_revision=current.revision,
                value=MixinPreferences(
                    entries=tuple(
                        replace(row, enabled=False, placement="before")
                        for row in current.entries
                    )
                ),
            )
            chosen = _layout(h)
        finally:
            release.set()
        await _until(
            h.pilot,
            lambda: (
                len(posts) == 2
                and registry.snapshot(h.session.id).total_count == 0
                and h.controller.run_state.status is ConsoleRunStatus.COMPLETED
            ),
            timeout=30.0,
            what=f"the queued prompt did not drain: {h.controller.run_state}",
        )

        assert declined
        assert "body A" in bodies[1] and "Name another color" in bodies[1]
        assert _attempt_items(h) == [1, 1]
        assert _layout(h) == chosen


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [False, True], ids=["send", "queue"])
async def test_the_received_route_publishes_the_layout_it_captured(
    tmp_path, monkeypatch, queued
):
    """The other two routes' accepted layout, for comparison (ADR-286)."""
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        _, source = select_a_mixin(h, monkeypatch)
        await h.pilot.pause(0.3)
        real_provider_adapter(h, monkeypatch)
        posts: list[str] = []
        answer_http(monkeypatch, [200], posts)
        release = threading.Event()
        bodies = record_bodies(monkeypatch, hold=release if queued else None)
        received: list[object] = []
        runtime = h.console._console_runtime()
        accept = runtime.accept_received_intent

        def accepted(intent, **kwargs):
            received.append(intent.queue_revision is not None)
            return accept(intent, **kwargs)

        monkeypatch.setattr(runtime, "accept_received_intent", accepted)
        await _until(
            h.pilot,
            lambda: not _received_send_held(h),
            timeout=30.0,
            what="the emergency-stop arrival read did not land",
        )
        registry = h.controller.prompt_queue_registry
        try:
            if queued:
                await _press_send(h, DRAFT)
                # The provider can receive the first request while the composer
                # still shows Preparing. A press then takes the ordinary route.
                composer = h.console._console_composer_or_none()
                await _until(
                    h.pilot,
                    lambda: (
                        len(bodies) == 1
                        and composer._send_label == "Queue"
                        and not composer._send_blocked
                    ),
                    timeout=30.0,
                    what="the first send did not reach the provider with Queue ready",
                )
            source["prompt_definition"]["placement"] = "after"
            await _press_send(h, "Name another color")
            if queued:
                await _until(
                    h.pilot,
                    lambda: registry.snapshot(h.session.id).total_count == 1,
                    timeout=10.0,
                    what="the second send was not queued",
                )
        finally:
            release.set()
        await _until(
            h.pilot,
            lambda: (
                len(posts) == 1 + queued
                and h.controller.run_state.status is ConsoleRunStatus.COMPLETED
            ),
            timeout=30.0,
            what=f"the turns did not complete: {h.controller.run_state}",
        )

        assert received == [False, True][: 1 + queued]
        assert "Name another color\\n\\nbody A" in bodies[-1]
        assert _layout(h) == (2, ["after"])


def _received_send_held(h) -> bool:
    from tldw_chatbook.UI.Console_Modules import emergency_stop_hold

    return bool(emergency_stop_hold.received_send_held(h.console))


@pytest.mark.asyncio
async def test_a_choice_changed_while_the_ordinary_route_prepares_sends_nothing(
    tmp_path, monkeypatch
):
    """The mix-in revision is read before preparing, so a change is refused."""
    from tldw_chatbook.Chat.console_prompt_mixins import MixinPreferences

    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        select_a_mixin(h, monkeypatch)
        await h.pilot.pause(0.3)
        declined = _ordinary_route(h, monkeypatch)
        real_provider_adapter(h, monkeypatch)
        posts: list[str] = []
        answer_http(monkeypatch, [200], posts)
        notices = _notices(h, monkeypatch)
        capture = h.controller.capture_turn_configuration_snapshot

        async def toggled(*args, **kwargs):
            service = h.controller.prompt_mixin_service()
            current = service.preferences(h.session.id)
            service.replace_preferences(
                h.session.id,
                expected_revision=current.revision,
                value=MixinPreferences(
                    entries=tuple(
                        replace(row, enabled=False) for row in current.entries
                    )
                ),
            )
            return await capture(*args, **kwargs)

        monkeypatch.setattr(
            h.controller, "capture_turn_configuration_snapshot", toggled
        )
        await _press_send(h, DRAFT)
        await h.pilot.pause(0.5)

        assert declined
        assert "Mix-in source or choices changed; try again. Draft kept." in notices
        assert h.console._console_composer_or_none().draft_text() == DRAFT
        _nothing_was_sent_or_saved(h, posts)


@pytest.mark.asyncio
async def test_a_mixin_capture_failure_on_the_ordinary_route_reads_as_copy(
    tmp_path, monkeypatch
):
    """TASK-42655: the refusal says what happened, not ``mixin_snapshot_unavailable``.

    The mix-in's record cannot be read, so the capture refuses the send. The
    draft stays; nothing is sent, and no row, attempt, trace call or
    checkpoint is saved.
    """
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        scope, _ = select_a_mixin(h, monkeypatch)
        await h.pilot.pause(0.3)
        scope.records.clear()
        declined = _ordinary_route(h, monkeypatch)
        real_provider_adapter(h, monkeypatch)
        posts: list[str] = []
        answer_http(monkeypatch, [200], posts)
        notices = _notices(h, monkeypatch)
        await _press_send(h, DRAFT)
        await h.pilot.pause(0.5)

        assert declined
        assert "Mix-ins unavailable; draft kept." in notices, notices
        assert not any("mixin_" in notice for notice in notices), notices
        assert h.console._console_composer_or_none().draft_text() == DRAFT
        _nothing_was_sent_or_saved(h, posts)


_CHAT_CHANGED = (
    "Chat or settings changed while preparing Send. Your draft was kept; send again."
)
_MIXINS_UNAVAILABLE = "Mix-ins unavailable; draft kept."
_SOURCE_CHANGED = (
    "Mix-in source changed; draft kept. Choose its mix-in again or turn it off, "
    "then send."
)


@pytest.mark.parametrize(
    ("error", "code", "copy"),
    [
        ("MixinPreferenceConflictError", "mixin_session_changed", _CHAT_CHANGED),
        ("MixinSourceChangedError", "mixin_session_changed", _CHAT_CHANGED),
        # Permanent until the chat's saved choices are readable: no retry helps.
        (
            "MixinPreferenceConflictError",
            "mixin_preferences_unavailable",
            _MIXINS_UNAVAILABLE,
        ),
        (
            "MixinSnapshotUnavailableError",
            "mixin_source_unavailable",
            _MIXINS_UNAVAILABLE,
        ),
        (
            "MixinSnapshotUnavailableError",
            "mixin_snapshot_unavailable",
            _MIXINS_UNAVAILABLE,
        ),
        # Also a mix-in chosen from another prompt source, which stays so.
        ("MixinSourceChangedError", "mixin_source_changed", _SOURCE_CHANGED),
        (
            "MixinPreferenceConflictError",
            "mixin_preference_conflict",
            "Mix-in source or choices changed; try again. Draft kept.",
        ),
    ],
)
def test_every_mixin_capture_refusal_reads_as_copy(error, code, copy):
    """Every code ``preferences`` and ``capture`` raise on the ordinary route."""
    from tldw_chatbook.Chat import console_prompt_mixin_models as models
    from tldw_chatbook.UI.Console_Modules.prompt_queue import (
        _preparation_refusal_detail,
    )

    assert _preparation_refusal_detail(getattr(models, error)(code)) == copy


FEEDBACK = "[Comment]\n> Blue.\nUse a warmer color"


def _prompt_shelf(h, tmp_path, monkeypatch):
    """Give the app its real Draft Shelf; return a reader of its rows."""
    from tldw_chatbook.DB.Prompts_DB import PromptsDatabase
    from tldw_chatbook.Prompt_Management.prompt_scope_service import (
        LocalPromptService,
        PromptScopeService,
    )

    database = PromptsDatabase(tmp_path / "prompts.sqlite", client_id="shelf")
    shelf = PromptScopeService(
        local_service=LocalPromptService(database), server_service=None
    )
    from Tests.Chat.console_controller_factory import bind_app

    monkeypatch.setattr(h.console.app_instance, "prompt_scope_service", shelf)
    bind_app(h.controller, h.console.app_instance)

    def rows():
        return [
            row[0]
            for row in database.get_connection()
            .execute("SELECT content FROM LocalPromptDrafts ORDER BY rowid")
            .fetchall()
        ]

    return shelf, rows


async def _give_feedback(h, monkeypatch) -> None:
    review = h.console._review_selection

    async def comment(_action, _quote):
        return "Use a warmer color"

    monkeypatch.setattr(review, "_show_feedback_comment", comment)
    await review._console_selection_feedback_flow("comment", "Blue.")
    await h.pilot.pause(0.5)


@pytest.mark.asyncio
async def test_refused_review_feedback_becomes_the_empty_draft(tmp_path, monkeypatch):
    """TASK-42655: selection feedback is dispatched with no composer draft.

    Its refusal said "draft kept" while the text was gone.
    """
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        scope, _ = select_a_mixin(h, monkeypatch)
        await h.pilot.pause(0.3)
        scope.records.clear()
        real_provider_adapter(h, monkeypatch)
        posts: list[str] = []
        answer_http(monkeypatch, [200], posts)
        notices = _notices(h, monkeypatch)
        await _give_feedback(h, monkeypatch)

        assert "Mix-ins unavailable; draft kept." in notices, notices
        assert h.console._console_composer_or_none().draft_text() == FEEDBACK
        assert h.store.session_draft(h.session.id) == FEEDBACK
        _nothing_was_sent_or_saved(h, posts)


@pytest.mark.asyncio
async def test_review_feedback_the_queue_refuses_by_raising_keeps_its_text(
    tmp_path, monkeypatch
):
    """TASK-42655: a queue refusal raises when no composer draft was captured.

    Request changes and LGTM need a running reply, so they always queue. The
    error lost the text and ended the app with ``WorkerFailed``.
    """
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        real_provider_adapter(h, monkeypatch)
        posts: list[str] = []
        answer_http(monkeypatch, [200], posts)
        release = threading.Event()
        bodies = record_bodies(monkeypatch, hold=release)
        notices = _notices(h, monkeypatch)
        refused = "Original queued capture source is unavailable; send again. [/]"

        async def queue_prompt(*_args, **_kwargs):
            raise RuntimeError(refused)

        try:
            await _press_send(h, DRAFT)
            await _until(
                h.pilot,
                lambda: len(bodies) == 1,
                timeout=30.0,
                what="the first send did not reach the provider",
            )
            monkeypatch.setattr(h.controller, "queue_prompt", queue_prompt)
            await _give_feedback(h, monkeypatch)
            assert refused in notices, notices
            assert h.console._console_composer_or_none().draft_text() == FEEDBACK
            assert not h.console._review_selection.selection_feedback_inflight
        finally:
            release.set()
        await _until_completed(h)
        assert len(posts) == 1, posts


@pytest.mark.asyncio
async def test_kept_feedback_never_splits_a_draft_or_saves_a_temporary_chat(
    tmp_path, monkeypatch
):
    """TASK-42655: where refused text goes when the chat holds a draft."""
    from tldw_chatbook.Prompt_Management import prompt_scope_service
    from tldw_chatbook.UI.Console_Modules.sent_draft import _keep_refused_text

    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        shelf, rows = _prompt_shelf(h, tmp_path, monkeypatch)
        notices = _notices(h, monkeypatch)
        copied: list[str] = []
        monkeypatch.setattr(h.host, "copy_to_clipboard", copied.append)
        composer = h.console._console_composer_or_none()
        mine = "My own draft"
        added = f"{mine}\n\n{FEEDBACK}"

        async def keep(session_id=h.session.id):
            await _keep_refused_text(h.console, FEEDBACK, session_id)
            return composer.draft_text()

        # The shown chat's empty draft shows it: nothing to say.
        composer.load_draft("")
        assert await keep() == FEEDBACK
        assert notices == []

        # A saved chat's draft is left alone; the text goes on the shelf.
        composer.load_draft(mine)
        assert await keep() == mine
        assert rows() == [FEEDBACK]
        assert "Draft Shelf" in notices[-1]

        # A shelf that cannot take it: the text is added after the draft.
        monkeypatch.setattr(prompt_scope_service, "PROMPT_DRAFT_SHELF_CAPACITY", 1)
        composer.load_draft(mine)
        composer.move_cursor_home()
        assert await keep() == added
        composer.load_draft(mine)
        assert composer.select_all_draft()
        assert await keep() == added
        monkeypatch.setattr(h.console.app_instance, "prompt_scope_service", None)
        composer.load_draft(mine)
        assert await keep() == added
        assert h.store.session_draft(h.session.id) == added
        from Tests.Chat.console_controller_factory import bind_app

        monkeypatch.setattr(h.console.app_instance, "prompt_scope_service", shelf)
        bind_app(h.controller, h.console.app_instance)
        monkeypatch.setattr(prompt_scope_service, "PROMPT_DRAFT_SHELF_CAPACITY", 100)

        # A host command being typed takes nothing.
        composer.load_draft("")
        composer.focus()
        await h.pilot.pause()
        await h.pilot.press("exclamation_mark", "space", "l", "s")
        assert composer._raw_cli_prefix_typed
        assert await keep() == "! ls"
        assert composer._raw_cli_prefix_typed
        assert copied == [FEEDBACK]
        assert "clipboard" in notices[-1]

        # A hidden chat: its empty draft takes it, otherwise the shelf.
        hidden = h.store.create_session(title="Hidden [/]", activate=False)
        await keep(hidden.id)
        assert h.store.session_draft(hidden.id) == FEEDBACK
        assert notices[-1] == "Not sent. Your feedback is in “Hidden \\[/]”'s draft."
        assert rows() == [FEEDBACK]
        await keep(hidden.id)
        assert h.store.session_draft(hidden.id) == FEEDBACK
        assert rows() == [FEEDBACK, FEEDBACK]

        # A temporary chat, shown or hidden, is never written to disk.
        temporary = h.store.create_session(
            title="Temporary", ephemeral=True, activate=False
        )
        h.store.set_session_draft(temporary.id, mine)
        await keep(temporary.id)
        assert h.store.session_draft(temporary.id) == added
        assert notices[-1] == "Not sent. Your feedback is in “Temporary”'s draft."
        monkeypatch.setattr(h.session, "ephemeral", True)
        composer.load_draft(mine)
        assert await keep() == added
        # Nor is a chat closed meanwhile: whether it was temporary is gone.
        await keep("closed-chat")
        assert copied == [FEEDBACK, FEEDBACK]
        assert rows() == [FEEDBACK, FEEDBACK]


@pytest.mark.asyncio
async def test_waiting_deferred_prompts_outlive_a_later_published_layout(
    tmp_path, monkeypatch
):
    """ADR-286 rule 5: later mix-in changes are not a queued prompt's concern.

    A prompt queued with a cold skill trust service is deferred, and its drain
    checked the chat's mix-in revision. A later Send of the chat publishes the
    layout it captured, which paused the queue with the prompt unsent.
    """
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        _, source = select_a_mixin(h, monkeypatch)
        await h.pilot.pause(0.3)
        await _until(
            h.pilot,
            lambda: not _received_send_held(h),
            timeout=30.0,
            what="the emergency-stop arrival read did not land",
        )
        real_provider_adapter(h, monkeypatch)
        posts: list[str] = []
        answer_http(monkeypatch, [200], posts)
        release = threading.Event()
        bodies = record_bodies(monkeypatch, hold=release)
        deferred = _captures(monkeypatch)
        registry = h.controller.prompt_queue_registry
        try:
            with monkeypatch.context() as patch:
                _ordinary_route(h, patch)
                await _press_send(h, DRAFT)
                await _until(
                    h.pilot,
                    lambda: len(bodies) == 1,
                    timeout=30.0,
                    what="the first send did not reach the provider",
                )
                _cold_skill_trust(h)
                await _press_send(h, "Name another color")
            await _until(
                h.pilot,
                lambda: registry.snapshot(h.session.id).total_count == 1,
                timeout=10.0,
                what="the second send was not queued",
            )
            assert deferred[-1] is True
            source["prompt_definition"]["placement"] = "after"
            # A press while Send is still blocked takes the ordinary route.
            composer = h.console._console_composer_or_none()
            await _until(
                h.pilot,
                lambda: composer._send_label == "Queue" and not composer._send_blocked,
                timeout=30.0,
                what="Send did not become Queue while the first turn ran",
            )
            await _press_send(h, "Name a third color")
            await _until(
                h.pilot,
                lambda: registry.snapshot(h.session.id).total_count == 2,
                timeout=10.0,
                what="the third send was not queued",
            )
            assert _layout(h) == (2, ["after"])
        finally:
            release.set()
        await _until(
            h.pilot,
            lambda: (
                len(posts) == 3
                and h.controller.run_state.status is ConsoleRunStatus.COMPLETED
            ),
            timeout=30.0,
            what=f"the queue did not drain: {registry.snapshot(h.session.id)}",
        )
        assert "body A\\n\\nName another color" in bodies[1]
        assert "Name a third color\\n\\nbody A" in bodies[2]


@pytest.mark.asyncio
async def test_a_deferred_prompt_is_not_drained_into_changed_settings(
    tmp_path, monkeypatch
):
    """The control: a queued prompt still needs the chat it was captured in."""
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        select_a_mixin(h, monkeypatch)
        await h.pilot.pause(0.3)
        _ordinary_route(h, monkeypatch)
        real_provider_adapter(h, monkeypatch)
        posts: list[str] = []
        answer_http(monkeypatch, [200], posts)
        release = threading.Event()
        bodies = record_bodies(monkeypatch, hold=release)
        registry = h.controller.prompt_queue_registry
        try:
            await _press_send(h, DRAFT)
            await _until(
                h.pilot,
                lambda: len(bodies) == 1,
                timeout=30.0,
                what="the first send did not reach the provider",
            )
            _cold_skill_trust(h)
            await _press_send(h, "Name another color")
            await _until(
                h.pilot,
                lambda: registry.snapshot(h.session.id).total_count == 1,
                timeout=10.0,
                what="the second send was not queued",
            )
            settings = h.session.settings
            h.store.replace_session_settings(
                h.session.id, replace(settings, temperature=0.11)
            )
        finally:
            release.set()
        await _until(
            h.pilot,
            lambda: registry.snapshot(h.session.id).mode is PromptQueueMode.PAUSED,
            timeout=30.0,
            what=f"the queue was not paused: {registry.snapshot(h.session.id)}",
        )
        assert len(posts) == 1, posts
        assert registry.snapshot(h.session.id).total_count == 1


# Unmounted: the controller, agent bridge, gateway, store and trace factory are
# real, the provider handler is faked (``_console``). They run here because the
# restore step, which runs the other journeys, has less room.

from Tests.Chat.conftest import shut_down_console_controllers  # noqa: E402,F401
from Tests.Chat.test_console_trace_action_calls import (  # noqa: E402,F401
    _act,
    _assert_traced_as_sent,
    _calls,
    _chat_capture_off,
    _console,
    _last,
    _next_capture,
    _one_time_capture,
    _press,
    _refuse_next_reservation,
    _reopened_after_a_kill,
    _retry_anyway,
    _skipped_skill_note,
    _turns,
    _unauthorized,
    close_idle_handles,
)
from Tests.Chat.test_console_trace_action_calls import (  # noqa: E402
    _send as _send_text,
)

# A prompt hook's context in a replayed turn (TASK-42555,
# TASK-33620.1.18.1.10): the hook runs again, its context is sent and, with
# Capture On, captured as the turn's hook_context (TASK-33620.1.18.1.9; the
# owner's 2026-11-29 "withhold" held until then), and the chat's last hook row
# shows what the last request sent.


def _hooks(app):
    from Tests.Chat.test_console_hook_context_trace_capture import ContextHooks

    hooks = ContextHooks()
    app.controller._ensure_run_hooks = hooks
    return hooks


def _numbered(run):
    from Tests.Chat.test_console_hook_context_trace_capture import HOOK_CONTEXT

    return f"{HOOK_CONTEXT} #{run}"


def _numbered_hooks(app):
    """Hooks whose context names its run, so each run's context differs."""
    from types import SimpleNamespace

    hooks = _hooks(app)
    plain = hooks.fire_async

    async def numbered(event, **kwargs):
        outcome = await plain(event, **kwargs)
        return SimpleNamespace(
            blocked=outcome.blocked,
            reason=outcome.reason,
            context=outcome.context and _numbered(len(hooks.fired)),
        )

    hooks.fire_async = numbered
    return hooks


def _contexts_in_wire(app):
    """How many rows of the last request carry the hook's context."""
    from Tests.Chat.test_console_hook_context_trace_capture import HOOK_CONTEXT

    return sum(row.get("content") == HOOK_CONTEXT for row in app.wire())


def _hook_rows_of_turn(app):
    """The hook rows since the last user row, each saved below the saved row
    before it (so below its reply)."""
    from Tests.Chat.test_console_hook_context_trace_capture import (
        MESSAGE_ORIGIN_HOOK,
    )

    rows = app.store.messages_for_session(app.session.id)
    user = max(i for i, row in enumerate(rows) if row.role.value == "user")
    saved = [row for row in rows[user:] if row.persisted_message_id is not None]
    hooks = []
    with app.db.transaction() as cursor:
        for above, row in zip(saved, saved[1:]):
            if getattr(row.metadata, "origin", None) == MESSAGE_ORIGIN_HOOK:
                hooks.append(row.content)
                assert tuple(
                    cursor.execute(
                        "SELECT role, content, deleted, parent_message_id "
                        "FROM messages WHERE id = ?",
                        (row.persisted_message_id,),
                    ).fetchone()
                ) == ("system", row.content, 0, above.persisted_message_id)
    return hooks


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize(
    ("how", "shape", "plain_path"),
    [
        ("retry", "agents_md+mixins", False),
        ("retry", "mixins", True),
        ("resend", "agents_md", False),
        ("continue", "mixins", True),
        # These run no prompt hook. The hook rows of the turns before them
        # (each the context its turn sent) sit between the turns; the
        # saved-branch proof passes over them (ADR-337, 2026-11-29 reading).
        ("regenerate", "agents_md+mixins", False),
        ("edit", "mixins", True),
    ],
    ids=lambda value: {True: "plain_path", False: "agent"}.get(value, value),
)
async def test_an_action_in_a_chat_whose_prompt_hook_adds_context_is_traced(
    tmp_path, monkeypatch, how, shape, plain_path
):
    """In a captured chat's second turn: an action that runs the hook again is
    sent and traced with its context, as its own turn's row; the turn keeps
    its one hook row; and the next two messages are captured with their own."""
    from Tests.Chat.test_console_hook_context_trace_capture import HOOK_CONTEXT

    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        hosted=True,
        project="agents_md" in shape,
        mixins="mixins" in shape,
        plain_path=plain_path,
        replies=replies,
    ) as app:
        hooks = _hooks(app)
        await _send_text(app, "Hello")
        if how in ("retry", "resend"):
            replies.append(_unauthorized())
        await app.controller.submit_draft("And now?", session_id=app.session.id)
        assert _hook_rows_of_turn(app) == [HOOK_CONTEXT]
        before, fired = _calls(app), len(hooks.fired)
        reruns = how in ("retry", "resend", "continue")

        result = await _press(app, how)

        assert result.accepted, result.visible_copy
        assert len(hooks.fired) - fired == reruns
        assert [call[1] for call in _calls(app)[len(before) :]] == ["complete"]
        _assert_traced_as_sent(app, every_request=False)
        assert _contexts_in_wire(app) == reruns
        # Regenerate and Edit & resend leave the turn's reply, and its row.
        assert _hook_rows_of_turn(app) == ([HOOK_CONTEXT] if reruns else [])
        for text in ("And then?", "Finally?"):
            await _send_text(app, text)
            _assert_traced_as_sent(app, every_request=False)
            assert _hook_rows_of_turn(app) == [HOOK_CONTEXT]
            assert _contexts_in_wire(app) == 1, "an earlier context was replayed"


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
async def test_a_failed_continue_below_a_hook_row_is_skipped(tmp_path, monkeypatch):
    """A Continue's failed reply hangs off the turn's hook row; the next
    message's request skips the reply and passes over the row, and an action
    on that message's reply is sent."""
    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        hosted=True,
        project=False,
        replies=replies,
    ) as app:
        _hooks(app)
        await _send_text(app, "Hello")
        replies.append(_unauthorized())
        await _act(app, "continue")
        assert _last(app, "assistant").status == "failed"
        await _send_text(app, "And now?")
        _assert_traced_as_sent(app, every_request=False)

        result = await _act(app, "regenerate")

        assert result.accepted, result.visible_copy
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
async def test_a_resend_after_a_killed_turn_sends_a_hooks_context(
    tmp_path, monkeypatch
):
    """Discard cleared nothing of the hook's row but Resend does: the hook
    runs again and its row is published again for the request that was sent,
    which carries the context and is captured."""
    from Tests.Chat.test_console_hook_context_trace_capture import HOOK_CONTEXT

    fired = []

    async def start(app, replies, kill):
        fired.append(_hooks(app))
        replies.append(kill)
        await app.controller.submit_draft("And now?", session_id=app.session.id)

    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, "agents_md", start_turn=start
    ) as app:
        hooks = _hooks(app)
        assert fired[0].fired
        await app.controller.discard_dispatch_recovery(app.session.id)

        assert (await _press(app, "resend")).accepted

        assert len(hooks.fired) == 1
        assert _hook_rows_of_turn(app) == [HOOK_CONTEXT]
        _assert_traced_as_sent(app, every_request=False)
        assert _contexts_in_wire(app) == 1
        await _send_text(app, "And then?")
        _assert_traced_as_sent(app, every_request=False)
        assert _contexts_in_wire(app) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
async def test_retry_anyway_is_unavailable_after_a_request_that_sent_a_hooks_context(
    tmp_path, monkeypatch
):
    """Retry anyway rebuilds the request from the saved rows, which leave the
    hook's context out, so it is unavailable for a request that sent the
    context (TASK-33621.70's comparison; under the 2026-11-29 "withhold" the
    context stayed out and Retry anyway went ahead). It runs no hook and sends
    nothing; Discard and Resend sends the turn again with the hook's context."""

    async def start(app, replies, kill):
        _hooks(app)
        replies.append(kill)
        await app.controller.submit_draft("And now?", session_id=app.session.id)

    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, "agents_md", start_turn=start
    ) as app:
        hooks, sent = _hooks(app), len(app.sent)

        result = await _retry_anyway(app)

        assert not result.accepted
        assert result.visible_copy.startswith(CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON)
        assert hooks.fired == []
        assert len(app.sent) == sent


#: (capture of the send, of the replay, how). The context goes out either
#: way, so the turn keeps one row that shows it (TASK-33620.1.18.1.9; under the
#: 2026-11-29 "withhold" a mode change added a second row).
_HOOK_ROWS = {
    "off_then_on": (False, True, "retry"),
    "off_then_on_resend": (False, True, "resend"),
    "on_then_off": (True, False, "retry"),
    "on_then_off_continue": (True, False, "continue"),
    "off_then_off": (False, False, "retry"),
    # A Resend clears the turn's rows; the context that goes out is shown.
    "off_then_off_resend": (False, False, "resend"),
    "on_then_on": (True, True, "retry"),
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize("rows", list(_HOOK_ROWS))
async def test_the_last_hook_row_tells_what_the_last_request_did_with_the_context(
    tmp_path, monkeypatch, rows
):
    """A replay's request carries the hook's context with Capture On or Off,
    whatever the turn's first send did, and a captured one records it. The
    turn's row already shows it, so none is added; a Resend, which cleared the
    turn's rows, adds the one it shows."""
    from Tests.Chat.test_console_hook_context_trace_capture import HOOK_CONTEXT

    first_on, replay_on, how = _HOOK_ROWS[rows]
    expected = [HOOK_CONTEXT]
    replies = []
    async with _console(
        tmp_path, monkeypatch, hosted=True, mixins=True, replies=replies
    ) as app:
        _hooks(app)
        await _send_text(app, "Hello")
        if not first_on:
            _one_time_capture(app, False)
        if how != "continue":
            replies.append(_unauthorized())
        await app.controller.submit_draft("And now?", session_id=app.session.id)
        assert _hook_rows_of_turn(app) == expected
        if not replay_on:
            _one_time_capture(app, False)
        before, shown = _calls(app), []
        if how == "retry":
            # A kill while the provider holds the Retry leaves true rows too.
            def hold():
                for _ in range(200):
                    shown[:] = [_hook_rows_of_turn(app)]
                    if len(shown[0]) == len(expected):
                        return
                    time.sleep(0.01)

            replies.append(hold)

        assert (await _press(app, how)).accepted

        assert _hook_rows_of_turn(app) == expected
        assert how != "retry" or shown == [_hook_rows_of_turn(app)]
        assert _contexts_in_wire(app) == 1
        assert len(_calls(app)) - len(before) == replay_on
        if replay_on:
            _assert_traced_as_sent(app, every_request=False)
            for text in ("And then?", "Finally?"):
                await _send_text(app, text)
                _assert_traced_as_sent(app, every_request=False)


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize("later_captured", [True, False])
async def test_a_retry_of_an_earlier_reply_names_its_message_in_its_hook_row(
    tmp_path, monkeypatch, later_captured
):
    """A row cannot be put into the earlier turn, so it stands at the end of
    the chat and says whose Retry sent the context, whatever the later turn's
    own row says. The name is bounded and literal."""
    from Tests.Chat.test_console_hook_context_trace_capture import HOOK_CONTEXT

    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        _hooks(app)
        earlier = "[b]Say\nwhy[/b] " + "x" * 80
        replies.append(_unauthorized())
        await app.controller.submit_draft(earlier, session_id=app.session.id)
        failed = _last(app, "assistant")
        _one_time_capture(app, later_captured)
        await _send_text(app, "And then?")
        own = [HOOK_CONTEXT]  # sent with Capture On or Off
        assert _hook_rows_of_turn(app) == own
        _one_time_capture(app, False)

        assert (await app.controller.retry_message(failed.id)).accepted

        name = "[b]Say why[/b] " + "x" * 44 + "…"
        label = f'Hook context sent with the retry of "{name}":'
        assert _hook_rows_of_turn(app) == [*own, f"{label}\n{HOOK_CONTEXT}"]
        assert HOOK_CONTEXT in json.dumps(app.wire())
        # A row of the last turn itself is not named.
        replies.append(_unauthorized())
        _one_time_capture(app, False)
        await app.controller.submit_draft("Finally?", session_id=app.session.id)
        _one_time_capture(app, False)
        assert (await app.controller.retry_message(_last(app, "assistant").id)).accepted
        assert _hook_rows_of_turn(app) == [HOOK_CONTEXT]


def _system_rows(app):
    return [
        row.content
        for row in app.store.messages_for_session(app.session.id)
        if row.role.value == "system"
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize(
    ("how", "stop", "captured"),
    [
        ("retry", "cancel", True),
        ("retry", "preflight", False),
        ("retry", "mixins", False),
        ("retry", "trace", True),
        ("retry", "hook", True),
        ("resend", "preflight", True),
        ("continue", "cancel", False),
        ("continue", "preflight", True),
        ("continue", "mixins", True),
        ("continue", "trace", True),
    ],
    ids=lambda value: {True: "on", False: "off"}.get(value, value),
)
async def test_a_replay_that_was_not_sent_changes_no_hook_row_and_no_choice(
    tmp_path, monkeypatch, how, stop, captured
):
    """The hook gives each run its own context, so a replay that went out would
    add a row showing it. This one stops before its request goes out:
    cancelled, over its context budget, its mix-in attempt not saved, refused
    by the trace or blocked by the hook. The rows still tell about the last
    request, and the one-time choice stays armed for the next one, On or
    Off."""
    from tldw_chatbook.Chat.console_context_compaction import CompactionDecision
    from tldw_chatbook.Chat.console_prompt_mixin_models import (
        MixinSnapshotUnavailableError,
    )
    from tldw_chatbook.Chat.console_turn_preparation import ContextCompactionHold

    replies = []
    async with _console(
        tmp_path, monkeypatch, hosted=True, mixins=True, replies=replies
    ) as app:
        controller, hooks = app.controller, _numbered_hooks(app)
        await _send_text(app, "Hello")
        _one_time_capture(app, not captured)
        if how != "continue":
            replies.append(_unauthorized())
        await controller.submit_draft("And now?", session_id=app.session.id)
        first = [_numbered(len(hooks.fired))]
        assert _hook_rows_of_turn(app) == first
        _one_time_capture(app, captured)
        _skipped_skill_note(monkeypatch, controller)
        sent = len(app.sent)

        async def stops(**stream):
            if stop == "cancel":
                raise asyncio.CancelledError
            if assessment := stream.get("assessment_sink"):
                assessment(
                    ContextCompactionHold(
                        session_id=stream["session_id"],
                        used_tokens=20,
                        trigger_tokens=8,
                        budget_tokens=10,
                        estimated=False,
                    ),
                    CompactionDecision.NON_COMPACTABLE,
                    "fixture: too big",
                )
                return stream["provider_messages"], None
            return stream["provider_messages"], controller._block_context_preflight(
                session_id=stream["session_id"],
                assistant_message_id=stream["assistant_message_id"],
                visible_copy="fixture: too big",
            )

        async def not_saved(*_args, **_kwargs):
            raise MixinSnapshotUnavailableError("mixin_anchor_unavailable")

        with monkeypatch.context() as patch:
            if stop in ("cancel", "preflight"):
                patch.setattr(controller, "_apply_conversation_memory_preflight", stops)
            elif stop == "mixins":
                service = type(controller.prompt_mixin_service())
                patch.setattr(service, "accept_attempt", not_saved)
            elif stop == "trace":
                _refuse_next_reservation(patch)
            else:
                hooks.blocked = True
            try:
                result = await _press(app, how)
                if how == "resend" and stop == "preflight":
                    assert not result.accepted
                    assert result.visible_copy == "fixture: too big"
            except asyncio.CancelledError:
                assert stop == "cancel"

        assert len(app.sent) == sent
        # A refusal keeps the hook rows for the last request that went out.
        assert _hook_rows_of_turn(app) == first
        assert _next_capture(app) is captured
        if how != "retry":
            return
        assert "Skill fixture was skipped." not in _system_rows(app)
        if stop == "cancel":
            return
        hooks.blocked = False
        app.reservation_errors.clear()

        assert (await _press(app, how)).accepted

        assert _hook_rows_of_turn(app) == [*first, _numbered(len(hooks.fired))]
        assert _next_capture(app) is None
        assert _system_rows(app).count("Skill fixture was skipped.") == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize(
    ("how", "below"),
    [
        ("retry", "reply"),
        ("regenerate", "reply"),
        ("continue", "reply"),
        ("regenerate", "note"),
        ("edit", "note"),
    ],
)
async def test_a_row_added_while_a_refused_replay_prepares_stays(
    tmp_path, monkeypatch, how, below
):
    """A background image, or a compaction's disclosure, is added below the
    replay's reply, or below its skipped-skill note before the reply is on the
    branch; the trace then refuses the replay. Nothing the replay takes back
    may delete that row."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole

    replies = []
    async with _console(
        tmp_path, monkeypatch, hosted=True, replies=replies
    ) as app:
        controller, session = app.controller, app.session.id
        _hooks(app)
        await _send_text(app, "Hello")
        if how == "retry":
            _one_time_capture(app, False)
            replies.append(_unauthorized())
        await controller.submit_draft("And now?", session_id=session)
        added = []
        place = (
            "_wait_for_trace_maintenance_dispatch"
            if below == "reply"
            else "_apply_conversation_memory_preflight"
        )
        goes_on = getattr(controller, place)

        async def adds(**stream):
            if not added:
                added.append(
                    app.store.append_message(
                        session,
                        role=ConsoleMessageRole.SYSTEM,
                        content="An added row.",
                        persist=True,
                    ).id
                )
            return await goes_on(**stream)

        with monkeypatch.context() as patch:
            _skipped_skill_note(patch, controller)
            patch.setattr(controller, place, adds)
            _refuse_next_reservation(patch)

            await _press(app, how)

        (row_id,) = added
        assert app.reservation_errors
        row = app.store.get_message(row_id)
        with app.db.transaction() as cursor:
            saved = cursor.execute(
                "SELECT content, deleted FROM messages WHERE id = ?",
                (row.persisted_message_id,),
            ).fetchone()
        assert tuple(saved) == ("An added row.", 0)
        # A kept Regenerate that stops shows the earlier reply again.
        on_branch = row_id in app.store.active_path_message_ids(session)
        assert on_branch is ((how, below) != ("regenerate", "reply"))
        # A Retry's note is shown once it is sent.
        assert how != "retry" or "Skill fixture was skipped." not in _system_rows(app)
        if below == "note":
            app.reservation_errors.clear()
            await _send_text(app, "And then?")
            assert app.reservation_errors == []
            _assert_traced_as_sent(app, every_request=False)
            assert row_id in app.store.active_path_message_ids(session)


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize(
    ("left", "shape", "plain_path"),
    [
        ("deleted", "bare", False),
        ("deleted", "mixins", False),
        ("deleted", "agents_md+mixins", True),
        ("deleted_after_an_untraced_turn", "bare", False),
        ("edited", "agents_md+mixins", False),
        ("edited", "mixins", True),
        ("other_reply", "bare", False),
        ("failed_reply", "bare", False),
        ("failed_reply", "agents_md", False),
        ("rewound", "bare", False),
        ("rewound", "agents_md+mixins", False),
        ("rewound", "mixins", True),
        ("regenerated", "agents_md", False),
        ("regenerated", "mixins", True),
    ],
    ids=lambda value: {True: "plain_path", False: "agent"}.get(value, value),
)
async def test_a_retry_may_drop_rows_of_turns_off_its_branch(
    tmp_path, monkeypatch, left, shape, plain_path
):
    """Owner decision 2026-11-29: the trace still ends with a turn that has
    left the branch: deleted, below an Edit & resend, below another reply of
    the turn (answered or failed itself), or below the retried reply, whose
    branch the user went back to (/rewind, whose cursor stands on an unsaved
    notice, or a Regenerate that failed). The Retry is captured, as an ordinary
    message is, and so are the messages after it."""
    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
        replies=replies,
    ) as app:
        await _send_text(app, "Hello")
        if left == "deleted_after_an_untraced_turn":
            _one_time_capture(app, False)
        if left != "other_reply":
            replies.append(_unauthorized())
        await app.controller.submit_draft("And now?", session_id=app.session.id)
        user, reply = _last(app, "user"), _last(app, "assistant")
        if left == "edited":
            edited = await app.controller.edit_and_resend_message(user.id, "Edited")
            assert edited.accepted
        await _send_text(app, "Later")
        if left.startswith("deleted"):
            app.store.delete_message(_last(app, "user").id)
        elif left == "edited":
            app.store.set_active_leaf(app.session.id, reply.id)
        elif left == "rewound":
            path = app.store.active_path_message_ids(app.session.id)
            later = path.index(_last(app, "user").id)
            app.store.set_active_leaf(app.session.id, path[later - 1])
        elif left == "regenerated":
            replies.append(_unauthorized())
            _one_time_capture(app, False)
            await app.controller.regenerate_message(reply.id)
            assert _last(app, "assistant").id == reply.id
        else:
            replies.append(_unauthorized())
            _one_time_capture(app, False)
            await app.controller.regenerate_message(reply.id)
            (failed,) = (
                row
                for row in app.store.all_messages_for_session(app.session.id)
                if row.status == "failed" and row.id != reply.id
            )
            app.store.set_active_leaf(app.session.id, failed.id)  # swiped to
        failed = _last(app, "assistant")
        assert failed.status == "failed"
        before = len(_calls(app))

        result = await app.controller.retry_message(failed.id)

        assert result.accepted and app.reservation_errors == []
        assert len(_calls(app)) == before + 1
        _assert_traced_as_sent(app, every_request=False)
        for text in ("And then?", "Finally?"):
            await _send_text(app, text)
            _assert_traced_as_sent(app, every_request=False)


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
async def test_a_retry_below_which_the_turn_was_answered_is_refused(
    tmp_path, monkeypatch
):
    """A failed reply, then a Continue of it: below a failed answer the Retry
    goes out, below one that was answered it is refused and changes nothing
    (ADR-337, 2026-11-29, point 9: a failed reply with later messages)."""
    from tldw_chatbook.Chat.console_action_capture import ACTION_NOT_SENT_COPY

    replies = []
    async with _console(tmp_path, monkeypatch, hosted=True, replies=replies) as app:
        await _send_text(app, "Hello")
        replies.append(_unauthorized())
        await app.controller.submit_draft("And now?", session_id=app.session.id)
        failed = _last(app, "assistant")
        replies.append(_unauthorized())
        await app.controller.continue_from_message(failed.id)
        assert _last(app, "assistant").id != failed.id
        app.store.update_message_content(_last(app, "assistant").id, "Half an ans")
        calls = _calls(app)

        replies.append(_unauthorized())
        assert (await app.controller.retry_message(failed.id)).accepted

        assert len(_calls(app)) == len(calls) + 1
        assert (await app.controller.continue_from_message(failed.id)).accepted
        before, calls = _turns(app), _calls(app)

        result = await app.controller.retry_message(failed.id)

        assert not result.accepted
        assert result.visible_copy == ACTION_NOT_SENT_COPY
        assert (_turns(app), _calls(app)) == (before, calls)


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
async def test_a_later_turn_back_on_the_branch_while_a_retry_prepares_refuses_it(
    tmp_path, monkeypatch
):
    """The press found no later message; the later turn (failed, so its notice
    is unsaved and the saved leaf unset) comes back before the trace plans. A
    captured Retry is refused and drops nothing; a Capture Off one is sent."""
    from tldw_chatbook.Chat.console_turn_resend import TURN_CHANGED_COPY

    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        controller, session = app.controller, app.session.id
        await _send_text(app, "Hello")
        replies.append(_unauthorized())
        await controller.submit_draft("And now?", session_id=session)
        failed = _last(app, "assistant")
        replies.append(_unauthorized())
        await controller.submit_draft("Later", session_id=session)
        path = list(app.store.active_path_message_ids(session))
        before_later = path[path.index(_last(app, "user").id) - 1]

        async def back(messages, *_args, **_kwargs):
            app.store.set_active_leaf(session, path[-1])
            return messages

        for capture in (True, False):
            app.store.set_active_leaf(session, before_later)
            _one_time_capture(app, capture)
            sent, calls = len(app.sent), _calls(app)
            with monkeypatch.context() as patch:
                patch.setattr(controller, "_apply_chat_dictionaries", back)
                result = await controller.retry_message(failed.id)

            assert _calls(app) == calls
            if capture:
                assert not result.accepted and result.visible_copy == TURN_CHANGED_COPY
                assert len(app.sent) == sent and _next_capture(app) is True
                assert app.store.get_message(failed.id).status == "failed"
            else:
                assert result.accepted and len(app.sent) == sent + 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
async def test_a_row_below_a_retry_anyway_does_not_stop_it(tmp_path, monkeypatch):
    """A generated image lands below the reply once the Retry's attempt is
    saved: the Retry is sent and captured, its card settles."""
    async with _reopened_after_a_kill(tmp_path, monkeypatch, "bare") as app:
        start = app.store.transition_dispatch_recovery_for_retry

        def start_then_image(*args, **kwargs):
            started = start(*args, **kwargs)
            app.store.append_message(
                app.session.id, role=ConsoleMessageRole.ASSISTANT, content="An image."
            )
            return started

        monkeypatch.setattr(
            app.store, "transition_dispatch_recovery_for_retry", start_then_image
        )
        result = await _retry_anyway(app)

        assert result.accepted, result.visible_copy
        assert "An image." in [
            row.content for row in app.store.messages_for_session(app.session.id)
        ]
        assert [call[1] for call in _calls(app)].count("complete") == 2
        assert app.store.dispatch_recovery_for_presentation(app.session.id) is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize("during", ["hook", "dictionary"])
async def test_a_branch_switch_while_a_retry_prepares_refuses_it(
    tmp_path, monkeypatch, during
):
    """The Retry is refused with copy, whether or not it is captured: nothing
    is sent, the failed reply stays on its branch, the one-time choice stays
    armed, and the chat goes on. It raised and left the chat retrying."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_turn_resend import TURN_CHANGED_COPY

    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        controller, session = app.controller, app.session.id
        await _send_text(app, "Hello")
        replies.append(_unauthorized())
        await controller.submit_draft("And now?", session_id=session)
        failed, user = _last(app, "assistant"), _last(app, "user")
        assert (await controller.edit_and_resend_message(user.id, "Edited")).accepted
        edited = _last(app, "assistant")

        async def switch(*args, **_kwargs):
            app.store.set_active_leaf(session, edited.id)
            if during == "dictionary":
                return args[0]
            return SimpleNamespace(blocked=False, reason="", context="")

        for capture in (True, False):
            app.store.set_active_leaf(session, failed.id)
            _one_time_capture(app, capture)
            sent = len(app.sent)
            with monkeypatch.context() as patch:
                patch.setattr(
                    controller,
                    "_legacy_submission_hook_input"
                    if during == "hook"
                    else "_apply_chat_dictionaries",
                    switch,
                )
                result = await controller.retry_message(failed.id)

            assert not result.accepted and result.visible_copy == TURN_CHANGED_COPY
            assert len(app.sent) == sent
            assert controller.run_state.status.value == "blocked"
            assert _next_capture(app) is capture
            assert app.store.get_message(failed.id).status == "failed"
        await _send_text(app, "And then?")
        assert "Edited" in json.dumps(app.wire())
