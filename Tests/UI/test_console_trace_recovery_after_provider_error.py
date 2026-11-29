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
    monkeypatch.setattr(h.controller.app, "prompt_scope_service", scope, raising=False)
    service = h.controller.prompt_mixin_service()
    service.replace_preferences(
        h.session.id,
        expected_revision=service.preferences(h.session.id).revision,
        value=MixinPreferences(entries=(MixinSelection(A, True, "A", "before"),)),
    )
    return scope, scope.records[A.record_uuid]


def search_automatically(h, *found: str | None) -> list[str]:
    """Put the chat on Automatic Library, whose searches find ``found`` in turn.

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

    remaining, queries = list(found), []

    async def search(query, *_args, **_kwargs):
        queries.append(query)
        text = remaining.pop(0)
        if text is None:
            return {"results": []}
        note_id = h.database.add_note(title="Colors", content=text)
        return {"runtime_backend": "local", "results": [_row(text, note_id)]}

    swap_app_aliases(
        h.controller.app,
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
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        automatic, how_changed = how.startswith("automatic-"), how
        if automatic:
            how_changed = how.removeprefix("automatic-")
            search_automatically(h, "EVIDENCE", "EVIDENCE")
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
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [429, 200], posts)
        bodies = record_bodies(monkeypatch)
        queries = search_automatically(h, first, "SECOND-EVIDENCE")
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
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [429, 200], posts)
        bodies = record_bodies(monkeypatch)
        queries = search_automatically(h, "EVIDENCE", "EVIDENCE")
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
        if trust == "cold":
            _cold_skill_trust(h)
        await _send(h, DRAFT)
        await _until_completed(h)

        assert declined  # the received route was left, as before the arrival read
        assert deferred == [trust == "cold"]
        assert len(posts) == 1, posts
        assert f"{DRAFT}\\n\\nbody A" in bodies[0]
        assert _attempt_items(h) == [1]
        assert _layout(h) == (2, ["after"])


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
            if trust == "cold":
                _cold_skill_trust(h)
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
                await _until(
                    h.pilot,
                    lambda: len(bodies) == 1,
                    timeout=30.0,
                    what="the first send did not reach the provider",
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
    monkeypatch.setattr(h.console.app_instance, "prompt_scope_service", shelf)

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
        monkeypatch.setattr(h.console.app_instance, "prompt_scope_service", shelf)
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
