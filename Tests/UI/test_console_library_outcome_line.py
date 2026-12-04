"""Each Automatic Library send shows what its search did, on its own turn.

TASK-33621.51 (review finding G2-09). With Library on Automatic, nothing on a
turn said what retrieval did for it: a grounded turn looked the same as one
sent with 0 matches, or sent once without Library after a timeout, a failure
or a Stop.

These tests drive the real ChatScreen, controller, store, runtime and
transcript over a real ChaChaNotes database. Only the provider and the
Library search service are doubles, and nothing stubs the projection of the
persisted ``library_preparation`` record onto the transcript: a reload opens
the saved conversation in a new session, so the line can only come back from
that record.
"""

from __future__ import annotations

import asyncio

import pytest
from textual.widgets import Button

from Tests.UI.test_console_library_auto_outcome import (
    FIRST,
    REPLY,
    _automatic_console,
    _build,
    _paused_retrieval,
    _StalledLibrary,
)
from Tests.UI.test_console_send_acknowledgement import (
    _painted_lines,
    eager_tasks,
    press,
    until,
)
from tldw_chatbook.Chat.chat_conversation_scope_service import (
    ChatConversationScopeService,
)
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus
from tldw_chatbook.Chat.library_preparation import LIBRARY_PREPARATION_EVENT_KIND
from tldw_chatbook.Library.library_rag_state import LibraryRagResultRow
from Tests.Chat.console_controller_factory import bound_app

pytestmark = pytest.mark.bootstrap_profile

ZERO_LINE = "Library: 0 matches · sent without Library evidence"


class _Library:
    """A Library search that answers at once with fixed rows."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.calls = 0

    async def search(self, query, source_types, mode, **kwargs):
        self.calls += 1
        return {
            "runtime_backend": "local",
            "results": [
                LibraryRagResultRow.from_result(
                    {
                        "source_id": f"note-{index}",
                        "chunk_id": f"chunk-{index}",
                        "title": f"Note {index}",
                        "content": f"evidence {index}",
                        "score": 0.9,
                        "runtime_backend": "local",
                        "source_type": "notes",
                    }
                )
                for index in range(1, self.count + 1)
            ],
        }


def _text(host) -> str:
    return "\n".join(_painted_lines(host))


def _line_sits_under_the_user_turn(host, line: str) -> bool:
    """The outcome line is painted below the sent message and above its reply."""
    lines = _painted_lines(host)
    found = [index for index, text in enumerate(lines) if line in text]
    sent = [index for index, text in enumerate(lines) if FIRST in text]
    reply = [index for index, text in enumerate(lines) if REPLY in text]
    return (
        len(found) == 1
        and bool(sent)
        and bool(reply)
        and sent[0] < found[0] < reply[-1]
    )


async def _send_first(host, pilot, composer, gateway) -> None:
    composer.load_draft(FIRST)
    await pilot.pause()
    press(host, "enter", "\r")
    await until(lambda: gateway.stream_calls == 1)
    await until(lambda: REPLY in _text(host))


@pytest.mark.asyncio
async def test_a_zero_match_send_shows_its_line_and_keeps_it_after_a_reload():
    """AC#3: the zero-match line renders from the persisted record, live and reloaded."""
    host, gateway = _build()
    host.app_instance.library_rag_search_service = _Library(0)
    async with host.run_test(size=(120, 40)) as pilot:
        with eager_tasks():
            console, controller, composer = await _automatic_console(host, pilot)
            await _send_first(host, pilot, composer, gateway)

            # Live: the line appears on the turn that ran the search.
            await until(lambda: _line_sits_under_the_user_turn(host, ZERO_LINE))

            store = controller.store
            sent_session_id = store.active_session_id
            session = next(
                item for item in store.sessions() if item.id == sent_session_id
            )
            conversation_id = session.persisted_conversation_id
            database = host.app_instance.chachanotes_db
            assert [
                row.event_kind
                for row in database.get_trajectory_rows(conversation_id)
                if row.event_kind == LIBRARY_PREPARATION_EVENT_KIND
            ] == [LIBRARY_PREPARATION_EVENT_KIND]

            # Reload: open the saved conversation as a NEW session, so nothing
            # carried in memory from the send can paint the line.
            host.app_instance.chat_conversation_scope_service = (
                ChatConversationScopeService(
                    local_service=ChatConversationService(database),
                    server_service=None,
                )
            )
            await until(
                lambda: (
                    controller.run_state_for(sent_session_id).status
                    is ConsoleRunStatus.COMPLETED
                    and store.dispatch_recovery_for_session(sent_session_id) is None
                )
            )
            await console._session._close_console_session_tab(sent_session_id)
            assert all(item is not session for item in store.sessions())
            reopened = await console._workspace._resume_console_workspace_conversation(
                conversation_id, reuse_existing=False
            )
            assert reopened is True
            restored = next(
                item for item in store.sessions() if item.id == store.active_session_id
            )
            assert restored is not session
            assert restored.incarnation_id != session.incarnation_id
            assert restored.persisted_conversation_id == conversation_id
            await pilot.pause()
            await until(lambda: _line_sits_under_the_user_turn(host, ZERO_LINE))

            # Repaint: a forced full transcript rebuild keeps it. TASK-42629:
            # wait for the rebuilt rows' paint; one pause read the screen
            # before it on a loaded runner.
            await console._sync_native_console_transcript(force=True)
            await until(lambda: _line_sits_under_the_user_turn(host, ZERO_LINE))

            # Negative control: without the persisted record, a reload has no
            # line to show -- the record is its only source.
            with database.transaction() as cursor:
                cursor.execute(
                    "DELETE FROM message_trajectory_metadata "
                    "WHERE conversation_id = ? AND event_kind = ?",
                    (conversation_id, LIBRARY_PREPARATION_EVENT_KIND),
                )
            await console._session._close_console_session_tab(restored.id)
            assert all(item is not restored for item in store.sessions())
            assert (
                await console._workspace._resume_console_workspace_conversation(
                    conversation_id, reuse_existing=False
                )
                is True
            )
            without_record = next(
                item for item in store.sessions() if item.id == store.active_session_id
            )
            assert without_record is not restored
            assert without_record.incarnation_id != restored.incarnation_id
            assert without_record.persisted_conversation_id == conversation_id
            await console._sync_native_console_transcript(force=True)
            await pilot.pause()
            await until(lambda: FIRST in _text(host) and REPLY in _text(host))
            await until(lambda: ZERO_LINE not in _text(host))
            assert ZERO_LINE not in _text(host)


@pytest.mark.asyncio
async def test_a_grounded_send_says_how_many_sources_it_sent():
    host, gateway = _build()
    library = _Library(2)
    host.app_instance.library_rag_search_service = library
    async with host.run_test(size=(120, 40)) as pilot:
        with eager_tasks():
            _console, _controller, composer = await _automatic_console(host, pilot)
            await _send_first(host, pilot, composer, gateway)

            await until(
                lambda: _line_sits_under_the_user_turn(host, "Library: 2 sources sent")
            )
            assert library.calls == 1
            assert ZERO_LINE not in _text(host)


@pytest.mark.asyncio
async def test_the_line_paints_every_cell_from_the_transcript_edge_to_its_text():
    """No notch: the line's left inset is painted, not left to the layer below.

    Review of TASK-33621.51 saw the live line drawn with one cell in the
    terminal's default background left of its text: a ``margin`` exposes the
    transcript's background-effect layer, unlike the turn rows around it.
    """
    host, gateway = _build()
    host.app_instance.library_rag_search_service = _Library(2)
    async with host.run_test(size=(120, 40)) as pilot:
        with eager_tasks():
            console, _controller, composer = await _automatic_console(host, pilot)
            await _send_first(host, pilot, composer, gateway)
            await until(
                lambda: _line_sits_under_the_user_turn(host, "Library: 2 sources sent")
            )
            await pilot.pause()

            line = console.query_one(".console-transcript-library-outcome")
            strip = host.screen._compositor.render_strips()[line.region.y]
            left = line.parent.content_region.x
            text_start = strip.text.index("Library:")
            backgrounds = [
                {segment.style.bgcolor for segment in strip.crop(x, x + 1)}
                for x in range(left, text_start)
            ]
            assert backgrounds, "the line must be inset from the transcript edge"
            assert all(None not in cell for cell in backgrounds), backgrounds
            assert len(set().union(*backgrounds)) == 1, backgrounds


@pytest.mark.asyncio
async def test_a_send_once_without_library_says_why_the_search_paused():
    host, gateway = _build()
    library = _StalledLibrary()
    host.app_instance.library_rag_search_service = library
    async with host.run_test(size=(120, 40)) as pilot:
        with eager_tasks():
            console, controller, composer = await _automatic_console(host, pilot)
            controller._library_preparation_timeout = 0.2
            composer.load_draft(FIRST)
            await pilot.pause()
            press(host, "enter", "\r")
            await until(lambda: _paused_retrieval(controller))
            button = console.query_one("#console-trace-send-without-library", Button)
            await until(lambda: bool(button.display))

            button.press()
            await until(lambda: gateway.stream_calls == 1)
            await until(lambda: REPLY in _text(host))

            await until(
                lambda: _line_sits_under_the_user_turn(
                    host, "Library: sent once without Library · search timed out"
                )
            )
            library.release.set()
            await asyncio.sleep(0)


async def _retry_anyway_line(
    tmp_path,
    monkeypatch,
    first,
    second,
    *,
    expected_line=None,
    bypass=False,
    refused=False,
    stop=False,
):
    """Send ``DRAFT`` on Automatic Library until its delivery is unknown, then
    press Retry anyway. Returns the turn's outcome line on screen before and
    after the Retry, the queries searched for, the requests sent and the
    turn's saved Library outcomes.

    ``refused``: the trace refuses the Retry's reservation before anything is
    sent. ``stop``: Stop is pressed while the Retry's record is being written.

    The mounted Console of the trace recovery tests: real controller, store,
    runtime, transcript, provider adapter and trace runtime over a file-backed
    database; the provider answers HTTP 429, then its in-place retry's
    dispatch is unknown, which offers Retry anyway (TASK-33621.70).
    """
    from Tests.UI.test_console_blocked_send_recovery import (
        _mounted_console,
        _send,
        _until,
    )
    from Tests.UI.test_console_provider_error_copy import (
        answer_http,
        real_provider_adapter,
    )
    from Tests.UI.test_console_trace_recovery_after_provider_error import (
        DRAFT,
        fail_the_retry_reservation,
        search_automatically,
        unknown_delivery,
        visible_text,
    )

    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [429, 200], posts)
        queries = search_automatically(h, first, second)
        fail_the_retry_reservation(h, monkeypatch, "dispatch_unknown")
        if bypass:
            service = bound_app(h.controller).library_rag_search_service
            searched = service.search

            async def unavailable(query, *args, **kwargs):
                if not queries:
                    queries.append(query)
                    raise RuntimeError("fixture: the Library is unavailable")
                return await searched(query, *args, **kwargs)

            monkeypatch.setattr(service, "search", unavailable)
            await _send(h, DRAFT)
            button = h.console.query_one("#console-trace-send-without-library", Button)
            await _until(h.pilot, lambda: bool(button.display), timeout=30.0)
            button.press()
            await _until(
                h.pilot,
                lambda: h.store.dispatch_recovery_for_presentation(h.session.id)
                is not None,
                timeout=30.0,
                what=f"no unknown-delivery owner: {h.controller.run_state}",
            )
            await h.console._sync_native_console_chat_ui()
        else:
            await unknown_delivery(h)
        await _until(
            h.pilot, lambda: "Library:" in visible_text(h), timeout=30.0,
            what="the turn has no outcome line",
        )
        before = visible_text(h)

        retry = h.console.query_one("#console-dispatch-recovery-retry_anyway", Button)
        retry.focus()
        await h.pilot.pause(0.2)
        if refused or stop:
            await _held_retry(h, monkeypatch, refused=refused)
        else:
            await h.pilot.press("enter")
            # A completed reply can precede the Retry's saved outcome and the
            # compositor repaint. Wait for both within the original allowance.
            await _until(
                h.pilot,
                lambda: h.controller.run_state.status is ConsoleRunStatus.COMPLETED
                and (expected_line is None or expected_line in visible_text(h)),
                timeout=30.0,
                what=f"the Retry did not complete and paint {expected_line!r}",
            )
        if expected_line is None:
            await h.console._sync_native_console_chat_ui()
            await h.pilot.pause(0.5)
        return before, visible_text(h), list(queries), len(posts), _outcomes(h)


def _outcomes(h) -> list[str]:
    """The saved Library outcome of each turn, from the database."""
    import json

    session = next(item for item in h.store.sessions() if item.id == h.session.id)
    return [
        json.loads(row.payload_json)["outcome"]
        for row in h.database.get_trajectory_rows(session.persisted_conversation_id)
        if row.event_kind == LIBRARY_PREPARATION_EVENT_KIND
    ]


async def _held_retry(h, monkeypatch, *, refused: bool) -> None:
    """Press Retry anyway with its trace reservation refused, or with Stop
    pressed while the Retry's Library record is being written."""
    import threading

    from Tests.UI.test_console_blocked_send_recovery import _until
    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError

    gateway = h.controller.provider_gateway
    reserve, reservations = gateway._trace_call_boundary_factory, []

    def third_refused(request, resolution, route):
        reservations.append(route)
        if refused:
            raise TraceCallPersistenceError(reservation_status="not_established")
        return reserve(request, resolution, route)

    monkeypatch.setattr(gateway, "_trace_call_boundary_factory", third_refused)
    entered, release = threading.Event(), threading.Event()
    run_db_call = h.controller._run_durable_db_call

    async def held(call, *args):
        if "etry" not in getattr(call, "__qualname__", ""):
            return await run_db_call(call, *args)

        def write():
            entered.set()
            release.wait(30)
            return call(*args)

        return await run_db_call(write)

    monkeypatch.setattr(h.controller, "_run_durable_db_call", held)
    retry = h.console.query_one("#console-dispatch-recovery-retry_anyway", Button)
    retry.focus()
    await h.pilot.pause(0.2)
    await h.pilot.press("enter")
    try:
        if refused:
            await _until(
                h.pilot,
                lambda: reservations
                and h.controller.run_state.status.value in {"blocked", "failed", "idle"},
                timeout=30.0,
                what=f"the refused Retry did not settle: {h.controller.run_state}",
            )
        else:
            await _until(
                h.pilot, entered.is_set, timeout=30.0, what="no Retry record write"
            )
            h.controller.stop_active_run()
            await h.pilot.pause(0.3)
    finally:
        release.set()
    await _until(
        h.pilot,
        lambda: h.controller.run_state.status.value
        in {"completed", "blocked", "failed", "stopped", "idle"},
        timeout=30.0,
        what=f"the Retry did not settle: {h.controller.run_state}",
    )
    await h.pilot.pause(1.0)


ONE_SOURCE_LINE = "Library: 1 source sent"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "second", "line_before", "line_after"),
    [
        ("FIRST-EVIDENCE", None, ONE_SOURCE_LINE, ZERO_LINE),
        (None, "SECOND-EVIDENCE", ZERO_LINE, ONE_SOURCE_LINE),
    ],
    ids=["grounded-then-none", "none-then-grounded"],
)
async def test_a_retry_anyway_line_says_what_the_retry_sent(
    tmp_path, monkeypatch, first, second, line_before, line_after
):
    """TASK-33621.83 AC#1/#3 (owner decision 2026-11-29: the Retry of an
    Automatic turn searches the Library again).

    The Retry wrote no record, so the turn kept its first send's line: a reply
    sent with the Retry's evidence read "0 matches", and one sent with none
    read "1 source sent". The line now says what the Retry sent.
    """
    before, after, queries, posts, outcomes = await _retry_anyway_line(
        tmp_path, monkeypatch, first, second, expected_line=line_after
    )

    assert (len(queries), posts) == (2, 2)  # searched again, then sent
    assert outcomes == ["evidence_sent" if second else "zero_matches"]
    assert line_before in before and line_after not in before
    assert line_after in after, after
    assert line_before not in after, after


@pytest.mark.asyncio
async def test_a_retry_anyway_of_a_send_once_without_library_keeps_its_line(
    tmp_path, monkeypatch
):
    """TASK-33621.83 AC#2/#3: that Retry searches nothing, so the line stays."""
    before, after, queries, posts, _ = await _retry_anyway_line(
        tmp_path, monkeypatch, "FIRST-EVIDENCE", "SECOND-EVIDENCE", bypass=True
    )

    bypassed = "Library: sent once without Library · search failed"
    assert (len(queries), posts) == (1, 2)  # the paused search only
    assert bypassed in before and bypassed in after, after


@pytest.mark.asyncio
async def test_a_retry_anyway_the_trace_refuses_keeps_the_line(tmp_path, monkeypatch):
    """TASK-33621.83 review A-M1: the trace refuses the Retry's reservation, so
    nothing is sent ("Not sent: trace capture could not start"). The Retry
    replaced the turn's record before the reservation, so the line said what
    a request that never went out would have carried. The record is now
    replaced only when the gateway reports the request dispatched."""
    before, after, queries, posts, outcomes = await _retry_anyway_line(
        tmp_path, monkeypatch, "FIRST-EVIDENCE", None, refused=True
    )

    assert (len(queries), posts) == (2, 1)  # searched again, nothing sent
    assert ONE_SOURCE_LINE in before
    assert ONE_SOURCE_LINE in after and ZERO_LINE not in after, after
    assert outcomes == ["evidence_sent"]


@pytest.mark.asyncio
async def test_a_stop_while_the_retry_record_is_written_keeps_line_and_record_equal(
    tmp_path, monkeypatch
):
    """TASK-33621.83 review A-M1: Stop is pressed while the Retry's record is
    being written. The write commits (it is not cut off), so the line read
    afterwards must say what the database says."""
    _before, after, _queries, posts, outcomes = await _retry_anyway_line(
        tmp_path, monkeypatch, "FIRST-EVIDENCE", None, stop=True
    )

    lines = {"evidence_sent": ONE_SOURCE_LINE, "zero_matches": ZERO_LINE}
    (saved,) = outcomes
    shown = [line for line in lines.values() if line in after]
    assert shown == [lines[saved]], (saved, after)
    # The record is written once the request has gone out.
    assert (posts, saved) == (2, "zero_matches")


@pytest.mark.asyncio
async def test_a_retry_anyway_that_ends_on_an_error_waits_for_its_record(
    tmp_path, monkeypatch
):
    """TASK-33621.83 review A2-m1: the Retry's request goes out (the record
    write starts), then its in-place retry's dispatch is unknown, so the Retry
    leaves through its error exit. It did not wait for the write there: with a
    slow write the card came back over the first send's line while the
    database already held the Retry's. Every exit now waits for the write, and
    no write is left pending."""
    import time

    from Tests.UI.test_console_blocked_send_recovery import _mounted_console
    from Tests.UI.test_console_provider_error_copy import (
        answer_http,
        real_provider_adapter,
    )
    from Tests.UI.test_console_trace_recovery_after_provider_error import (
        fail_the_retry_reservation,
        search_automatically,
        unknown_delivery,
        visible_text,
    )
    from tldw_chatbook.Chat import console_library_preparation as preparation

    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        posts: list[str] = []
        real_provider_adapter(h, monkeypatch)
        answer_http(monkeypatch, [429], posts)
        search_automatically(h, "FIRST-EVIDENCE", None)
        fail_the_retry_reservation(h, monkeypatch, "dispatch_unknown", nth=(2, 4))
        replace = preparation.RetryLibraryRecord._replace

        def slow(self):
            time.sleep(1.5)
            replace(self)

        monkeypatch.setattr(preparation.RetryLibraryRecord, "_replace", slow)
        await unknown_delivery(h)
        assert ONE_SOURCE_LINE in visible_text(h)

        result = await h.controller.retry_dispatch_recovery(h.session.id)

        # Returned through the error exit, the card back for the unknown call.
        assert not result.accepted and len(posts) == 2
        assert h.store.dispatch_recovery_for_presentation(h.session.id) is not None
        assert _outcomes(h) == ["zero_matches"]
        assert not preparation._PENDING_RECORDS
        await h.console._sync_native_console_chat_ui()
        await h.pilot.pause(0.5)
        await h.console._sync_native_console_chat_ui()
        await h.pilot.pause(0.5)
        assert ZERO_LINE in visible_text(h) and ONE_SOURCE_LINE not in visible_text(h)
    assert not preparation._PENDING_RECORDS
