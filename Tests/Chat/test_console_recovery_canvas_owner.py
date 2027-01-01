"""A reply's Canvas run ends with that reply, so a Retry can start its own (TASK-49707).

A reply registers one Canvas run before the agent starts. Nothing released it
when the reply ended without closing its turn: the write that closes it failed,
or the run failed while it was being set up. The next attempt at the same reply
was then refused with ``canvas_assistant_owner_already_registered``, for as long
as the app ran.

Everything here is the real controller, agent bridge, Canvas tools and SQLite
file; only the provider's replies are scripted.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
from loguru import logger

from Tests.Chat.test_console_project_instruction_traces import _project_console
from tldw_chatbook.Canvas.service import CanvasService
from tldw_chatbook.Chat.console_canvas_controller import ConsoleCanvasController
from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus
from tldw_chatbook.Chat.console_chat_store import ConsoleDispatchSettlementError
from tldw_chatbook.Utils.persistent_diagnostics import PersistentDiagnosticFilter

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]

#: Raised by every injected fault; it must never reach the log.
SECRET = "PRIVATE-CONVERSATION-TEXT"
RETRY_FAILED = "Response recovery failed. Try again or discard."


def _tool(name, **arguments):
    call = {"name": name, "arguments": json.dumps(arguments)}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": f"call-{name}", "type": "function", "function": call}],
    }


@asynccontextmanager
async def _canvas_console(tmp_path, monkeypatch, *, temporary=False, capture=False):
    """A chat with Canvas on; ``app.replies`` scripts the provider's next replies."""
    async with _project_console(
        tmp_path, monkeypatch, hosted=True, capture_enabled=capture
    ) as console:
        canvas = ConsoleCanvasController(durable_service=CanvasService(console.db))
        console.store.canvas_turn_controller = canvas
        session = console.session
        if temporary:
            session = console.store.create_session(
                workspace_id="project-trace", settings=session.settings, ephemeral=True
            )
        app = SimpleNamespace(
            db=console.db,
            store=console.store,
            controller=console.controller,
            gateway=console.gateway,
            session=session,
            canvas=canvas,
            repository=console.store.persistence.console_dispatch_repository,
            replies=[],
            sent=[],
        )

        def provider(*_args, **kwargs):
            app.sent.append(kwargs["messages_payload"])
            reply = app.replies.pop(0) if app.replies else None
            reply = reply or {"role": "assistant", "content": f"Reply {len(app.sent)}"}
            return {"choices": [{"message": reply}]}

        monkeypatch.setattr(console.gateway, "_chat_api_call_fn", provider)
        yield app


def _raise(*_args, **_kwargs):
    raise RuntimeError(SECRET)


def _fail_once(monkeypatch, target, name):
    """Make the next call of ``target.name`` raise; later ones run as usual."""
    real, pending = getattr(target, name), [True]

    def once(*args, **kwargs):
        if pending:
            pending.clear()
            raise RuntimeError(SECRET)
        return real(*args, **kwargs)

    monkeypatch.setattr(target, name, once)


def _refuse_close(app, monkeypatch, *, times=1):
    """Refuse the write that closes a complete reply, ``times`` times."""
    real, left = app.repository.settle_with_assistant, [times]

    def settle(settlement):
        if left[0] and settlement.terminal_state == "complete":
            left[0] -= 1
            raise RuntimeError(SECRET)
        return real(settlement)

    monkeypatch.setattr(app.repository, "settle_with_assistant", settle)


async def _send(app, text="Make it"):
    return await app.controller.submit_draft(text, session_id=app.session.id)


async def _retry(app):
    return await app.controller.retry_dispatch_recovery(app.session.id)


def _actions(app):
    card = app.store.dispatch_recovery_for_presentation(app.session.id)
    return [action.label for action in card.actions if action.enabled] if card else None


def _reply(app):
    rows = app.store.messages_for_session(app.session.id)
    return [row for row in rows if row.role.value == "assistant"][-1]


def _saved(app):
    """Every saved revision: (title, sequence, html, message that made it)."""
    return [
        tuple(row)
        for row in app.db.get_connection()
        .execute(
            "SELECT title, sequence, html, origin_message_id FROM canvas_revisions "
            "ORDER BY title, sequence"
        )
        .fetchall()
    ]


def _update(app, html):
    """An update of the chat's one saved Canvas from its latest saved revision."""
    canvas_id, revision_id = (
        app.db.get_connection()
        .execute(
            "SELECT canvas_id, id FROM canvas_revisions WHERE title = 'Kept' "
            "ORDER BY sequence DESC LIMIT 1"
        )
        .fetchone()
    )
    return _tool(
        "canvas_update",
        canvas_id=canvas_id,
        expected_parent_revision_id=revision_id,
        html=html,
    )


@pytest.fixture
def log():
    """The records ``persist_event`` wrote (``causes``) and every line (``all``)."""
    seen = SimpleNamespace(causes=[], all=[])
    metadata, everywhere = logging.Handler(), logging.Handler()
    metadata.addFilter(PersistentDiagnosticFilter())
    metadata.emit = lambda record: seen.causes.append(record.getMessage())
    everywhere.emit = lambda record: seen.all.append(everywhere.format(record))
    root = logging.getLogger()
    root.addHandler(metadata)
    root.addHandler(everywhere)
    sink = logger.add(seen.all.append, level="TRACE", format="{message}\n{exception}")
    yield seen
    logger.remove(sink)
    root.removeHandler(metadata)
    root.removeHandler(everywhere)


def _assert_cause_logged(log, event):
    """A record names the injected fault's place; no line has its text."""
    causes = [line for line in log.causes if line.startswith(f"event={event} ")]
    assert any(
        "exception_type=RuntimeError" in line
        and "raise_module=Tests.Chat.test_console_recovery_canvas_owner" in line
        and "site_module=tldw_chatbook." in line
        for line in causes
    ), log.causes
    assert SECRET not in "".join(log.all)


@pytest.mark.parametrize("failed_closes", [1, 2])
async def test_retry_anyway_sends_and_saves_only_its_own_canvases(
    tmp_path, monkeypatch, failed_closes
):
    """AC#1/#2, saved chat: the retry is sent and its revisions land once.

    The attempt that could not be closed made one Canvas and changed a saved
    one. Neither was saved, so they go with its reply; the saved Canvas keeps
    its first revision and gains only the retry's.
    """
    async with _canvas_console(tmp_path, monkeypatch) as app:
        app.replies = [_tool("canvas_create", title="Kept", html="<p>one</p>")]
        assert (await _send(app)).accepted
        first = _reply(app).persisted_message_id
        assert _saved(app) == [("Kept", 1, "<p>one</p>", first)]

        _refuse_close(app, monkeypatch, times=failed_closes)
        app.replies = [
            _tool("canvas_create", title="Lost", html="<p>lost</p>"),
            _update(app, "<p>lost</p>"),
        ]
        assert (await _send(app)).terminal_status is ConsoleRunStatus.BLOCKED
        for _press in range(failed_closes - 1):
            requests = len(app.sent)
            app.replies = [_update(app, "<p>lost again</p>")]
            again = await _retry(app)
            assert (again.accepted, again.visible_copy) == (False, RETRY_FAILED)
            assert len(app.sent) == requests + 2  # it was sent; its close failed
        assert _actions(app) == ["Retry anyway", "Discard"]
        assert len(_saved(app)) == 1

        requests = len(app.sent)
        app.replies = [
            _tool("canvas_create", title="Made", html="<p>made</p>"),
            _update(app, "<p>two</p>"),
        ]
        result = await _retry(app)

        assert result.accepted, result.visible_copy
        assert len(app.sent) == requests + 3
        reply = _reply(app)
        assert reply.status == "complete"
        assert reply.content == f"Reply {len(app.sent)}"
        assert _actions(app) is None
        owner = reply.persisted_message_id
        assert _saved(app) == [
            ("Kept", 1, "<p>one</p>", first),
            ("Kept", 2, "<p>two</p>", owner),
            ("Made", 1, "<p>made</p>", owner),
        ]
        cards = json.loads(app.db.get_message_by_id(owner)["metadata_json"])
        assert [
            (card["title"], card["sequence"], card["status"])
            for card in cards["canvas_cards"]
        ] == [("Made", 1, "updated"), ("Kept", 2, "updated")]


async def test_retry_anyway_sends_in_a_temporary_chat(tmp_path, monkeypatch):
    """AC#1, temporary chat: the retry's Canvas is the only one, and Save works.

    A temporary turn has no closing write to refuse, so its close is refused in
    the store and its turn is handed to recovery as every card's owner is.
    """
    async with _canvas_console(tmp_path, monkeypatch, temporary=True) as app:
        with monkeypatch.context() as patch:
            patch.setattr(
                app.store, "settle_dispatch_recovery", lambda *_a, **_k: False
            )
            app.replies = [_tool("canvas_create", title="Lost", html="<p>lost</p>")]
            with pytest.raises(ConsoleDispatchSettlementError):
                await _send(app)
        assert app.store.mark_dispatch_recovery_needed(app.session.id, _reply(app).id)
        assert _actions(app) == ["Retry anyway", "Discard"]

        requests = len(app.sent)
        app.replies = [_tool("canvas_create", title="Made", html="<p>made</p>")]
        result = await _retry(app)

        assert result.accepted, result.visible_copy
        assert len(app.sent) == requests + 2
        assert _reply(app).status == "complete"
        # What Save chat writes; it refuses while any run is unsettled.
        contribution = app.canvas.promotion_contribution(app.session.id)
        assert [
            (row.info.title, row.source) for row in contribution.turn.revisions
        ] == [("Made", "<p>made</p>")]


async def test_a_regenerated_reply_does_not_stop_a_temporary_chat_from_saving(
    tmp_path, monkeypatch
):
    """A regenerated temporary reply left its run open, and Save chat refused."""
    async with _canvas_console(tmp_path, monkeypatch, temporary=True) as app:
        app.replies = [_tool("canvas_create", title="Kept", html="<p>one</p>")]
        await _send(app)
        assert (await app.controller.regenerate_message(_reply(app).id)).accepted

        contribution = app.canvas.promotion_contribution(app.session.id)

        assert [row.info.title for row in contribution.turn.revisions] == ["Kept"]


@pytest.mark.parametrize(
    ("owner", "fault", "event"),
    [
        # After Canvas is registered, before the run that would settle it.
        ("store", "prepare_progress_inbox", "accepted_turn_held"),
        # Inside the run, which returns its error instead of raising it.
        ("gateway", "_verify_trace_shadow", "provider_call_failed"),
    ],
)
async def test_retry_response_sends_after_a_press_that_failed_unsent(
    tmp_path, monkeypatch, log, owner, fault, event
):
    """AC#1/#3: a Retry response that failed before its request can be repeated."""
    async with _canvas_console(tmp_path, monkeypatch) as app:
        _fail_once(monkeypatch, app.repository, "cas_state")
        assert (await _send(app)).terminal_status is ConsoleRunStatus.BLOCKED
        assert _actions(app) == ["Retry response", "Discard"]
        log.causes.clear()
        with monkeypatch.context() as patch:
            patch.setattr(getattr(app, owner), fault, _raise)
            await _retry(app)
        assert _actions(app) == ["Retry response", "Discard"]
        assert app.sent == []
        _assert_cause_logged(log, event)

        app.replies = [_tool("canvas_create", title="Made", html="<p>made</p>")]
        result = await _retry(app)

        assert result.accepted, result.visible_copy
        assert _reply(app).status == "complete"
        assert [row[:2] for row in _saved(app)] == [("Made", 1)]


async def test_a_failed_reply_can_be_retried_after_a_failed_setup(
    tmp_path, monkeypatch
):
    """The same run left behind by a reply that ended as failed, with no card."""
    async with _canvas_console(tmp_path, monkeypatch) as app:
        _fail_once(monkeypatch, app.store, "prepare_progress_inbox")
        await _send(app)
        assert (_reply(app).status, _actions(app)) == ("failed", None)

        app.replies = [_tool("canvas_create", title="Made", html="<p>made</p>")]
        result = await app.controller.retry_message(_reply(app).id)

        assert result.accepted, result.visible_copy
        assert _reply(app).status == "complete"
        assert [row[:2] for row in _saved(app)] == [("Made", 1)]


async def test_a_discarded_attempt_does_not_hold_the_canvas_it_changed(
    tmp_path, monkeypatch
):
    """AC#2: after Discard the next turn updates the saved Canvas without conflict."""
    async with _canvas_console(tmp_path, monkeypatch) as app:
        app.replies = [_tool("canvas_create", title="Kept", html="<p>one</p>")]
        await _send(app)
        _refuse_close(app, monkeypatch)
        app.replies = [_update(app, "<p>lost</p>")]
        await _send(app)
        assert (await app.controller.discard_dispatch_recovery(app.session.id)).accepted

        app.replies = [_update(app, "<p>two</p>")]
        assert (await _send(app)).accepted

        assert [row[:3] for row in _saved(app)] == [
            ("Kept", 1, "<p>one</p>"),
            ("Kept", 2, "<p>two</p>"),
        ]


async def test_a_retry_with_canvas_off_shows_no_card_of_the_ended_attempt(
    tmp_path, monkeypatch
):
    """AC#2: the ended attempt's Canvas is not shown on the retry's reply."""
    async with _canvas_console(tmp_path, monkeypatch) as app:
        _refuse_close(app, monkeypatch)
        app.replies = [_tool("canvas_create", title="Lost", html="<p>lost</p>")]
        await _send(app)
        monkeypatch.setattr(app.controller, "_canvas_enabled_reader", lambda: False)

        assert (await _retry(app)).accepted

        saved = app.db.get_message_by_id(_reply(app).persisted_message_id)
        assert not json.loads(saved["metadata_json"]).get("canvas_cards")
        assert _saved(app) == []


async def test_a_worker_that_outlives_its_reply_cannot_touch_the_next_run(
    tmp_path, monkeypatch
):
    """AC#2: the ended run's own late finish or Canvas call changes nothing."""
    async with _canvas_console(tmp_path, monkeypatch) as app:
        runs = []
        real = app.canvas.register_run

        def register(scope, **kwargs):
            runs.append((scope, real(scope, **kwargs)))
            return runs[-1][1]

        monkeypatch.setattr(app.canvas, "register_run", register)
        _refuse_close(app, monkeypatch)
        app.replies = [_tool("canvas_create", title="Lost", html="<p>lost</p>")]
        await _send(app)
        (scope, ended) = runs[0]
        reply = _reply(app).id
        next_scope = replace(scope, run_id="next-run")
        real(next_scope, assistant_message_id=reply, temporary=False)

        with pytest.raises(RuntimeError, match="canvas_scope_unavailable"):
            ended.create_canvas(
                scope, tool_call_id="late", title="Late", html="<p>late</p>"
            )
        assert (
            ended.finish_assistant_run(
                reply, actual_run_id=scope.run_id, terminal_status="done"
            )
            is None
        )
        assert app.canvas.is_scope_current(next_scope)


async def test_a_failed_retry_anyway_logs_its_cause_without_its_text(
    tmp_path, monkeypatch, log
):
    """AC#3: the error's type and place are logged, never its message."""
    async with _canvas_console(tmp_path, monkeypatch) as app:
        _refuse_close(app, monkeypatch)
        await _send(app)
        _fail_once(monkeypatch, app.canvas, "register_run")
        log.causes.clear()

        result = await _retry(app)

        assert (result.accepted, result.visible_copy) == (False, RETRY_FAILED)
        _assert_cause_logged(log, "recovery_failed")
        assert (await _retry(app)).accepted


@pytest.mark.parametrize("fault", ["raises", "refuses"])
async def test_a_failed_discard_logs_its_cause_without_its_text(
    tmp_path, monkeypatch, log, fault
):
    """AC#3, Discard: a write that raises, and one the database turns down."""
    async with _canvas_console(tmp_path, monkeypatch) as app:
        _refuse_close(app, monkeypatch)
        await _send(app)
        if fault == "raises":
            _fail_once(monkeypatch, app.repository, "settle_with_assistant")
        else:
            app.db.get_connection().execute(
                "UPDATE console_dispatch_checkpoints SET checkpoint_revision = 99"
            )
            app.db.get_connection().commit()
        log.causes.clear()

        result = await app.controller.discard_dispatch_recovery(app.session.id)

        assert not result.accepted
        if fault == "raises":
            _assert_cause_logged(log, "reply_settlement_failed")
        else:
            assert [
                line for line in log.causes if "reply_settlement_refused" in line
            ] == [
                "event=reply_settlement_refused component=console "
                "operation=discarded status=conflict"
            ]
