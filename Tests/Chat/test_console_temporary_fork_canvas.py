"""A temporary fork can answer and make Canvases while Canvas is on (TASK-58439).

A temporary chat needs its own live Canvas session before a reply can register
its run. Only new and restored chats got one, so in a temporary fork every
reply failed with ``canvas_session_not_active`` before its request was sent.

The controller, agent bridge, Canvas tools and SQLite file are real; only the
provider's replies are scripted.
"""

from __future__ import annotations

import json

import pytest

from Tests.Chat.test_console_recovery_canvas_owner import (
    _canvas_console,
    _raise,
    _reply,
    _saved,
    _send,
    _tool,
)
from tldw_chatbook.Canvas.models import CanvasScope

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]


def _snapshot(app, *, durable=False):
    store = app.store
    return store.stage_fork_snapshot(
        store.issue_fork_fence(_reply(app).id),
        title="Fork",
        fork_session_id="fork",
        fork_conversation_id="fork-chat" if durable else None,
        destination_durable=durable,
    )


async def test_a_temporary_fork_answers_and_is_saved_with_its_canvas(
    tmp_path, monkeypatch
):
    async with _canvas_console(tmp_path, monkeypatch, temporary=True) as app:
        app.store.canvas_promotion_participant = app.canvas
        assert (await _send(app, "first")).accepted
        app.session = app.store.register_fork_snapshot(_snapshot(app), activate=True)
        sent = len(app.sent)
        app.replies = [_tool("canvas_create", title="Made", html="<p>made</p>")]

        result = await _send(app, "second")

        assert result.accepted, result.visible_copy
        assert len(app.sent) == sent + 2
        assert _reply(app).content == f"Reply {len(app.sent)}"
        assert app.store.promote_ephemeral_session(app.session.id)
        owner = _reply(app).persisted_message_id
        assert _saved(app) == [("Made", 1, "<p>made</p>", owner)]


def _assert_no_canvas_session(app, session_id):
    scope = CanvasScope(
        session_id=session_id,
        conversation_id=None,
        active_message_ids=(),
        selected_canvas_id=None,
        selected_revision_id=None,
        run_id="probe",
        ephemeral=True,
    )
    with pytest.raises(RuntimeError, match="canvas_session_not_active"):
        app.canvas.register_run(scope, assistant_message_id="probe", temporary=True)


async def test_a_saved_fork_gets_no_temporary_canvas_session(tmp_path, monkeypatch):
    async with _canvas_console(tmp_path, monkeypatch) as app:
        assert (await _send(app, "first")).accepted

        fork = app.store.register_fork_snapshot(_snapshot(app, durable=True))

        assert not fork.ephemeral
        _assert_no_canvas_session(app, fork.id)


async def test_a_fork_that_fails_to_open_leaves_no_canvas_session(
    tmp_path, monkeypatch
):
    async with _canvas_console(tmp_path, monkeypatch, temporary=True) as app:
        assert (await _send(app, "first")).accepted
        snapshot = _snapshot(app)
        with monkeypatch.context() as patch:
            # The last step of opening a fork, after its Canvas session began.
            patch.setattr(app.store, "_activate_session", _raise)
            with pytest.raises(RuntimeError):
                app.store.register_fork_snapshot(snapshot, activate=True)
        _assert_no_canvas_session(app, "fork")

        # The source keeps its own session, and the same fork can be opened again.
        assert (await _send(app, "still here")).accepted
        app.session = app.store.register_fork_snapshot(snapshot)
        assert (await _send(app, "second")).accepted


async def test_a_failed_canvas_reply_does_not_stop_a_fork_from_saving(
    tmp_path, monkeypatch
):
    async with _canvas_console(tmp_path, monkeypatch, temporary=True) as app:
        app.store.canvas_promotion_participant = app.canvas
        assert (await _send(app, "first")).accepted
        app.session = app.store.register_fork_snapshot(_snapshot(app), activate=True)
        app.replies = [_tool("canvas_create", title="Kept", html="<p>kept</p>")]
        assert (await _send(app, "second")).accepted
        kept = _reply(app)
        lost = _tool("canvas_create", title="Lost", html="<p>lost</p>")
        answers = [{"choices": [{"message": lost}]}]

        def provider(*_args, **_kwargs):
            if not answers:
                raise RuntimeError("provider failed")
            return answers.pop()

        with monkeypatch.context() as patch:
            patch.setattr(app.gateway, "_chat_api_call_fn", provider)
            await _send(app, "third")
        failed = _reply(app)
        assert failed.id != kept.id
        assert failed.status == "failed"
        assert failed.metadata.canvas_cards

        assert app.store.promote_ephemeral_session(app.session.id)

        made_by = app.store.get_message(kept.id).persisted_message_id
        assert _saved(app) == [("Kept", 1, "<p>kept</p>", made_by)]
        row = app.db.get_message_by_id(_reply(app).persisted_message_id)
        cards = json.loads(row["metadata_json"])["canvas_cards"]
        assert [(card["title"], card["status"]) for card in cards] == [
            ("Lost", "discarded")
        ]
