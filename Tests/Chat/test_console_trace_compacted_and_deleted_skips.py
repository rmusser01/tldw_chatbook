"""The message after Compact now or a deleted reply is captured on the agent path.

ADR-337 amendments of 2026-12-06 (owner decisions 17 and 18; TASK-33621.242,
TASK-33621.243). The helpers come from the traced-actions file, so this file
adds nothing to that file's lane.
"""

from __future__ import annotations

import pytest

from Tests.Chat.test_console_trace_action_calls import (
    _assert_traced_as_sent,
    _call_rows,
    _console,
    _last,
    _send,
    _stop_a_continue,
    close_idle_handles,  # noqa: F401  (fixture used through pytestmark)
)

# The Console bridge reads the tool gates through config, which keeps the
# collection-time profile only (TASK-41508; RecoveryRequired otherwise).
pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("close_idle_handles"),
]

# ADR-337 amendments of 2026-12-06 (owner decisions 17 and 18; TASK-33621.242
# and TASK-33621.243). Real controller, only the hosted provider faked.

_AGENT_SHAPES = ["bare", "agents_md", "mixins", "agents_md+mixins"]


async def _three_captured(app):

    for text in ("After the compaction", "And then?", "Finally?"):
        await _send(app, text)
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", _AGENT_SHAPES)
async def test_the_message_after_compact_now_after_a_stopped_continue_is_captured(
    tmp_path, monkeypatch, shape
):
    """Four long messages, a Continue stopped before any reply, Compact now,
    then a message: it hangs off the stopped Continue's empty reply, which the
    request skips at the end of the compacted history (decision 17). It and
    the two after it are captured; the empty reply's call keeps its row and is
    not reported as answered (TASK-33621.242)."""

    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        mixins="mixins" in shape,
        replies=replies,
    ) as app:
        for turn in range(4):
            await _send(app, f"Turn {turn}: " + "older words " * 400)
        await _stop_a_continue(app, replies)
        compacted, copy = await app.controller.compact_context_now(app.session.id)
        assert compacted, copy
        before = _call_rows(app)
        assert before[-1][1] == "dispatch_unknown"

        await _three_captured(app)

        assert _call_rows(app)[: len(before)] == before
        # No response, no outcome and no response link: never reported answered.
        assert (before[-1][2], before[-1][4], before[-1][5]) == (None, None, 0)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", _AGENT_SHAPES)
async def test_the_message_after_a_deleted_reply_of_the_message_after_a_deleted_message_is_captured(
    tmp_path, monkeypatch, shape
):
    """Two answered messages, a third deleted, the next sent (it replaces the
    deleted user's row), its reply deleted, then a message: the proof accepts a
    history without the run's verified reply when that reply is deleted
    (decision 18). It and the two after it are captured; the deleted reply's
    call stays in the trace untouched (TASK-33621.243)."""

    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        mixins="mixins" in shape,
    ) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        await _send(app, "Later")
        app.store.delete_message(_last(app, "user").id)
        await _send(app, "After the deleted message")
        app.store.delete_message(_last(app, "assistant").id)
        before = _call_rows(app)

        await _three_captured(app)

        assert _call_rows(app)[: len(before)] == before


async def _after_a_deleted_message(app):
    """Two answered messages, a third deleted, then the next one sent."""
    await _send(app, "Hello")
    await _send(app, "And now?")
    await _send(app, "Later")
    app.store.delete_message(_last(app, "user").id)
    await _send(app, "After the deleted message")


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("how", ["edited", "undeleted_at_binding"])
async def test_only_a_deleted_verified_reply_is_accepted_missing_from_the_history(
    tmp_path, monkeypatch, how
):
    """Decision 18 names one case. A verified reply that was edited in place is
    not the run's reply any more, and one deleted at planning but back by
    binding is proven again there: both refuse (`unsupported_surface_change`
    at planning, `rewritten_tail_unavailable` at binding), send nothing and
    leave the earlier calls untouched (TASK-33621.243)."""
    from tldw_chatbook.Chat import console_trace_rewritten_tail as tails
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

    async with _console(tmp_path, monkeypatch, project=True, hosted=True) as app:
        await _after_a_deleted_message(app)
        reply = _last(app, "assistant")
        refusals = []
        if how == "edited":
            assert app.store.persistence.update_message_content(
                message_id=reply.persisted_message_id,
                content="Edited reply.",
                image_data=None,
                image_mime_type=None,
                preserve_descendants=True,
            )
        else:
            app.store.delete_message(reply.id)
            persist = ConsoleTraceService.persist_request
            validate = tails.validate_rewritten_tail

            def undelete(self, *args, **kwargs):
                monkeypatch.setattr(ConsoleTraceService, "persist_request", persist)
                with app.db.transaction() as cursor:
                    cursor.execute(
                        "UPDATE messages SET deleted = 0 WHERE id = ?",
                        (reply.persisted_message_id,),
                    )
                return persist(self, *args, **kwargs)

            def recheck(*args, **kwargs):
                try:
                    return validate(*args, **kwargs)
                except ValueError as exc:
                    refusals.append(exc.args)
                    raise

            monkeypatch.setattr(ConsoleTraceService, "persist_request", undelete)
            monkeypatch.setattr(tails, "validate_rewritten_tail", recheck)
        before, sent = _call_rows(app), len(app.sent)

        await app.controller.submit_draft("Next?", session_id=app.session.id)

        assert len(app.sent) == sent
        assert app.controller.run_state.status.value == "blocked"
        assert _call_rows(app)[: len(before)] == before
        if how == "edited":
            assert app.reservation_errors == ["unsupported_surface_change"]
        else:
            assert refusals == [("rewritten_tail_unavailable",)]


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_skipped_reply_that_gains_text_before_binding_is_refused_after_compact_now(
    tmp_path, monkeypatch
):
    """The skip decision 17 admits is proven again at dispatch binding: the
    stopped Continue's empty reply gains text between planning and binding, so
    the binding refuses (`rewritten_tail_unavailable`) and nothing is sent
    (TASK-33621.242)."""
    from tldw_chatbook.Chat import console_trace_rewritten_tail as tails
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        for turn in range(4):
            await _send(app, f"Turn {turn}: " + "older words " * 400)
        await _stop_a_continue(app, replies)
        compacted, copy = await app.controller.compact_context_now(app.session.id)
        assert compacted, copy
        (skipped,) = [
            row
            for row in app.store.messages_for_session(app.session.id)
            if row.role.value == "assistant" and not row.content
        ]
        persist, validate = (
            ConsoleTraceService.persist_request,
            tails.validate_rewritten_tail,
        )
        refusals = []

        def late_text(self, *args, **kwargs):
            monkeypatch.setattr(ConsoleTraceService, "persist_request", persist)
            assert app.store.persistence.update_message_content(
                message_id=skipped.persisted_message_id,
                content="Late text.",
                image_data=None,
                image_mime_type=None,
                preserve_descendants=True,
            )
            return persist(self, *args, **kwargs)

        def recheck(*args, **kwargs):
            try:
                return validate(*args, **kwargs)
            except ValueError as exc:
                refusals.append(exc.args)
                raise

        monkeypatch.setattr(ConsoleTraceService, "persist_request", late_text)
        monkeypatch.setattr(tails, "validate_rewritten_tail", recheck)
        before, sent = _call_rows(app), len(app.sent)

        await app.controller.submit_draft("After", session_id=app.session.id)

        assert refusals == [("rewritten_tail_unavailable",)]
        assert len(app.sent) == sent
        assert _call_rows(app)[: len(before)] == before
