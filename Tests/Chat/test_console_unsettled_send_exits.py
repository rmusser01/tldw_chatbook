"""TASK-58147: every exit of a send settles its question.

A question is shown as soon as it is sent. Whatever ends the send before it is
accepted must leave the question marked as not sent (or take it back), the
chat idle, and the next send possible. Otherwise the question is stuck: no
running send, no card, and nothing the user can press.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

from Tests.Agents.test_hooks_v2_execution import command
from Tests.Chat.console_controller_factory import bind_runtime_app
from Tests.Chat.test_console_fleet_wake import _controller_rig
from Tests.Chat.test_console_turn_resend import (
    REPLY,
    SYSTEM,
    USER,
    _console,
    _path,
)
from Tests.Chat.test_console_turn_resend import databases  # noqa: F401 - fixture
from tldw_chatbook.Agents.hooks_v2.engine import HookEventOutcome
from tldw_chatbook.Agents.hooks_v2.validation import parse_result
from tldw_chatbook.Chat import console_automatic_submission
from tldw_chatbook.Chat.console_chat_controller import FEEDBACK_ACTIVE_RUN_STATUSES
from tldw_chatbook.Chat.console_message_actions import is_refused_echo
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest
from tldw_chatbook.Chat.console_turn_preparation import ConsoleTurnPreparationState

pytestmark = pytest.mark.bootstrap_profile

# A plain draft has a preparation; a /-prefixed one has none.
DRAFTS = ["stuck question", "/not-a-command stuck question"]


@pytest.fixture
def broken():
    """What is broken in a test; its own object, so undo() keeps the suite's patches."""
    with pytest.MonkeyPatch.context() as patch:
        yield patch


def _chat(tmp_path, databases, ephemeral=False):  # noqa: F811
    console = _console(tmp_path, databases)
    if ephemeral:
        session = console.store.create_session(title="Temporary", ephemeral=True)
        console.session_id = session.id
    return console


def _during_second_check(broken, console, action):
    """Run ``action`` in the compaction check after skills and hooks ran."""
    real = console.controller._compaction_admission_check

    async def hook_input(*_args, **_kwargs):  # grows the request: a second check
        return [{"role": "user", "content": "hook context"}]

    async def check(**kwargs):
        if kwargs["after_side_effects"]:
            await action()
        return await real(**kwargs)

    broken.setattr(console.controller, "_submission_hook_input", hook_input)
    broken.setattr(console.controller, "_compaction_admission_check", check)


async def _assert_settled(console, broken, draft):
    """The question is not sent, the chat is idle, and the next send works."""
    problems = []
    if not any(row.content == draft for row in _path(console)):
        if console.store.session_draft(console.session_id) != draft:
            problems.append("the text is lost: not in the chat, not in the composer")
    for row in _path(console):
        if row.role is USER and row.content == draft and not is_refused_echo(row):
            problems.append(f"question still {row.status}, pending={row.awaits_acceptance}")
    state = console.controller.run_state_for(console.session_id)
    if state.status in FEEDBACK_ACTIVE_RUN_STATUSES:
        problems.append(f"run state {state.status.value}: {state.visible_copy}")
    held = console.store.preparation_for_session(console.session_id)
    if held is not None:
        problems.append(f"preparation left {held.state.value}")
    broken.undo()
    result = await console.controller.submit_draft("next", session_id=console.session_id)
    if not result.accepted:
        problems.append(f"next send refused: {result.visible_copy}")
    elif draft in str(console.gateway.seen[-1]):
        problems.append("the unsent question went out with the next send")
    assert not problems, problems


async def _held(console, broken, draft="stuck question"):
    """A send whose save failed: it waits on its card, for Retry or Cancel."""

    def refuse(*_args, **_kwargs):
        raise RuntimeError("database is locked")

    with broken.context() as patch:
        patch.setattr(console.store, "commit_durable_turn", refuse)
        result = await console.controller.submit_draft(draft)
    assert not result.accepted
    held = console.store.preparation_for_session(console.session_id)
    assert held.state is ConsoleTurnPreparationState.PAUSED
    return held


@pytest.mark.parametrize("draft", DRAFTS)
@pytest.mark.parametrize("ephemeral", [False, True], ids=["saved", "temporary"])
@pytest.mark.parametrize("how", ["cancelled", "raises"])
async def test_a_send_that_ends_in_the_second_compaction_check(
    tmp_path, databases, broken, draft, ephemeral, how  # noqa: F811
):
    console = _chat(tmp_path, databases, ephemeral)
    reached = asyncio.Event()

    async def action():
        reached.set()
        if how == "raises":
            raise RuntimeError("token count failed")
        await asyncio.Event().wait()

    _during_second_check(broken, console, action)
    send = asyncio.create_task(console.controller.submit_draft(draft))
    await asyncio.wait_for(reached.wait(), 10)
    if how == "cancelled":
        send.cancel()
    with pytest.raises(asyncio.CancelledError if how == "cancelled" else RuntimeError):
        await send

    await _assert_settled(console, broken, draft)


async def test_a_preparation_cancelled_before_provider_dispatch(
    tmp_path, databases, broken  # noqa: F811
):
    """"Prepared turn changed before provider dispatch." """
    console = _chat(tmp_path, databases)

    async def cancel():
        held = console.store.preparation_for_session(console.session_id)
        console.controller.cancel_library_preparation(held.preparation_id)

    _during_second_check(broken, console, cancel)
    result = await console.controller.submit_draft("stuck question")
    assert result.visible_copy == "Prepared turn changed before provider dispatch."

    await _assert_settled(console, broken, "stuck question")


@pytest.mark.parametrize("draft", DRAFTS)
@pytest.mark.parametrize(
    ("ephemeral", "check"),
    [(False, "first"), (True, "first"), (True, "at acceptance")],
)
async def test_a_hook_continuation_that_is_no_longer_current(
    tmp_path, databases, broken, draft, ephemeral, check  # noqa: F811
):
    console = _chat(tmp_path, databases, ephemeral)
    coordinator = console.controller.prompt_queue_coordinator

    def used_up():
        raise PermissionError("continuation admission is closed")

    if check == "first":
        broken.setattr(coordinator, "continuation_current", lambda *_args: False)
    else:
        gate = SimpleNamespace(consume=used_up)
        broken.setattr(coordinator, "continuation_contribution", lambda *_args: gate)
    result = await console.controller.submit_draft(draft)
    assert result.visible_copy == "Hook continuation is no longer current."

    await _assert_settled(console, broken, draft)
    assert result.visible_copy in [row.content for row in _path(console)]


@pytest.mark.parametrize("resumed", [False, True], ids=["fresh", "resumed"])
async def test_a_reply_from_outside_the_composer_leaves_the_draft_alone(
    tmp_path, databases, broken, resumed  # noqa: F811
):
    """Buddy and phone replies never came from the composer."""
    console = _chat(tmp_path, databases)
    controller, store, chat = console.controller, console.store, console.session_id

    async def fails(*_args):
        raise RuntimeError("token count failed")

    def refuse(*_args, **_kwargs):
        raise RuntimeError("database is locked")

    def reply():
        return controller.submit_draft("reply", session_id=chat, preserve_composer=True)

    store.set_session_draft(chat, "my own words")
    if resumed:
        with broken.context() as patch:
            patch.setattr(store, "commit_durable_turn", refuse)
            assert not (await reply()).accepted
        held = store.preparation_for_session(chat)
        broken.setattr(controller, "_submission_hook_input", fails)
        assert not (
            await controller.retry_library_preparation(held.preparation_id)
        ).accepted
    else:
        _during_second_check(broken, console, fails)
        with pytest.raises(RuntimeError):
            await reply()

    assert store.preparation_for_session(chat) is None
    assert store.session_draft(chat) == "my own words"


async def test_a_resumed_send_whose_provider_check_fails(
    tmp_path, databases, broken  # noqa: F811
):
    """Retry must not send a request that leaves the question out."""
    console = _chat(tmp_path, databases)
    held = await _held(console, broken)
    real, calls = console.controller._refresh_native_continuation_identity, []

    async def fails_inside_the_send(*args, **kwargs):
        calls.append(args)
        if len(calls) > 1:  # the first call is the card's own check
            raise RuntimeError("provider is gone")
        return await real(*args, **kwargs)

    broken.setattr(
        console.controller, "_refresh_native_continuation_identity", fails_inside_the_send
    )
    result = await console.controller.retry_library_preparation(held.preparation_id)
    assert len(calls) == 2 and not result.accepted

    await _assert_settled(console, broken, "stuck question")


@pytest.mark.parametrize("site", ["stop", "hook fails", "cancelled"])
async def test_a_resumed_send_that_is_refused_again(
    tmp_path, databases, broken, site  # noqa: F811
):
    """Retry moves the held send to COMMITTING, and a refusal ends it there."""
    console = _chat(tmp_path, databases)
    held = await _held(console, broken)
    reached = asyncio.Event()

    async def stopped():
        return "Emergency stop is active."

    async def fails(*_args):
        raise RuntimeError("hook crashed")

    async def parked(*_args):
        reached.set()
        await asyncio.Event().wait()

    if site == "stop":
        broken.setattr(
            console_automatic_submission, "emergency_stop_turn_refusal", stopped
        )
    else:
        broken.setattr(
            console.controller,
            "_submission_hook_input",
            fails if site == "hook fails" else parked,
        )
    retry = asyncio.create_task(
        console.controller.retry_library_preparation(held.preparation_id)
    )
    if site == "cancelled":
        await asyncio.wait_for(reached.wait(), 10)
        retry.cancel()
    result = (await asyncio.gather(retry, return_exceptions=True))[0]
    assert isinstance(result, BaseException) or not result.accepted

    await _assert_settled(console, broken, "stuck question")


@pytest.mark.parametrize("ephemeral", [False, True], ids=["saved", "temporary"])
@pytest.mark.parametrize(
    "site",
    ["stop", "hook fails", "hook blocks", "hook cancelled", "check raises", "cancel"],
)
async def test_a_first_send_whose_question_cannot_be_removed(
    tmp_path, databases, broken, site, ephemeral  # noqa: F811
):
    """TASK-68931: it has no card to go back to, so it must let the chat go."""
    console = _chat(tmp_path, databases, ephemeral)
    controller = console.controller
    reached = asyncio.Event()

    async def stopped():
        return "Emergency stop is active."

    async def fails(*_args, **_kwargs):
        raise RuntimeError("hook crashed")

    async def blocks(*_args, **_kwargs):
        return SimpleNamespace(blocked=True, reason="no", context="")

    async def parked(*_args, **_kwargs):
        reached.set()
        await asyncio.Event().wait()

    async def user_cancels():
        held = console.store.preparation_for_session(console.session_id)
        controller.cancel_library_preparation(held.preparation_id)

    def locked(*_args, **_kwargs):
        raise RuntimeError("database is locked")

    if site == "stop":
        broken.setattr(
            console_automatic_submission, "emergency_stop_turn_refusal", stopped
        )
    elif site == "hook blocks":
        broken.setattr(controller, "_legacy_submission_hook_input", blocks)
    elif site in ("check raises", "cancel"):
        _during_second_check(
            broken, console, fails if site == "check raises" else user_cancels
        )
    else:
        broken.setattr(
            controller,
            "_submission_hook_input",
            fails if site == "hook fails" else parked,
        )
    broken.setattr(console.store, "delete_message", locked)
    send = asyncio.create_task(controller.submit_draft("stuck question"))
    if site == "hook cancelled":
        await asyncio.wait_for(reached.wait(), 10)
        send.cancel()
    [result] = await asyncio.gather(send, return_exceptions=True)

    if isinstance(result, BaseException):  # what ended the send, not its clean-up
        assert site in ("hook cancelled", "check raises"), repr(result)
        assert "database" not in str(result)
    else:
        assert not result.accepted and "database" not in result.visible_copy
    assert console.gateway.seen == []
    [question] = [row for row in _path(console) if row.role is USER]
    assert is_refused_echo(question)
    assert console.store.session_draft(console.session_id) == "stuck question"
    await _assert_settled(console, broken, "stuck question")


async def test_a_tab_closes_while_a_first_send_cannot_remove_its_question(
    tmp_path, databases, broken  # noqa: F811
):
    console = _chat(tmp_path, databases)
    controller, chat = console.controller, console.session_id
    reached = asyncio.Event()

    async def park():
        reached.set()
        await asyncio.Event().wait()

    def locked(*_args, **_kwargs):
        raise RuntimeError("database is locked")

    _during_second_check(broken, console, park)
    broken.setattr(console.store, "delete_message", locked)
    send = asyncio.create_task(controller.submit_draft("stuck question"))
    await asyncio.wait_for(reached.wait(), 10)

    ticket = controller.begin_session_close(
        chat, expected_revision=controller.lifecycle_impact(session_id=chat).revision
    )
    await asyncio.gather(send, return_exceptions=True)
    controller.finalize_session_close(ticket)

    assert chat not in {session.id for session in console.store.sessions()}
    assert console.gateway.seen == []


@pytest.mark.parametrize("why", ["hooks not ready", "raises", "provider blocked"])
async def test_a_resumed_send_refused_before_it_starts_keeps_its_card(
    tmp_path, databases, broken, why  # noqa: F811
):
    console = _chat(tmp_path, databases)
    held = await _held(console, broken)

    async def refused(*_args):
        if why == "raises":
            raise RuntimeError("hook store is gone")
        return "Hooks need review.", None

    with broken.context() as patch:
        if why == "provider blocked":
            patch.setattr(console.gateway, "mode", "blocked")
        else:
            patch.setattr(console.controller, "_submission_hook_admission", refused)
        result = await console.controller.retry_library_preparation(held.preparation_id)
    assert not result.accepted

    current = console.store.preparation_for_session(console.session_id)
    assert current.state is ConsoleTurnPreparationState.PAUSED
    retried = await console.controller.retry_library_preparation(held.preparation_id)
    assert retried.accepted, retried.visible_copy


@pytest.mark.parametrize("draft", DRAFTS[1:])
async def test_a_question_whose_own_save_fails(
    tmp_path, databases, broken, draft  # noqa: F811
):
    """Without a preparation, the question is saved by itself on acceptance."""
    console = _chat(tmp_path, databases)

    def refuse(*_args, **_kwargs):
        raise RuntimeError("database is locked")

    broken.setattr(console.store, "_persist_new_message_or_defer", refuse)
    with pytest.raises(RuntimeError):
        await console.controller.submit_draft(draft)

    await _assert_settled(console, broken, draft)


async def test_a_turn_that_fails_right_after_its_commit_is_left_alone(
    tmp_path, databases, broken  # noqa: F811
):
    """It is in the database: no card may offer to take it back."""
    console = _chat(tmp_path, databases)
    held = await _held(console, broken)

    def fails(*_args, **_kwargs):
        raise RuntimeError("hooks could not be armed")

    broken.setattr(console.controller, "_arm_run_hooks_stop", fails)
    result = await console.controller.retry_library_preparation(held.preparation_id)
    assert not result.accepted
    # Not by conversation: the chat learns its id in the part that did not run.
    saved = console.db.get_connection().execute(
        "SELECT content FROM messages WHERE sender = 'user' AND deleted = 0"
    )
    assert [row[0] for row in saved] == ["stuck question"], "not committed"

    [question] = [row for row in _path(console) if row.role is USER]
    assert question.status == "complete"
    current = console.store.preparation_for_session(console.session_id)
    assert current is None or current.state is not ConsoleTurnPreparationState.PAUSED


async def test_a_failed_clean_up_does_not_hide_the_cancel(
    tmp_path, databases, broken  # noqa: F811
):
    console = _chat(tmp_path, databases)
    reached = asyncio.Event()

    async def park():
        reached.set()
        await asyncio.Event().wait()

    def fails(*_args, **_kwargs):
        raise RuntimeError("A voice promotion owns this session.")

    _during_second_check(broken, console, park)
    broken.setattr(console.store, "cancel_preparation", fails)
    send = asyncio.create_task(console.controller.submit_draft("stuck question"))
    await asyncio.wait_for(reached.wait(), 10)
    send.cancel()
    with pytest.raises(asyncio.CancelledError):
        await send


async def test_a_second_press_on_the_card_leaves_the_first_send_alone(
    tmp_path, databases, broken  # noqa: F811
):
    console = _chat(tmp_path, databases)
    held = await _held(console, broken)
    first = asyncio.create_task(
        console.controller.retry_library_preparation(held.preparation_id)
    )
    second = asyncio.create_task(
        console.controller.retry_library_preparation(held.preparation_id)
    )
    results = await asyncio.wait_for(asyncio.gather(first, second), 30)

    assert sorted(result.accepted for result in results) == [False, True], results
    turns = [row.content for row in _path(console) if row.role is not SYSTEM]
    assert turns == ["stuck question", REPLY]
    assert len(console.gateway.seen) == 1


def test_a_question_accepted_as_the_chat_becomes_a_saved_one_is_saved(
    tmp_path, databases, broken  # noqa: F811
):
    """The save runs on another thread and can finish inside the acceptance."""
    console = _chat(tmp_path, databases, ephemeral=True)
    store = console.store
    store.append_message(console.session_id, role=USER, content="hello")
    question = store.append_message(
        console.session_id, role=USER, content="new question", awaits_acceptance=True
    )
    persist = store._persist_new_message_or_defer

    def saved_right_after(**kwargs):
        persist(**kwargs)  # still a temporary chat: nothing is written
        broken.undo()
        assert store.promote_ephemeral_session(console.session_id)

    broken.setattr(store, "_persist_new_message_or_defer", saved_right_after)
    store.persist_message_if_needed(question.id)

    assert store.get_message(question.id).persisted_message_id is not None


async def test_a_message_queued_during_a_hook_follow_up_still_runs(
    tmp_path, monkeypatch, owned_console_databases  # noqa: F811
):
    """The queued message makes the follow-up stale, and is sent in its place."""
    db, app, runs_db, store, session, gateway, _bridge, controller = _controller_rig(
        tmp_path
    )
    owned_console_databases(db, controller)
    runtime = ConsoleRuntime(app=app)
    app.console_runtime = runtime
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    handler = command(name="Stop", effects=["continuation"])
    engine = runtime.ensure_hooks_v2(session.id, (handler,), lambda *_: True)
    fire, proposed = engine.fire_async, []

    async def propose_once(event, *args, **kwargs):
        if event.event != "Stop" or proposed:
            return await fire(event, *args, **kwargs)
        proposed.append(event.event_id)
        proposal = {
            "version": 2,
            "decision": "pass",
            "continuation": {"message": "machine follow-up"},
        }
        return HookEventOutcome(
            accepted=((handler.id, parse_result(proposal, handler)),)
        )

    monkeypatch.setattr(engine, "fire_async", propose_once)
    coordinator = controller.prompt_queue_coordinator
    is_current, answers, queued = coordinator.continuation_current, [], []

    def custody(draft):
        return ConsoleTurnCustodyRequest(
            turn_id=str(uuid4()),
            session_id=session.id,
            draft=draft,
            configuration=controller.resolve_turn_configuration_snapshot(session.id),
        )

    def queued_meanwhile(session_id, entry_id):
        if entry_id in coordinator._machine_entries and not queued:
            queued.append(
                coordinator.registry.admit(
                    session_id,
                    text="typed meanwhile",
                    expected_revision=coordinator.registry.snapshot(
                        session_id
                    ).revision,
                    custody_request=custody("typed meanwhile"),
                )
            )
            assert queued[0].applied, queued
        answers.append(is_current(session_id, entry_id))
        return answers[-1]

    monkeypatch.setattr(coordinator, "continuation_current", queued_meanwhile)
    try:
        await asyncio.wait_for(
            runtime.wait_for_turn(runtime.accept_turn(custody("parent turn"))), 60
        )
        assert proposed and False in answers
        texts = [
            row.content for row in store.messages_for_session(session.id)
            if row.role is USER
        ]
        assert texts == ["parent turn", "typed meanwhile"]
        assert "machine follow-up" not in str(gateway.payloads)
        assert len(gateway.payloads) == 2
        assert store.preparation_for_session(session.id) is None
        assert coordinator.registry.snapshot(session.id).total_count == 0
    finally:
        await runtime.close_hooks_v2()
        await runtime.dispose()
        runs_db.close()
