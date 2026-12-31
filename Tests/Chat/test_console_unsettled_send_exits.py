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
from Tests.Chat.console_controller_factory import bind_app, bind_runtime_app
from Tests.Chat.test_console_automatic_library_preparation import (
    _RagService,
    _row,
)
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
from tldw_chatbook.Chat import (
    console_automatic_submission,
    console_library_preparation,
)
from tldw_chatbook.Chat.console_chat_controller import FEEDBACK_ACTIVE_RUN_STATUSES
from tldw_chatbook.Chat.console_library_policy import (
    ConsoleAssistantLibraryAccess,
    ConsoleAutoRetrieve,
    ConsoleLibraryPolicyCandidate,
)
from tldw_chatbook.Chat.console_message_actions import is_refused_echo
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest
from tldw_chatbook.Chat.console_turn_preparation import (
    QUESTION_NOT_SHOWN_COPY,
    ConsolePreparationPauseKind,
    ConsoleTurnPreparationState,
)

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


async def _assert_back_on_its_card(console, broken, held):
    """The chat is idle, and one more Retry sends the question, once."""
    current = console.store.preparation_for_session(console.session_id)
    assert current is not None and current.preparation_id == held.preparation_id
    assert current.state is ConsoleTurnPreparationState.PAUSED
    state = console.controller.run_state_for(console.session_id)
    assert state.status not in FEEDBACK_ACTIVE_RUN_STATUSES, state.visible_copy
    broken.undo()
    sent = await console.controller.retry_library_preparation(held.preparation_id)
    assert sent.accepted, sent.visible_copy
    assert str(console.gateway.seen[-1]).count(held.executed_draft) == 1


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
    """Its question is gone, so the send ends as "not in the chat shown"."""
    console = _chat(tmp_path, databases)

    async def cancel():
        held = console.store.preparation_for_session(console.session_id)
        console.controller.cancel_library_preparation(held.preparation_id)

    _during_second_check(broken, console, cancel)
    result = await console.controller.submit_draft("stuck question")
    assert result.visible_copy == QUESTION_NOT_SHOWN_COPY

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

    async def stopped():
        return "Emergency stop is active."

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
        broken.setattr(
            console_automatic_submission, "emergency_stop_turn_refusal", stopped
        )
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
    current = console.store.preparation_for_session(console.session_id)
    assert current.pause_kind is ConsolePreparationPauseKind.DESTINATION_CHANGED

    await _assert_back_on_its_card(console, broken, held)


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


def _library_search(console):
    """Every send searches the Library first, and finds one row."""
    console.store.stage_session_library_policy(
        console.session_id,
        ConsoleLibraryPolicyCandidate(
            auto_retrieve=ConsoleAutoRetrieve.AUTOMATIC,
            assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
        ),
    )
    service = _RagService(result={"runtime_backend": "local", "results": [_row()]})
    bind_app(console.controller, SimpleNamespace(library_rag_search_service=service))
    return service


async def _held_for_library(console):
    """A send whose Library search failed; a Retry of it starts a new attempt."""
    service = _library_search(console)
    service.error = RuntimeError("search failed")
    result = await console.controller.submit_draft("stuck question")
    assert result.visible_copy == "Library search failed"
    service.error = None
    held = console.store.preparation_for_session(console.session_id)
    assert held.state is ConsoleTurnPreparationState.PAUSED
    return held


@pytest.mark.parametrize("press", ["first send", "retry"])
async def test_library_results_that_cannot_be_used_leave_the_send_on_its_card(
    tmp_path, databases, broken, press  # noqa: F811
):
    console = _chat(tmp_path, databases)
    if press == "retry":
        held = await _held_for_library(console)
        send = console.controller.retry_library_preparation(held.preparation_id)
    else:
        _library_search(console)
        send = console.controller.submit_draft("stuck question")

    def unusable(*_args, **_kwargs):
        raise ValueError("bad result row")

    with broken.context() as patch:
        patch.setattr(
            console_library_preparation, "build_library_rag_evidence_bundle", unusable
        )
        [result] = await asyncio.gather(send, return_exceptions=True)
    current = console.store.preparation_for_session(console.session_id)
    assert current.state is ConsoleTurnPreparationState.PAUSED, result
    assert result.visible_copy == "Library search failed"

    retried = await console.controller.retry_library_preparation(current.preparation_id)
    assert retried.accepted, retried.visible_copy


async def test_a_send_resumed_under_a_new_attempt_goes_back_to_its_card(
    tmp_path, databases, broken  # noqa: F811
):
    """Settling asks for the send's own attempt, which a Library Retry renews."""
    console = _chat(tmp_path, databases)
    held = await _held_for_library(console)
    attempts = []

    async def fails():
        current = console.store.preparation_for_session(console.session_id)
        attempts.append(current.attempt_id)
        raise RuntimeError("token count failed")

    _during_second_check(broken, console, fails)
    result = await console.controller.retry_library_preparation(held.preparation_id)
    assert not result.accepted
    assert attempts and held.attempt_id not in attempts

    await _assert_back_on_its_card(console, broken, held)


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


@pytest.mark.parametrize("check", ["raises", "blocked"])
async def test_a_second_press_whose_check_fails_leaves_the_first_send_alone(
    tmp_path, databases, broken, check  # noqa: F811
):
    """The first press may be saving its turn by the time the check is back."""
    console = _chat(tmp_path, databases)
    controller = console.controller
    held = await _held(console, broken)
    real, calls = controller._resolve_for_send_bounded, []
    both_pressed, sending, second_is_back = (asyncio.Event() for _ in range(3))

    async def resolve(selection):
        calls.append(selection)
        if len(calls) == 1:
            await both_pressed.wait()
            return await real(selection)
        both_pressed.set()
        await sending.wait()
        if check == "raises":
            raise RuntimeError("provider is gone")
        return SimpleNamespace(ready=False, visible_copy="Provider is blocked.")

    async def first_goes_on(*_args, **_kwargs):
        sending.set()
        await second_is_back.wait()
        return []

    broken.setattr(controller, "_resolve_for_send_bounded", resolve)
    broken.setattr(controller, "_submission_hook_input", first_goes_on)
    first = asyncio.create_task(controller.retry_library_preparation(held.preparation_id))
    second = asyncio.create_task(controller.retry_library_preparation(held.preparation_id))
    refused = await asyncio.wait_for(second, 30)
    assert not refused.accepted and len(calls) == 2
    current = console.store.preparation_for_session(console.session_id)
    assert current.state is ConsoleTurnPreparationState.COMMITTING

    second_is_back.set()
    result = await asyncio.wait_for(first, 30)
    assert result.accepted, result.visible_copy
    assert console.store.preparation_for_session(console.session_id) is None


async def test_a_second_press_leaves_a_send_that_is_saved_by_now_alone(
    tmp_path, databases, broken  # noqa: F811
):
    """The first press saved its turn, then stopped at a card of its own."""
    console = _chat(tmp_path, databases)
    controller = console.controller
    held = await _held(console, broken)
    real = controller._resolve_for_send_bounded

    async def saved_meanwhile(selection):
        controller._durable_postcommit_continuations[held.preparation_id] = object()
        return await real(selection)

    sent_again = []

    async def submit(*args, **_kwargs):
        sent_again.append(args)
        raise RuntimeError("a saved send was sent again")

    with broken.context() as patch:
        patch.setattr(controller, "_resolve_for_send_bounded", saved_meanwhile)
        patch.setattr(controller, "submit_draft", submit)
        result = await controller.retry_library_preparation(held.preparation_id)
    del controller._durable_postcommit_continuations[held.preparation_id]
    assert not result.accepted and not sent_again
    assert console.store.preparation_for_session(console.session_id) == held


async def test_a_question_deleted_while_its_send_is_checked_frees_the_chat(
    tmp_path, databases, broken  # noqa: F811
):
    console = _chat(tmp_path, databases, ephemeral=True)

    async def deleted(*_args):
        [question] = [row for row in _path(console) if row.role is USER]
        console.store.delete_message(question.id)

    broken.setattr(console.controller, "_record_prompt_history", deleted)
    [result] = await asyncio.gather(
        console.controller.submit_draft("stuck question"), return_exceptions=True
    )
    assert isinstance(result, BaseException) or not result.accepted

    assert console.store.preparation_for_session(console.session_id) is None
    broken.undo()
    following = await console.controller.submit_draft("next")
    assert following.accepted, following.visible_copy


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
