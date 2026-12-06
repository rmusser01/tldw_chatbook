"""Legacy prompt outcomes retain the actual SQLite postcommit consumer."""

import asyncio
import sys
from types import SimpleNamespace

import pytest
import toml

from Tests.Agents.test_hook_permissions import _approve
from Tests.Agents.test_hook_permissions import hook_file as _hook_file
from Tests.Agents.test_native_legacy_hooks import opaque_busy
from Tests.Chat.test_console_first_send_atomicity import _controller
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_workflow_runs import native_workflow_qualified
from Tests.Chat.console_controller_factory import bind_runtime_app

hook_file = _hook_file

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.skipif(
        not native_workflow_qualified(), reason="native POSIX group custody required"
    ),
]


def published_runtime():
    """The app's published Console runtime, the only one given native hook custody.

    39231aac3e bound saved legacy hook custody to the app's published runtime;
    a bare ``ConsoleRuntime(None)`` never attaches it, so these tests saw no
    native event at all (TASK-33620.1.18.1.1).
    """
    app = SimpleNamespace(app_config={})
    runtime = ConsoleRuntime(app)
    app.console_runtime = runtime
    return runtime


@pytest.fixture
def saved_prompt_hook(hook_file):
    raw = toml.loads(hook_file.read_text())
    raw["hooks"] = {
        "hook": [
            {
                "id": "prompt",
                "event": "UserPromptSubmit",
                "command": [sys.executable, "-c", "print('owned prompt context')"],
            }
        ]
    }
    hook_file.write_text(toml.dumps(raw))


@pytest.fixture
def silent_prompt_hook(hook_file, tmp_path):
    """A UserPromptSubmit hook that prints nothing; it touches the returned file."""
    ran = tmp_path / "silent-hook-ran"
    raw = toml.loads(hook_file.read_text())
    raw["hooks"] = {
        "hook": [
            {
                "id": "prompt",
                "event": "UserPromptSubmit",
                "command": [
                    sys.executable,
                    "-c",
                    "import pathlib, sys; pathlib.Path(sys.argv[1]).touch()",
                    str(ran),
                ],
            }
        ]
    }
    hook_file.write_text(toml.dumps(raw))
    return ran


#: Seconds any one await below may take on a loaded machine before it fails.
BOUND_SECONDS = 30
BUSY_COPY = "Workspace activity is busy; retry after it finishes."
RESTART_COPY = (
    "Workspace activity is held by a cleanup that could not be proven; "
    "restart Chatbook to clear it."
)


def _failed_save(_acceptance):
    raise OSError("original required save unavailable")


def _held_turns(runtime):
    with runtime._execution_capacity_lock:
        return tuple(runtime._ordinary_turns)


def _free_failed_write_targets(runtime):
    """Release what a held or hung hook event keeps, so the test can unwind.

    Finishes each event's unreleased operations and drops the events from the
    legacy drain, including one whose host return was never published.
    """
    source = runtime._legacy_hooks_source
    with source._condition:
        events = tuple(source._events)
    for event in events:
        for target in event.targets:
            if not target.released:
                target.operation.finish()
                target.released = True
    with source._condition:
        source._events.difference_update(events)
        source._condition.notify_all()


async def _within(runtime, awaitable):
    """Await within ``BOUND_SECONDS``, or fail instead of hanging the suite.

    Runtime disposal absorbs cancellation (ADR-285), so ``asyncio.wait_for``
    cannot bound it: it waits for the cancelled task to end. On a timeout this
    frees the held hook targets, lets the awaited task unwind, and fails.
    """
    task = asyncio.ensure_future(awaitable)
    done, _pending = await asyncio.wait({task}, timeout=BOUND_SECONDS)
    if not done:
        _free_failed_write_targets(runtime)
        await asyncio.wait({task}, timeout=BOUND_SECONDS)
        pytest.fail(
            f"still waiting after {BOUND_SECONDS}s: a held hook event kept "
            "the Send or the runtime's disposal from returning "
            "(TASK-33620.1.18.1.7)"
        )
    return task.result()


def _hooked_runtime(tmp_path, owned_console_databases):
    db, store, controller, _gateway = _controller(tmp_path)
    owned_console_databases(db, controller)
    runtime = published_runtime()
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    controller._ensure_run_hooks = runtime.ensure_run_hooks
    controller._hook_permissions_accessor = runtime.ensure_hook_permissions
    _approve(runtime.ensure_hook_permissions())
    return store, controller, runtime


@pytest.mark.parametrize("finish", ["retry", "discard", "close"])
async def test_original_failed_publication_retains_hook_until_retry_or_shutdown(
    tmp_path, monkeypatch, owned_console_databases, saved_prompt_hook, finish
):
    db, store, controller, _gateway = _controller(tmp_path)
    owned_console_databases(db, controller)
    runtime = published_runtime()
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    controller._ensure_run_hooks = runtime.ensure_run_hooks
    controller._hook_permissions_accessor = runtime.ensure_hook_permissions
    _approve(runtime.ensure_hook_permissions())
    original = store.persist_message_if_needed
    calls = []
    fail = True

    def held_publication(message_id):
        if str(message_id).startswith("hook-"):
            calls.append(message_id)
            assert runtime.execution_capacity.snapshot().tool_workers == 1
            assert opaque_busy(runtime)
            if fail:
                raise RuntimeError("actual optional audit publication failed")
        return original(message_id)

    monkeypatch.setattr(store, "persist_message_if_needed", held_publication)
    try:
        result = await _within(
            runtime, controller.submit_draft("hello", session_id="session-1")
        )
        assert result.accepted and not result.provider_started
        assert len(calls) == 1
        assert opaque_busy(runtime), "failed host publication retired the event"
        assert runtime.execution_capacity.snapshot().tool_workers == 1
        assert len(controller._durable_postcommit_continuations) == 1
        if finish == "retry":
            fail = False
            again = await _within(
                runtime, controller.resume_durable_postcommit(result.preparation_id)
            )
            assert again.accepted and again.provider_started
            assert len(calls) == 2
        elif finish == "discard":
            fail = False
            discarded = await _within(
                runtime, controller.discard_dispatch_recovery("session-1")
            )
            assert discarded.accepted and not discarded.provider_started
            assert not controller._durable_postcommit_continuations
        else:
            await _within(runtime, runtime.dispose(timeout_seconds=0))
            assert not controller._durable_postcommit_continuations
        assert not opaque_busy(runtime)
        assert not runtime.execution_capacity.snapshot().executions
    finally:
        fail = False
        await _within(runtime, runtime.dispose())


async def test_failed_required_native_commit_never_settles_hook_as_empty_obligation(
    tmp_path, monkeypatch, owned_console_databases, saved_prompt_hook
):
    """A failed required save returns the hook's tool slot and nothing else.

    Owner decision 2026-11-29 (TASK-33620.1.18.1.7, Option A): the hook's
    operation finishes, but the turn it borrowed is never settled durable, so
    the turn's OPAQUE claim stays held until restart and disposal leaves it.
    """
    store, controller, runtime = _hooked_runtime(tmp_path, owned_console_databases)
    store.create_session(session_id="session-2", title="Chat 2")
    monkeypatch.setattr(store, "commit_durable_turn", _failed_save)
    try:
        result = await _within(
            runtime, controller.submit_draft("hello", session_id="session-1")
        )
        assert not result.accepted
        assert opaque_busy(runtime)
        assert runtime._legacy_hooks_source.cleanup_pending
        snapshot = runtime.execution_capacity.snapshot()
        assert snapshot.tool_workers == 0, "the failed write kept its tool slot"
        assert not snapshot.executions
        (turn,) = _held_turns(runtime)
        assert not turn.settled and not turn.members[turn.owner].durable
        with pytest.raises(KeyError):  # a non-member mark fails closed
            turn.required_write_failed(object())
        again = await _within(
            runtime, controller.submit_draft("again", session_id="session-2")
        )
        # TASK-42605 AC#2: only a restart clears it, and the copy says so.
        assert not again.accepted and again.visible_copy == RESTART_COPY
        await _within(runtime, runtime.dispose(timeout_seconds=0))
        assert opaque_busy(runtime), (
            "failed required save became successful settlement on close"
        )
        assert not turn.settled and not turn.retired.done()
    finally:
        await _within(runtime, runtime.dispose())


async def test_failed_write_event_outside_a_turn_disposes_with_its_claim_retained(
    tmp_path, owned_console_databases, saved_prompt_hook
):
    """An event with its own claim frees its tool slot and keeps the claim.

    Outside an ordinary turn the event's own owner and OPAQUE claim stay held
    until restart (TASK-42605 (d)); only its tool slot returns, so disposal no
    longer waits for it (TASK-33620.1.18.1.7).
    """
    from tldw_chatbook.Agents.execution_capacity import current_ordinary_tree
    from tldw_chatbook.Agents.run_hooks import prompt_handed_off, prompt_handoff

    store, controller, runtime = _hooked_runtime(tmp_path, owned_console_databases)
    store.create_session(session_id="session-2", title="Chat 2")
    engine = runtime.ensure_run_hooks()
    try:
        assert current_ordinary_tree(controller) is None
        with prompt_handoff(controller):
            outcome = await _within(
                runtime,
                engine.fire_async(
                    "UserPromptSubmit",
                    session_id="session-1",
                    data={"prompt": "hello"},
                ),
            )
            assert "owned prompt context" in outcome.context
            prompt_handed_off(required_write_ok=False)
        assert opaque_busy(runtime)
        assert runtime._legacy_hooks_source.cleanup_pending
        snapshot = runtime.execution_capacity.snapshot()
        assert snapshot.tool_workers == 0, "the failed write kept its tool slot"
        assert len(snapshot.executions) == 1
        # TASK-42605 AC#4: a later Send is told a restart clears the claim.
        again = await _within(
            runtime, controller.submit_draft("again", session_id="session-2")
        )
        assert not again.accepted and again.visible_copy == RESTART_COPY
        await _within(runtime, runtime.dispose(timeout_seconds=0))
        assert opaque_busy(runtime), "the failed write's own claim was released"
        assert len(runtime.execution_capacity.snapshot().executions) == 1
    finally:
        await _within(runtime, runtime.dispose())


async def test_failed_write_reaching_a_returned_turn_still_never_settles_it(
    tmp_path, monkeypatch, owned_console_databases, saved_prompt_hook
):
    """The turn's member is marked before the hook's operation finishes.

    In the app a failed required save reaches the event before the turn
    returns its host. Here that outcome is held until after the return, so the
    hook's operation is the last thing keeping the turn's owner live: finishing
    it before the mark would drain the owner and settle the claim as durable.
    """
    from tldw_chatbook.Agents import run_hooks

    store, controller, runtime = _hooked_runtime(tmp_path, owned_console_databases)
    deliver = run_hooks.prompt_handed_off
    held = []

    def hold_failed(*, required_write_ok=True):
        if required_write_ok:
            return deliver()
        handoff = run_hooks._prompt_handoff.get()
        handoff.deferred = True  # the submission's own exit leaves it open
        held.append(handoff)

    monkeypatch.setattr(run_hooks, "prompt_handed_off", hold_failed)
    monkeypatch.setattr(store, "commit_durable_turn", _failed_save)
    try:
        result = await _within(
            runtime, controller.submit_draft("hello", session_id="session-1")
        )
        assert not result.accepted and len(held) == 1
        (turn,) = _held_turns(runtime)
        primary = turn.members[turn.owner]
        assert turn.sealed and primary.host_returned and primary.durable
        assert runtime.execution_capacity.snapshot().tool_workers == 1
        held[0].complete(required_write_ok=False)
        snapshot = runtime.execution_capacity.snapshot()
        assert snapshot.tool_workers == 0 and not snapshot.executions
        assert opaque_busy(runtime), "the returned turn settled its claim"
        assert not turn.settled and not primary.durable
        await _within(runtime, runtime.dispose(timeout_seconds=0))
        assert opaque_busy(runtime) and not turn.settled
    finally:
        for handoff in held:
            if not handoff.closed:
                handoff.complete(required_write_ok=False)
        await _within(runtime, runtime.dispose())


async def test_silent_hook_then_failed_commit_releases_the_workspace(
    tmp_path, monkeypatch, owned_console_databases, silent_prompt_hook
):
    """A failed commit after a silent hook is the turn's failure, not the hook's.

    A hook that prints nothing hands its prompt off at once with no payload to
    write (ADR-285 8D2B1), so its event returns its host before the commit.
    The failed commit then re-delivers to that event, which must not mark the
    turn: the workspace is released and a later Send goes through (review of
    TASK-33620.1.18.1.7; dev behaves the same).
    """
    store, controller, runtime = _hooked_runtime(tmp_path, owned_console_databases)
    store.create_session(session_id="session-2", title="Chat 2")
    save = store.commit_durable_turn
    monkeypatch.setattr(store, "commit_durable_turn", _failed_save)
    try:
        result = await _within(
            runtime, controller.submit_draft("hello", session_id="session-1")
        )
        assert not result.accepted and silent_prompt_hook.exists()
        assert not _held_turns(runtime), "the failed commit held the silent hook's turn"
        assert not opaque_busy(runtime)
        assert not runtime._legacy_hooks_source.cleanup_pending
        monkeypatch.setattr(store, "commit_durable_turn", save)
        again = await _within(
            runtime, controller.submit_draft("again", session_id="session-2")
        )
        assert again.accepted, again.visible_copy
        await _within(runtime, runtime.dispose(timeout_seconds=0))
    finally:
        await _within(runtime, runtime.dispose())


async def test_silent_hook_then_failed_write_outside_a_turn_releases_its_claim(
    tmp_path, owned_console_databases, silent_prompt_hook
):
    """Outside a turn, the same late failure leaves the retired event released."""
    from tldw_chatbook.Agents.run_hooks import prompt_handed_off, prompt_handoff

    _store, controller, runtime = _hooked_runtime(tmp_path, owned_console_databases)
    engine = runtime.ensure_run_hooks()
    try:
        with prompt_handoff(controller):
            outcome = await _within(
                runtime,
                engine.fire_async(
                    "UserPromptSubmit",
                    session_id="session-1",
                    data={"prompt": "hello"},
                ),
            )
            assert not outcome.context and silent_prompt_hook.exists()
            prompt_handed_off()  # as the Send does for a hook with no context
            prompt_handed_off(required_write_ok=False)  # the later failed commit
        assert not opaque_busy(runtime)
        assert not runtime._legacy_hooks_source.cleanup_pending
        assert not runtime.execution_capacity.snapshot().executions
        again = await _within(
            runtime, controller.submit_draft("again", session_id="session-1")
        )
        assert again.accepted, again.visible_copy
    finally:
        await _within(runtime, runtime.dispose())


async def test_a_mark_that_cannot_be_recorded_holds_everything(
    tmp_path, monkeypatch, owned_console_databases, saved_prompt_hook
):
    """A mark that raises still fails closed, without the disposal hang.

    The event marks the turn's owner cleanup-unproven instead and still
    publishes its host return, so the owner drains unproven: the claim stays
    held, the turn never settles, disposal leaves it (TASK-40716), and the Send
    gets the usual failed-commit result.
    """
    from tldw_chatbook.Agents.ordinary_tree import OrdinaryTurn

    def refuse(self, owner):
        raise RuntimeError("mark unavailable")

    store, controller, runtime = _hooked_runtime(tmp_path, owned_console_databases)
    monkeypatch.setattr(OrdinaryTurn, "required_write_failed", refuse)
    monkeypatch.setattr(store, "commit_durable_turn", _failed_save)
    try:
        result = await _within(
            runtime, controller.submit_draft("hello", session_id="session-1")
        )
        assert not result.accepted
        assert result.visible_copy == "Couldn't save the prepared turn. Retry or cancel."
        assert opaque_busy(runtime), "a failed mark released the workspace"
        (turn,) = _held_turns(runtime)
        assert not turn.settled and not turn.retired.done()
        assert turn.owner.cleanup_unproven
        assert runtime.execution_capacity.snapshot().tool_workers == 0
        store.create_session(session_id="session-2", title="Chat 2")
        again = await _within(
            runtime, controller.submit_draft("again", session_id="session-2")
        )
        assert not again.accepted and again.visible_copy == (
            "Workspace activity is held by a cleanup that could not be proven; "
            "restart Chatbook to clear it."
        )
        await _within(runtime, runtime.dispose(timeout_seconds=0))
        assert opaque_busy(runtime) and not turn.settled
    finally:
        await _within(runtime, runtime.dispose())


async def test_unpublished_continuation_does_not_orphan_original_hook_handoff(
    tmp_path, monkeypatch, owned_console_databases, saved_prompt_hook
):
    from tldw_chatbook.Chat import console_chat_controller as module

    db, store, controller, _gateway = _controller(tmp_path)
    owned_console_databases(db, controller)
    runtime = published_runtime()
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    controller._ensure_run_hooks = runtime.ensure_run_hooks
    controller._hook_permissions_accessor = runtime.ensure_hook_permissions
    _approve(runtime.ensure_hook_permissions())
    original = module._DurablePostcommitContinuation
    unpublished = []

    def interrupted_construction(**kwargs):
        continuation = original(**kwargs)
        unpublished.append(continuation)
        raise RuntimeError("continuation construction interrupted")

    monkeypatch.setattr(
        module, "_DurablePostcommitContinuation", interrupted_construction
    )
    try:
        with pytest.raises(RuntimeError, match="continuation construction interrupted"):
            await _within(
                runtime, controller.submit_draft("hello", session_id="session-1")
            )
        assert unpublished and not controller._durable_postcommit_continuations
        assert not opaque_busy(runtime), (
            "unpublished continuation orphaned original host"
        )
        assert not runtime.execution_capacity.snapshot().executions
    finally:
        # A failing regression must still release its original test-owned event.
        for continuation in unpublished:
            if continuation.hook_handoff is not None:
                continuation.hook_handoff.complete()
        await _within(runtime, runtime.dispose())
