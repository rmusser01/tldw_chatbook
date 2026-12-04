"""Lifecycle hooks must preserve Console send custody and turn ownership."""

import asyncio
import json
import threading
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_chat_controller import (
    ConsoleChatController,
    ConsoleChatStore,
    FakePersistence,
    RecordingStreamingGateway,
    _patch_capability,
    _pending_image,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleRunState, ConsoleRunStatus
from Tests.Chat.console_controller_factory import bind_app

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.parametrize("large", [False, True])
def test_approval_summary_bounds_allocation_and_preserves_small_json(large):
    hooks = Hooks()
    store = ConsoleChatStore()
    session = store.ensure_session()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=object(),
        ensure_run_hooks=lambda: hooks,
    )
    arguments = (
        {"content": "\\" * (16 * 1024 * 1024)} if large else {"path": "notes.txt"}
    )
    payload = {
        "session_id": session.id,
        "calls": [{"llm_name": "fs_write", "arguments": arguments}],
    }
    tracemalloc.start()
    try:
        controller._notify_run_hook_approval("approval", payload, {})
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2 * 1024 * 1024
    summary = hooks.notifications[0][1]["data"]["calls"][0]["args_summary"]
    assert summary == (
        "Arguments omitted (too large or unsupported)."
        if large
        else '{"path": "notes.txt"}'
    )


class Hooks:
    def __init__(self, *, blocked=False, context=""):
        self.blocked = blocked
        self.context = context
        self.notifications = []

    async def fire_async(self, *args, **kwargs):
        return SimpleNamespace(
            blocked=self.blocked, reason="policy", context=self.context
        )

    def notify(self, event, **kwargs):
        self.notifications.append((event, kwargs))


@pytest.mark.asyncio
async def test_hook_refusal_releases_preparation_for_retry():
    hooks = Hooks(blocked=True)
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=RecordingStreamingGateway(),
        ensure_run_hooks=lambda: hooks,
    )
    first = await controller.submit_draft("hello")
    assert not first.accepted
    assert not controller._prepared_send_continuations
    hooks.blocked = False
    second = await controller.submit_draft("hello")
    assert second.accepted


@pytest.mark.asyncio
async def test_cancelled_prompt_hook_releases_echo_and_preparation():
    entered = asyncio.Event()
    hooks = Hooks()

    async def wait(*args, **kwargs):
        entered.set()
        await asyncio.Future()

    hooks.fire_async = wait
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=RecordingStreamingGateway(),
        ensure_run_hooks=lambda: hooks,
    )
    task = asyncio.create_task(controller.submit_draft("hello"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not controller._prepared_send_continuations
    assert all(
        row.status == "failed"
        for row in store.messages_for_session(store.active_session_id)
    )
    hooks.fire_async = Hooks().fire_async
    assert (await controller.submit_draft("retry")).accepted


@pytest.mark.asyncio
async def test_durable_hook_context_reaches_provider_and_audit():
    hooks = Hooks(context="hook context")
    store = ConsoleChatStore(persistence=FakePersistence())
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        ensure_run_hooks=lambda: hooks,
    )
    result = await controller.submit_draft("hello")
    assert result.accepted
    assert any(row.get("content") == "hook context" for row in gateway.messages_seen)
    audit = [
        row
        for row in store.messages_for_session(store.active_session_id)
        if row.metadata and row.metadata.origin == "hook"
    ]
    assert len(audit) == 1
    assert audit[0].persisted_message_id is not None


def test_stop_is_per_accepted_turn_even_while_queue_owns_notifications():
    hooks = Hooks()
    store = ConsoleChatStore()
    session = store.ensure_session()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=object(),
        ensure_run_hooks=lambda: hooks,
    )
    controller.activity_for = lambda _session: SimpleNamespace(
        terminal_notification_eligible=False
    )
    for status in (ConsoleRunStatus.COMPLETED, ConsoleRunStatus.STOPPED):
        controller._arm_run_hooks_stop(session.id)
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.STREAMING, ""), session_id=session.id
        )
        controller._set_run_state(ConsoleRunState(status, ""), session_id=session.id)
        controller._set_run_state(ConsoleRunState(status, ""), session_id=session.id)
    assert [data["data"]["status"] for event, data in hooks.notifications] == [
        "completed",
        "cancelled",
    ]


@pytest.mark.asyncio
async def test_hook_refusal_preserves_pending_attachment(monkeypatch):
    # 3e618d7119 moved the send's vision gate into console_configuration_capture;
    # patching only the controller's binding left the gate refusing the image.
    _patch_capability(monkeypatch, "is_vision_capable", lambda *_: True)
    hooks = Hooks(blocked=True)
    store = ConsoleChatStore()
    session = store.ensure_session()
    pending = _pending_image()
    store.add_pending_attachment(session.id, pending)
    controller = ConsoleChatController(
        store=store,
        provider_gateway=RecordingStreamingGateway(),
        ensure_run_hooks=lambda: hooks,
        model="vision-model",
    )
    refused = await controller.submit_draft("look", session_id=session.id)
    assert not refused.accepted
    assert refused.visible_copy == "Blocked by hook: policy"
    assert [row.attachment_id for row in store.pending_attachments(session.id)] == [
        pending.attachment_id
    ]
    hooks.blocked = False
    assert (await controller.submit_draft("look", session_id=session.id)).accepted
    assert not store.pending_attachments(session.id)


@pytest.mark.asyncio
async def test_queue_runs_skip_prompt_hook_and_each_emit_stop():
    from Tests.Chat.test_console_prompt_queue_coordinator import (
        SequencedGateway,
        _arm_controller,
        _queue,
    )

    hooks = Hooks()
    prompt_fires = []
    original_fire = hooks.fire_async

    async def fire(*args, **kwargs):
        prompt_fires.append(kwargs["data"]["prompt"])
        return await original_fire(*args, **kwargs)

    hooks.fire_async = fire
    gateway = SequencedGateway()
    controller, _store, session_id = _arm_controller(gateway)
    controller._ensure_run_hooks = lambda: hooks
    task = asyncio.create_task(
        controller.run_prompt_chain("manual", session_id=session_id)
    )
    await gateway.started[0].wait()
    await _queue(controller, session_id, "queued one")
    await _queue(controller, session_id, "queued two")
    for index in range(3):
        await gateway.started[index].wait()
        gateway.release[index].set()
    await task
    assert prompt_fires == ["manual"]
    assert [event for event, _data in hooks.notifications] == ["Stop"] * 3


@pytest.mark.asyncio
async def test_queued_turn_cancellation_emits_one_stop():
    from Tests.Chat.test_console_prompt_queue_coordinator import (
        SequencedGateway,
        _arm_controller,
        _queue,
    )

    hooks = Hooks()
    gateway = SequencedGateway()
    controller, _store, session_id = _arm_controller(gateway)
    controller._ensure_run_hooks = lambda: hooks
    task = asyncio.create_task(
        controller.run_prompt_chain("manual", session_id=session_id)
    )
    await gateway.started[0].wait()
    await _queue(controller, session_id, "queued")
    gateway.release[0].set()
    await gateway.started[1].wait()
    assert controller.stop_active_run()
    await task
    assert [envelope["data"]["status"] for _, envelope in hooks.notifications] == [
        "completed",
        "cancelled",
    ]


@pytest.mark.asyncio
async def test_durable_postcommit_retry_keeps_hook_context_and_single_audit():
    hooks = Hooks(context="frozen hook context")
    store = ConsoleChatStore(persistence=FakePersistence())
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        ensure_run_hooks=lambda: hooks,
    )

    def fail_acceptance_projection():
        raise RuntimeError("projection temporarily unavailable")

    controller.on_submission_accepted = fail_acceptance_projection
    first = await controller.submit_draft("hello")
    assert first.accepted and first.preparation_id
    assert gateway.messages_seen is None
    hooks.context = "different next-turn context"
    controller.on_submission_accepted = None
    resumed = await controller.resume_durable_postcommit(first.preparation_id)
    assert resumed.accepted
    assert any(
        row.get("content") == "frozen hook context" for row in gateway.messages_seen
    )
    assert not any(row.get("content") == hooks.context for row in gateway.messages_seen)
    assert (
        len(
            [
                row
                for row in store.messages_for_session(store.active_session_id)
                if row.metadata and row.metadata.origin == "hook"
            ]
        )
        == 1
    )


@pytest.mark.parametrize(
    "kind", ["approval", "skill_install", "skill_script", "worktree_merge"]
)
@pytest.mark.parametrize(
    "visible,background", [(True, False), (False, False), (True, True)]
)
def test_all_permission_rounds_notify_once_with_truthful_view_state(
    kind, visible, background
):
    hooks = Hooks()
    store = ConsoleChatStore()
    session = store.ensure_session()
    if background:
        session = store.create_session(activate=False)
    controller = ConsoleChatController(
        store=store,
        provider_gateway=object(),
        ensure_run_hooks=lambda: hooks,
    )
    bind_app(controller, SimpleNamespace(call_from_thread=lambda fn, *args: fn(*args)))
    controller.set_pending_approval = lambda _payload: None
    controller.set_pending_skill_install = lambda _payload: None
    controller.set_pending_skill_script = lambda _payload: None
    controller.set_pending_worktree_merge = lambda _payload: None
    host = controller._interrupt_host
    host.view_visible = visible
    state = {
        "event": threading.Event(),
        "decided": True,
        "session_id": session.id,
        "run_id": "run-1",
    }
    state["event"].set()
    payload = {
        "session_id": session.id,
        "run_id": "run-1",
        "round_id": "round-1",
        "request_id": "round-1",
        "url": "https://example.invalid/skill",
        "skill": "example",
        "mechanism": "python",
        "args": ["check"],
        "calls": [{"llm_name": "fs_write", "arguments": {"path": "notes"}}],
    }
    # Early admission and the host both register the same state. Re-entry
    # must not manufacture a second lifecycle notification.
    assert host.register_round(kind, "round-1", state)
    for _ in range(2):
        host.run_round(
            kind,
            "round-1",
            payload,
            state,
            session_id=session.id,
            owning_session_id=session.id,
            deadline=None,
            is_parked=background,
        )
    assert len(hooks.notifications) == 1
    event, envelope = hooks.notifications[0]
    assert event == "ApprovalRequested"
    assert envelope["run_id"] == "run-1"
    assert envelope["data"]["session_active"] is (visible and not background)
    assert envelope["data"]["calls"][0]["args_summary"]


@pytest.mark.parametrize(
    "action,tool_name",
    [
        ("apply", "merge_agent_worktree"),
        ("merge", "merge_agent_worktree"),
        ("discard", "discard_agent_worktree"),
    ],
)
@pytest.mark.parametrize(
    "visible,background,requesting_run_id",
    [
        (True, False, "requesting-primary"),
        (True, True, "requesting-primary"),
        (False, False, "requesting-primary"),
        (True, False, ""),
    ],
)
def test_worktree_confirmation_notifies_requesting_run_and_recovery_action(
    action, tool_name, visible, background, requesting_run_id
):
    from tldw_chatbook.Agents.run_context import use_run_id

    hooks = Hooks()
    store = ConsoleChatStore()
    session = store.ensure_session()
    if background:
        session = store.create_session(activate=False)
    controller = ConsoleChatController(
        store=store,
        provider_gateway=object(),
        ensure_run_hooks=lambda: hooks,
    )
    bind_app(controller, SimpleNamespace(call_from_thread=lambda fn, *args: fn(*args)))
    controller.set_pending_worktree_merge = lambda _payload: None
    controller._interrupt_host.view_visible = visible
    armed = threading.Event()
    controller.on_pending_rounds_changed = lambda total, kind, raised: (
        armed.set() if raised else None
    )
    payload = {
        "handle_id": "child-handle",
        "run_id": "recovered-child",
        "action": action,
        "branch": "agent/child",
        "source": "/tmp/child",
        "destination": "/tmp/parent",
    }

    def request_confirmation():
        with use_run_id(requesting_run_id):
            return controller.request_worktree_merge_confirm(
                payload, session_id=session.id
            )

    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(request_confirmation)
        try:
            assert armed.wait(3), "worktree confirmation did not arm"
            assert len(hooks.notifications) == 1
            event, envelope = hooks.notifications[0]
            assert event == "ApprovalRequested"
            assert envelope["session_id"] == session.id
            assert envelope["run_id"] == (requesting_run_id or None)
            assert envelope["data"]["session_active"] is (visible and not background)
            call = envelope["data"]["calls"][0]
            assert call["name"] == tool_name
            assert json.loads(call["args_summary"]) == payload

            controller._remount_parked_worktree_merge(session.id)
            controller._remount_parked_worktree_merge(session.id)
            assert len(hooks.notifications) == 1
            controller.resolve_pending_worktree_merge(
                False, request_id=controller.pending_worktree_merge_ids()[0]
            )
            assert pending.result(timeout=3) == {"allow": False}
        finally:
            controller.begin_shutdown()


@pytest.mark.parametrize("failure_site", ["accessor", "notify"])
def test_stop_observer_failure_does_not_prevent_terminal_publication(failure_site):
    store = ConsoleChatStore()
    session = store.ensure_session()
    failures = []
    hooks = Hooks()

    def accessor():
        if failure_site == "accessor":
            raise RuntimeError("observer unavailable")
        return hooks

    def broken_notify(*args, **kwargs):
        raise RuntimeError("observer unavailable")

    hooks.notify = broken_notify
    controller = ConsoleChatController(
        store=store,
        provider_gateway=RecordingStreamingGateway(),
        ensure_run_hooks=accessor,
    )
    controller.notify_run_failure = failures.append
    controller._arm_run_hooks_stop(session.id)
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STREAMING), session_id=session.id
    )
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.FAILED, "provider failed"),
        session_id=session.id,
    )
    assert failures == ["provider failed"]
    assert session.id not in controller._run_hooks_stop_pending


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", ["close", "retry"])
async def test_durable_acceptance_emits_stop_after_failed_audit(monkeypatch, recovery):
    from Tests.Chat.console_close_helpers import close_controller_session

    hooks = Hooks(context="retained hook context")
    store = ConsoleChatStore(persistence=FakePersistence())
    gateway = RecordingStreamingGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        ensure_run_hooks=lambda: hooks,
    )
    original = store.persist_message_if_needed

    def unavailable_audit(message_id):
        if message_id.startswith("hook-"):
            raise OSError("audit publication temporarily unavailable")
        return original(message_id)

    monkeypatch.setattr(store, "persist_message_if_needed", unavailable_audit)
    result = await controller.submit_draft("hello")
    session_id = result.session_id
    assert result.accepted and result.preparation_id
    assert gateway.messages_seen is None
    assert not hooks.notifications
    if recovery == "close":
        close_controller_session(controller, session_id)
        terminal_status = ConsoleRunStatus.STOPPED
        expected_status = "cancelled"
    else:
        monkeypatch.setattr(store, "persist_message_if_needed", original)
        resumed = await controller.resume_durable_postcommit(result.preparation_id)
        assert resumed.accepted
        terminal_status = ConsoleRunStatus.COMPLETED
        expected_status = "completed"
    controller._set_run_state(ConsoleRunState(terminal_status), session_id=session_id)
    assert [
        (event, envelope["data"]["status"]) for event, envelope in hooks.notifications
    ] == [("Stop", expected_status)]


@pytest.mark.parametrize("kind", ["skill_install", "skill_script"])
def test_production_skill_approvals_keep_run_and_target_identity(kind):
    from tldw_chatbook.Agents.run_context import use_run_id

    hooks = Hooks()
    store = ConsoleChatStore()
    session = store.ensure_session()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=object(),
        ensure_run_hooks=lambda: hooks,
    )
    bind_app(controller, SimpleNamespace(call_from_thread=lambda fn, *args: fn(*args)))
    controller._interrupt_host.view_visible = True

    def accept_install(payload):
        if payload:
            controller.resolve_pending_skill_install(
                True, request_id=payload["request_id"]
            )

    def accept_script(payload):
        if payload:
            controller.resolve_pending_skill_script(True, False, payload["request_id"])

    controller.set_pending_skill_install = accept_install
    controller.set_pending_skill_script = accept_script
    with use_run_id("owning-run"):
        if kind == "skill_install":
            assert controller.request_skill_install_confirm(
                "https://example.invalid/skill",
                session_id=session.id,
            )
        else:
            assert controller.request_skill_script_confirm(
                {
                    "skill_name": "real-skill",
                    "script_path": "scripts/check.py",
                    "mechanism": "python",
                    "args": ["verify"],
                },
                session_id=session.id,
            )["allow"]
    assert len(hooks.notifications) == 1
    event, envelope = hooks.notifications[0]
    assert event == "ApprovalRequested"
    assert envelope["run_id"] == "owning-run"
    assert envelope["session_id"] == session.id
    summary = json.loads(envelope["data"]["calls"][0]["args_summary"])
    if kind == "skill_install":
        assert summary["url"] == "https://example.invalid/skill"
    else:
        assert summary["skill_name"] == "real-skill"
        assert summary["script_path"] == "scripts/check.py"
        assert summary["args"] == ["verify"]


@pytest.mark.asyncio
async def test_v2_bridge_uses_pinned_owner_and_holds_model_and_normal_completion(
    tmp_path,
):
    from Tests.Agents.test_hooks_v2_tool_pipeline import hook_command
    from Tests.Chat.test_console_agent_bridge import (
        _bridge,
        _fence,
        _run,
        _tool_messages,
    )
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine
    from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge

    entered = threading.Event()
    release = threading.Event()
    seen_sessions = []

    def authority(_handler, _event, stage):
        if stage == "accept":
            entered.set()
            assert release.wait(30)
        return True

    engine = HookEngine(
        (hook_command("post", event="PostToolUse", required=True),),
        authority,
        HookBudgetOwner(),
    )
    old, db, store, session, aid = _bridge(
        tmp_path, [[_fence("calculator", {"expression": "6*7"})], ["finished"]]
    )

    def get_hooks(session_id):
        seen_sessions.append(session_id)
        return engine

    bridge = ConsoleAgentBridge(
        agent_runs_db=db,
        store=store,
        provider_gateway=old._gateway,
        get_hooks_v2=get_hooks,
    )
    future = asyncio.create_task(asyncio.to_thread(_run, bridge, store, session, aid))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        for _ in range(200):
            if _tool_messages(store, session.id):
                break
            await asyncio.sleep(0.005)
        assert _tool_messages(store, session.id)
        assert not future.done()
        assert store.get_message(aid).content != "finished"
        release.set()
        outcome = await asyncio.wait_for(future, 5)
        assert outcome.status == "done"
        assert store.get_message(aid).content == "finished"
        assert seen_sessions == [session.id]
    finally:
        release.set()
        await future
        await engine.close()
        db.close()


@pytest.mark.asyncio
async def test_durable_prompt_hook_context_row_builds_its_transcript_widgets():
    """TASK-33620.1.18.1.4: the hook context row must be renderable.

    The durable acceptance path recorded a UserPromptSubmit hook's stdout as a
    SYSTEM row with id ``hook:<preparation id>``. The transcript derives its
    row, header and action ids from the message id, and ``:`` is not a valid
    Textual identifier, so the first real context injection crashed the app
    with BadIdentifier (live, 2026-11-25). It went unseen while no run hook
    could launch in the real Console (TASK-33620.1.18.1).
    """
    from tldw_chatbook.Chat.console_roleplay_identity import (
        ConsolePresentationContext,
        resolve_console_message_presentation,
    )
    from tldw_chatbook.Chat.message_metadata import MESSAGE_ORIGIN_HOOK
    from tldw_chatbook.Widgets.Console.console_transcript import (
        ConsoleMarkdownMessage,
        ConsoleMessageHeader,
        ConsoleTranscriptMessage,
    )

    hooks = Hooks(context="injected hook context")
    store = ConsoleChatStore(persistence=FakePersistence())
    controller = ConsoleChatController(
        store=store,
        provider_gateway=RecordingStreamingGateway(),
        ensure_run_hooks=lambda: hooks,
    )
    result = await controller.submit_draft("hello")
    assert result.accepted
    rows = [
        message
        for message in store.messages_for_session(result.session_id)
        if getattr(message.metadata, "origin", None) == MESSAGE_ORIGIN_HOOK
    ]
    assert [row.content for row in rows] == ["injected hook context"]
    row = rows[0]
    presentation = resolve_console_message_presentation(
        row, ConsolePresentationContext()
    )
    ConsoleTranscriptMessage(row)
    ConsoleMarkdownMessage(row)
    ConsoleMessageHeader(row, presentation, "idle", markdown=False)
