"""A raised agent limit starts the queue entry that waits for it."""

# ruff: noqa: F811 - fixtures are imported by name
import pytest

from Tests.Chat.test_console_queued_agent_entry import rig  # noqa: F401
from Tests.Chat.test_console_queued_dispatch import (  # noqa: F401
    _contents,
    _idle,
    _queue,
    _resume,
    _snapshot,
    agent,
    main,
)
from tldw_chatbook.Agents import run_log
from tldw_chatbook.Agents.agent_models import WorkOrigin
from tldw_chatbook.Agents.execution_capacity import RuntimeCapacity
from tldw_chatbook.Chat.console_chat_models import ConsoleRunState, ConsoleRunStatus
from tldw_chatbook.Chat.console_queued_dispatch import refresh_prompt_queue_capacity

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.asyncio,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]


class _App:
    def __init__(self, controller):
        self.console_runtime = type("Runtime", (), {"chat_controller": controller})()


@pytest.fixture
def limits(monkeypatch):
    values = {
        "max_live_subagents": 1, "max_runtime_subagents": 1,
        "reserved_manual_subagents": 0,
    }
    real = run_log.setting

    def setting(key, default):
        return values.get(key, real(key, default))

    from tldw_chatbook.Agents import agent_service

    monkeypatch.setattr(run_log, "_setting", setting)
    monkeypatch.setattr(agent_service, "_setting", setting)
    return values


@pytest.mark.parametrize("blocker", ["fleet", "runtime_child", "primary"])
async def test_published_capacity_increase_retries_wait_without_worker_release(
    rig, agent, main, limits, monkeypatch, blocker
):
    controller, app = rig.controller, _App(rig.controller)
    if blocker == "primary":
        monkeypatch.setattr(type(controller), "max_parallel_runs", 1)
        other = rig.store.create_session(title="Other", ephemeral=True)
        controller._set_run_state(
            ConsoleRunState(status=ConsoleRunStatus.STREAMING, visible_copy=""),
            session_id=other.id,
        )
        _queue(rig, "@first task", "ask Main")
        key, attempts = "max_parallel_runs", lambda: len(main.prompts)
    else:
        busy = agent.fleet.reserve("busy", None)
        agent.outcomes = [blocker] * 2
        _queue(rig, "@first task")
        key = (
            "max_live_subagents" if blocker == "fleet" else "max_runtime_subagents"
        )
        attempts = lambda: len(agent.calls)  # noqa: E731
    if blocker == "runtime_child":
        capacity = RuntimeCapacity.from_settings()
        rig.bridge.runtime_capacity = capacity
        worker = capacity.begin_execution(
            origin=WorkOrigin.MANUAL, conversation_id="other", child=True
        )
    await _resume(rig)
    await _idle(rig)
    assert _snapshot(rig).entries[0].wait_reason == blocker
    before = attempts()

    refresh_prompt_queue_capacity(app)  # Nothing was raised.
    await _idle(rig)
    assert attempts() == before

    if blocker == "primary":
        monkeypatch.setattr(type(controller), key, 2)
    else:
        limits[key] = 2
    refresh_prompt_queue_capacity(app)
    refresh_prompt_queue_capacity(app)
    await _idle(rig)
    assert attempts() == before + 1
    assert _contents(rig)[-1] == ("ask Main" if blocker == "primary" else "first task")
    if blocker == "fleet":
        assert agent.fleet.live_count() == 1 and agent.fleet.get(busy.handle_id) is not None
    if blocker == "runtime_child":
        assert capacity.snapshot().child_executions == 1
        worker.finish_root()


async def test_refresh_without_a_console_or_a_wait_does_nothing(rig, agent):
    refresh_prompt_queue_capacity(object())
    refresh_prompt_queue_capacity(_App(None))
    refresh_prompt_queue_capacity(_App(rig.controller))
    assert agent.calls == [] and agent.fleet.max_live == 1
