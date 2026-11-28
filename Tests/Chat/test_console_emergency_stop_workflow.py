"""TASK-33620.1.1: a workflow starts no new model work during an emergency stop.

Owner ruling, 2026-11-25: "goal and workflow runs pause with the stop reason
and resume after Clear." One native journey (its own profile, through
``workflow_coordinator_probe.py``):

1. Planning (``start``) is refused with the stop's copy; no model call runs.
2. Approving a phase and planning a repair are refused the same way.
3. A running workflow whose stop lands while its first task runs lets that
   task finish, then pauses before its next wave -- the ordinary Pause,
   recorded with the reason ``emergency_stop``; the dependent task never
   reaches the model.
4. After Clear it resumes the way a paused workflow resumes: explicit
   review, then approving the remaining work runs the held task.

The child process has no conftest redirect, so the stop is the private
profile's real file.
"""

from pathlib import Path

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run
from Tests.Chat.workflow_rig import WorkflowProvider, build_workflow_rig

pytestmark = pytest.mark.bootstrap_profile


async def journey(tmp_path, monkeypatch):
    import asyncio
    import copy
    import json

    from tldw_chatbook import emergency_stop
    from tldw_chatbook.Agents.goal_storage_lifetime import owned_goal_storage

    # EmergencyStopHeld is a PermissionError carrying the stop's copy.
    EmergencyStopHeld = PermissionError

    rig = await build_workflow_rig(
        tmp_path, monkeypatch, WorkflowProvider(hold=("task-1",))
    )
    second = copy.deepcopy(rig.provider.plan["phases"][0]["tasks"][0])
    second.update(id="task-2", instructions="Execute task-2", dependencies=["task-1"])
    rig.provider.plan["phases"][0]["tasks"].append(second)
    stop = emergency_stop.default_emergency_stop_path()

    def calls():
        return [key for key, _ in rig.provider.calls]

    try:
        # 1. No planning starts during the stop.
        emergency_stop.set_emergency_stop(stop, reason="workflow held")
        with pytest.raises(EmergencyStopHeld) as held:
            await rig.coordinator.start(
                rig.workflow.request, launch_id=rig.workflow.launch_id
            )
        assert "(workflow held)" in getattr(held.value, "copy", "")
        assert calls() == [], "planning reached the model during the stop"
        emergency_stop.clear_emergency_stop(stop)

        rig.workflow = await rig.coordinator.start(
            rig.workflow.request, launch_id=rig.workflow.launch_id
        )
        await asyncio.shield(rig.coordinator._runs[rig.workflow.id].driver)
        review = await rig.wait_for_status("awaiting_phase_review")
        decision = await rig.service.call(
            rig.service.prepare_decision, rig.workflow.id, phase_id="phase-1"
        )

        # 2. No phase is approved and no repair planned during the stop.
        emergency_stop.set_emergency_stop(stop, reason="workflow held")
        with pytest.raises(EmergencyStopHeld):
            await rig.coordinator.approve(decision, command_id="held-approval")
        with pytest.raises(EmergencyStopHeld):
            await rig.coordinator.revise(
                rig.workflow.id,
                expected_control_revision=review.control_revision,
                instruction="Repair during the stop",
                command_id="held-repair",
            )
        assert calls() == ["planning"]
        emergency_stop.clear_emergency_stop(stop)

        # 3. A running workflow pauses before its next wave.
        await rig.coordinator.approve(decision, command_id="approval")
        await rig.wait_for_provider_entry("task-1")
        original = rig.coordinator._runs[rig.workflow.id]
        emergency_stop.set_emergency_stop(stop, reason="workflow held")
        rig.provider_release()
        await asyncio.wait_for(asyncio.shield(original.driver), 30)
        paused = await rig.wait_for_status("paused", timeout=20)
        assert calls() == ["planning", "task-1"], "task-2 launched during the stop"
        assert len(paused.results) == 1 and paused.results[0].status == "completed"
        with owned_goal_storage(rig.service), rig.service.db.connection() as conn:
            reasons = [
                json.loads(row[0])["reason"]
                for row in conn.execute("SELECT payload_json FROM workflow_decisions")
            ]
        assert "emergency_stop" in reasons, reasons
        assert rig.runtime.execution_capacity.snapshot().executions == ()

        # 4. After Clear it resumes the way a paused workflow resumes.
        emergency_stop.clear_emergency_stop(stop)
        resumed = await rig.coordinator.resume(
            rig.workflow.id,
            expected_control_revision=paused.control_revision,
            command_id="resume-after-clear",
        )
        assert resumed.status == "awaiting_phase_review"
        remaining = await rig.service.call(
            rig.service.prepare_remaining_decision, rig.workflow.id, phase_id="phase-1"
        )
        await rig.coordinator.approve(remaining, command_id="remaining")
        await rig.wait_for_status("awaiting_result_review", timeout=20)
        assert calls() == ["planning", "task-1", "task-2"]
    finally:
        rig.provider_release()
        await rig.close()


def test_a_workflow_starts_no_new_work_during_a_stop_and_resumes_after_clear(
    tmp_path,
):
    _run(
        tmp_path,
        "emergency-stop",
        "native",
        script=Path(__file__).with_name("workflow_coordinator_probe.py").read_text(),
        timeout=60,
    )


async def test_a_pause_the_stop_cannot_apply_backs_off_and_warns_per_change():
    """A workflow pause that cannot apply (a control already in flight, a
    revision that moved) is retried with a capped backoff, and warns once
    when the failure starts or changes -- not once a second (TASK-33620.1.1)."""
    from types import SimpleNamespace

    from loguru import logger

    from tldw_chatbook.Chat.console_workflow_runs import (
        ConsoleWorkflowCoordinator,
        _WorkflowRun,
    )

    outcomes = [PermissionError("pending")] * 7 + [ValueError("revision_conflict")]
    outcomes += [None, PermissionError("pending")]
    run = _WorkflowRun("workflow-1", "session-1", None, None)

    async def call(operation, *args):
        return operation(*args)

    async def control(workflow_id, revision, action, *, reason):
        assert (action, reason) == ("pause", "emergency_stop")
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome
        run.control = action

    delays: list[float] = []

    async def wait(_run, delay):
        delays.append(delay)

    coordinator = ConsoleWorkflowCoordinator.__new__(ConsoleWorkflowCoordinator)
    coordinator.service = SimpleNamespace(
        call=call, get=lambda _id: SimpleNamespace(control_revision=1)
    )
    coordinator._control = control
    coordinator._wait_for_control = wait
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="WARNING")
    try:
        for _ in range(8):
            await coordinator._pause_for_emergency_stop(run)
        assert delays == [1, 2, 4, 8, 16, 30, 30, 30]
        await coordinator._pause_for_emergency_stop(run)  # applies
        assert run.control == "pause"
        run.control = None
        await coordinator._pause_for_emergency_stop(run)  # fails again
    finally:
        logger.remove(sink)

    assert delays == [1, 2, 4, 8, 16, 30, 30, 30, 1], "the backoff did not reset"
    warned = [line for line in lines if "emergency stop did not apply" in line]
    assert len(warned) == 3, warned
    assert "PermissionError" in warned[0] and "ValueError" in warned[1]


async def test_the_driver_resets_a_stale_backoff_once_the_stop_is_clear(monkeypatch):
    """The driver's stop check: while the stop holds it pauses; once clear it
    resets the pause backoff, so a later stop starts again from the first
    delay and warns again (TASK-33620.1.1)."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat import console_workflow_runs
    from tldw_chatbook.Chat.console_workflow_runs import (
        ConsoleWorkflowCoordinator,
        _WorkflowRun,
    )

    holds = [True, False]

    async def stop_holds():
        return holds.pop(0)

    monkeypatch.setattr(console_workflow_runs, "_emergency_stop_holds", stop_holds)
    paused: list[object] = []

    async def pause(run):
        paused.append(run)

    coordinator = ConsoleWorkflowCoordinator.__new__(ConsoleWorkflowCoordinator)
    coordinator._pause_for_emergency_stop = pause
    coordinator.service = SimpleNamespace()
    run = _WorkflowRun("workflow-1", "session-1", None, None)
    run.emergency_pause_delay = 8.0
    run.emergency_pause_failure = "PermissionError"

    assert await coordinator._hold_for_emergency_stop(run) is True
    assert paused == [run]
    assert (run.emergency_pause_delay, run.emergency_pause_failure) == (
        8.0,
        "PermissionError",
    )

    assert await coordinator._hold_for_emergency_stop(run) is False
    assert paused == [run], "a clear stop paused the workflow"
    assert (run.emergency_pause_delay, run.emergency_pause_failure) == (0.0, None), (
        "the backoff was not reset once the stop cleared"
    )
