"""Simulated qualification policy; these are not live Windows cleanup proofs."""

import json
import sys
from types import SimpleNamespace

import pytest
import toml

from Tests.Agents.test_hook_permissions import _approve
from Tests.Agents.test_hook_permissions import hook_file as _hook_file
from Tests.Agents.workflow_support import make_workflow_request, plan_data
from Tests.Chat.test_console_first_send_atomicity import _controller
from tldw_chatbook.Agents import run_hooks
from tldw_chatbook.Agents.agent_models import ToolCall
from tldw_chatbook.Chat import console_workflow_runs
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Utils import platform_files
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from Tests.Chat.console_controller_factory import bind_runtime_app

hook_file = _hook_file
pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


def _marker_hook(hook_id, event, marker):
    return {
        "id": hook_id,
        "event": event,
        "command": [
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')",
        ],
        "timeout_s": 10,
    }


def _drain_notifications(engine):
    # The notify coordinator hands each notification to the notification pool;
    # waiting on both, in that order, settles a notify() without cancelling it.
    engine._notify_worker.shutdown(wait=True)
    engine._notification_pool.shutdown(wait=True)


@pytest.mark.parametrize("enabled", [False, True])
async def test_unqualified_published_runtime_refuses_legacy_hooks_before_launch(
    tmp_path, monkeypatch, hook_file, enabled
):
    """Owner decision 2026-11-29 (TASK-43190): Windows refuses legacy hooks.

    The runtime is published on its app object, as ``TldwCli.__init__`` does,
    so it attaches native custody on every platform. Without native process
    groups custody refuses to launch: the PreToolUse guard denies the call and
    the Stop hook does not run. The workflow flag changes neither. Both
    refusals name ``unsupported_platform``, in the verdict the user sees and in
    the log, like the v2 command executor's refusal.
    """
    from loguru import logger

    warnings = []
    sink = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
    group_checks = []

    def no_process_groups():
        group_checks.append(True)
        return False

    monkeypatch.setattr(
        platform_files, "supports_native_process_groups", no_process_groups
    )
    guard_ran = tmp_path / "guard-ran"
    stop_ran = tmp_path / "stop-ran"
    raw = toml.loads(hook_file.read_text())
    raw.setdefault("agents", {})["workflow_runs_enabled"] = enabled
    raw["hooks"] = {
        "enabled": True,
        "hook": [
            _marker_hook("guard", "PreToolUse", guard_ran),
            _marker_hook("stop", "Stop", stop_ran),
        ],
    }
    hook_file.write_text(toml.dumps(raw))

    store = ConsoleChatStore()
    session = store.create_session(ephemeral=True)
    app = SimpleNamespace(app_config={})
    runtime = ConsoleRuntime(app)
    app.console_runtime = runtime
    runtime.set_chat_store(store)
    engine = runtime.ensure_run_hooks()
    _approve(runtime.ensure_hook_permissions())
    inner_calls = []
    try:
        assert engine._native_attached, "published runtime did not attach custody"
        review = engine.wrap_review(
            lambda calls, run_id: inner_calls.append(calls) or {},
            session_id=session.id,
        )
        verdicts = review([ToolCall("read_file", {}, call_id="c1")], "run-1")
        assert verdicts == {"c1": f"hook: {run_hooks.UNSUPPORTED_PLATFORM_REASON}"}
        assert "unsupported_platform" in run_hooks.UNSUPPORTED_PLATFORM_REASON
        assert inner_calls == [], "a refused call reached permission review"
        assert group_checks, "refusal did not come from the process-group check"
        assert not guard_ran.exists(), "PreToolUse hook launched without groups"

        checks_before_stop = len(group_checks)
        engine.notify(
            "Stop",
            session_id=session.id,
            data={"status": "completed"},
            cwd=str(tmp_path),
        )
        _drain_notifications(engine)
        assert len(group_checks) > checks_before_stop, "Stop never reached launch"
        assert not stop_ran.exists(), "Stop hook launched without groups"
        refused = [line for line in warnings if "unsupported_platform" in line]
        assert any("event=PreToolUse" in line for line in refused), warnings
        assert any("event=Stop" in line for line in refused), warnings
        assert not any("hook failed" in line for line in warnings), warnings
    finally:
        logger.remove(sink)
        engine.close()
        await runtime.dispose()

    # Control: the same approved hooks launch from a standalone engine (no
    # published runtime, so no custody), so the refusal above is custody's.
    standalone = ConsoleRuntime(None)
    control = standalone.ensure_run_hooks()
    try:
        assert not control._native_attached
        outcome = control.fire(
            "PreToolUse",
            session_id="",
            data={"tool_name": "read_file", "tool_args": {}},
            cwd=str(tmp_path),
        )
        assert not outcome.blocked and guard_ran.read_text() == "ran"
        control.close()
        assert control.fire("PreToolUse", session_id="", cwd=str(tmp_path)).blocked
    finally:
        control.close()
        await standalone.dispose()


async def test_unqualified_scoped_pre_tool_use_hook_only_refuses_matching_tools(
    tmp_path, monkeypatch, hook_file
):
    """Issue #4042: a matcher-scoped PreToolUse hook refuses only matching tools."""
    monkeypatch.setattr(
        platform_files, "supports_native_process_groups", lambda: False
    )
    guard_ran = tmp_path / "scoped-guard-ran"
    raw = toml.loads(hook_file.read_text())
    scoped_hook = _marker_hook("scoped-guard", "PreToolUse", guard_ran)
    scoped_hook["matcher"] = "fs_*"
    raw["hooks"] = {"enabled": True, "hook": [scoped_hook]}
    hook_file.write_text(toml.dumps(raw))

    store = ConsoleChatStore()
    session = store.create_session(ephemeral=True)
    app = SimpleNamespace(app_config={})
    runtime = ConsoleRuntime(app)
    app.console_runtime = runtime
    runtime.set_chat_store(store)
    engine = runtime.ensure_run_hooks()
    _approve(runtime.ensure_hook_permissions())
    inner_calls = []
    try:
        review = engine.wrap_review(
            lambda calls, run_id: inner_calls.append([c.name for c in calls]) or {},
            session_id=session.id,
        )
        verdicts = review(
            [
                ToolCall("fs_read", {}, call_id="c-match"),
                ToolCall("web_search", {}, call_id="c-other"),
            ],
            "run-scoped",
        )
        assert verdicts == {
            "c-match": f"hook: {run_hooks.UNSUPPORTED_PLATFORM_REASON}"
        }
        assert inner_calls == [["web_search"]]
        assert not guard_ran.exists()
        assert "matching tool calls" in run_hooks.UNSUPPORTED_PLATFORM_NOTICE
    finally:
        engine.close()
        await runtime.dispose()


async def test_enabled_flag_cannot_accept_unqualified_native_authority_but_history_reads(
    tmp_path, monkeypatch, owned_console_databases
):
    from tldw_chatbook.Agents import automatic_work_runtime, run_log
    from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused
    from tldw_chatbook.Agents.workflow_models import WorkflowPlan
    from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
    from Tests.agent_runs_owner import owned_agent_runs_db

    monkeypatch.setattr(
        platform_files, "supports_native_process_groups", lambda: False
    )
    setting = lambda key, default: True if key == "workflow_runs_enabled" else default
    monkeypatch.setattr(run_log, "_setting", setting)
    monkeypatch.setattr(automatic_work_runtime, "_setting", setting)
    chat, store, controller, gateway = _controller(tmp_path)
    owned_console_databases(chat, controller)
    runs = owned_agent_runs_db(tmp_path / "runs.db")
    runtime = ConsoleRuntime(None)
    bridge = ConsoleAgentBridge(
        agent_runs_db=runs, store=store, provider_gateway=gateway
    )
    controller._agent_bridge = bridge
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    runtime.set_agent_bridge(bridge)
    session = store.sessions()[0]
    owner_id = controller._fleet_wake.runtime_owner_id
    runs.automatic_work.recover(current_owner_id=owner_id)
    conversation_id = store.persist_session_if_needed(session.id)
    request = make_workflow_request(tmp_path).model_copy(
        update={"conversation_id": conversation_id}
    )
    snapshot = runs.workflow_runs.create(request, launch_id="unqualified")
    data = plan_data(tmp_path)
    data["request"] = request.model_dump(mode="json")
    snapshot = runs.workflow_runs.save_plan(
        snapshot.id,
        WorkflowPlan.model_validate_json(json.dumps(data)),
        expected_control_revision=1,
    )
    attempt = runs.automatic_work.prepare_workflow_phase(
        snapshot.id,
        revision_id=1,
        phase_id="phase-1",
        owner_id=owner_id,
        session_id=session.id,
        command_id="approve",
    )
    accounting = runs.automatic_work.snapshot(snapshot.chain_id)
    accept = runs.automatic_work.accept_workflow_phase
    accepted = []

    def observed_accept(*args, **kwargs):
        accepted.append(args)
        return accept(*args, **kwargs)

    monkeypatch.setattr(runs.automatic_work, "accept_workflow_phase", observed_accept)
    try:
        with pytest.raises(AutomaticWorkRefused, match="workflow_platform_unqualified"):
            console_workflow_runs._accept_workflow_phase(
                controller, attempt.id, session_id=session.id
            )
        assert accepted == []
        assert (
            runs.automatic_work.read_workflow_attempt(
                attempt.id, owner_id=owner_id
            ).state
            == "prepared"
        )
        assert runs.automatic_work.snapshot(snapshot.chain_id) == accounting
        assert runs.list_runs(conversation_id) == []
        assert gateway.calls == 0
        assert (
            runtime._execution_capacity is None and runtime._worktree_activity is None
        )
        service = runtime.ensure_workflow_service()
        assert service.get(snapshot.id).id == snapshot.id
        assert gateway.calls == 0
    finally:
        await runtime.dispose()
        runs.close()
