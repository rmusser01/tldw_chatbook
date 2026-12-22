"""Real bounded command execution through the application-owned hook entry."""

import asyncio
import os
import sys
from types import SimpleNamespace

import pytest

from Tests.Plugins import platform_support
from tldw_chatbook.Agents.hooks_v2 import parse_event, parse_handlers

pytestmark = pytest.mark.bootstrap_profile


def event(name="PreToolUse", runtime="runtime-a"):
    return parse_event(
        {
            "protocol_version": 2,
            "event_id": "event-1",
            "event": name,
            "timestamp": "2026-09-16T00:00:00Z",
            "runtime_session_id": runtime,
            "initiator": "manual",
            "origin": "test",
            "causal_chain_id": "chain-1",
            "causal_depth": 0,
            "data": (
                {"tool_id": "local:test", "provider": "local"}
                if name == "PreToolUse"
                else {}
            ),
        }
    )


def command(code="pass", name="PreToolUse", **kwargs):
    from Tests.hooks_v2_process_support import child_argv

    return parse_handlers(
        [
            {
                "id": "command",
                "event": name,
                "type": "command",
                "effects": [],
                "argv": child_argv(code),
                **kwargs,
            }
        ]
    )[0]


@pytest.fixture
async def command_hook_case():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    owner = HookBudgetOwner()
    engine = HookEngine((command(),), lambda *_: True, owner)
    yield SimpleNamespace(
        engine=engine,
        event=event(),
        owner=owner,
        live_children=lambda: len(engine.processes.records),
    )
    await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_command_success_and_disposal_use_same_entry(command_hook_case):
    case = command_hook_case
    assert (await case.engine.fire_async(case.event)).succeeded
    await case.engine.close()
    assert not (await case.engine.fire_async(case.event)).succeeded
    assert case.live_children() == 0


def test_normalized_command_control():
    assert command().argv[0] == sys.executable
    assert event().event == "PreToolUse"


@platform_support.v2_command
@pytest.mark.asyncio
async def test_sync_worker_and_same_loop_refusal(command_hook_case):
    case = command_hook_case
    with pytest.raises(RuntimeError, match="owner loop"):
        case.engine.fire(case.event)
    assert (await asyncio.to_thread(case.engine.fire, case.event)).succeeded


@platform_support.v2_command
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "failure"),
    [
        ("import os;os.write(1,b'x'*16385)", "stdout_overflow"),
        ("import os;os.write(1,b'\\xff')", "invalid_output"),
        (
            'print(\'{"version":2,"decision":"pass","decision":"deny"}\')',
            "invalid_output",
        ),
        ("raise SystemExit(2)", "nonzero_exit"),
    ],
)
async def test_complete_stdout_gate(code, failure):
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    engine = HookEngine(
        (command(code, effects=["deny"]),), lambda *_: True, HookBudgetOwner()
    )
    result = await engine.fire_async(event())
    assert result.failures[0].code == failure
    assert not result.allowed and not result.accepted
    assert not engine.processes.records
    await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_exact_stdout_limit_and_both_streams_are_drained():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    body = b'{"version":2,"decision":"pass"}'
    code = f"import os;os.write(2,b'e'*200000);os.write(1,{body!r}+b' '*{16384 - len(body)})"
    engine = HookEngine((command(code),), lambda *_: True, HookBudgetOwner())
    result = await engine.fire_async(event())
    assert result.succeeded
    await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_timeout_and_cancellation_reap_real_child(command_hook_case):
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    case = command_hook_case
    engine = HookEngine(
        (command("import time;time.sleep(30)", timeout_seconds=0.2, effects=["deny"]),),
        lambda *_: True,
        case.owner,
    )
    outcome = await engine.fire_async(case.event)
    assert not outcome.allowed
    assert not engine.processes.records, [
        (outcome, j.task.result(), j.capture.transport, j.capture.exited.done())
        for j in engine.processes.records.values()
    ]
    assert case.owner.snapshot()["tickets"] == 0
    await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_cancelled_launch_keeps_process_and_ticket_until_publication(monkeypatch):
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    owner = HookBudgetOwner()
    engine = HookEngine(
        (command("import time;time.sleep(30)", effects=["deny"]),),
        lambda *_: True,
        owner,
    )
    original = owner.loop.subprocess_exec
    spawned = asyncio.Event()
    publish = asyncio.Event()
    transports = []

    async def held(*args, **kwargs):
        result = await original(*args, **kwargs)
        transports.append(result[0])
        spawned.set()
        await publish.wait()
        return result

    monkeypatch.setattr(owner.loop, "subprocess_exec", held)
    caller = asyncio.create_task(engine.fire_async(event()))
    await asyncio.wait_for(spawned.wait(), 2)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    assert owner.snapshot()["tickets"] == 1
    assert len(engine.processes.records) == 1
    close = asyncio.create_task(engine.close())
    await asyncio.sleep(0)
    close.cancel()
    with pytest.raises(asyncio.CancelledError):
        await close
    publish.set()
    await engine.close()
    assert transports[0].get_returncode() is not None
    assert not engine.processes.records
    assert owner.snapshot()["tickets"] == 0


@platform_support.v2_command
@pytest.mark.asyncio
async def test_scoped_handler_chain_identity_and_deadline():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    owner = HookBudgetOwner()
    a = command(
        'print(\'{"version":2,"decision":"pass","updated_input":{"n":2}}\')',
        effects=["updated_input"],
    )
    b = command(
        'import json,sys; e=json.load(sys.stdin);assert e["data"]["tool_args"]=={"n":2}',
        id="second",
        effects=["deny"],
    )
    engine = HookEngine((a, b), lambda *_: True, owner)
    scope = engine.begin_event(event())
    first = await engine.fire_handler_async(scope, a.id, event())
    assert dict(first.accepted[0][1].updated_input) == {"n": 2}
    changed = event().model_dump()
    changed = {k: v for k, v in changed.items() if v is not None}
    changed["data"]["tool_args"] = {"n": 2}
    assert (
        await asyncio.to_thread(engine.fire_handler, scope, b.id, parse_event(changed))
    ).succeeded
    deadline = scope.deadline
    assert scope.active_seconds > 0
    changed["event_id"] = "other"
    assert not (
        await engine.fire_handler_async(scope, b.id, parse_event(changed))
    ).succeeded
    other = HookEngine((a, b), lambda *_: True, owner)
    assert not (await other.fire_handler_async(scope, a.id, event())).succeeded
    assert scope.deadline == deadline
    scope.close()
    assert not (await engine.fire_handler_async(scope, a.id, event())).succeeded
    await engine.close()
    await other.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_sealed_engine_authorized_teardown_and_other_runtime():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    owner = HookBudgetOwner()
    permitted = True
    engine = HookEngine(
        (command(), command(name="SessionEnd", id="end")), lambda *_: permitted, owner
    )
    other = HookEngine((command(),), lambda *_: True, owner)
    engine.begin_close()
    deadline = engine._sealed_at
    assert not (await engine.fire_async(event())).succeeded
    assert (await engine.fire_teardown_async(event("SessionEnd"))).succeeded
    engine.begin_close()
    assert engine._sealed_at == deadline
    permitted = False
    assert not (await engine.fire_teardown_async(event("SessionEnd"))).succeeded
    assert (await other.fire_async(event(runtime="b"))).succeeded
    await engine.close()
    assert not engine.notify_teardown(event("SessionEnd"))
    await other.close()


def test_notify_teardown_survives_owner_loop_closing_mid_reservation():
    # TASK-38610: the budget reserve above the submission only checks the
    # owner loop while it runs, so a close racing _notify reaches the bare
    # call_soon_threadsafe. notify_teardown must return instead of raising
    # (lifecycle.seal calls it uncaught), and the reservations the half
    # admission made must roll back rather than leak into cleanup_pending.
    import threading

    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    class MidCloseOwner(HookBudgetOwner):
        """Close the owner loop between ticket reservation and submission."""

        def __init__(self):
            super().__init__()
            self.closed = threading.Event()

        def reserve(self, runtime_id, observation):
            ticket = super().reserve(runtime_id, observation)
            self.loop.call_soon_threadsafe(self.loop.stop)
            assert self.closed.wait(5), "worker loop failed to close"
            return ticket

    holder = {}
    worker_ready = threading.Event()

    def run_owner_loop():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def build():
            owner = MidCloseOwner()
            holder["engine"] = HookEngine(
                (command(name="SessionEnd", id="end"),),
                lambda *_: True,
                owner,
            )
            holder["owner"] = owner

        loop.run_until_complete(build())
        worker_ready.set()
        loop.run_forever()
        loop.close()
        holder["owner"].closed.set()
        asyncio.set_event_loop(None)

    worker = threading.Thread(target=run_owner_loop)
    worker.start()
    try:
        assert worker_ready.wait(5), "engine construction stalled"
        engine = holder["engine"]
        owner = holder["owner"]
        engine.begin_close()
        assert engine.notify_teardown(event("SessionEnd")) is False
        assert engine.notification_omissions == 1
        assert not engine._deliveries
        assert owner.snapshot()["observations"] == 0
    finally:
        worker.join(5)
    assert not worker.is_alive()


@pytest.mark.asyncio
async def test_configuration_refusal_is_scoped_and_never_activates_batch():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine
    from tldw_chatbook.Agents.run_hooks import load_hooks_config

    config = load_hooks_config(
        {
            "hooks": {
                "enabled": True,
                "handler": [
                    {
                        "id": "bad",
                        "type": "command",
                        "event": "PreToolUse",
                        "effects": ["deny"],
                        "argv": [],
                    },
                    {
                        "id": "optional",
                        "type": "command",
                        "event": "UserPromptSubmit",
                        "effects": [None],
                        "argv": [],
                    },
                ],
            }
        }
    )
    engine = HookEngine.from_config(config, lambda *_: True, HookBudgetOwner())
    assert engine.definitions == ()
    assert not (await engine.fire_async(event())).allowed
    other = await engine.fire_async(event("SessionEnd"))
    assert other.allowed and not other.succeeded
    await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_seal_kills_child_while_owner_publication_is_pending():
    import threading

    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine
    from tldw_chatbook.Agents.hooks_v2.ownership import HostProcessOwner

    published = threading.Event()
    release = threading.Event()

    class HeldOwner(HostProcessOwner):
        def publish_process(self, token, provenance):
            super().publish_process(token, provenance)
            published.set()
            release.wait(5)

    budgets = HookBudgetOwner()
    engine = HookEngine(
        (command("import time;time.sleep(30)", effects=["deny"]),),
        lambda *_: True,
        budgets,
        process_owner=HeldOwner(),
    )
    caller = asyncio.create_task(engine.fire_async(event()))
    assert await asyncio.to_thread(published.wait, 2)
    job = next(iter(engine.processes.records.values()))
    try:
        engine.begin_close()
        await asyncio.wait_for(asyncio.shield(job.capture.exited), 0.5)
        assert budgets.snapshot()["tickets"] == 1
    finally:
        release.set()
        await engine.close()
        await caller


@platform_support.v2_command
@pytest.mark.asyncio
async def test_failed_terminal_settlement_retains_exact_resources():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine
    from tldw_chatbook.Agents.hooks_v2.ownership import HostProcessOwner

    class RefusingOwner(HostProcessOwner):
        refuse = True

        def settle_process(self, token, confirmed):
            if self.refuse:
                raise RuntimeError("secret-bearing diagnostic")
            super().settle_process(token, confirmed)

    owner = RefusingOwner()
    budget = HookBudgetOwner()
    engine = HookEngine(
        (command(effects=["deny"]),), lambda *_: True, budget, process_owner=owner
    )
    outcome = await engine.fire_async(event())
    assert outcome.outstanding_cleanup and not outcome.accepted
    assert budget.snapshot()["execution"] == budget.snapshot()["tickets"] == 1
    assert len(owner.records) == len(engine.processes.records) == 1
    assert "secret" not in repr(outcome)
    owner.refuse = False
    await engine.processes.reap_pending()
    assert budget.snapshot()["tickets"] == 0
    await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_refused_kill_retains_live_child_until_later_terminal_proof(monkeypatch):
    import signal

    from tldw_chatbook.Agents.hooks_v2 import command_executor
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    real_kill = os.killpg

    def refuse(pid, sig):
        if sig == signal.SIGKILL:
            raise PermissionError("injected host refusal")
        return real_kill(pid, sig)

    budget = HookBudgetOwner()
    engine = HookEngine(
        (command("import time;time.sleep(30)", timeout_seconds=0.2, effects=["deny"]),),
        lambda *_: True,
        budget,
    )
    with monkeypatch.context() as m:
        m.setattr(os, "killpg", refuse)
        m.setattr(command_executor, "REAP_SECONDS", 0.1)
        result = await engine.fire_async(event())
    job = next(iter(engine.processes.records.values()))
    try:
        assert result.outstanding_cleanup
        assert job.capture.transport.get_returncode() is None
        assert budget.snapshot()["tickets"] == budget.snapshot()["execution"] == 1
    finally:
        real_kill(job.capture.transport.get_pid(), signal.SIGKILL)
        await asyncio.wait_for(asyncio.shield(job.capture.exited), 2)
        await engine.processes.reap_pending()
        await engine.close()
    assert not engine.cleanup_pending and budget.snapshot()["tickets"] == 0


@platform_support.v2_command
@pytest.mark.asyncio
async def test_environment_refs_reserved_roots_and_authority_acceptance(tmp_path):
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    # The native parser requires explicit declaration of reference names.
    raw = command(
        'import os;assert os.environ["PLAIN"]=="literal";assert os.environ["PLUGIN_ROOT"]=="host-root"'
    ).model_dump()
    raw = {k: v for k, v in raw.items() if v is not None}
    # model_dump includes command-inapplicable defaults only when non-None.
    raw["env"] = {"PLAIN": "literal", "TOKEN": {"variable": "TOKEN_REF"}}
    handler = parse_handlers([raw], declared_variable_names={"TOKEN_REF"})[0]
    stages = []

    def authority(_handler, _event, stage):
        stages.append(stage)
        return stage != "accept"

    engine = HookEngine(
        (handler,),
        authority,
        HookBudgetOwner(),
        environment=lambda *_: {"TOKEN_REF": "private"},
        host_environment=lambda *_: {"PLUGIN_ROOT": "host-root"},
    )
    refused = await engine.fire_async(event())
    assert refused.failures[0].code == "authority_refused"
    assert "launch" in stages and "accept" in stages
    engine.authority_check = lambda *_: True
    assert (await engine.fire_async(event())).succeeded
    await engine.close()


@pytest.mark.asyncio
async def test_disabled_config_keeps_required_constraint():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine
    from tldw_chatbook.Agents.run_hooks import load_hooks_config

    config = load_hooks_config(
        {
            "hooks": {
                "enabled": False,
                "handler": [
                    {
                        "id": "required",
                        "event": "PreToolUse",
                        "type": "command",
                        "effects": [],
                        "argv": [sys.executable, "-c", "raise SystemExit(99)"],
                        "required": True,
                    }
                ],
            }
        }
    )
    engine = HookEngine.from_config(config, lambda *_: True, HookBudgetOwner())
    result = await engine.fire_async(event())
    assert not result.allowed
    assert result.failures[0].code == "disabled"
    assert not engine.processes.records
    await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_notification_queue_overflow_is_synchronous_and_controlling_stays_available():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    owner = HookBudgetOwner()
    engine = HookEngine(
        (command(name="SessionEnd"), command(id="guard", effects=["deny"])),
        lambda *_: True,
        owner,
    )
    assert all(engine.notify(event("SessionEnd")) for _ in range(64))
    assert not engine.notify(event("SessionEnd"))
    assert engine.notification_omissions == 1
    assert owner.snapshot()["observations"] == 64
    assert (await engine.fire_async(event())).allowed
    engine.begin_close()
    await engine.close()
    assert not engine.cleanup_pending
    assert all(value == 0 for value in owner.snapshot().values())


@platform_support.v2_command
@pytest.mark.asyncio
async def test_interrupt_wall_deadline_includes_queue_and_is_not_reset():
    import time

    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    owner = HookBudgetOwner()
    blockers = [owner.reserve("runtime-a", True) for _ in range(4)]
    await asyncio.gather(*(t.acquire() for t in blockers))
    engine = HookEngine((command(name="Interrupt"),), lambda *_: True, owner)
    started = time.monotonic()
    result = await engine.fire_teardown_async(event("Interrupt"))
    elapsed = time.monotonic() - started
    assert not result.succeeded and 0.9 <= elapsed < 1.5
    assert not engine.processes.records
    for t in blockers:
        t.release()
    engine.begin_close()
    deadline = engine.teardown_deadline
    engine.begin_close()
    assert engine.teardown_deadline == deadline
    await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_exact_stdin_limit_is_delivered_and_oversize_refuses_whole():
    import json

    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine
    from tldw_chatbook.Agents.hooks_v2.validation import INPUT_BYTES

    payload = {
        k: v for k, v in event("UserPromptSubmit").model_dump().items() if v is not None
    }
    payload["data"] = {"prompt": ""}
    size = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode())
    payload["data"]["prompt"] = "a" * (INPUT_BYTES - size)
    accepted = parse_event(payload)
    engine = HookEngine(
        (
            command(
                f"import sys;assert len(sys.stdin.buffer.read())=={INPUT_BYTES}",
                name="UserPromptSubmit",
                required=True,
            ),
        ),
        lambda *_: True,
        HookBudgetOwner(),
    )
    assert (await engine.fire_async(accepted)).succeeded
    oversized = accepted.model_copy(
        update={"data": {"prompt": payload["data"]["prompt"] + "a"}}
    )
    result = await engine.fire_async(oversized)
    assert not result.allowed and result.failures[0].code == "invalid_event"
    assert not engine.processes.records
    await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_spawn_failure_and_required_context_have_no_empty_success():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    owner = HookBudgetOwner()
    missing = parse_handlers(
        [
            {
                "id": "missing",
                "event": "PreToolUse",
                "type": "command",
                "effects": ["deny"],
                "argv": ["/definitely-absent-h2-command"],
            }
        ]
    )[0]
    engine = HookEngine((missing,), lambda *_: True, owner)
    outcome = await engine.fire_async(event())
    assert outcome.failures[0].code == "launch_failed"
    assert not engine.processes.records and owner.snapshot()["tickets"] == 0
    await engine.close()
    context = HookEngine(
        (command(effects=["context"], required=True, require_context=True),),
        lambda *_: True,
        owner,
    )
    outcome = await context.fire_async(event())
    assert not outcome.allowed and not outcome.accepted
    await context.close()


@platform_support.v2_command
@pytest.mark.asyncio
@pytest.mark.parametrize("leader_exits", [False, True])
@pytest.mark.parametrize("startup_delay", [0.0, 0.8], ids=["ordinary", "slow-start"])
async def test_posix_owned_group_descendants_are_reaped(
    tmp_path, leader_exits, startup_delay
):
    import os

    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    if os.name != "posix":
        pytest.fail("This real process-group qualification requires a POSIX worker")
    pidfile = tmp_path / "grandchild"
    child = command("import time;time.sleep(30)").argv[-1]
    code = (
        "import subprocess,sys,pathlib,time;"
        # The slow control exceeds the old 600 ms launch-to-timeout budget.
        f"time.sleep({startup_delay!r});"
        f"p=subprocess.Popen([sys.executable,'-I','-c',{child!r}]);"
        f"pathlib.Path({str(pidfile)!r}).write_text(str(p.pid));"
        + ("pass" if leader_exits else "time.sleep(30)")
    )
    engine = HookEngine(
        (command(code, timeout_seconds=10, effects=["deny"]),),
        lambda *_: True,
        HookBudgetOwner(),
    )
    execution = asyncio.create_task(engine.fire_async(event()))

    async def descendant_ready():
        while not execution.done():
            jobs = tuple(engine.processes.records.values())
            if pidfile.exists() and len(jobs) == 1:
                capture = jobs[0].capture
                if capture is not None and capture.transport is not None:
                    if not leader_exits or capture.exited.done():
                        return capture
            await asyncio.sleep(0.01)
        raise AssertionError(
            f"hook ended before descendant readiness: {await execution}"
        )

    try:
        capture = await asyncio.wait_for(descendant_ready(), 5)
        assert capture.exited.done() is leader_exits
        group = capture.transport.get_pid()
        execution.cancel()
        with pytest.raises(asyncio.CancelledError):
            await execution
        await engine.close()
        assert not engine.processes.records
        assert not any(engine.budget_owner.snapshot().values())
        with pytest.raises(ProcessLookupError):
            os.killpg(group, 0)
    finally:
        execution.cancel()
        await asyncio.gather(execution, return_exceptions=True)
        await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_notification_errors_remain_metadata_only():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    engine = HookEngine(
        (command('print("private output")', name="SessionEnd"),),
        lambda *_: True,
        HookBudgetOwner(),
    )
    assert engine.notify_teardown(event("SessionEnd"))
    await engine.close()
    assert engine.notification_failures == {"invalid_output": 1}
    assert "private" not in repr(engine.notification_failures)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "boundary",
    [
        "admission",
        pytest.param("final_acceptance", marks=platform_support.v2_command),
        "dependency",
    ],
)
async def test_callback_failure_is_fixed_metadata_with_requiredness(boundary):
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    accepts = 0

    def authority(_handler, _event, stage):
        nonlocal accepts
        if stage == "accept":
            accepts += 1
        if (boundary == "admission" and stage == "admission") or (
            boundary == "final_acceptance" and accepts == 2
        ):
            raise RuntimeError("review-sensitive-marker")
        return True

    def dependency(*_):
        if boundary == "dependency":
            raise RuntimeError("review-sensitive-marker")
        return False

    budget = HookBudgetOwner()
    engine = HookEngine(
        (command(required=boundary != "dependency"),),
        authority,
        budget,
        dependency_required=dependency,
    )
    try:
        result = await engine.fire_async(event())
        assert not result.succeeded and not result.accepted
        assert result.failures[0].code == (
            "dependency_check_failed"
            if boundary == "dependency"
            else "authority_check_failed"
        )
        assert (
            result.failures[0].dependency_required
            if boundary == "dependency"
            else result.failures[0].blocking
        )
        assert "review-sensitive-marker" not in repr(result)
        assert not engine.processes.records
        assert not any(budget.snapshot().values())
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dependency_mode", "expected_code", "expected_dependency"),
    [
        ("raise_then_false", "dependency_check_failed", True),
        ("stable_false", "authority_refused", False),
        ("stable_true", "authority_refused", True),
    ],
)
@pytest.mark.parametrize(
    ("required", "effects", "expected_blocking"),
    [(False, [], False), (True, [], True), (False, ["deny"], True)],
    ids=["dependency_only", "explicit_required", "event_control"],
)
async def test_dependency_admission_preserves_obtained_status(
    dependency_mode,
    expected_code,
    expected_dependency,
    required,
    effects,
    expected_blocking,
):
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    calls = 0

    def dependency(*_):
        nonlocal calls
        calls += 1
        if dependency_mode == "raise_then_false" and calls == 1:
            raise RuntimeError("review-sensitive-marker")
        return dependency_mode == "stable_true"

    budget = HookBudgetOwner()
    engine = HookEngine(
        (command(required=required, effects=effects),),
        lambda *_: False,
        budget,
        dependency_required=dependency,
    )
    try:
        result = await engine.fire_async(event())
        assert not result.succeeded and not result.accepted
        assert len(result.failures) == 1
        failure = result.failures[0]
        assert failure.code == expected_code
        assert failure.dependency_required is expected_dependency
        assert failure.blocking is expected_blocking
        assert result.allowed is not expected_blocking
        assert "review-sensitive-marker" not in repr(result)
        assert not result.outstanding_cleanup
        assert not engine.processes.records
        assert not engine.cleanup_pending
        assert not any(budget.snapshot().values())
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "boundary",
    [
        "admission",
        pytest.param("final_acceptance", marks=platform_support.v2_command),
        "dependency",
    ],
)
async def test_callback_cancellation_preserves_cancel_and_custody(boundary):
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    accepts = 0

    def authority(_handler, _event, stage):
        nonlocal accepts
        if stage == "accept":
            accepts += 1
        if (boundary == "admission" and stage == "admission") or (
            boundary == "final_acceptance" and accepts == 2
        ):
            raise asyncio.CancelledError
        return True

    def dependency(*_):
        if boundary == "dependency":
            raise asyncio.CancelledError
        return False

    budget = HookBudgetOwner()
    engine = HookEngine((command(),), authority, budget, dependency_required=dependency)
    with pytest.raises(asyncio.CancelledError):
        await engine.fire_async(event())
    await engine.close()
    assert not engine.cleanup_pending
    assert not any(budget.snapshot().values())


@pytest.mark.asyncio
async def test_dependency_failure_cannot_escape_failure_construction_or_notify():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    def broken(*_):
        raise RuntimeError("review-sensitive-marker")

    engine = HookEngine(
        (command(effects=["deny"]), command(name="SessionEnd", id="end")),
        lambda *_: False,
        HookBudgetOwner(),
        dependency_required=broken,
    )
    try:
        result = await engine.fire_async(event())
        assert not result.allowed
        assert result.failures[0].code == "dependency_check_failed"
        assert result.failures[0].dependency_required
        assert not engine.notify(event("SessionEnd"))
        assert engine.notification_failures["dependency_check_failed"] == 1
    finally:
        await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_scope_state_is_read_only_and_close_cannot_be_reversed():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    engine = HookEngine(
        (command(effects=["deny"]),), lambda *_: True, HookBudgetOwner()
    )
    scope = engine.begin_event(event())
    deadline = scope.deadline
    assert (await engine.fire_handler_async(scope, "command", event())).succeeded
    used = scope.active_seconds
    assert used > 0
    for name, replacement in {
        "deadline": deadline + 180,
        "active_seconds": 0,
        "closed": False,
        "busy": False,
        "_engine": object(),
        "_identity": {},
        "teardown": True,
    }.items():
        with pytest.raises((AttributeError, TypeError)):
            setattr(scope, name, replacement)
    scope.close()
    assert not (await engine.fire_handler_async(scope, "command", event())).succeeded
    assert scope.closed and scope.deadline == deadline and scope.active_seconds == used
    await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_forged_and_concurrent_scopes_cannot_enter_executor():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine, HookEventExecution

    engine = HookEngine(
        (command("import time;time.sleep(.2)", effects=["deny"]),),
        lambda *_: True,
        HookBudgetOwner(),
    )
    with pytest.raises(TypeError):
        HookEventExecution(engine, {}, 999999999)
    forged = object.__new__(HookEventExecution)
    assert not (await engine.fire_handler_async(forged, "command", event())).succeeded
    scope = engine.begin_event(event())
    first = asyncio.create_task(engine.fire_handler_async(scope, "command", event()))
    await asyncio.sleep(0)
    assert not (await engine.fire_handler_async(scope, "command", event())).succeeded
    assert (await first).succeeded
    assert (await engine.fire_handler_async(scope, "command", event())).succeeded
    assert scope.active_seconds > 0.4
    await engine.close()


@pytest.mark.asyncio
async def test_windows_command_refuses_before_root_access_or_launch(monkeypatch):
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine
    from tldw_chatbook.Agents.hooks_v2.ownership import HostProcessOwner

    accesses = []

    class Owner(HostProcessOwner):
        def reserve_launch(self, event):
            accesses.append("root")
            return super().reserve_launch(event)

    budget = HookBudgetOwner()
    engine = HookEngine(
        (command(effects=["deny"]),),
        lambda *_: True,
        budget,
        process_owner=Owner(),
        environment=lambda *_: accesses.append("env") or {},
    )

    async def forbidden_launch(*_args, **_kwargs):
        accesses.append("launch")
        raise AssertionError("unsupported command reached subprocess launch")

    try:
        with monkeypatch.context() as m:
            from tldw_chatbook.Agents.hooks_v2 import command_executor as _ce
            from tldw_chatbook.Utils import process_tree as _pt

            m.setattr(sys, "platform", "win32")
            m.setattr(_pt, "windows_job_object_available", lambda: False)
            m.setattr(_ce, "windows_job_object_available", lambda: False)
            m.setattr(budget.loop, "subprocess_exec", forbidden_launch)
            for _ in range(2):
                result = await engine.fire_async(event())
                assert not result.allowed
                assert result.failures[0].code == "unsupported_platform"
                assert accesses == [] and not engine.processes.records
                assert not any(budget.snapshot().values())
        # Restoring sys.platform restores the actual host, which may be Windows.
        if sys.platform != "win32":
            assert (await engine.fire_async(event())).succeeded
    finally:
        await engine.close()
    assert not any(budget.snapshot().values())


@platform_support.v2_command
@pytest.mark.asyncio
async def test_supported_command_after_platform_refusal_control():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    engine = HookEngine((command(),), lambda *_: True, HookBudgetOwner())
    try:
        assert (await engine.fire_async(event())).succeeded
    finally:
        await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_scope_deadline_and_active_allowance_remain_engine_owned(monkeypatch):
    from tldw_chatbook.Agents.hooks_v2 import engine as engine_module
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    engine = HookEngine(
        (command(effects=["deny"]),), lambda *_: True, HookBudgetOwner()
    )
    scope = engine.begin_event(event())
    deadline = scope.deadline
    wait = engine.processes.wait

    async def measured_full_allowance(job, finish):
        result = await wait(job, finish)
        # Real child/protocol control, with elapsed active time injected at the
        # measured-result boundary to exercise the 60-second ceiling promptly.
        result.duration = 60.0
        return result

    with monkeypatch.context() as patch:
        patch.setattr(engine.processes, "wait", measured_full_allowance)
        assert (await engine.fire_handler_async(scope, "command", event())).succeeded
    assert scope.active_seconds == 60 and scope.deadline == deadline
    assert (await engine.fire_handler_async(scope, "command", event())).failures[
        0
    ].code == "event_deadline"
    with pytest.raises((AttributeError, TypeError)):
        scope.active_seconds = 0
    expired = engine.begin_event(event())
    with monkeypatch.context() as patch:
        patch.setattr(
            engine_module,
            "time",
            SimpleNamespace(monotonic=lambda: expired.deadline + 1),
        )
        assert (await engine.fire_handler_async(expired, "command", event())).failures[
            0
        ].code == "event_deadline"
    scope.close()
    expired.close()
    assert not engine.processes.records
    await engine.close()


@pytest.mark.asyncio
async def test_phase_plan_retains_unknown_dependency_without_rechecking():
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    reads = []

    def dependency(*_args):
        reads.append(1)
        if len(reads) == 1:
            raise RuntimeError("unavailable")
        return False

    engine = HookEngine(
        (command(),), lambda *_: True, HookBudgetOwner(), dependency_required=dependency
    )
    scope = engine.begin_event(event())
    try:
        assert hasattr(engine, "plan_handlers"), "missing bounded phase planning entry"
        plan = engine.plan_handlers(scope, event())
        assert plan[0].phase == "validate"
        assert plan[0].dependency_required
        result = await engine.fire_handler_async(scope, "command", event())
        assert result.failures[0].dependency_required
        assert result.failures[0].code == "dependency_check_failed"
        assert len(reads) == 1
        assert not engine.notify_planned(scope, event())
        assert len(reads) == 1
        assert not engine.processes.records
    finally:
        scope.close()
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("required", [False, True])
async def test_phase_plan_stable_dependency_and_closed_foreign_scopes(required):
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    owner = HookBudgetOwner()
    engine = HookEngine(
        (command(),), lambda *_: True, owner, dependency_required=lambda *_: required
    )
    other = HookEngine((command(),), lambda *_: True, owner)
    scope = engine.begin_event(event())
    try:
        assert hasattr(engine, "plan_handlers"), "missing bounded phase planning entry"
        assert engine.plan_handlers(scope, event())[0].phase == (
            "validate" if required else "observe"
        )
        with pytest.raises(ValueError, match="event execution"):
            other.plan_handlers(scope, event())
        assert not engine.processes.records and not other.processes.records
        scope.close()
        with pytest.raises(ValueError, match="event execution"):
            engine.plan_handlers(scope, event())
    finally:
        scope.close()
        await engine.close()
        await other.close()


@platform_support.v2_command
@pytest.mark.asyncio
async def test_guarded_transport_cancellation_retains_uncertain_launch(monkeypatch):
    from contextlib import nullcontext

    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    budget = HookBudgetOwner()
    engine = HookEngine(
        (command(effects=["deny"]),),
        lambda *_: True,
        budget,
        launch_guard=lambda *_: nullcontext(),
    )

    async def cancelled_creation(*_args, **_kwargs):
        # Cancellation has no positive no-child evidence; the owner must keep
        # custody just as it does for direct app-loop subprocess cancellation.
        raise asyncio.CancelledError

    monkeypatch.setattr(budget.loop, "subprocess_exec", cancelled_creation)
    try:
        with pytest.raises(asyncio.CancelledError):
            await engine.fire_async(event())
        assert len(engine.processes.records) == 1
        assert budget.snapshot()["tickets"] == 1
    finally:
        await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
@pytest.mark.parametrize("replace_directory", [False, True])
async def test_command_launch_rechecks_the_reviewed_working_directory(
    tmp_path, replace_directory
):
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    selected = tmp_path / "selected"
    target = tmp_path / "target"
    selected.mkdir()
    target.mkdir()
    handler = command(
        'from pathlib import Path;Path(\'marker\').touch();print(\'{"version":2,"decision":"pass"}\')',
        cwd=str(selected),
        effects=["deny"],
    )
    if replace_directory:
        selected.rmdir()
        selected.symlink_to(target, target_is_directory=True)
    budget = HookBudgetOwner()
    engine = HookEngine((handler,), lambda *_: True, budget)
    try:
        result = await engine.fire_async(event())
        if replace_directory:
            assert not result.allowed
            assert not (target / "marker").exists()
        else:
            assert result.succeeded
            assert (selected / "marker").exists()
        assert not engine.processes.records
        assert budget.snapshot()["tickets"] == 0
    finally:
        await engine.close()


@platform_support.v2_command
@pytest.mark.asyncio
@pytest.mark.parametrize("required", [False, True])
async def test_phase_plan_stable_dependency_executes_supported_command(required):
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine

    engine = HookEngine(
        (command(),),
        lambda *_: True,
        HookBudgetOwner(),
        dependency_required=lambda *_: required,
    )
    scope = engine.begin_event(event())
    try:
        assert engine.plan_handlers(scope, event())[0].phase == (
            "validate" if required else "observe"
        )
        assert (await engine.fire_handler_async(scope, "command", event())).succeeded
    finally:
        scope.close()
        await engine.close()


def test_cancelled_close_leaves_no_thread_waiting_for_native_custody():
    """Loop shutdown cannot wait on a close whose native custody never returns.

    TASK-41061: the close's untimed ``wait_closed`` kept a default-executor
    thread after the close was cancelled. Loop shutdown and interpreter exit
    join that thread, so a pytest run printed its summary and then hung.
    """
    import threading

    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine
    from tldw_chatbook.Agents.legacy_hook_ownership import _EventCustodyRegistry

    registry = _EventCustodyRegistry()
    registry._admissions = 1  # an admission whose custody never returns
    # A loop factory keeps the Runner from setting this thread's loop, which
    # runner.close() on the shutdown thread could not unset.
    runner = asyncio.Runner(loop_factory=asyncio.new_event_loop)

    async def start_close():
        engine = HookEngine((), lambda *_: True, HookBudgetOwner())
        engine._native_commands = registry
        asyncio.get_running_loop().create_task(engine.close())
        for _ in range(500):
            if registry._condition._waiters:
                return
            await asyncio.sleep(0.01)
        raise AssertionError("close never reached the native custody join")

    shutdown = threading.Thread(target=runner.close, daemon=True)
    try:
        runner.run(start_close())
        shutdown.start()
        shutdown.join(5)
        assert not shutdown.is_alive(), "loop shutdown waited on the custody join"
    finally:
        with registry._condition:
            registry._admissions = 0
            registry._condition.notify_all()
        if shutdown.ident is None:
            runner.close()
        shutdown.join(10)


def test_mcp_hook_permission_stays_current_to_other_jobs_while_it_refreshes():
    """Another job of the same event reads a refreshing grant as current.

    TASK-41061: ``refresh()`` cleared its token before re-reading the store,
    so an outer MCP hook checking its event while a nested MCP hook refreshed
    saw "permission changed" and refused a required hook (under load, the
    store read is slow enough to hit).
    """
    import threading
    from types import SimpleNamespace

    from tldw_chatbook.Agents.hooks_v2.mcp_executor import MCPHookPermission

    token = object()
    publication = SimpleNamespace(token=token, pending=False, uncertain=False)
    loading, release = threading.Event(), threading.Event()

    def load():
        loading.set()
        assert release.wait(5)

    permission = MCPHookPermission.__new__(MCPHookPermission)
    permission.selection = SimpleNamespace(check_memory=lambda: None)
    permission.grant = SimpleNamespace(check=lambda: None)
    permission.store = SimpleNamespace(load=load, _mcp_persistence_error=None)
    permission.publication = publication
    permission.session_grant = None
    permission.token = token  # An earlier refresh succeeded.
    refresh = threading.Thread(target=permission.refresh, daemon=True)
    refresh.start()
    try:
        assert loading.wait(5)
        permission.check_memory()
    finally:
        release.set()
        refresh.join(5)
    assert permission.token is token
    publication.pending = True
    with pytest.raises(PermissionError):
        permission.refresh()
    with pytest.raises(PermissionError):
        permission.check_memory()
