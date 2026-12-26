"""Native custody follows real plugin admission and its original Console host."""

import asyncio
import threading
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import replace
from uuid import uuid4

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Agents.test_hook_permissions import hook_file as _hook_file
from Tests.Chat.test_console_hook_preparation_demand import _save_hooks
from Tests.Plugins.conftest import native_console as _native_console
from Tests.Plugins.conftest import native_package as _native_package
from tldw_chatbook.Agents.execution_capacity import (
    ExecutionOwner,
    OwnedOperation,
    RuntimeCapacity,
    WorkOrigin,
    current_execution_owner,
)
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_workflow_runs import native_workflow_qualified
from tldw_chatbook.Workspaces.worktree_activity import (
    WorktreeActivity,
    WorktreeFootprint,
)
from Tests.Chat.console_controller_factory import bind_app, bind_runtime_app, bound_app

hook_file = _hook_file
native_console = _native_console
native_package = _native_package
pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.requires_cleanup,
    pytest.mark.skipif(
        not native_workflow_qualified(), reason="native platform required"
    ),
]


_HOOK_ADMISSION = ContextVar("hook_preparation_admission", default=False)


async def until(probe):
    async with asyncio.timeout(5):
        while not probe():
            await asyncio.sleep(0.005)


def opaque_busy(runtime):
    with runtime.worktree_activity.prelaunch(
        footprint=WorktreeFootprint(opaque=True)
    ) as claim:
        return claim is None


@pytest.fixture
async def preparation(native_console, hook_file, monkeypatch):
    rig = native_console
    _save_hooks(hook_file, {})
    await rig.install()
    runtime = ConsoleRuntime(bound_app(rig.controller))
    runtime.set_chat_store(rig.store)
    bind_runtime_app(rig.controller, runtime)
    runtime.set_chat_controller(rig.controller)
    entered, release = threading.Event(), threading.Event()
    owners = []
    check = rig.service._admission.check
    hook_configuration = rig.service.hook_configuration

    async def hook_admission(maximum, **kwargs):
        token = _HOOK_ADMISSION.set(True)
        try:
            return await hook_configuration(maximum, **kwargs)
        finally:
            _HOOK_ADMISSION.reset(token)

    def held_check(*args, **kwargs):
        if not _HOOK_ADMISSION.get():
            # A send first admits its plugin skill rows for model constraints
            # (console_plugin_context._native_skill_configuration, since
            # 0327cb5cf9). That admission is not hook preparation; hold only
            # the admission made inside PluginService.hook_configuration.
            return check(*args, **kwargs)
        owners.append(current_execution_owner())
        entered.set()
        assert release.wait(10), "test failed to release actual plugin admission"
        return check(*args, **kwargs)

    monkeypatch.setattr(rig.service._admission, "check", held_check)
    monkeypatch.setattr(rig.service, "hook_configuration", hook_admission)
    rig.runtime, rig.entered, rig.release, rig.owners = (
        runtime,
        entered,
        release,
        owners,
    )
    rig.tasks = []
    try:
        yield rig
    finally:
        release.set()
        await asyncio.gather(*rig.tasks, return_exceptions=True)
        await runtime.dispose()


async def test_actual_plugin_admission_has_one_native_operation(preparation):
    rig = preparation
    task = asyncio.create_task(
        rig.controller.submit_draft("hello", session_id=rig.session.id)
    )
    rig.tasks.append(task)
    await until(rig.entered.is_set)
    assert opaque_busy(rig.runtime), "plugin admission ran outside native activity"
    snapshot = rig.runtime.execution_capacity.snapshot()
    assert snapshot.tool_workers == 1 and snapshot.model_lifelines == 0
    assert snapshot.child_executions == 0
    assert rig.owners[0] is not None
    assert rig.owners[0].origin is WorkOrigin.MANUAL
    rig.release.set()
    assert (await task).accepted
    assert not opaque_busy(rig.runtime)
    assert rig.runtime.execution_capacity.snapshot().tool_workers == 0


async def test_cancelled_preparation_keeps_original_admission_until_return(preparation):
    rig = preparation
    task = asyncio.create_task(
        rig.controller.submit_draft("hello", session_id=rig.session.id)
    )
    rig.tasks.append(task)
    await until(rig.entered.is_set)
    for _ in range(2):
        task.cancel()
        await asyncio.sleep(0.03)
        assert not task.done(), "cancelled Future abandoned original plugin callback"
        assert opaque_busy(rig.runtime)
        assert rig.runtime.execution_capacity.snapshot().tool_workers == 1
    rig.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not rig.gateway.payloads
    assert not opaque_busy(rig.runtime)
    assert rig.runtime.execution_capacity.snapshot().tool_workers == 0
    assert len(rig.owners) == 1, "cancellation admitted a later plugin callback"


def configuration_for(rig):
    configuration = rig.controller.resolve_turn_configuration_snapshot(rig.session.id)
    maximum = dict(
        configuration.skill_context_maximum, plugin_run_id="pending:" + uuid4().hex
    )
    return replace(configuration, skill_context_maximum=maximum)


async def test_original_native_result_handoff_remains_owned(preparation, monkeypatch):
    rig = preparation
    configuration = configuration_for(rig)
    entered, release = asyncio.Event(), asyncio.Event()
    original = rig.service.hook_configuration

    async def held_handoff(maximum, **kwargs):
        result = await original(maximum, **kwargs)
        assert result.service is rig.service
        entered.set()
        await release.wait()
        return result

    monkeypatch.setattr(rig.service, "hook_configuration", held_handoff)
    rig.release.set()
    task = asyncio.create_task(
        rig.runtime.prepare_hooks_v2(rig.session.id, configuration=configuration)
    )
    rig.tasks.append(task)
    try:
        await until(entered.is_set)
        assert opaque_busy(rig.runtime)
        assert rig.runtime.execution_capacity.snapshot().tool_workers == 1
        assert rig.service._thread.is_alive()
    finally:
        release.set()
    assert await task is None
    assert not opaque_busy(rig.runtime)
    assert rig.service._thread.is_alive(), (
        "finite admission must not retire plugin infrastructure"
    )


@pytest.mark.parametrize("close", ["runtime", "session"])
async def test_close_keeps_native_callback_and_storage_through_repeated_cancel(
    preparation,
    close,
):
    rig = preparation
    configuration = configuration_for(rig)
    task = asyncio.create_task(
        rig.runtime.prepare_hooks_v2(rig.session.id, configuration=configuration)
    )
    rig.tasks.append(task)
    await until(rig.entered.is_set)
    dispose = asyncio.create_task(
        rig.runtime.dispose(timeout_seconds=0)
        if close == "runtime"
        else rig.runtime.close_session(
            rig.session.id,
            expected_revision=rig.controller.lifecycle_impact(
                session_id=rig.session.id
            ).revision,
            timeout_seconds=0,
        )
    )
    rig.tasks.append(dispose)
    await until(
        lambda: (
            rig.runtime.execution_capacity.snapshot().closed
            if close == "runtime"
            else rig.session.id in rig.runtime._admission_fenced_sessions
        )
    )
    for _ in range(2):
        dispose.cancel()
        await asyncio.sleep(0.03)
        assert not dispose.done()
        assert opaque_busy(rig.runtime)
        assert rig.runtime._preparation_reads
        assert rig.service._thread.is_alive()
    with pytest.raises(RuntimeError):
        await rig.runtime.prepare_hooks_v2(rig.session.id, configuration=configuration)
    rig.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(asyncio.CancelledError):
        await dispose
    assert not rig.runtime._preparation_reads
    assert len(rig.owners) == 1
    assert not opaque_busy(rig.runtime)
    if close == "session":
        assert rig.session.id not in rig.store._sessions


@pytest.mark.parametrize("resource", ["capacity", "activity"])
async def test_first_use_original_resource_replacement_refuses_before_plugin_worker(
    preparation, monkeypatch, resource
):
    rig = preparation
    capacity = rig.runtime.execution_capacity
    activity = rig.runtime.worktree_activity
    permissions = rig.runtime.ensure_hook_permissions()
    original = permissions.v2_configuration
    entered, release = threading.Event(), threading.Event()

    def held_review():
        result = original()
        entered.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(permissions, "v2_configuration", held_review)
    task = asyncio.create_task(
        rig.controller.submit_draft("hello", session_id=rig.session.id)
    )
    rig.tasks.append(task)
    try:
        await until(entered.is_set)
        if resource == "capacity":
            rig.runtime._execution_capacity = RuntimeCapacity()
        else:
            rig.runtime._worktree_activity = WorktreeActivity()
    finally:
        release.set()
    # The first hook read is now the ordinary tree's own maximum capture
    # (11d71e5db5). The tree pins the runtime's resources when it is built,
    # so the replacement refuses the send there, raised as the tree's other
    # source changes are.
    with pytest.raises(RuntimeError, match="original ordinary turn source changed"):
        await task
    assert not rig.entered.is_set()
    assert capacity.snapshot().tool_workers == 0
    with activity.prelaunch(footprint=WorktreeFootprint(opaque=True)) as claim:
        assert claim is not None


@pytest.mark.parametrize("manual", [False, True])
async def test_only_original_manual_submission_can_use_reserved_capacity(
    preparation, manual
):
    rig = preparation
    rig.runtime._execution_capacity = RuntimeCapacity(
        max_tool_workers=1, reserved_manual_tool_workers=1
    )
    if manual:
        rig.release.set()
        assert (
            await rig.controller.submit_draft("hello", session_id=rig.session.id)
        ).accepted
        assert rig.owners[0].origin is WorkOrigin.MANUAL
    else:
        with pytest.raises(RuntimeError):
            # A caller-written initiator label cannot select manual capacity.
            await rig.runtime.prepare_hooks_v2(
                rig.session.id, initiator="manual", configuration=configuration_for(rig)
            )
        assert not rig.entered.is_set()
    assert rig.runtime.execution_capacity.snapshot().tool_workers == 0


async def test_activity_busy_is_original_visible_submission_refusal(preparation):
    rig = preparation
    with rig.runtime.worktree_activity.prelaunch(
        footprint=WorktreeFootprint(opaque=True)
    ) as claim:
        assert claim is not None
        result = await rig.controller.submit_draft("hello", session_id=rig.session.id)
    assert not result.accepted
    assert not rig.entered.is_set()
    assert not rig.gateway.payloads
    assert not opaque_busy(rig.runtime)


async def test_no_plugin_rows_leave_native_resources_cold(preparation):
    rig = preparation
    configuration = replace(configuration_for(rig), skill_context_maximum={})
    assert (
        await rig.runtime.prepare_hooks_v2(rig.session.id, configuration=configuration)
        is None
    )
    assert rig.runtime._execution_capacity is None
    assert rig.runtime._worktree_activity is None
    assert not rig.entered.is_set()
    assert not rig.runtime._preparation_reads


async def test_unqualified_ordinary_preparation_uses_existing_path(
    preparation, monkeypatch
):
    from tldw_chatbook.Utils import platform_files

    rig = preparation
    configuration = configuration_for(rig)
    await rig.runtime.dispose()
    monkeypatch.setattr(
        platform_files, "supports_native_process_groups", lambda: False
    )
    runtime = ConsoleRuntime(bound_app(rig.controller))
    runtime.set_chat_store(rig.store)
    # Keep the original live controller for source checks; the preceding dispose
    # sealed it, so this compatibility probe uses the real standalone service.
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    controller = ConsoleChatController(
        store=rig.store, provider_gateway=rig.gateway, skills_service=rig.skills
    )
    bind_app(controller, bound_app(rig.controller))
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    rig.release.set()
    try:
        assert (
            await runtime.prepare_hooks_v2(rig.session.id, configuration=configuration)
            is None
        )
        assert rig.entered.is_set()
        assert all(owner is None for owner in rig.owners)
        assert runtime._execution_capacity is None
        assert runtime._worktree_activity is None
    finally:
        await runtime.dispose()


@pytest.mark.parametrize(
    "changed",
    [
        "revoke",
        "permission",
        "service",
        "maximum",
        "cancel",
        "infrastructure",
        "issuer",
        "snapshot",
    ],
)
async def test_change_during_native_reserve_cannot_enqueue_plugin_admission(
    preparation, monkeypatch, changed
):
    from types import SimpleNamespace

    from tldw_chatbook.Plugins.revocation import RevocationTarget

    rig = preparation
    original = ExecutionOwner.reserve_tool
    entered, release = threading.Event(), threading.Event()

    def held_reserve(owner):
        operation = original(owner)
        assert rig.runtime._run_hooks_lock.acquire(blocking=False)
        rig.runtime._run_hooks_lock.release()
        assert rig.service._lock.acquire(blocking=False)
        rig.service._lock.release()
        entered.set()
        assert release.wait(5)
        return operation

    monkeypatch.setattr(ExecutionOwner, "reserve_tool", held_reserve)
    configured = configuration_for(rig)
    maximum = dict(configured.skill_context_maximum)
    configuration = SimpleNamespace(skill_context_maximum=maximum)
    task = asyncio.create_task(
        rig.runtime.prepare_hooks_v2(rig.session.id, configuration=configuration)
    )
    rig.tasks.append(task)
    old_service = rig.local.plugin_service
    old_owner = rig.service._coordinator.owner
    old_issuer = rig.runtime._native_plugin_hook_preparation
    old_snapshots = rig.service._snapshots
    try:
        await until(entered.is_set)
        if changed == "revoke":
            identity = maximum["available_skills"][0]["plugin_installation_id"]
            request = rig.service.begin_disable(
                RevocationTarget(identity, "workspace-a", False)
            )
            await rig.service.finish_revocation(request)
        elif changed == "permission":
            _save_hooks(
                rig.runtime.ensure_hook_permissions()._published.config.config_path,
                {"enabled": False},
            )
            await asyncio.to_thread(
                rig.runtime.ensure_hook_permissions().v2_configuration
            )
        elif changed == "service":
            rig.local._plugin_service = object()
        elif changed == "maximum":
            maximum["available_skills"] = ()
        elif changed == "infrastructure":
            rig.service._coordinator.owner = object()
        elif changed == "issuer":
            rig.runtime._native_plugin_hook_preparation = None
        elif changed == "snapshot":
            rig.service._snapshots = dict(old_snapshots)
        else:
            task.cancel()
            await asyncio.sleep(0.02)
        release.set()
        rig.release.set()
        with pytest.raises((RuntimeError, PermissionError, asyncio.CancelledError)):
            await task
        assert not rig.entered.is_set(), (
            "changed source reached actual plugin admission"
        )
        assert not opaque_busy(rig.runtime)
        assert rig.runtime.execution_capacity.snapshot().tool_workers == 0
    finally:
        release.set()
        rig.local._plugin_service = old_service
        rig.service._coordinator.owner = old_owner
        rig.runtime._native_plugin_hook_preparation = old_issuer
        rig.service._snapshots = old_snapshots


async def test_original_operation_release_callback_return_keeps_claim_and_close_hold(
    preparation, monkeypatch
):
    rig = preparation
    original = OwnedOperation.finish
    entered, release = threading.Event(), threading.Event()

    def held_finish(operation):
        original(operation)
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(OwnedOperation, "finish", held_finish)
    rig.release.set()
    task = asyncio.create_task(
        rig.runtime.prepare_hooks_v2(
            rig.session.id, configuration=configuration_for(rig)
        )
    )
    rig.tasks.append(task)
    try:
        await until(entered.is_set)
        assert opaque_busy(rig.runtime)
        assert rig.runtime._preparation_reads
        assert rig.runtime.execution_capacity.snapshot().tool_workers == 0
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0.02)
            assert not task.done()
            assert opaque_busy(rig.runtime)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    assert not opaque_busy(rig.runtime)
    assert not rig.runtime._preparation_reads


async def test_cancelled_service_bridge_is_not_original_callback_return(preparation):
    rig = preparation
    task = asyncio.create_task(
        rig.runtime.prepare_hooks_v2(
            rig.session.id, configuration=configuration_for(rig)
        )
    )
    rig.tasks.append(task)
    await until(rig.entered.is_set)
    read = next(
        read for read in rig.runtime._preparation_reads if read._producer is not None
    )
    try:
        for _ in range(2):
            read._producer.cancel()
            await asyncio.sleep(0.03)
            assert not task.done(), (
                "service Future cancellation released a running callback"
            )
            assert opaque_busy(rig.runtime)
            assert rig.runtime.execution_capacity.snapshot().tool_workers == 1
    finally:
        rig.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not opaque_busy(rig.runtime)


async def test_original_host_check_cannot_accept_replaced_native_source(
    preparation, monkeypatch
):
    rig = preparation
    original = rig.runtime._require_hook_preparation_source
    original_native = rig.service.hook_configuration
    native_returned = asyncio.Event()
    replaced = []

    async def observed_native(maximum, **kwargs):
        result = await original_native(maximum, **kwargs)
        native_returned.set()
        return result

    monkeypatch.setattr(rig.service, "hook_configuration", observed_native)

    def replace_during_handoff(source):
        original(source)
        if not replaced and native_returned.is_set():
            replaced.append(rig.runtime._execution_capacity)
            rig.runtime._execution_capacity = RuntimeCapacity()

    monkeypatch.setattr(
        rig.runtime, "_require_hook_preparation_source", replace_during_handoff
    )
    rig.release.set()
    with pytest.raises(RuntimeError):
        await rig.runtime.prepare_hooks_v2(
            rig.session.id, configuration=configuration_for(rig)
        )
    assert len(replaced) == 1
    assert replaced[0].snapshot().tool_workers == 0
    assert not opaque_busy(rig.runtime)


async def test_blocked_installed_components_alone_create_no_preparation_effect(
    preparation,
):
    from tldw_chatbook.Plugins.revocation import RevocationTarget

    rig = preparation
    maximum = rig.service.capture_maximum("workspace-a")
    identity = maximum["available_skills"][0]["plugin_installation_id"]
    request = rig.service.begin_disable(
        RevocationTarget(identity, "workspace-a", False)
    )
    await rig.service.finish_revocation(request)
    configuration = configuration_for(rig)
    assert rig.service.list_components("workspace-a"), (
        "the installation must still exist"
    )
    assert not any(
        row.get("plugin_owned")
        for row in configuration.skill_context_maximum.get("available_skills", ())
    )
    assert (
        await rig.runtime.prepare_hooks_v2(rig.session.id, configuration=configuration)
        is None
    )
    assert not rig.entered.is_set()
    assert rig.runtime._execution_capacity is None
    assert rig.runtime._worktree_activity is None


async def install_stop_hook(rig, native_package):
    import json
    import sys

    member = "io.github.rmusser01.chatbook/hooks.json"
    package = native_package(extension={"version": 1, "hooks": member})
    (package / member).parent.mkdir(parents=True, exist_ok=True)
    (package / member).write_text(
        json.dumps(
            {
                "version": 2,
                "hooks": [
                    {
                        "id": "observe",
                        "event": "Stop",
                        "type": "command",
                        "effects": [],
                        "argv": [sys.executable, "-c", "pass"],
                    }
                ],
            }
        )
    )
    install = await rig.service.review_install(
        package, selection=("hook:observe",), workspace_id="workspace-a"
    )
    await rig.service.commit(install, install.operation_id)
    trust = await rig.service.review_trust(install.installation_id)
    await rig.service.commit(trust, trust.operation_id)
    enable = await rig.service.review_activation(
        install.installation_id, workspace_id="workspace-a", intent="enabled"
    )
    await rig.service.commit(enable, enable.operation_id)
    return install


@pytest.mark.parametrize("outcome", ["install", "revoke", "cancel"])
async def test_actual_engine_install_keeps_preparation_through_host_context_read(
    preparation, native_package, monkeypatch, outcome
):
    rig = preparation
    rig.release.set()
    install = await install_stop_hook(rig, native_package)
    entered, release = threading.Event(), threading.Event()
    original_key = rig.runtime._hooks_v2_context_key
    original_install = rig.runtime.ensure_hooks_v2
    installed = []

    def held_context(session_id):
        result = original_key(session_id)
        entered.set()
        assert release.wait(5)
        return result

    def actual_install(*args, **kwargs):
        assert opaque_busy(rig.runtime), "NativeHooks installation lost its custody"
        assert rig.runtime.execution_capacity.snapshot().tool_workers == 1
        result = original_install(*args, **kwargs)
        installed.append(result)
        return result

    monkeypatch.setattr(rig.runtime, "_hooks_v2_context_key", held_context)
    monkeypatch.setattr(rig.runtime, "ensure_hooks_v2", actual_install)
    # This direct preparation call uses the same submission map initialized by
    # prepare_submission_hooks; it deliberately stops before any model/Stop work.
    rig.controller._hooks_v2_submissions = {}
    task = asyncio.create_task(
        rig.runtime.prepare_hooks_v2(
            rig.session.id, configuration=configuration_for(rig)
        )
    )
    rig.tasks.append(task)
    try:
        await until(entered.is_set)
        assert opaque_busy(rig.runtime), "host context read escaped preparation custody"
        assert rig.runtime.execution_capacity.snapshot().tool_workers == 1
        assert not installed
        if outcome == "revoke":
            from tldw_chatbook.Plugins.revocation import RevocationTarget

            request = rig.service.begin_disable(
                RevocationTarget(install.installation_id, "workspace-a", False)
            )
            await rig.service.finish_revocation(request)
        elif outcome == "cancel":
            task.cancel()
            await asyncio.sleep(0.02)
            assert not task.done()
            assert opaque_busy(rig.runtime)
    finally:
        release.set()
    if outcome != "install":
        with pytest.raises((PermissionError, RuntimeError, asyncio.CancelledError)):
            await task
        assert not installed
        assert not opaque_busy(rig.runtime)
        return
    lifecycle = await task
    assert installed == [lifecycle.engine]
    assert installed[0].native_plugins.service is rig.service
    assert not opaque_busy(rig.runtime)


@pytest.mark.parametrize("changed", ["capacity", "activity", "session", "revision"])
async def test_source_change_during_actual_engine_publication_lock_wait(
    preparation, native_package, monkeypatch, changed
):
    import inspect
    import sys
    import time

    from tldw_chatbook.Chat.console_plugin_hook_preparation import _Preparation

    rig = preparation
    rig.release.set()
    install = await install_stop_hook(rig, native_package)
    rig.controller._hooks_v2_submissions = {}
    original = rig.runtime.ensure_hooks_v2
    lines, first = inspect.getsourcelines(original)
    lock_line = first + next(
        index
        for index, line in enumerate(lines)
        if "with self._run_hooks_lock:" in line
    )
    host_thread = threading.get_ident()
    armed, held = threading.Event(), threading.Event()
    observation = {}
    capacity = rig.runtime.execution_capacity
    activity = rig.runtime.worktree_activity
    workspace = rig.session.workspace_id
    revision = rig.service._published_revisions[install.installation_id]
    engines = dict(rig.runtime._hooks_v2_engines)
    configured = dict(rig.runtime._hooks_v2_configured)
    lifecycles = dict(rig.runtime._hooks_v2_lifecycles)
    budget = rig.runtime._hooks_v2_budget_owner
    check = _Preparation.check

    def external_check(request, service):
        assert not rig.runtime._run_hooks_lock._is_owned(), (
            "external source validation ran under publication lock"
        )
        return check(request, service)

    monkeypatch.setattr(_Preparation, "check", external_check)

    def contender():
        try:
            assert armed.wait(10)
            with rig.runtime._run_hooks_lock:
                held.set()
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    frame = sys._current_frames()[host_thread]
                    if (
                        frame.f_code.co_name == "ensure_hooks_v2"
                        and frame.f_lineno == lock_line
                    ):
                        observation["actual_lock_wait"] = lock_line
                        observation["tool_workers"] = capacity.snapshot().tool_workers
                        if changed == "capacity":
                            rig.runtime._execution_capacity = RuntimeCapacity()
                        elif changed == "activity":
                            rig.runtime._worktree_activity = WorktreeActivity()
                        elif changed == "session":
                            rig.session.workspace_id = "replaced"
                        else:
                            rig.service._published_revisions[
                                install.installation_id
                            ] = "replaced"
                        return
                    time.sleep(0.001)
                raise AssertionError(
                    "actual engine publication lock wait not witnessed"
                )
        except BaseException as error:  # noqa: BLE001 - relay contender failure.
            observation["error"] = error
            held.set()

    thread = threading.Thread(target=contender, daemon=True)
    thread.start()

    def contested_install(*args, **kwargs):
        armed.set()
        assert held.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(rig.runtime, "ensure_hooks_v2", contested_install)
    try:
        with pytest.raises((RuntimeError, PermissionError)):
            await rig.runtime.prepare_hooks_v2(
                rig.session.id, configuration=configuration_for(rig)
            )
        thread.join(5)
        assert not thread.is_alive()
        assert "error" not in observation, observation
        assert observation["actual_lock_wait"] == lock_line
        assert observation["tool_workers"] == 1
        assert rig.runtime._hooks_v2_engines == engines, "stale engine published"
        assert rig.runtime._hooks_v2_configured == configured, (
            "stale signature published"
        )
        assert rig.runtime._hooks_v2_lifecycles == lifecycles
        assert rig.runtime._hooks_v2_budget_owner is budget
        assert capacity.snapshot().tool_workers == 0
        assert not rig.runtime._preparation_reads
        with activity.prelaunch(footprint=WorktreeFootprint(opaque=True)) as claim:
            assert claim is not None
    finally:
        armed.set()
        thread.join(6)
        rig.runtime._execution_capacity = capacity
        rig.runtime._worktree_activity = activity
        rig.session.workspace_id = workspace
        rig.service._published_revisions[install.installation_id] = revision


async def install_command_hook(rig, native_package, marker, *events, required=False):
    """Owned plugin command hooks that record each of their launches."""
    import json

    from Tests.hooks_v2_process_support import child_argv

    member = "io.github.rmusser01.chatbook/hooks.json"
    package = native_package(extension={"version": 1, "hooks": member})
    (package / member).parent.mkdir(parents=True, exist_ok=True)
    (package / member).write_text(
        json.dumps(
            {
                "version": 2,
                "hooks": [
                    {
                        "id": event.lower(),
                        "event": event,
                        "type": "command",
                        "required": required and event != "Stop",
                        "effects": [],
                        "argv": child_argv(
                            f"open({str(marker)!r}, 'a').write({event + ' '!r})"
                        ),
                    }
                    for event in events
                ],
            }
        )
    )
    install = await rig.service.review_install(
        package,
        selection=tuple(f"hook:{event.lower()}" for event in events),
        workspace_id="workspace-a",
    )
    await rig.service.commit(install, install.operation_id)
    trust = await rig.service.review_trust(install.installation_id)
    await rig.service.commit(trust, trust.operation_id)
    enable = await rig.service.review_activation(
        install.installation_id, workspace_id="workspace-a", intent="enabled"
    )
    await rig.service.commit(enable, enable.operation_id)


@asynccontextmanager
async def agent_turn_console(rig, tmp_path):
    """The real controller and runtime with the Console's agent bridge.

    The bridge's AgentRuns database is a file, as in the app, so the agent
    turn's admission holds sources a service-less observation does not.
    """
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge

    db = owned_agent_runs_db(tmp_path / "agent-runs.sqlite", client_id="plugin-admission")
    app = bound_app(rig.controller)
    # A second send reads its conversation's archive state.
    app.local_chat_conversation_service = ChatConversationService(
        rig.store.persistence.db
    )
    runtime = ConsoleRuntime(app=app)
    runtime.set_chat_store(rig.store)
    bind_runtime_app(rig.controller, runtime)
    runtime.set_chat_controller(rig.controller)
    try:
        bridge = ConsoleAgentBridge(
            agent_runs_db=db,
            store=rig.store,
            provider_gateway=rig.gateway,
            skills_service=rig.skills,
            get_hooks_v2=runtime.get_hooks_v2,
        )
        runtime.set_agent_bridge(bridge)
        rig.controller.update_agent_runtime(enabled=True, bridge=bridge)
        yield runtime
    finally:
        await runtime.dispose()
        db.close()


async def agent_turn_send(rig, tmp_path):
    async with agent_turn_console(rig, tmp_path):
        return await rig.controller.submit_draft("inspect", session_id=rig.session.id)


def record_check_errors(monkeypatch):
    from tldw_chatbook.Chat.console_plugin_hook_preparation import _Preparation

    errors, check = [], _Preparation.check

    def recorded(request, service):
        try:
            return check(request, service)
        except BaseException as error:
            errors.append((threading.get_ident(), str(error)))
            raise

    monkeypatch.setattr(_Preparation, "check", recorded)
    return errors


async def test_agent_turn_send_prepares_its_owned_plugin_hook(
    native_console, native_package, tmp_path, monkeypatch
):
    """TASK-45929: the agent admission the issuing task holds is not the hook's.

    Preparation's checks run on its admission worker thread, its callback task
    and the plugin worker; none of them shares the issuing task's identity.
    """
    rig = native_console
    marker = tmp_path / "session-start-ran"
    await install_command_hook(rig, native_package, marker, "SessionStart")
    errors = record_check_errors(monkeypatch)

    result = await agent_turn_send(rig, tmp_path)

    assert errors == []
    assert result.accepted, result.visible_copy
    assert result.visible_copy != "Required hook initialization failed."
    assert rig.gateway.payloads, "the provider was never reached"
    assert marker.read_text() == "SessionStart ", "the owned plugin hook never launched"


@pytest.mark.parametrize("site", ["admit", "invoke"])
async def test_agent_turn_send_refuses_a_source_changed_before_a_preparation_check(
    native_console, native_package, tmp_path, monkeypatch, site
):
    """A workspace database installed after capture still refuses the send.

    ``admit`` checks on its admission worker before it enters its own
    admission; ``invoke`` checks on the callback task inside its admission,
    after the changed source was observed and admitted with the rest.
    """
    from tldw_chatbook.Chat.console_plugin_hook_preparation import _Preparation
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Tools import workspace_file_roots
    from tldw_chatbook.Workspaces.registry_service import (
        LocalWorkspaceRegistryService,
    )

    rig = native_console
    marker = tmp_path / "session-start-ran"
    await install_command_hook(rig, native_package, marker, "SessionStart")
    errors = record_check_errors(monkeypatch)
    other = WorkspaceDB(tmp_path / "other-workspaces.sqlite", client_id="test")
    original, changed = getattr(_Preparation, site), []

    def change():
        # The preparation captured its sources on the issuing task.
        changed.append(threading.get_ident())
        monkeypatch.setattr(
            workspace_file_roots,
            "_default_registry_instance",
            LocalWorkspaceRegistryService(other),
        )

    if site == "admit":

        def changed_site(request):
            change()
            return original(request)

    else:

        async def changed_site(request):
            change()
            return await original(request)

    monkeypatch.setattr(_Preparation, site, changed_site)
    try:
        result = await agent_turn_send(rig, tmp_path)
    finally:
        other.close()

    assert len(changed) == 1, "the preparation never reached the changed site"
    if site == "admit":
        assert changed[0] != threading.get_ident()  # the admission worker
    assert errors[:1] == [(changed[0], "Plugin hook activation source changed.")]
    assert not result.accepted
    assert result.visible_copy == "Required hook initialization failed."
    assert not rig.gateway.payloads
    assert not marker.exists()


#: Set only inside the wrapped preparation site whose admission must refuse.
_REFUSE_RECOVERY = ContextVar("refuse_preparation_recovery", default=False)


@pytest.mark.parametrize("site", ["admit", "invoke"])
async def test_agent_turn_send_refuses_when_recovery_refuses_the_preparation(
    native_console, native_package, tmp_path, monkeypatch, site
):
    """Each of the preparation's own admissions goes through recovery admission.

    ``admit`` runs on its admission worker and ``invoke`` on the callback task,
    on the loop thread the issuing task also uses. A ContextVar set inside the
    wrapped site, not the thread, selects which scopes refuse, so the agent
    turn's admission on the issuing task is untouched and the refusal is the
    preparation's own.
    """
    from contextlib import contextmanager

    from tldw_chatbook.Agents.activation import AgentActivationRequired
    from tldw_chatbook.Backup_Recovery import admission_runtime
    from tldw_chatbook.Chat.console_plugin_hook_preparation import _Preparation

    rig = native_console
    marker = tmp_path / "session-start-ran"
    await install_command_hook(rig, native_package, marker, "SessionStart")
    stock_scope = admission_runtime.execution_scope
    original = getattr(_Preparation, site)
    refused, raised = [], []

    @contextmanager
    def scope(owners, path=None, *, retained=None):
        if _REFUSE_RECOVERY.get():
            refused.append(path)
            yield False
            return
        with stock_scope(owners, path, retained=retained) as allowed:
            yield allowed

    if site == "admit":

        def refused_site(request):
            token = _REFUSE_RECOVERY.set(True)
            try:
                return original(request)
            except BaseException as error:
                raised.append(type(error))
                raise
            finally:
                _REFUSE_RECOVERY.reset(token)

    else:

        async def refused_site(request):
            token = _REFUSE_RECOVERY.set(True)
            try:
                return await original(request)
            except BaseException as error:
                raised.append(type(error))
                raise
            finally:
                _REFUSE_RECOVERY.reset(token)

    monkeypatch.setattr(admission_runtime, "execution_scope", scope)
    monkeypatch.setattr(_Preparation, site, refused_site)

    result = await agent_turn_send(rig, tmp_path)

    assert refused, f"{site} never asked recovery admission"
    assert raised == [AgentActivationRequired]
    assert not result.accepted
    assert result.visible_copy == "Required hook initialization failed."
    assert not rig.gateway.payloads
    assert not marker.exists()


async def accepted_turn(rig, runtime, draft):
    """Send as the composer does: only a queued chain settles its hook parent."""
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest

    turn = runtime.accept_turn(
        ConsoleTurnCustodyRequest(
            turn_id=str(uuid4()),
            session_id=rig.session.id,
            draft=draft,
            configuration=rig.controller.resolve_turn_configuration_snapshot(
                rig.session.id
            ),
        )
    )
    return await runtime.wait_for_turn(turn)


@pytest.mark.parametrize("stop", [False, True], ids=["prompt", "prompt-and-stop"])
async def test_later_sends_work_after_a_prompt_hook_settles_outside_its_turn(
    native_console, native_package, tmp_path, stop
):
    """TASK-49431: the settle holds no agent admission; the hook's capture did.

    The accepted UserPromptSubmit result is re-read after the turn's admission
    returned. Comparing that admission's sources with a service-less observation
    refused every settle, left the turn open and refused each later send. With
    no Stop handler the turn's empty Stop hold then re-entered a retired scope.
    """
    rig = native_console
    marker = tmp_path / "prompt-hook-ran"
    events = ("UserPromptSubmit", "Stop") if stop else ("UserPromptSubmit",)
    await install_command_hook(rig, native_package, marker, *events, required=True)
    async with agent_turn_console(rig, tmp_path) as runtime:
        for number in (1, 2, 3):
            result = await accepted_turn(rig, runtime, f"message {number}")
            assert result.accepted, (number, result.visible_copy)
            assert len(rig.gateway.payloads) == number, result.visible_copy
            assert marker.read_text() == "".join(f"{e} " for e in events) * number
            # A Stop handler's own release returns on an executor thread.
            await until(lambda: not runtime._ordinary_turns)


@pytest.mark.parametrize(
    "changes, stop",
    [
        (("workspaces", "agent_runs", "conversations", "app_workspaces"), False),
        (("agent_runs",), True),
    ],
    ids=["prompt", "prompt-and-stop"],
)
async def test_a_source_changed_before_the_prompt_hook_settles_is_refused(
    native_console, native_package, tmp_path, monkeypatch, changes, stop
):
    """A real change still refuses the settle; the turn closes and sends resume.

    A service-less observation sees ``workspaces``. Only the turn's own capture
    holds the others, which its retained agent source checks by identity. Each
    change is undone as the read returns, before the settle closes a Stop hold.
    """
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Tools import workspace_file_roots
    from tldw_chatbook.Workspaces.registry_service import (
        LocalWorkspaceRegistryService,
    )

    rig = native_console
    marker = tmp_path / "prompt-hook-ran"
    events = ("UserPromptSubmit", "Stop") if stop else ("UserPromptSubmit",)
    await install_command_hook(rig, native_package, marker, *events, required=True)
    other = WorkspaceDB(tmp_path / "other-workspaces.sqlite", client_id="test")
    async with agent_turn_console(rig, tmp_path) as runtime:
        coordinator = rig.controller.prompt_queue_coordinator
        settle, refusals = coordinator.settle_hook_parent, []
        owned = {
            "agent_runs": rig.controller._agent_bridge._db,
            "conversations": rig.store.persistence.db,
            "app_workspaces": rig.registry.db,
        }

        for changed in changes:

            async def changed_settle(session_id, scope, changed=changed):
                lifecycle = coordinator._chains[session_id].hook_parent[0]
                wait = lifecycle.wait

                async def changed_wait(scope):
                    with monkeypatch.context() as patch:
                        if changed == "workspaces":
                            patch.setattr(
                                workspace_file_roots,
                                "_default_registry_instance",
                                LocalWorkspaceRegistryService(other),
                            )
                        else:
                            patch.setattr(
                                owned[changed], "db_path", tmp_path / "other.sqlite"
                            )
                        try:
                            return await wait(scope)
                        except RuntimeError as error:
                            refusals.append(str(error))
                            raise

                with monkeypatch.context() as patch:
                    patch.setattr(lifecycle, "wait", changed_wait)
                    return await settle(session_id, scope)

            monkeypatch.setattr(coordinator, "settle_hook_parent", changed_settle)
            with pytest.raises(RuntimeError):
                await accepted_turn(rig, runtime, f"changed {changed}")
            await until(lambda: not runtime._ordinary_turns)

        assert refusals == [
            "Command event activation source changed."
            if changed == "workspaces"
            else "original agent storage source changed"
            for changed in changes
        ]
        monkeypatch.setattr(coordinator, "settle_hook_parent", settle)
        assert (await accepted_turn(rig, runtime, "unchanged")).accepted
        await until(lambda: not runtime._ordinary_turns)
        # A refused settle runs no Stop hook; the last turn runs both.
        assert marker.read_text() == "UserPromptSubmit " * len(changes) + "".join(
            f"{event} " for event in events
        )
    other.close()
