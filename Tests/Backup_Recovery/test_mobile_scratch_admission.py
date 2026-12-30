"""Which code may write to a chat's scratch folder during an agent run (PR 3345).

Two modes write a run log there: `bound` in a profile registered for recovery,
`ordinary` in one that is not. `controls` tries what must be refused, and work
that outlives the run that started it. It alters installed code and forks, so
each mode has its own process.
"""

import json
import os
from functools import partial
from pathlib import Path

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run

_SCRIPT = """
import sys
from Tests.Backup_Recovery.test_mobile_scratch_admission import native_writer_control
native_writer_control(sys.argv[1])
print("retired and reopened")  # the line _run looks for
"""

pytestmark = pytest.mark.skipif(os.name == "nt", reason="uses os.fork")


@pytest.mark.parametrize("mode", ["bound", "ordinary", "controls"])
def test_native_scratch_admission(tmp_path, mode):
    _run(tmp_path, mode, "native", script=_SCRIPT)


def native_writer_control(mode):
    from Tests import network_guard, real_profile_guard

    real_profile_guard.install()
    network_guard.install()
    selector = Path(os.environ["TLDW_CONFIG_PATH"])
    root = selector.parent.parent
    selector.write_text(
        f'[general]\nusers_name="scratch"\n[paths]\ndata_dir="{root / "data"}"\n'
    )
    selector.chmod(0o600)
    from tldw_chatbook.Backup_Recovery import bootstrap
    from tldw_chatbook.Backup_Recovery.control_records import (
        admission_authority,
        bind_profile,
    )

    if mode != "ordinary":
        control = bootstrap.default_bootstrap_root()
        authority = admission_authority(control)
        authority.register("scratch.profile", (selector.parent, root / "data"))
        bind_profile(control, selector, ("scratch.profile",), authority.control_root)
    from tldw_chatbook import config
    from tldw_chatbook.Agents import activation
    from tldw_chatbook.Agents.agent_service import AgentService
    from tldw_chatbook.Agents.run_log import MANIFEST_NAME, RunLogWriter
    from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
    from tldw_chatbook.Chat.console_execution_owner import ConsoleExecutionOwner
    from tldw_chatbook.Chat.console_scratch_space import ConsoleScratchSpaceManager
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

    runs_path = config.get_user_data_dir() / "agent_runs.db"
    selected_before = selector.read_bytes()
    manager = ConsoleScratchSpaceManager(temp_parent=root)
    snapshot = manager.snapshot("native-scratch-control")
    writer = RunLogWriter(
        root=snapshot.root, access_scope=partial(manager.lease, snapshot)
    )
    database = lease = None
    try:
        lease = ConsoleExecutionOwner.acquire(runs_path)
        database = AgentRunsDB(
            runs_path, "native-scratch-control", execution_owner=lease
        )
        service = AgentService(database, ToolCatalogRegistry(), run_log_writer=writer)
        assert activation._explicit_writer_root(service) == snapshot.root
        with activation.execution(
            service, sources=(("agents.history", snapshot.root),)
        ):
            state = activation._guard.context.get()
            _bootstrap, names = state.leases[selector].execution_context(selector)
            assert names == (
                ("bootstrap.unbound",) if mode == "ordinary" else ("scratch.profile",)
            )
            writer.bind("native-scratch-run")
            assert writer.is_active and writer.log_dir.is_relative_to(snapshot.root)
            assert (
                writer.append(
                    run_id="native-scratch-run",
                    kind="primary",
                    type="model",
                    content="private native log",
                )
                == 1
            )
            writer.write_manifest({"scope": "native-control"})
            if mode != "controls":
                writer.close()
            assert (writer.log_dir / MANIFEST_NAME).is_file()
            assert (
                b"private native log"
                in next(writer.log_dir.glob("logs.*.txt")).read_bytes()
            )
        if mode == "controls":
            _native_controls(service, manager, snapshot, writer)
            with activation.execution(service):
                writer.close()
    finally:
        if database is not None:
            database.close()
        if lease is not None:
            lease.close()
        assert manager.dispose(30)
    assert not snapshot.root.exists()
    assert selector.read_bytes() == selected_before
    assert not real_profile_guard.take_violations()
    assert not network_guard.blocked_attempts()


def _native_controls(service, manager, snapshot, writer):
    """Real native worker admission; fixed callback/custody negative controls."""
    import asyncio
    import contextvars
    import signal
    import threading
    import time
    from contextlib import nullcontext
    from dataclasses import replace

    from tldw_chatbook.Agents import activation, scratch_admission
    from tldw_chatbook.Agents.agent_models import ToolResult
    from tldw_chatbook.Agents.agent_service import AgentService, _call_with_timeout
    from tldw_chatbook.Agents.run_log import RunLogWriter
    from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
    from tldw_chatbook.Chat.console_scratch_space import (
        ConsoleScratchSpaceManager,
        ConsoleScratchSpaceUnavailable,
    )

    def refused(callback):
        with pytest.raises(
            activation.AgentActivationRequired, match="^agent_activation_required$"
        ):
            callback()

    def enter(candidate):
        with activation.execution(candidate):
            raise AssertionError("refused entry yielded")

    check_prepared = scratch_admission.check_prepared_scratch
    session_id = "native-scratch-control"
    with manager.lease(snapshot):
        refused(lambda: check_prepared(manager, snapshot, session_id))
    with activation.execution():
        refused(lambda: check_prepared(manager, snapshot, session_id))
        with manager.lease(snapshot):
            check_prepared(manager, snapshot, session_id)
            refused(lambda: check_prepared(manager, replace(snapshot), session_id))
            refused(lambda: check_prepared(manager, snapshot, "other-session"))

    for access in (nullcontext, partial(manager.lease, replace(snapshot))):
        other = RunLogWriter(root=snapshot.root, access_scope=access)
        other_service = AgentService(
            service.db, ToolCatalogRegistry(), run_log_writer=other
        )
        # Harmless service entry has no scratch source until bind. The actual
        # writer effect must still take the unchanged ordinary storage path.
        before_files = {
            path.relative_to(snapshot.root): path.read_bytes()
            for path in snapshot.root.rglob("*")
            if path.is_file()
        }
        with activation.execution(other_service):
            other.bind("refused-custom-writer")
            assert other._bind_attempted and not other.is_active
            assert (
                other.append(
                    run_id="refused-custom-writer",
                    kind="primary",
                    type="model",
                    content="must not persist",
                )
                is None
            )
        assert other.log_dir is None
        assert before_files == {
            path.relative_to(snapshot.root): path.read_bytes()
            for path in snapshot.root.rglob("*")
            if path.is_file()
        }

    # An already active outer lease must not mask a modified contextmanager cell.
    wrapper = ConsoleScratchSpaceManager.lease
    cell = next(
        cell
        for cell in wrapper.__closure__
        if cell.cell_contents is wrapper.__wrapped__
    )
    original = cell.cell_contents

    def unchecked(*_args):
        yield snapshot.root

    with manager.lease(snapshot):
        try:
            cell.cell_contents = unchecked
            refused(lambda: enter(service))
        finally:
            cell.cell_contents = original
    kw = RunLogWriter._write_bytes.__kwdefaults__
    assert kw and "sync" in kw
    old = kw["sync"]
    try:
        kw["sync"] = not old
        refused(lambda: enter(service))
    finally:
        kw["sync"] = old

    errors = []
    with activation.execution(service):
        with (
            pytest.raises(activation.AgentActivationRequired),
            scratch_admission.writer_storage(
                writer, snapshot.root / "not-a-native-log"
            ),
        ):
            raise AssertionError("arbitrary scratch path admitted")
        copied = contextvars.copy_context()

        def foreign():
            try:
                enter(service)
            except BaseException as error:  # noqa: BLE001 -- preserve the actual foreign-thread failure
                errors.append(error)

        thread = threading.Thread(target=lambda: copied.run(foreign))
        thread.start()
        thread.join(30)
        assert not thread.is_alive()
    assert len(errors) == 1 and type(errors[0]) is activation.AgentActivationRequired

    # Actual native tool timeout worker: cancel only the waiter, then prove the
    # entered worker owns its own real leases and can finish after parent exit.
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    threads, worker_frames = [], []

    def effect():
        threads.append(threading.current_thread())
        worker_frames.append(scratch_admission._current.get())
        entered.set()
        assert release.wait(60)
        with activation.execution(service):
            assert (
                writer.append(
                    run_id="native-scratch-run",
                    kind="primary",
                    type="model",
                    content="after cancelled waiter",
                )
                is not None
            )
        finished.set()
        return ToolResult(ok=True, content="done")

    try:
        with activation.execution(service):
            parent_frame = scratch_admission._current.get()
            result = _call_with_timeout(
                effect,
                30,
                "scratch-control",
                should_cancel=entered.is_set,
                execution_owner=service,
            )
            assert (
                entered.is_set()
                and not result.ok
                and result.dispatch_state == "uncertain"
            )
        assert not parent_frame.live and worker_frames[0] is not parent_frame
        assert worker_frames[0].live
        with manager._condition:
            assert manager._matching_record_locked(snapshot).leases > 0
    finally:
        release.set()
        for thread in threads:
            thread.join(30)
            assert not thread.is_alive()
    assert finished.is_set() and not worker_frames[0].live

    async def async_controls():
        entered, release = asyncio.Event(), asyncio.Event()
        frames = []
        with activation.execution(service):
            parent = scratch_admission._current.get()

            async def copied_task():
                refused(lambda: enter(service))

            await asyncio.create_task(copied_task())

            @activation.async_worker_guard(service)
            async def actual_worker():
                frames.append(scratch_admission._current.get())
                entered.set()
                await release.wait()
                with activation.execution(service):
                    assert (
                        writer.append(
                            run_id="native-scratch-run",
                            kind="primary",
                            type="model",
                            content="after async parent exit",
                        )
                        is not None
                    )

            task = asyncio.create_task(actual_worker())
            await asyncio.wait_for(entered.wait(), 30)
        try:
            assert not parent.live and frames[0] is not parent and frames[0].live
        finally:
            release.set()
            await asyncio.wait_for(task, 30)
        assert not frames[0].live

    asyncio.run(async_controls())

    # Fork while another thread owns the actual manager lock. Every child
    # lifecycle must refuse BEFORE that inherited lock, without parent deletion.
    held, unlock = threading.Event(), threading.Event()

    def hold_lock():
        with manager._condition:
            held.set()
            assert unlock.wait(60)

    holder = threading.Thread(target=hold_lock)
    holder.start()
    assert held.wait(30)
    read_fd, write_fd = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(read_fd)
        try:
            outcomes = []
            calls = (
                lambda: manager.snapshot("fork-child"),
                lambda: manager.lease(snapshot).__enter__(),
                lambda: manager.is_live(snapshot),
                lambda: manager.close("native-scratch-control"),
                manager.tombstone_all,
                lambda: manager.wait_for_cleanup(0.01),
                manager.dispose,
            )
            for call in calls:
                try:
                    call()
                except ConsoleScratchSpaceUnavailable:
                    outcomes.append("refused")
                else:
                    outcomes.append("unexpected")
            try:
                enter(service)
            except activation.AgentActivationRequired:
                outcomes.append("agent_refused")
            os.write(write_fd, json.dumps(outcomes).encode())
            os._exit(0)
        except BaseException as error:  # noqa: BLE001 -- child must report then exit, never run parent teardown
            os.write(
                write_fd,
                json.dumps(
                    {
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "completed_calls": outcomes,
                    }
                ).encode(),
            )
            os._exit(3)
    os.close(write_fd)
    status = None
    try:
        until = time.monotonic() + 30
        while time.monotonic() < until:
            observed, code = os.waitpid(child, os.WNOHANG)
            if observed:
                status = code
                break
            time.sleep(0.02)
        if status is None:
            os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)
            raise AssertionError("fork child blocked on inherited manager lock")
        outcomes = json.loads(os.read(read_fd, 4096))
        assert status == 0, outcomes
        assert outcomes == ["refused"] * 7 + ["agent_refused"], outcomes
    finally:
        os.close(read_fd)
        unlock.set()
        holder.join(30)
        assert not holder.is_alive()
    assert manager.is_live(snapshot) and snapshot.root.exists()

    stale = manager.snapshot("stale-control")
    stale_writer = RunLogWriter(
        root=stale.root, access_scope=partial(manager.lease, stale)
    )
    stale_service = AgentService(
        service.db, ToolCatalogRegistry(), run_log_writer=stale_writer
    )
    with manager.lease(stale):  # or the clean-up may forget the folder first
        manager.close("stale-control")
        refused(lambda: enter(stale_service))
