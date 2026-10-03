"""A genuine lifecycle dispatch lease must outlive provider work."""

from __future__ import annotations

import asyncio
import os
import selectors
import signal
import subprocess  # nosec B404 - fixed native-process locking fixtures, no shell
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace

import pytest

from Tests.Personal_Context.test_purge_lifecycle import (
    admit,
    lifecycle,
)
from Tests.Personal_Context.test_purge_lifecycle import (
    control as _control,
)
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError

control = _control


@pytest.mark.parametrize("generation", [True, -1, 1.5, "1"])
def test_invalid_generation_never_enters_dispatch(control, generation):
    store, _custody, value, _keys = control
    with (
        pytest.raises(ProfileLockedError),
        lifecycle(store).dispatch_sync(
            value.receipt.binding.owner, generation=generation
        ),
    ):
        pytest.fail("invalid dispatch generation admitted")


@pytest.mark.parametrize("terminal", [False, True])
def test_committed_purge_refuses_dispatch_before_body(control, terminal):
    store, custody, value, _keys = control
    value = admit(control, complete=terminal)
    if terminal:
        for phase in (
            "canonical_removed",
            "drafts_removed",
            "sync_removed",
            "keys_removed",
            "acknowledged",
        ):
            previous = value.phase
            value = replace(
                value,
                phase=phase,
                custody_targets=tuple(
                    replace(target, deleted=True) for target in value.custody_targets
                ),
            )
            store.advance_personal_context_purge(
                receipt=value.receipt,
                expected_phase=previous,
                phase=phase,
                sealed_journal=custody.seal(value),
            )
    with (
        pytest.raises(ProfileLockedError),
        lifecycle(store).dispatch_sync(value.receipt.binding.owner, generation=0),
    ):
        pytest.fail("fenced dispatch admitted")


@pytest.mark.asyncio
async def test_async_failed_control_admission_preserves_domain_error(control):
    store, _custody, value, _keys = control
    admit(control)
    with pytest.raises(ProfileLockedError):
        async with lifecycle(store).dispatch(value.receipt.binding.owner, generation=0):
            pytest.fail("async fenced dispatch admitted")


@pytest.mark.asyncio
async def test_control_recheck_uses_actual_async_reader_without_upgrade(control):
    store, _custody, value, _keys = control
    guard, owner = lifecycle(store, timeout=0), value.receipt.binding.owner
    async with guard.dispatch(owner, generation=0):
        assert guard.committed_records(owner) == ()


@pytest.mark.parametrize("damage", ["missing_registry", "missing_custody", "memory"])
def test_unavailable_control_proof_refuses_dispatch_without_repair(control, damage):
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

    store, custody, value, _keys = control
    path = store.db_path
    if damage == "missing_registry":
        path.unlink()
    elif damage == "missing_custody":
        store._purge_receipt_protector = None
    else:
        store = SyncStateRepository(":memory:", purge_receipt_protector=custody)
    with (
        pytest.raises(ProfileLockedError),
        lifecycle(store).dispatch_sync(value.receipt.binding.owner, generation=0),
    ):
        pytest.fail("unavailable control proof admitted dispatch")
    if damage == "missing_registry":
        assert not path.exists()


def test_waiting_writer_drains_existing_reader_without_deadlock(control):
    store, _custody, value, _keys = control
    owner = value.receipt.binding.owner
    attempting, entered = threading.Event(), threading.Event()

    def writer():
        attempting.set()
        with lifecycle(store, timeout=2).mutation(owner):
            entered.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with lifecycle(store).dispatch_sync(owner, generation=0):
            work = pool.submit(writer)
            assert attempting.wait(2)
            assert not entered.wait(0.05)
        work.result(timeout=3)
    assert entered.is_set()


def test_dispatch_body_retains_no_control_sql_transaction(control, monkeypatch):
    store, _custody, value, _keys = control
    saved, active = store._purge_discovery_transaction, []

    @contextmanager
    def observed(*args, **kwargs):
        with saved(*args, **kwargs) as connection:
            active.append(connection)
            try:
                yield connection
            finally:
                active.pop()

    monkeypatch.setattr(store, "_purge_discovery_transaction", observed)
    with lifecycle(store).dispatch_sync(value.receipt.binding.owner, generation=0):
        assert not active


def test_dispatch_never_upgrades_or_borrows_exclusive_mutation(control):
    store, _custody, value, _keys = control
    owner, guard = value.receipt.binding.owner, lifecycle(store, timeout=0)
    with (
        guard.dispatch_sync(owner, generation=0),
        pytest.raises(ProfileLockedError),
        guard.mutation(owner),
    ):
        pytest.fail("dispatch upgraded to mutation")
    with (
        guard.mutation(owner),
        pytest.raises(ProfileLockedError),
        guard.dispatch_sync(owner, generation=0),
    ):
        pytest.fail("dispatch borrowed exclusive network lifetime")


def test_sync_dispatch_blocks_exclusive_mutation_until_body_exits(control):
    store, _custody, value, _keys = control
    owner = value.receipt.binding.owner
    reader, writer = lifecycle(store), lifecycle(store, timeout=0)

    def blocked():
        with pytest.raises(ProfileLockedError), writer.mutation(owner):
            pytest.fail("exclusive mutation entered an admitted dispatch")

    with (
        reader.dispatch_sync(owner, generation=0),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        pool.submit(blocked).result(timeout=3)
    with writer.mutation(owner):
        pass


@pytest.mark.asyncio
async def test_async_dispatch_blocks_exclusive_mutation_until_body_exits(control):
    store, _custody, value, _keys = control
    owner = value.receipt.binding.owner
    reader, writer = lifecycle(store), lifecycle(store, timeout=0)

    def blocked():
        with pytest.raises(ProfileLockedError), writer.mutation(owner):
            pytest.fail("exclusive mutation entered an admitted dispatch")

    async with reader.dispatch(owner, generation=0):
        await asyncio.to_thread(blocked)
    with writer.mutation(owner):
        pass


@pytest.mark.asyncio
async def test_concurrent_async_readers_are_shared_and_drain_before_writer(control):
    store, _custody, value, _keys = control
    owner = value.receipt.binding.owner
    ready, release = asyncio.Queue(), asyncio.Event()

    async def reader():
        async with lifecycle(store).dispatch(owner, generation=0):
            await ready.put(True)
            await release.wait()

    tasks = [asyncio.create_task(reader()) for _ in range(2)]
    try:
        for _ in tasks:
            await asyncio.wait_for(ready.get(), timeout=3)
        with (
            pytest.raises(ProfileLockedError),
            lifecycle(store, timeout=0).mutation(owner),
        ):
            pytest.fail("writer entered while readers were active")
    finally:
        release.set()
        await asyncio.gather(*tasks)
    with lifecycle(store, timeout=0).mutation(owner):
        pass


@pytest.mark.asyncio
async def test_cancelled_body_releases_native_lease(control):
    store, _custody, value, _keys = control
    owner, entered = value.receipt.binding.owner, asyncio.Event()

    async def reader():
        async with lifecycle(store).dispatch(owner, generation=0):
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(reader())
    await asyncio.wait_for(entered.wait(), timeout=3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with lifecycle(store, timeout=0).mutation(owner):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True])
async def test_cancelled_acquisition_is_settled_without_entering_body(
    control, monkeypatch, shutdown
):
    store, _custody, value, _keys = control
    owner, guard = value.receipt.binding.owner, lifecycle(store, timeout=2)
    entered, release, acquiring = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    saved = guard._acquire_os_lock
    body = []

    def observed(handle, deadline, *, shared=False):
        if shared:
            acquiring.set()
        return saved(handle, deadline, shared=shared)

    def writer():
        with lifecycle(store).mutation(owner):
            entered.set()
            assert release.wait(3)

    async def reader():
        async with guard.dispatch(owner, generation=0):
            body.append(True)

    monkeypatch.setattr(guard, "_acquire_os_lock", observed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        writer_work = pool.submit(writer)
        task = None
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            task = asyncio.create_task(reader())
            assert await asyncio.to_thread(acquiring.wait, 2)
            if shutdown:
                current = asyncio.current_task()
                for pending in asyncio.all_tasks():
                    if pending is not current:
                        pending.cancel()
            else:
                task.cancel()
        finally:
            release.set()
            await asyncio.to_thread(writer_work.result, 3)
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not body
    with lifecycle(store, timeout=0).mutation(owner):
        pass


def test_sync_body_error_releases_lease_and_preserves_error(control):
    store, _custody, value, _keys = control
    owner = value.receipt.binding.owner
    with (
        pytest.raises(ValueError, match="provider failure"),
        lifecycle(store).dispatch_sync(owner, generation=0),
    ):
        raise ValueError("provider failure")
    with lifecycle(store, timeout=0).mutation(owner):
        pass


@pytest.mark.asyncio
async def test_async_body_error_releases_lease_and_preserves_error(control):
    store, _custody, value, _keys = control
    owner = value.receipt.binding.owner
    with pytest.raises(ValueError, match="provider failure"):
        async with lifecycle(store).dispatch(owner, generation=0):
            raise ValueError("provider failure")
    with lifecycle(store, timeout=0).mutation(owner):
        pass


@pytest.mark.asyncio
async def test_repeated_cancellation_during_release_cannot_abandon_lock(
    control, monkeypatch
):
    store, _custody, value, _keys = control
    owner, guard = value.receipt.binding.owner, lifecycle(store)
    releasing, release = threading.Event(), threading.Event()
    saved = guard._locked_file

    @contextmanager
    def held(path, deadline, *, shared=False):
        with saved(path, deadline, shared=shared):
            yield
            if shared:
                releasing.set()
                assert release.wait(3)

    async def reader():
        async with guard.dispatch(owner, generation=0):
            pass

    monkeypatch.setattr(guard, "_locked_file", held)
    task = asyncio.create_task(reader())
    try:
        assert await asyncio.to_thread(releasing.wait, 2)
        task.cancel()
        with (
            pytest.raises(ProfileLockedError),
            lifecycle(store, timeout=0).mutation(owner),
        ):
            pytest.fail("cancelled release abandoned the native reader")
        task.cancel()
        assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    with lifecycle(store, timeout=0).mutation(owner):
        pass


@pytest.mark.asyncio
async def test_shutdown_cancellation_waits_for_actual_native_release(
    control, monkeypatch
):
    store, _custody, value, _keys = control
    owner, guard = value.receipt.binding.owner, lifecycle(store)
    releasing, release, settled = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    saved = guard._locked_file

    @contextmanager
    def held(path, deadline, *, shared=False):
        with saved(path, deadline, shared=shared):
            yield
            if shared:
                releasing.set()
                assert release.wait(3)
        settled.set()

    async def reader():
        async with guard.dispatch(owner, generation=0):
            pass

    monkeypatch.setattr(guard, "_locked_file", held)
    task = asyncio.create_task(reader())
    try:
        assert await asyncio.to_thread(releasing.wait, 2)
        current = asyncio.current_task()
        for pending in asyncio.all_tasks():
            if pending is not current:
                pending.cancel()
        await asyncio.to_thread(lambda: None)
        assert not task.done(), "caller finished before the native worker released"
    finally:
        release.set()
        assert await asyncio.to_thread(settled.wait, 2)
        with pytest.raises(asyncio.CancelledError):
            await task
    with lifecycle(store, timeout=0).mutation(owner):
        pass


@pytest.mark.asyncio
async def test_cancelled_acquisition_timeout_preserves_caller_cancellation(
    control, monkeypatch
):
    store, _custody, value, _keys = control
    owner, guard = value.receipt.binding.owner, lifecycle(store, timeout=0.1)
    entered, release, acquiring = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    saved = guard._acquire_os_lock

    def observed(handle, deadline, *, shared=False):
        if shared:
            acquiring.set()
        return saved(handle, deadline, shared=shared)

    def writer():
        with lifecycle(store).mutation(owner):
            entered.set()
            assert release.wait(3)

    async def reader():
        async with guard.dispatch(owner, generation=0):
            pytest.fail("cancelled contended dispatch entered")

    monkeypatch.setattr(guard, "_acquire_os_lock", observed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(writer)
        task = None
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            task = asyncio.create_task(reader())
            assert await asyncio.to_thread(acquiring.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()
            await asyncio.to_thread(work.result, 3)


@pytest.mark.parametrize(
    "mode",
    [
        "plain",
        pytest.param(
            "fork",
            marks=pytest.mark.skipif(
                not hasattr(os, "fork"), reason="native fork unavailable"
            ),
        ),
    ],
)
def test_native_child_reader_shares_and_blocks_parent_writer(control, mode):
    store, _custody, value, _keys = control
    owner = value.receipt.binding.owner
    script = """
import os, sys
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
from tldw_chatbook.Personal_Context.key_protector import InMemoryProfileKeyProtector
from tldw_chatbook.Personal_Context.purge_journal import PurgeReceiptProtector
from tldw_chatbook.Personal_Context.purge_models import PersonalContextOwner
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
keys = InMemoryProfileKeyProtector()
guard = PersonalContextLifecycle(state_repository=SyncStateRepository(
    sys.argv[1], purge_receipt_protector=PurgeReceiptProtector(keys)))
owner = PersonalContextOwner(sys.argv[2], sys.argv[3])
context = guard.dispatch_sync(owner, generation=0)
with context:
    if sys.argv[4] == 'fork':
        pid = os.fork()
        if pid == 0:
            try:
                context.__exit__(None, None, None)
            finally:
                os._exit(0)
        assert os.waitpid(pid, 0)[1] == 0
    assert keys.is_empty
    print('READY', flush=True)
    input()
"""
    with tempfile.TemporaryFile(mode="w+", dir=store.db_path.parent) as errors:
        child = subprocess.Popen(  # nosec B603 - fixed interpreter/script, fixture-owned paths
            [
                sys.executable,
                "-u",
                "-c",
                script,
                str(store.db_path),
                owner.canonical_db_path,
                owner.profile_id,
                mode,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            start_new_session=True,
        )
        try:
            with selectors.DefaultSelector() as ready:
                ready.register(child.stdout, selectors.EVENT_READ)
                if not ready.select(timeout=10):
                    errors.seek(0)
                    pytest.fail(
                        "child did not acquire its reader lease: "
                        + errors.read()[-6500:]
                    )
                marker = child.stdout.readline().strip()
                if marker != "READY":
                    errors.seek(0)
                    pytest.fail("child lease startup failed: " + errors.read()[-6500:])
            with lifecycle(store, timeout=0).dispatch_sync(owner, generation=0):
                pass
            with (
                pytest.raises(ProfileLockedError),
                lifecycle(store, timeout=0).mutation(owner),
            ):
                pytest.fail("exclusive mutation bypassed another process's reader")
            child.stdin.write("release\n")
            child.stdin.flush()
            child.communicate(timeout=10)
            errors.seek(0)
            assert child.returncode == 0, errors.read()[-2000:]
            with lifecycle(store, timeout=0).mutation(owner):
                pass
        finally:
            if os.name == "posix":
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            elif child.poll() is None:
                child.kill()
            child.communicate(timeout=10)
