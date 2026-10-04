"""Captured preparation ownership hands off to fresh physical admission."""

from __future__ import annotations

import asyncio
import contextvars
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace

import pytest

from Tests.Agents.test_personal_context_purge_dispatch import canonical as _canonical
from Tests.Agents.test_personal_context_purge_dispatch import (
    installation as _installation,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    record_factory as _record_factory,
)
from Tests.Agents.test_personal_context_purge_dispatch import snapshot as _snapshot
from tldw_chatbook.Personal_Context import repository as repository_module
from tldw_chatbook.Personal_Context.context_service import (
    ProfileContextRequest,
    ProfileContextService,
)
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
from tldw_chatbook.Personal_Context.repository import physical_dispatch

canonical = _canonical
installation = _installation
record_factory = _record_factory
snapshot = _snapshot
pytestmark = pytest.mark.bootstrap_profile


async def wait_for_worker(event, task):
    while not event.is_set():
        if task.done():
            task.result()
            pytest.fail("physical admission ended before the held native boundary")
        await asyncio.sleep(0.01)


def test_plain_physical_call_does_not_acquire_canonical_admission(monkeypatch):
    calls = []

    def unavailable(*_args, **_kwargs):
        pytest.fail("context-free call acquired canonical admission")

    monkeypatch.setattr(
        repository_module.PersonalContextRepository, "dispatch", unavailable
    )

    async def call():
        async with physical_dispatch():
            calls.append(True)

    asyncio.run(call())
    assert calls == [True]


def test_generic_sync_dispatch_keeps_original_public_contract(canonical, snapshot):
    repository, _service, registry, _protector, _record = canonical
    with repository.dispatch_sync(snapshot.dispatch_reference) as admission:
        assert admission is None
        with (
            pytest.raises(ProfileLockedError),
            PersonalContextLifecycle(
                state_repository=registry.state_repository, timeout=0
            ).mutation(snapshot.dispatch_reference.owner),
        ):
            pytest.fail("generic synchronous dispatch lost its original lease")


@pytest.mark.parametrize("damage", ["untyped_context", "unknown_selection"])
def test_unknown_physical_source_refuses_before_fresh_native_acquisition(
    canonical, snapshot, monkeypatch, damage
):
    repository = canonical[0]
    reference = snapshot.dispatch_reference
    if damage == "unknown_selection":
        reference = replace(reference, policy=None, records=None)

    def unexpected(*_args, **_kwargs):
        pytest.fail("unknown physical authority reached native acquisition")

    monkeypatch.setattr(repository, "dispatch", unexpected)

    async def call():
        with pytest.raises(
            ProfileLockedError, match="canonical_dispatch_owner_invalid"
        ):
            async with physical_dispatch():
                pytest.fail("unknown source authorized HTTP")

    with repository.dispatch_sync(reference):
        if damage == "untyped_context":
            token = repository_module._CURRENT_SYNC_DISPATCH.set(object())
            try:
                asyncio.run(call())
            finally:
                repository_module._CURRENT_SYNC_DISPATCH.reset(token)
        else:
            asyncio.run(call())


def test_copied_preparation_context_refuses_after_original_scope_ends(
    canonical, snapshot, monkeypatch
):
    repository = canonical[0]
    with repository.dispatch_sync(snapshot.dispatch_reference):
        copied = contextvars.copy_context()

    def unexpected(*_args, **_kwargs):
        pytest.fail("dead copied context reached fresh canonical acquisition")

    monkeypatch.setattr(repository, "dispatch", unexpected)

    async def call():
        with pytest.raises(ProfileLockedError, match="canonical_dispatch_inactive"):
            async with physical_dispatch():
                pytest.fail("dead copied context authorized a physical call")

    copied.run(asyncio.run, call())


def test_foreign_process_preparation_context_cannot_admit_physical_call(
    canonical, snapshot, monkeypatch
):
    repository = canonical[0]

    async def call():
        with pytest.raises(ProfileLockedError, match="canonical_dispatch_inactive"):
            async with physical_dispatch():
                pytest.fail("foreign-process context authorized a physical call")

    with repository.dispatch_sync(snapshot.dispatch_reference):
        source = repository_module._CURRENT_SYNC_DISPATCH.get()
        assert source is not None
        monkeypatch.setattr(source, "pid", source.pid + 1)
        asyncio.run(call())


def test_each_physical_call_reacquires_original_reference_and_closes_creator_sql(
    canonical, snapshot, monkeypatch
):
    repository, _service, registry, _protector, _record = canonical
    original = snapshot.dispatch_reference
    saved_identity, saved_connect = (
        repository._assert_dispatch_identity,
        repository._connect,
    )
    local = threading.local()
    verified, loop_threads, acquired = [], [], []
    saved_lease = repository._lifecycle._dispatch_lease

    @contextmanager
    def observe_lease(*args, **kwargs):
        with saved_lease(*args, **kwargs):
            acquired.append(True)
            yield

    def connect(*args, **kwargs):
        connection = saved_connect(*args, **kwargs)
        local.connections.append(connection)
        return connection

    def identity(reference):
        local.connections = []
        saved_identity(reference)
        assert local.connections
        for connection in local.connections:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connection.execute("SELECT 1")
        verified.append((reference, threading.get_ident()))

    monkeypatch.setattr(repository._lifecycle, "_dispatch_lease", observe_lease)
    monkeypatch.setattr(repository, "_connect", connect)
    monkeypatch.setattr(repository, "_assert_dispatch_identity", identity)

    async def call():
        loop_threads.append(threading.get_ident())
        for _ in range(2):
            async with physical_dispatch():
                assert verified[-1][0] is original
                assert verified[-1][1] != threading.get_ident()
                with (
                    pytest.raises(ProfileLockedError),
                    PersonalContextLifecycle(
                        state_repository=registry.state_repository, timeout=0
                    ).mutation(original.owner),
                ):
                    pytest.fail("physical call lost fresh read admission")
            with PersonalContextLifecycle(
                state_repository=registry.state_repository, timeout=0
            ).mutation(original.owner):
                pass

    with repository.dispatch_sync(original):
        asyncio.run(call())
    assert len(acquired) == 3
    assert len(verified) == 3
    assert all(reference is original for reference, _thread in verified)
    assert verified[0][1] == loop_threads[0]


@pytest.mark.parametrize(
    "cancel_at", ["initial_close", "fresh_identity", "fresh_timeout"]
)
def test_cancelled_handoff_settles_owned_native_work_before_releasing_scope(
    canonical, snapshot, monkeypatch, cancel_at
):
    repository, _service, registry, _protector, _record = canonical
    held, release, initial_closed, identity_finished = (
        threading.Event() for _ in range(4)
    )
    calls, verification_count, deadlines = [], [], []
    saved_initial = repository._lifecycle.dispatch_sync
    saved_identity = repository._assert_dispatch_identity

    @contextmanager
    def initial(*args, **kwargs):
        with saved_initial(*args, **kwargs):
            try:
                yield
            finally:
                if cancel_at == "initial_close":
                    held.set()
                    release.wait()
        initial_closed.set()

    def identity(reference):
        saved_identity(reference)
        verification_count.append(True)
        if cancel_at.startswith("fresh") and len(verification_count) == 2:
            held.set()
            release.wait()
            identity_finished.set()

    monkeypatch.setattr(repository._lifecycle, "dispatch_sync", initial)
    monkeypatch.setattr(repository, "_assert_dispatch_identity", identity)

    async def call():
        async with asyncio.timeout(None) as deadline:
            deadlines.append(deadline)
            async with physical_dispatch():
                calls.append(True)

    async def schedule():
        task = asyncio.create_task(call())
        try:
            await wait_for_worker(held, task)
            if cancel_at == "fresh_timeout":
                deadlines[0].reschedule(asyncio.get_running_loop().time())
                await asyncio.sleep(0)
                await asyncio.sleep(0)
            else:
                for _ in range(3):
                    task.cancel()
                    await asyncio.sleep(0)
            assert not task.done()
            with (
                pytest.raises(ProfileLockedError),
                PersonalContextLifecycle(
                    state_repository=registry.state_repository, timeout=0
                ).mutation(snapshot.dispatch_reference.owner),
            ):
                pytest.fail("cancelled native work lost its retained lease")
        finally:
            release.set()
            with pytest.raises(
                TimeoutError if cancel_at == "fresh_timeout" else asyncio.CancelledError
            ):
                await task

    try:
        with repository.dispatch_sync(snapshot.dispatch_reference):
            asyncio.run(schedule())
    finally:
        release.set()
    assert initial_closed.is_set()
    if cancel_at.startswith("fresh"):
        assert identity_finished.is_set()
    if cancel_at == "fresh_timeout":
        assert deadlines[0].expired()
    assert calls == []


def test_failed_preparation_retirement_cannot_authorize_a_retry(
    canonical, snapshot, monkeypatch
):
    repository = canonical[0]
    saved_initial = repository._lifecycle.dispatch_sync

    @contextmanager
    def initial(*args, **kwargs):
        with saved_initial(*args, **kwargs):
            yield
        raise RuntimeError("native retirement failed")

    monkeypatch.setattr(repository._lifecycle, "dispatch_sync", initial)

    async def call():
        with pytest.raises(RuntimeError, match="native retirement failed"):
            async with physical_dispatch():
                pytest.fail("failed retirement authorized physical admission")
        with pytest.raises(ProfileLockedError, match="canonical_dispatch_inactive"):
            async with physical_dispatch():
                pytest.fail("unknown retirement authorized a subsequent attempt")

    with repository.dispatch_sync(snapshot.dispatch_reference):
        asyncio.run(call())


def test_concurrent_original_preparation_scopes_keep_their_own_sources(
    canonical, snapshot, monkeypatch
):
    repository, service, registry, _protector, _record = canonical
    second = ProfileContextService(service).build_snapshot(
        ProfileContextRequest(current_user_text="question", available_input_tokens=0)
    )
    references = [snapshot.dispatch_reference, second.dispatch_reference]
    assert all(reference is not None for reference in references)
    assert references[0] is not references[1]
    assert references[0].records and references[1].records == ()
    origin = contextvars.ContextVar("physical_test_invocation")
    saved_identity = repository._assert_dispatch_identity
    verified, entered, release = (
        [],
        [threading.Event(), threading.Event()],
        threading.Event(),
    )

    def identity(reference):
        invocation = origin.get()
        assert reference is references[invocation]
        saved_identity(reference)
        verified.append((invocation, reference))

    monkeypatch.setattr(repository, "_assert_dispatch_identity", identity)

    def invoke(index):
        async def call():
            async with physical_dispatch():
                owner = repository_module._CURRENT_SYNC_DISPATCH.get()
                assert owner.reference is references[index]
                entered[index].set()
                await asyncio.to_thread(release.wait)
            return index

        token = origin.set(index)
        try:
            with repository.dispatch_sync(references[index]):
                return asyncio.run(call())
        finally:
            origin.reset(token)

    with ThreadPoolExecutor(max_workers=2) as pool:
        work = [pool.submit(invoke, index) for index in range(2)]
        try:
            for event, future in zip(entered, work, strict=True):
                while not event.wait(0.01):
                    if future.done():
                        future.result()
                        pytest.fail("concurrent call ended before physical admission")
            assert repository_module._CURRENT_SYNC_DISPATCH.get() is None
            before = len(verified)

            async def ordinary():
                async with physical_dispatch():
                    assert repository_module._CURRENT_SYNC_DISPATCH.get() is None
                    return "ordinary"

            assert asyncio.run(ordinary()) == "ordinary"
            assert len(verified) == before == 4
            with (
                pytest.raises(ProfileLockedError),
                PersonalContextLifecycle(
                    state_repository=registry.state_repository, timeout=0
                ).mutation(references[0].owner),
            ):
                pytest.fail("concurrent calls lost physical read admission")
        finally:
            release.set()
        assert [future.result() for future in work] == [0, 1]
    assert len(verified) == 4
    assert all(
        sum(
            invocation == index and reference is references[index]
            for invocation, reference in verified
        )
        == 2
        for index in range(2)
    )
