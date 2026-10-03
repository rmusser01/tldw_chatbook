"""Genuine canonical ownership must survive capture and shared send admission."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import FrozenInstanceError, replace

import pytest

from Tests.Personal_Context.test_purge_bootstrap import commit_barrier
from Tests.Personal_Context.test_purge_canonical_admission import (
    canonical as _canonical,
)
from Tests.Personal_Context.test_purge_canonical_admission import (
    installation as _installation,
)
from tldw_chatbook.Personal_Context import purge_models
from tldw_chatbook.Personal_Context.context_service import (
    ProfileContextRequest,
    ProfileContextService,
    ProfileContextSnapshot,
)
from tldw_chatbook.Personal_Context.key_protector import (
    InMemoryProfileKeyProtector,
    ProfileLockedError,
)
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
from tldw_chatbook.Personal_Context.purge_models import PersonalContextOwner

canonical = _canonical
installation = _installation


def reference(repository):
    manifest = repository.get_manifest()
    return purge_models.PersonalContextDispatchReference(
        PersonalContextOwner(str(repository.db_path), manifest.profile_id),
        manifest.purge_generation,
    )


def test_dispatch_reference_rejects_untyped_owner():
    with pytest.raises(TypeError):
        purge_models.PersonalContextDispatchReference(None, 0)


def test_actual_snapshot_captures_authenticated_canonical_owner(canonical):
    repository, service, _registry, _protector, _record = canonical
    service.set_runtime_enabled(True)
    snapshot = ProfileContextService(service).build_snapshot(
        ProfileContextRequest(current_user_text="context", available_input_tokens=20000)
    )
    assert snapshot.serialized_block
    captured = snapshot.dispatch_reference
    original = reference(repository)
    assert (captured.owner, captured.generation) == (
        original.owner,
        original.generation,
    )
    assert captured.policy is not None
    assert ProfileContextSnapshot.empty().dispatch_reference is None
    with pytest.raises(FrozenInstanceError):
        snapshot.dispatch_reference.generation = 999


@pytest.mark.parametrize("generation", [True, -1, 1.5, "1"])
def test_dispatch_reference_rejects_invalid_generation(canonical, generation):
    repository, _service, _registry, _protector, _record = canonical
    owner = PersonalContextOwner(str(repository.db_path), "profile-1")
    with pytest.raises(ValueError):
        purge_models.PersonalContextDispatchReference(owner, generation)


@pytest.mark.parametrize("wrong", ["path", "profile", "generation"])
def test_foreign_or_stale_reference_never_enters_body(canonical, wrong):
    repository, _service, _registry, _protector, _record = canonical
    captured = reference(repository)
    if wrong == "path":
        captured = replace(
            captured,
            owner=replace(
                captured.owner,
                canonical_db_path=str(repository.db_path.with_name("other.db")),
            ),
        )
    elif wrong == "profile":
        captured = replace(captured, owner=replace(captured.owner, profile_id="stale"))
    else:
        captured = replace(captured, generation=captured.generation + 1)
    with pytest.raises(ProfileLockedError), repository.dispatch_sync(captured):
        pytest.fail("untrusted reference entered provider body")


def test_sync_dispatch_body_is_sql_free_and_blocks_real_writer(canonical, monkeypatch):
    repository, _service, registry, _protector, _record = canonical
    captured = reference(repository)
    saved, connections = repository._connect, []

    def observed(*args, **kwargs):
        connection = saved(*args, **kwargs)
        connections.append(connection)
        return connection

    def writer():
        with (
            pytest.raises(ProfileLockedError),
            PersonalContextLifecycle(
                state_repository=registry.state_repository, timeout=0
            ).mutation(captured.owner),
        ):
            pytest.fail("writer entered active provider lifetime")

    monkeypatch.setattr(repository, "_connect", observed)
    with repository.dispatch_sync(captured), ThreadPoolExecutor(max_workers=1) as pool:
        assert connections
        for connection in connections:
            with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
                connection.execute("SELECT 1")
        pool.submit(writer).result(timeout=3)
    with registry.lifecycle.mutation(captured.owner):
        pass


def test_dispatch_verification_opens_canonical_read_only(canonical, monkeypatch):
    repository, _service, _registry, _protector, _record = canonical
    captured = reference(repository)
    saved, probes = repository._connect, []

    def observed(*args, **kwargs):
        connection = saved(*args, **kwargs)
        try:
            if kwargs.get("existing_only"):
                with pytest.raises(sqlite3.OperationalError, match="readonly"):
                    connection.execute(
                        "CREATE TABLE forbidden_dispatch_write(value TEXT)"
                    )
                probes.append(True)
            return connection
        except BaseException:
            connection.close()
            raise

    monkeypatch.setattr(repository, "_connect", observed)
    with repository.dispatch_sync(captured):
        assert probes == [True]


@pytest.mark.parametrize(
    "damage", ["removed", "metadata", "manifest", "custody", "missing", "purge"]
)
def test_changed_canonical_state_refuses_without_repair(canonical, damage):
    repository, service, registry, _protector, _record = canonical
    captured = reference(repository)
    if damage == "removed":
        service.remove_local_profile(confirm_only_copy=True)
    elif damage == "purge":
        commit_barrier(repository.db_path, registry)
    elif damage == "missing":
        repository.db_path.unlink()
    elif damage == "custody":
        repository._protector = InMemoryProfileKeyProtector()
    else:
        with (
            registry.lifecycle.mutation(captured.owner),
            closing(repository._connect()) as connection,
        ):
            if damage == "metadata":
                connection.execute(
                    "UPDATE profile_meta SET purge_generation = purge_generation + 1"
                )
            elif damage == "manifest":
                connection.execute(
                    "UPDATE encrypted_objects SET ciphertext = ? WHERE object_type = 'manifest'",
                    (b"tampered",),
                )
    with pytest.raises(ProfileLockedError), repository.dispatch_sync(captured):
        pytest.fail("changed canonical owner admitted body")
    if damage == "missing":
        assert not repository.db_path.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("fenced", [False, True])
async def test_older_schema_marker_refuses_both_wrappers_without_migration(
    canonical, asynchronous, fenced
):
    repository, _service, registry, _protector, _record = canonical
    captured = reference(repository)
    with (
        registry.lifecycle.mutation(captured.owner),
        closing(repository._connect()) as connection,
    ):
        connection.execute("UPDATE personal_context_schema SET version = 8")
        if fenced:
            connection.execute(
                "INSERT INTO canonical_purge_fence VALUES (?, ?, ?, ?, ?)",
                (
                    1,
                    captured.owner.profile_id,
                    captured.generation,
                    captured.generation + 1,
                    "unresolved-canonical-fence",
                ),
            )
    with pytest.raises(ProfileLockedError):
        if asynchronous:
            async with repository.dispatch(captured):
                pytest.fail("older schema marker admitted async dispatch")
        else:
            with repository.dispatch_sync(captured):
                pytest.fail("older schema marker admitted sync dispatch")
    with closing(repository._connect()) as connection:
        assert (
            connection.execute(
                "SELECT version FROM personal_context_schema"
            ).fetchone()[0]
            == 8
        )


@pytest.mark.asyncio
async def test_async_dispatch_checks_current_owner_off_loop_and_releases(canonical):
    repository, _service, registry, _protector, _record = canonical
    captured = reference(repository)
    async with repository.dispatch(captured):
        with (
            pytest.raises(ProfileLockedError),
            PersonalContextLifecycle(
                state_repository=registry.state_repository, timeout=0
            ).mutation(captured.owner),
        ):
            pytest.fail("async shared dispatch upgraded")
    with registry.lifecycle.mutation(captured.owner):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True])
@pytest.mark.parametrize("failure", [False, True])
async def test_cancelled_identity_worker_settles_before_lease_release(
    canonical, monkeypatch, shutdown, failure
):
    repository, _service, registry, _protector, _record = canonical
    captured = reference(repository)
    started, release, settled = threading.Event(), threading.Event(), threading.Event()
    saved = repository._assert_dispatch_identity
    body = []

    def held(value):
        started.set()
        assert release.wait(3)
        try:
            if failure:
                raise ProfileLockedError("held_identity_failure")
            saved(value)
        finally:
            settled.set()

    async def send():
        async with repository.dispatch(captured):
            body.append(True)

    monkeypatch.setattr(repository, "_assert_dispatch_identity", held)
    task = asyncio.create_task(send())
    try:
        assert await asyncio.to_thread(started.wait, 2)
        if shutdown:
            current = asyncio.current_task()
            for pending in asyncio.all_tasks():
                if pending is not current:
                    pending.cancel()
        else:
            task.cancel()
        await asyncio.to_thread(lambda: None)
        assert not task.done()
        with (
            pytest.raises(ProfileLockedError),
            PersonalContextLifecycle(
                state_repository=registry.state_repository, timeout=0
            ).mutation(captured.owner),
        ):
            pytest.fail("cancellation released worker's admitted canonical lifetime")
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert settled.is_set() and not body
    with registry.lifecycle.mutation(captured.owner):
        pass
