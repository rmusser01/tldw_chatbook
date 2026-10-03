"""Disposable database teardown proves native closure, not only GC counts."""

from __future__ import annotations

import sqlite3
import threading

import pytest

from Tests.Chat.test_console_agent_bridge import _join_fleet_threads
from Tests.fixtures.agent_dispatch_resources import agent_database_owners
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Tools import workspace_file_roots
from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService

pytestmark = pytest.mark.bootstrap_profile


def test_owner_scope_retires_creator_native_handle(tmp_path, monkeypatch):
    with agent_database_owners(monkeypatch):
        database = AgentRunsDB(tmp_path / "owned.db")
        connection = database._held_connection()
    try:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            sqlite3.Connection.in_transaction.__get__(connection)
    finally:
        database.close()


@pytest.mark.parametrize("borrowed", [False, True])
def test_cached_workspace_reopen_is_owned_but_existing_handle_is_borrowed(
    tmp_path, monkeypatch, borrowed
):
    database = WorkspaceDB(tmp_path / "workspace.db")
    monkeypatch.setattr(
        workspace_file_roots,
        "_default_registry_instance",
        LocalWorkspaceRegistryService(database),
    )
    if not borrowed:
        database.close()
    try:
        with agent_database_owners(monkeypatch):
            connection = database._held_connection()
        if borrowed:
            assert sqlite3.Connection.in_transaction.__get__(connection) is False
        else:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                sqlite3.Connection.in_transaction.__get__(connection)
    finally:
        database.close()


def test_join_helper_refuses_a_worker_that_has_not_terminated():
    release = threading.Event()
    worker = threading.Thread(
        target=lambda: release.wait(5), name="fleet-database-cleanup-probe"
    )
    worker.start()
    try:
        with pytest.raises(AssertionError, match="did not finish"):
            _join_fleet_threads(timeout=0.01)
        assert worker.is_alive()
    finally:
        release.set()
        worker.join(5)
        assert not worker.is_alive()


def test_owner_scope_preserves_a_preexisting_borrowed_handle(tmp_path, monkeypatch):
    database = AgentRunsDB(tmp_path / "borrowed.db")
    connection = database._held_connection()
    try:
        with agent_database_owners(monkeypatch), operation_owned_connection(database):
            database.list_runs("unrelated")
        assert sqlite3.Connection.in_transaction.__get__(connection) is False
    finally:
        database.close()


def test_owner_scope_retires_handle_when_test_body_raises(tmp_path, monkeypatch):
    with (
        pytest.raises(ValueError, match="disposable test failure"),
        agent_database_owners(monkeypatch),
    ):
        database = AgentRunsDB(tmp_path / "failed-body.db")
        connection = database._held_connection()
        raise ValueError("disposable test failure")
    try:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            sqlite3.Connection.in_transaction.__get__(connection)
    finally:
        database.close()


@pytest.mark.parametrize("later_turn", [False, True])
def test_body_failure_joins_actual_survivor_before_creator_close(
    tmp_path, monkeypatch, later_turn
):
    from Tests.Agents import conftest as agent_fixtures
    from Tests.Agents.test_agent_service import fence
    from Tests.Agents.test_fleet_runtime import (
        FLEET_CFG,
        _after,
        make_fleet_service,
    )
    from tldw_chatbook.Agents.agent_models import SPAWN_TOOL_NAME

    entered, release = threading.Event(), threading.Event()
    worker_handles, workers = [], []
    join = agent_fixtures.join_fleet_children
    database = None

    def held_child():
        worker_handles.append(database._held_connection())
        entered.set()
        assert release.wait(5), "child was not released"
        return "child finished"

    def release_and_join(service):
        assert entered.is_set()
        assert any(worker.is_alive() for worker in workers)
        assert sqlite3.Connection.in_transaction.__get__(worker_handles[0]) is False
        release.set()
        join(service)

    monkeypatch.setattr(agent_fixtures, "join_fleet_children", release_and_join)
    try:
        with (
            pytest.raises(ValueError, match="body failed with live child"),
            agent_database_owners(monkeypatch),
        ):
            database = AgentRunsDB(tmp_path / "survivor.db")
            creator_handle = database._held_connection()
            service, _chat, _fleet = make_fleet_service(
                database,
                [
                    fence(SPAWN_TOOL_NAME, {"task": "held child"}),
                    _after(entered, "parent done"),
                    "later turn done",
                ]
                if later_turn
                else [
                    fence(SPAWN_TOOL_NAME, {"task": "held child"}),
                    _after(entered, "parent done"),
                ],
                {"held child": [held_child]},
            )
            close = database.close

            def observed_close():
                if threading.current_thread() is threading.main_thread():
                    assert all(not worker.is_alive() for worker in workers), (
                        "creator closed before previous-turn survivor joined"
                    )
                close()

            monkeypatch.setattr(database, "close", observed_close)
            service.run_turn(
                conversation_id="owned",
                messages=[{"role": "user", "content": "go"}],
                config=FLEET_CFG,
                api_endpoint="llama_cpp",
            )
            workers.extend(service._fleet_threads.values())
            assert entered.is_set()
            if later_turn:
                service.run_turn(
                    conversation_id="owned",
                    messages=[{"role": "user", "content": "next"}],
                    config=FLEET_CFG,
                    api_endpoint="llama_cpp",
                )
            raise ValueError("body failed with live child")
        assert all(not worker.is_alive() for worker in workers)
        for connection in [creator_handle, *worker_handles]:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                sqlite3.Connection.in_transaction.__get__(connection)
    finally:
        release.set()
        for worker in workers:
            worker.join(5)
            assert not worker.is_alive()
        if database is not None:
            database.close()


def test_owner_scope_refuses_to_close_a_live_foreign_creator(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    handles = []

    def foreign_owner():
        database = AgentRunsDB(tmp_path / "foreign.db")
        try:
            handles.append(database._held_connection())
            entered.set()
            assert release.wait(5), "foreign owner was not released"
        finally:
            database.close()

    worker = threading.Thread(target=foreign_owner, name="foreign-database-owner")
    try:
        with (
            pytest.raises(AssertionError, match="retained 1 worker-owned handles"),
            agent_database_owners(monkeypatch),
        ):
            worker.start()
            assert entered.wait(5)
        assert worker.is_alive()
        assert sqlite3.Connection.in_transaction.__get__(handles[0]) is False
    finally:
        release.set()
        if worker.ident is not None:
            worker.join(5)
            assert not worker.is_alive()
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        sqlite3.Connection.in_transaction.__get__(handles[0])


def test_foreign_owner_failure_does_not_skip_later_safe_native_retirement(
    tmp_path, monkeypatch
):
    entered, release = threading.Event(), threading.Event()
    foreign_handles = []
    safe = None

    def foreign_owner():
        database = AgentRunsDB(tmp_path / "first-foreign.db")
        try:
            foreign_handles.append(database._held_connection())
            entered.set()
            assert release.wait(5)
        finally:
            database.close()

    worker = threading.Thread(target=foreign_owner, name="first-foreign-owner")
    try:
        with (
            pytest.raises(AssertionError, match="retained 1 worker-owned handles"),
            agent_database_owners(monkeypatch),
        ):
            worker.start()
            assert entered.wait(5)
            safe = AgentRunsDB(tmp_path / "later-safe.db")
            safe_handle = safe._held_connection()
        assert sqlite3.Connection.in_transaction.__get__(foreign_handles[0]) is False
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            sqlite3.Connection.in_transaction.__get__(safe_handle)
    finally:
        release.set()
        if worker.ident is not None:
            worker.join(5)
            assert not worker.is_alive()
        if safe is not None:
            safe.close()


def test_first_join_timeout_does_not_skip_later_owned_service(tmp_path, monkeypatch):
    from Tests.Agents import conftest as agent_fixtures
    from Tests.Agents.test_agent_service import fence
    from Tests.Agents.test_fleet_runtime import FLEET_CFG, _after, make_fleet_service
    from tldw_chatbook.Agents.agent_models import SPAWN_TOOL_NAME

    gates = [(threading.Event(), threading.Event()) for _ in range(2)]
    databases, creators, workers = [], [], []
    workspace = workspace_handle = None
    join = agent_fixtures.join_fleet_children

    def held_child(index):
        entered, release = gates[index]
        entered.set()
        assert release.wait(5)
        return "finished"

    def controlled_join(service):
        threads = list(service._fleet_threads.values())
        if workers[0] in threads:
            join(service, timeout=0.01)
        else:
            gates[1][1].set()
            join(service)

    monkeypatch.setattr(agent_fixtures, "join_fleet_children", controlled_join)
    try:
        with (
            pytest.raises(AssertionError, match="did not finish within"),
            agent_database_owners(monkeypatch),
        ):
            workspace = WorkspaceDB(tmp_path / "possibly-shared-workspace.db")
            workspace_handle = workspace._held_connection()
            for index, (entered, _release) in enumerate(gates):
                database = AgentRunsDB(tmp_path / f"service-{index}.db")
                databases.append(database)
                creators.append(database._held_connection())
                service, _chat, _fleet = make_fleet_service(
                    database,
                    [
                        fence(SPAWN_TOOL_NAME, {"task": "held"}),
                        _after(entered, "parent done"),
                    ],
                    {"held": [lambda index=index: held_child(index)]},
                )
                service.run_turn(
                    conversation_id=f"service-{index}",
                    messages=[{"role": "user", "content": "go"}],
                    config=FLEET_CFG,
                    api_endpoint="llama_cpp",
                )
                workers.extend(service._fleet_threads.values())
        assert workers[0].is_alive()
        assert sqlite3.Connection.in_transaction.__get__(creators[0]) is False
        assert sqlite3.Connection.in_transaction.__get__(workspace_handle) is False
        assert not workers[1].is_alive(), "later service join was skipped"
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            sqlite3.Connection.in_transaction.__get__(creators[1])
    finally:
        for _entered, release in gates:
            release.set()
        for worker in workers:
            worker.join(5)
            assert not worker.is_alive()
        for database in databases:
            database.close()
        if workspace is not None:
            workspace.close()
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                sqlite3.Connection.in_transaction.__get__(workspace_handle)


def test_multiple_cleanup_failures_preserve_body_diagnostic_and_safe_retirement(
    tmp_path, monkeypatch
):
    release = threading.Event()
    entries = [threading.Event() for _ in range(2)]
    handles, workers = [], []
    safe = None

    def foreign_owner(index):
        database = AgentRunsDB(tmp_path / f"foreign-{index}.db")
        try:
            handles.append(database._held_connection())
            entries[index].set()
            assert release.wait(5)
        finally:
            database.close()

    try:
        with (
            pytest.raises(
                ExceptionGroup, match="Agent database cleanup failed"
            ) as errors,
            agent_database_owners(monkeypatch),
        ):
            for index, entry in enumerate(entries):
                worker = threading.Thread(target=foreign_owner, args=(index,))
                workers.append(worker)
                worker.start()
                assert entry.wait(5)
            safe = AgentRunsDB(tmp_path / "safe-after-two-failures.db")
            safe_handle = safe._held_connection()
            raise ValueError("original body diagnostic")
        assert len(errors.value.exceptions) == 2
        assert all(
            isinstance(error, AssertionError) for error in errors.value.exceptions
        )
        assert isinstance(errors.value.__context__, ValueError)
        assert str(errors.value.__context__) == "original body diagnostic"
        for connection in handles:
            assert sqlite3.Connection.in_transaction.__get__(connection) is False
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            sqlite3.Connection.in_transaction.__get__(safe_handle)
    finally:
        release.set()
        for worker in workers:
            worker.join(5)
            assert not worker.is_alive()
        if safe is not None:
            safe.close()
