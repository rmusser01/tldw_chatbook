"""Explicit ownership for disposable agent-dispatch database fixtures."""

from __future__ import annotations

import sqlite3
import sys
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest


def _native_is_live(connection):
    if connection is None:
        return False
    try:
        sqlite3.Connection.in_transaction.__get__(connection)
    except sqlite3.ProgrammingError:
        return False
    return True


@contextmanager
def agent_database_owners(monkeypatch):
    """Join owned fleet work, then retire only newly owned creator handles."""
    from Tests.Agents.conftest import join_fleet_children
    from tldw_chatbook.Agents.agent_service import AgentService
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

    owners, services = [], []
    current = threading.current_thread()
    roots = sys.modules.get("tldw_chatbook.Tools.workspace_file_roots")
    registry = getattr(roots, "_default_registry_instance", None)
    workspace = getattr(registry, "db", None)
    if type(workspace) is WorkspaceDB:
        participant = getattr(workspace, "_maintenance_participant", None)
        borrowed = getattr(workspace._thread_local, "conn", None)
        owners.append(
            (
                workspace,
                current,
                borrowed if _native_is_live(borrowed) else None,
                set(participant.connections) if participant is not None else set(),
            )
        )
    with monkeypatch.context() as patch:
        for cls in (AgentRunsDB, WorkspaceDB):
            original = cls.__init__

            def observed(owner, *args, constructor=original, expected=cls, **kwargs):
                constructor(owner, *args, **kwargs)
                if type(owner) is expected:
                    owners.append((owner, threading.current_thread(), None, set()))

            patch.setattr(cls, "__init__", observed)
        service_init = AgentService.__init__

        def observed_service(service, *args, **kwargs):
            service_init(service, *args, **kwargs)
            services.append((service, {}))

        patch.setattr(AgentService, "__init__", observed_service)
        run_turn = AgentService.run_turn

        def observed_turn(service, *args, **kwargs):
            tracked = next(
                (threads for owner, threads in services if owner is service), None
            )
            if tracked is not None:
                tracked.update(service._fleet_threads)
            try:
                return run_turn(service, *args, **kwargs)
            finally:
                if tracked is not None:
                    tracked.update(service._fleet_threads)

        patch.setattr(AgentService, "run_turn", observed_turn)
        try:
            yield owners
        finally:
            # A terminal run row precedes actual worker teardown. Join before
            # any native close, including when the test body raises.
            failures, blocked_owners = [], set()
            for service, threads in services:
                threads.update(service._fleet_threads)
                for handle_id, thread in threads.items():
                    try:
                        join_fleet_children(
                            SimpleNamespace(_fleet_threads={handle_id: thread})
                        )
                    except Exception as exc:  # noqa: BLE001 - re-raised after remaining owned cleanup
                        failures.append(exc)
                        blocked_owners.add(id(service.db))
            for owner, creator, borrowed, before in owners:
                if id(owner) in blocked_owners or (
                    blocked_owners and type(owner) is WorkspaceDB
                ):
                    continue
                try:
                    connection = getattr(owner._thread_local, "conn", None)
                    participant = getattr(owner, "_maintenance_participant", None)
                    remaining = (
                        set(participant.connections) - before
                        if participant is not None
                        else set()
                    )
                    assert not (remaining - {connection}), (
                        f"{type(owner).__name__} retained {len(remaining)} worker-owned handles"
                    )
                    if creator is current and connection is not borrowed:
                        owner.close()
                        assert not _native_is_live(connection), (
                            f"{type(owner).__name__} creator handle did not close"
                        )
                    remaining = (
                        set(participant.connections) - before
                        if participant is not None
                        else set()
                    )
                    assert not remaining, (
                        f"{type(owner).__name__} retained {len(remaining)} worker-owned handles"
                    )
                except Exception as exc:  # noqa: BLE001 - re-raised after remaining safe retirement
                    failures.append(exc)
            if len(failures) == 1:
                raise failures[0]
            if failures:
                raise ExceptionGroup("Agent database cleanup failed", failures)


@pytest.fixture(autouse=True)
def owned_agent_databases(monkeypatch):
    """Own only databases constructed by the explicitly importing test module."""
    with agent_database_owners(monkeypatch):
        yield
