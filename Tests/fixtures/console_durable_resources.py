"""Opt-in finite ownership for disposable durable Console test resources."""

from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager

import pytest_asyncio

from Tests.fixtures.agent_dispatch_resources import _native_is_live


@asynccontextmanager
async def console_database_owners(monkeypatch, tmp_path):
    """Drain exact controllers, then retire only their test-owned creators."""
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    owners, controllers = [], []
    current = threading.current_thread()
    root = tmp_path.resolve()
    init_database = CharactersRAGDB.__init__
    init_controller = ConsoleChatController.__init__
    with monkeypatch.context() as patch:

        def observed_database(owner, *args, **kwargs):
            init_database(owner, *args, **kwargs)
            if (
                type(owner) is CharactersRAGDB
                and not owner.is_memory_db
                and owner.db_path.resolve().is_relative_to(root)
            ):
                connection = getattr(owner._local, "conn", None)
                registry = owner._connection_quiescence
                with registry._condition:
                    borrowed = set(registry._connections.values()) - {connection}
                owners.append((owner, threading.current_thread(), borrowed))

        def observed_controller(controller, *args, **kwargs):
            init_controller(controller, *args, **kwargs)
            controllers.append(
                (controller, getattr(controller.store.persistence, "db", None))
            )

        patch.setattr(CharactersRAGDB, "__init__", observed_database)
        patch.setattr(ConsoleChatController, "__init__", observed_controller)
        try:
            yield
        finally:
            failures, blocked = [], set()
            for controller, database in reversed(controllers):
                try:
                    tasks = set(controller._submit_tasks_snapshot()) | set(
                        controller._active_stream_tasks.values()
                    )
                    assert all(
                        task.done() or task.get_loop() is asyncio.get_running_loop()
                        for task in tasks
                    ), "Console test retained unfinished foreign-loop work"
                    await controller.shutdown()
                    assert all(task.done() for task in tasks), (
                        "Console test shutdown did not drain its exact tasks"
                    )
                except Exception as exc:  # noqa: BLE001 - aggregate after unrelated safe cleanup
                    failures.append(exc)
                    blocked.add(id(database))
            for owner, creator, borrowed in reversed(owners):
                if id(owner) in blocked:
                    continue
                try:
                    assert creator is current, "Console test creator changed threads"
                    connection = getattr(owner._local, "conn", None)
                    registry = owner._connection_quiescence
                    with registry._condition:
                        remaining = set(registry._connections.values()) - borrowed
                    assert not (remaining - {connection}), (
                        f"Console test retained {len(remaining - {connection})} worker-owned handles"
                    )
                    owner.close()
                    assert not _native_is_live(connection), (
                        "Console test creator native handle did not close"
                    )
                    with registry._condition:
                        remaining = set(registry._connections.values()) - borrowed
                    assert not remaining, "Console test retained owned native handles"
                except Exception as exc:  # noqa: BLE001 - aggregate without foreign native close
                    failures.append(exc)
            if len(failures) == 1:
                raise failures[0]
            if failures:
                raise ExceptionGroup("Console test resource cleanup failed", failures)


@pytest_asyncio.fixture(autouse=True)
async def owned_console_databases(monkeypatch, tmp_path):
    """Own resources only in modules that explicitly import this fixture."""
    async with console_database_owners(monkeypatch, tmp_path):
        yield
