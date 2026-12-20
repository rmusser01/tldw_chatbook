"""Opt-in pytest profiler for the combined timer test. No record data is logged."""

from contextvars import ContextVar
from functools import wraps
import os
from time import perf_counter

import pytest

_RESULTS = pytest.StashKey[list[str]]()


def pytest_terminal_summary(terminalreporter, config):
    """Emit callback metrics after pytest has released per-test output capture."""
    for line in config.stash.get(_RESULTS, []):
        terminalreporter.write_line(line)


@pytest.fixture(autouse=True)
def _measure_automatic_sync(request, monkeypatch):
    if request.path.name != "test_automatic_libraries_live.py":
        yield
        return

    from tldw_chatbook.DB import private_sqlite_process
    from tldw_chatbook.Sync_Interop.manual_sync_control import ManualSyncControlService
    from tldw_chatbook.Sync_Interop.reading_control import ReadingSyncControl
    from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

    # Match POSIX app defaults. Ordinary pytest keeps its one-shot fallback.
    if os.name == "posix":
        monkeypatch.setattr(private_sqlite_process, "_SHARE_PREPARE_HELPER", True)

    results = request.config.stash.setdefault(_RESULTS, [])
    results.append(request.node.name)
    reading = ContextVar("profiling_enrollment_read", default=False)
    read = SyncStateRepository.get_sync_v2_profile_state
    connect = SyncStateRepository._open_connection
    reads = opens = 0

    @wraps(read)
    def profile(*args, **kwargs):
        nonlocal reads
        reads += 1
        token = reading.set(True)
        try:
            return read(*args, **kwargs)
        finally:
            reading.reset(token)

    @wraps(connect)
    def opening(*args, **kwargs):
        nonlocal opens
        if reading.get():
            opens += 1
        return connect(*args, **kwargs)

    monkeypatch.setattr(SyncStateRepository, "get_sync_v2_profile_state", profile)
    monkeypatch.setattr(SyncStateRepository, "_open_connection", opening)

    def instrument(owner, name):
        poll = getattr(owner, name)

        @wraps(poll)
        async def timed(*args, **kwargs):
            before, opened = reads, opens
            start = perf_counter()
            try:
                return await poll(*args, **kwargs)
            finally:
                elapsed = perf_counter() - start
                results.append(
                    f"{name}  {elapsed:.3f}s  {reads - before} reads  "
                    f"{opens - opened} profile opens"
                )

        monkeypatch.setattr(owner, name, timed)

    instrument(ServerSyncService, "reconcile_library_note_purges")
    for family in ("notes", "chat", "media"):
        instrument(ManualSyncControlService, f"poll_automatic_{family}")
    for family in ("reading", "collections", "prompts", "research"):
        instrument(ReadingSyncControl, f"poll_automatic_{family}")
    try:
        yield
    finally:
        if os.name == "posix":
            assert private_sqlite_process.SHARED_PREPARE_HELPER.retire()
