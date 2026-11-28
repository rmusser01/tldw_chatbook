"""TASK-854: MCP/server.py's media DB must resolve via the real accessor.

``TldwMCPServer._init_databases()`` used to read a config key ("media_db")
that is declared nowhere in ``config.py`` -- the real key is
"media_db_path", whose accessor is ``config.get_media_db_path()`` (already
used, two lines above, for the chachanotes DB via
``get_chachanotes_db_path()``). Because the key never matched anything, the
lookup silently fell through to a CWD-relative literal
("media_library.db"), so the MCP server opened a database outside the
per-profile data directory -- and outside ``Utils.sensitive_paths``'
denylist coverage, since that denylists ``get_media_db_path()``'s result,
not a CWD-relative file.

``_init_databases()`` also used to construct a ``CharacterInteropService``
that does not exist anywhere in the codebase at all -- that dead reference
was removed by TASK-968 (it was never consumed by anything else in the MCP
package either; character-related tools already read ``chachanotes_db``
directly). At the time this test was written, ``NotesInteropService`` was
still constructed with a call signature that didn't match the real class --
an unrelated, pre-existing defect out of this task's scope (see TASK-968's
Implementation Notes) -- so the tests below stub it (a permissive fake
swapped in at its *source* module, so ``_init_databases``'s own local
import picks it up) to drive the real, unmodified method far enough to
construct ``self.media_db`` -- proving the fix through the actual code
path rather than by re-implementing its logic in the test. TASK-983 has
since fixed that construction for real (see
``test_server_notes_service.py``); the stub is kept here anyway so this
file's scope stays the media-DB-path fix alone, not a second dependency on
notes-service construction succeeding.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from pathlib import Path

import pytest


class _PermissiveFakeService:
    """Stand-in for a collaborator whose real constructor signature the
    module under test does not actually match (see module docstring)."""

    def __init__(self, *args, **kwargs) -> None:
        pass


def _build_server_with_databases(monkeypatch):
    """Construct a bare ``TldwMCPServer`` and run its real ``_init_databases``.

    Bypasses ``__init__`` (which requires the optional ``mcp`` package) via
    ``__new__``, then calls the real, unmodified ``_init_databases()``
    directly -- exercising the actual fixed code path.
    """
    import tldw_chatbook.Notes.Notes_Library as notes_library_module
    from tldw_chatbook.MCP import server as mcp_server_module

    monkeypatch.setattr(
        notes_library_module, "NotesInteropService", _PermissiveFakeService
    )

    instance = mcp_server_module.TldwMCPServer.__new__(mcp_server_module.TldwMCPServer)
    instance._init_databases()
    return instance


def test_media_db_path_matches_get_media_db_path(monkeypatch):
    """The constructed media DB handle's path must equal
    ``config.get_media_db_path()`` -- not a hardcoded literal filename."""
    from tldw_chatbook.config import get_media_db_path

    instance = _build_server_with_databases(monkeypatch)

    assert Path(instance.media_db.db_path) == get_media_db_path()


def test_media_db_path_is_not_the_old_cwd_relative_literal(monkeypatch):
    """Regression guard for the exact bug: the resolved path must not be the
    bare, CWD-relative literal the old ``get_cli_setting("database",
    "media_db", "media_library.db")`` call silently fell back to."""
    instance = _build_server_with_databases(monkeypatch)

    old_buggy_path = (Path.cwd() / "media_library.db").resolve()
    assert Path(instance.media_db.db_path) != old_buggy_path


def test_resolved_media_db_path_is_sensitive(monkeypatch):
    """AC #4: once the fix lands, the path the MCP server actually opens must
    be covered by the agent-tool denylist (verified by test, not by
    inspection -- this is the exact gap TASK-854 closes)."""
    from tldw_chatbook.Utils.sensitive_paths import is_sensitive_path

    instance = _build_server_with_databases(monkeypatch)

    assert is_sensitive_path(Path(instance.media_db.db_path))


def test_databases_come_from_the_shared_factory_and_close_with_it(monkeypatch):
    """TASK-36947.7 (ADR-250 s6): the server's handles are its profile
    storage's, so closing the storage (main() does) closes both."""
    instance = _build_server_with_databases(monkeypatch)

    assert instance.chachanotes_db is instance.storage.chachanotes
    assert instance.media_db is instance.storage.media
    instance.storage.close()
    assert getattr(instance.chachanotes_db._local, "conn", None) is None
    assert getattr(instance.media_db._local, "conn", None) is None


def test_init_databases_closes_the_storage_when_a_later_step_fails(
    monkeypatch, tmp_path
):
    """TASK-36947.7: a failure after the factory call closes what it opened
    (main() never gets a server to close). Config-free: the paths and the
    seed loader are stubbed."""
    import tldw_chatbook.config as config
    import tldw_chatbook.Notes.Notes_Library as notes_library_module
    from tldw_chatbook.MCP import server as mcp_server_module

    def refuse(*_args, **_kwargs):
        raise RuntimeError("notes refused")

    monkeypatch.setattr(config, "get_chachanotes_db_path", lambda: tmp_path / "c.db")
    monkeypatch.setattr(config, "get_media_db_path", lambda: tmp_path / "m.db")
    monkeypatch.setattr(config, "load_console_library_migration_seed", lambda: None)
    monkeypatch.setattr(notes_library_module, "NotesInteropService", refuse)
    instance = mcp_server_module.TldwMCPServer.__new__(mcp_server_module.TldwMCPServer)

    with pytest.raises(RuntimeError, match="notes refused"):
        instance._init_databases()

    assert getattr(instance.storage.chachanotes._local, "conn", None) is None
    assert getattr(instance.storage.media._local, "conn", None) is None


def _build_server_with_real_notes(monkeypatch, tmp_path):
    """The real ``_init_databases()`` over temp paths, real notes service included.

    Needs no ``mcp`` extra, unlike the note tool closures, so it runs here.
    """
    import tldw_chatbook.config as config
    from tldw_chatbook.MCP import server as mcp_server_module

    monkeypatch.setattr(config, "get_chachanotes_db_path", lambda: tmp_path / "c.db")
    monkeypatch.setattr(config, "get_media_db_path", lambda: tmp_path / "m.db")
    monkeypatch.setattr(config, "load_console_library_migration_seed", lambda: None)
    instance = mcp_server_module.TldwMCPServer.__new__(mcp_server_module.TldwMCPServer)
    instance._init_databases()
    return instance


def test_per_user_notes_handles_open_through_the_factory_opener(
    monkeypatch, tmp_path
):
    """TASK-41045 AC#1: the server's per-user notes handles come from the
    shared opener (ADR-250 section 6), with the user id as client id."""
    from tldw_chatbook import app_services

    instance = _build_server_with_real_notes(monkeypatch, tmp_path)
    opened: list[tuple[str, str]] = []
    real_open = app_services.open_chachanotes_db

    def recording_open(path, *, client_id, **kwargs):
        opened.append((str(path), client_id))
        return real_open(path, client_id=client_id, **kwargs)

    monkeypatch.setattr(app_services, "open_chachanotes_db", recording_open)
    try:
        instance.notes_service.notes_db("mcp-user")
    finally:
        instance.notes_service.close_all_user_connections()
        instance.storage.close()

    assert opened == [(instance.chachanotes_db.db_path_str, "mcp-user")]


@pytest.mark.asyncio
async def test_main_shutdown_leaves_no_notes_handle_open(monkeypatch, tmp_path):
    """TASK-41045 AC#2/#3: the note tools open their per-user handle on an
    ``asyncio.to_thread`` worker, out of reach of a calling-thread close.
    The real ``main()`` shutdown must still close every handle on the file."""
    from tldw_chatbook.MCP import server as mcp_server_module

    instance = _build_server_with_real_notes(monkeypatch, tmp_path)
    database = instance.chachanotes_db
    handles: list[sqlite3.Connection] = []

    async def serve(_transport: str = "stdio") -> int:
        # As the create_note tool does (MCP/server.py).
        await asyncio.to_thread(
            instance.notes_service.add_note,
            user_id="mcp-user",
            title="Shutdown",
            content="a per-user handle",
        )
        handles.extend(database._connection_quiescence._connections.values())
        return 0

    monkeypatch.setattr(instance, "run", serve)
    monkeypatch.setattr(mcp_server_module, "TldwMCPServer", lambda: instance)
    assert await mcp_server_module.main() == 0

    assert len(handles) >= 2  # the server's own handle and the per-user one
    assert database.registered_connection_count() == 0
    for handle in handles:  # native proof, not only registry bookkeeping
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            _ = handle.in_transaction


@pytest.mark.asyncio
async def test_main_shutdown_waits_for_a_note_write_in_flight(monkeypatch, tmp_path):
    """TASK-41045 AC#2: asyncio cannot cancel a worker thread, so a note write
    still running when ``run()`` returns must not reopen a handle afterwards."""
    from tldw_chatbook.MCP import server as mcp_server_module

    instance = _build_server_with_real_notes(monkeypatch, tmp_path)
    writes: list[asyncio.Future] = []

    async def serve(_transport: str = "stdio") -> int:
        started = threading.Event()

        def late_write():
            started.set()
            time.sleep(0.5)  # main() is past a close that does not wait by then
            return instance.notes_service.add_note(
                user_id="mcp-user", title="Late", content="in flight at shutdown"
            )

        writes.append(asyncio.get_running_loop().run_in_executor(None, late_write))
        await asyncio.to_thread(started.wait)
        return 0

    monkeypatch.setattr(instance, "run", serve)
    monkeypatch.setattr(mcp_server_module, "TldwMCPServer", lambda: instance)
    assert await mcp_server_module.main() == 0

    assert await writes[0]  # the write itself is not lost
    assert instance.chachanotes_db.registered_connection_count() == 0


def test_close_finishes_when_the_notes_file_does_not_quiesce(monkeypatch, tmp_path):
    """TASK-41045: a failed quiesce is logged, and this thread's handles close."""
    instance = _build_server_with_real_notes(monkeypatch, tmp_path)

    def refuse(**_kwargs):
        raise TimeoutError("connection_quiescence_timeout")

    monkeypatch.setattr(instance.chachanotes_db, "quiesce_connections", refuse)
    instance.close()

    assert getattr(instance.chachanotes_db._local, "conn", None) is None
    assert getattr(instance.media_db._local, "conn", None) is None


def test_no_other_undeclared_database_config_keys():
    """AC #2: grep-based check that every ``get_cli_setting("database", ...)``
    call site in the codebase uses one of the declared ``*_db_path`` (or
    known non-path) keys -- not a key that resolves to nothing, the way
    "media_db" did.

    See this task's Implementation Notes for the full list of keys this
    sweep found and how each was classified.
    """
    import ast
    import re
    from pathlib import Path as _Path

    package_root = _Path(__file__).resolve().parents[2] / "tldw_chatbook"

    # Keys read via get_cli_setting("database", <key>, ...) that are NOT a
    # ``*_db_path`` accessor key, but are legitimate, declared [database]
    # settings (not database *paths*) -- see config.py's [database] section.
    known_non_path_database_keys = {
        "check_integrity_on_startup",
        "integrity_check_timeout",
        "USER_DB_BASE_DIR",
    }

    offenders: list[str] = []

    for py_file in package_root.rglob("*.py"):
        try:
            source = py_file.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if (
            "get_cli_setting" not in source
            or '"database"' not in source
            and "'database'" not in source
        ):
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            func_name = getattr(func, "attr", None) or getattr(func, "id", None)
            if func_name != "get_cli_setting":
                continue
            if len(node.args) < 2:
                continue
            section_arg, key_arg = node.args[0], node.args[1]
            section_value = getattr(section_arg, "value", None)
            if section_value != "database":
                continue
            key_value = getattr(key_arg, "value", None)
            if key_value is None:
                # Dynamic key (e.g. an f-string or variable) -- can't
                # statically classify; skip rather than false-flag.
                continue
            is_declared_db_path_key = bool(
                re.fullmatch(r"[a-z0-9_]+_db_path", key_value)
            )
            if is_declared_db_path_key or key_value in known_non_path_database_keys:
                continue
            offenders.append(f"{py_file.relative_to(package_root)}: {key_value!r}")

    assert offenders == [], (
        "get_cli_setting('database', ...) call(s) using a key that is not a "
        f"declared '*_db_path' name: {offenders}"
    )
