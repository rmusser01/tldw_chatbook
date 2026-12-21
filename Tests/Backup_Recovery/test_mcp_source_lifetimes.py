"""Actual MCP durable-source lifetime regressions, isolated from transports."""

import json
import time
from types import SimpleNamespace

import pytest

from tldw_chatbook.Backup_Recovery import bootstrap, storage_admission as storage
from Tests.Backup_Recovery.test_participant_lifetimes import local_root


def _scope_loads(monkeypatch, stub):
    """Give only the permission store a ``json`` whose ``loads`` is ``stub``."""
    from tldw_chatbook.MCP import permission_store

    monkeypatch.setattr(
        permission_store, "json", SimpleNamespace(**{**vars(json), "loads": stub})
    )


@pytest.fixture
def mcp_sources(tmp_path, monkeypatch, local_root):
    from Tests.Backup_Recovery.config_test_support import install_config_source
    from tldw_chatbook.MCP.local_store import LocalMCPStore
    from tldw_chatbook.MCP.server_target_store import ConfiguredServerTargetStore
    from tldw_chatbook.MCP.unified_context_store import UnifiedMCPContextStore
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore
    from tldw_chatbook.MCP.execution_log import MCPExecutionLog

    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    target = tmp_path / "config.toml"
    target.write_text(f'[paths]\ndata_dir = "{data.as_posix()}"\n', encoding="utf-8")
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(target))
    config = install_config_source(monkeypatch)
    data = config.get_user_data_dir()
    sources = (
        LocalMCPStore(data / "local_mcp_store.json"),
        ConfiguredServerTargetStore(data / "mcp_server_targets.json"),
        UnifiedMCPContextStore(data / "unified_mcp_context.json"),
        MCPPermissionStore(data / "mcp_permissions.json"),
        MCPExecutionLog(data / "mcp_execution_log.jsonl"),
    )
    return sources


@pytest.mark.parametrize("index", range(5))
def test_actual_reader_refuses_before_read_or_recovery(mcp_sources, index):
    source = mcp_sources[index]
    read = source.read_recent if index == 4 else source.load
    read()
    pause = storage._begin_local_pause()
    try:
        with pytest.raises(bootstrap.RecoveryRequired, match="storage_locally_paused"):
            read()
        assert pause.drain(time.monotonic() + 0.2)
    finally:
        pause.resume()


def test_permission_rmw_admitted_before_pause_finishes(mcp_sources, monkeypatch):
    from tldw_chatbook.MCP import recovery_activation

    source = mcp_sources[3]
    # False is the absent-store default, so a no-op does not create bytes.
    # Seed a real persisted policy before observing its admitted RMW read.
    source.set_kill_switch(True)
    source.set_kill_switch(False)
    assert source.path.exists()
    original = json.loads
    pauses = []
    acquisitions = []
    acquire = recovery_activation.acquire_storage

    def admitted(*args, **kwargs):
        acquisitions.append(bool(pauses))
        return acquire(*args, **kwargs)

    monkeypatch.setattr(recovery_activation, "acquire_storage", admitted)

    def loaded_then_pause(value, *args, **kwargs):
        result = original(value, *args, **kwargs)
        if isinstance(result, dict) and "kill_switch" in result and not pauses:
            pauses.append(storage._begin_local_pause())
        return result

    _scope_loads(monkeypatch, loaded_then_pause)
    try:
        source.set_kill_switch(True)
        assert pauses
        assert acquisitions and not any(
            acquisitions
        ), "accepted mutation reacquired after pause"
        assert original(source.path.read_text())["kill_switch"] is True
    finally:
        for pause in pauses:
            pause.resume()


@pytest.mark.parametrize("index", range(5))
def test_constructor_selection_is_reserved_before_pause(mcp_sources, index):
    source = mcp_sources[index]
    pause = storage._begin_local_pause()
    try:
        with pytest.raises(bootstrap.RecoveryRequired, match="storage_locally_paused"):
            type(source)(source.path)
    finally:
        pause.resume()


@pytest.mark.parametrize("index", range(5))
def test_installed_retarget_refuses_and_custom_subclass_stays_unqualified(
    mcp_sources, tmp_path, index
):
    from tldw_chatbook.Backup_Recovery import raw_participants as raw

    source = mcp_sources[index]
    selected = source.path
    source.path = tmp_path / "other.json"
    try:
        with pytest.raises(bootstrap.RecoveryRequired, match="selection_changed"):
            (source.read_recent if index == 4 else source.load)()
    finally:
        source.path = selected
    custom = type(source)(tmp_path / f"custom-{index}.json")
    (custom.read_recent if index == 4 else custom.load)()
    with pytest.raises(bootstrap.RecoveryRequired, match="not_installed"):
        raw._raw_participant(custom)

    class Custom(type(source)):
        pass

    subclass = Custom(selected)
    (subclass.read_recent if index == 4 else subclass.load)()
    with pytest.raises(bootstrap.RecoveryRequired, match="not_installed"):
        raw._raw_participant(subclass)


def test_same_path_distinct_source_cannot_borrow_admitted_permission(
    mcp_sources, monkeypatch
):
    source = mcp_sources[3]
    other = type(source)(source.path)
    source.set_kill_switch(True)
    source.set_kill_switch(False)
    assert source.path.exists()
    original = json.loads
    pauses = []

    def loaded(value, *args, **kwargs):
        result = original(value, *args, **kwargs)
        if isinstance(result, dict) and "kill_switch" in result and not pauses:
            pauses.append(storage._begin_local_pause())
            with pytest.raises(
                bootstrap.RecoveryRequired, match="storage_locally_paused"
            ):
                other.set_kill_switch(False)
        return result

    _scope_loads(monkeypatch, loaded)
    try:
        source.set_kill_switch(True)
        assert pauses, "foreign source refusal barrier was never reached"
        assert original(source.path.read_text())["kill_switch"]
    finally:
        for pause in pauses:
            pause.resume()


@pytest.mark.parametrize("corrupt", ["{broken", "[]", '{"schema_version":99}'])
def test_permission_corrupt_move_finishes_admitted_load_across_pause(
    mcp_sources, monkeypatch, corrupt
):
    source = mcp_sources[3]
    source.path.write_text(corrupt)
    backup = source.path.with_suffix(".json.bak")
    backup.write_text("old backup")
    original = json.loads
    pauses = []

    def parse(value, *args, **kwargs):
        if value == corrupt and not pauses:
            pauses.append(storage._begin_local_pause())
        return original(value, *args, **kwargs)

    _scope_loads(monkeypatch, parse)
    try:
        assert source.load()["profiles"]["default"]["global_default"] == "ask"
        assert not source.path.exists()
        assert backup.read_text() == corrupt
    finally:
        for pause in pauses:
            pause.resume()


def _record(name):
    from tldw_chatbook.MCP.execution_log import build_record

    return build_record(
        server_key="local:test",
        tool_name=name,
        initiator="test",
        ok=True,
        duration_ms=1,
    )


@pytest.mark.parametrize("action", ["append", "read"])
def test_history_migration_and_rotation_finish_across_pause(
    mcp_sources, monkeypatch, action
):
    from tldw_chatbook.Backup_Recovery import raw_participants as raw
    from tldw_chatbook.Utils import private_paths

    source = mcp_sources[4]
    source.max_records_per_file = 1
    source.path.write_text('{"tool_name":"older","arguments":{"redacted":0}}\n{torn\n')
    rotated = source.path.with_name(source.path.name + ".1")
    rotated.write_text('{"tool_name":"oldest"}\n')
    original = private_paths._native_close
    pauses = []

    def closed(fd):
        operation = private_paths._runtime_operation()
        state = raw._states.get(operation)
        original(fd)
        if (
            state is not None
            and state.source is source
            and state.mcp_effects
            and not pauses
        ):
            pauses.append(storage._begin_local_pause())

    monkeypatch.setattr(private_paths, "_native_close", closed)
    try:
        if action == "append":
            source.append(_record("newest"))
        else:
            assert [r["tool_name"] for r in source.read_recent()] == ["older", "oldest"]
        assert pauses
        assert "arguments" not in source.path.read_text()
        assert "{torn" not in source.path.read_text()
        assert not list(source.path.parent.glob(".*.tmp"))
    finally:
        for pause in pauses:
            pause.resume()
    expected = ["newest", "older"] if action == "append" else ["older", "oldest"]
    assert [r["tool_name"] for r in source.read_recent()] == expected


def test_permission_serialization_failure_keeps_caller_timestamp(
    mcp_sources, monkeypatch
):
    source = mcp_sources[3]
    payload = source.load()
    source.save(payload)
    before = dict(payload)
    original = source.path.read_bytes()
    payload["unserializable"] = object()
    with pytest.raises(TypeError):
        source.save(payload)
    assert payload["updated_at"] == before["updated_at"]
    assert source.path.read_bytes() == original
    assert not source.path.with_suffix(".json.tmp").exists()


def test_permission_failed_save_leaves_publication_fence_recoverable(mcp_sources):
    """TASK-38593: a failed save is fail-closed, then a later load recovers it.

    Before the fix this failure (no native effect) never paired ``begin()``
    with ``complete()``/``fail()``, so ``pending`` stayed set and every passive
    MCP grant on this path was refused until the process restarted.
    """
    source = mcp_sources[3]
    payload = source.load()
    source.save(payload)
    publication = source._permission_publication
    source.load()
    before = publication.token
    assert before is not None
    payload["unserializable"] = object()
    with pytest.raises(TypeError):
        source.save(payload)
    assert publication.token is None
    assert publication.uncertain and not publication.pending
    source.load()
    assert not publication.uncertain and not publication.pending
    assert publication.token is not None and publication.token is not before


def test_permission_enospc_at_native_temp_flush_leaves_fence_recoverable(
    mcp_sources, monkeypatch
):
    """TASK-38593: disk full at the temporary file's native flush.

    No native effect: the temporary is removed and the live file is untouched,
    so dev left ``pending`` set for good.
    """
    import errno

    from tldw_chatbook.Backup_Recovery import raw_participants as raw

    source = mcp_sources[3]
    payload = source.load()
    source.save(payload)
    publication = source._permission_publication
    source.load()
    before = publication.token
    original = source.path.read_bytes()
    real_flush = raw.flush_file
    failed = []

    def flush_failing_once(fd):
        if not failed:
            failed.append(fd)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_flush(fd)

    with monkeypatch.context() as patch:
        patch.setattr(raw, "flush_file", flush_failing_once)
        payload["kill_switch"] = True
        with pytest.raises(OSError, match="No space left"):
            source.save(payload)
    assert failed
    assert source.path.read_bytes() == original
    assert not source.path.with_suffix(".json.tmp").exists()
    assert source._mcp_persistence_error is None
    assert publication.token is None
    assert publication.uncertain and not publication.pending
    source.load()
    assert not publication.uncertain and not publication.pending
    assert publication.token is not None and publication.token is not before


def test_permission_failure_after_native_publication_recovers_fence_not_instance(
    mcp_sources, monkeypatch
):
    """TASK-38593 root cause (b): the save fails after its bytes were published.

    The shared fence recovers on the next ``load()``, but this instance keeps
    ``_mcp_persistence_error``, so a hook grant held through it stays refused.
    """
    from Tests.MCP.test_permission_publication_fence import (
        _allow,
        _hook_permission,
    )
    from tldw_chatbook.Backup_Recovery import mcp_source_participants as participants

    source = mcp_sources[3]
    _allow(source)
    permission = _hook_permission(source)
    permission.refresh()
    publication = source._permission_publication
    before = publication.token
    assert before is not None

    def stamp_failing(*args, **kwargs):
        raise RuntimeError("injected failure after the native publication")

    with monkeypatch.context() as patch:
        patch.setattr(participants, "stamp_payload", stamp_failing)
        with pytest.raises(RuntimeError, match="after the native publication"):
            source.set_tool_state("local:fixture", "other_tool", "deny")
    # The write landed before the failure.
    landed = json.loads(source.path.read_text(encoding="utf-8"))
    servers = landed["profiles"]["default"]["servers"]
    assert servers["local:fixture"]["tools"]["other_tool"]["state"] == "deny"

    # 1. Fail-closed: uncertain, no token.
    assert publication.uncertain and not publication.pending
    assert publication.token is None
    # 2. The instance records the incomplete native persistence.
    assert source._mcp_persistence_error == "mcp_persistence_incomplete"
    # 3. The next load publishes a new token for the policy on disk.
    source.load()
    assert not publication.uncertain
    assert publication.token is not None and publication.token is not before
    # 4. A hook grant held through this instance is still refused.
    # check_memory() would refuse on the new token alone; only refresh() (which
    # adopts the new token, then re-checks) proves _mcp_persistence_error refuses.
    with pytest.raises(PermissionError, match="hook_mcp_original_permission_changed"):
        permission.check_memory()
    with pytest.raises(PermissionError, match="hook_mcp_original_permission_changed"):
        permission.refresh()


def test_permission_save_stays_pending_until_the_outer_native_close(mcp_sources):
    """TASK-38593 review: a successful bound save completes at the native close.

    A same-thread load later in the same outer scope publishes no token.
    """
    from tldw_chatbook.Backup_Recovery import mcp_source_participants as participants
    from tldw_chatbook.Backup_Recovery import raw_participants as raw

    source = mcp_sources[3]
    payload = source.load()
    source.save(payload)
    publication = source._permission_publication
    assert not publication.pending
    source.load()
    assert publication.token is not None

    with raw.scope(source, participants.ROUTE, writing=True):
        source.set_tool_state("local:fixture", "other_tool", "deny")
        assert publication.pending and publication.token is None
        source.load()
        assert publication.pending and publication.token is None

    assert not publication.pending and publication.token is None
    assert source._mcp_persistence_error is None
    source.load()
    assert publication.token is not None


def test_permission_scope_failing_after_a_bound_save_closes_the_fence(mcp_sources):
    """TASK-38593: the outer body raises after a successful bound save.

    The native close still runs, but no stamp is published; the fence ends
    closed, not stuck pending, and the next load publishes a new token.
    """
    from tldw_chatbook.Backup_Recovery import mcp_source_participants as participants
    from tldw_chatbook.Backup_Recovery import raw_participants as raw

    source = mcp_sources[3]
    payload = source.load()
    source.save(payload)
    publication = source._permission_publication
    source.load()
    before = publication.token
    assert before is not None

    with pytest.raises(RuntimeError, match="after the save"):
        with raw.scope(source, participants.ROUTE, writing=True):
            source.set_tool_state("local:fixture", "other_tool", "deny")
            raise RuntimeError("the enclosing operation fails after the save")

    landed = json.loads(source.path.read_text(encoding="utf-8"))
    servers = landed["profiles"]["default"]["servers"]
    assert servers["local:fixture"]["tools"]["other_tool"]["state"] == "deny"
    assert not publication.pending and publication.token is None
    source.load()
    assert not publication.uncertain
    assert publication.token is not None and publication.token is not before


def test_permission_stale_temp_is_not_truncated_or_deleted(mcp_sources):
    source = mcp_sources[3]
    payload = source.load()
    temporary = source.path.with_suffix(".json.tmp")
    temporary.write_text("foreign temporary")
    with pytest.raises(FileExistsError):
        source.save(payload)
    assert temporary.read_text() == "foreign temporary"
    assert "updated_at" not in payload


def test_permission_preflight_pause_has_no_payload_or_backup_effects(
    mcp_sources, monkeypatch
):
    source = mcp_sources[3]
    source.path.write_text("{broken")
    before = source.path.read_bytes()
    original = storage.acquire_storage
    pauses = []

    def acquired(path=None):
        lease = original(path)
        if path is not None and str(path).endswith(".bak") and not pauses:
            pauses.append(storage._begin_local_pause())
        return lease

    monkeypatch.setattr(storage, "acquire_storage", acquired)
    try:
        with pytest.raises(bootstrap.RecoveryRequired, match="storage_locally_paused"):
            source.load()
        assert source.path.read_bytes() == before
        assert not source.path.with_suffix(".json.bak").exists()
    finally:
        for pause in pauses:
            pause.resume()


def _private_child(request, kind):
    import os
    import subprocess
    import sys

    if os.environ.get("TASK10_MCP_CHILD") == kind:
        return False
    output_root = request.getfixturevalue("tmp_path")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            request.node.nodeid,
            "-q",
            "-o",
            f"cache_dir={output_root / 'child-cache'}",
        ],
        env={**os.environ, "TASK10_MCP_CHILD": kind, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=45,
    )
    (output_root / f"mcp-child-{kind}.log").write_text(
        result.stdout + result.stderr, encoding="utf-8"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return True


from Tests.Backup_Recovery.test_admission import launch, line, release


@pytest.mark.parametrize("timing", ["before", "after"])
@pytest.mark.parametrize(
    "point", ["permission_parent", "history_read", "history_append", "history_atomic"]
)
def test_actual_native_uncertainty_retains_source_and_independent_lease(
    mcp_sources, local_root, monkeypatch, request, launch, timing, point
):
    if _private_child(request, f"{point}-{timing}"):
        return
    import os
    import select
    import stat
    from tldw_chatbook.Backup_Recovery import raw_participants as raw
    from tldw_chatbook.Utils import private_paths

    permission, history = mcp_sources[3:]
    permission.set_kill_switch(True)
    permission.set_kill_switch(False)
    history.append(_record("before"))
    if point == "history_read":
        # A new actual reader naturally misses append's sanitized-byte cache.
        history = type(history)(history.path)
    source = permission if point == "permission_parent" else history
    payload = permission.load()
    assert permission.path.is_file() and "updated_at" in payload
    stamp = payload["updated_at"]
    payload["kill_switch"] = True
    history.max_records_per_file = 1
    # Test child only: retire its known quiescent startup, then prove exclusion
    # comes from actual MCP source/native holds, not startup overlap.
    storage._startups[(os.getpid(), str(local_root))].close()
    target = []
    attempts = []
    real_close = os.close
    real_replace = raw.replace
    real_stream_close = private_paths._close_runtime_stream
    real_native_close = private_paths._native_close

    def published(token, temporary, destination):
        result = real_replace(token, temporary, destination)
        state = raw.operation_state(token)
        if point == "permission_parent" and state.source is source:
            target.append(state.pins[source.path.parent])
        return result

    def stream_close(operation, stream):
        state = raw.operation_state(operation)
        mode = getattr(stream, "mode", "")
        if (
            state.source is source
            and not target
            and (
                point == "history_read"
                and "r" in mode
                or point == "history_append"
                and "a" in mode
            )
        ):
            descriptor = stream.fileno()
            assert stream in state.files and descriptor in state.descriptors
            opened = raw.os.fstat(descriptor)
            named = raw.os.stat(source.path, follow_symlinks=False)
            assert stat.S_ISREG(opened.st_mode)
            assert (opened.st_dev, opened.st_ino) == (named.st_dev, named.st_ino)
            target.append(descriptor)
        return real_stream_close(operation, stream)

    def native_close(fd):
        operation = private_paths._runtime_operation()
        state = raw._states.get(operation)
        rotated = source.path.with_name(source.path.name + ".1")
        if (
            point == "history_atomic"
            and state is not None
            and state.source is source
            and rotated.exists()
        ):
            published_info = rotated.stat()
            info = os.fstat(fd)
            if (info.st_dev, info.st_ino) == (
                published_info.st_dev,
                published_info.st_ino,
            ):
                target.append(fd)
        return real_native_close(fd)

    def uncertain_close(fd):
        if target and fd == target[0]:
            attempts.append(fd)
            if timing == "after":
                real_close(fd)
            raise OSError("injected native close uncertainty")
        return real_close(fd)

    monkeypatch.setattr(raw, "replace", published)
    monkeypatch.setattr(private_paths, "_close_runtime_stream", stream_close)
    monkeypatch.setattr(private_paths, "_native_close", native_close)
    monkeypatch.setattr(os, "close", uncertain_close)
    if point == "history_append":
        history.max_records_per_file = 5
    with pytest.raises(bootstrap.RecoveryRequired, match="raw_resources_not_retired"):
        if point == "permission_parent":
            permission.save(payload)
        elif point == "history_read":
            history.read_recent()
        else:
            history.append(_record("after"))
    monkeypatch.setattr(os, "close", real_close)
    assert target and attempts == [target[0]]
    if timing == "before":
        assert os.fstat(target[0])
    assert source._mcp_persistence_error == "mcp_persistence_incomplete"
    if point == "permission_parent":
        assert payload["updated_at"] == stamp
        assert json.loads(permission.path.read_text())["kill_switch"]
    participant = raw._raw_participant(source)
    participant.close_admission()
    pause = storage._begin_local_pause()
    observer = launch(local_root / "admission", "maintenance", ("bootstrap.unbound",))
    try:
        assert not participant.drain(time.monotonic() + 0.02)
        assert not pause.drain(time.monotonic() + 0.02)
        assert not select.select([observer.stdout], [], [], 0.06)[0]
    finally:
        observer.kill()
        observer.wait(timeout=5)
        pause.resume()
        # Strong uncertain resources intentionally retire only on child exit.


def test_independent_maintainer_enters_after_history_rotation_native_close(
    mcp_sources, local_root, monkeypatch, request, launch
):
    if _private_child(request, "rotation-observer"):
        return
    import os
    import select
    from tldw_chatbook.Backup_Recovery import raw_participants as raw
    from tldw_chatbook.Utils import private_paths

    source = mcp_sources[4]
    source.max_records_per_file = 1
    source.append(_record("old"))
    storage._startups[(os.getpid(), str(local_root))].close()
    original = private_paths._native_close
    observers, pauses = [], []

    def closed(fd):
        operation = private_paths._runtime_operation()
        state = raw._states.get(operation)
        original(fd)
        if (
            state is not None
            and state.source is source
            and state.mcp_effects
            and not observers
        ):
            pauses.append(storage._begin_local_pause())
            observer = launch(
                local_root / "admission", "maintenance", ("bootstrap.unbound",)
            )
            observers.append(observer)
            assert not select.select([observer.stdout], [], [], 0.05)[0]

    monkeypatch.setattr(private_paths, "_native_close", closed)
    try:
        source.append(_record("new"))
        assert observers
        assert line(observers[0]) == "entered"
        assert json.loads(source.path.read_text())["tool_name"] == "new"
        assert (
            json.loads(source.path.with_name(source.path.name + ".1").read_text())[
                "tool_name"
            ]
            == "old"
        )
        release(observers[0])
    finally:
        for observer in observers:
            if observer.poll() is None:
                observer.kill()
                observer.wait(timeout=5)
        for pause in pauses:
            pause.resume()


@pytest.mark.parametrize("which", ["destination", "backup", "parent"])
def test_permission_identity_swap_preserves_foreign_entries(
    mcp_sources, monkeypatch, tmp_path, which
):
    from tldw_chatbook.Backup_Recovery import mcp_source_participants as mcp

    source = mcp_sources[3]
    original = json.loads
    source.path.write_text("{broken" if which == "backup" else '{"schema_version":1}')
    backup = source.path.with_suffix(".json.bak")
    backup.write_text("old backup")
    destination = backup if which == "backup" else source.path
    foreign = tmp_path / "foreign.json"
    foreign.write_text("foreign bytes")
    changed = []
    original_text = source.path.read_text()

    def parse(value, *args, **kwargs):
        if not changed and value == original_text:
            changed.append(True)
            if which == "parent":
                old = source.path.parent.with_name("moved-parent")
                source.path.parent.rename(old)
                source.path.parent.mkdir(mode=0o700)
                destination.write_text("foreign bytes")
            else:
                foreign.replace(destination)
        return original(value, *args, **kwargs)

    _scope_loads(monkeypatch, parse)
    with pytest.raises(bootstrap.RecoveryRequired, match="identity_changed"):
        if which == "backup":
            source.load()
        else:
            source.set_kill_switch(True)
    assert destination.read_text() == "foreign bytes"
    assert mcp.drain_ready(source)


def test_history_partial_generations_stay_failed_after_unrelated_success(
    mcp_sources, monkeypatch
):
    from tldw_chatbook.Backup_Recovery import raw_participants as raw

    source = mcp_sources[4]
    source.max_records_per_file = 1
    source.append(_record("old"))
    real_allowed = raw.mcp_sources.helper_allowed
    refused = []

    def allowed(state, helper, selected):
        if (
            state.source is source
            and helper == "atomic_private_write_bytes"
            and selected == source.path
            and not refused
        ):
            refused.append(True)
            raise OSError("injected second generation failure")
        return real_allowed(state, helper, selected)

    monkeypatch.setattr(raw.mcp_sources, "helper_allowed", allowed)
    with pytest.raises(OSError):
        source.append(_record("new"))
    assert refused
    assert json.loads(source.path.read_text())["tool_name"] == "old"
    assert (
        json.loads(source.path.with_name(source.path.name + ".1").read_text())[
            "tool_name"
        ]
        == "old"
    )
    assert source._mcp_persistence_error == "mcp_persistence_incomplete"
    monkeypatch.setattr(raw.mcp_sources, "helper_allowed", real_allowed)
    source.append(_record("later"))
    assert source.read_recent()[0]["tool_name"] == "later"
    participant = raw._raw_participant(source)
    participant.close_admission()
    try:
        assert not participant.drain(time.monotonic() + 0.03)
    finally:
        participant.resume()


def test_history_reused_temporary_preserves_foreign_recreation(
    mcp_sources, monkeypatch
):
    from tldw_chatbook.Backup_Recovery import raw_participants as raw

    source = mcp_sources[4]
    source.max_records_per_file = 1
    source.path.write_text('{"tool_name":"old"}\n')
    rotated = source.path.with_name(source.path.name + ".1")
    rotated.write_text('{"tool_name":"older"}\n')
    real_published = raw.mcp_sources.published
    foreign = []

    def published(state, selected):
        real_published(state, selected)
        if state.source is source and selected == rotated and not foreign:
            temporary = state.temporaries[selected]
            temporary.write_text("foreign recreated temporary")
            foreign.append(temporary)

    monkeypatch.setattr(raw.mcp_sources, "published", published)
    with pytest.raises(OSError):
        source.append(_record("new"))
    assert foreign[0].read_text() == "foreign recreated temporary"
    assert source._mcp_persistence_error == "mcp_persistence_incomplete"
    assert raw._raw_participant(source).owner_id == "mcp.history"


def test_history_private_helpers_reject_other_paths_and_foreign_task(
    mcp_sources, tmp_path
):
    import asyncio
    from tldw_chatbook.Backup_Recovery import raw_participants as raw
    from tldw_chatbook.Utils import private_paths

    source = mcp_sources[4]
    outsider = tmp_path / "foreign"
    with raw.scope(source, raw.mcp_sources.ROUTE, writing=True):
        with pytest.raises(bootstrap.RecoveryRequired, match="outside_scope"):
            private_paths.atomic_private_write_bytes(outsider, b"x")
        with pytest.raises(RuntimeError, match="helper_not_supported"):
            private_paths.create_private_text(source.path, "x")

    async def check():
        with raw.scope(source, raw.mcp_sources.ROUTE, writing=True):

            async def foreign():
                with pytest.raises(
                    bootstrap.RecoveryRequired, match="provenance_invalid"
                ):
                    source.read_recent()

            await asyncio.create_task(foreign())

    asyncio.run(check())
    assert not outsider.exists()


def test_config_retarget_and_native_demotion_refuse_bound_source(
    mcp_sources, monkeypatch
):
    from tldw_chatbook.Backup_Recovery import raw_participants as raw
    from tldw_chatbook import config

    source = mcp_sources[0]
    original = config._CONFIG_CACHE["paths"]["data_dir"]
    config._CONFIG_CACHE["paths"]["data_dir"] = str(source.path.parent / "new")
    try:
        with pytest.raises(bootstrap.RecoveryRequired, match="selection_changed"):
            source.load()
    finally:
        config._CONFIG_CACHE["paths"]["data_dir"] = original
    monkeypatch.setattr(raw, "_pinned_io_available", lambda: False)
    with pytest.raises(bootstrap.RecoveryRequired, match="selection_changed"):
        source.load()


def test_history_foreign_destination_between_generations_is_preserved(
    mcp_sources, monkeypatch, tmp_path
):
    from tldw_chatbook.Backup_Recovery import raw_participants as raw

    source = mcp_sources[4]
    source.max_records_per_file = 1
    source.append(_record("old"))
    foreign = tmp_path / "foreign.jsonl"
    foreign.write_text("foreign history")
    real_published = raw.mcp_sources.published
    changed = []

    def published(state, selected):
        real_published(state, selected)
        if state.source is source and selected.name.endswith(".1") and not changed:
            changed.append(True)
            foreign.replace(source.path)

    monkeypatch.setattr(raw.mcp_sources, "published", published)
    with pytest.raises(bootstrap.RecoveryRequired, match="identity_changed"):
        source.append(_record("new"))
    assert source.path.read_text() == "foreign history"
    assert source._mcp_persistence_error == "mcp_persistence_incomplete"


def test_history_source_publication_does_not_adopt_foreign_inode(
    mcp_sources, monkeypatch, tmp_path
):
    from tldw_chatbook.Backup_Recovery import raw_participants as raw

    source = mcp_sources[4]
    source.max_records_per_file = 1
    source.append(_record("old"))
    foreign = tmp_path / "foreign.jsonl"
    foreign.write_text("foreign history")
    real_published = raw.mcp_sources.published
    changed = []

    def published(state, selected):
        if state.source is source and selected.name.endswith(".1") and not changed:
            changed.append(True)
            foreign.replace(selected)
        real_published(state, selected)

    monkeypatch.setattr(raw.mcp_sources, "published", published)
    with pytest.raises(bootstrap.RecoveryRequired, match="identity_changed"):
        source.append(_record("new"))
    assert (
        source.path.with_name(source.path.name + ".1").read_text() == "foreign history"
    )
    assert json.loads(source.path.read_text())["tool_name"] == "old"


@pytest.mark.parametrize("index", [0, 1, 2])
def test_actual_local_target_context_publication_finishes_after_pause(
    mcp_sources, monkeypatch, index
):
    from tldw_chatbook.MCP.local_store import LocalExternalMCPProfile
    from tldw_chatbook.MCP.unified_control_models import (
        ConfiguredServerTarget,
        UnifiedMCPContext,
    )

    source = mcp_sources[index]
    if index == 0:
        source.save_profile(
            LocalExternalMCPProfile(profile_id="before", command="python")
        )
        action = lambda: source.save_profile(
            LocalExternalMCPProfile(profile_id="after", command="python")
        )
    elif index == 1:
        source.save_targets(
            [
                ConfiguredServerTarget(
                    server_id="target",
                    label="Target",
                    base_url="https://example.invalid",
                    authority_scope_id=None,
                )
            ]
        )
        action = lambda: source.ensure_authority_scope_id("target")
    else:
        action = lambda: source.save(UnifiedMCPContext(selected_section="catalogs"))
    original = json.dump
    pauses = []

    def serialize(payload, stream, *args, **kwargs):
        if not pauses:
            pauses.append(storage._begin_local_pause())
        return original(payload, stream, *args, **kwargs)

    monkeypatch.setattr(json, "dump", serialize)
    try:
        result = action()
        assert pauses and source.path.exists()
        if index == 1:
            assert (
                json.loads(source.path.read_text())["targets"][0]["authority_scope_id"]
                == result
            )
    finally:
        for pause in pauses:
            pause.resume()
    if index == 0:
        assert [profile.profile_id for profile in source.list_profiles()] == [
            "before",
            "after",
        ]
    elif index == 2:
        assert source.load().selected_section == "catalogs"


def test_installed_exact_file_binding_does_not_enroll_permission_sidecars(
    mcp_sources, local_root, request
):
    if _private_child(request, "exact-file-binding"):
        return
    import os
    from tldw_chatbook.Backup_Recovery.control_records import (
        admission_authority,
        bind_profile,
    )
    from tldw_chatbook import config

    source = mcp_sources[3]
    source.set_kill_switch(True)
    original = source.path.read_bytes()
    storage._startups[(os.getpid(), str(local_root))].close()
    authority = admission_authority(local_root)
    selected_config = config._get_effective_config_path()
    authority.register("file-only", (source.path, selected_config))
    bind_profile(local_root, selected_config, ("file-only",), local_root / "admission")
    with pytest.raises(bootstrap.RecoveryRequired):
        source.set_kill_switch(False)
    assert source.path.read_bytes() == original
    assert not source.path.with_suffix(".json.tmp").exists()
    assert not source.path.with_suffix(".json.bak").exists()


def test_none_native_hold_does_not_grant_history_pause_authority(
    mcp_sources, local_root, request, monkeypatch
):
    if _private_child(request, "none-native-hold"):
        return
    import os
    from tldw_chatbook.Backup_Recovery import raw_participants as raw

    source = mcp_sources[4]
    storage._startups[(os.getpid(), str(local_root))].close()
    monkeypatch.setattr(
        storage, "qualified_for", lambda *args: (False, "test_native_unavailable")
    )
    with raw.scope(source, raw.mcp_sources.ROUTE, writing=True) as operation:
        assert all(hold is None for hold in raw.operation_state(operation).holds)
        pause = storage._begin_local_pause()
        try:
            with pytest.raises(
                bootstrap.RecoveryRequired, match="native_scope_unqualified"
            ):
                source.append(_record("refused"))
            assert not source.path.exists()
        finally:
            pause.resume()


@pytest.mark.parametrize("index", range(5))
def test_installed_constructor_reentry_cannot_retarget_or_clear_failure(
    mcp_sources, tmp_path, index
):
    source = mcp_sources[index]
    original = source.path
    source._mcp_persistence_error = "mcp_persistence_incomplete"
    with pytest.raises(bootstrap.RecoveryRequired, match="already_bound"):
        source.__init__(tmp_path / "retargeted.json")
    assert source.path == original
    assert source._mcp_persistence_error == "mcp_persistence_incomplete"


def test_installed_history_private_posture_demotion_refuses_before_read(
    mcp_sources, monkeypatch
):
    from tldw_chatbook.Utils import private_paths

    source = mcp_sources[4]
    monkeypatch.setattr(private_paths, "_atomic_posix_guards_available", lambda: False)
    with pytest.raises(bootstrap.RecoveryRequired, match="selection_changed"):
        source.read_recent()


def test_replacing_public_raw_scope_rejects_console_owned_load(mcp_sources, monkeypatch):
    from tldw_chatbook.Backup_Recovery import raw_participants as raw
    from tldw_chatbook.MCP import permission_store

    source = mcp_sources[3]
    captured = permission_store._capture_console_owned_load(source)
    assert captured is not None
    assert permission_store._console_owned_load_current(source, captured)
    monkeypatch.setattr(raw, "scope", lambda *args, **kwargs: raw.scope(*args, **kwargs))
    assert not permission_store._console_owned_load_current(source, captured)


def test_mutating_console_permission_load_guards_code_in_place_rejects_console_owned_load(
    mcp_sources,
):
    from tldw_chatbook.Backup_Recovery import raw_participants as raw
    from tldw_chatbook.MCP import permission_store

    source = mcp_sources[3]
    captured = permission_store._capture_console_owned_load(source)
    assert captured is not None
    assert permission_store._console_owned_load_current(source, captured)

    def forged_guards():
        return ()

    original_code = raw.console_permission_load_guards.__code__
    raw.console_permission_load_guards.__code__ = forged_guards.__code__
    try:
        assert not permission_store._console_owned_load_current(source, captured)
    finally:
        raw.console_permission_load_guards.__code__ = original_code


def test_mutating_raw_current_operation_code_in_place_rejects_console_owned_load(
    mcp_sources,
):
    from tldw_chatbook.Backup_Recovery import raw_participants as raw
    from tldw_chatbook.MCP import permission_store

    source = mcp_sources[3]
    captured = permission_store._capture_console_owned_load(source)
    assert captured is not None
    assert permission_store._console_owned_load_current(source, captured)

    def forged_current_operation():
        return None

    original_code = raw.current_operation.__code__
    raw.current_operation.__code__ = forged_current_operation.__code__
    try:
        assert not permission_store._console_owned_load_current(source, captured)
    finally:
        raw.current_operation.__code__ = original_code
