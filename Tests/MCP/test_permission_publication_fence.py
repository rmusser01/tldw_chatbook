"""TASK-38593: the permission publication fence recovers after a transient write failure.

``_PermissionPathFence`` is what passive MCP grants (Console hooks and plugin
MCP tools) check before they reuse an earlier permission decision. As added in
``37273cff7b``, one failed permission save closed it for the rest of the
process: a failure with no native effect never paired ``begin()`` with
``complete()``/``fail()`` (``pending`` stuck True), and a failure with one set
``uncertain`` with nothing that ever cleared it.

The fix must stay fail-closed: while the outcome of the failed write is
unknown no token is published, a grant holding a pre-failure token is refused,
and an unreadable re-read keeps the fence closed. Only a later ``load()`` that
completes publishes a FRESH token, so every grant re-checks the policy that is
actually on disk before it is used again.

Every test runs on a real store file under ``tmp_path``. Where a test needs a
fault: a failed write is an injected ENOSPC from the store module's
``json.dump``; a failed read and a corrupt-file backup that fails with an
OSError are real (a directory where the file or its ``.bak`` should be); a
backup that fails with a non-OSError is the participant module's
``backup_corrupt`` raising the refusal ``check_destination`` raises before its
replace. One test drives ``begin()``/``fail()``/``complete()`` by hand and
injects nothing. The grant holders around the real ``MCPHookPermission`` are
fakes whose check re-reads the real store. Tests on the bound (native
participant) store are in ``Tests/Backup_Recovery/test_mcp_source_lifetimes.py``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tldw_chatbook.Backup_Recovery import bootstrap
from tldw_chatbook.Backup_Recovery import mcp_source_participants as mcp_sources
from tldw_chatbook.MCP import permission_store as store_module
from tldw_chatbook.MCP.permission_store import MCPPermissionStore

SERVER_KEY = "local:fixture"
TOOL_NAME = "fixture"
OTHER_TOOL = "other_tool"
DEFINITION_HASH = "0" * 64


def _store(tmp_path) -> MCPPermissionStore:
    return MCPPermissionStore(tmp_path / "mcp_permissions.json")


def _fail_next_json_dump(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the store module's next ``json.dump`` raise ENOSPC, as a full disk would.

    Only ``permission_store``'s own ``json`` binding is replaced, never the
    process-wide module.
    """
    real_dump = json.dump
    calls = {"count": 0}

    def dump_failing_once(*args, **kwargs):
        if calls["count"] == 0:
            calls["count"] += 1
            raise OSError(28, "No space left on device")
        return real_dump(*args, **kwargs)

    monkeypatch.setattr(
        store_module,
        "json",
        SimpleNamespace(**{**vars(json), "dump": dump_failing_once}),
    )


def _allow(store: MCPPermissionStore) -> None:
    store.set_tool_state(
        SERVER_KEY, TOOL_NAME, "allow", definition_hash=DEFINITION_HASH
    )


def _tool_state(store: MCPPermissionStore) -> str:
    """The stored override for the fixture tool, read through ``load()``."""
    servers = store.load()["profiles"]["default"]["servers"]
    return servers[SERVER_KEY]["tools"][TOOL_NAME]["state"]


def test_failed_write_leaves_fence_closed_until_a_later_load_republishes(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    store = _store(tmp_path)
    _allow(store)
    publication = store._permission_publication
    store.load()
    token_before = publication.token
    assert token_before is not None

    _fail_next_json_dump(monkeypatch)
    with pytest.raises(OSError, match="No space left"):
        store.set_tool_state(SERVER_KEY, TOOL_NAME, "deny")

    # Fail-closed while the outcome is unknown: no token, flagged uncertain,
    # and no longer stuck pending (dev left ``pending`` True forever here).
    assert publication.token is None
    assert publication.uncertain is True
    assert publication.pending is False

    # The failed write did not reach the file; the next load re-reads it.
    assert _tool_state(store) == "allow"
    assert publication.uncertain is False
    assert publication.pending is False
    assert publication.token is not None
    # A FRESH token: anything holding the pre-failure token must revalidate.
    assert publication.token is not token_before

    # A later successful write is published by the next load as usual.
    store.set_tool_state(SERVER_KEY, TOOL_NAME, "deny")
    assert publication.token is None
    assert _tool_state(store) == "deny"
    assert publication.token is not None


def test_uncertain_clears_only_on_a_load_with_no_write_in_flight(tmp_path):
    """The flag the guarded wrapper sets after a native failure (``fail()``)."""
    store = _store(tmp_path)
    _allow(store)
    publication = store._permission_publication
    store.load()

    # A write is in flight and its outcome is already uncertain: a load in
    # between must neither clear the flag nor publish a token.
    publication.begin()
    publication.fail()
    assert _tool_state(store) == "allow"
    assert publication.uncertain is True
    assert publication.token is None

    # The write closed; dev still never cleared ``uncertain`` from here on.
    publication.complete()
    assert _tool_state(store) == "allow"
    assert publication.uncertain is False
    assert publication.token is not None


def test_a_successful_save_stays_pending_until_its_outer_scope_closes(tmp_path):
    """Only the outermost raw scope's native close completes a successful save.

    A load on the same thread later in that scope (the shape of two
    ``mark_config_changed`` calls inside one ``console_snapshot`` read) must not
    publish a token over a write that has not closed yet.
    """
    from tldw_chatbook.Backup_Recovery import raw_participants as raw

    store = _store(tmp_path)
    _allow(store)
    publication = store._permission_publication
    # A save with no enclosing scope completes when its own scope closes.
    assert publication.pending is False
    store.load()
    assert publication.token is not None

    with raw.scope(store, mcp_sources.ROUTE, writing=True):
        store.set_tool_state(SERVER_KEY, OTHER_TOOL, "deny")
        assert publication.pending is True
        assert publication.token is None
        store.load()
        assert publication.pending is True
        assert publication.token is None

    # The native close completed the write; a token waits for the next read.
    assert publication.pending is False
    assert publication.token is None
    store.load()
    assert publication.token is not None


def test_a_caught_failed_save_does_not_complete_an_earlier_good_save(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """A good save, then a failed save the scope body catches, then a load.

    The shape of ``_audit_downgrade_if_fresh``, which swallows a failed
    ``mark_config_changed`` per tool inside one ``_checked_read``. The failed
    save must not clear ``pending`` for the earlier save, whose write has not
    closed yet, so the load publishes no token until the outer close.
    """
    from tldw_chatbook.Backup_Recovery import raw_participants as raw

    store = _store(tmp_path)
    _allow(store)
    publication = store._permission_publication
    store.load()

    with raw.scope(store, mcp_sources.ROUTE, writing=True):
        store.set_tool_state(SERVER_KEY, OTHER_TOOL, "deny")
        _fail_next_json_dump(monkeypatch)
        with pytest.raises(OSError, match="No space left"):
            store.set_tool_state(SERVER_KEY, "third_tool", "deny")
        store.load()
        assert publication.pending is True
        assert publication.token is None

    # The close completed both writes; the failure keeps the fence closed
    # until the next read publishes a new token.
    assert publication.pending is False
    assert publication.uncertain is True
    assert publication.token is None
    store.load()
    assert publication.token is not None


def test_a_scope_failing_after_a_successful_save_closes_the_fence_without_sticking(
    tmp_path,
):
    """The enclosing scope's body raises after its nested save succeeded.

    The write landed, but the operation around it failed, so the close publishes
    no stamps: the fence must end closed (no token) and not stuck pending, and
    the next load must publish a new token for what is on disk.
    """
    from tldw_chatbook.Backup_Recovery import raw_participants as raw

    store = _store(tmp_path)
    _allow(store)
    publication = store._permission_publication
    store.load()
    token_before = publication.token
    assert token_before is not None

    with pytest.raises(RuntimeError, match="after the save"):
        with raw.scope(store, mcp_sources.ROUTE, writing=True):
            store.set_tool_state(SERVER_KEY, OTHER_TOOL, "deny")
            raise RuntimeError("the enclosing operation fails after the save")

    assert publication.pending is False
    assert publication.token is None
    assert _tool_state(store) == "allow"
    assert publication.token is not None
    assert publication.token is not token_before


def test_unreadable_reread_keeps_the_fence_closed(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    store = _store(tmp_path)
    _allow(store)
    publication = store._permission_publication
    store.load()

    _fail_next_json_dump(monkeypatch)
    with pytest.raises(OSError, match="No space left"):
        store.set_tool_state(SERVER_KEY, OTHER_TOOL, "deny")
    assert publication.uncertain is True

    # A real read failure: the store path is now a directory, so opening it
    # raises OSError. A load that could not read the file proves nothing.
    good_bytes = store.path.read_bytes()
    store.path.unlink()
    store.path.mkdir()
    with pytest.raises(OSError):
        store.load()
    assert publication.uncertain is True
    assert publication.token is None

    # Once the file can be read again, the next load recovers the fence.
    store.path.rmdir()
    store.path.write_bytes(good_bytes)
    assert _tool_state(store) == "allow"
    assert publication.uncertain is False
    assert publication.token is not None


def _write_corrupt_store(store: MCPPermissionStore) -> None:
    store.path.write_text("{not json", encoding="utf-8")


def test_corrupt_file_reset_publishes_only_after_the_backup_landed(tmp_path):
    """The load that resets a corrupt file publishes no token over the defaults."""
    store = _store(tmp_path)
    _write_corrupt_store(store)
    publication = store._permission_publication

    payload = store.load()
    assert payload["profiles"]["default"]["servers"] == {}
    assert store.path.with_suffix(".json.bak").read_text(encoding="utf-8") == (
        "{not json"
    )
    assert publication.token is None
    assert publication.pending is False

    # The backup landed, so the next load sees no file: a known state.
    store.load()
    assert publication.token is not None


def test_corrupt_file_publishes_no_token_while_its_backup_keeps_failing(tmp_path):
    """A real OSError from the backup (``.bak`` is a non-empty directory)."""
    store = _store(tmp_path)
    _write_corrupt_store(store)
    backup = store.path.with_suffix(".json.bak")
    backup.mkdir()
    (backup / "occupied").write_text("x", encoding="utf-8")
    publication = store._permission_publication

    for _ in range(2):
        payload = store.load()
        assert payload["profiles"]["default"]["servers"] == {}
        assert store.path.read_text(encoding="utf-8") == "{not json"
        assert publication.token is None
        assert publication.pending is False
        assert publication.uncertain is False


def test_corrupt_file_backup_failing_uncertainly_fences_without_sticking(
    tmp_path, monkeypatch
):
    """A non-OSError from the backup leaves the fence uncertain, never stuck pending.

    The refusal is the one ``check_destination`` raises before the replace,
    which leaves no native state behind (unlike ``raw_publication_uncertain``,
    whose ``state.uncertain`` would refuse the next scope), so the next load's
    real backup can land.
    """
    store = _store(tmp_path)
    _write_corrupt_store(store)
    publication = store._permission_publication

    def refused_backup(source):
        raise bootstrap.RecoveryRequired("raw_entry_identity_changed")

    with monkeypatch.context() as patch:
        patch.setattr(mcp_sources, "backup_corrupt", refused_backup)
        with pytest.raises(bootstrap.RecoveryRequired):
            store.load()
    assert publication.uncertain is True
    assert publication.pending is False
    assert publication.token is None
    assert store._mcp_persistence_error is None

    # The real backup re-arms ``pending`` until its native close, so the load
    # that lands it publishes nothing; the one after it reads no file.
    store.load()
    assert publication.token is None
    store.load()
    assert publication.token is not None
    assert publication.uncertain is False


def _hook_permission(store: MCPPermissionStore):
    """A real ``MCPHookPermission`` over the real store.

    The selection and grant holders are fakes, but the grant's ``check`` re-reads
    the real store and refuses unless the tool is still allowed there, as the
    provider's passive re-check does.
    """
    from tldw_chatbook.Agents.hooks_v2.mcp_executor import MCPHookPermission

    def check_policy():
        if _tool_state(store) != "allow":
            raise PermissionError("tool no longer allowed")

    provider = object()
    tool = SimpleNamespace(server_key=SERVER_KEY, name=TOOL_NAME)
    selection = SimpleNamespace(
        provider=provider,
        entry=(tool,),
        service=SimpleNamespace(_permission_store=store, _session_approvals=set()),
        check_memory=lambda: None,
    )
    grant = SimpleNamespace(
        provider=provider,
        tool=tool,
        decision="allowed",
        profile={},
        check=check_policy,
    )
    return MCPHookPermission(selection, grant)


def test_hook_grant_is_off_while_uncertain_and_back_after_revalidation(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    store = _store(tmp_path)
    _allow(store)
    permission = _hook_permission(store)
    permission.refresh()
    permission.check_memory()

    _fail_next_json_dump(monkeypatch)
    with pytest.raises(OSError, match="No space left"):
        store.set_tool_state(SERVER_KEY, OTHER_TOOL, "deny")

    # While the failed write is unresolved the earlier grant is refused.
    with pytest.raises(PermissionError, match="hook_mcp_original_permission_changed"):
        permission.check_memory()

    # Dev refused here for the rest of the process
    # (hook_mcp_permission_publication_unavailable). The refresh's own load
    # re-reads the file, and the grant re-checks the policy found there.
    permission.refresh()
    permission.check_memory()

    # Recovery never outlives the policy: a successful revocation refuses
    # both the held grant and its re-check.
    store.set_tool_state(SERVER_KEY, TOOL_NAME, "deny")
    with pytest.raises(PermissionError):
        permission.check_memory()
    with pytest.raises(PermissionError, match="tool no longer allowed"):
        permission.refresh()
