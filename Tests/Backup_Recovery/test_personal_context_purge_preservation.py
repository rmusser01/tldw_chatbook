"""Backup admission must not treat a purge registry as ordinary Sync history."""

import sqlite3
from contextlib import closing
from dataclasses import replace
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import pytest

from tldw_chatbook.Sync_Interop.recovery import recovery_adapters
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository


@pytest.fixture
def sync_path(tmp_path):
    path = tmp_path / "tldw_chatbook_sync_state.db"
    state = SyncStateRepository(path)
    try:
        state.restored_identity_counts()
    finally:
        state.close()
    return path


def test_current_sync_registry_without_purge_proof_is_valid_for_backup(sync_path):
    assert recovery_adapters()[0].validate(sync_path) == ()


def test_restore_staging_refuses_even_unpaired_purge_fence(sync_path):
    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate

    with closing(sqlite3.connect(sync_path)) as connection, connection:
        connection.execute(
            "INSERT INTO personal_context_purge_owner_fences VALUES (?, ?, ?)",
            ("/other/canonical.db", "profile", 1),
        )
    assert validate_candidate(
        recovery_adapters()[0], sync_path, Event(), migrate=False
    ) == ("personal_context_purge_proof_present",)


@pytest.fixture
def replacement_scope(sync_path, monkeypatch):
    from Tests.Backup_Recovery.test_core_owners import application_authority
    from tldw_chatbook.Backup_Recovery.control_records import UNBOUND_NAMESPACE
    from tldw_chatbook.Backup_Recovery.restore_plan import RestorePlan
    from tldw_chatbook.Backup_Recovery.models import Inventory

    # Both databases and the lifecycle lock live in the same held profile root.
    state = sync_path.parent / "profile"
    state.mkdir(mode=0o700)
    live = state / sync_path.name
    sync_path.rename(live)
    authority = application_authority(sync_path.parent, state, monkeypatch)
    plan = RestorePlan(
        "", "replace", (("sync", live),), (), (), "", target=Inventory((), True, "", ())
    )
    prepared = SimpleNamespace(
        artifacts=(SimpleNamespace(target=str(live)),), rollback_sources=()
    )
    return live, plan, prepared, authority.maintenance(("core", UNBOUND_NAMESPACE), 5)


def test_live_unpaired_or_terminal_proof_blocks_an_old_sync_restore(replacement_scope):
    from tldw_chatbook.Backup_Recovery.purge_preservation import guard_replacement

    path, plan, prepared, maintenance = replacement_scope
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "INSERT INTO personal_context_purge_owner_fences VALUES (?, ?, ?)",
            (str(path.with_name("tldw_chatbook_personal_context.db")), "profile", 1),
        )
    before = path.read_bytes()
    with maintenance as session, pytest.raises(ValueError, match="purge_proof_present"):
        with guard_replacement(plan, prepared, session):
            pytest.fail("the live fence reached publication")
    assert path.read_bytes() == before


def test_backup_guard_sees_a_fence_committed_only_to_wal(replacement_scope):
    from tldw_chatbook.Backup_Recovery.purge_preservation import guard_replacement

    path, plan, prepared, maintenance = replacement_scope
    before = path.read_bytes()
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import os
import sqlite3
import sys
os.umask(0o077)
db = sqlite3.connect(sys.argv[1])
db.execute("PRAGMA journal_mode=WAL")
db.execute("PRAGMA wal_autocheckpoint=0")
db.execute("INSERT INTO personal_context_purge_owner_fences VALUES ('canonical', 'profile', 1)")
db.commit()
os._exit(0)
""",
            str(path),
        ],
        check=True,
        timeout=10,
    )
    wal = path.with_name(path.name + "-wal")
    assert path.read_bytes() == before
    wal_before = wal.read_bytes()
    with maintenance as session, pytest.raises(ValueError, match="purge_proof_present"):
        with guard_replacement(plan, prepared, session):
            pytest.fail("the WAL-only fence reached publication")
    assert path.read_bytes() == before
    assert wal.read_bytes() == wal_before


def test_missing_registry_with_local_receipt_custody_fails_closed(replacement_scope):
    from tldw_chatbook.Backup_Recovery.purge_preservation import guard_replacement

    path, plan, prepared, maintenance = replacement_scope
    path.unlink()
    (path.parent / "personal_context_purge_receipts").mkdir(mode=0o700)
    with (
        maintenance as session,
        pytest.raises(ValueError, match="purge_proof_unavailable"),
    ):
        with guard_replacement(plan, prepared, session):
            pytest.fail("a missing registry was treated as verified absence")
    assert not path.exists()


def test_sync_only_replacement_also_refuses_the_canonical_fence(replacement_scope):
    from tldw_chatbook.Backup_Recovery.purge_preservation import guard_replacement
    from tldw_chatbook.Personal_Context.recovery import canonical_storage_catalogs
    from tldw_chatbook.Personal_Context.repository import SCHEMA_VERSION

    path, plan, prepared, maintenance = replacement_scope
    canonical = path.with_name("tldw_chatbook_personal_context.db")
    schema = next(
        sql
        for version, sql in canonical_storage_catalogs()
        if version == SCHEMA_VERSION
    )
    with closing(sqlite3.connect(canonical)) as connection, connection:
        for sql in sorted(schema, key=lambda row: not row.startswith("CREATE TABLE")):
            connection.execute(sql)
        connection.execute(
            "INSERT INTO personal_context_schema VALUES (1, ?)", (SCHEMA_VERSION,)
        )
        connection.execute(
            "INSERT INTO canonical_purge_fence VALUES (1, 'old-profile', 0, 1, 'journal')"
        )
    canonical.chmod(0o600)
    before = canonical.read_bytes()
    with maintenance as session, pytest.raises(ValueError, match="purge_proof_present"):
        with guard_replacement(plan, prepared, session):
            pytest.fail("the canonical fence reached publication")
    assert canonical.read_bytes() == before


def test_no_proof_restore_holds_the_purge_lock_through_its_body(replacement_scope):
    from tldw_chatbook.Backup_Recovery.purge_preservation import guard_replacement
    from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
    from tldw_chatbook.Personal_Context.purge_models import PersonalContextOwner

    path, plan, prepared, maintenance = replacement_scope
    owner = PersonalContextOwner(
        str(path.with_name("tldw_chatbook_personal_context.db")), "profile"
    )
    lock_path = PersonalContextLifecycle._lock_path(owner)
    state = SyncStateRepository(path)
    try:
        with PersonalContextLifecycle(state_repository=state).mutation(owner):
            pass
    finally:
        state.close()
    probe = """
import sys
from time import monotonic
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle, PersonalContextLifecycleBusy

with open(sys.argv[1], "r+b") as handle:
    try:
        PersonalContextLifecycle._acquire_os_lock(handle, monotonic())
    except PersonalContextLifecycleBusy:
        sys.exit(17)
"""
    with maintenance as session:
        with guard_replacement(plan, prepared, session):
            # Ordinary admission would stop the other process before flock.
            assert (
                subprocess.run(
                    [sys.executable, "-B", "-c", probe, str(lock_path)],
                    timeout=10,
                    check=False,
                ).returncode
                == 17
            )
        subprocess.run(
            [sys.executable, "-B", "-c", probe, str(lock_path)], timeout=10, check=True
        )


def _sync_state_item(root):
    from tldw_chatbook.Backup_Recovery.models import StorageItem

    # The replacement fixture remaps profile 'profile' to Local under live/data.
    profile = root / "data" / "Local"
    profile.mkdir(parents=True, mode=0o700)
    path = profile / "tldw_chatbook_sync_state.db"
    state = SyncStateRepository(path)
    try:
        state.restored_identity_counts()
    finally:
        state.close()
    return (
        StorageItem(
            "runtime.sync_state", "sync-data", profile, "included_directory", ()
        ),
        StorageItem("runtime.sync_state", "profile:profile:sync", path, "included", ()),
    )


@pytest.mark.parametrize(
    "fence_before", [None, "replacement", "rollback", "interrupted"]
)
def test_real_replacement_and_later_rollback_keep_purge_proof(
    tmp_path,
    monkeypatch,
    helper_resource_root,
    fence_before,
):
    from Tests.Backup_Recovery.test_held_sqlite_rollback import replacement_case
    from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
    from tldw_chatbook.Backup_Recovery import (
        bootstrap,
        credentials,
        crypto,
        replacement,
    )
    from tldw_chatbook.Backup_Recovery.journal import Journal
    from tldw_chatbook.Backup_Recovery.later_rollback import (
        execute_rollback,
        preview_rollback,
    )
    from tldw_chatbook.runtime_policy.server_credentials import (
        KeyringServerCredentialStore,
    )

    store = KeyringServerCredentialStore(keyring_backend=FakeKeyring())
    monkeypatch.setattr(credentials, "_credential_store", lambda: store)
    monkeypatch.setattr(crypto, "_package_resource_root", lambda: helper_resource_root)
    with replacement_case(
        tmp_path, monkeypatch, extras=_sync_state_item, prepared=False
    ) as case:
        candidate, plan, _, _, _, selector = case
        control = tmp_path / "control"
        plan = replace(
            plan, acknowledged_credential_issues=("credential_format_unreadable",)
        )
        live = dict(plan.restore)["profile:profile:sync"]
        original_inode = live.stat().st_ino
        original_config = selector.read_bytes()

        def write_fence():
            with closing(sqlite3.connect(live)) as connection, connection:
                connection.execute(
                    "INSERT INTO personal_context_purge_owner_fences VALUES (?, ?, ?)",
                    (
                        str(live.with_name("tldw_chatbook_personal_context.db")),
                        "profile",
                        1,
                    ),
                )

        def add_fence_after_review():
            prepare = Journal.prepare_publication

            def prepare_then_fence(*args, **kwargs):
                result = prepare(*args, **kwargs)
                write_fence()
                return result

            monkeypatch.setattr(Journal, "prepare_publication", prepare_then_fence)

        if fence_before == "replacement":
            add_fence_after_review()
            with pytest.raises(
                ValueError, match="^personal_context_purge_proof_present$"
            ):
                replacement.replace(
                    plan,
                    candidate,
                    control_root=control,
                    rollback_password=b"original",
                    cancel=Event(),
                )
            assert live.stat().st_ino == original_inode
            assert selector.read_bytes() == original_config
            with closing(sqlite3.connect(live)) as connection:
                assert connection.execute(
                    "SELECT purge_generation FROM personal_context_purge_owner_fences"
                ).fetchone() == (1,)
            assert bootstrap.startup_permission(
                selector, bootstrap.default_bootstrap_root()
            ) == (True, "startup_allowed")
            return

        if fence_before == "interrupted":
            from tldw_chatbook.Backup_Recovery import publication

            def interrupt(*args, **kwargs):
                raise KeyboardInterrupt

            with monkeypatch.context() as scoped:
                scoped.setattr(publication, "finalize_candidate", interrupt)
                with pytest.raises(KeyboardInterrupt):
                    replacement.replace(
                        plan,
                        candidate,
                        control_root=control,
                        rollback_password=b"original",
                        cancel=Event(),
                    )
            assert live.stat().st_ino != original_inode
            assert bootstrap.startup_permission(
                selector, bootstrap.default_bootstrap_root()
            ) == (False, "recovery_pending")
            pending, _ = bootstrap._records(bootstrap.default_bootstrap_root())
            (entry,) = pending
            assert (
                replacement.recover_replacement(
                    entry["operation_id"],
                    control_root=control,
                    action="rollback",
                    rollback_password=b"original",
                    cancel=Event(),
                )
                == "rolled_back"
            )
            assert live.stat().st_ino == original_inode
            assert selector.read_bytes() == original_config
            assert bootstrap.startup_permission(
                selector, bootstrap.default_bootstrap_root()
            ) == (True, "startup_allowed")
            return

        operation = replacement.replace(
            plan,
            candidate,
            control_root=control,
            rollback_password=b"original",
            cancel=Event(),
        )
        assert live.stat().st_ino != original_inode
        rollback = preview_rollback(
            operation,
            control_root=control,
            old_password=b"original",
            target=plan.target,
            cancel=Event(),
        )

        def roll_back():
            return execute_rollback(
                operation,
                control_root=control,
                old_password=b"original",
                new_password=b"new",
                approved_plan=rollback,
                cancel=Event(),
            )

        if fence_before == "rollback":
            installed_inode = live.stat().st_ino
            add_fence_after_review()
            with pytest.raises(ValueError, match="purge_proof_present"):
                roll_back()
            assert live.stat().st_ino == installed_inode
            with closing(sqlite3.connect(live)) as connection:
                assert connection.execute(
                    "SELECT purge_generation FROM personal_context_purge_owner_fences"
                ).fetchone() == (1,)
            return

        assert roll_back() != operation
        assert selector.read_bytes() == original_config
        with closing(sqlite3.connect(live)) as connection:
            assert (
                connection.execute(
                    "SELECT 1 FROM personal_context_purge_owner_fences"
                ).fetchone()
                is None
            )
