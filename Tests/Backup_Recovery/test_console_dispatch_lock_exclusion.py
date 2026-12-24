"""TASK-33621.195 AC#10: backups exclude the per-reply Console dispatch locks.

The lock files are a live process's liveness state (a crash releases them),
so no capture may carry one and no restore may bring one back.
"""

import pytest

from Tests.Backup_Recovery.test_startup_scaffolding_discovery import _discover, profile
from tldw_chatbook.Chat.console_dispatch_repository import (
    CONSOLE_DISPATCH_LOCK_DIRECTORY as LOCK_DIRECTORY_NAME,
)
from tldw_chatbook.Utils.instance_lock import keyed_lock_file_name as lock_file_name

__all__ = ["profile"]  # the shared fixture

OWNER = "runtime.console_dispatch_locks"


@pytest.mark.parametrize("kind", ["absent", "empty", "locks", "file", "symlink"])
def test_the_lock_directory_beside_the_database_is_excluded(profile, kind):
    from tldw_chatbook.Backup_Recovery.profile_paths import database_path

    config, parent = profile
    root = database_path(config, "chachanotes_db_path").parent / LOCK_DIRECTORY_NAME
    assert root == parent / LOCK_DIRECTORY_NAME  # beside the default database
    if kind in {"empty", "locks"}:
        root.mkdir(mode=0o700)
        if kind == "locks":
            (root / lock_file_name("assistant-1")).write_bytes(b"")
            (root / lock_file_name("assistant-2")).write_bytes(b"")
    elif kind == "file":
        root.write_bytes(b"wrong kind")
    elif kind == "symlink":
        root.symlink_to(parent, target_is_directory=True)

    items = _discover(config, OWNER)

    expected = "unsupported" if kind in {"file", "symlink"} else "intentionally_excluded"
    assert len(items) == 1 and items[0].status == expected
    assert items[0].path == root


def test_the_owner_is_a_labelled_nonselectable_runtime_exclusion():
    from tldw_chatbook.Backup_Recovery import recovery_service
    from tldw_chatbook.Backup_Recovery.config_adapter import recovery_adapters
    from tldw_chatbook.Backup_Recovery.data_groups import group_for_owner

    owner = next(item for item in recovery_adapters() if item.owner_id == OWNER)
    assert owner.leaf == LOCK_DIRECTORY_NAME
    assert group_for_owner(OWNER) is None
    assert recovery_service._OWNER_LABELS[OWNER] == "Console reply locks"
