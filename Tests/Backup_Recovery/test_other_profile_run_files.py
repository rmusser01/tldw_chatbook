"""Run files recorded as absent map to the same folders of another profile.

The ids of run-file rows are hashes of full paths, so a profile stored elsewhere
never has the archived ids. The real service runs are the ``*-sandbox`` cases in
``test_rollback_restored_run_files.py``.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from Tests.Backup_Recovery.test_archive_reader import sealed
from Tests.Backup_Recovery.test_restore_data_groups import _document
from tldw_chatbook.Agents.recovery import _RunLogs
from tldw_chatbook.Backup_Recovery.archive_reader import verify_sealed
from tldw_chatbook.Backup_Recovery.inventory import read_profile_config
from tldw_chatbook.Backup_Recovery.models import (
    DISCOVERY_CONTEXT_KEY,
    DiscoveryContext,
    Inventory,
    StorageItem,
)
from tldw_chatbook.Backup_Recovery.profile_paths import user_data_dir
from tldw_chatbook.Backup_Recovery.recovery_files import _tree_member_id
from tldw_chatbook.Backup_Recovery.restore_groups import (
    resolve_archive_groups,
    selected_absent_target_ids,
)
from tldw_chatbook.Backup_Recovery.restore_plan import RetainedConfig

_OWNER = "agents.history"


class _Profile:
    """A profile folder with its configuration and its real run-file discovery."""

    def __init__(self, folder: Path, profile_id: str, extra: str = ""):
        folder.mkdir(mode=0o700)
        self.path = folder / "config.toml"
        self.path.write_text(
            f'[general]\nusers_name="fixture"\n[paths]\ndata_dir="{folder / "data"}"\n'
            + extra
        )
        self.path.chmod(0o600)
        self.context = DiscoveryContext(self.path, profile_id)
        self.data = user_data_dir(read_profile_config(self.path))
        self.data.mkdir(parents=True, mode=0o700)

    def write(self, relative):
        path = self.data / relative
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.write_text("{}\n")
        path.chmod(0o600)
        return path

    def rows(self):
        config = read_profile_config(self.path)
        config[DISCOVERY_CONTEXT_KEY] = self.context
        # The absent databases of this fixture are reported without a path.
        return tuple(
            row for row in _RunLogs(_OWNER).discover(config) if row.path is not None
        )


def _archive(folder, source, extra_absent=()):
    """Seal the source's configuration and the run-file folders it did not have."""
    config_id = "profile:profile:config"
    absent = [row.logical_id for row in source.rows() if row.status == "unused"]
    document = _document(("config",)).model_dump(mode="json")
    config = source.path.read_bytes()
    document["format_version"] = 2
    document["group_scope"] = {
        "requested_groups": ["workspaces"],
        "effective_groups": ["workspaces"],
        "support_ids": [config_id],
    }
    document["owners"].append(
        {"owner_id": _OWNER, "schema_version": 1, "capabilities": []}
    )
    for key in (*absent, *extra_absent):
        document["producer_inventory"].append(
            {
                "logical_id": key,
                "owner_id": _OWNER,
                "status": "unused",
                "dependencies": [config_id],
            }
        )
        document["exclusions"].append({"logical_id": key, "reason": "unused"})

    def replace_document(value):
        import hashlib

        document["files"][0].update(
            size=len(config), sha256=hashlib.sha256(config).hexdigest()
        )
        value.clear()
        value.update(document)

    folder.mkdir()
    return sealed(folder, data=config, mutate=replace_document)


def _absent(archive, target):
    document = verify_sealed(archive)
    config_id = "profile:current:config"
    inventory = Inventory(
        (StorageItem("config", config_id, target.path, "included", ()), *target.rows()),
        True,
        "fixture",
        (),
    )
    relation = RetainedConfig(
        "profile:profile:config", config_id, target.path, "0" * 64
    )
    absent = selected_absent_target_ids(
        document,
        resolve_archive_groups(document, ("workspaces",)),
        inventory,
        (),
        (relation,),
        archive=archive,
    )
    return {row.path for row in inventory.items if row.logical_id in absent}


@pytest.fixture
def source(tmp_path):
    source = _Profile(tmp_path / "source", "profile")
    source.write("tool_sandbox/.agent-runs/run-1/events.jsonl")
    return source


def test_an_empty_sandbox_folder_has_nothing_to_remove(tmp_path, source):
    target = _Profile(tmp_path / "target", "current")
    (target.data / "tool_sandbox").mkdir(mode=0o700)
    assert _absent(_archive(tmp_path / "archive", source), target) == set()


def test_only_folders_that_the_source_did_not_have_are_removed(tmp_path, source):
    target = _Profile(tmp_path / "target", "current")
    target.write("tool_sandbox/.agent-runs/run-2/events.jsonl")
    removed = [
        target.write(".local-command-runs/run-3/logs.0001.txt"),
        target.write("agent_history/imports/events.jsonl"),
    ]
    expected = {
        path
        for leaf in removed
        for path in (leaf, *leaf.parents)
        if target.data in path.parents
    }
    assert _absent(_archive(tmp_path / "archive", source), target) == expected


@pytest.mark.parametrize(
    "case",
    ["source-elsewhere", "bound-folder", "target-custom-sandbox", "target-moved"],
)
def test_a_folder_that_is_not_at_its_known_place_is_refused(tmp_path, source, case):
    extra = ()
    custom = tmp_path / "custom"
    target = _Profile(
        tmp_path / "target",
        "current",
        f'[tools]\nfile_sandbox_root="{custom}"\n'
        if case == "target-custom-sandbox"
        else "",
    )
    target.write(".local-command-runs/run-3/logs.0001.txt")
    if case == "source-elsewhere":
        # The archived configuration does not name the folder of these ids.
        rows = source.rows()
        source.path.write_text(source.path.read_text().replace("data", "dat"))
        source.rows = lambda: rows
    elif case == "bound-folder":
        # A folder bound to a workspace of the source is no place of a profile.
        folder = tmp_path / "project" / ".agent-runs"
        extra = (_tree_member_id(source.context, _OWNER, folder, folder),)
    archive = _archive(tmp_path / "archive", source, extra)
    if case == "target-moved":
        rows = target.rows()
        target.path.write_text(target.path.read_text().replace("fixture", "other"))
        target.rows = lambda: rows
    with pytest.raises(ValueError, match="selected_absence_mapping_required"):
        _absent(archive, target)


def test_new_run_files_in_the_same_profile_are_removed_whole(tmp_path):
    source = _Profile(tmp_path / "source", "profile")
    archive = _archive(tmp_path / "archive", source)
    log = source.write(".local-command-runs/run-1/logs.0001.txt")
    source.context = DiscoveryContext(source.path, "current")
    assert _absent(archive, source) == {log, *log.parents[:2]}


@pytest.mark.parametrize("same_profile", [False, True])
@pytest.mark.parametrize("leaf", ["run-2/events.jsonl", None])
@pytest.mark.parametrize("folder", [".agent-runs", "skill_script_output"])
def test_a_folder_inside_the_kept_sandbox_is_not_removed(
    tmp_path, same_profile, leaf, folder
):
    """A rollback would need ``tool_sandbox`` itself in the safety copy.

    The safety copy cannot hold it, so a started Replace stopped for recovery.
    """
    source = _Profile(tmp_path / "source", "profile")
    archive = _archive(tmp_path / "archive", source)
    target = source if same_profile else _Profile(tmp_path / "target", "current")
    target.context = DiscoveryContext(target.path, "current")
    if leaf is None:
        (target.data / "tool_sandbox" / folder).mkdir(parents=True, mode=0o700)
    else:
        target.write(f"tool_sandbox/{folder}/{leaf}")
    with pytest.raises(ValueError, match="selected_absence_mapping_required"):
        _absent(archive, target)


def test_unreadable_settings_refuse_only_what_needs_them(tmp_path, source):
    target = _Profile(tmp_path / "target", "current")
    (target.data / "tool_sandbox").mkdir(mode=0o700)
    rows = target.rows()
    target.rows = lambda: rows
    target.path.write_text("not [ toml")
    with pytest.raises(ValueError, match="selected_absence_mapping_required"):
        _absent(_archive(tmp_path / "archive", source), target)
    # The archived ids fit the same profile without its settings.
    own = source.rows()
    archive = _archive(tmp_path / "own-archive", source)
    source.rows = lambda: tuple(
        replace(
            row,
            logical_id=row.logical_id.replace(":profile:", ":current:", 1),
            dependencies=("profile:current:config",),
        )
        for row in own
    )
    source.path.write_text("not [ toml")
    assert _absent(archive, source) == set()
