"""The named-profile prompt exporter shares the application's storage base."""

import json
from contextlib import closing

import pytest

from Helper_Scripts.Prompts import Prompts_Dump
from Tests.Backup_Recovery.config_test_support import select_config_source
from tldw_chatbook.DB.private_sqlite import connect_private_sqlite


@pytest.mark.parametrize("root_kind", ["fallback", "explicit"])
@pytest.mark.parametrize("filename", ["prompts.db", "tldw_chatbook_prompts.db"])
def test_named_profile_export_uses_selected_storage(
    tmp_path, monkeypatch, root_kind, filename
):
    home = tmp_path / "home"
    home.mkdir()
    base = home / ".tldw_cli-data" if root_kind == "fallback" else tmp_path / "custom"
    profile = base / "alice"
    profile.mkdir(parents=True)
    expected = profile / filename
    with closing(connect_private_sqlite("db.prompts.primary", expected)) as db, db:
        db.execute("CREATE TABLE export_probe (value TEXT)")
    # TASK-45911: the per-test redirect refuses the collection-time config
    # source (raw_source_selection_changed), and the data-directory guard
    # refuses patched config readers (config_directory_selection_changed),
    # so the current user and the explicit root are real settings in a
    # config of this test's own. The exporter binds get_user_data_dir at
    # import, so it is bound to that source too.
    settings = ["[general]", 'users_name = "current-user"']
    if root_kind == "explicit":
        settings += ["[paths]", f"data_dir = {json.dumps(str(base))}"]
    scratch_config = tmp_path / "config" / "config.toml"
    scratch_config.parent.mkdir()
    scratch_config.write_text("\n".join(settings) + "\n", encoding="utf-8")
    select_config_source(monkeypatch, scratch_config, vars(Prompts_Dump))
    monkeypatch.setenv("HOME", str(home))

    assert Prompts_Dump.get_user_db_path("alice") == expected
    assert not (home / ".local").exists()
