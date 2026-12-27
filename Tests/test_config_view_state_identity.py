"""TASK-48853: saving view state is no change of source for running work."""

import threading

import pytest

from Tests.Backup_Recovery.config_test_support import select_config_source
from tldw_chatbook import config as config_module


@pytest.fixture
def saved_config(tmp_path, monkeypatch):
    target = tmp_path / "config.toml"
    select_config_source(monkeypatch, target, globals())
    target.write_text('[general]\nnote = "a"\n[tools]\ncalculator_enabled = true\n')
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    return target


def _moved(write):
    """Whether ``write`` moved the source identity; it always moves the other."""
    source = config_module.config_source_identity()
    current = config_module.current_config_identity()
    assert write()
    assert config_module.current_config_identity() != current
    return config_module.config_source_identity() != source


def _save(section, key, value):
    return lambda: config_module.save_setting_to_cli_config(section, key, value)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("console.rail_state", "console_rail_state:x", {"right_open": True}),
        ("console.conversation_browser", "expanded_workspace_ids", ["w"]),
        ("console.onboarding", "fleet_coachmark_seen", True),
        ("file_notes", "browse", "/x"),
        ("filepicker", "recent_default", [{"path": "/x"}]),
        ("general", "default_theme", "nord"),
        ("home.rail_state.sections", "recent", False),
        ("home.kanban_widget", "selection", {"board_key": "b"}),
        ("kanban", "last_board_key", "b"),
        ("lab", "collapsed_rails", ["left"]),
        ("library.rail_state", "lifecycle", "done"),
        ("library.search", "history", ["q"]),
        ("library.reader", "library_open", False),
        *(
            (f"library.{name}_reader", "items_open", False)
            for name in (
                "artifacts",
                "collections",
                "conversations",
                "media",
                "notes",
                "prompts",
                "skills",
            )
        ),
        ("library.notes_reader", "files_tree_open", False),
        ("library.ingest", "last_directory", "/x"),
        ("library.notes_import", "last_directory", "/x"),
        ("library.notes_sync", "last_directory", "/x"),
        ("logs", "last_filter", "x"),
        ("mcp.hub_state", "advanced_open", True),
        ("persona_buddy", "collapsed", True),
        ("watchlists", "collapsed_regions", ["items"]),
    ],
)
def test_view_state_keeps_the_source_identity(saved_config, section, key, value):
    assert not _moved(_save(section, key, value))


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("tools", "calculator_enabled", False),
        ("tools", "calculator_enabled", True),  # the value it already had
        ("console", "agent_runtime", True),
        ("console.onboarding", "first_send_completed", True),
        ("general", "users_name", "someone_else"),
        ("file_notes", "root", "/elsewhere"),
        ("kanban", "backlog_projects", ["/elsewhere"]),
        ("library.ingest", "backend", "server"),
        ("mcp", "expose_local_tools", True),
        ("database", "chachanotes_db_path", "/elsewhere/chat.db"),
        ("api_settings.openai", "model", "other"),
    ],
)
def test_any_other_setting_moves_the_source_identity(saved_config, section, key, value):
    assert _moved(_save(section, key, value))


def test_an_empty_table_is_no_difference(saved_config):
    saved_config.write_text("[tools]\ncalculator_enabled = true\n[logs]\n")
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    assert not _moved(_save("logs", "last_filter", "x"))


def test_the_rule_holds_for_an_encrypted_config(saved_config, monkeypatch):
    # Every encrypted write makes a new salted password verifier.
    monkeypatch.setattr(config_module, "_ENCRYPTION_PASSWORD", None)
    saved_config.write_text('[api_settings.openai]\napi_key = "sk-test-only"\n')
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    assert config_module.enable_config_encryption("private-test-password")
    assert "sk-test-only" not in saved_config.read_text()
    assert not _moved(_save("console.rail_state", "k", {"right_open": True}))
    assert _moved(_save("tools", "calculator_enabled", False))
    assert _moved(_save("encryption", "password_verifier", "other"))


def test_a_write_that_mixes_view_state_with_a_setting_moves_it(saved_config):
    assert _moved(
        lambda: config_module.save_settings_to_cli_config(
            {"general": {"default_theme": "nord", "note": "b"}}
        )
    )


def test_deleting_view_state_keeps_it_and_deleting_a_setting_moves_it(saved_config):
    _save("console.rail_state", "k", {"right_open": True})()
    delete = config_module.delete_settings_from_cli_config
    assert not _moved(lambda: delete("console.rail_state", ["k"]))
    assert _moved(lambda: delete("tools", ["calculator_enabled"]))


@pytest.mark.parametrize(
    "edit",
    ["[tools]\ncalculator_enabled = false\n", '[general]\ndata_dir = "/elsewhere"\n'],
)
def test_a_view_state_save_that_brings_in_an_outside_edit_moves_it(saved_config, edit):
    # A save re-reads the file, so it installs what another program wrote to it.
    saved_config.write_text(edit)
    assert _moved(_save("console.rail_state", "k", {"right_open": True}))


def test_an_outside_edit_already_in_force_is_not_noticed_by_a_view_state_save(
    saved_config,
):
    # A read took the edit up without a new generation, so running work already
    # has it; the rail save that follows changes nothing of it (ADR-285).
    saved_config.write_text("[tools]\ncalculator_enabled = false\n")
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    assert not _moved(_save("console.rail_state", "k", {"right_open": True}))


def test_a_workflow_keeps_its_policy_across_a_view_state_save(
    saved_config, monkeypatch
):
    from tldw_chatbook.Agents import workflow_phase

    monkeypatch.setattr(workflow_phase, "config", config_module)
    policy = workflow_phase.workflow_policy_identity()
    _save("console.rail_state", "k", {"right_open": True})()
    assert workflow_phase.workflow_policy_identity() == policy
    _save("tools", "calculator_enabled", False)()
    assert workflow_phase.workflow_policy_identity() != policy


@pytest.fixture
def settings_check():
    import tldw_chatbook.app_service_wiring  # noqa: F401 - imports the next one
    from tldw_chatbook.app_skill_wiring import _config_settings_current

    return lambda: _config_settings_current(config_module)


def test_the_settings_check_passes_a_view_state_save_all_the_way(
    saved_config, settings_check, monkeypatch
):
    before, checks = settings_check(), []
    original = config_module._install_bootstrap_cache_from_raw

    def installing(*args, **kwargs):
        # The save has emptied the cache; the check runs on another thread.
        assert config_module._CONFIG_CACHE is None

        def check():
            during = settings_check()
            checks.extend([before(), during(), during])

        reader = threading.Thread(target=check)
        reader.start()
        reader.join(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(config_module, "_install_bootstrap_cache_from_raw", installing)
    _save("console.rail_state", "k", {"right_open": True})()
    assert checks[:2] == [True, True]
    during = checks[2]
    assert before() and during()
    # A plain read takes an outside edit up without a new generation.
    saved_config.write_text("[tools]\ncalculator_enabled = false\n")
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    assert not before() and not during()


@pytest.mark.parametrize("emptied_by", ["unreadable-file", "password"])
def test_the_settings_check_refuses_a_cache_that_no_save_emptied(
    saved_config, settings_check, monkeypatch, emptied_by
):
    monkeypatch.setattr(config_module, "_ENCRYPTION_PASSWORD", None)
    before = settings_check()
    assert before()
    if emptied_by == "password":
        config_module.set_encryption_password("private-test-password")
    else:
        saved_config.write_bytes(b'[general]\nnote = "\xff"\n')
        config_module.load_settings(force_reload=True)  # now serves the defaults
    assert config_module._CONFIG_CACHE is None
    assert not before()
    with config_module._config_write_lock(saved_config):
        assert not before()  # this thread's own write is no other one's save
    # A check made on the empty cache starts from the first config installed.
    cold = settings_check()
    assert cold()
    for enabled, same in (("true", True), ("false", False)):
        saved_config.write_text(f"[tools]\ncalculator_enabled = {enabled}\n")
        config_module.load_cli_config_and_ensure_existence(force_reload=True)
        assert cold() is same
    assert not before()


def test_another_config_file_moves_it(saved_config, tmp_path, monkeypatch):
    before = config_module.config_source_identity()
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(tmp_path / "other.toml"))
    assert config_module.config_source_identity() != before


def test_a_failed_publish_leaves_it(saved_config, monkeypatch):
    before = config_module.config_source_identity()

    def fail(*args, **kwargs):
        raise ValueError("settings rebuild failed")

    monkeypatch.setattr(config_module, "load_settings", fail)
    config_module.save_setting_to_cli_config("tools", "calculator_enabled", False)
    assert config_module.config_source_identity() == before
