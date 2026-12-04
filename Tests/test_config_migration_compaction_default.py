"""TASK-38574: config schema v2 migrates untouched ask → automatic, once."""
from tldw_chatbook import config
from tldw_chatbook.Chat.console_context_policy import (
    ConsoleContextPolicyDefaults,
    ContextCompactionMode,
)


def _cfg(mode: str, version: int) -> dict:
    return {
        "config_schema_version": version,
        "console": {"compaction_mode": mode},
    }


def test_policy_default_is_automatic():
    assert (
        ConsoleContextPolicyDefaults().compaction_mode
        is ContextCompactionMode.AUTOMATIC
    )


def test_template_defaults_to_automatic():
    assert config.DEFAULT_CONFIG_FROM_TOML["console"]["compaction_mode"] == "automatic"


def test_template_carries_current_schema_version():
    assert (
        config.DEFAULT_CONFIG_FROM_TOML["config_schema_version"]
        == config._CURRENT_CONFIG_SCHEMA_VERSION
    )


def test_migration_flips_untouched_ask():
    cfg = _cfg("ask", version=config._CURRENT_CONFIG_SCHEMA_VERSION - 1)
    # migrate_config_forward returns (migrated, changed, conflict) and works on
    # a copy -- rebind rather than expect in-place mutation.
    cfg, _changed, _conflict = config.migrate_config_forward(cfg)
    assert cfg["console"]["compaction_mode"] == "automatic"


def test_migration_leaves_off_and_existing_automatic():
    for mode in ("off", "automatic"):
        cfg = _cfg(mode, version=config._CURRENT_CONFIG_SCHEMA_VERSION - 1)
        cfg, _changed, _conflict = config.migrate_config_forward(cfg)
        assert cfg["console"]["compaction_mode"] == mode


def test_migration_never_reflips_deliberate_ask():
    cfg = _cfg("ask", version=config._CURRENT_CONFIG_SCHEMA_VERSION)
    cfg, _changed, _conflict = config.migrate_config_forward(cfg)
    assert cfg["console"]["compaction_mode"] == "ask"


def test_migration_idempotent():
    cfg = _cfg("ask", version=config._CURRENT_CONFIG_SCHEMA_VERSION - 1)
    cfg, _changed, _conflict = config.migrate_config_forward(cfg)
    first = cfg["console"]["compaction_mode"]
    cfg, _changed, _conflict = config.migrate_config_forward(cfg)
    assert cfg["console"]["compaction_mode"] == first == "automatic"
