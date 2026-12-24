"""Test profile selection must create a new source, not weaken an old one."""

import pytest

from Tests.Backup_Recovery import config_test_support
from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired


def test_selected_config_uses_real_custody_and_refuses_later_retarget(
    tmp_path, monkeypatch
):
    select = getattr(config_test_support, "select_config_source", None)
    assert callable(select), "explicit test profile selection helper is missing"
    from tldw_chatbook import config

    namespace = {"config": config, "read": config.get_cli_setting}
    target = tmp_path / "selected.toml"
    target.write_text('[general]\nusers_name = "Selected"\n', encoding="utf-8")
    source = select(monkeypatch, target, namespace)
    assert namespace["read"]("general", "users_name") == "Selected"
    assert namespace["config"] is source

    other = tmp_path / "other.toml"
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(other))
    with pytest.raises(RecoveryRequired, match="raw_source_selection_changed"):
        source.load_cli_config_and_ensure_existence(force_reload=True)
    assert not other.exists()


def test_selection_releases_only_the_startup_admission_it_added(tmp_path):
    """TASK-39059: a fresh-HOME selection's config import files a startup
    admission for its own bootstrap root, and nothing released it before
    process exit, so an in-process RuntimeMaintenance backup after such tests
    refused (``runtime_startup_scope_unqualified``). A nested selection on
    the same root adds none, so it releases none."""
    from tldw_chatbook.Backup_Recovery import storage_admission as storage

    for name in ("outer.toml", "inner.toml"):
        (tmp_path / name).write_text('[general]\nusers_name = "Selected"\n')
    before = dict(storage._startups)
    with pytest.MonkeyPatch.context() as outer:
        config_test_support.select_config_source(outer, tmp_path / "outer.toml")
        added = dict(storage._startups)
        with pytest.MonkeyPatch.context() as inner:
            config_test_support.select_config_source(inner, tmp_path / "inner.toml")
        after_inner = dict(storage._startups)
    config_test_support.restore_config_source_consumers()

    # (admissions added, the inner undo kept the outer's, all released)
    assert (len(added.keys() - before.keys()), after_inner == added) == (1, True)
    assert storage._startups == before


@pytest.mark.bootstrap_profile
def test_selection_in_the_bootstrap_profile_keeps_the_process_admission(tmp_path):
    """TASK-39059: the process's own startup admission was not added by the
    selection, so undoing the selection must leave it in place."""
    from tldw_chatbook.Backup_Recovery import storage_admission as storage

    before = dict(storage._startups)
    assert before
    with pytest.MonkeyPatch.context() as selected:
        config_test_support.select_config_source(selected, tmp_path / "selected.toml")
        during = dict(storage._startups)
    config_test_support.restore_config_source_consumers()

    assert (during, storage._startups) == (before, before)


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("nested", [False, True])
def test_newly_imported_guarded_consumer_restores_after_source_teardown(
    tmp_path, monkeypatch, nested
):
    """A real getter imported during selection must work in the next lifetime."""
    import importlib
    import sys

    from tldw_chatbook import TTS, config

    expected = config.get_user_data_dir()
    consumer_name = "tldw_chatbook.TTS.adapter_bootstrap"
    monkeypatch.delitem(sys.modules, consumer_name, raising=False)
    # Preserve an existing package binding independently of the selected scope.
    monkeypatch.setattr(
        TTS, "adapter_bootstrap", getattr(TTS, "adapter_bootstrap", None), raising=False
    )
    with pytest.MonkeyPatch.context() as selected_patch:
        first = config_test_support.select_config_source(
            selected_patch, tmp_path / "first.toml"
        )
        consumer = importlib.import_module(consumer_name)
        # Import aliases and module imports share the same owned lifetime.
        consumer._test_data_dir_alias = consumer.get_user_data_dir
        consumer._test_config_source = sys.modules[config.__name__]
        consumer._test_unrelated = object()
        unrelated = consumer._test_unrelated
        if nested:
            config_test_support.select_config_source(
                selected_patch, tmp_path / "second.toml", vars(consumer)
            )
            assert consumer._test_config_source is not first
        retired_getter = consumer.get_user_data_dir
        assert consumer.get_user_data_dir() == expected

    config_test_support.restore_config_source_consumers()

    assert consumer.get_user_data_dir() == expected
    assert consumer._test_data_dir_alias() == expected
    assert consumer._test_config_source is config
    assert consumer._test_unrelated is unrelated
    # Cleanup restores consumers; it never makes a retired wrapper admissible.
    with pytest.raises(RecoveryRequired, match="^config_source_not_installed$"):
        retired_getter()
    for name in ("_test_data_dir_alias", "_test_config_source", "_test_unrelated"):
        delattr(consumer, name)


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("nested", [False, True])
def test_newly_imported_consumer_still_catches_config_errors_after_teardown(
    tmp_path, monkeypatch, nested
):
    """Restore real error-catching consumers with their config functions."""
    import importlib
    import sys

    from tldw_chatbook import Chat, config

    consumer_name = "tldw_chatbook.Chat.provider_readiness"
    monkeypatch.delitem(sys.modules, consumer_name, raising=False)
    monkeypatch.setattr(
        Chat,
        "provider_readiness",
        getattr(Chat, "provider_readiness", None),
        raising=False,
    )
    malformed = {"api_settings": {"moonshot": "not a table"}}
    with pytest.MonkeyPatch.context() as selected_patch:
        config_test_support.select_config_source(
            selected_patch, tmp_path / "first.toml"
        )
        consumer = importlib.import_module(consumer_name)
        consumer._test_error_alias = consumer.ProviderSettingsError
        consumer._test_library_class = ValueError
        if nested:
            config_test_support.select_config_source(
                selected_patch, tmp_path / "second.toml", vars(consumer)
            )
        before = consumer.get_provider_readiness("Moonshot", malformed, environ={})
        assert not before.ready and before.reason == "Invalid provider settings"

    config_test_support.restore_config_source_consumers()

    try:
        after = consumer.get_provider_readiness("Moonshot", malformed, environ={})
        assert after == before
        assert consumer.ProviderSettingsError is config.ProviderSettingsError
        assert consumer._test_error_alias is config.ProviderSettingsError
        assert consumer._test_library_class is ValueError
    finally:
        del consumer._test_error_alias
        del consumer._test_library_class


def _make_fake_config_pair(module_name: str = "tldw_chatbook.config"):
    """Build a synthetic (retired, fresh) config ModuleType pair for unit tests."""
    from types import ModuleType
    from typing import Any

    def _build(tag: str) -> Any:
        mod: Any = ModuleType(module_name)

        def get_cli_setting(section: str, key: str) -> str:
            return f"{tag}:{section}.{key}"

        class ProviderSettingsError(Exception):
            pass

        def _make_factory_helper(label: str):
            def _impl() -> str:
                return f"{label}:factory"

            _impl.__module__ = module_name
            return _impl

        get_cli_setting.__module__ = module_name
        ProviderSettingsError.__module__ = module_name
        mod.get_cli_setting = get_cli_setting
        mod.ProviderSettingsError = ProviderSettingsError
        mod.my_helper = _make_factory_helper(tag)
        return mod

    return _build("retired"), _build("fresh")


def _install_synthetic_selection(monkeypatch, retired, fresh):
    """Stub install_config_source to register ``(retired, fresh)`` without touching disk."""
    import sys

    installs = list(config_test_support._CONFIG_SOURCE_INSTALLS)
    monkeypatch.setattr(config_test_support, "_CONFIG_SOURCE_INSTALLS", installs)
    monkeypatch.setitem(sys.modules, fresh.__name__, retired)

    def _fake_install(mp):
        mp.setitem(sys.modules, fresh.__name__, fresh)
        installs.append((retired, fresh, set()))
        return fresh

    monkeypatch.setattr(config_test_support, "install_config_source", _fake_install)


def test_find_and_assert_stale_config_bindings_report_exact_symbols(monkeypatch):
    """find_stale_config_bindings and StaleConfigBindingError name every retired binding."""
    import sys
    from types import ModuleType
    from typing import Any

    retired, fresh = _make_fake_config_pair()
    _install_synthetic_selection(monkeypatch, retired, fresh)

    consumer: Any = ModuleType("tldw_chatbook._synthetic_pkg.consumer")
    consumer.config = retired
    consumer.get_cli_setting = retired.get_cli_setting
    consumer.read_alias = retired.get_cli_setting
    consumer.ProviderSettingsError = retired.ProviderSettingsError
    consumer.unrelated = object()
    monkeypatch.setitem(sys.modules, consumer.__name__, consumer)

    source = config_test_support.select_config_source(monkeypatch, None)
    assert source is fresh

    stale = config_test_support.find_stale_config_bindings(
        source, targets=(consumer, source, retired)
    )
    assert stale == [
        config_test_support.StaleConfigBinding(
            module_name=consumer.__name__,
            attribute="ProviderSettingsError",
            symbol="ProviderSettingsError",
            retired_source_id=id(retired),
        ),
        config_test_support.StaleConfigBinding(
            module_name=consumer.__name__,
            attribute="config",
            symbol="<module>",
            retired_source_id=id(retired),
        ),
        config_test_support.StaleConfigBinding(
            module_name=consumer.__name__,
            attribute="get_cli_setting",
            symbol="get_cli_setting",
            retired_source_id=id(retired),
        ),
        config_test_support.StaleConfigBinding(
            module_name=consumer.__name__,
            attribute="read_alias",
            symbol="get_cli_setting",
            retired_source_id=id(retired),
        ),
    ]

    with pytest.raises(config_test_support.StaleConfigBindingError) as exc_info:
        config_test_support.assert_no_stale_config_bindings(source, consumer)

    message = str(exc_info.value)
    assert f"{consumer.__name__}.config -> config.<module>" in message
    assert f"{consumer.__name__}.get_cli_setting -> config.get_cli_setting" in message
    assert f"{consumer.__name__}.read_alias -> config.get_cli_setting" in message
    assert (
        f"{consumer.__name__}.ProviderSettingsError -> config.ProviderSettingsError"
        in message
    )
    assert "rebind_modules=" in message
    assert "select_config_source" in message


def test_select_config_source_accepts_module_directly_and_restores_on_undo(monkeypatch):
    """Passing a ModuleType to select_config_source rebinds via setattr and undoes cleanly."""
    import sys
    from types import ModuleType
    from typing import Any

    retired, fresh = _make_fake_config_pair()
    _install_synthetic_selection(monkeypatch, retired, fresh)

    consumer: Any = ModuleType("tldw_chatbook._synthetic_direct.mod")
    consumer.config = retired
    consumer.read = retired.get_cli_setting
    monkeypatch.setitem(sys.modules, consumer.__name__, consumer)

    with pytest.MonkeyPatch.context() as scoped:
        source = config_test_support.select_config_source(
            scoped, None, consumer, check_stale=(consumer,)
        )
        assert source is fresh
        assert consumer.config is fresh
        assert consumer.read is fresh.get_cli_setting
        assert consumer.read("general", "name") == "fresh:general.name"

    assert consumer.config is retired
    assert consumer.read is retired.get_cli_setting


def test_select_config_source_rebind_modules_and_check_stale_with_prefix_and_module(
    monkeypatch,
):
    """rebind_modules supports both ModuleType and package prefixes with clean undo."""
    import sys
    from types import ModuleType
    from typing import Any

    retired, fresh = _make_fake_config_pair()
    _install_synthetic_selection(monkeypatch, retired, fresh)

    pkg: Any = ModuleType("tldw_chatbook._synth_pkg")
    pkg.get_cli_setting = retired.get_cli_setting
    child: Any = ModuleType("tldw_chatbook._synth_pkg.child")
    child.read_setting = retired.get_cli_setting
    sibling: Any = ModuleType("tldw_chatbook._synth_pkg_other")
    sibling.get_cli_setting = retired.get_cli_setting
    explicit_mod: Any = ModuleType("tldw_chatbook._synth_explicit")
    explicit_mod.config = retired

    for mod in (pkg, child, sibling, explicit_mod):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    with pytest.MonkeyPatch.context() as scoped:
        # Unbound check_stale fails loud.
        with pytest.raises(config_test_support.StaleConfigBindingError) as exc_info:
            config_test_support.select_config_source(
                scoped, None, check_stale=("tldw_chatbook._synth_pkg",)
            )
        assert "tldw_chatbook._synth_pkg.get_cli_setting" in str(exc_info.value)
        assert "tldw_chatbook._synth_pkg.child.read_setting" in str(exc_info.value)
        assert "tldw_chatbook._synth_pkg_other" not in str(exc_info.value)

    with pytest.MonkeyPatch.context() as scoped:
        source = config_test_support.select_config_source(
            scoped,
            None,
            rebind_modules=("tldw_chatbook._synth_pkg", explicit_mod),
            check_stale=("tldw_chatbook._synth_pkg", explicit_mod),
        )
        assert source is fresh
        assert pkg.get_cli_setting is fresh.get_cli_setting
        assert child.read_setting is fresh.get_cli_setting
        assert explicit_mod.config is fresh
        # Sibling outside prefix was NOT touched.
        assert sibling.get_cli_setting is retired.get_cli_setting

    # Monkeypatch undo restores every rebound module cleanly.
    assert pkg.get_cli_setting is retired.get_cli_setting
    assert child.read_setting is retired.get_cli_setting
    assert explicit_mod.config is retired


def test_select_config_source_check_stale_true_scans_loaded_package(monkeypatch):
    """check_stale=True fails loud when any loaded tldw_chatbook.* module stays stale."""
    import sys
    from types import ModuleType
    from typing import Any

    retired, fresh = _make_fake_config_pair()
    _install_synthetic_selection(monkeypatch, retired, fresh)

    stale_mod: Any = ModuleType("tldw_chatbook._synth_scan_all.consumer")
    stale_mod.get_cli_setting = retired.get_cli_setting
    monkeypatch.setitem(sys.modules, stale_mod.__name__, stale_mod)

    with pytest.MonkeyPatch.context() as scoped:
        with pytest.raises(config_test_support.StaleConfigBindingError) as exc_info:
            config_test_support.select_config_source(scoped, None, check_stale=True)
        assert f"{stale_mod.__name__}.get_cli_setting" in str(exc_info.value)


def test_select_config_source_fail_on_empty_namespace_raises_value_error(monkeypatch):
    """fail_on_empty_namespace=True catches namespaces with zero config bindings."""
    from types import ModuleType
    from typing import Any

    retired, fresh = _make_fake_config_pair()
    _install_synthetic_selection(monkeypatch, retired, fresh)

    empty_dict = {"unrelated": 42}
    empty_mod: Any = ModuleType("tldw_chatbook._synth_empty.mod")
    empty_mod.unrelated = 42

    with pytest.MonkeyPatch.context() as scoped:
        with pytest.raises(ValueError, match="rebound 0 config bindings"):
            config_test_support.select_config_source(
                scoped, None, empty_dict, fail_on_empty_namespace=True
            )

    with pytest.MonkeyPatch.context() as scoped:
        with pytest.raises(ValueError, match="rebound 0 config bindings"):
            config_test_support.select_config_source(
                scoped, None, empty_mod, fail_on_empty_namespace=True
            )


def test_rebind_modules_handles_factory_export_and_preserves_functools_wraps(
    monkeypatch,
):
    """Factory/aliased exports rebind by exact identity; @wraps wrappers are not clobbered."""
    import functools
    import sys
    from types import ModuleType
    from typing import Any

    retired, fresh = _make_fake_config_pair()
    _install_synthetic_selection(monkeypatch, retired, fresh)

    @functools.wraps(retired.get_cli_setting)
    def consumer_wrapper(section: str, key: str) -> str:
        return f"wrapped:{section}.{key}"

    consumer: Any = ModuleType("tldw_chatbook._synth_identity.consumer")
    consumer.my_helper = retired.my_helper
    consumer.wrapped_reader = consumer_wrapper
    monkeypatch.setitem(sys.modules, consumer.__name__, consumer)

    with pytest.MonkeyPatch.context() as scoped:
        source = config_test_support.select_config_source(
            scoped,
            None,
            rebind_modules=(consumer,),
            check_stale=(consumer,),
        )
        assert source is fresh
        assert consumer.my_helper is fresh.my_helper
        assert consumer.my_helper() == "fresh:factory"
        # Consumer's @functools.wraps(retired.get_cli_setting) wrapper stays intact.
        assert consumer.wrapped_reader is consumer_wrapper
        assert consumer.wrapped_reader("general", "name") == "wrapped:general.name"

    assert consumer.my_helper is retired.my_helper
    assert consumer.wrapped_reader is consumer_wrapper


@pytest.mark.bootstrap_profile
def test_real_select_config_source_detects_and_rebinds_loaded_consumer(tmp_path):
    """End-to-end with real tldw_chatbook.config custody: detect stale, rebind, restore."""
    import importlib

    from tldw_chatbook import config

    consumer = importlib.import_module("tldw_chatbook.TTS.adapter_bootstrap")
    original_getter = consumer.get_user_data_dir
    assert original_getter is config.get_user_data_dir

    target = tmp_path / "rebind_real.toml"
    target.write_text('[general]\nusers_name = "RealRebind"\n', encoding="utf-8")

    with pytest.MonkeyPatch.context() as scoped:
        with pytest.raises(config_test_support.StaleConfigBindingError) as exc_info:
            config_test_support.select_config_source(
                scoped, target, check_stale=(consumer,)
            )
        assert (
            "tldw_chatbook.TTS.adapter_bootstrap.get_user_data_dir -> "
            "config.get_user_data_dir" in str(exc_info.value)
        )
    config_test_support.restore_config_source_consumers()

    with pytest.MonkeyPatch.context() as scoped:
        source = config_test_support.select_config_source(
            scoped,
            target,
            rebind_modules=("tldw_chatbook.TTS.adapter_bootstrap",),
            check_stale=("tldw_chatbook.TTS.adapter_bootstrap",),
        )
        assert consumer.get_user_data_dir is source.get_user_data_dir
        assert consumer.get_user_data_dir() == source.get_user_data_dir()
    config_test_support.restore_config_source_consumers()

    assert consumer.get_user_data_dir is original_getter
