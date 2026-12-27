"""Optional service reads preserve received-source fences and evaluation order."""

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.parametrize("source", ["available", "absent", "error"])
def test_received_prompt_scope_keeps_optional_fallback_and_stale_app_fence(source):
    from tldw_chatbook.Chat.console_received_dispatch import (
        RecoveryRequired,
        received_preparation_source,
        require_received_source,
    )

    scope = object()
    reads = []

    class App:
        @property
        def prompt_scope_service(self):
            reads.append(source)
            if source == "absent":
                raise AttributeError("optional service absent")
            if source == "error":
                raise RuntimeError("source unavailable")
            return scope

    app, store = App(), object()
    controller = SimpleNamespace(app=app, store=store)
    runtime = SimpleNamespace(
        _app=app,
        _chat_store=store,
        _chat_controller=controller,
        _hook_permissions=None,
        _raise_if_disposed_or_session_fenced=lambda _session_id: None,
    )
    if source == "error":
        with pytest.raises(RuntimeError, match="source unavailable"):
            received_preparation_source(runtime)
        assert reads == [source]
        return
    captured = received_preparation_source(runtime)
    assert captured.prompt_scope is (scope if source == "available" else None)
    record = SimpleNamespace(session_id="session", received_claim=None)
    require_received_source(runtime, record, captured, inputs=False)
    assert reads == [source, source]
    runtime._app = object()
    with pytest.raises(RecoveryRequired, match="console_snapshot_owner_changed"):
        require_received_source(runtime, record, captured, inputs=False)
    assert reads == [source, source]  # stale app refuses before touching its service


@pytest.mark.parametrize("change", ["rail", "tool-gate", "other-file"])
@pytest.mark.parametrize("check", ["source", "configuration"])
def test_a_received_send_refuses_any_config_change_but_view_state(
    monkeypatch, tmp_path, check, change
):
    """TASK-49160: a rail save is no change; another config file still is one."""
    from tldw_chatbook import config
    from tldw_chatbook.Chat import console_configuration_preparation as preparation
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_received_dispatch import (
        RecoveryRequired,
        received_preparation_source,
        require_received_source,
    )

    # A save over a config that was never read counts as any other change.
    config.load_cli_config_and_ensure_existence(force_reload=True)
    app, store = SimpleNamespace(), ConsoleChatStore()
    controller = SimpleNamespace(app=app, store=store)
    if check == "source":
        runtime = SimpleNamespace(
            _app=app,
            _chat_store=store,
            _chat_controller=controller,
            _hook_permissions=None,
            _raise_if_disposed_or_session_fenced=lambda _session_id: None,
        )
        record = SimpleNamespace(session_id="session", received_claim=None)
        captured = received_preparation_source(runtime)

        def require():
            require_received_source(runtime, record, captured, inputs=False)

    else:
        session = store.create_session(title="Received")
        # The app's own services are not under test here.
        for name in ("_source_references", "_standard_configuration_references"):
            monkeypatch.setattr(preparation, name, lambda *_a, **_k: True)
        monkeypatch.setattr(
            preparation, "_same_configuration_references", lambda *_a: True
        )
        captured = preparation.ConsoleReceivedConfigurationPreparation(
            app,
            store,
            controller,
            session,
            preparation._configuration_session_identity(session),
            config,
            config.config_source_identity(),
            None,
        )

        def require():
            preparation.require_received_configuration_preparation(
                captured, app, store, controller, session_id=session.id
            )

    require()
    if change == "other-file":
        monkeypatch.setenv("TLDW_CONFIG_PATH", str(tmp_path / "other.toml"))
    else:
        saved = {
            "rail": ("console.rail_state", "k", {"right_open": True}),
            "tool-gate": ("tools", "calculator_enabled", False),
        }[change]
        assert config.save_setting_to_cli_config(*saved)
    if change == "rail":
        require()
    else:
        with pytest.raises(RecoveryRequired, match="console_snapshot_owner_changed"):
            require()


@pytest.mark.parametrize("factory_current", [False, True])
def test_stock_catalog_checks_factory_before_evaluating_app_receiver(
    monkeypatch, factory_current
):
    from tldw_chatbook.Agents import mcp_tool_provider
    from tldw_chatbook.Chat.console_chat_controller import (
        _stock_console_tool_composition_current,
    )

    reads = []

    class Controller:
        @property
        def app(self):
            reads.append("app")
            raise AttributeError("receiver unavailable")

    monkeypatch.setattr(
        mcp_tool_provider, "controller_factory_current", lambda _: factory_current
    )
    if factory_current:
        with pytest.raises(AttributeError, match="receiver unavailable"):
            _stock_console_tool_composition_current(Controller())
        assert reads == ["app"]
    else:
        assert _stock_console_tool_composition_current(Controller()) is False
        assert reads == []
