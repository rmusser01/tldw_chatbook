"""Unit tests for ConsoleControllerHost and no-host controller parity (TASK-36947.4.3)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.bootstrap_profile

from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_controller_host import (
    MEMBER_SOURCES,
    NO_HOST,
    ConsoleControllerHost,
    console_controller_host,
    controller_host_for_app,
)
from tldw_chatbook.Chat.console_project_index_preparation import (
    prepare_project_index_scopes,
)
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime


def test_controller_without_host_uses_no_host_and_read_only_property() -> None:
    """TASK-36947.4.3 AC #5: a controller built without a host behaves like no app."""
    store = ConsoleChatStore()
    session = store.create_session()
    controller = ConsoleChatController(store=store, provider_gateway=None)

    assert controller.host is NO_HOST
    assert controller.host.has_host is False
    with pytest.raises(AttributeError):
        controller.host = ConsoleControllerHost()

    # Safe no-op UI bridges and absent services match no-app behavior.
    controller._notify_app("hello")
    controller._publish_mcp_inspector_counts(1, 0, session.id)
    controller._publish_selected_tool_count(session.id, 3)
    assert controller._ask_user_wiring(session.id) == {}
    assert controller._character_wiring(session.id) == {}
    assert prepare_project_index_scopes(controller, ()) == (None, {})

    mixin_service = controller.prompt_mixin_service()
    assert mixin_service.prompt_scope_service is None
    assert mixin_service.settings_durability_owner is None

    snapshot = controller.resolve_turn_configuration_snapshot(session.id)
    assert snapshot.session_id == session.id
    assert snapshot.workspace_roots == ()
    assert snapshot.tool_policy_profile_id == "default"
    assert snapshot.persona_policy_rules == ()


@pytest.mark.asyncio
async def test_controller_without_host_async_capture_and_preflight_behave_like_no_app() -> None:
    """Async host-backed controller operations degrade cleanly without a host (AC #5)."""
    store = ConsoleChatStore()
    session = store.create_session()
    controller = ConsoleChatController(store=store, provider_gateway=None)

    snapshot = await controller.capture_turn_configuration_snapshot(session.id)
    assert snapshot.session_id == session.id

    with_trust = await controller.capture_with_skill_trust(session.id)
    assert with_trust.session_id == session.id


def test_controller_host_for_app_none_and_unbundled_app() -> None:
    """controller_host_for_app returns None for None and empty members for unbundled doubles."""
    assert controller_host_for_app(None) is None
    app = SimpleNamespace(app_config={"console": {"local_tools_enabled": True}})
    host = controller_host_for_app(app)
    assert isinstance(host, ConsoleControllerHost)
    assert host.has_host is True
    assert host.unified_mcp_service is None
    assert host.read_app_config({}) == {"console": {"local_tools_enabled": True}}


def test_console_controller_host_late_reads_notify_and_post_message() -> None:
    """Patched notify and post_message on app remain visible through the host."""
    seen_notices: list[tuple[str, str]] = []
    seen_messages: list[object] = []
    app = SimpleNamespace()
    host = console_controller_host(app)

    # No-op when app has no notify or post_message yet.
    assert host.notify is not None
    assert host.notify("ignored", severity="information") is None
    assert host.post_message is not None
    assert host.post_message(object()) is None

    # Late patches on app are picked up by the host callables.
    app.notify = lambda message, severity="information": seen_notices.append(
        (message, severity)
    )
    app.post_message = seen_messages.append
    host.notify("ready", severity="warning")
    marker = object()
    host.post_message(marker)

    assert seen_notices == [("ready", "warning")]
    assert seen_messages == [marker]


def test_console_runtime_ensure_chat_controller_wires_host_from_services() -> None:
    """TASK-36947.4.3 AC #1: ConsoleRuntime builds the host from app.services + raw_cli_runtime."""
    slices: dict[str, dict[str, object]] = {}
    for member, (slice_name, field_name) in MEMBER_SOURCES.items():
        slices.setdefault(slice_name, {})[field_name] = object()
    services = SimpleNamespace(
        **{name: SimpleNamespace(**fields) for name, fields in slices.items()}
    )
    raw_cli_runtime = object()
    app = SimpleNamespace(services=services, raw_cli_runtime=raw_cli_runtime)
    runtime = ConsoleRuntime(app)

    controller = runtime.ensure_chat_controller(
        store=ConsoleChatStore(), provider_gateway=None
    )

    assert isinstance(controller.host, ConsoleControllerHost)
    assert controller.host.unified_mcp_service is services.mcp.unified_mcp_service
    assert controller.host.chachanotes_db is services.storage.chachanotes
    assert controller.host.raw_cli_runtime is raw_cli_runtime


def test_console_controller_host_accepts_explicit_service_overrides() -> None:
    """TASK-36947.4.3 AC #1: console_controller_host binds explicit service overrides."""
    override_db = object()
    override_registry = object()
    override_mcp = object()
    base_app = SimpleNamespace(
        chachanotes_db=object(),
        workspace_registry_service=object(),
        unified_mcp_service=object(),
    )
    host = console_controller_host(
        base_app,
        unified_mcp_service=override_mcp,
        workspace_registry_service=override_registry,
        chachanotes_db=override_db,
    )
    controller = ConsoleChatController(
        store=ConsoleChatStore(),
        provider_gateway=None,
        host=host,
    )
    assert controller.host is host
    assert controller.host.chachanotes_db is override_db
    assert controller.host.workspace_registry_service is override_registry
    assert controller.host.unified_mcp_service is override_mcp


def test_host_app_config_property_and_live_host_static_reads() -> None:
    """NO_HOST.app_config, host.app_config, and _LiveHost static-reader semantics."""
    from Tests.Chat.console_controller_factory import bind_app
    from tldw_chatbook.Chat.console_controller_host import (
        read_static_consent_service,
        read_static_console_runtime,
    )

    assert NO_HOST.app_config is None
    cfg = {"console": {"native_tool_calls": False}}
    host = console_controller_host(SimpleNamespace(app_config=cfg))
    assert host.app_config is cfg

    # _LiveHost must not invoke dynamic @property descriptors on static reads.
    invoked: list[str] = []

    class _LazyApp:
        @property
        def change_review_consent_service(self):
            invoked.append("consent")
            return object()

        @property
        def console_runtime(self):
            invoked.append("runtime")
            return object()

        @property
        def unified_mcp_service(self):
            invoked.append("mcp")
            return object()

    controller = ConsoleChatController(store=ConsoleChatStore(), provider_gateway=None)
    bind_app(controller, _LazyApp())
    read_static_consent_service(controller.host)
    read_static_console_runtime(controller.host)
    assert invoked == []


def test_fork_chat_fails_closed_without_call_from_thread(tmp_path) -> None:
    """TASK-36947.4.3 AC #5: fork_chat writes zero SQLite rows when call_from_thread is None."""
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_create import execute_agent_chat_create
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(db_path=str(tmp_path / "chat.db"), client_id="fork-no-host")
    try:
        persistence = ChatPersistenceService(db)
        source_conv = "source-conv-1"
        persistence.create_conversation(
            conversation_id=source_conv,
            conversation_title="Original",
            scope_type="global",
        )
        db.add_message(
            {
                "conversation_id": source_conv,
                "sender": "user",
                "content": "hello",
            }
        )
        store = ConsoleChatStore(persistence=persistence)
        session = store.create_session()
        session.persisted_conversation_id = source_conv
        controller = ConsoleChatController(store=store, provider_gateway=None)
        assert controller.host.call_from_thread is None

        before = len(ChatConversationService(db).list_conversations(limit=50))
        result = execute_agent_chat_create(
            controller,
            {
                "tool": "fork_chat",
                "session_id": session.id,
                "run_id": "run-1",
                "title": "Forked",
                "opening_prompt": "",
                "instructions": "",
            },
        )
        after = len(ChatConversationService(db).list_conversations(limit=50))
        assert result["ok"] is False
        assert result["kind"] == "execution_failed"
        assert after == before
    finally:
        db.close()


@pytest.mark.asyncio
async def test_standalone_controller_host_forwards_custody_and_refuses_swaps() -> None:
    """PR #4345: standalone no-runtime controllers forward host services and refuse swaps."""
    from Tests.Chat.console_controller_factory import bind_app
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Chat.console_received_dispatch import preparation_native_runner
    from tldw_chatbook.Chat.console_reference_preparation import _ReferenceRead

    store = ConsoleChatStore()
    session = store.create_session()
    registry = SimpleNamespace(db=object())
    cfg = {"console": {}}
    runtime_stub = object()
    app = SimpleNamespace(
        app_config=cfg,
        workspace_registry_service=registry,
        console_runtime=runtime_stub,
    )
    controller = ConsoleChatController(store=store, provider_gateway=None)
    bind_app(controller, app)

    # 1. preparation_native_runner sees app_config through host and refuses config/host swap.
    run = preparation_native_runner(controller, session.id, app=controller._host)
    assert await run(lambda: "ok") == "ok"
    app.app_config = {"console": {"changed": True}}
    with pytest.raises(RecoveryRequired):
        await run(lambda: "ok")
    app.app_config = cfg
    assert await run(lambda: "ok") == "ok"
    bind_app(controller, SimpleNamespace(app_config=cfg))
    with pytest.raises(RecoveryRequired):
        await run(lambda: "ok")

    # 2. _ReferenceRead sees registry/config/runtime through host and refuses swaps.
    bind_app(controller, app)
    read = _ReferenceRead(
        controller,
        session,
        SimpleNamespace(automatic=False),
        "hello",
        (),
        app=controller._host,
    )
    assert read.registry is registry
    assert read.registry_db is registry.db
    assert read.app_config is cfg
    assert read.app_runtime is runtime_stub
    read.check_memory()
    app.workspace_registry_service = SimpleNamespace(db=object())
    with pytest.raises(RuntimeError):
        read.check_memory()
    app.workspace_registry_service = registry
    read.check_memory()
    bind_app(
        controller,
        SimpleNamespace(
            app_config=cfg,
            workspace_registry_service=registry,
            console_runtime=runtime_stub,
        ),
    )
    with pytest.raises(RuntimeError):
        read.check_memory()
