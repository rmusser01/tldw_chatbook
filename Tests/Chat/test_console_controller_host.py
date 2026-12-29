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


def test_interrupt_rounds_refuse_without_host_and_when_app_cannot_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-36947.4.4 AC #1/#3: interrupt rounds refuse without a host or on an exited app."""
    from tldw_chatbook.Chat.console_interrupt_rounds import InterruptRoundHost

    monkeypatch.setattr(InterruptRoundHost, "POLL_SECONDS", 0.01)
    store = ConsoleChatStore()
    session = store.create_session()

    no_host_controller = ConsoleChatController(store=store, provider_gateway=None)
    assert not hasattr(no_host_controller._interrupt_host, "read_controller_app")
    assert not hasattr(no_host_controller.fleet_wake, "_app")
    assert no_host_controller.worktree_confirmation_enabled is False
    assert (
        no_host_controller.request_skill_install_confirm(
            "https://example.invalid/skill.zip", session_id=session.id
        )
        is False
    )
    assert no_host_controller.request_skill_script_confirm(
        {"skill_name": "demo", "script_path": "run.py"}, session_id=session.id
    ) == {"allow": False, "remember": False}
    assert no_host_controller.request_user_questions(
        [{"question": "Continue?"}], session_id=session.id
    ) == {"answered": False, "reason": "cancelled"}
    assert no_host_controller.request_worktree_merge_confirm(
        {"branch": "work"}, session_id=session.id
    ) == {"allow": False}
    assert no_host_controller.request_chat_create_confirm(
        {"title": "Child"}, session_id=session.id
    ) == {"allow": False, "remember": False}

    # An app with is_running=False cannot answer (ADR-314 / TASK-41637 / TASK-41947).
    cards: list[object] = []
    exited_app = SimpleNamespace(
        is_running=False,
        call_from_thread=lambda fn, *args, **kwargs: fn(*args, **kwargs),
    )
    exited_controller = ConsoleChatController(
        store=store,
        provider_gateway=None,
        host=console_controller_host(exited_app),
    )
    exited_controller.set_pending_chat_create = cards.append
    exited_controller.set_pending_skill_install = cards.append
    exited_controller.set_pending_skill_script = cards.append
    exited_controller.set_pending_question = cards.append
    exited_controller.set_pending_worktree_merge = cards.append

    assert exited_controller.host.app_cannot_answer() is True
    assert exited_controller.request_chat_create_confirm(
        {"title": "Child"}, session_id=session.id
    ) == {"allow": False, "remember": False}
    assert (
        exited_controller.request_skill_install_confirm(
            "https://example.invalid/skill.zip", session_id=session.id
        )
        is False
    )
    assert exited_controller.request_skill_script_confirm(
        {"skill_name": "demo", "script_path": "run.py"}, session_id=session.id
    ) == {"allow": False, "remember": False}
    assert exited_controller.request_user_questions(
        [{"question": "Continue?"}], session_id=session.id
    ) == {"answered": False, "reason": "cancelled"}
    assert exited_controller.request_worktree_merge_confirm(
        {"branch": "work"}, session_id=session.id
    ) == {"allow": False}
    assert all(item is None for item in cards)


def test_interrupt_round_shows_and_resolves_through_answering_host() -> None:
    """TASK-36947.4.4 AC #3: an answering host mounts the card and delivers the decision."""
    store = ConsoleChatStore()
    session = store.create_session()
    shown: list[object] = []

    live_app = SimpleNamespace(
        is_running=True,
        call_from_thread=lambda fn, *args, **kwargs: fn(*args, **kwargs),
    )
    controller = ConsoleChatController(
        store=store,
        provider_gateway=None,
        host=console_controller_host(live_app),
    )

    def _on_skill_install(payload: object) -> None:
        shown.append(payload)
        if isinstance(payload, dict):
            controller.resolve_pending_skill_install(
                True, request_id=payload.get("request_id")
            )

    controller.set_pending_skill_install = _on_skill_install
    assert controller.host.app_cannot_answer() is False
    assert (
        controller.request_skill_install_confirm(
            "https://example.invalid/skill.zip", session_id=session.id
        )
        is True
    )
    assert any(isinstance(item, dict) for item in shown)


def test_mcp_approval_and_folder_review_refuse_without_host_or_when_relayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-36947.4.4 AC #3: MCP approval and folder access rounds refuse without host / exited app."""
    from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
    from tldw_chatbook.Chat.console_interrupt_rounds import InterruptRoundHost

    monkeypatch.setattr(InterruptRoundHost, "POLL_SECONDS", 0.01)
    store = ConsoleChatStore()
    session = store.create_session()
    req = MCPPendingCall(
        call_id="c1",
        llm_name="fs_write",
        tool_name="fs_write",
        server_key="local:__local__",
        server_label="Local",
        arguments={},
        reason="ask",
    )

    def _should_not_open(_pin: object) -> bool:
        raise AssertionError("request_folder_access should refuse before opening review")

    folder_req = SimpleNamespace(
        access=SimpleNamespace(
            session_id=session.id,
            workspace_id="ws-1",
            _open_review=_should_not_open,
        ),
        pin=None,
    )

    no_host = ConsoleChatController(store=store, provider_gateway=None)
    result = no_host.request_mcp_approvals([req], session_id=session.id)
    assert dict(result) == {"c1": "deny"}
    assert result.unresolved_keys == frozenset({"c1"})
    assert no_host._interrupt_host.request_folder_access(folder_req) is None

    exited = ConsoleChatController(
        store=store,
        provider_gateway=None,
        host=console_controller_host(SimpleNamespace(is_running=False)),
    )
    exited_res = exited.request_mcp_approvals([req], session_id=session.id)
    assert dict(exited_res) == {"c1": "deny"}
    assert exited_res.unresolved_keys == frozenset({"c1"})

    relayed_host = ConsoleControllerHost(
        has_host=True,
        has_served_relay_publisher=lambda: True,
    )
    relayed = ConsoleChatController(
        store=store, provider_gateway=None, host=relayed_host
    )
    assert relayed._interrupt_host.request_folder_access(folder_req) is None


def test_marks_host_protocol_and_attention_isolation_and_direct_has_notify() -> None:
    """PR #4348 hardening: _MarksHost proxy protocol, attention isolation, and direct host.notify."""
    from Tests.Chat.console_controller_factory import (
        _MarksHost,
        bind_app,
        bind_fleet_marks,
        update_app,
    )
    from tldw_chatbook.Chat.console_controller_host import (
        _set_console_attention,
        is_console_controller_host,
        read_static_consent_service,
        read_static_console_runtime,
    )

    consent = object()
    runtime = object()
    marks = object()
    app = SimpleNamespace(
        change_review_consent_service=consent,
        console_runtime=runtime,
    )
    marks_app = SimpleNamespace(conversation_local_marks_service=marks)
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=None)
    bind_app(controller, app)
    bind_fleet_marks(controller, marks_app)

    assert isinstance(controller.host, _MarksHost)
    assert is_console_controller_host(controller.host)
    assert read_static_consent_service(controller.host) is consent
    assert read_static_console_runtime(controller.host) is runtime
    assert controller.host.conversation_local_marks_service is marks

    # update_app must preserve _MarksHost instead of clobbering it with _LiveHost.
    update_app(controller, app_config={"ok": True})
    assert isinstance(controller.host, _MarksHost)
    assert controller.host.conversation_local_marks_service is marks
    assert controller.host.read_app_config() == {"ok": True}

    # _set_console_attention isolates failing screens/bars and slotted app doubles.
    applied: list[str] = []

    class _BadScreen:
        def sync_console_attention(self, _needs: bool) -> None:
            raise RuntimeError("tearing down")

        def query(self, _sel: str):
            raise RuntimeError("tearing down")

    class _GoodBar:
        def apply_console_attention(self) -> None:
            applied.append("bar")

    class _GoodScreen:
        def sync_console_attention(self, needs: bool) -> None:
            applied.append(f"screen:{needs}")

        def query(self, _sel: str):
            return [_GoodBar()]

    class _SlottedApp:
        __slots__ = ("screen_stack", "console_needs_attention")

        def __init__(self) -> None:
            self.screen_stack = [_BadScreen(), _GoodScreen()]
            self.console_needs_attention = True

    _set_console_attention(_SlottedApp(), 2)
    assert applied == ["screen:True", "bar"]

    # Directly constructed ConsoleControllerHost(has_host=True, notify=fn) delivers detached notices.
    notices: list[str] = []
    direct_host = ConsoleControllerHost(
        has_host=True,
        notify=lambda message, **kw: notices.append(message),
    )
    assert direct_host.has_notify is None
    direct_controller = ConsoleChatController(
        store=store, provider_gateway=None, host=direct_host
    )
    direct_controller._interrupt_host._announce_detached_approval(
        store.create_session().id, kind="approval"
    )
    assert len(notices) == 1


def test_bound_app_handles_explicit_unbind_and_non_weakrefable_doubles() -> None:
    """PR #4351: bound_app respects bind_app(ctrl, None) and unwraps _LiveHost/_MarksHost."""
    from Tests.Chat.console_controller_factory import (
        bind_app,
        bind_fleet_marks,
        bound_app,
        update_app,
    )

    store = ConsoleChatStore()
    runtime_app = SimpleNamespace(marker="runtime")
    controller = ConsoleChatController(store=store, provider_gateway=None)
    controller._hooks_v2_runtime = SimpleNamespace(_app=runtime_app)
    assert bound_app(controller) is runtime_app

    # Explicit unbinding must return None rather than falling back to runtime._app.
    bind_app(controller, None)
    assert bound_app(controller) is None
    assert "app" not in dir(controller)

    # Non-weakrefable SimpleNamespace double still resolves through _LiveHost and _MarksHost.
    double = SimpleNamespace(
        _hooks_v2_runtime=SimpleNamespace(_app=runtime_app),
        fleet_wake=SimpleNamespace(wire=lambda: None),
    )
    fake_app = SimpleNamespace(marker="live")
    marks_app = SimpleNamespace(conversation_local_marks_service=object())
    bind_app(double, fake_app)
    assert bound_app(double) is fake_app
    bind_fleet_marks(double, marks_app)
    assert bound_app(double) is fake_app
    update_app(double, extra="ok")
    assert fake_app.extra == "ok"
    assert "app" not in dir(double)
    bind_app(double, None)
    assert bound_app(double) is None
