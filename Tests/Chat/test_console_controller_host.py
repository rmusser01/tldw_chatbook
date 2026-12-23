"""Unit tests for ConsoleControllerHost and no-host controller parity (TASK-36947.4.3)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.bootstrap_profile

from Tests.console_provider_doubles import AgentModeGateway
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
from tldw_chatbook.Web_Server.mobile_service import MobileChatService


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


@pytest.mark.asyncio
async def test_mobile_service_build_engine_wires_host_members(tmp_path: Path) -> None:
    """TASK-36947.4.3 AC #1: MobileChatService builds the host with its live members."""
    service = MobileChatService(
        data_dir=tmp_path,
        provider_gateway=AgentModeGateway(final_answer="ok"),
    )
    try:
        service._build_engine()
        engine = service._engine
        assert engine is not None
        assert isinstance(engine.controller.host, ConsoleControllerHost)
        assert engine.controller.host.chachanotes_db is engine.storage.chachanotes
        assert engine.controller.host.workspace_registry_service is engine.registry
        assert (
            engine.controller.host.unified_mcp_service
            is engine.app_context.unified_mcp_service
        )
    finally:
        await service.shutdown()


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
