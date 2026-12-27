"""Native Console chat flow: settings return, handoffs, identity and restore.

Split by area from ``test_console_native_chat_flow.py``, which keeps the
shared harness helpers this file imports; the tests moved unchanged.
"""

import asyncio
import time
from copy import deepcopy
import json
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
import pytest
from textual.widgets import Button, Input, Static
from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app as _build_production_app
from Tests.UI.test_destination_shells import _build_test_app
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.chat_handoff_models import ChatHandoffPayload
from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_GLOBAL_WORKSPACE_ID,
    ConsoleChatMessage,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession, ConsoleChatStore
from tldw_chatbook.Chat.thinking_blocks import (
    DisplayableThinkingBlock,
    ThinkingEnvelope,
)
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
)
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.config import ConfigMutationResult
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Navigation.conversation_settings_navigation import (
    ConsoleSettingsReturnTarget,
    ConversationSettingsReturnIntent,
    ConversationSettingsReturnOutcome,
)
from tldw_chatbook.UI.Navigation.pending_handoff_store import (
    HandoffChannel,
    PendingHandoffStore,
)
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.Widgets.Console.console_settings_modal import (
    ConsoleSettingsDraftSnapshot,
    ConsoleSettingsModal,
)
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
import tldw_chatbook.UI.Screens.chat_screen as chat_screen_module
import tldw_chatbook.UI.Screens.settings_screen as settings_screen_module
import tldw_chatbook.UI.Console_Modules.session as session_module
from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
from tldw_chatbook.UI.Console_Modules.session import (
    _persona_session_identity_from_handoff,
    _persona_session_prompt_seed,
)
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from Tests.UI.test_console_native_chat_flow import (
    _let_console_mount_consumers_run,
    CapturingGateway,
    ConsoleNavigationHarness,
    RestoredConsoleHarness,
    StaticConversationTreeService,
    _ASYNC_SETTLE_TIMEOUT,
    _CharacterHandoffStore,
    _DEFAULT_HANDOFF_VALUE,
    _POLL_ATTEMPTS,
    _POLL_INTERVAL_SECONDS,
    _bare_console_screen,
    _build_console_send_test_app,
    _character_card,
    _character_handoff_runtime,
    _character_start_handoff,
    _click_configure_credential,
    _configure_native_ready_console,
    _configure_openai_missing_api_key,
    _console_snapshot_with_sessions,
    _conversation_settings_return_snapshot,
    _handoff_chat_screen,
    _persist_console_provider_config,
    _persona_handoff_runtime,
    _persona_profile,
    _persona_start_handoff,
    _restore_console_snapshot_with_sessions,
    _run_character_handoff,
    _select_llamacpp_console,
    _stage_console_settings_return,
    _visible_text,
    _wait_for_active_session,
    _wait_for_active_session_change,
    _wait_for_selector,
    _wait_for_text,
    _wait_until,
    wait_for_background_signal,
    wait_for_signal,
)

# The real-app tests read and save config through admission, which refuses the
# per-test redirect (RecoveryRequired: raw_source_selection_changed).
pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "expected_copy"),
    (
        (
            ConversationSettingsReturnOutcome.CREDENTIAL_SAVED,
            "Credential saved — checking readiness",
        ),
        (
            ConversationSettingsReturnOutcome.PROVIDER_SETTINGS_SAVED,
            "Provider settings saved — checking readiness",
        ),
        (
            ConversationSettingsReturnOutcome.WITHOUT_SAVING,
            "Returned without saving — readiness unchanged",
        ),
    ),
)
async def test_conversation_settings_return_claims_exact_revision_and_restores_mounted_draft(
    outcome,
    expected_copy,
):
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 17
        other_session = store.create_session(
            title="Other active work",
            settings=ConsoleSessionSettings(provider="llama_cpp", model="other-model"),
        )
        assert store.active_session_id == other_session.id
        target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
            outcome=outcome,
        )

        console.apply_navigation_context(target.to_context())
        for _ in range(80):
            if isinstance(host.screen_stack[-1], ConsoleSettingsModal):
                break
            await pilot.pause(0.05)
        modal = host.screen_stack[-1]

        assert isinstance(modal, ConsoleSettingsModal)
        await _wait_for_selector(modal, pilot, "#console-settings-temperature")
        assert store.active_session_id == session.id
        assert modal.query_one("#console-settings-temperature", Input).value == "0.7.2"
        assert modal.query_one("#console-context-custom-budget", Input).value == "2048"
        for _ in range(20):
            if modal.query_one("#console-context-custom-budget", Input).has_focus:
                break
            await pilot.pause(0.05)
        assert modal.query_one("#console-context-custom-budget", Input).has_focus
        return_copy = str(
            modal.query_one("#console-settings-return-status", Static).renderable
        )
        assert expected_copy in return_copy
        assert "private return system prompt" not in repr(target.to_context())
        assert "private return prefill" not in repr(target.to_context())
        assert console._suspended_conversation_settings is None

        replacement = ConversationSettingsReturnIntent(
            session.id,
            store.session_settings_revision(session.id),
            "model",
            None,
        )
        app.pending_handoffs.stage(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN,
            replacement,
        )
        replacement_claim = app.pending_handoffs.claim(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN
        )
        assert replacement_claim is not None
        app.pending_handoffs.release(replacement_claim)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rejection", "expected_copy"),
    (
        (
            "stale_revision",
            "Chat settings changed while credentials were open. "
            "The earlier draft was not restored.",
        ),
        (
            "deleted_session",
            "The original conversation closed. Its Chat settings draft "
            "was not restored.",
        ),
        (
            "temporary_session",
            "The temporary conversation is no longer available. Its Chat "
            "settings draft was not restored.",
        ),
    ),
)
@private_profile_test
async def test_conversation_settings_return_terminal_rejection_consumes_once(
    rejection,
    expected_copy,
    monkeypatch,
    request,
):
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    notices: list[str] = []
    monkeypatch.setattr(
        host,
        "notify",
        lambda message, **_kwargs: notices.append(str(message)),
    )

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 23
        session_id = session.id
        settings_revision = store.session_settings_revision(session.id)
        if rejection == "stale_revision":
            settings_revision += 1
        elif rejection == "deleted_session":
            session_id = "deleted-console-session"
        else:
            temporary = store.create_session(
                title="Temporary",
                settings=snapshot.settings,
                ephemeral=True,
            )
            session_id = temporary.id
            settings_revision = store.session_settings_revision(temporary.id)
        target = _stage_console_settings_return(
            app,
            session_id=session_id,
            settings_revision=settings_revision,
            snapshot=snapshot,
        )

        console.apply_navigation_context(target.to_context())
        await pilot.pause()
        await pilot.pause()

        assert host.screen_stack[-1] is console
        assert console._suspended_conversation_settings is None
        assert expected_copy in notices
        assert (
            app.pending_handoffs.claim(HandoffChannel.CONVERSATION_SETTINGS_RETURN)
            is None
        )
        console.apply_navigation_context(target.to_context())
        await pilot.pause()
        assert host.screen_stack[-1] is console
        assert (
            "Chat settings return is no longer available. Open Chat settings again."
        ) in notices

        replacement = ConversationSettingsReturnIntent(
            session.id,
            store.session_settings_revision(session.id),
            "model",
            None,
        )
        app.pending_handoffs.stage(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN,
            replacement,
        )
        replacement_claim = app.pending_handoffs.claim(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN
        )
        assert replacement_claim is not None
        app.pending_handoffs.release(replacement_claim)


@pytest.mark.asyncio
async def test_conversation_settings_return_superseded_route_preserves_latest_handoff(
    monkeypatch,
):
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    notices: list[str] = []
    monkeypatch.setattr(
        host,
        "notify",
        lambda message, **_kwargs: notices.append(str(message)),
    )

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 29
        stale_target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )
        latest_intent = ConversationSettingsReturnIntent(
            session.id,
            store.session_settings_revision(session.id),
            "model",
            None,
        )
        latest_revision = app.pending_handoffs.stage(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN,
            latest_intent,
        )
        latest_claim = app.pending_handoffs.claim(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN
        )
        assert latest_claim is not None
        assert latest_claim.revision == latest_revision
        assert app.pending_handoffs.acknowledge(latest_claim)

        console.apply_navigation_context(stale_target.to_context())
        await pilot.pause()

        assert host.screen_stack[-1] is console
        assert (
            "This return was superseded by a newer request. Open Chat settings again."
        ) in notices
        assert console._suspended_conversation_settings is snapshot


@pytest.mark.asyncio
async def test_conversation_settings_return_consumed_route_clears_stale_snapshot_with_copy(
    monkeypatch,
):
    """A consumed/repeated route fails visibly and cannot retain draft ownership."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    notices: list[str] = []
    monkeypatch.setattr(
        host,
        "notify",
        lambda message, **_kwargs: notices.append(str(message)),
    )

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 30
        target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )
        consumed = app.pending_handoffs.claim(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN
        )
        assert consumed is not None
        assert app.pending_handoffs.acknowledge(consumed)

        console.apply_navigation_context(target.to_context())
        await pilot.pause()

        assert host.screen_stack[-1] is console
        assert console._suspended_conversation_settings is None
        assert console._suspended_conversation_settings_token is None
        assert (
            "Chat settings return is no longer available. Open Chat settings again."
        ) in notices


@pytest.mark.asyncio
async def test_conversation_settings_return_waits_for_exact_in_flight_claim(
    monkeypatch,
):
    """A fresh consumer must not mistake outgoing ownership for consumption."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    notices: list[str] = []
    monkeypatch.setattr(
        host,
        "notify",
        lambda message, **_kwargs: notices.append(str(message)),
    )

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 32
        target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )
        outgoing_claim = app.pending_handoffs.claim(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN
        )
        assert outgoing_claim is not None

        console.apply_navigation_context(target.to_context())
        await pilot.pause()

        assert console._suspended_conversation_settings is snapshot
        assert console._pending_conversation_settings_return_target == target
        assert notices == []

        assert app.pending_handoffs.release(outgoing_claim)
        console.on_screen_resume()
        for _ in range(80):
            if (
                isinstance(host.screen_stack[-1], ConsoleSettingsModal)
                and console._pending_conversation_settings_return_target is None
            ):
                break
            await pilot.pause(0.05)

        assert isinstance(host.screen_stack[-1], ConsoleSettingsModal)
        assert console._pending_conversation_settings_return_target is None
        assert (
            app.pending_handoffs.claim(HandoffChannel.CONVERSATION_SETTINGS_RETURN)
            is None
        )


@pytest.mark.asyncio
async def test_conversation_settings_return_replacement_before_claim_consumes_replacement(
    monkeypatch,
):
    """A queued consumer must not claim or erase the newer pending return."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 33
        first_target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )
        real_claim = console._claim_conversation_settings_return
        replacement_target: ConsoleSettingsReturnTarget | None = None

        def stage_replacement_before_claim(handoffs, captured_target):
            nonlocal replacement_target
            if captured_target.return_revision == first_target.return_revision:
                replacement_target = _stage_console_settings_return(
                    app,
                    session_id=session.id,
                    settings_revision=store.session_settings_revision(session.id),
                    snapshot=snapshot,
                    outcome=(ConversationSettingsReturnOutcome.PROVIDER_SETTINGS_SAVED),
                )
                console.apply_navigation_context(replacement_target.to_context())
                monkeypatch.setattr(
                    console,
                    "_claim_conversation_settings_return",
                    real_claim,
                )
            return real_claim(handoffs, captured_target)

        monkeypatch.setattr(
            console,
            "_claim_conversation_settings_return",
            stage_replacement_before_claim,
        )
        console.apply_navigation_context(first_target.to_context())

        for _ in range(80):
            if (
                isinstance(host.screen_stack[-1], ConsoleSettingsModal)
                and console._pending_conversation_settings_return_target is None
            ):
                break
            await pilot.pause(0.05)

        assert replacement_target is not None
        assert isinstance(host.screen_stack[-1], ConsoleSettingsModal)
        assert console._pending_conversation_settings_return_target is None
        assert (
            app.pending_handoffs.claim(HandoffChannel.CONVERSATION_SETTINGS_RETURN)
            is None
        )
        return_copy = str(
            host.screen_stack[-1]
            .query_one("#console-settings-return-status", Static)
            .renderable
        )
        assert "Provider settings saved — checking readiness" in return_copy


@pytest.mark.asyncio
async def test_conversation_settings_return_replacement_during_terminal_restore_is_consumed(
    monkeypatch,
):
    """A terminal A settlement cannot clear B staged after A was claimed."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 34
        first_target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )
        real_rejection_copy = console._conversation_settings_return_rejection_copy
        checks = 0
        replacement_target: ConsoleSettingsReturnTarget | None = None

        def reject_first_after_claim(target):
            nonlocal checks, replacement_target
            checks += 1
            if target.return_revision == first_target.return_revision and checks == 2:
                current_settings = store.session_settings(session.id)
                assert current_settings is not None
                store.replace_session_settings(
                    session.id,
                    replace(current_settings, temperature=0.31),
                )
                replacement_target = _stage_console_settings_return(
                    app,
                    session_id=session.id,
                    settings_revision=store.session_settings_revision(session.id),
                    snapshot=snapshot,
                    outcome=(ConversationSettingsReturnOutcome.PROVIDER_SETTINGS_SAVED),
                )
                console.apply_navigation_context(replacement_target.to_context())
            return real_rejection_copy(target)

        monkeypatch.setattr(
            console,
            "_conversation_settings_return_rejection_copy",
            reject_first_after_claim,
        )
        console.apply_navigation_context(first_target.to_context())

        for _ in range(80):
            if (
                isinstance(host.screen_stack[-1], ConsoleSettingsModal)
                and console._pending_conversation_settings_return_target is None
            ):
                break
            await pilot.pause(0.05)

        assert replacement_target is not None
        assert isinstance(host.screen_stack[-1], ConsoleSettingsModal)
        assert console._pending_conversation_settings_return_target is None
        assert (
            app.pending_handoffs.claim(HandoffChannel.CONVERSATION_SETTINGS_RETURN)
            is None
        )


@pytest.mark.asyncio
async def test_conversation_settings_return_success_preserves_replacement_staged_during_restore(
    monkeypatch,
):
    """Successful A restoration settles only A when B arrives before its ack."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        first_snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = first_snapshot
        console._suspended_conversation_settings_token = 35
        first_target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=first_snapshot,
        )
        real_mount_status = console._mount_conversation_settings_return_status
        replacement_target: ConsoleSettingsReturnTarget | None = None
        replacement_snapshot: ConsoleSettingsDraftSnapshot | None = None

        async def stage_replacement_before_ack(target, snapshot):
            nonlocal replacement_target, replacement_snapshot
            if target.return_revision == first_target.return_revision:
                replacement_snapshot = _conversation_settings_return_snapshot(
                    focus_control_id="console-settings-model-change"
                )
                console._suspended_conversation_settings = replacement_snapshot
                console._suspended_conversation_settings_token = 36
                replacement_target = _stage_console_settings_return(
                    app,
                    session_id=session.id,
                    settings_revision=store.session_settings_revision(session.id),
                    snapshot=replacement_snapshot,
                    outcome=(ConversationSettingsReturnOutcome.PROVIDER_SETTINGS_SAVED),
                )
                console.apply_navigation_context(replacement_target.to_context())
            await real_mount_status(target, snapshot)

        monkeypatch.setattr(
            console,
            "_mount_conversation_settings_return_status",
            stage_replacement_before_ack,
        )
        console.apply_navigation_context(first_target.to_context())

        for _ in range(80):
            if (
                replacement_target is not None
                and not console._conversation_settings_return_restore_in_progress
            ):
                break
            await pilot.pause(0.05)

        assert isinstance(host.screen_stack[-1], ConsoleSettingsModal)
        assert replacement_target is not None
        assert replacement_snapshot is not None
        assert (
            console._pending_conversation_settings_return_target == replacement_target
        )
        assert console._suspended_conversation_settings is replacement_snapshot
        assert (
            app.pending_handoffs.exact_revision_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                replacement_target.return_revision,
            )
            == "pending"
        )


@pytest.mark.asyncio
async def test_conversation_settings_return_settles_at_transfer_before_status_and_keeps_replacement(
    monkeypatch,
):
    """A owns its modal before optional status work; B remains independently live."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        first_snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = first_snapshot
        console._suspended_conversation_settings_token = 135
        first_target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=first_snapshot,
        )
        real_reopen = console._reopen_suspended_console_settings
        real_mount_status = console._mount_conversation_settings_return_status
        transferred_before_replacement = False
        first_status_at_boundary: str | None = None
        first_claim_at_boundary = None
        transfer_commit_count = 0
        replacement_snapshot: ConsoleSettingsDraftSnapshot | None = None
        replacement_target: ConsoleSettingsReturnTarget | None = None

        async def stage_replacement_after_transfer(
            request_token,
            *,
            session_id,
            settings_revision,
            _on_transfer_committed=None,
        ):
            nonlocal transferred_before_replacement
            nonlocal replacement_snapshot, replacement_target

            def commit_with_replacement_staged() -> bool:
                nonlocal transferred_before_replacement
                nonlocal transfer_commit_count
                nonlocal replacement_snapshot, replacement_target
                transfer_commit_count += 1
                transferred_before_replacement = isinstance(
                    host.screen_stack[-1],
                    ConsoleSettingsModal,
                )
                replacement_snapshot = _conversation_settings_return_snapshot(
                    model="replacement-model",
                    focus_control_id="console-settings-model-change",
                )
                console._suspended_conversation_settings = replacement_snapshot
                console._suspended_conversation_settings_token = 136
                replacement_target = _stage_console_settings_return(
                    app,
                    session_id=session.id,
                    settings_revision=store.session_settings_revision(session.id),
                    snapshot=replacement_snapshot,
                    outcome=(ConversationSettingsReturnOutcome.PROVIDER_SETTINGS_SAVED),
                )
                console.apply_navigation_context(replacement_target.to_context())
                if _on_transfer_committed is not None:
                    return _on_transfer_committed()
                return True

            return await real_reopen(
                request_token,
                session_id=session_id,
                settings_revision=settings_revision,
                _on_transfer_committed=(
                    commit_with_replacement_staged
                    if request_token == 135
                    else _on_transfer_committed
                ),
            )

        async def record_first_status_boundary(target, snapshot):
            nonlocal first_status_at_boundary, first_claim_at_boundary
            if target.return_revision == first_target.return_revision:
                first_status_at_boundary = app.pending_handoffs.exact_revision_status(
                    HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                    first_target.return_revision,
                )
                first_claim_at_boundary = (
                    console._pending_conversation_settings_return_claim
                )
            await real_mount_status(target, snapshot)

        monkeypatch.setattr(
            console,
            "_reopen_suspended_console_settings",
            stage_replacement_after_transfer,
        )
        monkeypatch.setattr(
            console,
            "_mount_conversation_settings_return_status",
            record_first_status_boundary,
        )
        console.apply_navigation_context(first_target.to_context())
        for _ in range(80):
            if (
                replacement_target is not None
                and not console._conversation_settings_return_restore_in_progress
            ):
                break
            await pilot.pause(0.05)

        first_modal = host.screen_stack[-1]
        assert isinstance(first_modal, ConsoleSettingsModal)
        assert transferred_before_replacement is True
        assert transfer_commit_count == 1
        # B is now the latest revision, so the public status classifies A as
        # superseded even though A was already acknowledged exactly.
        assert first_status_at_boundary == "superseded"
        assert first_claim_at_boundary is None
        assert replacement_target is not None
        assert replacement_snapshot is not None
        assert (
            console._pending_conversation_settings_return_target == replacement_target
        )
        assert console._suspended_conversation_settings is replacement_snapshot
        assert (
            app.pending_handoffs.exact_revision_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                replacement_target.return_revision,
            )
            == "pending"
        )

        first_modal.dismiss(None)
        replacement_modal = None
        for _ in range(120):
            if (
                isinstance(host.screen_stack[-1], ConsoleSettingsModal)
                and host.screen_stack[-1] is not first_modal
                and console._pending_conversation_settings_return_target is None
            ):
                replacement_modal = host.screen_stack[-1]
                break
            await pilot.pause(0.05)

        assert replacement_modal is not None
        assert replacement_modal._current_model_value() == "replacement-model"
        assert console._suspended_conversation_settings is None
        assert (
            app.pending_handoffs.exact_revision_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                replacement_target.return_revision,
            )
            == "settled"
        )


@pytest.mark.asyncio
async def test_conversation_settings_return_releases_transient_modal_mount_failure(
    monkeypatch,
):
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        prior_session = store.create_session(
            title="Keep active after transient failure",
            settings=ConsoleSessionSettings(provider="llama_cpp", model="prior-model"),
        )
        assert store.active_session_id == prior_session.id
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 31
        target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )

        real_open = console._open_console_settings
        attempts = 0

        async def fail_once_then_open(**kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return False
            return await real_open(**kwargs)

        monkeypatch.setattr(console, "_open_console_settings", fail_once_then_open)
        console.apply_navigation_context(target.to_context())
        for _ in range(80):
            if (
                attempts == 1
                and not console._conversation_settings_return_restore_in_progress
            ):
                break
            await pilot.pause(0.05)

        assert attempts == 1
        assert app.pending_handoffs.has_pending(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN
        )
        assert console._suspended_conversation_settings is snapshot
        assert console._pending_conversation_settings_return_target == target
        assert store.active_session_id == prior_session.id

        console.on_screen_resume()
        for _ in range(80):
            if (
                isinstance(host.screen_stack[-1], ConsoleSettingsModal)
                and console._pending_conversation_settings_return_target is None
            ):
                break
            await pilot.pause(0.05)

        assert attempts == 2
        assert isinstance(host.screen_stack[-1], ConsoleSettingsModal)
        assert store.active_session_id == session.id
        assert console._pending_conversation_settings_return_target is None
        assert (
            app.pending_handoffs.claim(HandoffChannel.CONVERSATION_SETTINGS_RETURN)
            is None
        )


@pytest.mark.asyncio
async def test_conversation_settings_return_pretransfer_cancellation_retains_retry(
    monkeypatch,
):
    """Cancellation before modal ownership releases A and retains its exact retry."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    open_started = asyncio.Event()
    open_cancelled = asyncio.Event()

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 146
        target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )

        async def block_before_modal_transfer(**_kwargs):
            open_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                open_cancelled.set()
                raise

        monkeypatch.setattr(
            console,
            "_open_console_settings",
            block_before_modal_transfer,
        )
        console.apply_navigation_context(target.to_context())
        await wait_for_signal(
            open_started,
            what="pre-transfer Chat settings restore",
        )
        console.workers.cancel_group(console, "conversation-settings-return")
        await wait_for_signal(
            open_cancelled,
            what="pre-transfer Chat settings cancellation",
        )
        for _ in range(80):
            if not console._conversation_settings_return_restore_in_progress:
                break
            await pilot.pause(0.05)

        assert (
            app.pending_handoffs.exact_revision_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                target.return_revision,
            )
            == "pending"
        )
        assert console._pending_conversation_settings_return_claim is None
        assert console._pending_conversation_settings_return_target == target
        assert console._suspended_conversation_settings is snapshot
        assert console._suspended_conversation_settings_token == 146


@pytest.mark.asyncio
async def test_conversation_settings_return_transient_cleanup_preserves_new_session_selection(
    monkeypatch,
):
    """A stale restore worker cannot replace the user's later active session."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    restore_started = asyncio.Event()
    allow_restore_exit = asyncio.Event()

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        origin = store.ensure_session()
        prior = store.create_session(
            title="Prior active work",
            settings=ConsoleSessionSettings(provider="llama_cpp", model="prior"),
        )
        later = store.create_session(
            title="Later user selection",
            settings=ConsoleSessionSettings(provider="llama_cpp", model="later"),
            activate=False,
        )
        assert store.active_session_id == prior.id
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 38
        target = _stage_console_settings_return(
            app,
            session_id=origin.id,
            settings_revision=store.session_settings_revision(origin.id),
            snapshot=snapshot,
        )

        async def block_then_fail(**_kwargs):
            restore_started.set()
            await allow_restore_exit.wait()
            return False

        monkeypatch.setattr(console, "_open_console_settings", block_then_fail)
        console.apply_navigation_context(target.to_context())
        await wait_for_signal(
            restore_started,
            what="Chat settings restore session switch",
        )
        assert store.active_session_id == origin.id
        store.switch_session(later.id)
        later_epoch = store.active_session_epoch()
        allow_restore_exit.set()
        for _ in range(80):
            if not console._conversation_settings_return_restore_in_progress:
                break
            await pilot.pause(0.05)

        assert store.active_session_id == later.id
        assert store.active_session_epoch() == later_epoch
        assert console._pending_conversation_settings_return_target == target
        assert (
            app.pending_handoffs.exact_revision_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                target.return_revision,
            )
            == "pending"
        )


@pytest.mark.asyncio
async def test_conversation_settings_return_missing_environment_credential_stays_blocked(
    monkeypatch,
):
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        missing_name = "RETURN_OPENAI_API_KEY"
        monkeypatch.delenv(missing_name, raising=False)
        _persist_console_provider_config(
            app,
            provider="openai",
            model="gpt-5",
            provider_settings={
                "credential_source": "environment",
                "api_key_env_var": missing_name,
            },
        )
        snapshot = _conversation_settings_return_snapshot(
            provider="openai",
            model="gpt-5",
            focus_control_id="console-settings-model-change",
        )
        store.replace_session_settings(session.id, snapshot.settings)
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 37
        target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )

        console.apply_navigation_context(target.to_context())
        for _ in range(80):
            if isinstance(host.screen_stack[-1], ConsoleSettingsModal):
                break
            await pilot.pause(0.05)
        modal = host.screen_stack[-1]

        assert isinstance(modal, ConsoleSettingsModal)
        await _wait_for_selector(modal, pilot, "#console-settings-return-status")
        readiness_copy = str(
            modal.query_one("#console-settings-readiness", Static).renderable
        )
        return_copy = str(
            modal.query_one("#console-settings-return-status", Static).renderable
        )
        assert "API key missing for OpenAI" in readiness_copy
        assert f"Export {missing_name}, then relaunch Chatbook" in return_copy


@pytest.mark.asyncio
async def test_conversation_settings_return_unavailable_focus_falls_back_to_change():
    """TASK-33006.4: an unavailable restored target falls back to the MODEL
    row's Change (Connection's provider picker and model search are gone)."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot(
            focus_control_id="console-context-confirm-reset-all"
        )
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 41
        target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )

        console.apply_navigation_context(target.to_context())
        for _ in range(80):
            if isinstance(host.screen_stack[-1], ConsoleSettingsModal):
                focused = host.focused
                if (
                    focused is not None
                    and focused.id == "console-settings-model-change"
                ):
                    break
            await pilot.pause(0.05)

        assert isinstance(host.screen_stack[-1], ConsoleSettingsModal)
        assert host.focused is not None
        assert host.focused.id == "console-settings-model-change"


@pytest.mark.asyncio
@private_profile_test
async def test_conversation_settings_return_real_navigation_restores_fresh_console_modal(
    monkeypatch,
    request,
):
    """Drive Configure → Settings → Return through the production app router."""

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        settings_screen_module,
        "persist_provider_settings_atomic",
        lambda *_args, **_kwargs: ConfigMutationResult(True, True, None),
    )
    app = _build_production_app(configured_default="chat")
    app.chat_api_provider_value = "openai"
    app.chat_api_model_value = "gpt-5"
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {"openai": {}}
    app.providers_models = {"openai": ["gpt-5"]}

    async with app.run_test(size=(100, 30)) as pilot:
        original_console = None
        for _ in range(200):
            content = app._navigation_outgoing_screen()
            if isinstance(content, ChatScreen):
                original_console = content
                break
            await pilot.pause(0.05)
        assert original_console is not None
        await _wait_for_selector(
            original_console,
            pilot,
            "#console-native-composer",
        )
        store = original_console._ensure_console_chat_store()
        session = store.ensure_session()
        store.replace_session_settings(
            session.id,
            ConsoleSessionSettings(provider="openai", model="gpt-5"),
        )

        assert await original_console._open_console_settings() is True
        for _ in range(80):
            if isinstance(app.screen, ConsoleSettingsModal):
                break
            await pilot.pause(0.05)
        assert isinstance(app.screen, ConsoleSettingsModal)
        original_modal = app.screen
        original_modal.query_one("#console-settings-model-change", Button).focus()
        await _click_configure_credential(pilot, original_modal)

        fresh_settings = None
        for _ in range(200):
            if isinstance(app.screen, SettingsScreen):
                fresh_settings = app.screen
                break
            await pilot.pause(0.05)
        assert fresh_settings is not None
        assert fresh_settings._provider_return_target is not None
        await _wait_for_selector(
            fresh_settings,
            pilot,
            "#settings-provider-api-key",
        )
        fresh_settings.query_one(
            "#settings-provider-api-key", Input
        ).value = "DUMMY-PRODUCTION-ROUND-TRIP-KEY"
        await pilot.pause()
        fresh_settings.action_settings_save_category(allow_text_entry_focus=True)
        for _ in range(80):
            return_button = fresh_settings.query_one(
                "#settings-provider-return", Button
            )
            if return_button.has_focus:
                break
            await pilot.pause(0.05)
        fresh_settings.query_one("#settings-provider-return", Button).press()

        returned_console = None
        returned_modal = None
        for _ in range(240):
            consoles = [
                screen for screen in app.screen_stack if isinstance(screen, ChatScreen)
            ]
            if (
                consoles
                and consoles[-1] is original_console
                and isinstance(app.screen_stack[-1], ConsoleSettingsModal)
                and app.current_tab == "chat"
            ):
                returned_console = consoles[-1]
                returned_modal = app.screen_stack[-1]
                break
            await pilot.pause(0.05)

        assert returned_console is not None
        assert returned_modal is not None
        assert returned_modal is not original_modal
        assert returned_console is original_console
        assert app.current_tab == "chat"
        await _wait_for_selector(
            returned_modal,
            pilot,
            "#console-settings-return-status",
        )
        return_copy = str(
            returned_modal.query_one(
                "#console-settings-return-status", Static
            ).renderable
        )
        assert "Credential saved — checking readiness" in return_copy
        assert returned_console._suspended_conversation_settings is None
        assert fresh_settings._provider_return_target is None

        await app.handle_screen_navigation(NavigateToScreen("settings"))
        for _ in range(200):
            if isinstance(app.screen, SettingsScreen):
                break
            await pilot.pause(0.05)
        assert isinstance(app.screen, SettingsScreen)
        assert (
            app.screen.query_one("#settings-provider-return-continuation").display
            is False
        )


@pytest.mark.asyncio
async def test_warm_console_resume_consumes_staged_chat_handoff():
    """A CHAT handoff staged while away is consumed on the WARM revisit.

    ChatScreen is reusable, so ``on_mount`` (which schedules the CHAT
    handoff consumer) fires once per app run; a revisit runs only
    ``on_screen_resume``. Regression (task-31808): the screen-reuse arc's
    resume-path timer list omitted ``_consume_pending_chat_handoff``, so
    every ``open_chat_with_handoff`` caller (Library, Media, Skills,
    Study) staged a payload against the warm screen that was never
    consumed -- silently, with no error. This drives the production
    router end-to-end instead of mocking ``open_chat_with_handoff``.
    """

    app = _build_production_app(configured_default="chat")
    async with app.run_test(size=(100, 30)) as pilot:
        console = None
        for _ in range(_POLL_ATTEMPTS):
            content = app._navigation_outgoing_screen()
            if isinstance(content, ChatScreen):
                console = content
                break
            await pilot.pause(_POLL_INTERVAL_SECONDS)
        assert console is not None
        await _wait_for_selector(
            console,
            pilot,
            "#console-native-composer",
        )

        # Leave Chat so the return below is a warm revisit (resume only,
        # no second on_mount) of the same reused instance.
        await app.handle_screen_navigation(NavigateToScreen("settings"))
        for _ in range(_POLL_ATTEMPTS):
            if isinstance(app.screen, SettingsScreen):
                break
            await pilot.pause(_POLL_INTERVAL_SECONDS)
        assert isinstance(app.screen, SettingsScreen)

        payload = ChatHandoffPayload(
            source="library",
            item_type="note",
            title="Warm revisit handoff",
            body="Body staged while the Console screen was suspended.",
        )
        app.open_chat_with_handoff(payload, action_label="Use in Console")
        assert app.pending_handoffs.has_pending(HandoffChannel.CHAT)

        for _ in range(_POLL_ATTEMPTS):
            await pilot.pause(_POLL_INTERVAL_SECONDS)
            if isinstance(
                app.screen, ChatScreen
            ) and not app.pending_handoffs.has_pending(HandoffChannel.CHAT):
                break
        assert isinstance(app.screen, ChatScreen)
        # Warm-path premise: the router must have reused the cached
        # instance -- a fresh instance would exercise on_mount instead.
        assert app.screen is console
        assert not app.pending_handoffs.has_pending(HandoffChannel.CHAT)
        # The payload landed in the staged-context lane rather than being
        # silently dropped with the claim.
        launch = console._pending_console_launch_context
        assert launch is not None
        assert launch.title == "Warm revisit handoff"
        assert launch.source == "library"


@pytest.mark.asyncio
async def test_conversation_settings_return_real_router_suspend_after_transfer_does_not_replay_stale_handoff(
    monkeypatch,
):
    """Forced dismissal after modal transfer cannot turn A back into pending work."""

    app = _build_production_app(configured_default="chat")
    _configure_native_ready_console(app)
    notices: list[str] = []
    status_started = asyncio.Event()
    status_cancelled = asyncio.Event()
    allow_status = asyncio.Event()

    async def block_return_status(self, target, snapshot):
        status_started.set()
        try:
            await allow_status.wait()
        except asyncio.CancelledError:
            status_cancelled.set()
            raise

    monkeypatch.setattr(
        app, "notify", lambda message, **_kwargs: notices.append(str(message))
    )
    monkeypatch.setattr(
        ChatScreen,
        "_mount_conversation_settings_return_status",
        block_return_status,
    )

    async with app.run_test(size=(100, 30)) as pilot:
        original_console = None
        for _ in range(200):
            content = app._navigation_outgoing_screen()
            if isinstance(content, ChatScreen):
                original_console = content
                break
            await pilot.pause(0.05)
        assert original_console is not None
        await _wait_for_selector(
            original_console,
            pilot,
            "#console-native-composer",
        )
        await _let_console_mount_consumers_run(original_console, pilot)
        store = original_console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot()
        original_console._suspended_conversation_settings = snapshot
        original_console._suspended_conversation_settings_token = 144
        target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )

        await app.handle_screen_navigation(NavigateToScreen("settings"))
        assert isinstance(app._navigation_outgoing_screen(), SettingsScreen)
        await app.handle_screen_navigation(
            NavigateToScreen("chat", target.to_context())
        )
        await wait_for_signal(
            status_started,
            what="blocked post-transfer Chat settings status",
        )

        returned_console = app._navigation_outgoing_screen()
        returned_modal = app.screen
        assert isinstance(returned_console, ChatScreen)
        assert returned_console is original_console
        assert isinstance(returned_modal, ConsoleSettingsModal)
        assert returned_console._suspended_conversation_settings is None
        assert (
            returned_modal.query_one("#console-settings-temperature", Input).value
            == "0.7.2"
        )
        status_at_transfer = app.pending_handoffs.exact_revision_status(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN,
            target.return_revision,
        )

        # The production router dismisses the modal before suspending its
        # cached Console. The accepted lifecycle does not
        # persist the force-dismissed modal draft; it only keeps the already
        # completed handoff from becoming retry work again.
        await app.handle_screen_navigation(NavigateToScreen("home"))
        assert not status_cancelled.is_set()
        allow_status.set()
        status_after_suspend = app.pending_handoffs.exact_revision_status(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN,
            target.return_revision,
        )
        saved_console_state = app.screen_state_store.restore(
            "chat",
            app._current_runtime_identity(),
        )
        assert saved_console_state is not None

        await app.handle_screen_navigation(NavigateToScreen("chat"))
        fresh_console = app._navigation_outgoing_screen()
        assert isinstance(fresh_console, ChatScreen)
        assert fresh_console is returned_console
        for _ in range(80):
            if not fresh_console._conversation_settings_return_restore_in_progress:
                break
            await pilot.pause(0.05)

        assert status_at_transfer == "settled"
        assert status_after_suspend == "settled"
        saved_native_console_state = saved_console_state["native_console_state"]
        assert saved_native_console_state["suspended_conversation_settings"] is None
        assert (
            saved_native_console_state["pending_conversation_settings_return_target"]
            is None
        )
        assert fresh_console._suspended_conversation_settings is None
        assert fresh_console._pending_conversation_settings_return_target is None
        assert not isinstance(app.screen, ConsoleSettingsModal)
        assert not any("Chat settings return was stale" in notice for notice in notices)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_mode",
    ("false_once", "raise_once", "raise_persistently"),
)
async def test_conversation_settings_return_atomic_failure_retains_retry_without_modal_owner(
    monkeypatch,
    failure_mode,
):
    """A failed atomic transfer keeps one source owner and a claimable retry."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 160
        target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )
        real_settle = app.pending_handoffs.settle_transferred_claim
        attempts = 0

        def fail_atomic_settlement(claim):
            nonlocal attempts
            if claim.revision == target.return_revision:
                attempts += 1
                if failure_mode == "raise_persistently" or (
                    failure_mode == "raise_once" and attempts == 1
                ):
                    raise RuntimeError("injected atomic settlement failure")
                if failure_mode == "false_once" and attempts == 1:
                    return False
            return real_settle(claim)

        monkeypatch.setattr(
            app.pending_handoffs,
            "settle_transferred_claim",
            fail_atomic_settlement,
        )
        console.apply_navigation_context(target.to_context())
        for _ in range(120):
            if (
                host.screen_stack[-1] is console
                and not console._conversation_settings_return_restore_in_progress
                and attempts >= 1
            ):
                break
            await pilot.pause(0.05)

        assert host.screen_stack[-1] is console
        assert console._suspended_conversation_settings is snapshot
        assert console._pending_conversation_settings_return_target == target
        assert console._pending_conversation_settings_return_claim is None
        assert not hasattr(
            console,
            "_pending_conversation_settings_transfer_cleanup_claim",
        )
        assert (
            app.pending_handoffs.exact_revision_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                target.return_revision,
            )
            == "pending"
        )

        console._consume_pending_conversation_settings_return()
        for _ in range(120):
            if (
                not console._conversation_settings_return_restore_in_progress
                and attempts >= 2
            ):
                break
            await pilot.pause(0.05)

        if failure_mode == "raise_persistently":
            assert host.screen_stack[-1] is console
            assert console._suspended_conversation_settings is snapshot
            assert console._pending_conversation_settings_return_target == target
            assert (
                app.pending_handoffs.exact_revision_status(
                    HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                    target.return_revision,
                )
                == "pending"
            )
            return

        modal = host.screen_stack[-1]
        assert isinstance(modal, ConsoleSettingsModal)
        assert console._suspended_conversation_settings is None
        assert console._pending_conversation_settings_return_target is None
        assert (
            app.pending_handoffs.exact_revision_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                target.return_revision,
            )
            == "settled"
        )


@pytest.mark.asyncio
async def test_conversation_settings_return_status_fault_blocks_replacement_until_retry(
    monkeypatch,
):
    """B remains pending until A's terminal state can be confirmed."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    # Isolate A's exact-status/finally contract from independent mount/resume
    # retry consumers. Those are legitimate retries, covered by router tests.
    consume_return = ChatScreen._consume_pending_conversation_settings_return
    monkeypatch.setattr(
        ChatScreen, "_consume_pending_conversation_settings_return", lambda self: None
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        first_snapshot = _conversation_settings_return_snapshot(model="first-model")
        replacement_snapshot = _conversation_settings_return_snapshot(
            model="replacement-model",
            focus_control_id="console-settings-model-change",
        )
        console._suspended_conversation_settings = first_snapshot
        console._suspended_conversation_settings_token = 161
        first_target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=first_snapshot,
        )
        real_status = app.pending_handoffs.exact_revision_status
        first_status_checks = 0
        reopened_tokens: list[int] = []
        replacement_target: ConsoleSettingsReturnTarget | None = None

        def fail_first_terminal_status_check(channel, revision):
            nonlocal first_status_checks
            if (
                channel is HandoffChannel.CONVERSATION_SETTINGS_RETURN
                and revision == first_target.return_revision
            ):
                first_status_checks += 1
                if first_status_checks == 2:
                    raise RuntimeError("injected exact-status failure")
            return real_status(channel, revision)

        async def transfer_without_mount(
            request_token,
            *,
            session_id,
            settings_revision,
            _on_transfer_committed=None,
        ):
            nonlocal replacement_target
            reopened_tokens.append(request_token)
            if request_token == 161:
                replacement_target = _stage_console_settings_return(
                    app,
                    session_id=session_id,
                    settings_revision=settings_revision,
                    snapshot=replacement_snapshot,
                )
                console._suspended_conversation_settings = replacement_snapshot
                console._suspended_conversation_settings_token = 162
                console.apply_navigation_context(replacement_target.to_context())
            assert _on_transfer_committed is not None
            assert _on_transfer_committed() is True
            if request_token == 162:
                console._suspended_conversation_settings = None
                console._suspended_conversation_settings_token = None
            return True

        async def skip_return_status(*_args, **_kwargs):
            return None

        monkeypatch.setattr(
            app.pending_handoffs,
            "exact_revision_status",
            fail_first_terminal_status_check,
        )
        monkeypatch.setattr(
            console,
            "_reopen_suspended_console_settings",
            transfer_without_mount,
        )
        monkeypatch.setattr(
            console,
            "_mount_conversation_settings_return_status",
            skip_return_status,
        )

        console.apply_navigation_context(first_target.to_context())
        consume_return(console)
        deadline = time.monotonic() + _ASYNC_SETTLE_TIMEOUT
        while time.monotonic() < deadline:
            if (
                reopened_tokens
                and not console._conversation_settings_return_restore_in_progress
            ):
                break
            await pilot.pause(0.05)
        else:
            raise AssertionError(
                "Timed out waiting for the first Chat settings return "
                "to finish restoring."
            )

        assert reopened_tokens == [161]
        assert replacement_target is not None
        assert (
            console._pending_conversation_settings_return_target == replacement_target
        )
        assert console._suspended_conversation_settings is replacement_snapshot
        assert (
            real_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                replacement_target.return_revision,
            )
            == "pending"
        )

        consume_return(console)
        deadline = time.monotonic() + _ASYNC_SETTLE_TIMEOUT
        while time.monotonic() < deadline:
            if (
                reopened_tokens == [161, 162]
                and not console._conversation_settings_return_restore_in_progress
            ):
                break
            await pilot.pause(0.05)
        else:
            raise AssertionError(
                "Timed out waiting for the replacement Chat settings "
                "return to finish restoring."
            )

        assert reopened_tokens == [161, 162]
        assert console._pending_conversation_settings_return_target is None
        assert console._suspended_conversation_settings is None
        assert (
            real_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                replacement_target.return_revision,
            )
            == "settled"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("settlement_failure", (False, True))
async def test_conversation_settings_return_covered_mount_cancellation_settles_before_unmount(
    monkeypatch,
    settlement_failure,
):
    """A covered mounted modal commits A before cancellation can release it."""

    app = _build_production_app(configured_default="chat")
    _configure_native_ready_console(app)
    notices: list[str] = []
    modal_covered = asyncio.Event()
    push_cancelled = asyncio.Event()

    monkeypatch.setattr(
        app,
        "notify",
        lambda message, **_kwargs: notices.append(str(message)),
    )

    async with app.run_test(size=(100, 30)) as pilot:
        console = None
        for _ in range(200):
            content = app._navigation_outgoing_screen()
            if isinstance(content, ChatScreen):
                console = content
                break
            await pilot.pause(0.05)
        assert console is not None
        await _wait_for_selector(
            console,
            pilot,
            "#console-native-composer",
        )
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        prior_session = store.create_session(
            title="Conversation C active before return",
            settings=ConsoleSessionSettings(
                provider="llama_cpp",
                model="conversation-c-model",
            ),
        )
        assert store.active_session_id == prior_session.id
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 145
        target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )
        if settlement_failure:
            monkeypatch.setattr(
                app.pending_handoffs,
                "settle_transferred_claim",
                lambda _claim: (_ for _ in ()).throw(
                    RuntimeError("injected atomic settlement failure")
                ),
            )
        real_push_screen = app.push_screen
        newer_overlay = ConfirmationDialog(
            title="Newer overlay",
            message="Cover the restoring Chat settings modal.",
        )

        def hold_covered_modal_push(screen, *args, **kwargs):
            mount = real_push_screen(screen, *args, **kwargs)
            if not isinstance(screen, ConsoleSettingsModal):
                return mount

            async def wait_while_covered():
                await mount
                await real_push_screen(newer_overlay)
                modal_covered.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    push_cancelled.set()
                    raise

            return wait_while_covered()

        monkeypatch.setattr(app, "push_screen", hold_covered_modal_push)
        console.apply_navigation_context(target.to_context())
        await wait_for_signal(
            modal_covered,
            what="covered Chat settings modal mount",
        )

        assert app.screen is newer_overlay
        covered_modal = next(
            screen
            for screen in app.screen_stack[:-1]
            if isinstance(screen, ConsoleSettingsModal)
        )
        console.workers.cancel_group(console, "conversation-settings-return")
        await wait_for_signal(
            push_cancelled,
            what="covered Chat settings push cancellation",
        )
        for _ in range(80):
            if not console._conversation_settings_return_restore_in_progress:
                break
            await pilot.pause(0.05)

        status_after_cancel = app.pending_handoffs.exact_revision_status(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN,
            target.return_revision,
        )
        if settlement_failure:
            assert push_cancelled.is_set()
            assert console._suspended_conversation_settings is snapshot
            assert console._pending_conversation_settings_return_target == target
            assert covered_modal._suspended_draft is None
            assert covered_modal.disabled is True
            assert status_after_cancel == "pending"
            assert store.active_session_id == prior_session.id
            return
        assert store.active_session_id == session.id
        assert console._suspended_conversation_settings is None
        assert covered_modal.capture_suspended_draft().settings.model == (
            snapshot.settings.model
        )

        await app.handle_screen_navigation(NavigateToScreen("home"))
        assert console not in app.screen_stack
        saved_console_state = app.screen_state_store.restore(
            "chat",
            app._current_runtime_identity(),
        )
        assert saved_console_state is not None
        saved_native_console_state = saved_console_state["native_console_state"]

        await app.handle_screen_navigation(NavigateToScreen("chat"))
        fresh_console = app._navigation_outgoing_screen()
        assert isinstance(fresh_console, ChatScreen)
        for _ in range(80):
            if not fresh_console._conversation_settings_return_restore_in_progress:
                break
            await pilot.pause(0.05)

        assert status_after_cancel == "settled"
        assert (
            saved_native_console_state["pending_conversation_settings_return_target"]
            is None
        )
        assert fresh_console._pending_conversation_settings_return_target is None
        assert not isinstance(app.screen, ConsoleSettingsModal)
        assert not any("Chat settings return was stale" in notice for notice in notices)


@pytest.mark.asyncio
async def test_conversation_settings_return_posttransfer_cancellation_keeps_target_session(
    monkeypatch,
):
    """A settled modal transfer keeps target A active when cancellation propagates."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    transfer_cancelled = asyncio.Event()

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        target_session = store.ensure_session()
        prior_session = store.create_session(
            title="Conversation C active before return",
            settings=ConsoleSessionSettings(
                provider="llama_cpp",
                model="conversation-c-model",
            ),
        )
        assert store.active_session_id == prior_session.id
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 147
        target = _stage_console_settings_return(
            app,
            session_id=target_session.id,
            settings_revision=store.session_settings_revision(target_session.id),
            snapshot=snapshot,
        )

        async def cancel_after_transfer(
            _request_token,
            *,
            session_id,
            settings_revision,
            _on_transfer_committed=None,
        ):
            assert session_id == target_session.id
            assert settings_revision == target.settings_revision
            assert _on_transfer_committed is not None
            assert _on_transfer_committed() is True
            console._suspended_conversation_settings = None
            console._suspended_conversation_settings_token = None
            transfer_cancelled.set()
            raise asyncio.CancelledError

        monkeypatch.setattr(
            console,
            "_reopen_suspended_console_settings",
            cancel_after_transfer,
        )
        console.apply_navigation_context(target.to_context())
        await wait_for_signal(
            transfer_cancelled,
            what="post-transfer Chat settings cancellation",
        )
        for _ in range(80):
            if not console._conversation_settings_return_restore_in_progress:
                break
            await pilot.pause(0.05)

        assert store.active_session_id == target_session.id
        assert (
            app.pending_handoffs.exact_revision_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                target.return_revision,
            )
            == "settled"
        )
        assert console._pending_conversation_settings_return_target is None
        assert console._suspended_conversation_settings is None


@pytest.mark.asyncio
async def test_dirty_return_confirmation_survives_real_router_navigation_away_and_back(
    monkeypatch,
):
    """A force-dismissed discard dialog must not orphan the pending return."""

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = _build_production_app(configured_default="chat")
    app.chat_api_provider_value = "openai"
    app.chat_api_model_value = "gpt-5"
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {"openai": {}}
    app.providers_models = {"openai": ["gpt-5"]}

    async with app.run_test(size=(100, 30)) as pilot:
        original_console = None
        for _ in range(200):
            content = app._navigation_outgoing_screen()
            if isinstance(content, ChatScreen):
                original_console = content
                break
            await pilot.pause(0.05)
        assert original_console is not None
        await _wait_for_selector(
            original_console,
            pilot,
            "#console-native-composer",
        )
        store = original_console._ensure_console_chat_store()
        session = store.ensure_session()
        store.replace_session_settings(
            session.id,
            ConsoleSessionSettings(provider="openai", model="gpt-5"),
        )

        assert await original_console._open_console_settings() is True
        for _ in range(80):
            if isinstance(app.screen, ConsoleSettingsModal):
                break
            await pilot.pause(0.05)
        assert isinstance(app.screen, ConsoleSettingsModal)
        await _click_configure_credential(pilot, app.screen)

        original_settings = None
        for _ in range(200):
            if isinstance(app.screen, SettingsScreen):
                original_settings = app.screen
                break
            await pilot.pause(0.05)
        assert original_settings is not None
        await _wait_for_selector(
            original_settings,
            pilot,
            "#settings-provider-api-key",
        )
        dirty_key = "DUMMY-FORCED-DISMISS-RETURN-KEY"
        original_settings.query_one(
            "#settings-provider-api-key", Input
        ).value = dirty_key
        for _ in range(80):
            return_without_save = original_settings.query_one(
                "#settings-provider-return-without-save", Button
            )
            if return_without_save.display and not return_without_save.disabled:
                break
            await pilot.pause(0.05)
        assert return_without_save.display is True
        return_without_save.press()
        for _ in range(80):
            if isinstance(app.screen, ConfirmationDialog):
                break
            await pilot.pause(0.05)
        assert isinstance(app.screen, ConfirmationDialog)
        return_revision = original_settings._provider_return_target.return_revision

        # This is the ordinary app navigation path. It snapshots the Settings
        # content screen, then forcibly dismisses the pushed confirmation
        # overlay with dismiss(None) before replacing Settings.
        await app.handle_screen_navigation(NavigateToScreen("home"))
        assert type(app.screen).__name__ == "HomeScreen"
        assert original_settings not in app.screen_stack
        settings_snapshot = app.screen_state_store.restore(
            "settings", app._current_runtime_identity()
        )
        assert settings_snapshot is not None
        continuation = settings_snapshot["provider_return_continuation"]
        assert set(continuation) == {"target", "conflict", "outcome"}
        assert continuation["target"]["return_revision"] == return_revision
        assert continuation["conflict"] is False
        assert continuation["outcome"] is None
        assert dirty_key not in repr(continuation)
        assert (
            app.pending_handoffs.exact_revision_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                return_revision,
            )
            == "pending"
        )

        await app.handle_screen_navigation(NavigateToScreen("settings"))
        fresh_settings = app.screen
        assert isinstance(fresh_settings, SettingsScreen)
        assert fresh_settings is not original_settings
        await _wait_for_selector(
            fresh_settings,
            pilot,
            "#settings-provider-api-key",
        )
        restored_input = fresh_settings.query_one("#settings-provider-api-key", Input)
        restored_return = fresh_settings.query_one(
            "#settings-provider-return-without-save", Button
        )
        assert restored_input.value == dirty_key
        assert fresh_settings._provider_return_target is not None
        assert fresh_settings._provider_return_target.return_revision == return_revision
        assert restored_return.display is True
        assert restored_return.disabled is False

        # The restored controls are actionable, not merely visible: retrying
        # the same pending handoff completes the return through the real router.
        restored_return.press()
        await _wait_until(
            pilot,
            lambda: isinstance(app.screen, ConfirmationDialog),
            lambda: f"confirmation never opened; screen={app.screen!r}",
        )
        # The dialog is on top before it has composed its buttons.
        await _wait_for_selector(app.screen, pilot, "#confirm-button")
        app.screen.query_one("#confirm-button", Button).press()
        returned_modal = None
        for _ in range(240):
            if isinstance(app.screen, ConsoleSettingsModal):
                returned_modal = app.screen
                break
            await pilot.pause(0.05)
        assert returned_modal is not None
        await _wait_for_selector(
            returned_modal,
            pilot,
            "#console-settings-return-status",
        )
        assert "Returned without saving" in str(
            returned_modal.query_one(
                "#console-settings-return-status", Static
            ).renderable
        )


@pytest.mark.asyncio
async def test_conversation_settings_return_router_failure_before_mount_keeps_handoff_pending(
    monkeypatch,
):
    """Applying context to an unmounted target must not acquire its handoff."""

    app = _build_production_app(configured_default="chat")
    _configure_native_ready_console(app)

    async with app.run_test(size=(100, 30)) as pilot:
        original_console = None
        for _ in range(200):
            content = app._navigation_outgoing_screen()
            if isinstance(content, ChatScreen):
                original_console = content
                break
            await pilot.pause(0.05)
        assert original_console is not None
        await _wait_for_selector(
            original_console,
            pilot,
            "#console-native-composer",
        )
        await _let_console_mount_consumers_run(original_console, pilot)
        store = original_console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot()
        original_console._suspended_conversation_settings = snapshot
        original_console._suspended_conversation_settings_token = 41
        target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )

        await app.handle_screen_navigation(NavigateToScreen("settings"))
        assert isinstance(app._navigation_outgoing_screen(), SettingsScreen)
        monkeypatch.setattr(
            app,
            "_dismiss_navigation_overlays",
            AsyncMock(return_value=False),
        )

        outcomes: list[bool] = []
        await app.handle_screen_navigation(
            NavigateToScreen(
                "chat",
                target.to_context(),
                on_completion=outcomes.append,
            )
        )

        assert outcomes == [False]
        assert isinstance(app._navigation_outgoing_screen(), SettingsScreen)
        assert (
            app.pending_handoffs.exact_revision_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                target.return_revision,
            )
            == "pending"
        )
        claim = app.pending_handoffs.claim(HandoffChannel.CONVERSATION_SETTINGS_RETURN)
        assert claim is not None
        assert claim.revision == target.return_revision
        assert app.pending_handoffs.release(claim)


@pytest.mark.asyncio
async def test_conversation_settings_return_rapid_unmount_before_consumer_keeps_handoff_pending(
    monkeypatch,
):
    """A newly mounted Console can leave before its deferred consumer runs."""

    app = _build_production_app(configured_default="chat")
    _configure_native_ready_console(app)

    async with app.run_test(size=(100, 30)) as pilot:
        original_console = None
        for _ in range(200):
            content = app._navigation_outgoing_screen()
            if isinstance(content, ChatScreen):
                original_console = content
                break
            await pilot.pause(0.05)
        assert original_console is not None
        await _wait_for_selector(
            original_console,
            pilot,
            "#console-native-composer",
        )
        await _let_console_mount_consumers_run(original_console, pilot)
        store = original_console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot()
        original_console._suspended_conversation_settings = snapshot
        original_console._suspended_conversation_settings_token = 42
        target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )

        await app.handle_screen_navigation(NavigateToScreen("settings"))
        monkeypatch.setattr(
            ChatScreen,
            "_consume_pending_conversation_settings_return",
            lambda self: None,
        )
        await app.handle_screen_navigation(
            NavigateToScreen("chat", target.to_context())
        )
        returned_console = app._navigation_outgoing_screen()
        assert isinstance(returned_console, ChatScreen)

        await app.handle_screen_navigation(NavigateToScreen("settings"))

        assert returned_console not in app.screen_stack
        assert (
            app.pending_handoffs.exact_revision_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                target.return_revision,
            )
            == "pending"
        )


@pytest.mark.asyncio
async def test_conversation_settings_return_suspend_releases_acquired_exact_claim(
    monkeypatch,
):
    """Suspend releases the exact claim without relying on worker cancellation."""

    app = _build_production_app(configured_default="chat")
    _configure_native_ready_console(app)
    restore_started = asyncio.Event()
    restore_cancelled = asyncio.Event()
    allow_restore_exit = asyncio.Event()

    async with app.run_test(size=(100, 30)) as pilot:
        console = None
        for _ in range(200):
            content = app._navigation_outgoing_screen()
            if isinstance(content, ChatScreen):
                console = content
                break
            await pilot.pause(0.05)
        assert console is not None
        await _wait_for_selector(
            console, pilot, "#console-native-composer"
        )
        await _let_console_mount_consumers_run(console, pilot)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 43
        target = _stage_console_settings_return(
            app,
            session_id=session.id,
            settings_revision=store.session_settings_revision(session.id),
            snapshot=snapshot,
        )

        async def hold_restore(**_kwargs):
            restore_started.set()
            while not allow_restore_exit.is_set():
                try:
                    await allow_restore_exit.wait()
                except asyncio.CancelledError:
                    restore_cancelled.set()
            return False

        monkeypatch.setattr(console, "_open_console_settings", hold_restore)
        console.apply_navigation_context(target.to_context())
        console._consume_pending_conversation_settings_return()
        try:
            await wait_for_signal(restore_started, what="Chat settings restore claim")
            assert (
                app.pending_handoffs.exact_revision_status(
                    HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                    target.return_revision,
                )
                == "in_flight"
            )
            replacement_revision = app.pending_handoffs.stage(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                ConversationSettingsReturnIntent(
                    session.id,
                    store.session_settings_revision(session.id),
                    "model",
                    None,
                ),
            )
            await app.handle_screen_navigation(NavigateToScreen("settings"))
            assert not restore_cancelled.is_set()
            assert console not in app.screen_stack
            assert (
                app.pending_handoffs.exact_revision_status(
                    HandoffChannel.CONVERSATION_SETTINGS_RETURN,
                    target.return_revision,
                )
                == "superseded"
            )
            replacement_claim = app.pending_handoffs.claim(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN
            )
            assert replacement_claim is not None
            assert replacement_claim.revision == replacement_revision
            assert app.pending_handoffs.release(replacement_claim)
        finally:
            allow_restore_exit.set()


@pytest.mark.asyncio
async def test_console_chat_lifecycle_state_survives_screen_recreation_return():
    """Verify Console chat tabs, transcript, and draft restore after recreation."""
    app = _build_console_send_test_app()
    _configure_native_ready_console(app, model="test-model")
    app.console_provider_gateway_factory = lambda: CapturingGateway(
        chunks=("assistant return",)
    )
    saved_state: dict | None = None
    first_session_id: str | None = None
    second_session_id: str | None = None

    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("typed text")
        composer.insert_pasted_text(" and pasted text")
        assert "typed text and pasted text" in _visible_text(console)

        console.query_one("#console-send-message", Button).press()
        await _wait_for_text(console, pilot, "assistant return")

        store = console._ensure_console_chat_store()
        first_session_id = store.active_session_id
        assert first_session_id is not None
        await pilot.click("#console-new-chat-tab")
        second_session_id = await _wait_for_active_session_change(
            store,
            pilot,
            first_session_id,
        )
        await _wait_for_selector(
            console, pilot, f"#console-session-tab-{second_session_id}"
        )
        composer.load_draft("draft before return")
        await console._sync_native_console_chat_ui()

        saved_state = console.save_state()

    assert saved_state is not None
    assert first_session_id is not None
    assert second_session_id is not None

    restored_host = RestoredConsoleHarness(app, saved_state)
    async with restored_host.run_test(size=(160, 48)) as pilot:
        console = restored_host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _wait_for_selector(
            console, pilot, f"#console-session-tab-{second_session_id}"
        )
        await _wait_for_text(console, pilot, "draft before return")

        store = console._ensure_console_chat_store()
        assert store.active_session_id == second_session_id

        await pilot.click(f"#console-session-tab-{first_session_id}")
        await _wait_for_active_session(store, pilot, first_session_id)
        await _wait_for_text(console, pilot, "typed text and pasted text")
        await _wait_for_text(console, pilot, "assistant return")


@pytest.mark.parametrize(
    ("field", "value"),
    (
        pytest.param("source", "library", id="wrong-origin"),
        pytest.param("item_type", "persona-card", id="wrong-item-type"),
        pytest.param("runtime_backend", "LOCAL", id="non-exact-runtime-source"),
        pytest.param("source_owner", "server", id="contradictory-owner"),
        pytest.param(
            "source_selector_state",
            "server",
            id="contradictory-selector",
        ),
    ),
)
def test_character_start_handoff_requires_exact_coherent_envelope(
    field,
    value,
):
    payload = _character_start_handoff()
    setattr(payload, field, value)

    assert session_module._character_session_identity_from_handoff(payload) is None


@pytest.mark.parametrize(
    ("metadata_key", "value"),
    (
        pytest.param("intent", " start_chat", id="non-exact-intent"),
        pytest.param("selected_kind", " character", id="non-exact-kind"),
        pytest.param("backend", "server", id="contradictory-backend"),
        pytest.param("backend", None, id="missing-backend"),
    ),
)
def test_character_start_handoff_requires_exact_coherent_metadata(
    metadata_key,
    value,
):
    payload = _character_start_handoff()
    payload.metadata[metadata_key] = value

    assert session_module._character_session_identity_from_handoff(payload) is None


@pytest.mark.parametrize(
    "character_id",
    (
        pytest.param("01", id="leading-zero"),
        pytest.param(" 7", id="leading-whitespace"),
        pytest.param("7 ", id="trailing-whitespace"),
        pytest.param("７", id="unicode-digit"),
        pytest.param("0", id="zero"),
        pytest.param("-1", id="negative"),
        pytest.param(7.0, id="float"),
        pytest.param(True, id="bool"),
        pytest.param(7, id="integer"),
        pytest.param("9" * 5000, id="overlong"),
        pytest.param(str(1 << 63), id="signed-64-overflow"),
    ),
)
def test_character_start_handoff_requires_canonical_positive_numeric_wire_id(
    character_id,
):
    payload = _character_start_handoff(character_id=character_id)

    assert session_module._character_session_identity_from_handoff(payload) is None


@pytest.mark.parametrize(
    ("record_id", "target_id"),
    (
        pytest.param(None, "local:character:7", id="missing-record"),
        pytest.param("7", None, id="missing-target"),
        pytest.param("7", "local:character:8", id="conflicting-ids"),
    ),
)
def test_character_start_handoff_requires_matching_record_and_target_ids(
    record_id,
    target_id,
):
    payload = _character_start_handoff()
    payload.metadata["selected_record_id"] = record_id
    payload.metadata["selected_target_id"] = target_id

    assert session_module._character_session_identity_from_handoff(payload) is None


def test_persona_handoff_accepts_exact_coherent_payload():
    payload = _persona_start_handoff()
    assert _persona_session_identity_from_handoff(payload) == (
        "local",
        "local-persona-abc",
        "Archivist",
        "local-persona-abc",
    )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        pytest.param("item_type", "character-card", id="character-item-type"),
        pytest.param("runtime_backend", "LOCAL", id="non-exact-runtime-source"),
        pytest.param("source_owner", "server", id="contradictory-owner"),
    ),
)
def test_persona_handoff_rejects_incoherent_envelope(field, value):
    payload = _persona_start_handoff()
    setattr(payload, field, value)

    assert _persona_session_identity_from_handoff(payload) is None


def test_persona_handoff_rejects_character_kind_and_target_mismatch():
    character_payload = _character_start_handoff()
    assert _persona_session_identity_from_handoff(character_payload) is None
    mismatched = _persona_start_handoff()
    mismatched.metadata["selected_target_id"] = "local:persona:someone-else"
    assert _persona_session_identity_from_handoff(mismatched) is None


def test_persona_handoff_preserves_opaque_string_id():
    payload = _persona_start_handoff(persona_id="srv-persona-7")
    payload.metadata["selected_target_id"] = "local:persona:srv-persona-7"
    identity = _persona_session_identity_from_handoff(payload)
    assert identity is not None
    assert identity[1] == "srv-persona-7"  # never int-coerced


def test_persona_seed_expands_user_and_persona_macros():
    seed = _persona_session_prompt_seed(
        {
            "id": "local-persona-abc",
            "name": "Archivist",
            "system_prompt": "Guide {{user}} as {{persona}} ({{char}}).",
        },
        user_name="Rowan",
    )
    assert seed.name == "Archivist"
    assert seed.system_template == "Guide {{user}} as {{persona}} ({{char}})."
    assert seed.system_prompt == "Guide Rowan as Archivist (Archivist)."


def test_persona_seed_without_system_prompt_stays_empty():
    seed = _persona_session_prompt_seed(
        {"id": "local-persona-abc", "name": "Archivist"}, user_name="Rowan"
    )
    assert seed.system_template == ""
    assert seed.system_prompt == ""


def test_persona_seed_uses_name_hint_and_stays_single_pass():
    seed = _persona_session_prompt_seed(
        {"id": "p1", "system_prompt": "Hi {{user}}"},
        name_hint=" {{char}} ",
        user_name="{{user}}",
    )
    # The hint is sanitized but never macro-expanded; the user name is
    # substituted literally exactly once (ADR-046 single-pass rule).
    assert seed.name == "{{char}}"
    assert seed.system_prompt == "Hi {{user}}"


@pytest.mark.asyncio
async def test_local_character_handoff_uses_db_authority_and_scoped_card_service(
    monkeypatch,
):
    authority_id = "local-authority"
    card_model = SimpleNamespace(model_dump=Mock(return_value=_character_card()))
    runtime = _character_handoff_runtime(
        local_authority=authority_id,
        card=card_model,
    )
    runtime.resolver.side_effect = AssertionError(
        "local handoff must not resolve server authority"
    )
    started, store = await _run_character_handoff(
        monkeypatch,
        runtime,
        _character_start_handoff(runtime_backend="local"),
    )

    assert started is True
    runtime.db.get_local_authority_id.assert_called_once_with()
    runtime.db.get_character_card_by_id.assert_not_called()
    runtime.scope_service.get_character.assert_awaited_once_with(7, mode="local")
    card_model.model_dump.assert_called_once_with(mode="json")
    runtime.resolver.assert_not_awaited()
    assert store.create_kwargs is not None
    assert store.create_kwargs["runtime_backend"] == "local"
    assert store.create_kwargs["assistant_kind"] == "character"
    assert store.create_kwargs["assistant_id"] == "7"
    assert store.create_kwargs["assistant_authority_id"] == authority_id
    assert store.create_kwargs["character_id"] == 7
    assert store.session is not None
    assert store.session.local_character_id() == 7
    assert store.session.character_ref() is not None
    assert store.session.character_ref().authority_id == authority_id
    assert store.identity_at_append is not None
    assert store.identity_at_append["character_ref"] == store.session.character_ref()
    assert store.messages == [
        {
            "session_id": store.session.id,
            "role": ConsoleMessageRole.ASSISTANT,
            "content": "Hello User, I am Elara.",
            "persist": True,
        }
    ]


@pytest.mark.asyncio
async def test_local_character_handoff_without_db_authority_falls_back(
    monkeypatch,
):
    runtime = _character_handoff_runtime()
    runtime.db.get_local_authority_id.side_effect = RuntimeError("unavailable")
    started, store = await _run_character_handoff(
        monkeypatch,
        runtime,
        _character_start_handoff(),
    )

    assert started is False
    runtime.scope_service.get_character.assert_not_awaited()
    assert store.session is None


@pytest.mark.asyncio
async def test_local_character_handoff_without_scoped_card_falls_back(monkeypatch):
    runtime = _character_handoff_runtime(card=None)
    started, store = await _run_character_handoff(
        monkeypatch,
        runtime,
        _character_start_handoff(),
    )

    assert started is False
    runtime.scope_service.get_character.assert_awaited_once_with(7, mode="local")
    runtime.db.get_character_card_by_id.assert_not_called()
    assert store.session is None


@pytest.mark.parametrize("runtime_backend", ("local", "server"))
@pytest.mark.parametrize(
    "returned_character_id",
    (
        pytest.param(_DEFAULT_HANDOFF_VALUE, id="missing-id"),
        pytest.param("07", id="noncanonical-id"),
        pytest.param(8, id="mismatched-id"),
    ),
)
@pytest.mark.asyncio
async def test_character_handoff_requires_exact_returned_card_identity(
    monkeypatch,
    runtime_backend,
    returned_character_id,
):
    card = _character_card()
    if returned_character_id is _DEFAULT_HANDOFF_VALUE:
        card.pop("id")
    else:
        card["id"] = returned_character_id
    active_server_id = "configured-target-7" if runtime_backend == "server" else None
    runtime = _character_handoff_runtime(
        active_server_id=active_server_id,
        card=card,
    )

    started, store = await _run_character_handoff(
        monkeypatch,
        runtime,
        _character_start_handoff(
            runtime_backend=runtime_backend,
            active_server_profile_id=active_server_id,
        ),
    )

    assert started is False
    runtime.scope_service.get_character.assert_awaited_once_with(
        7,
        mode=runtime_backend,
    )
    assert store.session is None
    assert store.messages == []


@pytest.mark.asyncio
async def test_cancel_after_character_session_commit_consumes_without_replay(
    monkeypatch,
):
    runtime = _character_handoff_runtime()
    runtime.app.pending_handoffs = PendingHandoffStore()
    runtime.app.pending_handoffs.stage(
        HandoffChannel.CHAT,
        _character_start_handoff(),
    )
    store = _CharacterHandoffStore()
    screen = _handoff_chat_screen(monkeypatch, runtime.app, store)
    sync_started = asyncio.Event()
    hold_sync = asyncio.Event()

    async def _block_post_commit_sync():
        sync_started.set()
        await hold_sync.wait()

    monkeypatch.setattr(
        screen,
        "_sync_native_console_chat_ui",
        _block_post_commit_sync,
    )

    consume_task = asyncio.create_task(screen._consume_pending_chat_handoff())
    await asyncio.wait_for(sync_started.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)
    consume_task.cancel()
    await consume_task

    assert store.session is not None
    assert len(store.messages) == 1
    assert not runtime.app.pending_handoffs.has_pending(HandoffChannel.CHAT)

    await screen._consume_pending_chat_handoff()

    assert len(store.messages) == 1
    assert not runtime.app.pending_handoffs.has_pending(HandoffChannel.CHAT)


@pytest.mark.asyncio
async def test_server_character_handoff_scopes_exact_target_without_local_projection(
    monkeypatch,
):
    expected_server_id = "configured-target-7"
    authority_id = "server-user-v1:" + ("a" * 64)
    runtime = _character_handoff_runtime(
        active_server_id=expected_server_id,
        server_authority=authority_id,
    )
    runtime.db.get_local_authority_id.side_effect = AssertionError(
        "server handoff must not use local authority"
    )
    started, store = await _run_character_handoff(
        monkeypatch,
        runtime,
        _character_start_handoff(
            runtime_backend="server",
            active_server_profile_id=expected_server_id,
        ),
    )

    assert started is True
    runtime.resolver.assert_awaited_once_with(expected_server_id=expected_server_id)
    runtime.scope_service.get_character.assert_awaited_once_with(7, mode="server")
    runtime.db.get_local_authority_id.assert_not_called()
    runtime.db.get_character_card_by_id.assert_not_called()
    assert store.create_kwargs is not None
    assert store.create_kwargs["runtime_backend"] == "server"
    assert store.create_kwargs["assistant_kind"] == "character"
    assert store.create_kwargs["assistant_id"] == "7"
    assert store.create_kwargs["assistant_authority_id"] == authority_id
    assert store.create_kwargs["character_id"] is None
    assert store.session is not None
    assert store.session.local_character_id() is None
    assert store.session.character_ref() is not None
    assert store.session.character_ref().source == "server"
    assert store.session.character_ref().authority_id == authority_id
    assert store.session.character_ref().character_id == "7"
    assert store.identity_at_append is not None
    assert store.identity_at_append["character_ref"] == store.session.character_ref()


@pytest.mark.asyncio
async def test_server_identity_failure_still_seeds_unscoped_character_session(
    monkeypatch,
):
    expected_server_id = "configured-target-7"
    runtime = _character_handoff_runtime(
        active_server_id=expected_server_id,
    )
    runtime.resolver.side_effect = RuntimeError("identity unavailable")
    started, store = await _run_character_handoff(
        monkeypatch,
        runtime,
        _character_start_handoff(
            runtime_backend="server",
            active_server_profile_id=expected_server_id,
        ),
    )

    assert started is True
    runtime.resolver.assert_awaited_once_with(expected_server_id=expected_server_id)
    runtime.scope_service.get_character.assert_awaited_once_with(7, mode="server")
    assert store.session is not None
    assert store.session.runtime_backend == "server"
    assert store.session.assistant_kind == "character"
    assert store.session.assistant_authority_id is None
    assert store.session.character_id is None
    assert store.session.character_ref() is None
    assert [message["content"] for message in store.messages] == [
        "Hello User, I am Elara."
    ]


@pytest.mark.parametrize(
    "resolved_authority_id",
    (
        pytest.param(
            "server-user-v2:" + ("a" * 64),
            id="wrong-prefix",
        ),
        pytest.param(
            "server-user-v1:" + ("a" * 63),
            id="short-digest",
        ),
        pytest.param(
            "server-user-v1:" + ("a" * 65),
            id="long-digest",
        ),
        pytest.param(
            "server-user-v1:" + ("A" * 64),
            id="uppercase-digest",
        ),
        pytest.param(7, id="non-string"),
        pytest.param(
            " server-user-v1:" + ("a" * 64),
            id="leading-whitespace",
        ),
        pytest.param(
            "server-user-v1:" + ("a" * 64) + " ",
            id="trailing-whitespace",
        ),
    ),
)
@pytest.mark.asyncio
async def test_server_character_handoff_rejects_malformed_resolver_authority(
    monkeypatch,
    resolved_authority_id,
):
    expected_server_id = "configured-target-7"
    runtime = _character_handoff_runtime(
        active_server_id=expected_server_id,
        server_authority=resolved_authority_id,
    )

    started, store = await _run_character_handoff(
        monkeypatch,
        runtime,
        _character_start_handoff(
            runtime_backend="server",
            active_server_profile_id=expected_server_id,
        ),
    )

    assert started is True
    assert store.session is not None
    assert store.session.assistant_authority_id is None
    assert store.session.character_ref() is None


@pytest.mark.asyncio
async def test_server_target_mismatch_before_resolver_fetches_nothing(monkeypatch):
    runtime = _character_handoff_runtime(
        active_server_id="different-target",
    )
    started, store = await _run_character_handoff(
        monkeypatch,
        runtime,
        _character_start_handoff(
            runtime_backend="server",
            active_server_profile_id="configured-target-7",
        ),
    )

    assert started is False
    runtime.resolver.assert_not_awaited()
    runtime.scope_service.get_character.assert_not_awaited()
    assert store.session is None


@pytest.mark.asyncio
async def test_server_target_switch_during_resolver_discards_authority(monkeypatch):
    expected_server_id = "configured-target-7"
    runtime = _character_handoff_runtime(
        active_server_id=expected_server_id,
    )

    async def _switch_target(**kwargs):
        assert kwargs == {"expected_server_id": expected_server_id}
        runtime.app.active_server_id = "different-target"
        return "server-user-v1:" + ("b" * 64)

    runtime.resolver.side_effect = _switch_target
    started, store = await _run_character_handoff(
        monkeypatch,
        runtime,
        _character_start_handoff(
            runtime_backend="server",
            active_server_profile_id=expected_server_id,
        ),
    )

    assert started is False
    runtime.resolver.assert_awaited_once_with(expected_server_id=expected_server_id)
    runtime.scope_service.get_character.assert_not_awaited()
    assert store.session is None


@pytest.mark.asyncio
async def test_server_target_switch_during_card_fetch_discards_card(monkeypatch):
    expected_server_id = "configured-target-7"
    runtime = _character_handoff_runtime(
        active_server_id=expected_server_id,
    )

    async def _fetch_then_switch(character_id, *, mode):
        assert (character_id, mode) == (7, "server")
        runtime.app.active_server_id = "different-target"
        return _character_card()

    runtime.scope_service.get_character.side_effect = _fetch_then_switch
    started, store = await _run_character_handoff(
        monkeypatch,
        runtime,
        _character_start_handoff(
            runtime_backend="server",
            active_server_profile_id=expected_server_id,
        ),
    )

    assert started is False
    runtime.resolver.assert_awaited_once_with(expected_server_id=expected_server_id)
    runtime.scope_service.get_character.assert_awaited_once_with(7, mode="server")
    assert store.session is None


@pytest.mark.parametrize(
    "authenticated_transition",
    ("a_to_b", "a_to_b_to_a"),
)
@pytest.mark.asyncio
async def test_server_authenticated_context_change_during_card_fetch_aborts_session(
    monkeypatch,
    authenticated_transition,
):
    expected_server_id = "configured-target-7"
    runtime = _character_handoff_runtime(
        active_server_id=expected_server_id,
    )
    card_fetch_started = asyncio.Event()
    release_card_fetch = asyncio.Event()

    async def _blocked_card_fetch(character_id, *, mode):
        assert (character_id, mode) == (7, "server")
        card_fetch_started.set()
        await release_card_fetch.wait()
        return _character_card()

    runtime.scope_service.get_character.side_effect = _blocked_card_fetch
    handoff = asyncio.create_task(
        _run_character_handoff(
            monkeypatch,
            runtime,
            _character_start_handoff(
                runtime_backend="server",
                active_server_profile_id=expected_server_id,
            ),
        )
    )
    await wait_for_background_signal(
        card_fetch_started,
        handoff,
        what="the character-card fetch",
    )

    runtime.authority_context_state["current"] = SimpleNamespace(account="B")
    if authenticated_transition == "a_to_b_to_a":
        runtime.authority_context_state["current"] = SimpleNamespace(account="A")
    assert runtime.app.active_server_id == expected_server_id

    release_card_fetch.set()
    started, store = await handoff

    assert started is False
    assert runtime.resolve_captures == [runtime.initial_capture]
    runtime.scope_service.get_character.assert_awaited_once_with(7, mode="server")
    assert store.session is None
    assert store.messages == []


@pytest.mark.asyncio
async def test_server_authenticated_context_change_during_resolver_fetches_no_card(
    monkeypatch,
):
    expected_server_id = "configured-target-7"
    runtime = _character_handoff_runtime(
        active_server_id=expected_server_id,
    )

    async def _resolve_then_change(**kwargs):
        assert kwargs == {"expected_server_id": expected_server_id}
        runtime.authority_context_state["current"] = SimpleNamespace(account="B")
        return "server-user-v1:" + ("b" * 64)

    runtime.resolver.side_effect = _resolve_then_change
    started, store = await _run_character_handoff(
        monkeypatch,
        runtime,
        _character_start_handoff(
            runtime_backend="server",
            active_server_profile_id=expected_server_id,
        ),
    )

    assert started is False
    assert runtime.resolve_captures == [runtime.initial_capture]
    runtime.scope_service.get_character.assert_not_awaited()
    assert store.session is None


@pytest.mark.asyncio
async def test_server_authenticated_context_change_immediately_before_commit_aborts(
    monkeypatch,
):
    expected_server_id = "configured-target-7"
    runtime = _character_handoff_runtime(
        active_server_id=expected_server_id,
    )
    store = _CharacterHandoffStore()
    screen = _handoff_chat_screen(monkeypatch, runtime.app, store)

    def _settings_then_change_context():
        runtime.authority_context_state["current"] = SimpleNamespace(account="B")
        return ConsoleSessionSettings(
            provider="anthropic",
            model="claude-3-haiku",
        )

    monkeypatch.setattr(
        screen._session,
        "_default_console_session_settings",
        _settings_then_change_context,
    )
    started = await screen._session._start_character_console_session(
        _character_start_handoff(
            runtime_backend="server",
            active_server_profile_id=expected_server_id,
        )
    )

    assert started is False
    assert runtime.resolve_captures == [runtime.initial_capture]
    assert store.session is None
    assert store.messages == []


@pytest.mark.asyncio
async def test_persona_start_chat_does_not_create_character_session(monkeypatch):
    runtime = _character_handoff_runtime(
        active_server_id="configured-target-7",
    )
    started, store = await _run_character_handoff(
        monkeypatch,
        runtime,
        _character_start_handoff(
            runtime_backend="server",
            selected_kind="persona",
            active_server_profile_id="configured-target-7",
            character_id="p-7",
        ),
    )

    assert started is False
    runtime.resolver.assert_not_awaited()
    runtime.scope_service.get_character.assert_not_awaited()
    assert store.session is None


@pytest.mark.asyncio
async def test_persona_start_chat_binds_local_persona_session(monkeypatch):
    runtime = _persona_handoff_runtime()
    store = _CharacterHandoffStore()
    screen = _handoff_chat_screen(monkeypatch, runtime.app, store)

    started = await screen._session._start_persona_console_session(
        _persona_start_handoff()
    )

    assert started is True
    session = store.session
    assert session is not None
    assert session.runtime_backend == "local"
    assert session.assistant_kind == "persona"
    assert session.assistant_id == "local-persona-abc"
    # ADR-037: persona sessions never carry an authority id, local included.
    assert session.assistant_authority_id is None
    assert session.assistant_name == "Archivist"
    assert session.character_name is None
    assert session.character_ref() is None
    assert session.persona_system_template == "Guide {{user}} as {{persona}}."
    assert session.settings is not None
    # app_config={} -> global display name falls back to "User".
    assert session.settings.system_prompt == "Guide User as Archivist."
    # Personas have no greeting: seeding appends no message.
    assert store.messages == []
    runtime.scope_service.get_persona_profile.assert_awaited_once_with(
        "local-persona-abc", mode="local"
    )
    runtime.scope_service.get_character.assert_not_awaited()
    runtime.resolver.assert_not_awaited()
    runtime.db.get_local_authority_id.assert_not_called()


@pytest.mark.asyncio
async def test_persona_start_chat_fails_closed_when_profile_missing(monkeypatch):
    runtime = _persona_handoff_runtime(profile=None)
    store = _CharacterHandoffStore()
    screen = _handoff_chat_screen(monkeypatch, runtime.app, store)

    started = await screen._session._start_persona_console_session(
        _persona_start_handoff()
    )

    assert started is False
    assert store.session is None
    assert store.create_kwargs is None


@pytest.mark.asyncio
async def test_persona_start_chat_fails_closed_when_profile_fetch_raises(monkeypatch):
    runtime = _persona_handoff_runtime()
    runtime.scope_service.get_persona_profile.side_effect = RuntimeError("boom")
    store = _CharacterHandoffStore()
    screen = _handoff_chat_screen(monkeypatch, runtime.app, store)

    started = await screen._session._start_persona_console_session(
        _persona_start_handoff()
    )

    assert started is False
    assert store.session is None


@pytest.mark.asyncio
async def test_persona_start_chat_binds_server_persona_without_authority(monkeypatch):
    runtime = _persona_handoff_runtime(active_server_id="server-1")
    store = _CharacterHandoffStore()
    screen = _handoff_chat_screen(monkeypatch, runtime.app, store)

    started = await screen._session._start_persona_console_session(
        _persona_start_handoff(
            runtime_backend="server", active_server_profile_id="server-1"
        )
    )

    assert started is True
    session = store.session
    assert session.runtime_backend == "server"
    assert session.assistant_kind == "persona"
    assert session.assistant_authority_id is None
    runtime.resolver.assert_not_awaited()


@pytest.mark.asyncio
async def test_persona_start_chat_server_fence_flip_mid_fetch_fails_closed(
    monkeypatch,
):
    runtime = _persona_handoff_runtime(active_server_id="server-1")

    async def flip_then_return(*_args, **_kwargs):
        runtime.authority_context_state["current"] = SimpleNamespace(account="B")
        return _persona_profile()

    runtime.scope_service.get_persona_profile.side_effect = flip_then_return
    store = _CharacterHandoffStore()
    screen = _handoff_chat_screen(monkeypatch, runtime.app, store)

    started = await screen._session._start_persona_console_session(
        _persona_start_handoff(
            runtime_backend="server", active_server_profile_id="server-1"
        )
    )

    assert started is False
    assert store.session is None
    assert store.create_kwargs is None


@pytest.mark.asyncio
async def test_persona_payload_rejected_by_character_starter_accepted_by_persona_starter(
    monkeypatch,
):
    runtime = _persona_handoff_runtime()
    store = _CharacterHandoffStore()
    screen = _handoff_chat_screen(monkeypatch, runtime.app, store)
    payload = _persona_start_handoff()

    assert await screen._session._start_character_console_session(payload) is False
    assert await screen._session._start_persona_console_session(payload) is True


@pytest.mark.asyncio
async def test_console_resume_restores_server_character_identity_without_local_lookup():
    """Server opaque identity comes only from the selected persisted row."""
    scoped_authority = "server-user-v1:" + ("c" * 64)
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.chat_conversation_scope_service = StaticConversationTreeService(
        {
            "server-scoped": {
                "conversation": {
                    "id": "server-scoped",
                    "title": "Scoped server character",
                    "runtime_backend": "server",
                    "assistant_kind": "character",
                    "assistant_id": "opaque-character",
                    "assistant_authority_id": scoped_authority,
                    "character_id": None,
                },
                "root_threads": [],
            },
            "server-unscoped": {
                "conversation": {
                    "id": "server-unscoped",
                    "title": "Unscoped server character",
                    "runtime_backend": "server",
                    "assistant_kind": "character",
                    "assistant_id": "other-opaque-character",
                    "assistant_authority_id": None,
                    "character_id": None,
                },
                "root_threads": [],
            },
            "malformed-local-scalars": {
                "conversation": {
                    "id": "malformed-local-scalars",
                    "title": "Malformed local character",
                    "runtime_backend": "local",
                    "assistant_kind": "character",
                    "assistant_id": 7,
                    "assistant_authority_id": 123,
                    "character_id": 7,
                },
                "root_threads": [],
            },
            "noncanonical-local-id": {
                "conversation": {
                    "id": "noncanonical-local-id",
                    "title": "Noncanonical local character",
                    "runtime_backend": "local",
                    "assistant_kind": "character",
                    "assistant_id": "007",
                    "assistant_authority_id": "local-authority",
                    "character_id": 7,
                },
                "root_threads": [],
            },
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        active = store.switch_session(store.active_session_id)
        active.runtime_backend = "server"
        active.assistant_kind = "character"
        active.assistant_id = "active-server-character"
        active.assistant_authority_id = "server-user-v1:" + ("d" * 64)
        active.settings = ConsoleSessionSettings(
            provider="llama_cpp",
            character_label="Wrong active character",
        )
        assert (
            await console._workspace._resume_console_workspace_conversation(
                "server-scoped"
            )
            is True
        )
        scoped = store.switch_session(store.active_session_id)
        assert scoped.runtime_backend == "server"
        assert scoped.assistant_kind == "character"
        assert scoped.assistant_id == "opaque-character"
        assert scoped.assistant_authority_id == scoped_authority
        assert scoped.character_id is None
        assert scoped.character_ref() is not None
        assert scoped.settings is not None
        assert scoped.settings.character_label == ""

        assert (
            await console._workspace._resume_console_workspace_conversation(
                "server-unscoped"
            )
            is True
        )
        unscoped = store.switch_session(store.active_session_id)
        assert unscoped.runtime_backend == "server"
        assert unscoped.assistant_kind == "character"
        assert unscoped.assistant_id == "other-opaque-character"
        assert unscoped.assistant_authority_id is None
        assert unscoped.character_id is None
        assert unscoped.character_ref() is None
        assert unscoped.settings is not None
        assert unscoped.settings.character_label == ""

        assert (
            await console._workspace._resume_console_workspace_conversation(
                "malformed-local-scalars"
            )
            is True
        )
        malformed = store.switch_session(store.active_session_id)
        assert malformed.runtime_backend == "local"
        assert malformed.assistant_kind == "character"
        assert malformed.assistant_id is None
        assert malformed.assistant_authority_id is None
        assert malformed.character_id is None
        assert malformed.character_ref() is None

        assert (
            await console._workspace._resume_console_workspace_conversation(
                "noncanonical-local-id"
            )
            is True
        )
        noncanonical = store.switch_session(store.active_session_id)
        assert noncanonical.runtime_backend == "local"
        assert noncanonical.assistant_kind == "character"
        assert noncanonical.assistant_id == "007"
        assert noncanonical.assistant_authority_id == "local-authority"
        assert noncanonical.character_id is None
        assert noncanonical.character_ref() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("include_runtime_backend", "runtime_backend"),
    (
        pytest.param(False, None, id="missing"),
        pytest.param(True, None, id="none"),
        pytest.param(True, 123, id="non-string"),
    ),
)
async def test_console_resume_rejects_character_identity_without_valid_source(
    include_runtime_backend,
    runtime_backend,
):
    """A persisted row cannot infer local provenance from its other fields."""
    conversation = {
        "id": "invalid-source",
        "title": "Invalid source",
        "assistant_kind": "character",
        "assistant_id": "7",
        "assistant_authority_id": "local-authority",
        "character_id": 7,
    }
    if include_runtime_backend:
        conversation["runtime_backend"] = runtime_backend
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.chat_conversation_scope_service = StaticConversationTreeService(
        {
            "invalid-source": {
                "conversation": conversation,
                "root_threads": [],
            }
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        assert (
            await console._workspace._resume_console_workspace_conversation(
                "invalid-source"
            )
            is True
        )

        store = console._ensure_console_chat_store()
        session = store.switch_session(store.active_session_id)
        assert session.runtime_backend == ""
        assert session.assistant_kind == "character"
        assert session.assistant_id == "7"
        assert session.assistant_authority_id == "local-authority"
        assert session.character_id is None
        assert session.character_ref() is None


@pytest.mark.asyncio
async def test_console_resume_rehydrates_local_character_name_from_saved_snapshot():
    """Saved roleplay metadata, not a current card, owns resumed identity."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.chat_conversation_scope_service = StaticConversationTreeService(
        {
            "local-character": {
                "conversation": {
                    "id": "local-character",
                    "title": "Local character",
                    "runtime_backend": "local",
                    "assistant_kind": "character",
                    "assistant_id": "7",
                    "assistant_authority_id": "local-authority",
                    "character_id": 7,
                    "metadata": {
                        "console_roleplay_context": {
                            "version": 2,
                            "character_name_snapshot": "Alraune",
                        }
                    },
                },
                "root_threads": [],
            }
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        assert (
            await console._workspace._resume_console_workspace_conversation(
                "local-character"
            )
            is True
        )

        store = console._ensure_console_chat_store()
        session = store.switch_session(store.active_session_id)
        assert session.runtime_backend == "local"
        assert session.assistant_kind == "character"
        assert session.assistant_id == "7"
        assert session.assistant_authority_id == "local-authority"
        assert session.character_id == 7
        assert session.character_name == "Alraune"
        assert session.settings.character_label == "Alraune"


def test_native_console_state_serializes_plain_string_message_role():
    """Verify saved Console messages tolerate legacy/plain-string roles."""
    message = SimpleNamespace(
        id="message-a",
        role="assistant",
        content="answer",
        turn_id=None,
        status="complete",
        persisted_message_id=None,
        feedback=None,
        variants=None,
    )

    serialized = ChatScreen._serialize_console_message(message)

    assert serialized["role"] == "assistant"


def test_native_console_state_round_trip_preserves_session_updated_at():
    """Verify a restored session keeps its original ``updated_at`` timestamp.

    Without this, every restored session's ``updated_at`` resets to "now" on
    screen recreation, so restored sessions all show age "now" and recent-
    first ordering across restored sessions breaks.
    """
    store = ConsoleChatStore()
    session = ConsoleChatSession(
        id="session-a",
        title="Chat 1",
        updated_at="2020-01-01T00:00:00+00:00",
    )
    store.restore_state(
        sessions=[session],
        messages_by_session={session.id: []},
        active_session_id=session.id,
    )
    screen = _bare_console_screen(store)

    payload = _console_snapshot_with_sessions(screen)
    assert payload is not None
    assert payload["sessions"][0]["updated_at"] == "2020-01-01T00:00:00+00:00"

    restored_store = ConsoleChatStore()
    restored_screen = _bare_console_screen(restored_store)
    _restore_console_snapshot_with_sessions(restored_screen, payload)

    restored_session = restored_store.sessions()[0]
    assert restored_session.updated_at == "2020-01-01T00:00:00+00:00"


def test_native_console_state_round_trip_preserves_session_system_prompt():
    """Verify a restored session keeps its per-session system prompt.

    ``ConsoleSessionSettings.system_prompt`` must flow through the generic
    ``__dataclass_fields__``-based whitelist in ``_restore_console_settings``
    the same way ``source`` and every other settings field does, with no
    per-field allowlist entry needed.
    """
    store = ConsoleChatStore()
    session = ConsoleChatSession(
        id="session-a",
        title="Chat 1",
        settings=ConsoleSessionSettings(
            provider="openai",
            model="gpt-4o",
            system_prompt="Be terse and cite sources.",
        ),
    )
    store.restore_state(
        sessions=[session],
        messages_by_session={session.id: []},
        active_session_id=session.id,
    )
    screen = _bare_console_screen(store)

    payload = _console_snapshot_with_sessions(screen)
    assert payload is not None
    assert (
        payload["sessions"][0]["settings"]["system_prompt"]
        == "Be terse and cite sources."
    )

    restored_store = ConsoleChatStore()
    restored_screen = _bare_console_screen(restored_store)
    _restore_console_snapshot_with_sessions(restored_screen, payload)

    restored_session = restored_store.sessions()[0]
    assert restored_session.settings is not None
    assert restored_session.settings.system_prompt == "Be terse and cite sources."


def test_native_console_restore_ignores_legacy_identity_without_mutation_or_config_io(
    monkeypatch,
) -> None:
    """Exercise legacy identity filtering through the native state owner."""
    store = ConsoleChatStore()
    session = ConsoleChatSession(
        id="session-a",
        title="Legacy identity",
        settings=ConsoleSessionSettings(provider="llama_cpp", model="model-a"),
    )
    store.restore_state(
        sessions=[session],
        messages_by_session={session.id: []},
        active_session_id=session.id,
    )
    payload = _console_snapshot_with_sessions(_bare_console_screen(store))
    assert payload is not None
    settings_payload = payload["sessions"][0]["settings"]
    assert settings_payload is not None
    settings_payload["persona_label"] = "Legacy A"
    settings_payload["user_profile_label"] = "Legacy B"
    payload_before = deepcopy(payload)
    encoded_before = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()

    config_callbacks = {
        name: Mock(name=name)
        # The config writers chat_screen imports (033fb092f5 dropped its
        # import of save_settings_to_cli_config).
        for name in (
            "save_setting_to_cli_config",
            "delete_settings_from_cli_config",
        )
    }
    for name, callback in config_callbacks.items():
        monkeypatch.setattr(chat_screen_module, name, callback)

    restored_store = ConsoleChatStore()
    restored_screen = _bare_console_screen(restored_store)
    _restore_console_snapshot_with_sessions(restored_screen, payload)
    restored_session = restored_store.sessions()[0]
    serialized = _console_snapshot_with_sessions(restored_screen)

    assert payload == payload_before
    assert (
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        == encoded_before
    )
    assert restored_session.settings is not None
    assert not hasattr(restored_session.settings, "user_profile_label")
    assert serialized is not None
    serialized_settings = serialized["sessions"][0]["settings"]
    assert serialized_settings is not None
    assert {
        "persona_label",
        "user_profile_label",
        "assistant_kind",
        "assistant_name",
        "assistant_id",
    }.isdisjoint(serialized_settings)
    for callback in config_callbacks.values():
        callback.assert_not_called()


def test_native_console_state_round_trip_preserves_source_aware_character_identity():
    """Screen state keeps exact assistant provenance and local presentation."""
    store = ConsoleChatStore()
    session = ConsoleChatSession(
        id="session-a",
        title="Chat with Elara",
        runtime_backend="local",
        assistant_kind="character",
        assistant_id="7",
        assistant_authority_id="local-authority",
        character_id=7,
        character_name="Elara",
    )
    store.restore_state(
        sessions=[session],
        messages_by_session={session.id: []},
        active_session_id=session.id,
    )
    screen = _bare_console_screen(store)

    payload = _console_snapshot_with_sessions(screen)
    assert payload is not None
    assert {
        key: payload["sessions"][0][key]
        for key in (
            "runtime_backend",
            "assistant_kind",
            "assistant_id",
            "assistant_authority_id",
            "character_id",
            "character_name",
        )
    } == {
        "runtime_backend": "local",
        "assistant_kind": "character",
        "assistant_id": "7",
        "assistant_authority_id": "local-authority",
        "character_id": 7,
        "character_name": "Elara",
    }

    restored_store = ConsoleChatStore()
    restored_screen = _bare_console_screen(restored_store)
    _restore_console_snapshot_with_sessions(restored_screen, payload)

    restored_session = restored_store.sessions()[0]
    assert restored_session.runtime_backend == "local"
    assert restored_session.assistant_kind == "character"
    assert restored_session.assistant_id == "7"
    assert restored_session.assistant_authority_id == "local-authority"
    assert restored_session.character_id == 7
    assert restored_session.character_name == "Elara"
    assert restored_session.character_ref() is not None


def test_native_console_state_round_trip_preserves_persona_identity():
    """Screen state keeps persona provenance and its trusted template."""
    store = ConsoleChatStore()
    session = ConsoleChatSession(
        id="session-p",
        title="Chat with Archivist",
        runtime_backend="local",
        assistant_kind="persona",
        assistant_id="local-persona-abc",
        assistant_name="Archivist",
        persona_system_template="Guide {{user}} as {{persona}}.",
    )
    store.restore_state(
        sessions=[session],
        messages_by_session={session.id: []},
        active_session_id=session.id,
    )
    screen = _bare_console_screen(store)

    payload = _console_snapshot_with_sessions(screen)
    assert payload is not None
    assert {
        key: payload["sessions"][0][key]
        for key in (
            "runtime_backend",
            "assistant_kind",
            "assistant_id",
            "assistant_name",
            "persona_system_template",
        )
    } == {
        "runtime_backend": "local",
        "assistant_kind": "persona",
        "assistant_id": "local-persona-abc",
        "assistant_name": "Archivist",
        "persona_system_template": "Guide {{user}} as {{persona}}.",
    }

    restored_store = ConsoleChatStore()
    restored_screen = _bare_console_screen(restored_store)
    _restore_console_snapshot_with_sessions(restored_screen, payload)

    restored_session = restored_store.sessions()[0]
    assert restored_session.runtime_backend == "local"
    assert restored_session.assistant_kind == "persona"
    assert restored_session.assistant_id == "local-persona-abc"
    assert restored_session.assistant_name == "Archivist"
    assert restored_session.persona_system_template == "Guide {{user}} as {{persona}}."
    assert restored_session.character_name is None
    assert restored_session.character_ref() is None


def test_native_console_state_restore_drops_stray_character_name_on_persona():
    """A contradictory payload keeps only the kind-appropriate name."""
    store = ConsoleChatStore()
    session = ConsoleChatSession(
        id="session-p",
        title="Chat with Archivist",
        runtime_backend="local",
        assistant_kind="persona",
        assistant_id="local-persona-abc",
        assistant_name="Archivist",
    )
    store.restore_state(
        sessions=[session],
        messages_by_session={session.id: []},
        active_session_id=session.id,
    )
    screen = _bare_console_screen(store)

    payload = _console_snapshot_with_sessions(screen)
    assert payload is not None
    payload["sessions"][0]["character_name"] = "Stale Character"

    restored_store = ConsoleChatStore()
    restored_screen = _bare_console_screen(restored_store)
    _restore_console_snapshot_with_sessions(restored_screen, payload)

    restored_session = restored_store.sessions()[0]
    assert restored_session.assistant_name == "Archivist"
    assert restored_session.character_name is None


def test_live_server_session_never_exposes_local_character_projection():
    """A stray server-side numeric ID cannot drive local rail/card state."""
    session = ConsoleChatSession(
        id="session-a",
        title="Server character",
        runtime_backend="server",
        assistant_kind="character",
        assistant_id="opaque-character",
        assistant_authority_id="server-user-v1:" + ("f" * 64),
        character_id=7,
        character_name="Unrelated local card",
    )
    store = ConsoleChatStore()
    store.restore_state(
        sessions=[session],
        messages_by_session={session.id: []},
        active_session_id=session.id,
    )
    screen = _bare_console_screen(store)

    assert screen._character._current_console_rail_character_id() is None

    payload = _console_snapshot_with_sessions(screen)
    assert payload is not None
    assert payload["sessions"][0]["character_id"] is None
    assert session.character_id == 7


def test_native_console_state_restore_adapts_legacy_local_character_without_authority():
    """Legacy numeric character state keeps direct-chat kind but stays unproven."""
    payload = {
        "version": "1.0",
        "active_session_id": "session-a",
        "sessions": [
            {
                "id": "session-a",
                "title": "Chat with Elara",
                "workspace_id": CONSOLE_GLOBAL_WORKSPACE_ID,
                "persisted_conversation_id": None,
                "draft": "",
                "settings": None,
                "character_id": 7,
                "character_name": "Elara",
            }
        ],
        "messages_by_session": {"session-a": []},
    }
    restored_store = ConsoleChatStore()
    restored_screen = _bare_console_screen(restored_store)

    _restore_console_snapshot_with_sessions(restored_screen, payload)

    restored_session = restored_store.sessions()[0]
    assert restored_session.runtime_backend == "local"
    assert restored_session.assistant_kind == "character"
    assert restored_session.assistant_id == "7"
    assert restored_session.assistant_authority_id is None
    assert restored_session.character_id == 7
    assert restored_session.character_ref() is None


@pytest.mark.parametrize(
    ("include_runtime_backend", "runtime_backend"),
    (
        pytest.param(False, None, id="missing"),
        pytest.param(True, None, id="none"),
        pytest.param(True, 123, id="non-string"),
    ),
)
def test_source_aware_native_console_state_rejects_character_without_valid_source(
    include_runtime_backend,
    runtime_backend,
):
    """Partial source-aware state cannot infer local character provenance."""
    raw_session = {
        "id": "session-a",
        "title": "Invalid source",
        "workspace_id": CONSOLE_GLOBAL_WORKSPACE_ID,
        "persisted_conversation_id": None,
        "draft": "",
        "settings": None,
        "assistant_kind": "character",
        "assistant_id": "7",
        "assistant_authority_id": "local-authority",
        "character_id": 7,
    }
    if include_runtime_backend:
        raw_session["runtime_backend"] = runtime_backend
    payload = {
        "version": "1.0",
        "active_session_id": "session-a",
        "sessions": [raw_session],
        "messages_by_session": {"session-a": []},
    }
    restored_store = ConsoleChatStore()
    restored_screen = _bare_console_screen(restored_store)

    _restore_console_snapshot_with_sessions(restored_screen, payload)

    session = restored_store.sessions()[0]
    assert session.runtime_backend == ""
    assert session.assistant_kind == "character"
    assert session.assistant_id == "7"
    assert session.assistant_authority_id == "local-authority"
    assert session.character_id is None
    assert session.character_ref() is None


def test_native_console_state_restore_does_not_coerce_identity_scalars():
    """Malformed scalar types cannot be promoted into proven provenance."""
    payload = {
        "version": "1.0",
        "active_session_id": "session-a",
        "sessions": [
            {
                "id": "session-a",
                "title": "Malformed identity",
                "workspace_id": CONSOLE_GLOBAL_WORKSPACE_ID,
                "persisted_conversation_id": None,
                "draft": "",
                "settings": None,
                "runtime_backend": "local",
                "assistant_kind": "character",
                "assistant_id": 7,
                "assistant_authority_id": 123,
                "character_id": 7,
            },
            {
                "id": "session-b",
                "title": "Malformed source",
                "workspace_id": CONSOLE_GLOBAL_WORKSPACE_ID,
                "persisted_conversation_id": None,
                "draft": "",
                "settings": None,
                "runtime_backend": 123,
                "assistant_kind": "character",
                "assistant_id": "8",
                "assistant_authority_id": "local-authority",
                "character_id": 8,
            },
        ],
        "messages_by_session": {"session-a": [], "session-b": []},
    }
    restored_store = ConsoleChatStore()
    restored_screen = _bare_console_screen(restored_store)

    _restore_console_snapshot_with_sessions(restored_screen, payload)

    session = restored_store.sessions()[0]
    assert session.runtime_backend == "local"
    assert session.assistant_kind == "character"
    assert session.assistant_id is None
    assert session.assistant_authority_id is None
    assert session.character_id is None
    assert session.character_ref() is None

    invalid_source = restored_store.sessions()[1]
    assert invalid_source.runtime_backend == ""
    assert invalid_source.assistant_kind == "character"
    assert invalid_source.assistant_id == "8"
    assert invalid_source.assistant_authority_id == "local-authority"
    assert invalid_source.character_id is None
    assert invalid_source.character_ref() is None


def test_native_console_state_restore_drops_server_numeric_local_projection():
    """A server character keeps opaque provenance but no local lookup key."""
    authority_id = "server-user-v1:" + ("e" * 64)
    payload = {
        "version": "1.0",
        "active_session_id": "session-a",
        "sessions": [
            {
                "id": "session-a",
                "title": "Server identity",
                "workspace_id": CONSOLE_GLOBAL_WORKSPACE_ID,
                "persisted_conversation_id": None,
                "draft": "",
                "settings": None,
                "runtime_backend": "server",
                "assistant_kind": "character",
                "assistant_id": "opaque-character",
                "assistant_authority_id": authority_id,
                "character_id": 7,
                "character_name": "Server Card",
            }
        ],
        "messages_by_session": {"session-a": []},
    }
    restored_store = ConsoleChatStore()
    restored_screen = _bare_console_screen(restored_store)

    _restore_console_snapshot_with_sessions(restored_screen, payload)

    session = restored_store.sessions()[0]
    assert session.runtime_backend == "server"
    assert session.assistant_kind == "character"
    assert session.assistant_id == "opaque-character"
    assert session.assistant_authority_id == authority_id
    assert session.character_id is None
    assert session.character_name == "Server Card"
    assert session.character_ref() is not None


def test_native_console_state_restore_tolerates_legacy_payload_without_updated_at():
    """Verify legacy saved states (no ``updated_at`` key) still restore.

    Older saved screen states were written before ``updated_at`` was
    serialized, so restore must fall back to the ``ConsoleChatSession``
    factory default instead of raising or leaving the field unset.
    """
    payload = {
        "version": "1.0",
        "active_session_id": "session-a",
        "sessions": [
            {
                "id": "session-a",
                "title": "Chat 1",
                "workspace_id": CONSOLE_GLOBAL_WORKSPACE_ID,
                "persisted_conversation_id": None,
                "draft": "",
                "settings": None,
            }
        ],
        "messages_by_session": {"session-a": []},
    }
    restored_store = ConsoleChatStore()
    restored_screen = _bare_console_screen(restored_store)

    before = datetime.now(timezone.utc)
    _restore_console_snapshot_with_sessions(restored_screen, payload)
    after = datetime.now(timezone.utc)

    restored_session = restored_store.sessions()[0]
    assert restored_session.updated_at
    restored_dt = datetime.fromisoformat(restored_session.updated_at)
    assert before <= restored_dt <= after


@pytest.mark.asyncio
async def test_console_setup_modal_retains_collapsed_layout_and_restores_expand_focus():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        console._set_console_composer_collapsed(True)
        await pilot.pause()

        _configure_openai_missing_api_key(app)
        console._session._replace_active_console_session_settings(
            ConsoleSessionSettings(
                provider="openai",
                model="gpt-4o",
                source="user",
            )
        )
        # The saved config just changed, so this sync shows nothing yet: it
        # re-reads the config off the loop, and the card follows that read.
        console._sync_console_transcript_guidance()
        await _wait_until(
            pilot,
            console._console_setup_modal_blocking,
            lambda: "the setup card never covered the Console",
        )
        assert console._console_composer_collapsed is True
        assert composer.collapsed is True

        composer.query_one("#console-composer-expand", Button).press()
        await pilot.pause()
        assert composer.collapsed is True
        assert console.check_action("expand_collapsed_console_composer", ()) is False

        _configure_native_ready_console(app)
        console._session._replace_active_console_session_settings(
            ConsoleSessionSettings(
                provider="llama_cpp",
                model="local-model",
                base_url="http://127.0.0.1:9099",
                source="user",
            )
        )
        console._sync_console_transcript_guidance()
        await _wait_until(
            pilot,
            lambda: not console._console_setup_modal_blocking(),
            lambda: "the setup card never left the Console",
        )

        console._restore_console_workbench_focus()
        await pilot.pause()
        expand = composer.query_one("#console-composer-expand", Button)
        assert host.focused is expand
        assert composer.can_focus is False


@pytest.mark.asyncio
async def test_console_navigation_resume_retains_collapsed_composer():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleNavigationHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        console._set_console_composer_collapsed(True)
        await pilot.pause()

        console.post_message(NavigateToScreen("library"))
        await pilot.pause()
        assert [message.screen_name for message in host.navigation_messages] == [
            "library"
        ]

        console.on_screen_resume()
        await pilot.pause()

        assert console._console_composer_collapsed is True
        assert composer.collapsed is True


@pytest.fixture
async def resume_marker_screen(tmp_path):
    """Seed the same sibling database and execution owner the screen will use."""
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

    screen = ChatScreen(_build_test_app())
    screen.app_instance.chachanotes_db = SimpleNamespace(
        db_path=str(tmp_path / "chacha.db")
    )
    runtime = screen._console_runtime()
    path = tmp_path / "agent_runs.db"
    try:
        runs = AgentRunsDB(
            path, client_id="t", execution_owner=runtime.ensure_execution_owner(path)
        )
        try:
            yield screen, runs
        finally:
            runs.close()
    finally:
        await runtime.dispose()


def test_resume_wiring_injects_agent_markers_from_agent_runs_db(resume_marker_screen):
    """Plan-B final-review Medium-1: the ChatScreen-level wiring
    (`_inject_resume_agent_markers`) must re-derive TOOL markers from the
    real sibling `AgentRunsDB` the same way `_ensure_console_agent_bridge`
    locates it (keyed off `chachanotes_db.db_path`), not just the pure
    helper functions in isolation.

    Task 3: the run carries an `assistant_message_id` matching the
    assistant message's `persisted_message_id`, so this exercises the real
    id-anchored placement path -- not the ordinal fallback that would
    coincidentally land the block in the same place for a single-run,
    single-reply conversation."""

    screen, runs_db = resume_marker_screen
    primary_id = runs_db.create_run(
        conversation_id="conv-x",
        agent_kind="primary",
        assistant_message_id="asst-42",
    )
    runs_db.append_steps(
        primary_id,
        [
            {
                "index": 0,
                "kind": "model",
                "tool_name": "",
                "result": "",
                "summary": "I will calculate this.",
                "args": None,
                "created_at": "",
            },
            {
                "index": 1,
                "kind": "tool_result",
                "tool_name": "calculator",
                "result": "42",
                "summary": "",
                "args": None,
                "created_at": "",
            },
        ],
    )
    runs_db.set_status(primary_id, "done", result="It is 42.")

    messages = [
        ConsoleChatMessage(role=ConsoleMessageRole.USER, content="what is 6*7"),
        ConsoleChatMessage(
            role=ConsoleMessageRole.ASSISTANT,
            content="It is 42.",
            status="complete",
            persisted_message_id="asst-42",
            thinking=ThinkingEnvelope(
                (
                    DisplayableThinkingBlock(
                        block_id="thinking-0",
                        round_ordinal=0,
                        provider="llama_cpp",
                        model="reasoner",
                        protocol="chat_completions",
                        source_format="start_anchored_think",
                        status="complete",
                        text="actual reasoning",
                    ),
                )
            ),
        ),
    ]

    resumed = screen._agent._inject_resume_agent_markers(messages, "conv-x")

    tool_rows = [m for m in resumed if m.role is ConsoleMessageRole.TOOL]
    assert len(tool_rows) == 1
    assert tool_rows[0].content == "⚙ calculator → 42"
    assert resumed[-1] is tool_rows[0]  # placed right after the assistant answer

    # Idempotent: injecting again onto the already-injected list adds nothing.
    resumed_again = screen._agent._inject_resume_agent_markers(resumed, "conv-x")
    assert len(resumed_again) == len(resumed)


def test_restore_native_console_state_rehydrates_generation_metadata_end_to_end():
    """task-558: the in-memory (tab-switch) restore path must also hydrate
    ``generation_metadata``, the same way it already hydrates attachments --
    today only the DB-resume path (``restore_persisted_session``) does this,
    so a tab-switch-restored generation message loses its card (empty
    ``generation_metadata``) even though the sidecar rows are still in the
    DB. ``_serialize_console_message`` never serializes
    ``generation_metadata`` (no-bytes-in-screen-state policy extends to the
    sidecar row's provenance), so this can only come back via a batched
    ``get_generation_metadata_for_messages`` fetch during restore.
    """
    # The store binds its persistence to the app's DB when it is created,
    # which building the screen now does, so the DB is attached first.
    app = _build_test_app()
    app.chachanotes_db = Mock(
        get_generation_metadata_for_messages=Mock(
            return_value={
                "msg-123": [
                    {
                        "position": 0,
                        "prompt": "a red dragon",
                        "negative_prompt": "",
                        "backend": "swarmui",
                        "model": None,
                        "seed": 7,
                        "style": None,
                        "params_json": "{}",
                    }
                ]
            }
        ),
        get_message_by_id=Mock(return_value=None),
    )
    screen = ChatScreen(app)
    payload = {
        "version": "1.0",
        "active_session_id": "session-1",
        "sessions": [
            {
                "id": "session-1",
                "title": "Saved",
                "workspace_id": None,
                "persisted_conversation_id": None,
                "draft": "",
                "settings": None,
                "updated_at": None,
            }
        ],
        "messages_by_session": {
            "session-1": [
                {
                    "role": "assistant",
                    "content": "[image] a red dragon",
                    "id": "m-1",
                    "status": "complete",
                    "persisted_message_id": "msg-123",
                    "image_mime_type": "image/png",
                }
            ]
        },
    }

    _restore_console_snapshot_with_sessions(screen, payload)

    store = screen._ensure_console_chat_store()
    restored = store.messages_for_session("session-1")
    assert len(restored) == 1
    assert len(restored[0].generation_metadata) == 1
    assert restored[0].generation_metadata[0].seed == 7
    assert restored[0].generation_metadata[0].backend == "swarmui"
    screen.app_instance.chachanotes_db.get_generation_metadata_for_messages.assert_called_once_with(
        ["msg-123"]
    )


def test_restore_generation_metadata_survives_stale_session_key_in_payload():
    """A ``messages_by_session`` key with no matching ``sessions`` entry must
    not abort the restore. Pinned as evidence against a review claim that the
    generation-metadata rehydrate loop could hit
    ``hydrate_generation_metadata``'s unknown-session lookup: it structurally
    cannot, because ``_restore_native_console_state`` REBUILDS
    ``restored_messages_by_session`` keyed only by the ids of sessions it
    actually constructs (``messages_by_session.get(session.id)``), so a
    stale/orphaned payload key never reaches the hydrate loop at all.
    """
    # The store binds its persistence to the app's DB when it is created,
    # which building the screen now does, so the DB is attached first.
    app = _build_test_app()
    app.chachanotes_db = Mock(
        get_generation_metadata_for_messages=Mock(
            return_value={
                "msg-123": [
                    {
                        "position": 0,
                        "prompt": "a red dragon",
                        "negative_prompt": "",
                        "backend": "swarmui",
                        "model": None,
                        "seed": 7,
                        "style": None,
                        "params_json": "{}",
                    }
                ]
            }
        ),
        get_message_by_id=Mock(return_value=None),
    )
    screen = ChatScreen(app)
    payload = {
        "version": "1.0",
        "active_session_id": "session-1",
        "sessions": [
            {
                "id": "session-1",
                "title": "Saved",
                "workspace_id": None,
                "persisted_conversation_id": None,
                "draft": "",
                "settings": None,
                "updated_at": None,
            }
        ],
        "messages_by_session": {
            "session-1": [
                {
                    "role": "assistant",
                    "content": "[image] a red dragon",
                    "id": "m-1",
                    "status": "complete",
                    "persisted_message_id": "msg-123",
                    "image_mime_type": "image/png",
                }
            ],
            "session-stale": [
                {
                    "role": "assistant",
                    "content": "[image] orphaned",
                    "id": "m-2",
                    "status": "complete",
                    "persisted_message_id": "msg-999",
                    "image_mime_type": "image/png",
                }
            ],
        },
    }

    _restore_console_snapshot_with_sessions(screen, payload)

    store = screen._ensure_console_chat_store()
    restored = store.messages_for_session("session-1")
    assert len(restored) == 1
    assert len(restored[0].generation_metadata) == 1


def test_console_screen_state_round_trips_the_temporary_flag():
    """A temporary chat must not become a persisting one by navigating away.

    `_serialize_native_console_state` writes an explicit field list; a field
    missing from it is silently dropped on restore. For `ephemeral` that
    drop is not cosmetic -- the next send would write the chat to the
    database.
    """
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    screen = ChatScreen.__new__(ChatScreen)
    screen._session = ConsoleSessionController.__new__(ConsoleSessionController)

    # A REAL round trip: the serializer's own output feeds the restorer.
    # Asserting on a hand-built dict would test neither half.
    temporary = ConsoleChatSession(title="Temporary chat", ephemeral=True)
    payload = screen._session._console_session_to_state(temporary)
    assert payload["ephemeral"] is True
    assert screen._session._console_session_from_state(payload).ephemeral is True

    normal = ConsoleChatSession(title="Normal chat")
    assert (
        screen._session._console_session_from_state(
            screen._session._console_session_to_state(normal)
        ).ephemeral
        is False
    )

    # Legacy payloads predate the key entirely.
    assert (
        screen._session._console_session_from_state(
            {"id": normal.id, "title": normal.title}
        ).ephemeral
        is False
    ), "a payload with no key must default to saved"


def test_console_screen_state_round_trips_only_project_instruction_controls():
    screen = ChatScreen.__new__(ChatScreen)
    screen._session = ConsoleSessionController.__new__(ConsoleSessionController)
    state = ProjectInstructionControlState(
        project_instructions_enabled=True,
        working_folder_binding_id="binding-1",
        working_folder_locator_fingerprint="f" * 64,
        project_instruction_notice_key="n" * 64,
    )
    session = ConsoleChatSession(project_instruction_state=state)

    payload = screen._session._console_session_to_state(session)
    restored = screen._session._console_session_from_state(payload)

    assert restored.project_instruction_state == state
    encoded = json.dumps(payload)
    assert "/Users/" not in encoded
    assert "AGENTS" not in encoded
    assert "instruction body" not in encoded


@pytest.mark.parametrize(
    "raw_project_state",
    [
        None,
        {"version": 99},
        {"version": 1, "project_instructions_enabled": "yes"},
        {
            "version": 1,
            "project_instructions_enabled": True,
            "working_folder_binding_id": "binding-1",
            "working_folder_locator_fingerprint": "f" * 64,
            "project_instruction_notice_key": None,
            "raw_path": "/private/repo",
        },
    ],
)
def test_console_screen_state_invalid_project_instruction_state_fails_disabled(
    raw_project_state,
):
    controller = ConsoleSessionController.__new__(ConsoleSessionController)
    payload = {"id": "session", "project_instructions": raw_project_state}
    restored = controller._console_session_from_state(payload)
    assert restored.project_instruction_state == (
        ProjectInstructionControlState.legacy_disabled()
    )


def test_temporary_tab_marker_is_presentation_only():
    """The marker must never enter session.title.

    Promotion saves `session.title` verbatim, so a marker written into the
    title would produce a saved conversation literally named after it -- and
    renaming would then fight the marker on every render.
    """
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession
    from tldw_chatbook.Chat.console_glyphs import GLYPH_TEMPORARY
    from tldw_chatbook.Widgets.Console.console_session_surface import (
        CONSOLE_SESSION_TAB_DISPLAY_CHARS,
        ConsoleSessionSurface,
        _session_tab_tooltip,
    )

    session = ConsoleChatSession(title="Vector store notes", ephemeral=True)
    label = ConsoleSessionSurface._tab_label(session.title, ephemeral=True)

    assert label.startswith(GLYPH_TEMPORARY)
    assert "Vector store" in label
    assert len(label) <= CONSOLE_SESSION_TAB_DISPLAY_CHARS + 2  # glyph + space
    assert GLYPH_TEMPORARY not in session.title

    plain = ConsoleSessionSurface._tab_label(session.title, ephemeral=False)
    assert GLYPH_TEMPORARY not in plain

    tooltip = _session_tab_tooltip(session, active=False)
    # CN-02 (TASK-2154.13): the tab tooltip's ◌ decode is byte-for-byte the
    # status chip's TEMPORARY_LABEL -- one short name for the concept, no
    # third wording. TASK-33621.17 renamed it "Temporary · traces off";
    # TASK-37840 made it "Temporary · not saved · traces off".
    from tldw_chatbook.Chat.console_ephemeral import TEMPORARY_LABEL

    assert tooltip.endswith(f"{TEMPORARY_LABEL}.")
    assert "temporary" in tooltip.lower()
    assert "not saved" in tooltip.lower()
    assert TEMPORARY_LABEL not in _session_tab_tooltip(
        ConsoleChatSession(title="Normal"), active=False
    )

    assert "not saved" not in _session_tab_tooltip(
        ConsoleChatSession(title="Normal"), active=False
    ).lower()


@pytest.mark.asyncio
async def test_console_resume_rehydrates_persona_name_from_profile():
    """A resumed persona session re-resolves its display name, both backends."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.chat_conversation_scope_service = StaticConversationTreeService(
        {
            "local-persona": {
                "conversation": {
                    "id": "local-persona",
                    "title": "Chat with Archivist",
                    "runtime_backend": "local",
                    "assistant_kind": "persona",
                    "assistant_id": "local-persona-abc",
                    # No assistant_authority_id: personas are authority-free.
                    # No character_id: personas carry no local projection.
                },
                "root_threads": [],
            }
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        name_lookup = AsyncMock(return_value="Archivist")
        console._resolve_resumed_persona_name = name_lookup

        assert (
            await console._workspace._resume_console_workspace_conversation(
                "local-persona"
            )
            is True
        )

        store = console._ensure_console_chat_store()
        session = store.switch_session(store.active_session_id)
        assert session.runtime_backend == "local"
        assert session.assistant_kind == "persona"
        assert session.assistant_id == "local-persona-abc"
        assert session.assistant_authority_id is None
        assert session.assistant_name == "Archivist"
        assert session.character_name is None
        assert session.character_ref() is None
        name_lookup.assert_awaited_once_with("local-persona-abc", "local")


@pytest.mark.asyncio
async def test_console_resume_persona_name_lookup_failure_stays_unlabeled():
    """A failed profile lookup resumes the session without a persona name."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.chat_conversation_scope_service = StaticConversationTreeService(
        {
            "local-persona": {
                "conversation": {
                    "id": "local-persona",
                    "title": "Chat with Archivist",
                    "runtime_backend": "local",
                    "assistant_kind": "persona",
                    "assistant_id": "local-persona-abc",
                },
                "root_threads": [],
            }
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        console._resolve_resumed_persona_name = AsyncMock(return_value="")

        assert (
            await console._workspace._resume_console_workspace_conversation(
                "local-persona"
            )
            is True
        )

        store = console._ensure_console_chat_store()
        session = store.switch_session(store.active_session_id)
        assert session.assistant_kind == "persona"
        assert session.assistant_name is None


@pytest.mark.asyncio
async def test_console_resume_restores_persona_system_template_from_metadata():
    """The trusted persona template rides the roleplay metadata envelope."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.chat_conversation_scope_service = StaticConversationTreeService(
        {
            "local-persona": {
                "conversation": {
                    "id": "local-persona",
                    "title": "Chat with Archivist",
                    "runtime_backend": "local",
                    "assistant_kind": "persona",
                    "assistant_id": "local-persona-abc",
                    "metadata": {
                        "console_roleplay_context": {
                            "version": 1,
                            "persona_system_template": "Guide {{user}}.",
                        },
                    },
                },
                "root_threads": [],
            }
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        console._resolve_resumed_persona_name = AsyncMock(return_value="Archivist")

        assert (
            await console._workspace._resume_console_workspace_conversation(
                "local-persona"
            )
            is True
        )

        store = console._ensure_console_chat_store()
        session = store.switch_session(store.active_session_id)
        assert session.persona_system_template == "Guide {{user}}."
