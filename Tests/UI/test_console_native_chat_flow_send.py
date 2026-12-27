"""Native Console chat flow: send, Stop, provider selection, setup and prompts.

Split by area from ``test_console_native_chat_flow.py``, which keeps the
shared harness helpers this file imports; the tests moved unchanged.
"""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from textual.widgets import Button, Checkbox, Static, TextArea
from Tests.private_profile import private_profile_test
from Tests.UI.test_destination_shells import _build_test_app
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole, ConsoleRunStatus
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_provider_gateway import (
    AuxiliaryCompletionRequest,
    AuxiliaryCompletionResult,
    ConsoleProviderGateway,
    ConsoleProviderResolution,
)
from tldw_chatbook.Chat.provider_endpoint_contract import canonical_connection_identity
from tldw_chatbook.Chat.provider_test_evidence import (
    ConsoleGenerationTestRequest,
    ProviderDraftIdentity,
)
from tldw_chatbook.Chat.console_session_settings import (
    ConsoleSessionSettings,
    ConsoleSettingsReadiness,
)
from tldw_chatbook.UI.Screens.chat_screen import (
    CONSOLE_ACTIVE_RUN_STATUSES,
    CONSOLE_PROVIDER_CONFIGURE_API_KEY_LABEL,
    ChatScreen,
)
import tldw_chatbook.UI.Screens.chat_screen as chat_screen_module
from tldw_chatbook.Widgets.Console import (
    ConsoleComposerBar,
    ConsolePromptsModal,
    ConsoleSetupModal,
    ConsoleTranscript,
)
from tldw_chatbook.Widgets.Prompts.prompt_block_editor import PromptBlockEditor
from tldw_chatbook import config as config_module
from Tests.UI.test_console_native_chat_flow import (
    _select_when_ingested,
    BlockedGateway,
    CapturingGateway,
    ConsoleNavigationHarness,
    DUMMY_OPENAI_API_KEY,
    DelayedWaitingGateway,
    FailThenRecoverGateway,
    SelectionCapturingGateway,
    WaitingGateway,
    _ASYNC_SETTLE_TIMEOUT,
    _CollidingRecipeSourceService,
    _HoldingPromptImprovementGateway,
    _HoldingStreamGateway,
    _MutableResolutionPromptGateway,
    _NativePromptScopeService,
    _PromptImprovementGateway,
    _UI_STEP_TIMEOUT,
    _apply_mounted_console_provider_config,
    _assert_recovery_stages_a_return_to,
    _assert_selector_hidden_or_absent,
    _build_console_send_test_app,
    _capture_notify_severities,
    _configure_native_ready_console,
    _configure_openai_missing_api_key,
    _native_prompt_record,
    _open_console_inspector_rail,
    _persist_console_provider_config,
    _press_stop_when_active,
    _press_when_mounted,
    _prompts_status,
    _select_llamacpp_console,
    _sync_console_control_bar_now,
    _visible_text,
    _wait_for_reply,
    _wait_for_screen_change,
    _wait_for_selector,
    _wait_for_text,
    _wait_until,
    wait_for_background_signal,
    wait_for_signal,
)

# The real-app tests read and save config through admission, which refuses the
# per-test redirect (RecoveryRequired: raw_source_selection_changed).
pytestmark = pytest.mark.bootstrap_profile


def test_checking_citations_is_an_active_console_run_status():
    assert ConsoleRunStatus.CHECKING_CITATIONS in CONSOLE_ACTIVE_RUN_STATUSES


@pytest.mark.bootstrap_profile
def test_native_ready_console_config_survives_cache_invalidating_reload() -> None:
    app = _build_test_app()
    _configure_native_ready_console(app, model="prepared-model")

    assert config_module.save_setting_to_cli_config(
        "console.rail_state", "active_rail", "sessions"
    )
    reloaded = config_module.load_settings(force_reload=True)

    assert reloaded["chat_defaults"]["provider"] == "llama_cpp"
    assert reloaded["chat_defaults"]["model"] == "prepared-model"
    assert reloaded["api_settings"]["llama_cpp"]["api_url"] == "http://127.0.0.1:9099"
    assert reloaded["api_settings"]["llama_cpp"]["model"] == "prepared-model"


def test_native_paste_entry_point_advances_edit_serial_for_stale_apply_guard():
    composer = ConsoleComposerBar()
    before = composer.edit_serial

    composer.insert_pasted_text("ordinary paste")

    assert composer.edit_serial == before + 1
    assert composer.capture_draft_snapshot().segments[0].origin == "paste"


@pytest.mark.asyncio
async def test_prompt_auto_improvement_applies_once_and_menu_undo_restores_exact_draft():
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _PromptImprovementGateway()
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("Draft ")
        composer.insert_file_segment("PRIVATE INLINE BYTES", "secret.txt · 20 B")
        composer.insert_text(" answer")
        before = composer.capture_draft_snapshot()
        store = console._ensure_console_chat_store()
        attachment = PendingAttachment(
            file_path="/tmp/photo.png",
            display_name="photo.png",
            file_type="image",
            insert_mode="attachment",
            data=b"\x89PNG-staged",
            mime_type="image/png",
            original_size=11,
            processed_size=11,
        )
        attachment_state = vars(attachment).copy()
        store.set_pending_attachment(store.active_session_id, attachment)
        composer.set_pending_attachment_label(attachment.label)
        transcript_before = tuple(store.messages_for_session(store.active_session_id))

        console._open_console_prompts_modal()
        await pilot.pause()
        modal = host.screen_stack[-1]
        assert isinstance(modal, ConsolePromptsModal)
        await _press_when_mounted(modal, pilot, "#console-prompts-improve")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#console-prompts-auto-improve")
        await _wait_for_screen_change(host, pilot, to=console)

        assert composer.draft_text() == "Improved PRIVATE INLINE BYTES answer"
        assert composer.improvement_undo_available
        recovery = composer.query_one("#console-prompt-improvement-recovery")
        assert recovery.display is True
        assert (
            str(
                composer.query_one(
                    "#console-prompt-improvement-status", Static
                ).renderable
            )
            == "Draft improved"
        )
        assert (
            composer.query_one("#console-prompt-improvement-undo", Button).disabled
            is False
        )
        assert (
            composer.query_one("#console-prompt-improvement-review", Button).disabled
            is False
        )
        assert gateway.auxiliary_calls == 1
        assert gateway.stream_calls == 0
        assert (
            tuple(store.messages_for_session(store.active_session_id))
            == transcript_before
        )
        assert store.pending_attachment(store.active_session_id) is attachment
        assert vars(attachment) == attachment_state
        assert composer._pending_attachment_label == attachment.label

        console._handle_console_composer_menu_choice("undo-prompt-improvement")
        assert composer.capture_draft_snapshot().segments == before.segments
        assert composer.draft_text() == "Draft PRIVATE INLINE BYTES answer"
        assert not composer.improvement_undo_available
        assert recovery.display is False
        assert store.pending_attachment(store.active_session_id) is attachment
        assert vars(attachment) == attachment_state
        assert composer._pending_attachment_label == attachment.label


@pytest.mark.asyncio
async def test_prompt_improvement_review_compares_and_can_keep_or_restore() -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _PromptImprovementGateway()
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("Draft answer")
        before = composer.capture_draft_snapshot()
        store = console._ensure_console_chat_store()

        console._open_console_prompts_modal()
        await pilot.pause()
        workbench = host.screen_stack[-1]
        await _press_when_mounted(workbench, pilot, "#console-prompts-improve")
        await pilot.pause()
        await _press_when_mounted(workbench, pilot, "#console-prompts-auto-improve")
        await _wait_for_screen_change(host, pilot, to=console)

        assert composer.draft_text() == "Improved answer"
        composer.query_one("#console-prompt-improvement-review", Button).press()
        await _wait_for_screen_change(host, pilot, away_from=console)
        comparison = host.screen_stack[-1]
        await _wait_for_selector(
            comparison,
            pilot,
            "#console-prompt-comparison-keep",
            timeout=_UI_STEP_TIMEOUT,
        )
        assert comparison.query_one("#console-prompt-comparison-modal")
        assert (
            comparison.query_one("#console-prompt-comparison-before", TextArea).text
            == "Draft answer"
        )
        assert (
            comparison.query_one("#console-prompt-comparison-after", TextArea).text
            == "Improved answer"
        )
        keep = comparison.query_one("#console-prompt-comparison-keep", Button)
        await _wait_until(
            pilot, lambda: host.focused is keep, lambda: f"focused={host.focused!r}"
        )

        keep.press()
        await _wait_for_screen_change(host, pilot, to=console)
        assert composer.draft_text() == "Improved answer"
        assert composer.improvement_undo_available is True

        composer.query_one("#console-prompt-improvement-review", Button).press()
        await _wait_for_screen_change(host, pilot, away_from=console)
        comparison = host.screen_stack[-1]
        await _press_when_mounted(
            comparison, pilot, "#console-prompt-comparison-restore"
        )
        await _wait_for_screen_change(host, pilot, to=console)
        assert composer.capture_draft_snapshot().segments == before.segments
        assert composer.draft_text() == "Draft answer"
        assert composer.improvement_undo_available is False
        assert store.session_draft(store.active_session_id) == "Draft answer"
        assert (
            composer.query_one("#console-prompt-improvement-recovery").display is False
        )


@pytest.mark.asyncio
async def test_prompt_library_projection_collision_keeps_manual_recipe_available() -> (
    None
):
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _MutableResolutionPromptGateway()
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("Draft [[TLDW_PROTECTED:literal-collision]] ")
        composer.insert_file_segment("PRIVATE INLINE BYTES", "secret.txt · 20 B")

        console._open_console_prompts_modal()
        await pilot.pause()
        await pilot.pause()

        modal = host.screen_stack[-1]
        assert isinstance(modal, ConsolePromptsModal)
        assert modal.state.mode == "browse"
        await _press_when_mounted(modal, pilot, "#console-prompts-improve")
        await _wait_for_selector(
            modal, pilot, "#console-prompts-auto-improve", timeout=_UI_STEP_TIMEOUT
        )

        assert modal.query_one("#console-prompts-auto-improve", Button).disabled
        assert modal.query_one("#console-prompts-review-improve", Button).disabled
        assert not modal.query_one(
            "#console-prompts-structured-recipe", Button
        ).disabled
        structured = modal.query_one("#console-prompts-structured-recipe", Button)
        assert not modal.query("#console-prompts-configure-provider")
        await _wait_until(
            pilot,
            lambda: host.focused is structured,
            lambda: f"focused={host.focused!r}",
        )
        recovery = str(
            modal.query_one("#console-prompts-improvement-status", Static).renderable
        ) or str(modal.query_one("#console-prompts-auto-improve", Button).tooltip)
        assert "protected" in recovery.lower()
        modal_text = _visible_text(modal)
        assert "PRIVATE INLINE BYTES" not in modal_text
        assert "secret.txt" not in modal_text

        await _press_when_mounted(modal, pilot, "#console-prompts-structured-recipe")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#console-prompts-recipe-blank")
        await _wait_for_selector(
            modal, pilot, "PromptBlockEditor", timeout=_UI_STEP_TIMEOUT
        )
        assert modal.query_one(PromptBlockEditor)
        assert gateway.auxiliary_calls == 0


@pytest.mark.asyncio
async def test_direct_recipe_defers_resolution_and_preserves_system_opt_out() -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _MutableResolutionPromptGateway()
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        console.query_one("#console-native-composer").load_draft("Draft answer")
        store = console._ensure_console_chat_store()
        store.set_session_system_prompt(store.active_session_id, "Be accurate.")

        console._open_console_prompts_modal(initial_mode="improve")
        await pilot.pause()
        await pilot.pause()
        modal = host.screen_stack[-1]

        await _wait_for_selector(
            modal, pilot, "#console-prompts-include-system", timeout=_UI_STEP_TIMEOUT
        )
        assert gateway.resolve_calls == []
        include_system = modal.query_one("#console-prompts-include-system", Checkbox)
        include_system.value = False
        await _wait_until(
            pilot,
            lambda: modal._include_system_context is False,
            lambda: "the modal never saw the System opt-out",
        )
        await _press_when_mounted(modal, pilot, "#console-prompts-structured-recipe")
        await _wait_for_selector(
            modal, pilot, "#console-prompts-recipe-blank", timeout=_UI_STEP_TIMEOUT
        )
        assert modal.state.mode == "recipe"
        assert gateway.resolve_calls == []

        await _press_when_mounted(modal, pilot, "#console-prompts-recipe-blank")
        await _wait_for_selector(
            modal, pilot, "PromptBlockEditor", timeout=_UI_STEP_TIMEOUT
        )
        assert (
            modal.query_one("#console-prompts-include-system", Checkbox).value is False
        )
        assert gateway.resolve_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("drift", ["selection", "config_endpoint"])
async def test_improvement_disclosure_is_pinned_and_drift_before_click_is_blocked(
    drift: str,
) -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _MutableResolutionPromptGateway()
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("Draft answer")
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id

        console._open_console_prompts_modal()
        await pilot.pause()
        modal = host.screen_stack[-1]
        await _press_when_mounted(modal, pilot, "#console-prompts-improve")
        await _wait_for_selector(
            modal, pilot, "#console-prompts-provider-summary", timeout=_UI_STEP_TIMEOUT
        )

        summary = str(
            modal.query_one("#console-prompts-provider-summary", Static).renderable
        )
        assert "llama_cpp" in summary
        assert "local-model" in summary
        assert "http://127.0.0.1:9099" in summary
        assert len(gateway.resolve_calls) == 0

        if drift == "selection":
            settings = store.switch_session(session_id).settings
            assert settings is not None
            store.replace_session_settings(
                session_id,
                replace(settings, model="changed-model"),
            )
        else:
            gateway.endpoint = "http://127.0.0.1:9191"

        await _press_when_mounted(modal, pilot, "#console-prompts-auto-improve")
        await _wait_until(
            pilot,
            lambda: "changed" in _prompts_status(modal).lower(),
            lambda: f"status={_prompts_status(modal)!r}",
        )

        assert gateway.auxiliary_calls == 0
        assert len(gateway.resolve_calls) == 1
        assert host.screen_stack[-1] is modal


@pytest.mark.asyncio
@pytest.mark.parametrize("artifact_type", ["prompt", "recipe"])
async def test_manual_apply_compares_captured_and_fresh_effective_resolution(
    artifact_type: str,
) -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _MutableResolutionPromptGateway()
    app.console_provider_gateway_factory = lambda: gateway
    identifier = f"{artifact_type}-1"
    service = _NativePromptScopeService(
        _native_prompt_record(artifact_type=artifact_type, identifier=identifier)
    )
    app.prompt_scope_service = service
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("Draft answer")
        before = composer.capture_draft_snapshot()

        console._open_console_prompts_modal()
        await pilot.pause()
        modal = host.screen_stack[-1]
        if artifact_type == "recipe":
            await _press_when_mounted(modal, pilot, "#console-prompts-improve")
            await pilot.pause()
            await _press_when_mounted(
                modal, pilot, "#console-prompts-structured-recipe"
            )
            await pilot.pause()
            await _press_when_mounted(modal, pilot, "#console-prompts-recipe-saved")
            await pilot.pause()
        await _press_when_mounted(modal, pilot, f"#console-prompts-result-{identifier}")
        await _wait_until(
            pilot,
            lambda: bool(modal.query("#prompt-editor-apply")) and gateway.resolve_calls,
            lambda: f"resolve_calls={gateway.resolve_calls!r}",
        )
        assert len(gateway.resolve_calls) == 1

        gateway.endpoint = "http://127.0.0.1:9191"
        await _press_when_mounted(modal, pilot, "#prompt-editor-apply")
        await _wait_until(
            pilot,
            lambda: "endpoint changed" in _prompts_status(modal).lower(),
            lambda: f"status={_prompts_status(modal)!r}",
        )

        assert host.screen_stack[-1] is modal
        assert composer.capture_draft_snapshot() == before
        assert gateway.auxiliary_calls == 0
        assert len(gateway.resolve_calls) == 2
        assert service.usage_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("drift", ["session", "draft", "system", "provider"])
async def test_auto_improvement_live_drift_is_reviewable_and_never_partially_applies(
    drift: str,
):
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _HoldingPromptImprovementGateway()
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("Draft answer")
        store = console._ensure_console_chat_store()
        original_session_id = store.active_session_id
        transcript_before = tuple(store.messages_for_session(original_session_id))
        original_settings = store.switch_session(original_session_id).settings

        console._open_console_prompts_modal()
        await pilot.pause()
        modal = host.screen_stack[-1]
        await _press_when_mounted(modal, pilot, "#console-prompts-improve")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#console-prompts-auto-improve")
        await wait_for_signal(
            gateway.started,
            what="the auto-improvement gateway call starting",
        )

        if drift == "session":
            store.create_session(settings=original_settings)
        elif drift == "draft":
            composer.insert_text(" manual edit")
        elif drift == "system":
            store.set_session_system_prompt(original_session_id, "Changed system")
        else:
            assert original_settings is not None
            store.replace_session_settings(
                original_session_id,
                replace(
                    original_settings,
                    model="changed-model",
                    base_url="http://127.0.0.1:9191",
                ),
            )
        expected_draft = composer.capture_draft_snapshot()
        expected_system = store.switch_session(
            original_session_id
        ).settings.system_prompt
        if drift == "session":
            store.create_session(settings=original_settings)
        gateway.release.set()
        await _wait_for_selector(
            modal, pilot, "#console-prompts-review-user", timeout=_UI_STEP_TIMEOUT
        )

        assert host.screen_stack[-1] is modal
        candidate = modal.query_one("#console-prompts-review-user", TextArea)
        assert "Improved answer" in candidate.text
        assert composer.capture_draft_snapshot() == expected_draft
        assert (
            store.switch_session(original_session_id).settings.system_prompt
            == expected_system
        )
        assert (
            tuple(store.messages_for_session(original_session_id)) == transcript_before
        )
        assert gateway.stream_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("drift", ["id", "version", "fingerprint"])
async def test_saved_recipe_identity_drift_never_applies_or_records_usage(drift: str):
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _PromptImprovementGateway()
    app.console_provider_gateway_factory = lambda: gateway
    service = _NativePromptScopeService(
        _native_prompt_record(artifact_type="recipe", identifier="recipe-1")
    )
    app.prompt_scope_service = service
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("Draft answer")
        before = composer.capture_draft_snapshot()
        store = console._ensure_console_chat_store()
        transcript_before = tuple(store.messages_for_session(store.active_session_id))

        console._open_console_prompts_modal()
        await pilot.pause()
        modal = host.screen_stack[-1]
        await _press_when_mounted(modal, pilot, "#console-prompts-improve")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#console-prompts-structured-recipe")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#console-prompts-recipe-saved")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#console-prompts-result-recipe-1")
        await _wait_for_selector(
            modal, pilot, "#prompt-editor-apply", timeout=_UI_STEP_TIMEOUT
        )

        if drift == "id":
            service.record["id"] = "recipe-replaced"
        elif drift == "version":
            service.record["version"] = 5
        else:
            definition = service.record["prompt_definition"]
            assert isinstance(definition, dict)
            lanes = definition["lanes"]
            assert isinstance(lanes, list)
            lanes[1]["blocks"][0]["content"] = "Changed recipe content."

        await _press_when_mounted(modal, pilot, "#prompt-editor-apply")
        await _wait_until(
            pilot,
            lambda: "changed" in _prompts_status(modal).lower(),
            lambda: f"status={_prompts_status(modal)!r}",
        )

        assert host.screen_stack[-1] is modal
        assert composer.capture_draft_snapshot() == before
        assert service.usage_calls == []
        assert (
            tuple(store.messages_for_session(store.active_session_id))
            == transcript_before
        )
        assert gateway.stream_calls == 0


@pytest.mark.asyncio
async def test_saved_recipe_apply_creates_unsaved_prompt_copy_with_zero_recipe_usage():
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _PromptImprovementGateway()
    app.console_provider_gateway_factory = lambda: gateway
    service = _NativePromptScopeService(
        _native_prompt_record(artifact_type="recipe", identifier="recipe-1")
    )
    app.prompt_scope_service = service
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("Draft answer")
        store = console._ensure_console_chat_store()
        original_system = store.switch_session(
            store.active_session_id
        ).settings.system_prompt
        transcript_before = tuple(store.messages_for_session(store.active_session_id))

        console._open_console_prompts_modal()
        await pilot.pause()
        modal = host.screen_stack[-1]
        await _press_when_mounted(modal, pilot, "#console-prompts-improve")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#console-prompts-structured-recipe")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#console-prompts-recipe-saved")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#console-prompts-result-recipe-1")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#prompt-editor-apply")
        await _wait_for_screen_change(host, pilot, to=console)

        assert composer.draft_text() == "Answer the question."
        assert (
            store.switch_session(store.active_session_id).settings.system_prompt
            == original_system
        )
        assert service.usage_calls == []
        assert (
            tuple(store.messages_for_session(store.active_session_id))
            == transcript_before
        )
        assert gateway.stream_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("usage_fails", [False, True])
async def test_saved_prompt_apply_records_usage_without_rolling_back_on_usage_failure(
    usage_fails: bool,
):
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _PromptImprovementGateway()
    app.console_provider_gateway_factory = lambda: gateway
    service = _NativePromptScopeService(
        _native_prompt_record(artifact_type="prompt", identifier="prompt-1")
    )
    if usage_fails:
        service.usage_error = RuntimeError("usage endpoint unavailable")
    app.prompt_scope_service = service
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("Draft answer")
        store = console._ensure_console_chat_store()
        transcript_before = tuple(store.messages_for_session(store.active_session_id))

        console._open_console_prompts_modal()
        await pilot.pause()
        modal = host.screen_stack[-1]
        await _press_when_mounted(modal, pilot, "#console-prompts-result-prompt-1")
        await _wait_for_selector(
            modal, pilot, "#prompt-editor-apply", timeout=_UI_STEP_TIMEOUT
        )
        apply_button = modal.query_one("#prompt-editor-apply", Button)
        assert apply_button.disabled is False
        apply_button.press()
        await _wait_for_screen_change(host, pilot, to=console)

        assert composer.draft_text() == "Answer the question."
        assert service.usage_calls == [("local", "prompt-1")]
        assert (
            tuple(store.messages_for_session(store.active_session_id))
            == transcript_before
        )
        assert gateway.stream_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("artifact_type", ["prompt", "recipe"])
async def test_normalized_saved_artifact_validation_and_usage_use_source_id(
    artifact_type: str,
) -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _PromptImprovementGateway()
    app.console_provider_gateway_factory = lambda: gateway
    source_id = f"{artifact_type}-source"
    service = _NativePromptScopeService(
        _native_prompt_record(
            artifact_type=artifact_type,
            identifier=f"local:prompt:{source_id}",
            source_id=source_id,
        )
    )
    app.prompt_scope_service = service
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("Draft answer")

        console._open_console_prompts_modal()
        await pilot.pause()
        modal = host.screen_stack[-1]
        if artifact_type == "recipe":
            await _press_when_mounted(modal, pilot, "#console-prompts-improve")
            await pilot.pause()
            await _press_when_mounted(
                modal, pilot, "#console-prompts-structured-recipe"
            )
            await pilot.pause()
            await _press_when_mounted(modal, pilot, "#console-prompts-recipe-saved")
            await pilot.pause()
        await _press_when_mounted(modal, pilot, ".console-prompts-result")
        await pilot.pause()
        await pilot.pause()

        await _press_when_mounted(modal, pilot, "#prompt-editor-apply")
        await _wait_for_screen_change(host, pilot, to=console)

        assert host.screen_stack[-1] is console
        assert composer.draft_text() == "Answer the question."
        assert service.detail_calls == [
            ("local", source_id),
            ("local", source_id),
        ]
        assert service.usage_calls == (
            [("local", source_id)] if artifact_type == "prompt" else []
        )
        assert gateway.stream_calls == 0


@pytest.mark.asyncio
async def test_saved_recipe_source_is_not_redirected_by_late_colliding_detail() -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _PromptImprovementGateway()
    app.console_provider_gateway_factory = lambda: gateway
    service = _CollidingRecipeSourceService()
    app.prompt_scope_service = service
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("Draft answer")

        console._open_console_prompts_modal()
        await pilot.pause()
        modal = host.screen_stack[-1]
        assert isinstance(modal, ConsolePromptsModal)
        await _press_when_mounted(modal, pilot, "#console-prompts-improve")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#console-prompts-structured-recipe")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#console-prompts-recipe-saved")
        await _wait_for_selector(
            modal, pilot, "#console-prompts-browse", timeout=_UI_STEP_TIMEOUT
        )

        late_local = asyncio.create_task(modal.open_artifact("shared-recipe"))
        await wait_for_background_signal(
            service.local_detail_started,
            late_local,
            what="the late local detail open",
        )
        await modal.switch_source("server")
        await modal.open_artifact("shared-recipe")
        service.release_late_local_detail.set()
        await late_local
        await pilot.pause()

        await _press_when_mounted(modal, pilot, "#prompt-editor-apply")
        await _wait_for_screen_change(host, pilot, to=console)

        assert host.screen_stack[-1] is console
        assert composer.draft_text() == "Answer from the server Recipe."
        assert service.detail_calls == [
            ("local", "shared-recipe"),
            ("server", "shared-recipe"),
            ("server", "shared-recipe"),
        ]
        assert gateway.stream_calls == 0


@pytest.mark.asyncio
async def test_edited_saved_prompt_applies_as_unsaved_copy_with_zero_usage():
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _PromptImprovementGateway()
    app.console_provider_gateway_factory = lambda: gateway
    service = _NativePromptScopeService(
        _native_prompt_record(artifact_type="prompt", identifier="prompt-1")
    )
    app.prompt_scope_service = service
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("Draft answer")

        console._open_console_prompts_modal()
        await pilot.pause()
        modal = host.screen_stack[-1]
        await _press_when_mounted(modal, pilot, "#console-prompts-result-prompt-1")
        await _wait_for_selector(
            modal, pilot, "PromptBlockEditor", timeout=_UI_STEP_TIMEOUT
        )
        editor = modal.query_one(PromptBlockEditor)
        await editor._change_field("goal", "content", "Edited unsaved answer.")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#prompt-editor-apply")
        await _wait_for_screen_change(host, pilot, to=console)

        assert composer.draft_text() == "Edited unsaved answer."
        assert service.usage_calls == []
        assert gateway.stream_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(140, 40), (100, 30), (80, 24)])
async def test_prompt_improvement_settled_native_layout_keeps_shell_and_footer_visible(
    size: tuple[int, int],
):
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.console_provider_gateway_factory = _PromptImprovementGateway
    host = ConsoleHarness(app)

    async with host.run_test(size=size) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        store.set_session_system_prompt(store.active_session_id, "Be accurate.")
        console._open_console_prompts_modal()
        await pilot.pause()
        modal = host.screen_stack[-1]
        await _press_when_mounted(modal, pilot, "#console-prompts-improve")
        await _wait_for_selector(
            modal, pilot, "#console-prompts-current-user", timeout=_UI_STEP_TIMEOUT
        )
        await _wait_until(
            pilot,
            lambda: modal.query_one("#console-prompts-current-user").region.height > 0,
            lambda: "the improve view was never laid out",
        )

        shell = modal.query_one("#console-prompts-modal")
        footer = modal.query_one("#console-prompts-footer")
        assert 0 <= shell.region.x
        assert 0 <= shell.region.y
        assert shell.region.x + shell.region.width <= size[0]
        assert shell.region.y + shell.region.height <= size[1]
        assert shell.region.contains_region(footer.region)
        assert footer.region.height > 0
        assert modal.query_one("#console-prompts-current-system", TextArea).read_only
        assert modal.query_one("#console-prompts-current-user", TextArea).read_only
        include_system = modal.query_one("#console-prompts-include-system", Checkbox)
        assert str(include_system.label) == (
            "Let the improver read the current System prompt"
        )
        assert include_system.value is True
        assert (
            str(
                modal.query_one(
                    "#console-prompts-analysis-context-disclosure", Static
                ).renderable
            )
            == "Used only to improve the draft. It does not change this session."
        )
        assert [
            str(modal.query_one(selector, Button).label)
            for selector in (
                "#console-prompts-auto-improve",
                "#console-prompts-review-improve",
                "#console-prompts-structured-recipe",
            )
        ] == [
            "Replace draft automatically",
            "Analyze and user review (Recommended)",
            "Build a reusable prompt",
        ]
        assert not console.query("#console-control-prompts")


@pytest.mark.asyncio
async def test_recipe_system_persistence_failure_keeps_modal_and_retry_only_saves():
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.console_provider_gateway_factory = _PromptImprovementGateway
    host = ConsoleHarness(app)

    class _FailOncePersistence:
        def __init__(self) -> None:
            self.calls = 0

        def update_conversation_system_prompt(self, **_kwargs) -> None:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("simulated persistence failure")

    persistence = _FailOncePersistence()

    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_text("Keep this draft")
        before = composer.capture_draft_snapshot()
        store = console._ensure_console_chat_store()
        session = store.switch_session(store.active_session_id)
        session.persisted_conversation_id = "conversation-1"
        store.persistence = persistence

        console._open_console_prompts_modal()
        await pilot.pause()
        modal = host.screen_stack[-1]
        await _press_when_mounted(modal, pilot, "#console-prompts-improve")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#console-prompts-structured-recipe")
        await pilot.pause()
        await _press_when_mounted(modal, pilot, "#console-prompts-recipe-outcome-first")
        await _wait_for_selector(
            modal, pilot, "PromptBlockEditor", timeout=_UI_STEP_TIMEOUT
        )
        editor = modal.query_one(PromptBlockEditor)
        await editor._change_field("role", "content", "Be precise.")
        await pilot.pause()
        editor.query_one("#prompt-editor-apply-system", Checkbox).value = True
        apply = editor.query_one("#prompt-editor-apply", Button)
        await _wait_until(
            pilot,
            lambda: not apply.disabled,
            lambda: "Apply stayed disabled after selecting the System lane",
        )
        apply.press()
        await _wait_until(
            pilot,
            lambda: "could not save" in _prompts_status(modal),
            lambda: f"status={_prompts_status(modal)!r}",
        )

        assert host.screen_stack[-1] is modal
        assert (
            _prompts_status(modal)
            == "Applied to this session, but could not save to the conversation."
        )
        assert composer.capture_draft_snapshot() == before
        applied_system = store.switch_session(
            store.active_session_id
        ).settings.system_prompt
        assert "Be precise." in str(applied_system)
        assert persistence.calls == 1

        await _press_when_mounted(modal, pilot, "#console-prompts-persistence-retry")
        await _wait_until(
            pilot,
            lambda: persistence.calls >= 2,
            lambda: f"persistence calls={persistence.calls}",
        )

        assert persistence.calls == 2
        assert (
            store.switch_session(store.active_session_id).settings.system_prompt
            == applied_system
        )
        assert composer.capture_draft_snapshot() == before


@pytest.mark.asyncio
async def test_console_native_generic_provider_send_renders_completed_message(
    monkeypatch,
):
    app = _build_console_send_test_app()
    _configure_openai_missing_api_key(app, model="gpt-4.1")
    captured_kwargs = []

    def fake_chat_api_call(**_kwargs):
        captured_kwargs.append(_kwargs)
        return "generic provider response"

    monkeypatch.setattr(
        "tldw_chatbook.Chat.Chat_Functions.chat_api_call",
        fake_chat_api_call,
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        gateway = console._ensure_console_provider_gateway()
        await _apply_mounted_console_provider_config(
            console,
            provider="openai",
            model="gpt-4.1",
            provider_settings={"api_key": DUMMY_OPENAI_API_KEY},
        )
        # TASK-2154.6: mounted setup-blocked (no key) -> Send genuinely
        # disabled; re-sync after the config fix so the block lifts, exactly
        # as the Settings save path syncs after a real key fix.
        await console._sync_native_console_chat_ui()
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")

        console.query_one("#console-send-message", Button).press()
        await _wait_for_text(console, pilot, "generic provider response")

        assert isinstance(gateway, ConsoleProviderGateway)
        assert captured_kwargs
        assert captured_kwargs[-1]["api_endpoint"] == "openai"
        assert captured_kwargs[-1]["api_key"] == DUMMY_OPENAI_API_KEY
        assert (
            console._ensure_console_chat_controller().run_state.status
            is ConsoleRunStatus.COMPLETED
        )
        store = console._ensure_console_chat_store()
        messages = store.messages_for_session(store.active_session_id)
        assistant_messages = [
            message
            for message in messages
            if message.role is ConsoleMessageRole.ASSISTANT
        ]
        assert assistant_messages[-1].status == "complete"


@pytest.mark.asyncio
async def test_console_native_send_button_click_dispatches_message(monkeypatch):
    app = _build_console_send_test_app()
    _configure_openai_missing_api_key(app, model="gpt-4.1")
    captured_kwargs = []

    def fake_chat_api_call(**_kwargs):
        captured_kwargs.append(_kwargs)
        return "click provider response"

    monkeypatch.setattr(
        "tldw_chatbook.Chat.Chat_Functions.chat_api_call",
        fake_chat_api_call,
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _apply_mounted_console_provider_config(
            console,
            provider="openai",
            model="gpt-4.1",
            provider_settings={"api_key": DUMMY_OPENAI_API_KEY},
        )
        # TASK-2154.6: the console mounted setup-blocked (no key), so Send is
        # genuinely disabled; a raw post-mount config mutation only lifts the
        # block once the UI re-syncs -- the same umbrella sync the Settings
        # save path runs after a real key fix.
        await console._sync_native_console_chat_ui()
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("click send")
        # Settle the layout: typing hid the disabled-reason strip, which
        # shifts Send right by the strip's cells -- a click issued before
        # the reflow lands in the (newly widened) draft instead.
        await pilot.pause(0.1)

        await pilot.click("#console-send-message")
        await _wait_for_text(console, pilot, "click provider response")

        assert captured_kwargs
        assert composer.draft_text() == ""


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_successful_send_does_not_leave_empty_send_tooltip(monkeypatch):
    app = _build_console_send_test_app()
    # This composer harness has no world-books schema for exchange capture.
    # Exercise the supported ordinary-send policy used by snapshot tests.
    assert config_module.save_setting_to_cli_config(
        "console", "exchange_capture", False
    )
    _persist_console_provider_config(
        app,
        provider="openai",
        model="gpt-4.1",
        provider_settings={"api_key": DUMMY_OPENAI_API_KEY},
    )

    def fake_chat_api_call(**_kwargs):
        return "sent response"

    monkeypatch.setattr(
        "tldw_chatbook.Chat.Chat_Functions.chat_api_call",
        fake_chat_api_call,
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("send once")

        await pilot.click("#console-send-message")
        await _wait_for_text(console, pilot, "sent response")

        send_button = console.query_one("#console-send-message", Button)
        assert composer.draft_text() == ""
        assert send_button.tooltip != "Type a message before sending."


@pytest.mark.asyncio
async def test_console_native_missing_key_blocks_before_clearing_generic_draft():
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {
        "openai": {"api_key_env_var": "MISSING_OPENAI_KEY"}
    }
    app.console_provider_gateway_factory = lambda: ConsoleProviderGateway(
        config_provider=lambda: app.app_config,
        environ={},
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("preserve this")

        console.query_one("#console-send-message", Button).press()
        # task-16474: this used to wait for "missing API key", a string that
        # only existed inside the COLLAPSED inspector rail's row Statics --
        # rows the rail-collapse cascade stamps display=False on, so their
        # scrape-visibility depended on whether an ambient post-mount sync
        # happened to restore them (the compact-bar mount burst used to
        # provide that extra cycle). The composer's own blocked copy is the
        # deterministic, user-facing statement of the same missing-key
        # block, so that is what the contract pins now.
        await _wait_for_text(console, pilot, "add an API key to continue")

        assert composer.draft_text() == "preserve this"


@pytest.mark.asyncio
async def test_console_native_enter_while_setup_blocked_is_inert_behind_modal():
    # Formerly asserted an Enter-triggered recovery notification; with the
    # blocking modal, Enter/typing never reach the covered composer, so no send
    # is attempted and no recovery notification fires (Phase 2 spec, section 2
    # revised). The modal's own action button owns recovery now.
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {
        "openai": {"api_key_env_var": "MISSING_OPENAI_KEY"}
    }
    app.console_provider_gateway_factory = lambda: ConsoleProviderGateway(
        config_provider=lambda: app.app_config,
        environ={},
    )
    notifications: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notifications.append((message, kwargs))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-setup-modal")
        modal = console.query_one("#console-setup-modal", ConsoleSetupModal)
        assert modal.display is True
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        assert composer.can_focus is False

        await pilot.press("h", "i")
        await pilot.press("enter")
        await pilot.pause(0.05)

        assert composer.draft_text() == ""
        assert notifications == []


@pytest.mark.asyncio
async def test_console_setup_blocked_send_is_unreachable_behind_modal():
    """The blocking setup modal makes the Enter send path unreachable.

    Formerly this asserted a durable SYSTEM recovery message; with setup blocked
    behind the modal the composer is inert, so Enter never triggers a send and
    no transcript message is appended (Phase 2 spec, section 2 revised).
    """
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {
        "openai": {"api_key_env_var": "MISSING_OPENAI_KEY"}
    }
    app.console_provider_gateway_factory = lambda: ConsoleProviderGateway(
        config_provider=lambda: app.app_config,
        environ={},
    )
    notifications: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notifications.append((message, kwargs))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-setup-modal")
        modal = console.query_one("#console-setup-modal", ConsoleSetupModal)
        assert modal.display is True
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)

        await pilot.press("b", "l", "o", "c", "k", "e", "d")
        await pilot.press("enter")
        await pilot.pause(0.1)

        store = console._ensure_console_chat_store()
        messages = store.messages_for_session(store.active_session_id)
        assert composer.draft_text() == ""
        assert messages == []

    assert notifications == []


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_native_blocked_send_preserves_composer_text_and_shows_recovery():
    app = _build_console_send_test_app()
    _configure_native_ready_console(app, model="test-model")
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = BlockedGateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("blocked draft")

        console.query_one("#console-send-message", Button).press()
        await _wait_for_text(console, pilot, "Provider blocked")

        # ADR-230 (PR3050 reconciliation): only durable acceptance retires
        # the pressed draft. A provider refusal saves no row, so the composer
        # keeps the draft, and the recovery entry offers the same text.
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        user_row = store.messages_for_session(session_id)[0]
        assert (user_row.status, user_row.persisted_message_id) == ("failed", None)
        assert composer.draft_text() == "blocked draft"
        runtime = console._console_runtime()
        recovery = runtime.recoveries_for_session(session_id)
        assert len(recovery) == 1 and recovery[0].draft == "blocked draft"
        # Restoring it leaves one copy in the composer, not two, and retires it.
        runtime.restore_turn_recovery(recovery[0].turn_id)
        console._prompt_queue._load_recovered_turn(session_id)
        assert composer.draft_text() == "blocked draft"
        assert not runtime.recoveries_for_session(session_id)


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    (
        ("http://127.0.0.1:9099/v1/chat/completions", "http://127.0.0.1:9099"),
        ("http://127.0.0.1:9099/v1/models", "http://127.0.0.1:9099"),
        ("http://127.0.0.1:9099/v1", "http://127.0.0.1:9099"),
        ("127.0.0.1:9099", "http://127.0.0.1:9099"),
        ("127.0.0.1:9099/v1", "http://127.0.0.1:9099"),
        ("http://127.0.0.1:9099/completion", "http://127.0.0.1:9099"),
        ("http://127.0.0.1:9099/", "http://127.0.0.1:9099"),
        (None, "http://127.0.0.1:9099"),
    ),
)
def test_console_llamacpp_base_url_normalizes_openai_compatible_endpoints(
    raw_url, expected
):
    screen = ChatScreen(_build_test_app())

    assert screen._normalize_llamacpp_base_url(raw_url) == expected


def test_console_provider_selection_reads_local_llamacpp_configured_model():
    app = _build_test_app()
    # Provider/model resolution reads `app_config["chat_defaults"]` (see
    # `_effective_console_provider_model`) -- `chat_api_provider_value` /
    # `chat_api_model_value` are legacy root-chat attributes with no reader
    # left in the native Console path (removed under TASK-650) and setting
    # them here was a no-op, so the unconfigured provider fell through to
    # the `"llama_cpp"` hardcoded fallback instead of this test's intended
    # `"local_llamacpp"` selection.
    app.app_config["chat_defaults"] = {
        "provider": "local_llamacpp",
        "model": "runtime-model",
    }
    app.app_config["api_settings"] = {
        "local_llamacpp": {
            "api_url": "http://127.0.0.1:9099/v1/chat/completions",
            "model": "configured-model",
        }
    }
    screen = ChatScreen(app)

    selection = screen._build_console_provider_selection()

    assert selection.provider == "local_llamacpp"
    assert selection.base_url == "http://127.0.0.1:9099"
    assert selection.explicit_model == "runtime-model"
    assert selection.configured_model == "configured-model"
    assert selection.workspace_context.active_workspace_id == DEFAULT_WORKSPACE_ID


@pytest.mark.asyncio
async def test_console_provider_selection_carries_active_session_system_prompt():
    """The selection built for the controller carries the session's system prompt.

    The settings sync seeds the rail's first-use preferences and schedules
    their debounced save (71ddbecdbb), a timer that needs a running loop. A
    worker that had already saved that seed hid this; run first, it raised.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    screen = ChatScreen(app)
    try:
        settings = screen._session._ensure_active_console_session_settings()
        screen._session._replace_active_console_session_settings(
            replace(settings, system_prompt="Answer only in French.")
        )

        selection = screen._build_console_provider_selection()

        assert selection.system_prompt == "Answer only in French."

        controller = screen._ensure_console_chat_controller()
        assert controller.system_prompt == "Answer only in French."
    finally:
        timer = screen._sidebar_state_save_timer
        if timer is not None:
            task = timer._task
            timer.stop()
            if task is not None:
                await asyncio.gather(task, return_exceptions=True)


def test_console_provider_selection_floors_missing_active_workspace_read_only():
    """No active workspace: the context floors to Default WITHOUT writing.

    TASK-21118 relocated `ensure_default_workspace`'s restore/repair side-
    effects off the per-keystroke context read (which runs this builder):
    the read now floors a missing active workspace to the same
    `DEFAULT_WORKSPACE_ID` the ensure returned -- preserving the
    capability-less Default identity every policy consumer compares
    against -- but leaves the registry untouched. The registry is restored
    at the session-start/workspace-switch seams instead (app wiring's
    ensure at boot, `set_active_workspace`'s switch-to-Default repair,
    the Console session-switch and browser seams), which the final ensure
    below stands in for.
    """
    app = _build_test_app()
    service = app.workspace_registry_service
    with service.db.transaction() as conn:
        conn.execute("UPDATE workspace_records SET active = 0")
    assert service.get_active_workspace() is None
    screen = ChatScreen(app)

    selection = screen._build_console_provider_selection()

    assert selection.workspace_context.active_workspace_id == DEFAULT_WORKSPACE_ID
    # Read-only: the passive read must NOT have healed the registry ...
    assert service.get_active_workspace() is None
    # ... that is the ensure seams' job, and it still works.
    service.ensure_default_workspace()
    assert service.get_active_workspace().workspace_id == DEFAULT_WORKSPACE_ID
    selection_after = screen._build_console_provider_selection()
    assert selection_after.workspace_context.active_workspace_id == DEFAULT_WORKSPACE_ID


def test_console_configured_llamacpp_override_wins_over_provider_api_url():
    app = _build_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "configured-model"
    # The builder reads the SESSION's provider (derived from
    # `[chat_defaults] provider`), never `chat_api_provider_value`. These
    # three used to reach the llama.cpp branch only via
    # `provider_config_key(...) or "llama_cpp"` -- the fallback an empty test
    # config left them on. The shipped template sets provider = "OpenAI"
    # (task-15270), so select llama.cpp the way a user does.
    app.app_config.setdefault("chat_defaults", {})["provider"] = "llama_cpp"
    app.app_config["console"] = {
        "llama_cpp_base_url_override": "http://127.0.0.1:9099/v1",
    }
    app.app_config["api_settings"] = {
        "llama_cpp": {
            "api_url": "http://localhost:8080/v1",
            "model": "fallback-model",
        }
    }
    screen = ChatScreen(app)

    selection = screen._build_console_provider_selection()

    assert selection.base_url == "http://127.0.0.1:9099"


def test_console_llamacpp_api_base_url_wins_over_merged_provider_api_url(monkeypatch):
    monkeypatch.delenv("TLDW_CONSOLE_LLAMA_CPP_BASE_URL", raising=False)
    app = _build_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "configured-model"
    # The builder reads the SESSION's provider (derived from
    # `[chat_defaults] provider`), never `chat_api_provider_value`. These
    # three used to reach the llama.cpp branch only via
    # `provider_config_key(...) or "llama_cpp"` -- the fallback an empty test
    # config left them on. The shipped template sets provider = "OpenAI"
    # (task-15270), so select llama.cpp the way a user does.
    app.app_config.setdefault("chat_defaults", {})["provider"] = "llama_cpp"
    app.app_config["api_settings"] = {
        "llama_cpp": {
            "api_url": "http://localhost:8080/v1",
            "api_base_url": "http://127.0.0.1:9099/v1",
            "model": "fallback-model",
        }
    }
    screen = ChatScreen(app)

    selection = screen._build_console_provider_selection()

    assert selection.base_url == "http://127.0.0.1:9099"


def test_console_llamacpp_env_url_wins_over_provider_api_url(monkeypatch):
    monkeypatch.setenv("TLDW_CONSOLE_LLAMA_CPP_BASE_URL", "http://127.0.0.1:9099/v1")
    app = _build_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "configured-model"
    # The builder reads the SESSION's provider (derived from
    # `[chat_defaults] provider`), never `chat_api_provider_value`. These
    # three used to reach the llama.cpp branch only via
    # `provider_config_key(...) or "llama_cpp"` -- the fallback an empty test
    # config left them on. The shipped template sets provider = "OpenAI"
    # (task-15270), so select llama.cpp the way a user does.
    app.app_config.setdefault("chat_defaults", {})["provider"] = "llama_cpp"
    app.app_config["api_settings"] = {
        "llama_cpp": {
            "api_url": "http://localhost:8080/v1",
            "model": "fallback-model",
        }
    }
    screen = ChatScreen(app)

    selection = screen._build_console_provider_selection()

    assert selection.base_url == "http://127.0.0.1:9099"


def test_console_session_settings_blank_base_url_keeps_llamacpp_fallback(monkeypatch):
    monkeypatch.setenv("TLDW_CONSOLE_LLAMA_CPP_BASE_URL", "http://127.0.0.1:9099/v1")
    app = _build_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "runtime-model"
    app.app_config["api_settings"] = {
        "llama_cpp": {
            "api_url": "http://localhost:8080/v1",
            "model": "fallback-model",
        }
    }
    screen = ChatScreen(app)
    store = ConsoleChatStore()
    session = store.create_session(
        settings=ConsoleSessionSettings(
            provider="llama_cpp",
            model="settings-model",
            base_url=None,
        )
    )
    store.switch_session(session.id)
    screen._console_chat_store = store

    selection = screen._build_console_provider_selection()

    assert selection.base_url == "http://127.0.0.1:9099"
    assert selection.explicit_model == "settings-model"


def test_console_session_settings_base_url_wins_over_llamacpp_fallback(monkeypatch):
    monkeypatch.setenv("TLDW_CONSOLE_LLAMA_CPP_BASE_URL", "http://127.0.0.1:9099/v1")
    app = _build_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "runtime-model"
    app.app_config["api_settings"] = {
        "llama_cpp": {
            "api_url": "http://localhost:8080/v1",
            "model": "fallback-model",
        }
    }
    screen = ChatScreen(app)
    store = ConsoleChatStore()
    session = store.create_session(
        settings=ConsoleSessionSettings(
            provider="llama_cpp",
            model="settings-model",
            base_url="http://127.0.0.1:9999/v1",
        )
    )
    store.switch_session(session.id)
    screen._console_chat_store = store

    selection = screen._build_console_provider_selection()

    assert selection.base_url == "http://127.0.0.1:9999"
    assert selection.explicit_model == "settings-model"


def test_console_generation_test_selection_uses_validated_draft_without_session_mutation():
    app = _build_test_app()
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()
    original = ConsoleSessionSettings(provider="openai", model="gpt-4.1")
    store.replace_session_settings(session.id, original)
    draft = ConsoleSessionSettings(
        provider="ollama",
        model="qwen-test",
        base_url="http://127.0.0.1:11434",
        temperature=0.25,
        streaming=True,
    )

    selection = screen._build_console_provider_selection_for_settings(session.id, draft)

    assert selection.provider == "ollama"
    assert selection.explicit_model == "qwen-test"
    assert selection.base_url == "http://127.0.0.1:11434"
    assert selection.temperature == 0.25
    assert selection.streaming is True
    assert store.session_settings(session.id) == original


@pytest.mark.asyncio
async def test_console_one_token_generation_test_has_fixed_isolated_policy(monkeypatch):
    resolution = ConsoleProviderResolution(
        provider="openai",
        base_url="",
        model="gpt-4.1",
        ready=True,
        readiness_key="openai",
        execution_key="openai",
        api_key="secret",
        request_timeout=99.0,
        request_retries=9,
        request_retry_delay=8.0,
        streaming=True,
    )

    class FakeGateway:
        def __init__(self):
            self.selections = []
            self.requests = []

        async def resolve_for_send(self, selection):
            self.selections.append(selection)
            return replace(
                resolution,
                reasoning_effort=selection.settings.reasoning_effort,
                reasoning_summary=selection.settings.reasoning_summary,
                verbosity=selection.settings.verbosity,
                thinking_effort=selection.settings.thinking_effort,
                thinking_budget_tokens=selection.settings.thinking_budget_tokens,
            )

        async def complete_auxiliary(self, request):
            self.requests.append(request)
            return AuxiliaryCompletionResult("openai", "gpt-4.1", "yes", None)

    deadlines = []

    class Deadline:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(
        chat_screen_module.asyncio,
        "timeout",
        lambda seconds: deadlines.append(seconds) or Deadline(),
    )
    gateway = FakeGateway()
    app = _build_test_app()
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()
    original_messages = store.messages_for_session(session.id)
    screen._ensure_console_provider_gateway = lambda: gateway
    draft = ConsoleSessionSettings(
        provider="anthropic",
        model="claude-test",
        reasoning_effort="high",
        reasoning_summary="detailed",
        verbosity="high",
        thinking_effort="high",
        thinking_budget_tokens=4096,
    )
    identity = ProviderDraftIdentity(
        provider_key="openai",
        connection_identity=canonical_connection_identity(
            "openai", "https://api.openai.com/v1"
        ),
        credential_source="stored",
        credential_revision=1,
        draft_generation=2,
    )
    screen._build_console_provider_selection_for_settings = (
        lambda session_id, settings: SimpleNamespace(
            session_id=session_id, settings=settings
        )
    )

    result = await screen._test_console_generation(
        session.id, ConsoleGenerationTestRequest(draft, identity)
    )

    assert result.generation == "succeeded"
    assert deadlines == [20.0]
    assert len(gateway.requests) == 1
    request = gateway.requests[0]
    assert isinstance(request, AuxiliaryCompletionRequest)
    assert tuple(dict(message) for message in request.messages) == (
        {"role": "user", "content": "Reply with one short token."},
    )
    assert request.response_format is None
    assert request.max_output_tokens == 1
    assert request.resolution.request_timeout == 15.0
    assert request.resolution.request_retries == 0
    assert request.resolution.request_retry_delay == 0.0
    assert request.resolution.streaming is False
    assert request.resolution.reasoning_effort is None
    assert request.resolution.reasoning_summary is None
    assert request.resolution.verbosity is None
    assert request.resolution.thinking_effort is None
    assert request.resolution.thinking_budget_tokens is None
    assert "yes" not in repr(result)
    assert store.messages_for_session(session.id) == original_messages


@pytest.mark.asyncio
async def test_console_generation_test_failure_is_bounded_and_sanitized() -> None:
    secret = "sk-private-value https://secret.internal/path"

    class FailingGateway:
        async def resolve_for_send(self, _selection):
            return ConsoleProviderResolution(
                provider="openai",
                base_url="",
                model="gpt-4.1",
                ready=True,
                readiness_key="openai",
                execution_key="openai",
            )

        async def complete_auxiliary(self, _request):
            raise RuntimeError(secret)

    screen = ChatScreen.__new__(ChatScreen)
    screen._ensure_console_provider_gateway = lambda: FailingGateway()
    screen._build_console_provider_selection_for_settings = lambda *_args: object()
    draft = ConsoleSessionSettings(provider="openai", model="gpt-4.1")
    identity = ProviderDraftIdentity(
        provider_key="openai",
        connection_identity=canonical_connection_identity(
            "openai", "https://api.openai.com/v1"
        ),
        credential_source="stored",
        credential_revision=1,
        draft_generation=2,
    )

    result = await screen._test_console_generation(
        "session-1", ConsoleGenerationTestRequest(draft, identity)
    )

    assert result.generation == "failed"
    assert result.category == "provider_error"
    assert secret not in repr(result)


@pytest.mark.parametrize(
    ("status_code", "expected_category"),
    [
        (400, "bad_request"),
        (401, "authentication"),
        (403, "authentication"),
        (408, "timeout"),
        (429, "rate_limit"),
        (502, "provider_error"),
        (503, "connection_error"),
        (504, "timeout"),
    ],
)
@pytest.mark.asyncio
async def test_console_generation_test_preserves_bounded_transport_category(
    status_code: int,
    expected_category: str,
) -> None:
    secret = "sk-private transport cause"

    class FailingGateway:
        async def resolve_for_send(self, _selection):
            return ConsoleProviderResolution(
                provider="llama_cpp",
                base_url="http://127.0.0.1:9099/v1",
                model="model-a",
                ready=True,
                readiness_key="llama_cpp",
                execution_key="llama_cpp",
            )

        async def complete_auxiliary(self, _request):
            raise chat_screen_module.ChatProviderError(
                secret,
                status_code=status_code,
                details=RuntimeError(secret),
            )

    screen = ChatScreen.__new__(ChatScreen)
    screen._ensure_console_provider_gateway = lambda: FailingGateway()
    screen._build_console_provider_selection_for_settings = lambda *_args: object()
    draft = ConsoleSessionSettings(provider="llama_cpp", model="model-a")
    identity = ProviderDraftIdentity(
        provider_key="llama_cpp",
        connection_identity=canonical_connection_identity(
            "llama_cpp", "http://127.0.0.1:9099/v1"
        ),
        credential_source="none",
        credential_revision=1,
        draft_generation=2,
    )

    result = await screen._test_console_generation(
        "session-1", ConsoleGenerationTestRequest(draft, identity)
    )

    assert result.generation == "failed"
    assert result.category == expected_category
    assert secret not in repr(result)


@pytest.mark.asyncio
async def test_console_stop_interrupts_stream_and_keeps_partial_message_visible():
    gateway = WaitingGateway()
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")

        console.query_one("#console-send-message", Button).press()
        await asyncio.wait_for(gateway.started.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)
        await _wait_for_text(console, pilot, "partial")
        assert "streaming" in _visible_text(console).lower()

        await _press_stop_when_active(console, pilot)
        await _wait_for_text(console, pilot, "stopped")

        store = console._ensure_console_chat_store()
        messages = store.messages_for_session(store.active_session_id)
        # TASK-337: an explicit stopped-by-user record follows the partial.
        assert messages[-1].content == "Response stopped by user."
        assert messages[-2].content == "partial"
        assert messages[-2].status == "stopped"


@pytest.mark.asyncio
async def test_console_collapsed_stop_interrupts_real_run_without_expanding():
    gateway = WaitingGateway()
    app = _build_console_send_test_app()
    _configure_native_ready_console(app, model="test-model")
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")

        composer.query_one("#console-send-message", Button).press()
        await asyncio.wait_for(gateway.started.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)
        await _wait_for_text(console, pilot, "partial")
        console._set_console_composer_collapsed(True)
        await pilot.pause()

        collapsed_stop = composer.query_one(
            "#console-collapsed-stop-generation", Button
        )
        expanded_stop = composer.query_one("#console-stop-generation", Button)
        assert composer.region.height == 1
        assert collapsed_stop.display is True
        assert composer.query_one("#console-composer-expanded").display is False

        collapsed_stop.press()
        await _wait_for_text(console, pilot, "stopped")
        # The stopped row paints before the control bar's next sync hides Stop.
        await _wait_until(
            pilot,
            lambda: expanded_stop.display is False,
            lambda: f"Stop still shown after stop; classes={sorted(expanded_stop.classes)}",
        )

        store = console._ensure_console_chat_store()
        messages = store.messages_for_session(store.active_session_id)
        assert messages[-1].content == "Response stopped by user."
        assert messages[-2].content == "partial"
        assert messages[-2].status == "stopped"
        assert composer.collapsed is True
        assert composer.query_one("#console-composer-expanded").display is False
        assert expanded_stop.display is False


@pytest.mark.asyncio
async def test_console_collapsed_stop_stale_action_warns_without_expanding():
    gateway = WaitingGateway()
    app = _build_console_send_test_app()
    _configure_native_ready_console(app, model="test-model")
    app.console_provider_gateway_factory = lambda: gateway
    notifications: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notifications.append((message, kwargs))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")

        composer.query_one("#console-send-message", Button).press()
        await asyncio.wait_for(gateway.started.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)
        await _wait_for_text(console, pilot, "partial")
        console._set_console_composer_collapsed(True)
        await pilot.pause()
        assert composer.query_one("#console-collapsed-stop-generation", Button).display

        gateway.release.set()
        await _wait_for_text(console, pilot, "partial done")
        # The reply paints before its run settles; the action is stale only
        # once Stop is no longer available.
        await _wait_until(
            pilot,
            lambda: not composer._stop_available,
            lambda: f"run never settled: {console._ensure_console_chat_controller().run_state.status.value}",
        )
        await console._stop_console_generation_from_visible_action()

        assert (
            "No active Console run to stop.",
            {"severity": "warning"},
        ) in notifications
        assert composer.collapsed is True


@pytest.mark.asyncio
async def test_console_idle_stop_cancels_an_attributed_read_and_still_warns():
    """An idle Stop still cancels an in-flight attributed read, and warns.

    A repaint's next-send preview runs session-attributed preparation reads,
    and stop_active_run() cancels them and returns True. That is no run or
    send to stop, so the "No active Console run to stop." warning still
    shows; deciding it from that return value hid it (the stale-action test
    above went red whenever such a read was in flight).
    """
    import threading

    from tldw_chatbook.Chat.console_preparation_reads import run_preparation_read

    app = _build_console_send_test_app()
    _configure_native_ready_console(app, model="test-model")
    notifications: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notifications.append((message, kwargs))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        controller = console._ensure_console_chat_controller()
        session_id = controller.store.ensure_session().id
        entered, release = threading.Event(), threading.Event()

        def held_read():
            entered.set()
            release.wait(_ASYNC_SETTLE_TIMEOUT)

        read = asyncio.create_task(
            run_preparation_read(
                held_read,
                creator=controller,
                session_id=session_id,
                reads=controller._preparation_reads,
                require_current=lambda: None,
            )
        )
        try:
            await _wait_until(
                pilot, entered.is_set, lambda: "the display read never started"
            )
            assert not controller.activity_for(session_id).occupies_slot
            syncs: list[bool] = []
            original_sync = console._sync_native_console_chat_ui

            async def counted_sync(**kwargs):
                syncs.append(True)
                return await original_sync(**kwargs)

            console._sync_native_console_chat_ui = counted_sync
            await console._stop_console_generation_from_visible_action()
            console._sync_native_console_chat_ui = original_sync
            # Stop keeps cancelling the attributed read and, having stopped
            # something, still refreshes the screen; only the copy changed.
            assert read.cancelling()
            assert syncs
        finally:
            release.set()
            await asyncio.gather(read, return_exceptions=True)

        assert (
            "No active Console run to stop.",
            {"severity": "warning"},
        ) in notifications


@pytest.mark.asyncio
async def test_console_stop_during_send_preparation_read_stops_without_warning():
    """Stop on a send still inside a preparation read stops it, quietly.

    The send holds the slot while a session-attributed preparation read
    runs, so this Stop is real: it cancels the read, the provider is never
    reached, and no "No active Console run to stop." warning shows. (An idle
    Stop that only cancels a repaint's read still warns; see the stale-action
    test above.)
    """
    import threading

    from tldw_chatbook.Chat.console_preparation_reads import run_preparation_read

    gateway = WaitingGateway()
    app = _build_console_send_test_app()
    _configure_native_ready_console(app, model="test-model")
    app.console_provider_gateway_factory = lambda: gateway
    notifications: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notifications.append((message, kwargs))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        controller = console._ensure_console_chat_controller()
        session_id = controller.store.active_session_id
        entered, release = threading.Event(), threading.Event()
        original_capture = controller._capture_turn_library_authority

        async def capture_after_a_held_read(capture_session_id, configuration):
            def held_read():
                entered.set()
                release.wait(_ASYNC_SETTLE_TIMEOUT)

            await run_preparation_read(
                held_read,
                creator=controller,
                session_id=capture_session_id,
                reads=controller._preparation_reads,
                require_current=lambda: None,
            )
            return await original_capture(capture_session_id, configuration)

        controller._capture_turn_library_authority = capture_after_a_held_read
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")
        composer.query_one("#console-send-message", Button).press()
        try:
            await _wait_until(
                pilot,
                entered.is_set,
                lambda: "the send never reached its preparation read",
            )
            assert controller.activity_for(session_id).occupies_slot
            await console._stop_console_generation_from_visible_action()
        finally:
            release.set()
        await _wait_until(
            pilot,
            lambda: not controller.activity_for(session_id).occupies_slot,
            lambda: "the stopped send never released its slot",
        )

        assert (
            "No active Console run to stop.",
            {"severity": "warning"},
        ) not in notifications
        assert not gateway.started.is_set()


@pytest.mark.asyncio
async def test_console_stop_on_a_streaming_row_with_an_idle_run_stops_it_quietly():
    """Stop heals a row still marked streaming while the run state is idle.

    stop_active_run() marks the row stopped (the #374 fallback); that is real
    work, so no "No active Console run to stop." warning shows.
    """
    app = _build_console_send_test_app()
    _configure_native_ready_console(app, model="test-model")
    notifications: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notifications.append((message, kwargs))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        controller = console._ensure_console_chat_controller()
        store = controller.store
        session_id = store.ensure_session().id
        row = store.append_message(
            session_id, role=ConsoleMessageRole.ASSISTANT, content="partial"
        )
        store._message_or_raise(row.id).status = "streaming"
        assert not controller.is_stop_allowed

        await console._stop_console_generation_from_visible_action()

        assert store.get_message(row.id).status == "stopped"
        assert (
            "No active Console run to stop.",
            {"severity": "warning"},
        ) not in notifications


@pytest.mark.asyncio
async def test_console_stop_on_a_prepared_agent_chat_start_cancels_it_quietly():
    """Stop cancels an agent-created chat start before its acceptance, quietly.

    The start runs its preparation before any run state or received turn
    exists; Stop cancels its task, which is real work, so no warning shows.
    The authorization is a stand-in with only the fields Stop reads; the
    controller and screen paths are real.
    """
    app = _build_console_send_test_app()
    _configure_native_ready_console(app, model="test-model")
    notifications: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notifications.append((message, kwargs))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        controller = console._ensure_console_chat_controller()
        session_id = controller.store.ensure_session().id
        start_task = asyncio.create_task(asyncio.sleep(_ASYNC_SETTLE_TIMEOUT))
        controller._chat_start._active[session_id] = SimpleNamespace(
            accepted=False,
            withdrawn=False,
            task=start_task,
            context=None,
            running=True,
            withdrawal_reason=None,
            request=SimpleNamespace(
                session_id=session_id, source_session_id="source-elsewhere"
            ),
        )
        try:
            assert not controller._chat_start.is_accepted(session_id)
            await console._stop_console_generation_from_visible_action()
        finally:
            controller._chat_start._active.pop(session_id, None)
        await asyncio.gather(start_task, return_exceptions=True)

        assert start_task.cancelled()
        assert (
            "No active Console run to stop.",
            {"severity": "warning"},
        ) not in notifications


@pytest.mark.asyncio
async def test_console_composer_stop_is_subdued_when_idle():
    gateway = WaitingGateway()
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        assert console._console_setup_blocked_reason() == ""

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)
        stop_button = composer.query_one("#console-stop-generation", Button)

        assert stop_button.disabled is False
        assert stop_button.has_class("console-action-disabled")
        assert stop_button.has_class("console-stop-idle")
        assert not stop_button.has_class("console-stop-active")

        composer.load_draft("hello")
        console.query_one("#console-send-message", Button).press()
        await asyncio.wait_for(gateway.started.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)
        await _wait_for_text(console, pilot, "partial")
        # The control bar paints the running state after the streamed text.
        await _wait_until(
            pilot,
            lambda: stop_button.has_class("console-stop-active"),
            lambda: f"Stop classes: {sorted(stop_button.classes)}",
        )

        # TASK-2154.6: a blocked Send is now genuinely disabled, not just
        # class-subdued.
        # TASK-15121 (contract change, not a rename): since TASK-14808 /
        # ADR-098 an ACCEPTED live turn no longer blocks Send -- it re-labels
        # it to "Queue" and admits the draft as a FIFO follow-up turn. So
        # `console-send-blocked` is no longer reachable here; it now covers
        # only the states that genuinely refuse a draft (Preparing before
        # acceptance, Queue full, setup/attachment blocks -- see
        # `derive_prompt_queue_presentation`). The original claim of this
        # assertion block is kept where it is still true: with the draft
        # consumed by the send, Send is genuinely disabled and non-primary --
        # it just fails the empty-draft gate now, not the run gate.
        assert send_button.disabled is True
        assert send_button.has_class("console-action-disabled")
        assert send_button.has_class("console-send-inactive")
        assert not send_button.has_class("console-send-blocked")
        assert not send_button.has_class("console-action-primary")
        assert send_button.label.plain == "Queue"
        assert stop_button.disabled is False
        assert stop_button.has_class("console-stop-active")
        assert not stop_button.has_class("console-action-disabled")
        assert not stop_button.has_class("console-stop-idle")

        stop_button.press()
        await _wait_for_text(console, pilot, "stopped")


@pytest.mark.asyncio
async def test_console_duplicate_send_during_stream_does_not_break_stop_control():
    gateway = WaitingGateway()
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        assert console._console_setup_blocked_reason() == ""
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")

        console.query_one("#console-send-message", Button).press()
        await asyncio.wait_for(gateway.started.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)
        await _wait_for_text(console, pilot, "partial")

        composer.load_draft("second send")
        send_button = console.query_one("#console-send-message", Button)
        await _wait_until(
            pilot,
            lambda: send_button.label.plain == "Queue | $",
            lambda: f"accepted live turn did not expose Queue: {send_button.label.plain!r}",
        )
        # TASK-2154.6: genuinely disabled while the run blocks sends; the
        # direct handler dispatch below (not `press()`, which no-ops on a
        # disabled control) is exactly how the Enter hotkey still reaches it.
        # TASK-15121: superseded by TASK-14808 / ADR-098 -- "once accepted,
        # the normal Send action becomes Queue; Enter and the button both
        # enqueue the exact canonical text draft". A second draft mid-stream
        # is therefore no longer REFUSED, so the disabled/`console-send-blocked`
        # pin below is gone. What this test is named for is unchanged and is
        # asserted harder below: the duplicate send must not start a second
        # run, must not be silently eaten, and must not break Stop.
        assert send_button.disabled is False
        assert not send_button.has_class("console-send-blocked")
        assert send_button.label.plain == "Queue | $"
        controller = console._ensure_console_chat_controller()
        session_id = controller.store.active_session_id
        assert controller.prompt_queue_registry.snapshot(session_id).total_count == 0

        await console.handle_console_send_message(Button.Pressed(send_button))
        # Admission runs off the UI pump (TASK-33620.15): wait for the queue
        # to take the draft rather than one 0.1 s pause.
        await _wait_until(
            pilot,
            lambda: controller.prompt_queue_registry.snapshot(session_id).total_count,
            lambda: f"duplicate never queued; draft={composer.draft_text()!r}",
        )
        # The live turn is untouched -- one run, still streaming, never a
        # second concurrent generation.
        assert (
            console._ensure_console_chat_controller().run_state.status.value
            == "streaming"
        )
        # ...and the duplicate landed in the bounded queue rather than being
        # dropped: admission (not an attempted enqueue) is what clears the
        # draft, so an empty composer here is evidence the text was accepted.
        assert controller.prompt_queue_registry.snapshot(session_id).total_count == 1
        assert composer.draft_text() == ""

        await _press_stop_when_active(console, pilot)
        await _wait_for_text(console, pilot, "stopped")


@pytest.mark.asyncio
async def test_console_streaming_chunks_render_after_slow_provider_validation():
    gateway = DelayedWaitingGateway()
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")

        console.query_one("#console-send-message", Button).press()
        await asyncio.wait_for(
            gateway.validation_started.wait(), timeout=_ASYNC_SETTLE_TIMEOUT
        )
        assert (
            console._ensure_console_chat_controller().run_state.status
            is ConsoleRunStatus.VALIDATING
        )
        await _sync_console_control_bar_now(console)
        send_button = console.query_one("#console-send-message", Button)
        stop_button = console.query_one("#console-stop-generation", Button)

        # TASK-2154.6: VALIDATING blocks sends, so Send is now genuinely
        # disabled here, not merely class-subdued (classes unchanged below).
        assert send_button.disabled is True
        assert send_button.has_class("console-action-disabled")
        assert send_button.has_class("console-send-blocked")
        assert not send_button.has_class("console-action-primary")
        # Stop works from the moment a send is taken (TASK-33621.79).
        assert stop_button.disabled is False
        assert stop_button.has_class("console-stop-active")

        gateway.validation_release.set()
        await asyncio.wait_for(gateway.started.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)
        await _wait_for_text(console, pilot, "partial")
        gateway.release.set()
        await _wait_for_text(console, pilot, "partial done")


@pytest.mark.asyncio
async def test_console_send_echoes_user_message_before_transcript_poll(monkeypatch):
    """A sent message must appear the instant the submit is accepted, not only on
    the next coarse 0.2s transcript poll.

    Regression guard for task-351(a): the composer clears at ~acceptance while
    the transcript still read "No messages yet" for ~600ms, reading as
    "not sent". The poll is disabled here so the echo has to stand on its own.
    """
    gateway = _HoldingStreamGateway()
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        # Neutralise the 0.2s transcript poll: with no timer to eventually
        # surface the message, only an acceptance-time echo can.
        monkeypatch.setattr(
            console, "_start_console_transcript_sync_timer", lambda: None
        )
        console._stop_console_transcript_sync_timer()

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("ECHONOW")
        console.query_one("#console-send-message", Button).press()

        # Stream reached => the USER row was appended and the submit accepted.
        await asyncio.wait_for(gateway.started.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)
        try:
            # With the poll disabled and no stream content, the sent message can
            # only reach the transcript via the acceptance-time echo. Use the
            # file's stable wait helper (bounded pilot.pause loop) rather than a
            # hand-rolled fixed budget so this stays deterministic under CI load.
            await _wait_for_text(console, pilot, "ECHONOW")
        finally:
            gateway.release.set()


@pytest.mark.asyncio
async def test_console_collapsed_paste_sends_full_payload_not_visible_token():
    long_text = "x" * 80
    gateway = CapturingGateway()
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.insert_pasted_text(long_text)

        assert "Pasted text | 80 characters | Ctrl+E expand" in _visible_text(console)
        console.query_one("#console-send-message", Button).press()
        await _wait_for_reply(console, pilot)

    assert gateway.sent_messages[-1][-1]["content"] == long_text
    assert (
        "Pasted text | 80 characters | Ctrl+E expand"
        not in gateway.sent_messages[-1][-1]["content"]
    )


@pytest.mark.asyncio
async def test_console_native_send_preserves_expanded_payload_whitespace():
    gateway = CapturingGateway()
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("  padded payload  ")

        console.query_one("#console-send-message", Button).press()
        await _wait_for_reply(console, pilot)

    assert gateway.sent_messages[-1][-1]["content"] == "  padded payload  "


@pytest.mark.asyncio
async def test_console_configured_model_reaches_gateway_when_ui_model_is_unset():
    gateway = SelectionCapturingGateway()
    app = _build_console_send_test_app()
    # `chat_defaults.provider` (read by `_effective_console_provider_model`
    # at session-creation time), not `_console_control_provider` set after
    # mount: the active session's settings -- and so its provider -- are
    # snapshotted once when the session is first created, and a later
    # `_console_control_provider` assignment only relabels the legacy
    # compact-bar display; it never re-derives the already-created session's
    # settings. Setting it post-mount left the session on the hardcoded
    # `"llama_cpp"` fallback instead of this test's intended
    # `"local_llamacpp"`, so `api_settings.llama_cpp` (never configured
    # here) produced no model and the send stayed blocked.
    _persist_console_provider_config(
        app,
        provider="local_llamacpp",
        model="",
        provider_settings={
            "api_url": "http://127.0.0.1:9099/v1/chat/completions",
            "model": "configured-model",
        },
    )
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")

        console.query_one("#console-send-message", Button).press()
        await _wait_for_reply(console, pilot)

    assert gateway.selections[-1].explicit_model is None
    assert gateway.selections[-1].configured_model == "configured-model"


@pytest.mark.asyncio
async def test_console_native_send_clears_composer_after_acceptance_and_updates_store():
    """Verify accepted sends clear the composer and render compact transcript text."""
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: CapturingGateway(
        chunks=("hel", "lo")
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")

        console.query_one("#console-send-message", Button).press()
        # Renderer-agnostic reply wait: the plain row renders "Assistant  hello"
        # (two-space separator); the markdown row renders label and body as
        # separate lines — collapse whitespace before matching (TASK-1990).
        for _ in range(80):
            if "Assistant hello" in " ".join(_visible_text(console).split()):
                break
            await pilot.pause(0.05)
        else:
            raise AssertionError(
                f"Assistant reply never rendered. Visible: {_visible_text(console)!r}"
            )

        assert composer.draft_text() == ""
        store = console._ensure_console_chat_store()
        messages = store.messages_for_session(store.active_session_id)
        assert messages[-2].content == "hello"
        assert messages[-1].content == "hello"


@pytest.mark.asyncio
async def test_console_unsupported_provider_block_renders_one_normalized_system_message():
    app = _build_console_send_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        store.replace_session_settings(
            session.id,
            ConsoleSessionSettings(provider="wip_provider", model="test-model"),
        )
        await console._sync_native_console_chat_ui()

        # The rendering contract is below the queue's setup-admission gate.
        await console._ensure_console_chat_controller().submit_draft(
            "hello", session_id=session.id
        )
        await console._sync_native_console_chat_ui()
        await _wait_for_text(console, pilot, "Provider blocked")

        messages = store.messages_for_session(store.active_session_id)
        system_messages = [
            message.content
            for message in messages
            if message.role is ConsoleMessageRole.SYSTEM
        ]
        assert system_messages == [
            "Provider blocked: 'wip_provider' is not available in Console yet. "
            "Choose a supported provider."
        ]
        assert (
            console._ensure_console_chat_controller().run_state.visible_copy
            == system_messages[0]
        )


@pytest.mark.asyncio
async def test_console_unsupported_provider_dispatch_refuses_before_custody():
    app = _build_console_send_test_app()
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        store.replace_session_settings(
            session.id,
            ConsoleSessionSettings(provider="wip_provider", model="test-model"),
        )
        await console._sync_native_console_chat_ui()
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("keep unsupported draft")
        assert not await console._dispatch_console_draft_send(composer.draft_text())
        assert composer.draft_text() == "keep unsupported draft"
        messages = store.messages_for_session(session.id)
        assert [(message.role, message.content) for message in messages] == [
            (ConsoleMessageRole.SYSTEM, "Finish provider setup before sending.")
        ]


@pytest.mark.asyncio
@private_profile_test
async def test_console_add_api_key_recovery_targets_provider_settings_category(request):
    """Rewritten on purpose (TASK-33008.1 AC#8): the route bears a return."""
    app = _build_test_app()
    app.app_config["api_settings"] = {"huggingface": {}}
    host = ConsoleNavigationHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        store.replace_session_settings(
            session.id,
            ConsoleSessionSettings(
                provider="huggingface", model="meta-llama/test-model"
            ),
        )
        await console._sync_native_console_chat_ui()
        # The shared Workbench recovery banner stays hidden now — the setup
        # card's action button carries this recovery instead (Phase 2 spec,
        # section 2).
        await _wait_for_selector(console, pilot, "#console-setup-modal-action")

        await pilot.click("#console-setup-modal-action")
        await _wait_until(
            pilot,
            lambda: host.navigation_messages,
            lambda: "the setup card's action never navigated",
        )

        assert len(host.navigation_messages) == 1
        _assert_recovery_stages_a_return_to(
            app, host.navigation_messages[0], session.id
        )


@pytest.mark.asyncio
@private_profile_test
async def test_console_add_api_key_recovery_tolerates_missing_session_settings(request):
    """Rewritten on purpose (TASK-33008.1 AC#8): the route bears a return."""
    app = _build_test_app()
    host = ConsoleNavigationHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        store.replace_session_settings(
            session.id,
            ConsoleSessionSettings(
                provider="huggingface", model="meta-llama/test-model"
            ),
        )
        await console._sync_native_console_chat_ui()
        # The shared Workbench recovery banner stays hidden now — the setup
        # card's action button carries this recovery instead (Phase 2 spec,
        # section 2).
        await _wait_for_selector(console, pilot, "#console-setup-modal-action")
        console._active_console_provider_model_display = lambda: (
            "huggingface",
            "meta-llama/test-model",
            None,
        )

        await pilot.click("#console-setup-modal-action")
        await _wait_until(
            pilot,
            lambda: host.navigation_messages,
            lambda: "the setup card's action never navigated",
        )

        assert len(host.navigation_messages) == 1
        _assert_recovery_stages_a_return_to(
            app, host.navigation_messages[0], session.id
        )


@pytest.mark.asyncio
async def test_console_setup_required_state_groups_recovery_and_action_copy():
    app = _build_test_app()
    _configure_openai_missing_api_key(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 54)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-setup-modal")

        # The shared Workbench recovery banner stays hidden — the blocking setup
        # modal groups the setup-blocked copy and the recovery action together
        # instead (Phase 2 spec, section 2 revised).
        recovery = console.query_one("#workbench-recovery-callout")
        assert recovery.display is False
        modal = console.query_one("#console-setup-modal", ConsoleSetupModal)
        assert modal.display is True
        assert "Connect a provider (API key or local server)" in _visible_text(console)
        assert (
            str(console.query_one("#console-setup-modal-action", Button).label)
            == CONSOLE_PROVIDER_CONFIGURE_API_KEY_LABEL
        )


@pytest.mark.asyncio
async def test_console_empty_transcript_teaches_setup_and_start_paths():
    app = _build_test_app()
    _configure_openai_missing_api_key(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 54)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-setup-modal")

        # Setup guidance is on the blocking modal; Attach/Run-RAG start paths
        # stay reachable on the control bar (never on the modal).
        modal = console.query_one("#console-setup-modal", ConsoleSetupModal)
        assert modal.display is True
        console_text = _visible_text(console)
        assert "Get started" in console_text
        assert "Connect a provider (API key or local server)" in console_text
        assert "Send your first message" in console_text
        assert "Context rail" in console_text
        assert "Search Library" in console_text


@pytest.mark.asyncio
async def test_console_blocked_empty_transcript_shows_setup_card_steps():
    app = _build_test_app()
    _configure_openai_missing_api_key(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-transcript-empty-state")
        text = _visible_text(console)
        assert "Get started" in text
        assert "Connect a provider (API key or local server)" in text
        assert "Pick a model" in text
        assert "Send your first message" in text
        # The legacy provider recovery strip must not compete with the setup card.
        _assert_selector_hidden_or_absent(console, "#console-provider-recovery-strip")


@pytest.mark.asyncio
async def test_console_first_send_flag_switches_empty_state_to_quiet():
    app = _build_test_app()
    app.app_config.setdefault("console", {})["onboarding"] = {
        "first_send_completed": True
    }
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-transcript-empty-state")
        text = _visible_text(console)
        assert "No messages yet." in text
        assert "Get started" not in text
        assert "Connect a provider" not in text


@pytest.mark.asyncio
async def test_console_accepted_send_records_first_send_flag():
    # Reuse the ready-provider send harness from
    # test_console_send_refreshes_workspace_conversation_rail_after_persistence:
    # same fixtures/gateway stub, then assert the persisted global flag.
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: CapturingGateway(
        chunks=("accepted",)
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        # TASK-21590: the hand-rolled WorkspaceLinkingPersistence double that
        # used to be installed here predates durable turn acceptance and has no
        # `commit_durable_turn`, so production refused the send outright. The
        # real `ChatPersistenceService` the store already built links workspace
        # membership through this same registry, so the double is both stale and
        # redundant -- assert against production's own linking instead.
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")

        console.query_one("#console-send-message", Button).press()
        await _wait_for_reply(console, pilot)

        onboarding = app.app_config.get("console", {}).get("onboarding", {})
        assert onboarding.get("first_send_completed") is True


@pytest.mark.asyncio
async def test_console_failed_send_does_not_record_first_send_flag():
    """A FAILED first send must not set the one-time onboarding flag (task-182d)."""
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: FailThenRecoverGateway()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")

        console.query_one("#console-send-message", Button).press()
        await _wait_for_text(console, pilot, "llama.cpp stream failed")

        onboarding = app.app_config.get("console", {})
        if isinstance(onboarding, dict):
            onboarding = onboarding.get("onboarding", {})
        assert not (
            isinstance(onboarding, dict) and onboarding.get("first_send_completed")
        )
        assert console._console_first_send_completed() is False

        # The provider error must not be stored as assistant message content.
        store = console._ensure_console_chat_store()
        assistant_contents = [
            message.content
            for message in store.messages_for_session(store.active_session_id)
            if message.role is ConsoleMessageRole.ASSISTANT
        ]
        assert all(
            "Provider stream failed" not in content for content in assistant_contents
        )


@pytest.mark.asyncio
async def test_console_accepted_send_clears_composer_before_run_end():
    """Runtime admission clears the composer while the run is still live."""
    gateway = WaitingGateway()
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        controller = console._ensure_console_chat_controller()
        assert controller.on_submission_accepted is None

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("clear me on accept")
        console.query_one("#console-send-message", Button).press()
        await asyncio.wait_for(gateway.started.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)

        assert composer.draft_text() == ""
        assert controller.run_state.status is ConsoleRunStatus.STREAMING

        gateway.release.set()
        await _wait_for_text(console, pilot, "partial done")


@pytest.mark.asyncio
async def test_console_inspector_setup_state_explains_blocked_send_without_selection():
    app = _build_test_app()
    _configure_openai_missing_api_key(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 54)) as pilot:
        console = host.screen_stack[-1]
        await _open_console_inspector_rail(console, pilot)

        inspector_text = _visible_text(
            console.query_one("#console-run-inspector-state")
        )
        assert "Setup" in inspector_text
        assert "Blocked impact" in inspector_text
        assert CONSOLE_PROVIDER_CONFIGURE_API_KEY_LABEL in inspector_text
        assert "Selected Message" not in inspector_text


@pytest.mark.asyncio
async def test_console_composer_setup_blocker_keeps_recovery_outside_input():
    app = _build_test_app()
    _configure_openai_missing_api_key(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 54)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer_text = _visible_text(composer)
        assert ConsoleComposerBar.DRAFT_PLACEHOLDER in composer_text
        assert "Setup required" not in composer_text
        # The composer's own blocked-reason (the Send tooltip) carries the
        # "blocked" impact guidance now instead of the shared Workbench
        # recovery banner (Phase 2 spec, section 2).
        assert not console.query_one("#workbench-recovery-callout").display
        assert console.query_one("#console-send-message", Button).tooltip == (
            "Add API key in Settings > Providers & Models before sending."
        )


@pytest.mark.asyncio
async def test_console_failed_stream_renders_retry_without_continue_and_recovers():
    gateway = FailThenRecoverGateway()
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")

        console.query_one("#console-send-message", Button).press()
        await _wait_for_text(console, pilot, "llama.cpp stream failed")

        store = console._ensure_console_chat_store()
        # The failure copy now lands in a trailing system row; retry targets
        # the failed assistant message itself.
        failed = next(
            message
            for message in reversed(store.messages_for_session(store.active_session_id))
            if message.role is ConsoleMessageRole.ASSISTANT
            and message.status == "failed"
        )
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, failed.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-retry-{failed.id}"
        )
        retry_button = console.query_one(
            f"#console-message-action-retry-{failed.id}", Button
        )
        assert str(retry_button.label) == "Retry"
        assert retry_button.tooltip == "Retry the failed response."
        assert not console.query(f"#console-message-action-continue-{failed.id}")

        retry_button.press()
        await _wait_for_text(console, pilot, "recovered")

    assert store.get_message(failed.id).status == "complete"


@pytest.mark.asyncio
async def test_console_setup_modal_blocks_programmatic_composer_toggles():
    app = _build_test_app()
    _configure_openai_missing_api_key(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-setup-modal")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        collapse = composer.query_one("#console-composer-collapse", Button)
        expand = composer.query_one("#console-composer-expand", Button)
        assert console._console_setup_modal_blocking()

        collapse.press()
        expand.press()
        await pilot.pause()

        assert console._console_composer_collapsed is False
        assert composer.collapsed is False
        assert console.check_action("expand_collapsed_console_composer", ()) is False


def test_console_readiness_copy_uses_typed_blocker_and_recovery_across_surfaces(
    monkeypatch,
) -> None:
    readiness = ConsoleSettingsReadiness(
        label="READY legacy poison",
        detail="PRIVATE https://secret.invalid/key exception",
        native_send_supported=False,
        operability="not_ready",
        blocker="credential_missing",
        recovery_action="configure_credential",
        provider_display_name="OpenAI",
        configuration="incomplete",
        configuration_issue="credential_missing",
        credential="missing",
        credential_source="none",
        endpoint="not_tested",
        model="unconfirmed",
        generation="not_tested",
    )
    screen = ChatScreen(_build_test_app())
    settings = ConsoleSessionSettings(provider="openai", model="gpt-4.1")
    monkeypatch.setattr(
        screen,
        "_active_console_settings_readiness",
        lambda: (settings, readiness),
    )
    monkeypatch.setattr(
        screen,
        "_active_console_provider_model_display",
        lambda: ("OpenAI", "gpt-4.1", settings),
    )

    assert screen._console_provider_blocker_copy() == (
        "Provider setup needed: API key missing for OpenAI"
    )
    assert screen._console_provider_recovery_action() == (
        CONSOLE_PROVIDER_CONFIGURE_API_KEY_LABEL,
        "settings",
        "Configure OpenAI API and API key in Settings",
    )
    assert screen._console_provider_recovery_field() == "api_key"
    assert screen._console_setup_blocked_reason() == (
        "Add API key in Settings > Providers & Models before sending."
    )
    assert screen._console_send_blocked_reason() == (
        "Console send blocked: Add an API key for OpenAI before sending."
    )
    surface_copy = "\n".join(
        (
            screen._console_provider_blocker_copy(),
            screen._console_setup_blocked_reason(),
            screen._console_send_blocked_reason(),
        )
    )
    assert "READY legacy poison" not in surface_copy
    assert "PRIVATE" not in surface_copy


@pytest.mark.asyncio
async def test_console_retry_accepted_fires_success_toast():
    """Retrying a failed response confirms at success severity (FB-07)."""
    gateway = FailThenRecoverGateway()
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    notifications = _capture_notify_severities(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")
        console.query_one("#console-send-message", Button).press()
        await _wait_for_text(console, pilot, "llama.cpp stream failed")

        store = console._ensure_console_chat_store()
        failed = next(
            message
            for message in reversed(store.messages_for_session(store.active_session_id))
            if message.role is ConsoleMessageRole.ASSISTANT
            and message.status == "failed"
        )
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, failed.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-retry-{failed.id}"
        )
        success_before = [m for m, severity in notifications if severity == "success"]
        await pilot.click(f"#console-message-action-retry-{failed.id}")
        await _wait_for_text(console, pilot, "recovered")

    success_after = [m for m, severity in notifications if severity == "success"]
    assert len(success_after) == len(success_before) + 1
    assert "Retrying failed response." in success_after


@pytest.mark.asyncio
async def test_console_settings_save_fires_success_toast():
    """Using the Console settings draft confirms at success severity (FB-07)."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    notifications = _capture_notify_severities(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        # The palette action is guarded by setup state; the inspector rail's
        # settings button is the established modal route in tests.
        rail_state = replace(
            console._current_console_rail_state(),
            right_open=True,
        )
        console._sync_console_rail_visibility(rail_state)
        await _wait_for_selector(console, pilot, "#console-settings-open")
        console.query_one("#console-settings-open", Button).press()
        modal = None
        for _ in range(50):
            await pilot.pause(0.1)
            if host.screen_stack[-1].query("#console-settings-modal"):
                modal = host.screen_stack[-1]
                break
        assert modal is not None, "ConsoleSettingsModal never opened"
        await _wait_for_selector(
            modal,
            pilot,
            "#console-settings-model-change",
        )
        modal.query_one("#console-settings-save", Button).press()
        for _ in range(40):
            if host.screen_stack[-1] is console:
                break
            await pilot.pause(0.05)

    assert ("This chat updated", "success") in notifications


@pytest.mark.asyncio
async def test_console_save_chatbook_handoff_fires_success_toast():
    """The composer Save Chatbook button confirms the handoff (FB-07)."""
    from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch

    app = _build_test_app()
    notifications = _capture_notify_severities(app)
    app.open_console_live_work_primary_action = Mock(return_value=True)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        console._pending_console_launch_context = ConsoleLiveWorkLaunch.from_values(
            source="artifacts",
            title="Run artifact",
            payload={"target_id": "run-1:chatbook:7"},
        )
        console._save_console_chatbook_from_visible_action()
        await pilot.pause()

    app.open_console_live_work_primary_action.assert_called_once()
    assert ("Saved — opening the artifact in Artifacts.", "success") in notifications


@pytest.mark.asyncio
async def test_console_routine_send_fires_no_success_toast():
    """AC guard: a plain successful send must NOT gain a success toast."""
    app = _build_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: CapturingGateway(
        chunks=("hel", "lo")
    )
    notifications = _capture_notify_severities(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")
        console.query_one("#console-send-message", Button).press()
        await _wait_for_text(console, pilot, "hello")

    success_toasts = [m for m, severity in notifications if severity == "success"]
    assert success_toasts == []
