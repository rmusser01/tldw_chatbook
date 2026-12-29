"""Production-hierarchy coverage for Console provider Apply and defaults.

These tests keep Textual's real ``ChatScreen`` composition, the consolidated
production CSS, and the real Console store/controller orchestration.  Provider
execution is never entered; the observable boundary is the detached turn
configuration captured immediately before a send would reach the gateway.
"""

from __future__ import annotations

from Tests.UI.console_controller_stubs import context_spend_for_test

import asyncio
import copy
import json
import threading
import tomllib
from dataclasses import replace
from uuid import uuid4

import pytest
from textual.widgets import Button, Collapsible, Input, Select, Static

import tldw_chatbook.Chat.console_settings_defaults as defaults_module
from Tests.console_provider_doubles import provider_resolution
from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import (
    _build_test_app,
    attach_chachanotes_db,
    persist_seeded_config,
    run_on_host,
)
from Tests.UI.background_signals import (
    await_background_task,
    wait_for_background_signal,
    wait_for_signal,
)
from Tests.UI.console_fixture_ownership import owned_console_apps  # noqa: F401
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from Tests.UI.test_console_mcp_approval import _wait_for_production_console_ready
from Tests.UI.test_destination_shells import _wait_for_selector
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import (
    ConsoleChatStore,
    ConsoleSettingsComponent,
    ConsoleSettingsPolicyFailureLabel,
)
from tldw_chatbook.Chat.console_context_policy import (
    CompactionFailureBehavior,
    ConsoleContextPolicyOverrides,
    ContextCarryForwardMode,
    ContextCompactionMode,
)
from tldw_chatbook.Chat.console_conversation_hydration import (
    hydrate_console_generation_settings,
)
from tldw_chatbook.Chat.console_library_policy import ConsoleLibraryPolicySnapshot
from tldw_chatbook.Chat.console_project_instructions import encode_project_context_json
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
from tldw_chatbook.Chat.console_session_settings import (
    ConsoleSessionSettings,
    blank_console_session_settings,
    build_target_default_console_session_settings,
)
from tldw_chatbook.Chat.console_settings_apply import (
    QUICK_MODEL_DEFAULT_FIELDS,
    ConsoleSettingsAction,
    ConsoleSettingsCommittedSubmission,
    ConsoleSettingsDraftState,
    ConsoleSettingsFieldDraft,
    ConsoleSettingsFieldProvenance,
    ConsoleSettingsSubmission,
    ConsoleSettingsSurface,
)
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.state.settings_config_models import SettingsCategoryId
from tldw_chatbook.UI.Settings_Modules.category_panels import PROVIDERS_MODELS_PANEL
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.Chat.console_settings_defaults import (
    ConsoleDefaultDurabilityState,
    ConsoleDefaultMutationIntent,
    ConsoleDefaultSavePhase,
    ConsoleEndpointPatch,
)
from tldw_chatbook.config import load_settings
from tldw_chatbook.UI.Console_Modules.left_rail import (
    CONSOLE_DISCARD_DEFAULT_RETRY_ID,
    CONSOLE_DISMISS_DEFAULT_REFRESH_ID,
    CONSOLE_REFRESH_RUNNING_APP_ID,
    CONSOLE_RETRY_DEFAULT_SAVE_ID,
    ConsoleLeftRail,
)
from tldw_chatbook.UI.Console_Modules.wiring import _capture_console_configuration_async
from tldw_chatbook.UI.Settings_Modules.settings_config_adapter import SettingsConfigAdapter
from tldw_chatbook.Widgets.Console.console_model_popover import ConsoleModelPopover
from tldw_chatbook.Widgets.Console.console_settings_summary import (
    ConsoleSettingsSummary,
)

pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture(autouse=True)
def _reset_default_intent_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep process-global default intent fencing independent per journey."""

    monkeypatch.setattr(defaults_module, "_LATEST_INTENT_GENERATION", None)
    monkeypatch.setattr(defaults_module, "_LATEST_INTENT_FINGERPRINT", None)
    monkeypatch.setattr(defaults_module, "_LATEST_INTENT_LIFECYCLE", None)
    monkeypatch.setattr(defaults_module, "_ACTIVE_INTENT_CALLS", set())
    monkeypatch.setattr(defaults_module, "_PENDING_RETRY_STATE", None)


class _ConsoleFlowHarness(ConsolidatedCSSApp):
    """Mount the shipping Console screen beneath the production stylesheet."""

    def __init__(self, app_instance) -> None:
        super().__init__()
        self.app_instance = app_instance

    async def on_mount(self) -> None:
        run_on_host(self.app_instance, self)
        await self.push_screen(ChatScreen(self.app_instance))


class _ControlledSettingsPersistence:
    """Thread-safe settings persistence with one blocked promotion flush."""

    db = None

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.promotion_context_started = asyncio.Event()
        self.release_promotion_context = threading.Event()
        self.promotion_conversation_id: str | None = None

    @staticmethod
    def _committed_policy(candidate) -> ConsoleLibraryPolicySnapshot:
        return ConsoleLibraryPolicySnapshot(
            auto_retrieve=candidate.auto_retrieve,
            assistant_access=candidate.assistant_access,
            policy_revision=1,
            source="durable",
        )

    def create_conversation(self, **_kwargs):
        raise AssertionError("atomic first persistence must be used")

    def persist_console_conversation_with_policy(self, **kwargs):
        return self._committed_policy(kwargs["policy_candidate"])

    def promote_console_conversation_bundle(self, **kwargs):
        self.promotion_conversation_id = kwargs["conversation_id"]
        return self._committed_policy(kwargs["policy_candidate"])

    def update_conversation_context_policy(self, **kwargs):
        if kwargs["conversation_id"] == self.promotion_conversation_id:
            self._loop.call_soon_threadsafe(self.promotion_context_started.set)
            if not self.release_promotion_context.wait(timeout=10):
                raise AssertionError("promotion context flush was not released")
        raise RuntimeError("controlled context persistence failure")


class _RecordingProviderGateway:
    """Stub only provider I/O while retaining production action routing."""

    def __init__(self) -> None:
        self.selections = []
        self.outage = False

    async def resolve_for_send(self, selection):
        self.selections.append(selection)
        return provider_resolution(base_url="http://127.0.0.1:9099")

    async def stream_chat(self, _resolution, _messages, **_kwargs):
        if self.outage:
            raise RuntimeError("provider outage")
        yield "completed"


def _restore_console_record(app, store, conversation_id: str, record):
    """Reopen one real persisted row through the production hydration seams."""

    persistence = store.persistence
    assert persistence is not None
    hydration = hydrate_console_generation_settings(app.app_config, record)
    resumed_store = ConsoleChatStore(persistence=persistence)
    resumed = resumed_store.restore_persisted_session(
        title="Resumed",
        workspace_id=None,
        persisted_conversation_id=conversation_id,
        all_nodes=[],
        settings=hydration.settings,
        generation_durable_snapshot=hydration.durable_snapshot,
        generation_metadata_status=hydration.metadata_status,
    )
    return resumed_store, resumed


def _console_app(db_path=":memory:"):
    """Build the app; the screen captures a turn only with a file as ``db_path``."""
    app = _build_test_app(
        config_overrides={
            "chat_defaults": {"provider": "llama_cpp", "model": "model-a"},
            "api_settings": {
                "llama_cpp": {
                    "api_url": "http://127.0.0.1:9099",
                    "model": "model-a",
                },
                "vllm": {
                    "api_url": "http://127.0.0.1:9098",
                    "model": "model-b",
                },
            },
        }
    )
    # TASK-33001.5: an untouched chat follows the SAVED defaults, so the seed
    # must be on disk too, not only in the in-memory snapshot.
    persist_seeded_config(
        app, "chat_defaults", "api_settings.llama_cpp", "api_settings.vllm"
    )
    attach_chachanotes_db(app, db_path=db_path)
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "model-a"
    app.providers_models = {
        "llama_cpp": ["model-a"],
        "vllm": ["model-b"],
    }
    return app


def _persisted_console_app(**vllm_settings: object):
    """Build from the sandbox config file the default writer will mutate.

    Args:
        **vllm_settings: Extra keys written into ``[api_settings.vllm]``.
    """

    adapter = SettingsConfigAdapter()
    assert adapter.save_sections(
        {
            "chat_defaults": {
                "provider": "llama_cpp",
                "model": "model-a",
            },
            "api_settings.llama_cpp": {
                "api_url": "http://127.0.0.1:9099",
                "model": "model-a",
            },
            "api_settings.vllm": {
                "api_url": "http://127.0.0.1:9098",
                "model": "vendor/model:b",
                "streaming": True,
                **vllm_settings,
            },
        }
    )
    app = _build_test_app()
    attach_chachanotes_db(app)
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "model-a"
    app.providers_models = {
        "llama_cpp": ["model-a"],
        "vllm": ["vendor/model:b"],
    }
    return app


async def _open_provider_popover(
    console: ChatScreen,
    harness: _ConsoleFlowHarness,
    pilot,
) -> ConsoleModelPopover:
    await console.action_open_console_model_popover()
    await pilot.pause()
    modal = harness.screen
    assert isinstance(modal, ConsoleModelPopover)
    # Readiness, RECENT and catalogs fill in after open (TASK-33004.4).
    await harness.workers.wait_for_complete()
    await pilot.pause()
    return modal


async def _highlight(modal: ConsoleModelPopover, pilot, query: str):
    """Type in Find and return the row Enter would act on."""
    modal.query_one("#console-popover-find", Input).value = query
    await pilot.pause()
    return modal.highlighted_row()


async def _edit_highlighted(
    modal: ConsoleModelPopover, pilot, temperature: str
) -> None:
    """Editing a value edits the highlighted pair's values (TASK-33004.4)."""
    field = modal.query_one("#console-popover-temperature", Input)
    field.focus()
    await pilot.pause()
    field.value = temperature
    await pilot.pause()


async def _choose_streaming(modal: ConsoleModelPopover, pilot, value: bool) -> None:
    """Pick Streaming On or Off with the keyboard (TASK-33004.5: an On/Off
    Select replaced the toggle Button)."""
    streaming = modal.query_one("#console-popover-streaming", Select)
    streaming.focus()
    await pilot.press("enter", "up" if value else "down", "enter")
    await pilot.pause()
    assert streaming.value is value


async def _select_vllm_model(
    modal: ConsoleModelPopover,
    pilot,
    *,
    model: str = "model-b",
    temperature: str = "0.31",
) -> None:
    """Rewritten for TASK-33004.4: Find + the vllm row replace the provider
    Select, the model picker and the (removed) compaction Select."""
    row = await _highlight(modal, pilot, model)
    assert row is not None and (row.provider, row.model) == ("vllm", model)
    await _edit_highlighted(modal, pilot, temperature)


async def _drain_settings_tasks(app) -> None:
    """Wait until the application-lifetime settings owner is quiescent."""

    owner = app.console_settings_durability_owner
    while owner.tasks:
        await asyncio.gather(*tuple(owner.tasks))
        # Gathering already-done tasks may finish inline; let their retirement
        # callbacks remove them from the owner before checking quiescence again.
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.timeout(5, func_only=True)
async def test_settings_task_drain_yields_for_completed_task_retirement() -> None:
    """A done task still awaiting its retirement callback cannot starve the loop."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_settings_durability import (
        ConsoleSettingsDurabilityOwner,
    )

    owner = ConsoleSettingsDurabilityOwner()
    lease = owner.try_acquire()
    assert lease is not None

    async def immediate_work() -> None:
        return None

    task = owner.launch(lease, immediate_work(), name="already-done-settings")
    await asyncio.sleep(0)
    assert task.done() and task in owner.tasks
    try:
        await _drain_settings_tasks(
            SimpleNamespace(console_settings_durability_owner=owner)
        )
        assert owner.tasks == set()
        assert owner.accepting
        next_lease = owner.try_acquire()
        assert next_lease is not None
        next_lease.release()
    finally:
        await owner.close_and_drain()


def _apply_submission(
    store: ConsoleChatStore,
    session_id: str,
    *,
    settings: ConsoleSessionSettings,
    context_policy: ConsoleContextPolicyOverrides,
    submission_id: str,
) -> ConsoleSettingsSubmission:
    return ConsoleSettingsSubmission(
        submission_id=submission_id,
        action=ConsoleSettingsAction.APPLY_TO_CHAT,
        surface=ConsoleSettingsSurface.QUICK_POPOVER,
        origin=store.capture_console_settings_origin(session_id),
        draft=ConsoleSettingsDraftState(
            settings=settings,
            context_policy_overrides=context_policy,
            field_drafts=tuple(
                ConsoleSettingsFieldDraft(
                    name=name,
                    effective_value=getattr(settings, name),
                    profile_override=getattr(settings, name),
                    provenance=ConsoleSettingsFieldProvenance.EXPLICIT,
                    dirty=True,
                )
                for name in sorted(QUICK_MODEL_DEFAULT_FIELDS)
            ),
            model_drafts=(),
            endpoint_draft=None,
        ),
        user_display_name_override=None,
        default_field_mask=frozenset(),
    )


@pytest.mark.parametrize("activation", ("mouse", "keyboard"))
@pytest.mark.asyncio
async def test_apply_closes_and_changes_only_later_send_context(
    activation: str,
    tmp_path,
) -> None:
    """Removing the live commit or modal callback makes this journey fail."""

    app = _console_app(tmp_path / "chat.sqlite")
    notifications: list[str] = []
    app.notify = lambda message, **_kwargs: notifications.append(str(message))
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        console._provider_readiness_app_config = lambda: app.app_config
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        store = console._ensure_console_chat_store()
        session = store.switch_session(store.active_session_id)
        store.replace_session_settings(
            session.id,
            ConsoleSessionSettings(
                provider="llama_cpp",
                model="model-a",
                base_url="http://127.0.0.1:9099",
                temperature=0.8,
            ),
        )
        policy_before = ConsoleContextPolicyOverrides(
            compaction_mode=ContextCompactionMode.ASK,
            trigger_ratio=0.9,
            target_ratio=0.6,
            summary_max_tokens=2_048,
            failure_behavior=CompactionFailureBehavior.OMIT_OLDER_CONTEXT,
            carry_forward_mode=ContextCarryForwardMode.MEMORY_WITH_LATEST_EXCHANGE,
        )
        store.set_session_context_policy_overrides(session.id, policy_before)
        captured_before = await _capture_console_configuration_async(
            console, session.id
        )

        modal = await _open_provider_popover(console, harness, pilot)
        await _select_vllm_model(modal, pilot)
        apply_button = modal.query_one("#console-popover-apply", Button)
        if activation == "mouse":
            await pilot.click(apply_button)
        else:
            apply_button.focus()
            await pilot.press("enter")
        await pilot.pause()

        assert harness.screen is console
        applied = store.session_settings(session.id)
        assert applied is not None
        assert (applied.provider, applied.model, applied.temperature) == (
            "vllm",
            "model-b",
            pytest.approx(0.31),
        )
        # Quick Apply submits the compaction override unchanged (ADR-095).
        assert store.session_context_policy_overrides(session.id) == policy_before
        captured_after = await _capture_console_configuration_async(console, session.id)

        assert (
            captured_before.provider_selection.provider,
            captured_before.provider_selection.explicit_model,
            captured_before.provider_payload_settings["temperature"],
        ) == ("llama_cpp", "model-a", 0.8)
        assert (
            captured_after.provider_selection.provider,
            captured_after.provider_selection.explicit_model,
            captured_after.provider_payload_settings["temperature"],
        ) == ("vllm", "model-b", pytest.approx(0.31))
        assert notifications.count("This chat updated") == 1


@pytest.mark.asyncio
async def test_apply_lifecycle_stages_persists_resumes_and_promotes() -> None:
    """Dropping either durable owner breaks an observable lifecycle assertion."""

    app = _console_app()
    harness = _ConsoleFlowHarness(app)
    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        console._provider_readiness_app_config = lambda: app.app_config
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        assert session_id is not None

        modal = await _open_provider_popover(console, harness, pilot)
        await _select_vllm_model(modal, pilot)
        await pilot.click("#console-popover-apply")
        await pilot.pause()
        await _drain_settings_tasks(app)

        staged = store.switch_session(session_id)
        assert staged.persisted_conversation_id is None
        assert staged.generation_settings_revision > 0
        assert staged.context_policy_revision > 0
        assert staged.generation_durable_snapshot is None
        assert staged.context_policy_durable_revision is None

        conversation_id = store.persist_session_if_needed(session_id)
        assert conversation_id is not None
        persistence = store.persistence
        assert persistence is not None
        generation = persistence.get_conversation_generation_settings(
            conversation_id
        ).snapshot
        policy = persistence.get_conversation_context_policy(conversation_id)
        assert generation is not None
        assert (generation.provider, generation.model, generation.temperature) == (
            "vllm",
            "model-b",
            pytest.approx(0.31),
        )
        # Quick Apply carries the chat's (absent) compaction override as is.
        assert policy.overrides.compaction_mode is None

        conversation = app.chachanotes_db.get_conversation_by_id(conversation_id)
        assert conversation is not None
        hydration = hydrate_console_generation_settings(app.app_config, conversation)
        resumed_store = ConsoleChatStore(persistence=persistence)
        resumed = resumed_store.restore_persisted_session(
            title="Resumed",
            workspace_id=None,
            persisted_conversation_id=conversation_id,
            all_nodes=[],
            settings=hydration.settings,
            generation_durable_snapshot=hydration.durable_snapshot,
            generation_metadata_status=hydration.metadata_status,
        )
        assert resumed.settings is not None
        assert (resumed.settings.provider, resumed.settings.model) == (
            "vllm",
            "model-b",
        )
        assert resumed.context_policy_overrides.compaction_mode is None

        temporary = store.create_session(
            settings=ConsoleSessionSettings(
                provider="llama_cpp",
                model="model-a",
                base_url="http://127.0.0.1:9099",
            ),
            ephemeral=True,
        )
        temporary_policy = ConsoleContextPolicyOverrides(
            compaction_mode=ContextCompactionMode.OFF,
            trigger_ratio=0.88,
            target_ratio=0.55,
        )
        submission = _apply_submission(
            store,
            temporary.id,
            settings=ConsoleSessionSettings(
                provider="vllm",
                model="model-b",
                base_url="http://127.0.0.1:9098",
                temperature=0.27,
                streaming=False,
            ),
            context_policy=temporary_policy,
            submission_id="temporary-apply",
        )
        live_commit = console._commit_console_settings_submission_live(submission)
        console._dispatch_console_settings_submission(
            ConsoleSettingsCommittedSubmission(submission, live_commit)
        )
        await _drain_settings_tasks(app)
        assert temporary.persisted_conversation_id is None
        assert temporary.generation_durable_snapshot is None
        assert temporary.context_policy_durable_revision is None

        promoted_id = store.promote_ephemeral_session(temporary.id)
        assert promoted_id is not None
        promoted_generation = persistence.get_conversation_generation_settings(
            promoted_id
        ).snapshot
        promoted_policy = persistence.get_conversation_context_policy(promoted_id)
        assert promoted_generation is not None
        assert (
            promoted_generation.provider,
            promoted_generation.model,
            promoted_generation.temperature,
            promoted_generation.streaming,
        ) == ("vllm", "model-b", pytest.approx(0.27), False)
        assert promoted_policy.overrides == temporary_policy


@pytest.mark.asyncio
async def test_existing_chat_action_routes_ignore_later_new_chat_default() -> None:
    """Retry, Continue, and both branch routes keep the chat-owned selection.

    Console has no separate Duplicate-chat or Branch-chat session command in the
    shipping action catalog.  The production duplicate-response route is Retry,
    while Regenerate and Edit-and-resend are the two production sibling-branch
    routes.  Exercising those controller entry points closes the same ownership
    boundary without inventing a test-only session constructor.
    """

    app = _console_app()
    harness = _ConsoleFlowHarness(app)
    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        store = console._ensure_console_chat_store()
        source_settings = ConsoleSessionSettings(
            provider="llama_cpp",
            model="source-owned-model",
            base_url="http://127.0.0.1:9099",
            temperature=0.66,
            source="user",
        )
        controller = console._ensure_console_chat_controller()
        source_session = controller.new_session(settings=source_settings)
        gateway = _RecordingProviderGateway()
        controller.provider_gateway = gateway

        # Retry and Continue need what only a real send saves: both rows and
        # their mix-in record.
        gateway.outage = True
        await controller.submit_draft(
            "Keep this chat's provider.", session_id=source_session.id
        )
        gateway.outage = False
        gateway.selections.clear()
        user, failed = store.messages_for_session(source_session.id)[:2]
        assert (user.role, failed.role, failed.status) == (
            ConsoleMessageRole.USER,
            ConsoleMessageRole.ASSISTANT,
            "failed",
        )

        app.app_config["chat_defaults"] = {
            "provider": "vllm",
            "model": "model-b",
        }
        app.app_config["api_settings"]["vllm"]["model_defaults"] = {
            "model-b": {"temperature": 0.23, "streaming": False}
        }
        app.console_new_chat_default_generation += 1

        retry = await controller.retry_message(failed.id)
        continued = await controller.continue_from_message(failed.id)
        continuation_id = store.active_leaf(source_session.id)
        assert continuation_id is not None
        regenerated = await controller.regenerate_message(continuation_id)
        edited = await controller.edit_and_resend_message(
            user.id,
            "Keep this chat's provider after editing.",
        )

        assert all(
            result.accepted for result in (retry, continued, regenerated, edited)
        ), [
            (result.accepted, result.visible_copy)
            for result in (retry, continued, regenerated, edited)
        ]
        assert [
            (selection.provider, selection.explicit_model)
            for selection in gateway.selections
        ] == [("llama_cpp", "source-owned-model")] * 4
        assert store.session_settings(source_session.id) is source_settings
        assert source_session.canonical_settings_baseline is None


@pytest.mark.asyncio
async def test_normal_sync_projects_delayed_first_persist_failure_for_switched_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first-persist failure follows the session when it becomes current."""

    app = _console_app()
    harness = _ConsoleFlowHarness(app)
    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-left-rail")
        store = console._ensure_console_chat_store()
        failed_session = store.switch_session(store.active_session_id)
        store.set_session_context_policy_overrides(
            failed_session.id,
            ConsoleContextPolicyOverrides(
                compaction_mode=ContextCompactionMode.AUTOMATIC,
            ),
        )
        persistence = store.persistence
        assert persistence is not None

        def fail_first_persist_context_write(**_kwargs):
            raise RuntimeError("delayed first-persist context failure")

        monkeypatch.setattr(
            persistence,
            "update_conversation_context_policy",
            fail_first_persist_context_write,
        )
        assert store.persist_session_if_needed(failed_session.id) is not None
        failure = failed_session.settings_persistence_failures[
            ConsoleSettingsComponent.CONTEXT_POLICY
        ]

        clean_session = store.create_session(title="Clean session")
        await console._sync_native_console_chat_ui()
        context_row = console.query_one("#console-context-recovery-row")
        assert context_row.display is False

        await console._session._activate_native_console_session(failed_session.id)
        await _wait_for_production_console_ready(harness, pilot)
        context_retry = console.query_one("#console-retry-context-settings", Button)
        assert context_row.display is True
        assert context_retry.console_settings_session_id == failed_session.id
        assert context_retry.console_settings_revision == failure.revision

        await console._session._activate_native_console_session(clean_session.id)
        await _wait_for_production_console_ready(harness, pilot)
        assert context_row.display is False
        assert context_retry.disabled is True


@pytest.mark.asyncio
async def test_promotion_completion_projects_current_session_recovery_after_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delayed promotion completion projects only the then-current ledger."""

    app = _console_app()
    harness = _ConsoleFlowHarness(app)
    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-left-rail")
        store = console._ensure_console_chat_store()
        clean_session = store.switch_session(store.active_session_id)
        persistence = _ControlledSettingsPersistence(asyncio.get_running_loop())
        store.persistence = persistence
        temporary = store.create_session(title="Temporary", ephemeral=True)
        store.set_session_context_policy_overrides(
            temporary.id,
            ConsoleContextPolicyOverrides(
                compaction_mode=ContextCompactionMode.AUTOMATIC,
            ),
        )

        promotion_task = asyncio.create_task(
            console._session._promote_console_temporary_session()
        )
        try:
            await wait_for_background_signal(
                persistence.promotion_context_started,
                promotion_task,
                what="the delayed temporary-chat promotion context write",
            )

            await console._session._activate_native_console_session(clean_session.id)
            store.set_session_context_policy_overrides(
                clean_session.id,
                ConsoleContextPolicyOverrides(
                    compaction_mode=ContextCompactionMode.AUTOMATIC,
                ),
            )
            assert store.persist_session_if_needed(clean_session.id) is not None
            clean_failure = clean_session.settings_persistence_failures[
                ConsoleSettingsComponent.CONTEXT_POLICY
            ]

            context_row = console.query_one("#console-context-recovery-row")
            assert context_row.display is False

            rail = console.query_one("#console-left-rail", ConsoleLeftRail)
            projected = asyncio.Event()
            projection_sessions: list[str | None] = []
            sync_model_recovery = rail.sync_model_recovery

            def observe_recovery_projection(*, session_id, failures, default_state):
                projection_sessions.append(session_id)
                sync_model_recovery(
                    session_id=session_id,
                    failures=failures,
                    default_state=default_state,
                )
                if (
                    session_id == clean_session.id
                    and ConsoleSettingsComponent.CONTEXT_POLICY in failures
                ):
                    projected.set()

            monkeypatch.setattr(
                rail,
                "sync_model_recovery",
                observe_recovery_projection,
            )
        finally:
            persistence.release_promotion_context.set()

        await await_background_task(
            promotion_task,
            what="the delayed temporary-chat promotion",
        )
        await wait_for_signal(
            projected,
            what="the promotion completion recovery projection",
        )

        promotion_failure = temporary.settings_persistence_failures[
            ConsoleSettingsComponent.CONTEXT_POLICY
        ]
        context_row = console.query_one("#console-context-recovery-row")
        context_retry = console.query_one("#console-retry-context-settings", Button)
        assert temporary.ephemeral is False
        assert promotion_failure.persisted_conversation_id != (
            clean_failure.persisted_conversation_id
        )
        assert store.active_session_id == clean_session.id
        assert context_row.display is True
        assert context_retry.console_settings_session_id == clean_session.id
        assert context_retry.console_settings_revision == clean_failure.revision
        assert projection_sessions
        assert set(projection_sessions) == {clean_session.id}


@pytest.mark.asyncio
async def test_stale_compaction_retry_cannot_replace_newer_full_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed quick write loses ownership when a later policy is applied."""

    app = _console_app()
    harness = _ConsoleFlowHarness(app)
    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        console._provider_readiness_app_config = lambda: app.app_config
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        assert session_id is not None
        original_policy = ConsoleContextPolicyOverrides(
            compaction_mode=ContextCompactionMode.ASK,
            trigger_ratio=0.91,
            target_ratio=0.62,
            summary_max_tokens=3_100,
            failure_behavior=CompactionFailureBehavior.OMIT_OLDER_CONTEXT,
            carry_forward_mode=ContextCarryForwardMode.MEMORY_WITH_LATEST_EXCHANGE,
        )
        store.set_session_context_policy_overrides(session_id, original_policy)
        assert store.persist_session_if_needed(session_id) is not None
        persistence = store.persistence
        assert persistence is not None
        original_writer = persistence.update_conversation_context_policy

        def fail_context_write(**_kwargs):
            raise RuntimeError("PRIVATE_CONTEXT_WRITE_FAILURE")

        monkeypatch.setattr(
            persistence,
            "update_conversation_context_policy",
            fail_context_write,
        )
        modal = await _open_provider_popover(console, harness, pilot)
        await _select_vllm_model(modal, pilot)
        await pilot.click("#console-popover-apply")
        await pilot.pause()
        await _drain_settings_tasks(app)

        session = store.switch_session(session_id)
        failure = session.settings_persistence_failures[
            ConsoleSettingsComponent.CONTEXT_POLICY
        ]
        assert (
            failure.policy_failure_label is ConsoleSettingsPolicyFailureLabel.COMPACTION
        )
        # TASK-33004.4: the quick surface no longer edits compaction, so the
        # failed quick write carries the unchanged policy (ADR-095).
        assert failure.context_policy_overrides == original_policy

        monkeypatch.setattr(
            persistence,
            "update_conversation_context_policy",
            original_writer,
        )
        newer_full_policy = ConsoleContextPolicyOverrides(
            compaction_mode=ContextCompactionMode.OFF,
            trigger_ratio=0.73,
            target_ratio=0.44,
            summary_max_tokens=1_337,
            failure_behavior=CompactionFailureBehavior.STOP_AND_ASK,
            carry_forward_mode=ContextCarryForwardMode.MEMORY_WITH_RECENT_TURNS,
        )
        _session, persisted = store.set_session_context_policy_overrides(
            session_id,
            newer_full_policy,
        )
        assert persisted is True
        assert (
            await store.retry_console_settings_persistence(
                session_id=session_id,
                component=ConsoleSettingsComponent.CONTEXT_POLICY,
                revision=failure.revision,
            )
            is False
        )
        assert store.session_context_policy_overrides(session_id) == newer_full_policy


@pytest.mark.asyncio
async def test_default_actions_persist_exact_scope_and_publish_blank_chat_defaults() -> (
    None
):
    """Profile/global scope drift or missing runtime publication fails here."""

    literal_model = "vendor/model:b"
    app = _persisted_console_app()
    notifications: list[str] = []
    app.notify = lambda message, **_kwargs: notifications.append(str(message))
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(160, 48)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        store = console._ensure_console_chat_store()
        origin_id = store.active_session_id
        assert origin_id is not None
        preexisting = store.create_session(
            settings=ConsoleSessionSettings(
                provider="llama_cpp",
                model="preexisting-model",
                base_url="http://127.0.0.1:9099",
                temperature=0.77,
            )
        )
        store.switch_session(origin_id)

        modal = await _open_provider_popover(console, harness, pilot)
        await _select_vllm_model(
            modal,
            pilot,
            model=literal_model,
            temperature="0.42",
        )
        assert modal.query_one("#console-popover-streaming", Select).value is True
        await _choose_streaming(modal, pilot, False)
        await pilot.click("#console-popover-save-model-default")
        await pilot.pause()
        assert harness.screen is console
        await _drain_settings_tasks(app)

        profile_only_reload = load_settings(force_reload=True)
        profile = profile_only_reload["api_settings"]["vllm"]["model_defaults"][
            literal_model
        ]
        assert profile["temperature"] == pytest.approx(0.42)
        assert profile["streaming"] is False
        assert profile_only_reload["chat_defaults"]["provider"] == "llama_cpp"
        assert profile_only_reload["chat_defaults"]["model"] == "model-a"
        restarted_target = build_target_default_console_session_settings(
            profile_only_reload,
            "vllm",
            literal_model,
        )
        assert restarted_target.temperature == pytest.approx(0.42)
        assert restarted_target.streaming is False

        modal = await _open_provider_popover(console, harness, pilot)
        # PREVIOUS (llama.cpp) is highlighted on open; pick the current pair.
        row = await _highlight(modal, pilot, literal_model)
        assert (row.provider, row.model, row.note) == (
            "vllm",
            literal_model,
            "● CURRENT",
        )
        await _edit_highlighted(modal, pilot, "0.23")
        assert modal.query_one("#console-popover-streaming", Select).value is False
        await _choose_streaming(modal, pilot, True)
        await pilot.press("ctrl+n")
        await pilot.pause()
        assert harness.screen is console
        await _drain_settings_tasks(app)

        assert app.console_default_durability_state.failure_phase is None
        assert app.console_new_chat_default_generation == 1, notifications
        assert app.app_config["chat_defaults"]["provider"] == "vllm"
        assert app.app_config["chat_defaults"]["model"] == literal_model
        assert store.session_settings(preexisting.id) == ConsoleSessionSettings(
            provider="llama_cpp",
            model="preexisting-model",
            base_url="http://127.0.0.1:9099",
            temperature=0.77,
        )

        await console._session._create_native_console_session_from_active_context()
        ordinary_id = store.active_session_id
        assert ordinary_id is not None
        ordinary = store.session_settings(ordinary_id)
        assert ordinary is not None
        assert (
            ordinary.provider,
            ordinary.model,
            ordinary.temperature,
            ordinary.streaming,
        ) == ("vllm", literal_model, pytest.approx(0.23), True)

        await console._session._create_native_console_session_from_active_context(
            ephemeral=True
        )
        temporary_id = store.active_session_id
        assert temporary_id is not None
        temporary = store.switch_session(temporary_id)
        assert temporary.ephemeral is True
        assert temporary.settings is not None
        assert (
            temporary.settings.provider,
            temporary.settings.model,
            temporary.settings.temperature,
        ) == ("vllm", literal_model, pytest.approx(0.23))

        conversations_toggle = console.query_one(
            "#console-rail-section-toggle-conversations", Button
        )
        if console._current_console_rail_state().conversations_open:
            console._toggle_console_rail_section("conversations", next_open=False)
            await pilot.pause()
        conversations_toggle.scroll_visible(animate=False, force=True)
        await pilot.pause()
        assert await pilot.click(conversations_toggle) is True
        await pilot.pause()
        await console._sync_console_legacy_workspace_context_aliases()
        await _wait_for_selector(
            console,
            pilot,
            "#console-new-workspace-conversation",
        )
        workspace_entry = console.query_one(
            "#console-new-workspace-conversation", Button
        )
        workspace_entry.scroll_visible(animate=False, force=True)
        await pilot.pause()
        before_workspace_entry_id = store.active_session_id
        workspace_entry.focus()
        await pilot.press("enter")
        await pilot.pause()
        workspace_id = store.active_session_id
        assert workspace_id is not None
        assert workspace_id != before_workspace_entry_id
        workspace = store.switch_session(workspace_id)
        assert workspace.workspace_id == "workspace-default"
        assert workspace.settings is not None
        assert (workspace.settings.provider, workspace.settings.model) == (
            "vllm",
            literal_model,
        )

        explicit_source = ConsoleSessionSettings(
            provider="llama_cpp",
            model="source-owned-model",
            base_url="http://127.0.0.1:9099",
            temperature=0.66,
            source="user",
        )
        source_session = console._ensure_console_chat_controller().new_session(
            settings=explicit_source,
            canonical_settings_baseline=explicit_source,
        )
        assert store.session_settings(source_session.id) == explicit_source

    rebooted = load_settings(force_reload=True)
    rebooted_blank = blank_console_session_settings(rebooted)
    assert (
        rebooted_blank.provider,
        rebooted_blank.model,
        rebooted_blank.temperature,
        rebooted_blank.streaming,
    ) == ("vllm", literal_model, pytest.approx(0.23), True)
    assert notifications.count("This chat updated") == 2
    assert f"Model profile default saved: vllm/{literal_model}" in notifications
    assert f"Eligible new-chat default saved: vllm/{literal_model}" in notifications


@pytest.mark.parametrize(
    ("provider_max_tokens", "saved_max_tokens"),
    ((8192, 8192), ("", None)),
    ids=("capped", "blank"),
)
@pytest.mark.asyncio
@private_profile_test
async def test_quick_default_actions_write_the_quick_mask_to_the_exact_profile(
    request,
    provider_max_tokens: object,
    saved_max_tokens: int | None,
) -> None:
    """TASK-33004.1 (D3): quick defaults carry Max tokens; blank leaves none.

    Drives the real popover buttons, the ChatScreen coordinator and the real
    default writer against the sandbox config file. Apply to this chat writes
    nothing; each default action writes Temperature, Max tokens and Streaming
    into the exact profile and keeps sibling profiles and unexposed fields.
    """
    from tldw_chatbook.config import get_cli_config_path

    literal_model = "vendor/model:b"
    app = _persisted_console_app(
        max_tokens=provider_max_tokens,
        model_defaults={
            literal_model: {"top_p": 0.5, "unexposed": "kept"},
            "sibling/model": {"temperature": 0.4},
        },
    )
    notifications: list[str] = []
    app.notify = lambda message, **_kwargs: notifications.append(str(message))
    harness = _ConsoleFlowHarness(app)
    config_path = get_cli_config_path()

    def saved_config() -> dict:
        return tomllib.loads(config_path.read_text(encoding="utf-8"))

    def expected_profile(*, temperature: float, streaming: bool) -> dict:
        profile = {
            "top_p": 0.5,
            "unexposed": "kept",
            "temperature": pytest.approx(temperature),
            "streaming": streaming,
        }
        if saved_max_tokens is not None:
            profile["max_tokens"] = saved_max_tokens
        return profile

    async with harness.run_test(size=(160, 48)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        store = console._ensure_console_chat_store()

        modal = await _open_provider_popover(console, harness, pilot)
        await _select_vllm_model(modal, pilot, model=literal_model, temperature="0.42")
        before_apply = config_path.read_bytes()
        await pilot.click("#console-popover-apply")
        await pilot.pause()
        assert harness.screen is console
        await _drain_settings_tasks(app)
        assert config_path.read_bytes() == before_apply
        applied = store.session_settings(store.active_session_id)
        assert applied is not None
        assert (applied.provider, applied.model, applied.max_tokens) == (
            "vllm",
            literal_model,
            saved_max_tokens,
        )

        modal = await _open_provider_popover(console, harness, pilot)
        await _highlight(modal, pilot, literal_model)
        await _choose_streaming(modal, pilot, False)
        save_copy = modal.query_one("#console-popover-save-model-default-copy", Static)
        assert str(save_copy.render()) == "saves Temperature, Max tokens, Streaming"
        await pilot.click("#console-popover-save-model-default")
        await pilot.pause()
        assert harness.screen is console
        await _drain_settings_tasks(app)

        saved = saved_config()
        profiles = saved["api_settings"]["vllm"]["model_defaults"]
        assert profiles[literal_model] == expected_profile(
            temperature=0.42, streaming=False
        )
        assert profiles["sibling/model"] == {"temperature": 0.4}
        assert saved["chat_defaults"]["provider"] == "llama_cpp"

        modal = await _open_provider_popover(console, harness, pilot)
        await _highlight(modal, pilot, literal_model)
        await _edit_highlighted(modal, pilot, "0.23")
        await pilot.click("#console-popover-make-new-chat-default")
        await pilot.pause()
        assert harness.screen is console
        await _drain_settings_tasks(app)

        saved = saved_config()
        profiles = saved["api_settings"]["vllm"]["model_defaults"]
        assert profiles[literal_model] == expected_profile(
            temperature=0.23, streaming=False
        )
        assert profiles["sibling/model"] == {"temperature": 0.4}
        assert saved["chat_defaults"]["provider"] == "vllm"
        assert saved["chat_defaults"]["model"] == literal_model

    assert app.console_default_durability_state.failure_phase is None
    assert f"Model profile default saved: vllm/{literal_model}" in notifications
    assert f"Eligible new-chat default saved: vllm/{literal_model}" in notifications


@pytest.mark.asyncio
@private_profile_test
async def test_quick_save_of_a_stale_blank_max_tokens_keeps_chat_and_profile_in_step(
    request,
) -> None:
    """TASK-33004.1 review: a chat with no cap, whose model profile gained one
    later, saves "no cap" as the model default. The profile override is
    deleted, and the live chat must take the same post-save value, not the
    pre-save profile cap it just deleted (ADR-095: blank profile values let
    lower-precedence defaults apply)."""
    from tldw_chatbook.config import get_cli_config_path

    literal_model = "vendor/model:b"
    app = _persisted_console_app(
        max_tokens="", model_defaults={literal_model: {"top_p": 0.5}}
    )
    harness = _ConsoleFlowHarness(app)
    config_path = get_cli_config_path()

    async with harness.run_test(size=(160, 48)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        store = console._ensure_console_chat_store()

        modal = await _open_provider_popover(console, harness, pilot)
        await _select_vllm_model(modal, pilot, model=literal_model, temperature="0.42")
        await pilot.click("#console-popover-apply")
        await pilot.pause()
        await _drain_settings_tasks(app)
        assert store.session_settings(store.active_session_id).max_tokens is None

        # Settings later gives this model a cap; the chat's blank is now stale.
        assert SettingsConfigAdapter().save_sections(
            {
                "api_settings.vllm": {
                    "model_defaults": {
                        literal_model: {"top_p": 0.5, "max_tokens": 4096}
                    }
                }
            }
        )

        modal = await _open_provider_popover(console, harness, pilot)
        await _highlight(modal, pilot, literal_model)
        await pilot.click("#console-popover-save-model-default")
        await pilot.pause()
        assert harness.screen is console
        await _drain_settings_tasks(app)

        saved = tomllib.loads(config_path.read_text(encoding="utf-8"))
        profile = saved["api_settings"]["vllm"]["model_defaults"][literal_model]
        assert "max_tokens" not in profile
        post_save = build_target_default_console_session_settings(
            load_settings(force_reload=True), "vllm", literal_model
        )
        live = store.session_settings(store.active_session_id)
        assert live.max_tokens == post_save.max_tokens
        assert live.max_tokens is None

    assert app.console_default_durability_state.failure_phase is None


@pytest.mark.asyncio
async def test_default_failures_render_exact_sanitized_recovery_actions() -> None:
    """App-owned failure phase selects the only valid recovery controls."""

    app = _console_app()
    harness = _ConsoleFlowHarness(app)
    intent = ConsoleDefaultMutationIntent(
        generation=7,
        action=ConsoleSettingsAction.MAKE_NEW_CHAT_DEFAULT,
        provider_config_key="vllm",
        literal_model_id="vendor/private:model",
        field_mask=QUICK_MODEL_DEFAULT_FIELDS,
        values={"temperature": 0.22, "max_tokens": 2048, "streaming": True},
        endpoint_patch=ConsoleEndpointPatch(
            value="http://192.168.1.9:8000/v1?api_key=never-render",
            bound_provider_config_key="vllm",
            dirty=True,
            checked=True,
        ),
    )

    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        rail = console.query_one(ConsoleLeftRail)

        app.console_default_durability_state = ConsoleDefaultDurabilityState(
            newest_intent_generation=7,
            recovery_intent=intent,
            failure_phase=ConsoleDefaultSavePhase.BEFORE_REPLACE,
        )
        console._sync_console_settings_recovery_surfaces()
        await pilot.pause()

        copy = str(rail.query_one("#console-default-recovery-copy", Static).renderable)
        assert copy == (
            "Not written to disk · Make default for new chats · "
            "vllm/vendor/private:model · "
            "fields: max_tokens, streaming, temperature · "
            "192.168.1.9:8000 · LAN"
        )
        assert "api_key" not in copy and "never-render" not in copy
        retry = rail.query_one(f"#{CONSOLE_RETRY_DEFAULT_SAVE_ID}", Button)
        discard = rail.query_one(f"#{CONSOLE_DISCARD_DEFAULT_RETRY_ID}", Button)
        refresh = rail.query_one(f"#{CONSOLE_REFRESH_RUNNING_APP_ID}", Button)
        dismiss = rail.query_one(f"#{CONSOLE_DISMISS_DEFAULT_REFRESH_ID}", Button)
        assert retry.display and discard.display
        assert not refresh.display and not dismiss.display
        assert retry.console_default_intent_generation == 7
        assert discard.console_default_intent_generation == 7

        app.console_default_durability_state = ConsoleDefaultDurabilityState(
            newest_intent_generation=7,
            recovery_intent=intent,
            failure_phase=ConsoleDefaultSavePhase.CACHE_PUBLICATION,
        )
        console._sync_console_settings_recovery_surfaces()
        await pilot.pause()

        copy = str(rail.query_one("#console-default-recovery-copy", Static).renderable)
        assert copy.startswith("Saved on disk; running app refresh failed · ")
        assert refresh.display and dismiss.display
        assert not retry.display and not discard.display
        assert refresh.console_default_intent_generation == 7
        assert dismiss.console_default_intent_generation == 7


@pytest.mark.asyncio
async def test_custom_and_unconfigured_selection_stays_literal_and_blocks_default() -> (
    None
):
    """Catalog/config gaps stay visible instead of selecting a fallback."""

    app = _console_app()
    app.app_config.setdefault("api_settings", {})["anthropic"] = {}
    app.providers_models["anthropic"] = []
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        assert session_id is not None
        literal_model = "vendor/missing:custom-model"
        store.replace_session_settings(
            session_id,
            ConsoleSessionSettings(
                provider="anthropic",
                model=literal_model,
                temperature=0.41,
            ),
        )

        modal = await _open_provider_popover(console, harness, pilot)
        # The unconfigured current pair stays literal and marked (TASK-33004.4);
        # nothing substitutes a fallback model.
        current = next(row for row in modal._rows if row.note == "● CURRENT")
        assert (current.provider, current.model) == ("anthropic", literal_model)
        assert all(
            row.model in {None, literal_model}
            for row in modal._rows
            if row.provider == "anthropic"
        )
        row = await _highlight(modal, pilot, literal_model)
        assert row.key == current.key

        await pilot.press("ctrl+n")
        await pilot.pause()
        assert harness.screen is modal
        error = str(modal.query_one("#console-popover-error", Static).render())
        assert error.lower().startswith("unavailable")
        assert store.session_settings(session_id).model == literal_model


def _install_ready_vllm_target(app, *, generation: int = 7):
    from tldw_chatbook.UI.LLM_Management.vllm_connection import (
        VllmActivityEvent,
        VllmConnectionOwner,
        VllmProbeResult,
    )
    from tldw_chatbook.UI.LLM_Management.vllm_setup import (
        VllmConnectionTarget,
        VllmLaunchDraft,
        VllmMode,
        VllmModelSource,
        VllmReadinessState,
    )

    owner = VllmConnectionOwner()
    draft = VllmLaunchDraft(
        mode=VllmMode.EXISTING,
        python_environment="python",
        model_source=VllmModelSource.HUGGING_FACE,
        model_value="",
        existing_server_url="http://127.0.0.1:8000/v1",
    )
    token = None
    for _ in range(generation):
        token = owner.begin(draft, runtime_owner="external")
    assert token is not None
    target = VllmConnectionTarget(
        provider_key="vllm",
        api_url="http://127.0.0.1:8000/v1/chat/completions",
        model_id="chatbook-vllm",
        runtime_owner="external",
        generation=token.generation,
        credential_source="none",
    )
    assert owner.settle(
        token,
        VllmProbeResult(
            token=token,
            state=VllmReadinessState.READY,
            target=target,
            issue=None,
            activity=(VllmActivityEvent("ready", "under_1s"),),
        ),
    )
    app._vllm_connection_owner = owner
    return owner, target


@private_profile_test
@pytest.mark.asyncio
async def test_vllm_console_handoff_replaces_only_active_session_without_config_write(
    request,
    monkeypatch,
    tmp_path,
) -> None:
    """Verified adoption changes only the active session, preserving durable config."""

    from tldw_chatbook import config as config_module
    from tldw_chatbook.UI.Console_Modules import model_switcher
    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmConsoleIntent

    app = _console_app(tmp_path / "chat.sqlite")
    _, target = _install_ready_vllm_target(app)
    app.pending_handoffs.stage(
        HandoffChannel.VLLM_CONSOLE,
        VllmConsoleIntent.from_target(target),
    )

    def forbidden_write(*_args, **_kwargs):
        raise AssertionError("session adoption must not write configuration")

    # TASK-33008.3 moved the detected-server writer (the one Console path that
    # wrote this through chat_screen's own name) to model_switcher; chat_screen
    # no longer imports it. Guard the writer there and at its source.
    for module in (config_module, model_switcher):
        monkeypatch.setattr(module, "save_settings_to_cli_config", forbidden_write)
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        await pilot.pause(0.3)
        settings = console._session._active_console_session_settings()
        assert settings is not None
        assert (settings.provider, settings.model, settings.source) == (
            "vllm",
            "chatbook-vllm",
            "user",
        )
        assert settings.base_url != target.api_url
        session_store = console._ensure_console_chat_store()
        session_id = session_store.active_session_id
        assert session_id is not None
        effective = session_store.effective_session_settings(session_id)
        assert effective is not None
        assert effective.base_url == target.api_url
        assert session_store.ensure_session().has_user_work is True
        assert console._session._active_console_session_settings().provider == "vllm"
        turn = await _capture_console_configuration_async(console, session_id)
        assert turn.provider_selection.base_url == target.api_url
        controller = console._ensure_console_chat_controller()
        controller._turn_context_provider = None
        controller.provider_gateway = _RecordingProviderGateway()
        (
            detached_resolution,
            detached_turn,
        ) = await controller._capture_and_resolve_turn_execution_context(session_id)
        assert detached_resolution.ready is True
        assert detached_turn is not None
        assert detached_turn.provider_selection.base_url == target.api_url
        assert detached_turn.session_settings is not None
        assert detached_turn.session_settings.base_url == target.api_url
        assert controller.provider_gateway.selections[-1].base_url == target.api_url
        assert (
            app.app_config["api_settings"]["vllm"]["api_url"] == "http://127.0.0.1:9098"
        )
        summary = context_spend_for_test(console)._build_console_settings_summary_state()
        assert summary.provider_row == "Provider: vLLM"
        assert summary.model_row == "Model: chatbook-vllm"
        assert "127.0.0.1:8000" in summary.endpoint_row
        # TASK-33008.3 (rewritten on purpose; was "Not ready · endpoint
        # unsaved", blocker endpoint_not_saved). The session-only endpoint is
        # the one the send path uses -- the detached resolution above is ready
        # -- so readiness reads it as configured and no longer blocks the send
        # it allows (ADR-117: Use in Console refreshes in-process readiness;
        # the llama.cpp handoff already read Ready, task-16473).
        assert summary.readiness_label == "Ready · not tested"
        assert summary.readiness.blocker is None
        assert summary.readiness.native_send_supported
        assert not app.pending_handoffs.has_pending(HandoffChannel.VLLM_CONSOLE)


@private_profile_test
@pytest.mark.asyncio
async def test_vllm_console_session_endpoint_never_enters_conversation_metadata(
    request,
) -> None:
    """The verified endpoint stays live-only through persist, message, and reload."""

    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmConsoleIntent

    app = _console_app()
    _, target = _install_ready_vllm_target(app)
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        assert session_id is not None
        conversation_id = store.persist_session_if_needed(session_id)
        assert conversation_id is not None
        before_record = app.chachanotes_db.get_conversation_by_id(conversation_id)
        assert before_record is not None
        assert target.api_url not in str(before_record.get("metadata") or "")

        app.pending_handoffs.stage(
            HandoffChannel.VLLM_CONSOLE,
            VllmConsoleIntent.from_target(target),
        )
        assert console._session.consume_pending_vllm_console_intent() is True
        immediate_record = app.chachanotes_db.get_conversation_by_id(conversation_id)
        assert immediate_record is not None
        immediate_metadata = str(immediate_record.get("metadata") or "")
        assert target.api_url not in immediate_metadata
        immediate_payload = json.loads(immediate_metadata)
        assert "console_session_settings" not in immediate_payload
        assert "base_url" not in immediate_metadata

        message = store.append_message(
            session_id,
            role=ConsoleMessageRole.USER,
            content="Persist after session-only adoption.",
        )
        store.persist_message_if_needed(message.id)
        later_record = app.chachanotes_db.get_conversation_by_id(conversation_id)
        assert later_record is not None
        later_metadata = str(later_record.get("metadata") or "")
        assert target.api_url not in later_metadata

        persistence = store.persistence
        assert persistence is not None
        hydration = hydrate_console_generation_settings(app.app_config, later_record)
        resumed_store = ConsoleChatStore(persistence=persistence)
        resumed = resumed_store.restore_persisted_session(
            title="Resumed",
            workspace_id=None,
            persisted_conversation_id=conversation_id,
            all_nodes=[],
            settings=hydration.settings,
            generation_durable_snapshot=hydration.durable_snapshot,
            generation_metadata_status=hydration.metadata_status,
        )
        assert resumed.settings is not None
        assert (
            resumed.settings.provider,
            resumed.settings.model,
            resumed.settings.base_url,
        ) == (
            "vllm",
            "chatbook-vllm",
            app.app_config["api_settings"]["vllm"]["api_url"],
        )
        assert resumed_store.effective_session_settings(resumed.id) == resumed.settings

        ordinary = replace(
            resumed.settings,
            provider="llama_cpp",
            model="ordinary-llama",
            base_url="http://127.0.0.1:8111/v1/chat/completions",
        )
        resumed_store.replace_session_settings(resumed.id, ordinary)
        ordinary_record = app.chachanotes_db.get_conversation_by_id(conversation_id)
        assert ordinary_record is not None
        ordinary_metadata = str(ordinary_record.get("metadata") or "")
        assert '"provider": "llama_cpp"' in ordinary_metadata
        assert "http://127.0.0.1:8111/v1/chat/completions" in ordinary_metadata


@private_profile_test
@pytest.mark.asyncio
async def test_vllm_console_unsaved_session_first_persistence_excludes_endpoint(
    request,
) -> None:
    """A later first persist and message never serialize the live endpoint."""

    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmConsoleIntent

    app = _console_app()
    _, target = _install_ready_vllm_target(app)
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        assert session_id is not None
        assert store.ensure_session().persisted_conversation_id is None

        app.pending_handoffs.stage(
            HandoffChannel.VLLM_CONSOLE,
            VllmConsoleIntent.from_target(target),
        )
        assert console._session.consume_pending_vllm_console_intent() is True
        assert store.effective_session_settings(session_id).base_url == target.api_url

        conversation_id = store.persist_session_if_needed(session_id)
        assert conversation_id is not None
        first_record = app.chachanotes_db.get_conversation_by_id(conversation_id)
        assert first_record is not None
        first_metadata = str(first_record.get("metadata") or "")
        assert target.api_url not in first_metadata
        assert "base_url" not in first_metadata

        message = store.append_message(
            session_id,
            role=ConsoleMessageRole.USER,
            content="Persist after first-persist handoff.",
        )
        store.persist_message_if_needed(message.id)
        later_record = app.chachanotes_db.get_conversation_by_id(conversation_id)
        assert later_record is not None
        assert target.api_url not in str(later_record.get("metadata") or "")

        app.app_config["api_settings"]["vllm"]["api_url"] = "http://127.0.0.1:9111/v1"
        resumed_store, resumed = _restore_console_record(
            app, store, conversation_id, later_record
        )
        assert resumed.settings is not None
        assert resumed.settings.base_url == "http://127.0.0.1:9111/v1"
        assert resumed_store.session_ephemeral_endpoint_policy(resumed.id) is None


@private_profile_test
@pytest.mark.asyncio
async def test_vllm_console_temporary_promotion_excludes_endpoint_and_reloads_defaults(
    request,
) -> None:
    """Atomic temporary promotion cannot serialize either live endpoint."""

    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmConsoleIntent

    app = _console_app()
    _, target = _install_ready_vllm_target(app)
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        session.ephemeral = True
        app.pending_handoffs.stage(
            HandoffChannel.VLLM_CONSOLE,
            VllmConsoleIntent.from_target(target),
        )
        assert console._session.consume_pending_vllm_console_intent() is True
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="Promote this temporary vLLM chat.",
        )
        assert message.persisted_message_id is None

        conversation_id = store.promote_ephemeral_session(session.id)
        assert conversation_id is not None
        record = app.chachanotes_db.get_conversation_by_id(conversation_id)
        assert record is not None
        metadata = str(record.get("metadata") or "")
        assert target.api_url not in metadata
        assert "http://127.0.0.1:9098" not in metadata
        assert "base_url" not in metadata

        app.app_config["api_settings"]["vllm"]["api_url"] = "http://127.0.0.1:9222/v1"
        resumed_store, resumed = _restore_console_record(
            app, store, conversation_id, record
        )
        assert resumed.settings is not None
        assert resumed.settings.base_url == "http://127.0.0.1:9222/v1"
        assert resumed_store.session_ephemeral_endpoint_policy(resumed.id) is None


@private_profile_test
@pytest.mark.asyncio
async def test_vllm_console_durable_fork_excludes_endpoint_and_keeps_live_policy(
    request,
) -> None:
    """A durable fork transfers live policy without pinning either URL."""

    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmConsoleIntent

    app = _console_app()
    _, target = _install_ready_vllm_target(app)
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        app.pending_handoffs.stage(
            HandoffChannel.VLLM_CONSOLE,
            VllmConsoleIntent.from_target(target),
        )
        assert console._session.consume_pending_vllm_console_intent() is True
        boundary = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="Fork this vLLM chat.",
            persist=True,
        )
        assert session.persisted_conversation_id is not None
        assert boundary.persisted_message_id is not None

        snapshot = store.stage_fork_snapshot(
            store.issue_fork_fence(boundary.id),
            title="Endpoint-free vLLM fork",
            fork_session_id=str(uuid4()),
            fork_conversation_id=str(uuid4()),
            destination_durable=True,
        )
        persistence = store.persistence
        assert persistence is not None
        result = persistence.fork_console_conversation_bundle(
            snapshot=snapshot,
            conversation_kwargs=console._session._fork_conversation_kwargs(snapshot),
            policy_candidate=snapshot.configuration.library_policy,
            project_context_json=encode_project_context_json(
                snapshot.configuration.project_instruction_state
            ),
        )
        assert result is not None
        fork = store.register_fork_snapshot(snapshot, activate=False)
        assert store.effective_session_settings(fork.id).base_url == target.api_url

        record = app.chachanotes_db.get_conversation_by_id(result.conversation_id)
        assert record is not None
        metadata = str(record.get("metadata") or "")
        assert target.api_url not in metadata
        assert "http://127.0.0.1:9098" not in metadata
        assert "base_url" not in metadata

        app.app_config["api_settings"]["vllm"]["api_url"] = "http://127.0.0.1:9333/v1"
        resumed_store, resumed = _restore_console_record(
            app, store, result.conversation_id, record
        )
        assert resumed.settings is not None
        assert resumed.settings.base_url == "http://127.0.0.1:9333/v1"
        assert resumed_store.session_ephemeral_endpoint_policy(resumed.id) is None


@private_profile_test
@pytest.mark.asyncio
async def test_vllm_console_handoff_rolls_back_after_post_mutation_sync_failure(
    request,
    monkeypatch,
) -> None:
    """A sync exception after store mutation must restore every active projection."""

    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmConsoleIntent

    app = _console_app()
    _, target = _install_ready_vllm_target(app)
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        session_store = console._ensure_console_chat_store()
        before = console._session._active_console_session_settings()
        session_id = session_store.active_session_id
        assert before is not None and session_id is not None
        session = session_store.ensure_session()
        assert session.id == session_id
        assert session.has_user_work is False
        conversation_id = session_store.persist_session_if_needed(session_id)
        assert conversation_id is not None
        durable_before = app.chachanotes_db.get_conversation_by_id(conversation_id)
        assert durable_before is not None
        metadata_before = durable_before.get("metadata")
        controller = console._ensure_console_chat_controller()
        controller_before = (
            controller.provider,
            controller.model,
            controller.base_url,
        )
        summary_widget = console.query_one(
            "#console-settings-summary",
            ConsoleSettingsSummary,
        )
        original_sync = console._sync_console_settings_summary
        calls = 0

        def sync_then_raise_once() -> None:
            nonlocal calls
            calls += 1
            original_sync()
            if calls == 1:
                raise RuntimeError("controlled post-mutation sync failure")

        monkeypatch.setattr(
            console, "_sync_console_settings_summary", sync_then_raise_once
        )
        app.pending_handoffs.stage(
            HandoffChannel.VLLM_CONSOLE,
            VllmConsoleIntent.from_target(target),
        )

        assert console._session.consume_pending_vllm_console_intent() is False
        assert session_store.active_session_id == session_id
        assert session_store.session_settings(session_id) == before
        assert session.has_user_work is False
        assert (
            controller.provider,
            controller.model,
            controller.base_url,
        ) == controller_before
        assert summary_widget.state == context_spend_for_test(console)._build_console_settings_summary_state()
        durable_after = app.chachanotes_db.get_conversation_by_id(conversation_id)
        assert durable_after is not None
        assert durable_after.get("metadata") == metadata_before
        assert target.api_url not in str(durable_after.get("metadata") or "")
        assert app.pending_handoffs.has_pending(HandoffChannel.VLLM_CONSOLE)

        monkeypatch.setattr(console, "_sync_console_settings_summary", original_sync)
        assert console._session.consume_pending_vllm_console_intent() is True
        assert not app.pending_handoffs.has_pending(HandoffChannel.VLLM_CONSOLE)


@private_profile_test
@pytest.mark.asyncio
async def test_vllm_console_handoff_blocks_endpoint_when_durable_rollback_fails(
    request,
    monkeypatch,
) -> None:
    """A failed compensation is disclosed and cannot leave a sendable endpoint."""

    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmConsoleIntent

    app = _console_app()
    notifications: list[tuple[str, str | None]] = []
    app.notify = lambda message, **kwargs: notifications.append(
        (str(message), kwargs.get("severity"))
    )
    _, target = _install_ready_vllm_target(app)
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        session_store = console._ensure_console_chat_store()
        session_id = session_store.active_session_id
        assert session_id is not None
        conversation_id = session_store.persist_session_if_needed(session_id)
        assert conversation_id is not None
        persistence = session_store.persistence
        assert persistence is not None

        def fail_durable_restore(*_args, **_kwargs):
            raise RuntimeError("controlled durable compensation failure")

        monkeypatch.setattr(
            persistence,
            "rollback_console_session_endpoint_adoption",
            fail_durable_restore,
        )
        original_sync = console._sync_console_settings_summary
        calls = 0

        def sync_then_raise_once() -> None:
            nonlocal calls
            calls += 1
            original_sync()
            if calls == 1:
                raise RuntimeError("controlled post-mutation sync failure")

        monkeypatch.setattr(
            console, "_sync_console_settings_summary", sync_then_raise_once
        )
        app.pending_handoffs.stage(
            HandoffChannel.VLLM_CONSOLE,
            VllmConsoleIntent.from_target(target),
        )

        assert console._session.consume_pending_vllm_console_intent() is False
        raw = session_store.session_settings(session_id)
        effective = session_store.effective_session_settings(session_id)
        assert raw is not None and effective is not None
        assert raw.base_url != target.api_url
        assert effective.base_url is None
        controller = console._ensure_console_chat_controller()
        controller._turn_context_provider = None
        detached = controller.resolve_turn_configuration_snapshot(session_id)
        assert detached.provider_selection.base_url is None
        assert detached.session_settings is not None
        assert detached.session_settings.base_url is None
        durable = app.chachanotes_db.get_conversation_by_id(conversation_id)
        assert durable is not None
        assert target.api_url not in str(durable.get("metadata") or "")
        assert any(
            severity == "error" and "blocked" in message.lower()
            for message, severity in notifications
        )
        assert app.pending_handoffs.has_pending(HandoffChannel.VLLM_CONSOLE)


@private_profile_test
@pytest.mark.asyncio
async def test_vllm_console_real_metadata_conflict_blocks_detached_send(
    request,
    monkeypatch,
) -> None:
    """A concurrent SQLite winner survives while the adopted session fails closed."""

    from tldw_chatbook.Chat.console_session_endpoint_policy import (
        ConsoleEndpointPolicyState,
    )
    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmConsoleIntent

    app = _console_app()
    _, target = _install_ready_vllm_target(app)
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(120, 42)) as pilot:
        console = await _wait_for_production_console_ready(harness, pilot)
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        # Drain real startup retries before staging a deliberately failed handoff.
        pending = []
        for timer in tuple(console._timers):
            scheduled = getattr(getattr(timer, "_callback", None), "args", ())
            scheduled_callback = scheduled[0] if scheduled else None
            if (
                getattr(scheduled_callback, "__self__", None) is console._session
                and getattr(scheduled_callback, "__func__", None)
                is type(console._session).consume_pending_vllm_console_intent
                and timer._task is not None
            ):
                pending.append(timer._task)
        for task in pending:
            await asyncio.wait_for(asyncio.shield(task), 10)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        conversation_id = store.persist_session_if_needed(session.id)
        assert conversation_id is not None
        winner_metadata = json.dumps(
            {"concurrent_owner": {"revision": 1, "value": "winner"}},
            sort_keys=True,
        )
        original_sync = console._sync_console_settings_summary
        conflicted = False

        def concurrent_write_then_raise() -> None:
            nonlocal conflicted
            original_sync()
            if conflicted:
                return
            conflicted = True
            current = app.chachanotes_db.get_conversation_by_id(conversation_id)
            assert current is not None
            assert app.chachanotes_db.update_conversation(
                conversation_id,
                {"metadata": winner_metadata},
                expected_version=current["version"],
            )
            raise RuntimeError("controlled post-adoption conflict")

        monkeypatch.setattr(
            console,
            "_sync_console_settings_summary",
            concurrent_write_then_raise,
        )
        app.pending_handoffs.stage(
            HandoffChannel.VLLM_CONSOLE,
            VllmConsoleIntent.from_target(target),
        )

        assert console._session.consume_pending_vllm_console_intent() is False
        durable = app.chachanotes_db.get_conversation_by_id(conversation_id)
        assert durable is not None
        assert durable.get("metadata") == winner_metadata
        policy = store.session_ephemeral_endpoint_policy(session.id)
        assert policy is not None and policy.state.value == "blocked"

        controller = console._ensure_console_chat_controller()
        controller._turn_context_provider = None
        calls: list[dict[str, object]] = []

        def fake_chat_api_call(**kwargs: object) -> dict[str, object]:
            calls.append(dict(kwargs))
            return {"choices": [{"message": {"content": "misrouted"}}]}

        gateway = ConsoleProviderGateway(
            config_provider=lambda: app.app_config,
            environ={},
            chat_api_call_fn=fake_chat_api_call,
        )
        controller.provider_gateway = gateway
        try:
            assert (
                store.session_ephemeral_endpoint_policy(session.id).state
                is ConsoleEndpointPolicyState.BLOCKED
            )
            detached = controller.resolve_turn_configuration_snapshot(session.id)
            assert (
                detached.provider_selection.configured_endpoint_fallback_allowed
                is False
            )
            resolution = await gateway.resolve_for_send(detached.provider_selection)
            assert resolution.ready is False
            assert (
                store.session_ephemeral_endpoint_policy(session.id).state
                is ConsoleEndpointPolicyState.BLOCKED
            )
            result = await controller.submit_draft(
                "Must never reach the configured vLLM endpoint.",
                session_id=session.id,
            )
            assert result.accepted is False
            assert calls == []
            assert all(
                message.content != "misrouted"
                for message in store.all_messages_for_session(session.id)
            )
        finally:
            await gateway.aclose()


@private_profile_test
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing_sync",
    ("_sync_console_chat_core_state", "_sync_console_settings_summary"),
)
async def test_vllm_console_handoff_restores_projections_when_rollback_sync_fails(
    request,
    monkeypatch,
    failing_sync,
) -> None:
    """Released retries must not leave any forward vLLM projection visible."""

    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmConsoleIntent

    app = _console_app()
    _, target = _install_ready_vllm_target(app)
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        session_store = console._ensure_console_chat_store()
        before = console._session._active_console_session_settings()
        session_id = session_store.active_session_id
        assert before is not None and session_id is not None
        controller = console._ensure_console_chat_controller()
        controller_before = (
            controller.provider,
            controller.model,
            controller.base_url,
        )
        summary_widget = console.query_one(
            "#console-settings-summary",
            ConsoleSettingsSummary,
        )
        summary_before = summary_widget.state
        original_sync = getattr(console, failing_sync)
        calls = 0
        pending_phase = None
        entered = []
        failed_phases = []
        original_adopt = session_store.adopt_session_ephemeral_endpoint
        original_rollback = session_store.rollback_session_ephemeral_endpoint_adoption

        def adopt_endpoint(*args, **kwargs):
            nonlocal pending_phase
            receipt = original_adopt(*args, **kwargs)
            entered.append(session_store.effective_session_settings(session_id))
            pending_phase = "forward"
            return receipt

        def rollback_endpoint(*args, **kwargs):
            nonlocal pending_phase
            outcome = original_rollback(*args, **kwargs)
            assert outcome.value == "restored"
            pending_phase = "rollback"
            return outcome

        monkeypatch.setattr(
            session_store, "adopt_session_ephemeral_endpoint", adopt_endpoint
        )
        monkeypatch.setattr(
            session_store,
            "rollback_session_ephemeral_endpoint_adoption",
            rollback_endpoint,
        )

        def apply_forward_then_fail_rollback():
            nonlocal calls, pending_phase
            if pending_phase is None:
                return original_sync()
            failed_phases.append(pending_phase)
            pending_phase = None
            calls += 1
            if calls == 1:
                original_sync()
            raise RuntimeError("controlled forward and rollback sync failure")

        monkeypatch.setattr(console, failing_sync, apply_forward_then_fail_rollback)
        app.pending_handoffs.stage(
            HandoffChannel.VLLM_CONSOLE,
            VllmConsoleIntent.from_target(target),
        )

        assert console._session.consume_pending_vllm_console_intent() is False
        monkeypatch.setattr(console, failing_sync, original_sync)
        assert calls == 2
        assert failed_phases == ["forward", "rollback"]
        assert len(entered) == 1
        assert (entered[0].provider, entered[0].model, entered[0].base_url) == (
            "vllm",
            target.model_id,
            target.api_url,
        )
        assert session_store.session_settings(session_id) == before
        assert (
            controller.provider,
            controller.model,
            controller.base_url,
        ) == controller_before
        assert summary_widget.state == summary_before
        assert app.pending_handoffs.has_pending(HandoffChannel.VLLM_CONSOLE)
        assert console._session.consume_pending_vllm_console_intent() is True
        assert not app.pending_handoffs.has_pending(HandoffChannel.VLLM_CONSOLE)


@private_profile_test
@pytest.mark.asyncio
async def test_vllm_console_handoff_releases_stale_and_failed_claims_for_replay(
    request,
) -> None:
    """Dropping the claim on a stale owner or failed replace loses user intent."""

    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmConsoleIntent

    app = _console_app()
    owner, target = _install_ready_vllm_target(app)
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        before = console._session._active_console_session_settings()
        assert before is not None
        session_store = console._ensure_console_chat_store()

        intent = VllmConsoleIntent.from_target(target)
        app.pending_handoffs.stage(HandoffChannel.VLLM_CONSOLE, intent)
        owner.invalidate("target_changed")
        assert console._session.consume_pending_vllm_console_intent() is False
        assert app.pending_handoffs.has_pending(HandoffChannel.VLLM_CONSOLE)
        assert console._session._active_console_session_settings() == before

        _, fresh_target = _install_ready_vllm_target(app)
        app.pending_handoffs.stage(
            HandoffChannel.VLLM_CONSOLE,
            VllmConsoleIntent.from_target(fresh_target),
        )
        original_adopt = session_store.adopt_session_ephemeral_endpoint
        session_store.adopt_session_ephemeral_endpoint = lambda *_args, **_kwargs: (
            _ for _ in ()
        ).throw(RuntimeError("replace failed"))
        assert console._session.consume_pending_vllm_console_intent() is False
        assert app.pending_handoffs.has_pending(HandoffChannel.VLLM_CONSOLE)
        session_store.adopt_session_ephemeral_endpoint = original_adopt
        assert console._session.consume_pending_vllm_console_intent() is True
        assert not app.pending_handoffs.has_pending(HandoffChannel.VLLM_CONSOLE)

        rollback_settings = replace(
            console._session._active_console_session_settings(),
            provider="llama_cpp",
            model="model-a",
            base_url="http://127.0.0.1:9099",
        )
        console._session._replace_active_console_session_settings(rollback_settings)
        origin_id = session_store.active_session_id
        assert origin_id is not None
        app.pending_handoffs.stage(
            HandoffChannel.VLLM_CONSOLE,
            VllmConsoleIntent.from_target(fresh_target),
        )

        def replace_then_switch(session_id, **kwargs):
            receipt = original_adopt(session_id, **kwargs)
            session_store.create_session(settings=rollback_settings)
            return receipt

        session_store.adopt_session_ephemeral_endpoint = replace_then_switch
        assert console._session.consume_pending_vllm_console_intent() is False
        assert session_store.session_settings(origin_id) == rollback_settings
        assert session_store.active_session_id != origin_id
        assert app.pending_handoffs.has_pending(HandoffChannel.VLLM_CONSOLE)
        session_store.adopt_session_ephemeral_endpoint = original_adopt
        app.pending_handoffs.clear_pending(HandoffChannel.VLLM_CONSOLE)

    app.pending_handoffs.stage(
        HandoffChannel.VLLM_CONSOLE,
        VllmConsoleIntent.from_target(fresh_target),
    )
    assert console._session.consume_pending_vllm_console_intent() is False
    assert app.pending_handoffs.has_pending(HandoffChannel.VLLM_CONSOLE)


@private_profile_test
@pytest.mark.asyncio
@pytest.mark.parametrize("release_failure", ("false", "exception"))
async def test_vllm_console_failed_release_survives_for_later_readoption(
    request,
    monkeypatch,
    release_failure,
) -> None:
    """Console cannot strand the only exact claim when release itself fails."""

    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmConsoleIntent

    app = _console_app()
    _owner, target = _install_ready_vllm_target(app)
    harness = _ConsoleFlowHarness(app)

    async with harness.run_test(size=(120, 42)) as pilot:
        console = harness.screen_stack[-1]
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-summary")
        session_store = console._ensure_console_chat_store()
        real_adopt = session_store.adopt_session_ephemeral_endpoint
        real_release = app.pending_handoffs.release

        def fail_adoption(*_args, **_kwargs):
            raise RuntimeError("controlled adoption failure")

        def fail_release(_claim):
            if release_failure == "exception":
                raise RuntimeError("controlled release failure")
            return False

        monkeypatch.setattr(
            session_store,
            "adopt_session_ephemeral_endpoint",
            fail_adoption,
        )
        monkeypatch.setattr(app.pending_handoffs, "release", fail_release)
        revision = app.pending_handoffs.stage(
            HandoffChannel.VLLM_CONSOLE,
            VllmConsoleIntent.from_target(target),
        )

        assert console._session.consume_pending_vllm_console_intent() is False
        assert not app.pending_handoffs.has_pending(HandoffChannel.VLLM_CONSOLE)
        recovery = app.pending_handoffs.release_recovery(HandoffChannel.VLLM_CONSOLE)
        assert recovery is not None
        assert recovery.revision == revision
        assert recovery.last_failure == release_failure

        monkeypatch.setattr(
            session_store,
            "adopt_session_ephemeral_endpoint",
            real_adopt,
        )
        monkeypatch.setattr(app.pending_handoffs, "release", real_release)
        assert console._session.consume_pending_vllm_console_intent() is True
        assert (
            app.pending_handoffs.release_recovery(HandoffChannel.VLLM_CONSOLE) is None
        )
        assert not app.pending_handoffs.has_pending(HandoffChannel.VLLM_CONSOLE)
        session_id = session_store.active_session_id
        assert session_id is not None
        effective = session_store.effective_session_settings(session_id)
        assert effective is not None
        assert effective.provider == "vllm"
        assert effective.model == target.model_id
        assert effective.base_url == target.api_url


class _SettingsFlowHarness(ConsolidatedCSSApp):
    def __init__(self, app_instance) -> None:
        super().__init__()
        self.app_instance = app_instance

    async def on_mount(self) -> None:
        screen = SettingsScreen(self.app_instance)
        screen.apply_navigation_context(
            {"category": SettingsCategoryId.PROVIDERS_MODELS.value}
        )
        await self.push_screen(screen)


@pytest.mark.asyncio
async def test_vllm_default_handoff_stages_settings_and_revert_is_byte_identical() -> (
    None
):
    """Prefill must remain a draft until ordinary Settings Save is chosen."""

    from tldw_chatbook.config import get_cli_config_path
    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmDefaultIntent

    app = _console_app()
    _, target = _install_ready_vllm_target(app)
    config_path = get_cli_config_path()
    before = config_path.read_bytes()
    app.pending_handoffs.stage(
        HandoffChannel.VLLM_DEFAULT,
        VllmDefaultIntent.from_target(target),
    )
    harness = _SettingsFlowHarness(app)

    async with harness.run_test(size=(180, 50)) as pilot:
        screen = harness.screen_stack[-1]
        assert isinstance(screen, SettingsScreen)
        await _wait_for_selector(screen, pilot, "#settings-provider-save-result")
        await pilot.pause(0.2)
        draft = screen._provider_draft()
        assert draft is not None
        assert draft.values["provider"] == "vllm"
        assert draft.values["model"] == "chatbook-vllm"
        assert draft.values["endpoint"] == "http://127.0.0.1:8000/v1/chat/completions"
        assert screen.query_one("#settings-model-value", Input).value == (
            "chatbook-vllm"
        )
        assert screen.query_one("#settings-provider-endpoint-value", Input).value == (
            "http://127.0.0.1:8000/v1/chat/completions"
        )
        review_copy = str(
            screen.query_one("#settings-provider-save-result", Static).renderable
        )
        assert "Saved endpoint:" in review_copy
        assert "Selected endpoint:" in review_copy
        assert config_path.read_bytes() == before
        assert not app.pending_handoffs.has_pending(HandoffChannel.VLLM_DEFAULT)

        PROVIDERS_MODELS_PANEL.discard(screen)  # r's discard, after its confirm
        await pilot.pause()
        assert screen._provider_draft() is None
        assert config_path.read_bytes() == before

    assert config_path.read_bytes() == before


@pytest.mark.asyncio
async def test_vllm_default_handoff_persists_only_through_ordinary_settings_save() -> (
    None
):
    """The handoff prefill itself stays unsaved; the existing Save owns durability."""

    from tldw_chatbook.config import get_cli_config_path
    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmDefaultIntent

    app = _console_app()
    _, target = _install_ready_vllm_target(app)
    config_path = get_cli_config_path()
    before = config_path.read_bytes()
    app.pending_handoffs.stage(
        HandoffChannel.VLLM_DEFAULT,
        VllmDefaultIntent.from_target(target),
    )
    harness = _SettingsFlowHarness(app)

    async with harness.run_test(size=(180, 50)) as pilot:
        screen = harness.screen_stack[-1]
        assert isinstance(screen, SettingsScreen)
        await _wait_for_selector(screen, pilot, "#settings-provider-save-result")
        await pilot.pause(0.2)
        assert config_path.read_bytes() == before
        assert screen.query_one("#settings-save-category", Button).disabled is False

        await pilot.click("#settings-save-category")
        await pilot.pause()

    saved = tomllib.loads(config_path.read_text(encoding="utf-8"))
    assert config_path.read_bytes() != before
    assert saved["chat_defaults"]["provider"] == "vllm"
    assert saved["chat_defaults"]["model"] == "chatbook-vllm"
    assert (
        saved["api_settings"]["vllm"]["api_url"]
        == "http://127.0.0.1:8000/v1/chat/completions"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("shortcut", ("s", "r", "t"))
async def test_vllm_default_shortcuts_are_fenced_until_late_ack_rollback(
    monkeypatch,
    shortcut,
) -> None:
    """Queued Settings bindings cannot commit or mutate a staged handoff."""

    from tldw_chatbook.config import get_cli_config_path
    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmDefaultIntent

    app = _console_app()
    owner, target = _install_ready_vllm_target(app)
    config_path = get_cli_config_path()
    config_before = config_path.read_bytes()
    harness = _SettingsFlowHarness(app)

    async with harness.run_test(size=(180, 50)) as pilot:
        screen = harness.screen_stack[-1]
        assert isinstance(screen, SettingsScreen)
        await _wait_for_selector(screen, pilot, "#settings-provider-save-result")
        screen._provider_test_result = "Earlier provider test result."
        screen._update_provider_test_result()
        monkeypatch.setattr(
            screen,
            "_provider_readiness_test_report",
            lambda: ("Staged provider test ran.", "Staged provider test ran.", False),
        )
        deferred: list[tuple[object, tuple[object, ...]]] = []
        original_call_after_refresh = screen.call_after_refresh
        monkeypatch.setattr(
            screen,
            "call_after_refresh",
            lambda callback, *args: deferred.append((callback, args)),
        )
        app.pending_handoffs.stage(
            HandoffChannel.VLLM_DEFAULT,
            VllmDefaultIntent.from_target(target),
        )

        assert screen._consume_pending_vllm_default_intent() is True
        assert len(deferred) == 1
        monkeypatch.setattr(screen, "call_after_refresh", original_call_after_refresh)
        screen.query_one("#settings-category-providers-models", Button).focus()
        await pilot.press(shortcut)
        await pilot.pause()

        assert config_path.read_bytes() == config_before

        assert harness.screen is screen
        assert screen._provider_test_result != "Staged provider test ran."
        assert screen._vllm_default_claim is not None

        owner.invalidate("controlled_late_ack_failure")
        callback, args = deferred[0]
        callback(*args)
        await pilot.pause()
        assert config_path.read_bytes() == config_before
        assert screen._provider_draft() is None
        assert app.pending_handoffs.has_pending(HandoffChannel.VLLM_DEFAULT)


@pytest.mark.asyncio
async def test_vllm_default_handoff_stale_target_rolls_back_and_replays() -> None:
    """A stale owner must leave both the draft and exact handoff retryable."""

    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmDefaultIntent

    app = _console_app()
    owner, target = _install_ready_vllm_target(app)
    app.pending_handoffs.stage(
        HandoffChannel.VLLM_DEFAULT,
        VllmDefaultIntent.from_target(target),
    )
    owner.invalidate("target_changed")
    harness = _SettingsFlowHarness(app)

    async with harness.run_test(size=(180, 50)) as pilot:
        screen = harness.screen_stack[-1]
        assert isinstance(screen, SettingsScreen)
        await _wait_for_selector(screen, pilot, "#settings-provider-save-result")
        await pilot.pause(0.2)
        assert screen._provider_draft() is None
        assert app.pending_handoffs.has_pending(HandoffChannel.VLLM_DEFAULT)


@pytest.mark.asyncio
async def test_vllm_default_late_ack_failure_restores_complete_provider_presentation() -> (
    None
):
    """Late compensation restores authoritative draft and every staged widget."""

    from tldw_chatbook.Chat.provider_test_evidence import (
        ProviderProbeResult,
        provider_connection_evidence,
    )
    from tldw_chatbook.config import get_cli_config_path
    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmDefaultIntent

    app = _console_app()
    owner, target = _install_ready_vllm_target(app)
    config_path = get_cli_config_path()
    config_before = config_path.read_bytes()
    harness = _SettingsFlowHarness(app)

    async with harness.run_test(size=(180, 50)) as pilot:
        screen = harness.screen_stack[-1]
        assert isinstance(screen, SettingsScreen)
        await _wait_for_selector(screen, pilot, "#settings-provider-save-result")

        screen.query_one("#settings-model-value", Input).value = "dirty-model"
        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        endpoint.value = "http://127.0.0.1:7777/v1/chat/completions"
        screen.query_one(
            "#settings-provider-credential-env-var", Input
        ).value = "DIRTY_LLAMA_KEY"
        screen.query_one("#settings-provider-api-key", Input).value = "dirty-secret"
        screen.query_one("#settings-model-profile-temperature", Input).value = "0.42"
        await pilot.pause(0.2)
        screen._provider_save_result = "Earlier provider result."
        screen._set_static_text(
            "#settings-provider-save-result", screen._provider_save_result
        )
        screen._provider_test_result = "Earlier provider test result."
        screen._update_provider_test_result()
        identity = screen._provider_current_draft_identity()
        assert identity is not None
        evidence_store = screen._provider_test_evidence_store
        evidence_token = evidence_store.begin(identity)
        assert evidence_store.settle(
            evidence_token,
            ProviderProbeResult(endpoint="reachable", model_ids=("dirty-model",)),
        )
        # TASK-33007.2: a real probe settles through this refresh, which also
        # re-says the Key check row's verdict from the settled evidence.
        screen._update_provider_test_result()
        screen._model_discovery_status = "Earlier discovery result."
        screen._model_discovery_selected_model_ids = {"earlier-discovered-model"}
        screen._refresh_model_discovery_widgets()

        draft_before = copy.deepcopy(screen._provider_draft())
        assert draft_before is not None and draft_before.is_dirty
        draft_generation_before = screen._provider_draft_generation
        discovery_before = (
            screen._model_discovery_status,
            screen._model_discovery_models,
            set(screen._model_discovery_selected_model_ids),
        )
        suppression_before = (
            tuple(screen._provider_endpoint_suppress_queue),
            tuple(screen._provider_credential_env_var_suppress_queue),
            tuple(screen._provider_api_key_suppress_queue),
        )

        def presentation() -> dict[str, object]:
            provider = screen.query_one("#settings-provider-value", Select)
            manual = screen.query_one("#settings-provider-manual-value", Input)
            model = screen.query_one("#settings-model-value", Input)
            endpoint_widget = screen.query_one(
                "#settings-provider-endpoint-value", Input
            )
            credential = screen.query_one(
                "#settings-provider-credential-env-var", Input
            )
            api_key = screen.query_one("#settings-provider-api-key", Input)
            temperature = screen.query_one("#settings-model-profile-temperature", Input)
            # TASK-33007.2, rewritten on purpose: the readiness block's
            # Endpoint row (settings-provider-endpoint) is gone; each Connect
            # row's Source word and help line take its facts, and
            # settings-provider-readiness is the Key check verdict.
            # TASK-33007.4, extended on purpose (R15): the Applies-to row
            # names the pair the open chat will use; the endpoint-key row
            # moved into the Inspector's config-key disclosure, same id.
            # TASK-33007.5, extended on purpose (R15): Model defaults rows say
            # their Source word and what a blank inherits; the
            # generation-support id is now the opened Sampling list.
            dynamic_static_ids = (
                "settings-model-applies-to",
                "settings-model-profile-temperature-source",
                "settings-model-profile-temperature-help",
                "settings-provider-readiness",
                "settings-provider-inspector-readiness",
                "settings-provider-source",
                "settings-model-source",
                "settings-provider-endpoint-key",
                "settings-provider-search-status",
                "settings-provider-key-status",
                "settings-provider-api-key-help",
                "settings-provider-env-var-source",
                "settings-provider-endpoint-source",
                "settings-provider-endpoint-help",
                "settings-provider-generation-support",
                "settings-provider-api-mode-guidance",
                "settings-provider-credential-guidance",
                "settings-hosted-provider-guidance",
            )
            control = screen.query_one("#settings-provider-search", Input)
            # TASK-33007.3, extended on purpose (R15): the Default model is a
            # picker over the hidden #settings-model-value adapter; what it
            # shows and holds is restored with the adapter.
            picker = screen.query_one("#settings-model-picker")
            picker_field = picker.query_one("#model-search-picker-input", Input)
            return {
                "provider": (provider.value, provider.disabled),
                "provider_control": (control.value, control.disabled),
                "model_picker": (picker_field.value, picker.value, picker.disabled),
                "manual": (manual.value, manual.placeholder, manual.disabled),
                "model": (model.value, model.placeholder, model.disabled),
                "endpoint": (
                    endpoint_widget.value,
                    endpoint_widget.placeholder,
                    endpoint_widget.disabled,
                ),
                "credential": (
                    credential.value,
                    credential.placeholder,
                    credential.disabled,
                ),
                "api_key": (api_key.value, api_key.placeholder, api_key.disabled),
                "temperature": (
                    temperature.value,
                    temperature.placeholder,
                    temperature.disabled,
                ),
                "save_result": str(
                    screen.query_one(
                        "#settings-provider-save-result", Static
                    ).renderable
                ),
                "test_result": str(
                    screen.query_one(
                        "#settings-provider-test-result", Static
                    ).renderable
                ),
                "discovery_result": str(
                    screen.query_one(
                        "#settings-model-discovery-status", Static
                    ).renderable
                ),
                "draft_status": str(
                    screen.query_one(
                        "#settings-selected-category-draft-status", Static
                    ).renderable
                ),
                "dynamic_rows": tuple(
                    (
                        widget_id,
                        str(screen.query_one(f"#{widget_id}", Static).renderable),
                    )
                    for widget_id in dynamic_static_ids
                ),
                "disclosure_titles": tuple(
                    str(screen.query_one(selector, Collapsible).title)
                    for selector in (
                        "#settings-generation-defaults",
                        "#settings-model-sampling",
                    )
                ),
                "save": screen.query_one("#settings-save-category", Button).disabled,
                "revert": screen.query_one(
                    "#settings-revert-category", Button
                ).disabled,
            }

        presentation_before = presentation()
        app.pending_handoffs.stage(
            HandoffChannel.VLLM_DEFAULT,
            VllmDefaultIntent.from_target(target),
        )
        assert screen._consume_pending_vllm_default_intent() is True
        assert screen.query_one("#settings-providers-models-card").disabled is True
        owner.invalidate("controlled_late_ack_failure")
        await pilot.pause(0.2)

        assert screen._provider_draft() == draft_before
        assert presentation() == presentation_before
        # TASK-33005.1 (ruling 3), rewritten on purpose: the restore used to
        # swap in a private copy of the evidence store. Evidence is now shared
        # with Chat settings and the Console, so the live store stays and the
        # settled result stays in the app's owner -- a restore cannot roll back
        # what another surface settled meanwhile.
        assert screen._provider_test_evidence_store is evidence_store
        shared = provider_connection_evidence(screen.app).evidence_for(identity)
        assert shared is not None and shared.endpoint == "reachable"
        assert screen._provider_draft_generation == draft_generation_before
        assert (
            screen._model_discovery_status,
            screen._model_discovery_models,
            set(screen._model_discovery_selected_model_ids),
        ) == discovery_before
        assert (
            tuple(screen._provider_endpoint_suppress_queue),
            tuple(screen._provider_credential_env_var_suppress_queue),
            tuple(screen._provider_api_key_suppress_queue),
        ) == suppression_before
        assert screen.query_one("#settings-providers-models-card").disabled is False
        assert target.api_url not in str(screen._provider_draft().values)
        assert target.api_url not in str(presentation())
        assert config_path.read_bytes() == config_before
        assert app.pending_handoffs.has_pending(HandoffChannel.VLLM_DEFAULT)


@pytest.mark.asyncio
@pytest.mark.parametrize("release_failure", ("false", "exception"))
async def test_vllm_default_late_ack_release_failure_stays_fenced_until_retry(
    monkeypatch,
    release_failure,
) -> None:
    """A failed claim release retains exact cleanup ownership until retry."""

    from tldw_chatbook.config import get_cli_config_path
    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmDefaultIntent

    app = _console_app()
    owner, target = _install_ready_vllm_target(app)
    config_path = get_cli_config_path()
    config_before = config_path.read_bytes()
    harness = _SettingsFlowHarness(app)

    async with harness.run_test(size=(180, 50)) as pilot:
        screen = harness.screen_stack[-1]
        assert isinstance(screen, SettingsScreen)
        await _wait_for_selector(screen, pilot, "#settings-provider-save-result")
        screen.query_one("#settings-model-value", Input).value = "retry-draft"
        await pilot.pause(0.2)
        draft_before = copy.deepcopy(screen._provider_draft())
        assert draft_before is not None

        deferred: list[tuple[object, tuple[object, ...]]] = []
        monkeypatch.setattr(
            screen,
            "call_after_refresh",
            lambda callback, *args: deferred.append((callback, args)),
        )
        real_release = app.pending_handoffs.release
        release_calls = 0

        def flaky_release(claim):
            nonlocal release_calls
            release_calls += 1
            if release_calls == 1:
                if release_failure == "exception":
                    raise RuntimeError("controlled release failure")
                return False
            return real_release(claim)

        monkeypatch.setattr(app.pending_handoffs, "release", flaky_release)
        app.pending_handoffs.stage(
            HandoffChannel.VLLM_DEFAULT,
            VllmDefaultIntent.from_target(target),
        )

        assert screen._consume_pending_vllm_default_intent() is True
        assert len(deferred) == 1
        claim = screen._vllm_default_claim
        assert claim is not None
        owner.invalidate("controlled_late_ack_failure")
        callback, args = deferred.pop(0)
        callback(*args)

        assert release_calls == 1
        assert screen._provider_draft() == draft_before
        assert screen._vllm_default_claim is None
        assert screen._vllm_default_before_presentation is None
        recovery = app.pending_handoffs.release_recovery(HandoffChannel.VLLM_DEFAULT)
        assert recovery is not None
        assert recovery.revision == claim.revision
        assert recovery.failed_attempts == 1
        assert screen.query_one("#settings-providers-models-card").disabled is True
        assert screen.query_one("#settings-vllm-handoff-recovery").display is True
        assert not app.pending_handoffs.has_pending(HandoffChannel.VLLM_DEFAULT)
        assert len(deferred) == 1
        assert config_path.read_bytes() == config_before

        retry, retry_args = deferred.pop(0)
        retry(*retry_args)

        assert release_calls == 2
        assert screen._vllm_default_claim is None
        assert screen._vllm_default_before_presentation is None
        assert screen.query_one("#settings-providers-models-card").disabled is False
        assert screen.query_one("#settings-vllm-handoff-recovery").display is False
        assert screen._provider_draft() == draft_before
        assert app.pending_handoffs.has_pending(HandoffChannel.VLLM_DEFAULT)
        assert (
            app.pending_handoffs.release_recovery(HandoffChannel.VLLM_DEFAULT) is None
        )
        assert config_path.read_bytes() == config_before


@pytest.mark.asyncio
async def test_vllm_default_release_auto_retries_are_bounded_and_recoverable(
    monkeypatch,
) -> None:
    """Automatic cleanup stops at its bound but explicit recovery remains live."""

    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmDefaultIntent

    app = _console_app()
    owner, target = _install_ready_vllm_target(app)
    harness = _SettingsFlowHarness(app)

    async with harness.run_test(size=(180, 50)) as pilot:
        screen = harness.screen_stack[-1]
        assert isinstance(screen, SettingsScreen)
        await _wait_for_selector(screen, pilot, "#settings-provider-save-result")
        deferred: list[tuple[object, tuple[object, ...]]] = []
        monkeypatch.setattr(
            screen,
            "call_after_refresh",
            lambda callback, *args: deferred.append((callback, args)),
        )
        real_release = app.pending_handoffs.release
        releases = 0

        def refuse_release(_claim):
            nonlocal releases
            releases += 1
            return False

        monkeypatch.setattr(app.pending_handoffs, "release", refuse_release)
        app.pending_handoffs.stage(
            HandoffChannel.VLLM_DEFAULT,
            VllmDefaultIntent.from_target(target),
        )
        assert screen._consume_pending_vllm_default_intent() is True
        claim = screen._vllm_default_claim
        assert claim is not None
        owner.invalidate("controlled_late_ack_failure")

        callback, args = deferred.pop(0)
        callback(*args)
        while deferred:
            callback, args = deferred.pop(0)
            callback(*args)

        assert releases == screen._VLLM_DEFAULT_RELEASE_RETRY_LIMIT
        assert screen._vllm_default_claim is None
        assert screen._vllm_default_before_presentation is None
        recovery = app.pending_handoffs.release_recovery(HandoffChannel.VLLM_DEFAULT)
        assert recovery is not None
        assert recovery.revision == claim.revision
        assert recovery.automatic_retry_exhausted is True
        assert screen.query_one("#settings-providers-models-card").disabled is True
        assert screen.query_one("#settings-vllm-handoff-recovery").display is True

        monkeypatch.setattr(app.pending_handoffs, "release", real_release)
        assert screen.recover_vllm_default_handoff() is True

        assert screen._vllm_default_claim is None
        assert screen._vllm_default_before_presentation is None
        assert screen.query_one("#settings-providers-models-card").disabled is False
        assert screen.query_one("#settings-vllm-handoff-recovery").display is False
        assert app.pending_handoffs.has_pending(HandoffChannel.VLLM_DEFAULT)


@pytest.mark.asyncio
async def test_vllm_default_unscheduled_ack_cleanup_survives_screen_replacement(
    monkeypatch,
) -> None:
    """A false scheduler result cannot strand cleanup in an unmounted screen."""

    from tldw_chatbook.config import get_cli_config_path
    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Navigation.vllm_handoff import VllmDefaultIntent

    app = _console_app()
    _owner, target = _install_ready_vllm_target(app)
    config_path = get_cli_config_path()
    config_before = config_path.read_bytes()
    harness = _SettingsFlowHarness(app)

    async with harness.run_test(size=(180, 50)) as pilot:
        screen = harness.screen_stack[-1]
        assert isinstance(screen, SettingsScreen)
        await _wait_for_selector(screen, pilot, "#settings-provider-save-result")
        model_input = screen.query_one("#settings-model-value", Input)
        model_input.value = "surviving-draft"
        await pilot.pause(0.2)
        draft_before = copy.deepcopy(screen._provider_draft())
        real_release = app.pending_handoffs.release
        monkeypatch.setattr(app.pending_handoffs, "release", lambda _claim: False)
        monkeypatch.setattr(screen, "call_after_refresh", lambda *_args: False)
        revision = app.pending_handoffs.stage(
            HandoffChannel.VLLM_DEFAULT,
            VllmDefaultIntent.from_target(target),
        )

        assert screen._consume_pending_vllm_default_intent() is False
        assert screen._provider_draft() == draft_before
        assert target.api_url not in str(screen._provider_draft().values)
        assert screen._vllm_default_claim is None
        assert screen.query_one("#settings-providers-models-card").disabled is True
        assert screen.query_one("#settings-vllm-handoff-recovery").display is True
        assert (
            app.pending_handoffs.release_recovery(HandoffChannel.VLLM_DEFAULT)
            is not None
        )
        assert config_path.read_bytes() == config_before

        monkeypatch.setattr(app.pending_handoffs, "release", real_release)
        replacement = SettingsScreen(app)
        replacement.apply_navigation_context(
            {"category": SettingsCategoryId.PROVIDERS_MODELS.value}
        )
        await harness.switch_screen(replacement)
        await _wait_for_selector(
            replacement,
            pilot,
            "#settings-provider-save-result",
        )
        await pilot.pause(0.2)

        assert (
            app.pending_handoffs.release_recovery(HandoffChannel.VLLM_DEFAULT) is None
        )
        assert not app.pending_handoffs.has_pending(HandoffChannel.VLLM_DEFAULT)
        assert (
            app.pending_handoffs.exact_revision_status(
                HandoffChannel.VLLM_DEFAULT,
                revision,
            )
            == "settled"
        )
        assert replacement.query_one("#settings-vllm-handoff-recovery").display is False
        assert (
            replacement.query_one("#settings-providers-models-card").disabled is False
        )
        replacement_draft = replacement._provider_draft()
        assert replacement_draft is not None
        assert replacement_draft.values.get("endpoint") == target.api_url
        assert config_path.read_bytes() == config_before


@pytest.mark.parametrize("mode", ["scope-cancel", "callback-cancel"])
def test_default_worker_settlement_survives_owned_scope_shutdown(mode):
    """A cancelled inner Task must not spin forever during Runner teardown."""
    import subprocess
    import sys
    from textwrap import dedent

    script = dedent("""
        import asyncio
        import contextvars
        import os
        import sys
        import threading

        from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

        finished = threading.Event()
        started = threading.Event()
        release = threading.Event()
        value = contextvars.ContextVar("default-worker-test", default="missing")
        loop_thread = threading.get_ident()

        def watchdog():
            if not finished.wait(3):
                print("SETTLEMENT_DID_NOT_FINISH", flush=True)
                os._exit(3)

        threading.Thread(target=watchdog, daemon=True).start()

        def mutate():
            started.set()
            release.wait()
            assert threading.get_ident() != loop_thread
            return value.get()

        def cancel_inside():
            raise asyncio.CancelledError("callback cancelled")

        async def run():
            if sys.argv[1] == "callback-cancel":
                try:
                    await ChatScreen._run_console_default_worker_settled(None, cancel_inside)
                except asyncio.CancelledError:
                    return
                raise AssertionError("Callback cancellation was swallowed")
            value.set("captured context")
            before = set(asyncio.all_tasks())
            owner = asyncio.create_task(
                ChatScreen._run_console_default_worker_settled(None, mutate)
            )
            while not started.is_set():
                await asyncio.sleep(0)
            owned = set(asyncio.all_tasks()) - before
            assert owner in owned
            for task in owned:
                task.cancel()
            release.set()
            result, cancelled = await owner
            assert result == "captured context"
            assert cancelled is True

        asyncio.run(run())
        finished.set()
        print("SETTLEMENT_FINISHED", flush=True)
    """)
    result = subprocess.run(
        [sys.executable, "-c", script, mode],
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "SETTLEMENT_FINISHED"


@pytest.mark.asyncio
async def test_default_worker_repeated_cancel_settles_and_preserves_callback_error():
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    watchdog = threading.Timer(3, release.set)
    watchdog.start()

    def mutate(*, value):
        started.set()
        release.wait()
        finished.set()
        return value

    owner = asyncio.create_task(
        ChatScreen._run_console_default_worker_settled(None, mutate, value=42)
    )
    try:
        while not started.is_set():
            await asyncio.sleep(0)
        for _ in range(3):
            owner.cancel()
            await asyncio.sleep(0)
            assert not owner.done()
            assert not finished.is_set()
    finally:
        release.set()
        result, cancelled = await owner
        watchdog.cancel()
        watchdog.join()
    assert (result, cancelled) == (42, True)
    failure = ValueError("synthetic callback failure")

    def fail():
        raise failure

    with pytest.raises(ValueError) as caught:
        await ChatScreen._run_console_default_worker_settled(None, fail)
    assert caught.value is failure
