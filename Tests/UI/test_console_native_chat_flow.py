"""Shared harness for the native Console chat flow tests.

The tests live in ``test_console_native_chat_flow_send.py``, ``_messages.py``,
``_workspace.py`` and ``_sessions.py`` (split by area so a change to one area
runs one file). This module keeps the apps, gateways and wait helpers they and
many other Console test files import from here.
"""

import asyncio
import functools
import time
from copy import deepcopy
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from textual import on

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from textual.css.query import NoMatches
from textual.pilot import OutOfBounds
from textual.widgets import Button, Input, Static

from Tests.UI.app_factory import attach_chachanotes_db, run_on_host
from Tests.UI import background_signals
from Tests.UI.console_controller_stubs import stub_image_controller
from Tests.UI.test_destination_shells import _build_test_app
from Tests.UI.test_destination_shells import _wait_for_selector as _wait_for_selector_shared
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)

from tldw_chatbook.Chat.chat_handoff_models import ChatHandoffPayload
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Chat.console_chat_models import (
    GenerationVariantMeta,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession, ConsoleChatStore
from tldw_chatbook.Chat.console_library_destination import (
    resolve_console_destination,
)
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
)
from tldw_chatbook.Chat.console_provider_gateway import (
    AuxiliaryCompletionResult,
    ConsoleProviderResolution,
)
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_session_settings import (
    ConsoleSessionSettings,
)
from tldw_chatbook.Chat.console_context_policy import ConsoleContextPolicyOverrides
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Navigation.conversation_settings_navigation import (
    ConsoleProviderReturnIntent,
    ConsoleSettingsReturnTarget,
    ConversationSettingsReturnIntent,
    ConversationSettingsReturnOutcome,
)
from tldw_chatbook.UI.Navigation.pending_handoff_store import (
    HandoffChannel,
)
from tldw_chatbook.UI.Screens.chat_screen import (
    ChatScreen,
)
from tldw_chatbook.Widgets.Console.console_settings_modal import (
    ConsoleSettingsDraftSnapshot,
    ConsoleSettingsModal,
)
from tldw_chatbook.UI.Console_Modules.character import ConsoleCharacterController
from tldw_chatbook.UI.Console_Modules.message import ConsoleMessageController
from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
from tldw_chatbook.UI.Screens.chat_screen_state import TaskResumeState
from tldw_chatbook.state.settings_config_models import SettingsCategoryId
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.Console import (
    ConsoleTranscript,
    ConsoleWorkspaceTree,
)
from tldw_chatbook import config as config_module
from Tests.console_provider_doubles import provider_resolution, with_destination

# The real-app tests read and save config through admission, which refuses the
# per-test redirect (RecoveryRequired: raw_source_selection_changed).
pytestmark = pytest.mark.bootstrap_profile

DUMMY_OPENAI_API_KEY = "DUMMY_OPENAI_API_KEY"
#: Wall-clock budget for one async step: a send reaching the gateway, a worker
#: settling, a widget painting. A hang guard, not a latency check: a step that
#: lands returns at once. TASK-27017: at load ~115 (18 cores) one send's
#: durable commit took 7-19 s and its controller submit up to 20 s, so the old
#: 10 s (and the shared selector helper's 2 s) failed sends still in progress.
_ASYNC_SETTLE_TIMEOUT = 60.0
#: Shared polling budget for spin-wait loops (Qodo #2449 review): one place
#: defines how long a wait may spin and how often it samples.
_POLL_ATTEMPTS = 200
_POLL_INTERVAL_SECONDS = 0.05


def _conversation_settings_return_snapshot(
    *,
    provider: str = "llama_cpp",
    model: str = "local-model",
    focus_control_id: str = "console-context-custom-budget",
) -> ConsoleSettingsDraftSnapshot:
    return ConsoleSettingsDraftSnapshot(
        settings=ConsoleSessionSettings(
            provider=provider,
            model=model,
            base_url="http://127.0.0.1:9099" if provider == "llama_cpp" else "",
            system_prompt="private return system prompt",
            pinned_prefill="private return prefill",
        ),
        context_policy_overrides=ConsoleContextPolicyOverrides(
            custom_budget_tokens=2048,
        ),
        raw_values={
            "console-settings-temperature": "0.7.2",
            "console-context-custom-budget": "2048",
        },
        provider_model_drafts={provider: model},
        provider_base_url_drafts=(
            {provider: "http://127.0.0.1:9099"} if provider == "llama_cpp" else {}
        ),
        active_view="context",
        scroll_anchor=11,
        focus_control_id=focus_control_id,
        disclosure_state={"advanced_generation": True, "connection_details": True},
    )


def _stage_console_settings_return(
    app,
    *,
    session_id: str,
    settings_revision: int,
    snapshot: ConsoleSettingsDraftSnapshot,
    outcome: ConversationSettingsReturnOutcome = (
        ConversationSettingsReturnOutcome.CREDENTIAL_SAVED
    ),
) -> ConsoleSettingsReturnTarget:
    intent = ConversationSettingsReturnIntent(
        session_id=session_id,
        settings_revision=settings_revision,
        active_view=snapshot.active_view,
        focus_control_id=snapshot.focus_control_id,
    )
    revision = app.pending_handoffs.stage(
        HandoffChannel.CONVERSATION_SETTINGS_RETURN,
        intent,
    )
    return ConsoleSettingsReturnTarget(
        **intent.to_context(),
        return_revision=revision,
        outcome=outcome,
    )


def _build_console_send_test_app(*args, **kwargs):
    """Build a gateway-only Console with actual profile-bound file storage.

    Native configuration capture requires real file-backed sources. Disable
    agent runtime explicitly to keep these tests on their existing provider
    gateway path; the factory retires the database's actual handles.
    """
    assert config_module.save_setting_to_cli_config("console", "agent_runtime", False)
    kwargs.setdefault("user_data_dir", config_module.get_user_data_dir())
    app = _build_test_app(*args, **kwargs)
    attach_chachanotes_db(app, db_path=config_module.get_chachanotes_db_path())
    return app


def _persist_console_provider_config(
    app,
    *,
    provider: str,
    model: str,
    provider_settings: dict[str, object],
) -> None:
    """Persist provider fixtures before mount, then refresh the app snapshot."""
    assert config_module.save_settings_to_cli_config(
        {
            "first_run": {"setup_completed": True},
            "splash_screen": {"enabled": False},
            "chat_defaults": {"provider": provider, "model": model},
            f"api_settings.{provider}": provider_settings,
        }
    )
    app.app_config = config_module.load_settings(force_reload=True)


async def _apply_mounted_console_provider_config(
    console: ChatScreen,
    *,
    provider: str,
    model: str,
    provider_settings: dict[str, object],
) -> None:
    """Mirror a successful provider save against an already-mounted session."""
    _persist_console_provider_config(
        console.app_instance,
        provider=provider,
        model=model,
        provider_settings=provider_settings,
    )
    settings = console._session._ensure_active_console_session_settings()
    console._session._replace_active_console_session_settings(
        replace(
            settings,
            provider=provider,
            model=model,
            base_url=None,
            source="user",
        )
    )
    await _sync_console_control_bar_now(console)


def _configure_openai_missing_api_key(app, model: str = "gpt-4o") -> None:
    """Keep setup-state tests on the API-key recovery path."""
    _persist_console_provider_config(
        app,
        provider="openai",
        model=model,
        provider_settings={"api_key": ""},
    )


def _configure_native_ready_console(app, model: str = "local-model") -> None:
    """Configure a send-ready Console so the first-run setup modal stays hidden.

    Workbench-interaction tests (rail/tab/composer clicks and focus) need the
    blocking setup modal dismissed; a ready llama.cpp provider satisfies the
    readiness single source that drives it.
    """
    _persist_console_provider_config(
        app,
        provider="llama_cpp",
        model=model,
        provider_settings={
            "api_url": "http://127.0.0.1:9099",
            "model": model,
        },
    )
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = model


async def _click_configure_credential(pilot, modal: ConsoleSettingsModal) -> None:
    """Click Configure credential where it paints, and require the hit.

    TASK-33006.2: at 100x30 the Model view body is eight rows, and the
    Sampling line naming the hidden fields wraps, so the button opens below
    the fold. A click at its unscrolled position used to land on whatever
    painted there (the Esc hint, then Cancel); scroll it into view first.
    """
    from textual.errors import NoWidget

    button = modal.query_one("#console-settings-configure-credential")
    button.scroll_visible(animate=False, immediate=True)

    # Pilot clicks the region's origin and reports a hit only if the button
    # is what paints there; under load the scroll lands a pause later. Wait
    # for that rather than retrying, since a missed click presses its
    # neighbour.
    def under_its_click_point() -> bool:
        try:
            return pilot.app.get_widget_at(*button.region.offset)[0] is button
        except NoWidget:
            return False

    await _wait_until(
        pilot,
        under_its_click_point,
        lambda: f"Configure credential not under its click point: {button.region}",
    )
    assert await pilot.click(button)


class _ReadyResolutionGateway:
    """Stand-in for `ConsoleProviderGateway` that always resolves ready.

    TASK-21590: a ready resolution must carry the typed
    `ConsoleResolvedDestination` that `a26cdafd8` made mandatory --
    `ConsoleChatController._resolved_destination_for_context` raises
    `ValueError` without it and the send is blocked with "Provider destination
    is incomplete." This double omitted it, and every mounted send test built
    on it stopped reaching the provider. The destination is derived through the
    production classifier the real gateway uses (`resolve_console_destination`)
    rather than hand-built, so the double cannot silently drift from it again.
    """

    def cached_context_window(self, settings):
        """Provide the real gateway's offline metadata fallback to mounted UI."""
        from tldw_chatbook.Utils.token_counter import resolve_context_window

        return resolve_context_window(settings.provider, settings.model or "")

    async def resolve_for_send(self, selection):
        resolution = SimpleNamespace(
            provider=selection.provider,
            base_url=selection.base_url or "",
            model=selection.explicit_model
            or selection.configured_model
            or "test-model",
            ready=True,
            visible_copy="",
        )
        resolution.resolved_destination = resolve_console_destination(resolution)
        return resolution


class _PromptImprovementGateway(_ReadyResolutionGateway):
    """Return one strict rewrite using the request's protected projection."""

    def __init__(self) -> None:
        self.auxiliary_calls = 0
        self.stream_calls = 0

    async def resolve_for_send(self, selection):
        return with_destination(
            ConsoleProviderResolution(
                provider="llama_cpp",
                base_url=selection.base_url or "http://127.0.0.1:9099",
                model=selection.explicit_model
                or selection.configured_model
                or "local-model",
                ready=True,
                readiness_key="llama_cpp",
                execution_key="llama_cpp",
            )
        )

    async def complete_auxiliary(self, request, *, route=None):
        assert route is None
        self.auxiliary_calls += 1
        payload = json.loads(str(request.messages[-1]["content"]))
        rewritten = str(payload["source_prompt"]).replace("Draft", "Improved", 1)
        return AuxiliaryCompletionResult(
            provider=request.resolution.provider,
            model=str(request.resolution.model),
            text=json.dumps({"kind": "prompt_rewrite", "rewritten_prompt": rewritten}),
        )

    async def stream_chat(self, *_args, **_kwargs):
        self.stream_calls += 1
        raise AssertionError("Prompt improvement must not use normal Console send")


class _HoldingPromptImprovementGateway(_PromptImprovementGateway):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def complete_auxiliary(self, request, *, route=None):
        assert route is None
        self.started.set()
        await self.release.wait()
        return await super().complete_auxiliary(request, route=route)


class _MutableResolutionPromptGateway(_PromptImprovementGateway):
    """Expose config-only endpoint drift without changing the selection."""

    def __init__(self) -> None:
        super().__init__()
        self.endpoint = "http://127.0.0.1:9099"
        self.resolve_calls: list[ConsoleProviderResolution] = []

    async def resolve_for_send(self, selection):
        resolution = ConsoleProviderResolution(
            provider="llama_cpp",
            base_url=self.endpoint,
            model=(
                selection.explicit_model or selection.configured_model or "local-model"
            ),
            ready=True,
            readiness_key="llama_cpp",
            execution_key="llama_cpp",
        )
        self.resolve_calls.append(resolution)
        return resolution


def _native_prompt_record(
    *,
    artifact_type: str,
    identifier: str,
    version: int = 4,
    source_id: str | None = None,
) -> dict[str, object]:
    kind = "block_recipe" if artifact_type == "recipe" else "block_prompt"
    record: dict[str, object] = {
        "id": identifier,
        "name": "Saved structured artifact",
        "artifact_type": artifact_type,
        "prompt_format": "structured",
        "prompt_schema_version": 2,
        "prompt_definition": {
            "kind": kind,
            "schema_version": 2,
            "lanes": [
                {
                    "id": "system",
                    "blocks": [
                        {
                            "id": "role",
                            "title": "Role",
                            "syntax": "markdown",
                            "content": "Be exact.",
                        }
                    ],
                },
                {
                    "id": "user",
                    "blocks": [
                        {
                            "id": "goal",
                            "title": "Goal",
                            "syntax": "freeform",
                            "content": "Answer the question.",
                        }
                    ],
                },
            ],
        },
        "system_prompt": "# Role\n\nBe exact.",
        "user_prompt": "Answer the question.",
        "version": version,
        "backend": "local",
    }
    if source_id is not None:
        record["source_id"] = source_id
    return record


class _NativePromptScopeService:
    def __init__(self, record: dict[str, object]) -> None:
        self.record = record
        self.detail_calls: list[tuple[str, str]] = []
        self.usage_calls: list[tuple[str, str]] = []
        self.usage_error: Exception | None = None

    async def get_capabilities(self, *, mode: str):
        return SimpleNamespace(
            structured_kinds=frozenset({(2, "block_prompt"), (2, "block_recipe")}),
            artifact_types=frozenset({"prompt", "recipe"}),
            conditional_update=True,
        )

    async def list_prompts(self, *, mode: str, page: int, per_page: int):
        return {
            "items": [deepcopy(self.record)],
            "page": page,
            "per_page": per_page,
            "total_items": 1,
            "total_pages": 1,
        }

    async def search_prompts(self, *, mode: str, query: str, limit: int):
        return [deepcopy(self.record)]

    async def get_prompt(self, *, mode: str, prompt_identifier: str):
        self.detail_calls.append((mode, prompt_identifier))
        return deepcopy(self.record)

    async def save_prompt(self, *, mode: str, **payload):
        return payload

    async def record_prompt_usage(self, *, mode: str, prompt_identifier: str):
        self.usage_calls.append((mode, prompt_identifier))
        if self.usage_error is not None:
            raise self.usage_error
        return deepcopy(self.record)


class _CollidingRecipeSourceService:
    """Expose one raw Recipe ID from both sources with a held Local detail."""

    def __init__(self) -> None:
        source_id = "shared-recipe"
        local = _native_prompt_record(
            artifact_type="recipe",
            identifier=f"local:prompt:{source_id}",
            source_id=source_id,
            version=4,
        )
        server = _native_prompt_record(
            artifact_type="recipe",
            identifier=f"server:prompt:{source_id}",
            source_id=source_id,
            version=9,
        )
        server["backend"] = "server"
        server["user_prompt"] = "Answer from the server Recipe."
        definition = server["prompt_definition"]
        assert isinstance(definition, dict)
        lanes = definition["lanes"]
        assert isinstance(lanes, list)
        lanes[1]["blocks"][0]["content"] = "Answer from the server Recipe."
        self.records = {"local": local, "server": server}
        self.local_detail_started = asyncio.Event()
        self.release_late_local_detail = asyncio.Event()
        self.detail_calls: list[tuple[str, str]] = []

    async def get_capabilities(self, *, mode: str):
        return SimpleNamespace(
            structured_kinds=frozenset({(2, "block_prompt"), (2, "block_recipe")}),
            artifact_types=frozenset({"prompt", "recipe"}),
            conditional_update=True,
        )

    async def list_prompts(self, *, mode: str, page: int, per_page: int):
        return {
            "items": [deepcopy(self.records[mode])],
            "page": page,
            "per_page": per_page,
            "total_items": 1,
            "total_pages": 1,
        }

    async def search_prompts(self, *, mode: str, query: str, limit: int):
        return [deepcopy(self.records[mode])]

    async def get_prompt(self, *, mode: str, prompt_identifier: str):
        self.detail_calls.append((mode, prompt_identifier))
        if mode == "local" and self.detail_calls.count((mode, prompt_identifier)) == 1:
            self.local_detail_started.set()
            await self.release_late_local_detail.wait()
        return deepcopy(self.records[mode])

    async def save_prompt(self, *, mode: str, **payload):
        return payload


class SelectionCapturingGateway(_ReadyResolutionGateway):
    def __init__(self) -> None:
        self.selections = []
        self.sent_messages = []

    async def resolve_for_send(self, selection):
        self.selections.append(selection)
        return await super().resolve_for_send(selection)

    async def stream_chat(self, resolution, messages, **kwargs):
        self.sent_messages.append(list(messages))
        yield "accepted"


class WaitingGateway(_ReadyResolutionGateway):
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def stream_chat(self, resolution, messages, **kwargs):
        yield "partial"
        self.started.set()
        await self.release.wait()
        yield " done"


class DelayedWaitingGateway(WaitingGateway):
    def __init__(self) -> None:
        super().__init__()
        self.validation_started = asyncio.Event()
        self.validation_release = asyncio.Event()

    async def resolve_for_send(self, selection):
        self.validation_started.set()
        await self.validation_release.wait()
        return await super().resolve_for_send(selection)


class ConsoleNavigationHarness(ConsoleHarness):
    def __init__(self, app_instance: object) -> None:
        super().__init__(app_instance)
        self.navigation_messages = []

    @on(NavigateToScreen)
    def capture_navigation(self, message: NavigateToScreen) -> None:
        self.navigation_messages.append(message)
        message.stop()


class RestoredConsoleHarness(ConsolidatedCSSApp):
    """Mount a Console ChatScreen from a previously saved state.

    Args:
        app_instance: Test application object injected into the screen.
        restored_state: Serialized screen state passed to ``ChatScreen.restore_state``.
    """

    # Recreated screens need the same app-level layout as the initial mount.
    CSS_PATH = ConsoleHarness.CSS_PATH

    def __init__(self, app_instance: object, restored_state: dict) -> None:
        """Initialize the restore harness with the target app and state payload.

        Args:
            app_instance: Test application object injected into the screen.
            restored_state: Serialized screen state used during mount.
        """
        super().__init__()
        self.app_instance = app_instance
        self.restored_state = restored_state

    async def on_mount(self) -> None:
        """Restore and mount a Console ChatScreen for lifecycle regression tests."""
        run_on_host(self.app_instance, self)
        screen = ChatScreen(self.app_instance)
        screen.restore_state(self.restored_state)
        await self.push_screen(screen)


class BlockedGateway(_ReadyResolutionGateway):
    async def resolve_for_send(self, selection):
        return provider_resolution(
            provider="llama_cpp",
            base_url=selection.base_url or "",
            model="test-model",
            ready=False,
            visible_copy="Provider blocked: llama.cpp unavailable.",
        )

    async def stream_chat(self, resolution, messages, **kwargs):
        raise AssertionError("Blocked gateway should not stream")


class CapturingGateway(_ReadyResolutionGateway):
    def __init__(self, chunks=("accepted",)) -> None:
        self.chunks = chunks
        self.sent_messages = []

    def cached_context_window(self, settings):
        """Use catalog/fallback capacity without inventing server metadata."""
        from tldw_chatbook.Utils.token_counter import resolve_context_window

        return resolve_context_window(settings.provider, settings.model or "")

    async def resolve_context_window(self, settings):
        """This deterministic stream fixture has no remote metadata probe."""
        return self.cached_context_window(settings)

    async def stream_chat(self, resolution, messages, **kwargs):
        self.sent_messages.append(list(messages))
        for chunk in self.chunks:
            yield chunk


# TASK-21590 removed `WorkspaceLinkingPersistence`, a three-method hand-rolled
# persistence double that three send tests installed over the store's real
# adapter. It predates durable turn acceptance and never grew a
# `commit_durable_turn`, so production refused every send made through it --
# silently, because that refusal does not go through `_block`. Its whole job
# (linking a persisted conversation into the workspace registry) is what the
# real `ChatPersistenceService` already does through the same registry, so the
# three tests now assert against production's own linking.


class StaticConversationTreeService:
    """Return deterministic persisted trees for regression tests.

    This is a CI service double only. CDP/UAT approval evidence must use the
    running app with real persistence and live provider/API responses.
    """

    def __init__(self, trees):
        self.trees = dict(trees)
        self.calls = []

    async def get_conversation_tree(self, conversation_id: str, **kwargs):
        self.calls.append({"conversation_id": conversation_id, **kwargs})
        return self.trees.get(
            conversation_id,
            {
                "conversation": None,
                "root_threads": [],
                "pagination": {"total_root_threads": 0},
            },
        )


class SearchableConversationService(StaticConversationTreeService):
    def __init__(self, conversations: dict[str, dict]) -> None:
        super().__init__(conversations)
        self.list_calls: list[dict[str, object]] = []

    async def list_conversations(self, *, mode: str = "local", **kwargs):
        self.list_calls.append({"mode": mode, **kwargs})
        query = str(kwargs.get("query") or "").strip().lower()
        scope_type = str(kwargs.get("scope_type") or "").strip()
        workspace_id = str(kwargs.get("workspace_id") or "").strip()
        limit = int(kwargs.get("limit") or 50)
        items = []
        for conversation_id, tree in self.trees.items():
            conversation = tree.get("conversation", {})
            title = str(conversation.get("title") or "")
            conversation_workspace_id = str(
                conversation.get("workspace_id") or ""
            ).strip()
            conversation_scope = str(conversation.get("scope_type") or "").strip()
            if scope_type == "global":
                if conversation_scope != "global" and conversation_workspace_id:
                    continue
            elif scope_type == "workspace":
                if conversation_workspace_id != workspace_id:
                    continue
            elif workspace_id and conversation_workspace_id != workspace_id:
                continue
            if query and query not in title.lower():
                continue
            items.append(
                {
                    "id": conversation_id,
                    "title": title,
                    "workspace_id": conversation.get("workspace_id"),
                    "scope_type": conversation.get("scope_type"),
                    "state": conversation.get("state", "active"),
                }
            )
        return {
            "items": items[:limit],
            "pagination": {
                "total": len(items),
                "limit": limit,
                "offset": 0,
            },
        }


class FailingSearchConversationService(StaticConversationTreeService):
    def __init__(self) -> None:
        super().__init__({})
        self.list_calls: list[dict[str, object]] = []

    async def list_conversations(self, *, mode: str = "local", **kwargs):
        self.list_calls.append({"mode": mode, **kwargs})
        raise RuntimeError("search failed")


class SlowSearchConversationService(StaticConversationTreeService):
    def __init__(self) -> None:
        super().__init__({})
        self.list_calls: list[dict[str, object]] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def list_conversations(self, *, mode: str = "local", **kwargs):
        self.list_calls.append({"mode": mode, **kwargs})
        self.started.set()
        await self.release.wait()
        return {
            "items": [],
            "pagination": {
                "total": 0,
                "limit": int(kwargs.get("limit") or 50),
                "offset": int(kwargs.get("offset") or 0),
            },
        }


class SlowFirstSearchableConversationService(SearchableConversationService):
    def __init__(self, conversations: dict[str, dict]) -> None:
        super().__init__(conversations)
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def list_conversations(self, *, mode: str = "local", **kwargs):
        self.list_calls.append({"mode": mode, **kwargs})
        if len(self.list_calls) == 1:
            self.started.set()
            await self.release.wait()
        query = str(kwargs.get("query") or "").strip().lower()
        scope_type = str(kwargs.get("scope_type") or "").strip()
        workspace_id = str(kwargs.get("workspace_id") or "").strip()
        limit = int(kwargs.get("limit") or 50)
        items = []
        for conversation_id, tree in self.trees.items():
            conversation = tree.get("conversation", {})
            title = str(conversation.get("title") or "")
            conversation_workspace_id = str(
                conversation.get("workspace_id") or ""
            ).strip()
            conversation_scope = str(conversation.get("scope_type") or "").strip()
            if scope_type == "global":
                if conversation_scope != "global" and conversation_workspace_id:
                    continue
            elif scope_type == "workspace":
                if conversation_workspace_id != workspace_id:
                    continue
            elif workspace_id and conversation_workspace_id != workspace_id:
                continue
            if query and query not in title.lower():
                continue
            items.append(
                {
                    "id": conversation_id,
                    "title": title,
                    "workspace_id": conversation.get("workspace_id"),
                    "scope_type": conversation.get("scope_type"),
                    "state": conversation.get("state", "active"),
                }
            )
        return {
            "items": items[:limit],
            "pagination": {
                "total": len(items),
                "limit": limit,
                "offset": 0,
            },
        }


class SyncSearchableConversationService(SearchableConversationService):
    def list_conversations(self, *, mode: str = "local", **kwargs):
        self.list_calls.append({"mode": mode, **kwargs})
        query = str(kwargs.get("query") or "").strip().lower()
        scope_type = str(kwargs.get("scope_type") or "").strip()
        workspace_id = str(kwargs.get("workspace_id") or "").strip()
        limit = int(kwargs.get("limit") or 50)
        items = []
        for conversation_id, tree in self.trees.items():
            conversation = tree.get("conversation", {})
            title = str(conversation.get("title") or "")
            conversation_workspace_id = str(
                conversation.get("workspace_id") or ""
            ).strip()
            conversation_scope = str(conversation.get("scope_type") or "").strip()
            if scope_type == "global":
                if conversation_scope != "global" and conversation_workspace_id:
                    continue
            elif scope_type == "workspace":
                if conversation_workspace_id != workspace_id:
                    continue
            elif workspace_id and conversation_workspace_id != workspace_id:
                continue
            if query and query not in title.lower():
                continue
            items.append(
                {
                    "id": conversation_id,
                    "title": title,
                    "workspace_id": conversation.get("workspace_id"),
                    "scope_type": conversation.get("scope_type"),
                    "state": conversation.get("state", "active"),
                }
            )
        return {
            "items": items[:limit],
            "pagination": {
                "total": len(items),
                "limit": limit,
                "offset": 0,
            },
        }


class NoModeSyncSearchableConversationService(SearchableConversationService):
    # Mirrors ChatConversationService.list_conversations' keywords the flat lane
    # passes (character_scope since df290cea38, title_only since TASK-33622.6),
    # and like it takes no `mode`.
    def list_conversations(
        self,
        *,
        query: str = "",
        scope_type: str = "",
        workspace_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
        character_scope: str | None = None,
        title_only: bool = False,
    ):
        self.list_calls.append(
            {
                "query": query,
                "scope_type": scope_type,
                "workspace_id": workspace_id,
                "limit": limit,
                "offset": offset,
                "character_scope": character_scope,
                "title_only": title_only,
            }
        )
        normalized_query = str(query or "").strip().lower()
        normalized_scope_type = str(scope_type or "").strip()
        normalized_workspace_id = str(workspace_id or "").strip()
        items = []
        for conversation_id, tree in self.trees.items():
            conversation = tree.get("conversation", {})
            title = str(conversation.get("title") or "")
            conversation_workspace_id = str(
                conversation.get("workspace_id") or ""
            ).strip()
            conversation_scope = str(conversation.get("scope_type") or "").strip()
            if normalized_scope_type == "global":
                if conversation_scope != "global" and conversation_workspace_id:
                    continue
            elif normalized_scope_type == "workspace":
                if conversation_workspace_id != normalized_workspace_id:
                    continue
            elif (
                normalized_workspace_id
                and conversation_workspace_id != normalized_workspace_id
            ):
                continue
            if normalized_query and normalized_query not in title.lower():
                continue
            items.append(
                {
                    "id": conversation_id,
                    "title": title,
                    "workspace_id": conversation.get("workspace_id"),
                    "scope_type": conversation.get("scope_type"),
                    "state": conversation.get("state", "active"),
                }
            )
        return {
            "items": items[:limit],
            "pagination": {
                "total": len(items),
                "limit": limit,
                "offset": offset,
            },
        }


class FakeConversationLocalMarksService:
    def __init__(self, starred: tuple[str, ...] = ()) -> None:
        self.starred = set(starred)

    def star_conversation(self, conversation_id: str) -> None:
        self.starred.add(conversation_id)

    def unstar_conversation(self, conversation_id: str) -> None:
        self.starred.discard(conversation_id)

    def is_starred(self, conversation_id: str) -> bool:
        return conversation_id in self.starred

    def list_marked_conversation_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.starred))


class FailThenRecoverGateway(_ReadyResolutionGateway):
    def __init__(self) -> None:
        self.calls = 0

    async def stream_chat(self, resolution, messages, **kwargs):
        self.calls += 1
        if self.calls == 1:
            yield "partial"
            raise RuntimeError("llama.cpp stream failed")
        yield "recovered"


#: Wall-clock budget for one UI step to land (TASK-1900). Deliberately
#: generous: a bare ``pilot.pause()`` waits for CPU idle (Textual's
#: ``wait_for_idle`` compares process time to wall time), which a loaded
#: machine reports before a pressed button's handler has mounted anything,
#: and an iteration count cannot express load either.
_UI_STEP_TIMEOUT = _ASYNC_SETTLE_TIMEOUT


async def _wait_for_selector(screen, pilot, selector: str, *, timeout=None) -> None:
    """The shared selector wait, on this file's budget instead of its 2 s."""
    await _wait_for_selector_shared(
        screen, pilot, selector, timeout=_UI_STEP_TIMEOUT if timeout is None else timeout
    )


async def wait_for_signal(*args, timeout: float | None = None, **kwargs):
    """The shared signal wait, on this file's budget instead of its 10 s."""
    return await background_signals.wait_for_signal(
        *args, timeout=_ASYNC_SETTLE_TIMEOUT if timeout is None else timeout, **kwargs
    )


async def wait_for_background_signal(*args, timeout: float | None = None, **kwargs):
    """The shared task-signal wait, on this file's budget instead of its 10 s."""
    return await background_signals.wait_for_background_signal(
        *args, timeout=_ASYNC_SETTLE_TIMEOUT if timeout is None else timeout, **kwargs
    )


async def _wait_until(pilot, predicate, describe) -> None:
    """Wait on a wall-clock deadline for a painted result or state change.

    Args:
        pilot: The Console `Pilot`, used to let the event loop settle.
        predicate: Zero-arg callable returning True once the step landed.
        describe: Zero-arg callable returning failure context for the message.

    Raises:
        AssertionError: If the condition never held within the deadline.
    """
    deadline = time.monotonic() + _UI_STEP_TIMEOUT
    while time.monotonic() < deadline:
        if predicate():
            return
        await pilot.pause(0.05)
    if predicate():
        return
    raise AssertionError(f"UI step never landed: {describe()}")


async def _press_when_mounted(root, pilot, selector: str) -> None:
    """Press a button once the step that mounts it (a mode switch) has landed."""
    await _wait_for_selector(root, pilot, selector, timeout=_UI_STEP_TIMEOUT)
    root.query_one(selector, Button).press()


async def _wait_for_screen_change(host, pilot, *, away_from=None, to=None) -> None:
    """Wait until the top screen is ``to``, or is no longer ``away_from``."""
    await _wait_until(
        pilot,
        lambda: (
            host.screen_stack[-1] is to
            if to is not None
            else host.screen_stack[-1] is not away_from
        ),
        lambda: f"top screen is {host.screen_stack[-1]!r}",
    )


async def _wait_for_modal(host, pilot, selector: str):
    """Wait until the top screen holds ``selector``; return that screen.

    ``host.screen_stack[-1]``, read once right after a click or key, is
    still the Console when the handler has not pushed the modal yet, and
    the Console never gains the modal's selector.
    """
    await _wait_until(
        pilot,
        lambda: bool(host.screen_stack[-1].query(selector)),
        lambda: f"top screen {host.screen_stack[-1]!r} has no {selector}",
    )
    await pilot.pause()
    return host.screen_stack[-1]


async def _wait_for_inspector_text(console, pilot, expected: str, *, present=True):
    """Open the right rail, then wait for the Inspector to show (or drop) text.

    A collapsed Inspector keeps its state current but holds every rebuild
    until the rail opens (b1fcb1812e, TASK-37000), so its rows are read
    with the rail open.
    """
    console._set_console_rail_preference(right_open=True, notify_on_failure=False)

    def inspector_text() -> str:
        return _visible_text(console.query_one("#console-run-inspector-state"))

    await _wait_until(
        pilot,
        lambda: (expected in inspector_text()) is present,
        lambda: f"Inspector text: {inspector_text()!r}",
    )
    return inspector_text()


def _prompts_status(modal) -> str:
    """The Prompts modal's status line; empty while a mode switch remounts it."""
    statuses = modal.query("#console-prompts-improvement-status")
    return str(statuses.first(Static).renderable) if statuses else ""


async def _let_console_mount_consumers_run(console, pilot) -> None:
    """Let the Console's start-up handoff consumers run before staging one.

    The composer is in the DOM before the Console's attach reconciliation
    finishes (its first full sync is refused while config warms up). When it
    does finish, it schedules every pending-handoff consumer again on a
    CONSUMER_SETTLE_HEDGE_SECONDS timer (``_start_console_view_after_
    reconciliation`` and ``on_screen_resume``). A handoff a test staged
    before then was consumed a second time by those timers (TASK-47790).
    Wait for start-up work to finish and for those timers to fire.

    Args:
        console: The Console ``ChatScreen``.
        pilot: The app's ``Pilot``.
    """

    def consumer_timers_pending() -> bool:
        for timer in list(console._timers):
            if timer._task is None or timer._task.done():
                continue
            # set_timer wraps the callback as partial(call_next, callback).
            callback = timer._callback
            if isinstance(callback, functools.partial) and callback.args:
                callback = callback.args[0]
            if getattr(callback, "__name__", "").startswith("_consume_pending_"):
                return True
        return False

    await _wait_until(
        pilot,
        lambda: not console.console_pending_startup_work()
        and not consumer_timers_pending(),
        lambda: f"Console start-up work: {console.console_pending_startup_work()}",
    )
    await pilot.pause()


async def _select_when_ingested(pilot, transcript, message_id: str) -> None:
    """Select ``message_id`` once the transcript holds it, then wait for that.

    A freshly mounted Console refuses its first full syncs while config warms
    up (TASK-38696) and replays them about 0.2 s later, so an awaited
    ``_sync_native_console_chat_ui`` can return before the transcript ingests
    a just-appended message. ``select_message`` then ignores the unknown id
    and the selection is lost, which unloaded machines hit (TASK-47790).
    """
    await _wait_until(
        pilot,
        lambda: transcript._message_by_id(message_id) is not None,
        lambda: f"the transcript never ingested {message_id}",
    )
    transcript.select_message(message_id)
    await _wait_until(
        pilot,
        lambda: transcript.selected_message_id == message_id,
        lambda: f"selection never landed: {transcript.selected_message_id!r}",
    )


async def _press_stop_when_active(console, pilot) -> None:
    """Press Stop once the control bar paints it active for the live run.

    The streamed text paints before the control bar's sync; a press in
    between can land on controls that sync is about to repaint, and the
    stream then runs on (red once at -n 4 during TASK-27017).
    """
    await _wait_until(
        pilot,
        lambda: console.query_one("#console-stop-generation", Button).has_class(
            "console-stop-active"
        ),
        lambda: "Stop never became active for the running turn",
    )
    console.query_one("#console-stop-generation", Button).press()


async def _wait_for_text(screen, pilot, expected: str) -> None:
    await _wait_until(
        pilot,
        lambda: expected in _visible_text(screen),
        lambda: f"Text not found: {expected!r}. Visible text: {_visible_text(screen)!r}",
    )


async def _wait_for_reply(screen, pilot, reply: str = "accepted") -> None:
    """Wait for the streamed reply text, not the Sending acknowledgement.

    TASK-33620.15: a Send button press now shows Enter's acknowledgement,
    whose strip reads "Queue opens once this turn is accepted" before the
    provider is called, so a bare ``"accepted"`` match no longer means the
    reply arrived.
    """
    from tldw_chatbook.Chat.console_display_state import QUEUE_REASON_PREPARING

    await _wait_until(
        pilot,
        lambda: reply in _visible_text(screen).replace(QUEUE_REASON_PREPARING, ""),
        lambda: f"Reply not found: {reply!r}. Visible text: {_visible_text(screen)!r}",
    )


async def _wait_for_focus(app, pilot, widget) -> None:
    def focused_id():
        focused = getattr(app, "focused", None)
        return getattr(focused, "id", focused)

    await _wait_until(
        pilot,
        lambda: getattr(app, "focused", None) is widget,
        lambda: f"Focus did not reach {getattr(widget, 'id', widget)!r}; focused={focused_id()!r}",
    )


async def _choose_message_more_action(
    console, pilot, message_id: str, action_id: str
) -> None:
    """Open one captured-target More menu and choose its labelled action."""
    opener = f"#console-message-action-more-{message_id}"
    choice = f"#console-message-more-{action_id}"
    await _wait_for_selector(console, pilot, opener)
    await pilot.click(opener)
    await _wait_for_selector(console, pilot, choice)
    await pilot.click(choice)


async def _wait_for_active_session_change(
    store: ConsoleChatStore,
    pilot,
    previous_session_id: str | None,
) -> str:
    """Wait for the Console store to activate a different session."""
    await _wait_until(
        pilot,
        lambda: store.active_session_id not in (None, previous_session_id),
        lambda: "Console active session did not change. "
        f"previous={previous_session_id!r}; active={store.active_session_id!r}",
    )
    return store.active_session_id


async def _wait_for_active_session(
    store: ConsoleChatStore,
    pilot,
    expected_session_id: str,
) -> None:
    """Wait for the Console store to activate the expected session."""
    await _wait_until(
        pilot,
        lambda: store.active_session_id == expected_session_id,
        lambda: "Console active session did not match expected session. "
        f"expected={expected_session_id!r}; active={store.active_session_id!r}",
    )


async def _open_console_inspector_rail(console: ChatScreen, pilot) -> None:
    """Open the right rail before asserting inspector-visible content.

    The rail is opened through the Console's own preference, once its first
    rail sync has run: a rail shown straight on the DOM before that sync was
    closed again by it, from the stored preference (TASK-47790).
    """
    await _wait_until(
        pilot,
        lambda: console._last_console_rail_state is not None
        and not console._console_sync_in_progress
        and not console._console_sync_requested,
        lambda: f"Console start-up: {console.console_pending_startup_work()}",
    )
    console._set_console_rail_preference(right_open=True)
    await _wait_for_selector(console, pilot, "#console-run-inspector-state")

    def visible() -> bool:
        inspector = console.query_one("#console-run-inspector-state")
        return bool(
            inspector.display
            and inspector.region.width > 0
            and inspector.region.height > 0
        )

    await _wait_until(
        pilot,
        visible,
        lambda: "Console run inspector is not visible/actionable: "
        f"display={console.query_one('#console-run-inspector-state').display!r} "
        f"region={console.query_one('#console-run-inspector-state').region!r}",
    )


async def _open_console_context_rail(console: ChatScreen, pilot) -> None:
    """Open the left rail before asserting context-visible content.

    Opened through the Console's preference after its first rail sync, as
    ``_open_console_inspector_rail`` does (TASK-47790).
    """
    await _wait_until(
        pilot,
        lambda: console._last_console_rail_state is not None
        and not console._console_sync_in_progress
        and not console._console_sync_requested,
        lambda: f"Console start-up: {console.console_pending_startup_work()}",
    )
    console._set_console_rail_preference(left_open=True)
    # Storage/Sync/handoff status rows now live in the collapsible Details
    # section; expand it so its rows lay out with a real screen region.
    if not console._current_console_rail_state().details_open:
        console._toggle_console_rail_section("details")
    await _wait_for_selector(console, pilot, "#console-workspace-authority-label")

    def visible() -> bool:
        label = console.query_one("#console-workspace-authority-label")
        return bool(label.display and label.region.width > 0 and label.region.height > 0)

    await _wait_until(
        pilot,
        visible,
        lambda: "Console workspace authority row is not visible/actionable: "
        f"display={console.query_one('#console-workspace-authority-label').display!r} "
        f"region={console.query_one('#console-workspace-authority-label').region!r}",
    )


def _static_plain_text(widget: Static) -> str:
    renderable = widget.renderable
    return getattr(renderable, "plain", str(renderable))


def _message_row_plain_text(console, message_id: str) -> str:
    """Renderer-agnostic plain text of one transcript message row (TASK-1990).

    Grouped Assistant messages carry their sole role label on the outer turn
    surface. Standalone rows retain their pre-grouping message-row shape.
    """
    from textual.widgets import Markdown

    from tldw_chatbook.Widgets.Console.console_transcript import (
        ConsoleMarkdownMessage,
    )

    try:
        surface = console.query_one(f"#console-assistant-turn-{message_id}")
    except NoMatches:
        surface = console.query_one(f"#console-message-{message_id}")
    row = console.query_one(f"#console-message-{message_id}")
    if isinstance(row, ConsoleMarkdownMessage):
        parts = [_static_plain_text(static) for static in surface.query(Static)]
        parts.append(row.query_one(Markdown).source)
        return "\n".join(parts)
    if surface is row:
        return _static_plain_text(row)
    return "\n".join(_static_plain_text(static) for static in surface.query(Static))


def _visible_text(root) -> str:
    """Text of the Statics and Buttons shown under ``root``.

    A widget counts only when it and every ancestor up to ``root`` are
    displayed: since 95ca4bf47b a session switch keeps the previous
    session's ConsoleTranscript mounted with ``display`` False, for a fast
    switch back, so its rows' own ``display`` stays True.
    """

    def shown(widget) -> bool:
        for node in widget.ancestors_with_self:
            if node is root:
                return True
            if not node.display:
                return False
        return True

    static_text = [
        _widget_text(widget)
        for widget in root.query(Static)
        if hasattr(widget, "renderable") and shown(widget)
    ]
    button_text = [
        str(button.label)
        for button in root.query(Button)
        if button.label is not None and shown(button)
    ]
    return " ".join([*static_text, *button_text])


def _widget_text(widget) -> str:
    if hasattr(widget, "renderable"):
        renderable = widget.renderable
        return getattr(renderable, "plain", str(renderable))
    label = getattr(widget, "label", "")
    return getattr(label, "plain", str(label))


def _console_workspace_conversation_texts(console) -> list[str]:
    rows = [
        _widget_text(row)
        for row in console.query(".console-workspace-conversation-row")
    ]
    try:
        tree = console.query_one("#console-workspace-tree", ConsoleWorkspaceTree)
    except NoMatches:
        return rows
    rows.extend(node.label.plain for node in tree.conversation_nodes.values())
    return rows


def _normalized_row_text(row) -> str:
    """Row label with wrapped name lines rejoined for containment checks.

    Rail row names wrap at the rail budget, so a title like "Needle in
    Workspace B" renders across two label lines; joining on whitespace lets
    tests keep matching the full title.
    """
    return " ".join(_widget_text(row).split())


def _row_match_text(row) -> str:
    """Visible row label plus its tooltip, for matching a full title.

    Compact rows end a long title in "…" on one line (TASK-32827,
    d6e2a46384); the row's tooltip ("Switch to <title>") keeps the full
    title.
    """
    return f"{_normalized_row_text(row)} {row.tooltip or ''}"


def _row_is_selected(row) -> bool:
    """Whether a rail row is marked active.

    The flush-left row rework removed the textual active marker ("▸ ");
    selection is expressed solely via the selected row class.
    """
    return row.has_class("console-workspace-conversation-row-selected")


def _selected_workspace_conversation_texts(console) -> list[str]:
    """Labels (with full titles) of the rows marked active."""
    return [
        _row_match_text(row)
        for row in console.query(".console-workspace-conversation-row")
        if _row_is_selected(row)
    ]


def _console_conversation_browser_rows(console):
    """Flatten every row out of the live grouped conversation-browser state.

    ``ConsoleConversationBrowserRow.updated_label`` is only populated by
    ``_normalize_input_row`` inside ``build_console_conversation_browser_state``
    (see ``tldw_chatbook/Workspaces/conversation_browser_state.py``); the raw
    Raw native/Tree/flat owner accessors return un-normalized input rows whose
    ``updated_label`` is always the dataclass default (``""``). Rebuilding the
    full context state is the seam that actually feeds the rendered row label.
    """
    browser = (
        console._workspace._build_console_workspace_context_state().conversation_browser
    )
    rows = []
    for section in browser.sections:
        rows.extend(section.rows)
        for group in section.groups:
            rows.extend(group.rows)
    return rows


def _workspace_conversation_row_by_id(console, conversation_id: str):
    for row in console.query(".console-workspace-conversation-row"):
        if getattr(row, "conversation_id", None) == conversation_id:
            return row
    return None


def _workspace_conversation_row_by_key(console, row_key: str):
    for row in console.query(".console-workspace-conversation-row"):
        if getattr(row, "row_key", None) == row_key:
            return row
    return None


def _console_workspace_conversation_row_id_for_session(console, session_id: str) -> str:
    target_conversation_id = f"native:{session_id}"
    for row in console.query(".console-workspace-conversation-row"):
        if getattr(row, "conversation_id", None) == target_conversation_id:
            return str(row.id)
    rows = [
        (
            getattr(row, "id", ""),
            getattr(row, "conversation_id", None),
            _widget_text(row),
        )
        for row in console.query(".console-workspace-conversation-row")
    ]
    raise AssertionError(
        f"Workspace conversation row for {target_conversation_id!r} not found. "
        f"Rows: {rows!r}"
    )


async def _click_console_workspace_conversation_for_session(
    console,
    pilot,
    store,
    session_id: str,
    *,
    attempts: int = 20,
) -> None:
    """Click a workspace conversation row once Textual hit-testing is ready."""
    row_id = _console_workspace_conversation_row_id_for_session(console, session_id)
    for _ in range(attempts):
        # task-2902 investigation: `pilot.click(selector)` computes its click
        # coordinates from the target's `.region`, but the workspace rows are
        # rebuilt by every Console sync pass and a rebuilt row's region can be
        # zero (pre-layout) or stale relative to the rendered cell map for
        # whole retry windows — synthetic clicks then land where the row
        # isn't (minimal repro in task-2902's notes; real mouse input is
        # unaffected because the driver resolves against the rendered cell
        # map). `press()` drives the identical Pressed->handler chain the
        # click would, without deriving coordinates from a racing layout.
        try:
            row = console.query_one(f"#{row_id}", Button)
        except Exception:
            await pilot.pause(0.05)
            continue
        if not row.disabled:
            row.press()
            for _ in range(10):
                if store.active_session_id == session_id:
                    return
                await pilot.pause(0.05)
        await pilot.pause(0.05)
    rows = [
        (
            getattr(row, "id", ""),
            getattr(row, "conversation_id", None),
            getattr(row, "region", None),
            _widget_text(row),
        )
        for row in console.query(".console-workspace-conversation-row")
    ]
    raise AssertionError(
        f"Workspace conversation click did not activate {session_id!r}. "
        f"active={store.active_session_id!r}; rows={rows!r}"
    )


async def _scroll_console_rail_row_into_view(pilot, row) -> None:
    """Scroll one left-rail row into the visible screen region before clicking.

    task-14920: task-14810 split the Console left rail into peer disclosure
    sections (Sessions, Workspaces, Conversations, Model, ...) inside the
    ``#console-left-rail-body`` ``VerticalScroll``. All of them open by
    default, so at the 160x48 harness size the rail's virtual height is ~99
    rows against a 29-row viewport and the Conversations section starts ~20
    rows below the fold. ``pilot.click`` addresses SCREEN coordinates and
    raises ``OutOfBounds`` for anything outside the visible region, so the
    click has to be preceded by the same scroll a real user performs.

    Scrolling (rather than switching to ``Button.press()``) is deliberate: it
    keeps these tests asserting that a real hit-tested click on the row
    activates it, which is the claim they were written to pin. Measured on
    ``b4c5105ed``: the row moves from y=70 to y=37 and ``pilot.click``
    returns True.
    """
    row.scroll_visible(animate=False, force=True)
    await pilot.pause()


async def _click_after_scrolling_into_view(
    console,
    pilot,
    selector: str,
    *,
    attempts: int = 40,
) -> None:
    """Scroll a widget into view and click it, re-trying while layout settles.

    task-14920: the same screen-coordinate problem as
    ``_scroll_console_rail_row_into_view``, but for the transcript. A single
    ``scroll_visible()`` followed by a fixed ``pilot.pause`` is not enough when
    a later recompose (image prep landing, the guidance setup card) moves the
    target again: the click then raises ``OutOfBounds``. Re-scroll and re-click
    until the click is delivered, so the assertion that follows is still about
    a REAL hit-tested click.

    The click's return value is deliberately NOT required to be ``True``: a
    container whose top-left cell belongs to a child (an inline image row here)
    reports ``False`` while still delivering the event, which is the semantics
    the caller had before this helper existed. Only the coordinate failure is
    retried.
    """
    for _ in range(attempts):
        try:
            widget = console.query_one(selector)
        except NoMatches:
            await pilot.pause(0.05)
            continue
        widget.scroll_visible(animate=False, force=True)
        await pilot.pause()
        try:
            await pilot.click(selector)
            return
        except (OutOfBounds, NoMatches):
            pass
        await pilot.pause(0.05)
    raise AssertionError(
        f"Click on {selector!r} never landed inside the visible screen region."
    )


async def _click_console_workspace_conversation_for_id(
    console,
    pilot,
    conversation_id: str,
    *,
    attempts: int = 40,
) -> str:
    """Click a workspace conversation row by persisted conversation id.

    Retries until the click actually registers. The Console conversation rail is
    still settling its layout for a beat after the rows first become queryable
    (the empty transcript recomposes into the multi-line setup card on the first
    guidance sync), so a single ``pilot.click`` fired the instant the row appears
    can land on a mid-reflow offset and miss without ever invoking the row
    handler. Mirror the click-until-effect pattern used by
    ``_click_console_workspace_conversation_for_session`` and re-click until the
    press is delivered (``pilot.click`` returns ``True``).
    """
    out_of_bounds: OutOfBounds | None = None
    for _ in range(attempts):
        row_widget = None
        for row in console.query(".console-workspace-conversation-row"):
            if getattr(row, "conversation_id", None) == conversation_id:
                row_widget = row
                break
        if row_widget is not None:
            await _scroll_console_rail_row_into_view(pilot, row_widget)
            row_id = str(row_widget.id)
            try:
                if await pilot.click(f"#{row_id}"):
                    return row_id
            except OutOfBounds as error:
                # A rebuild mid-retry can move the row again; retry rather
                # than abort, but keep the error for the failure message.
                out_of_bounds = error
            except NoMatches:
                # The rail rebuilt between the scroll and the click; the next
                # attempt re-queries. The loop still has to land a real click.
                pass
        try:
            tree = console.query_one("#console-workspace-tree", ConsoleWorkspaceTree)
        except NoMatches:
            tree = None
        if tree is not None:
            node = tree.conversation_nodes.get(conversation_id)
            if node is not None:
                # Enter activates the cursor row through _activate_node. The
                # cursor needs the node's line (set on the tree's next
                # rebuild) and focus, which lands later and which the Console
                # can take back; Enter sent before either resumed nothing
                # (TASK-47790). Post the same activation for this node.
                tree._activate_node(node)
                await pilot.pause()
                return str(tree.id)
        await pilot.pause(0.05)
    rows = [
        (
            getattr(row, "id", ""),
            getattr(row, "conversation_id", None),
            getattr(row, "region", None),
            _widget_text(row),
        )
        for row in console.query(".console-workspace-conversation-row")
    ]
    raise AssertionError(
        f"Workspace conversation row for {conversation_id!r} not clicked "
        f"(last out-of-bounds: {out_of_bounds!r}). Rows: {rows!r}"
    )


async def _click_console_workspace_conversation_for_row_key(
    console,
    pilot,
    row_key: str,
    *,
    attempts: int = 40,
) -> str:
    """Click a workspace conversation row by grouped browser row key."""
    for _ in range(attempts):
        for row in console.query(".console-workspace-conversation-row"):
            if getattr(row, "row_key", None) == row_key:
                await _scroll_console_rail_row_into_view(pilot, row)
                row_id = str(row.id)
                await pilot.click(f"#{row_id}")
                return row_id
        await pilot.pause(0.05)
    rows = [
        (
            getattr(row, "id", ""),
            getattr(row, "row_key", None),
            getattr(row, "conversation_id", None),
            _widget_text(row),
        )
        for row in console.query(".console-workspace-conversation-row")
    ]
    raise AssertionError(
        f"Workspace conversation row key {row_key!r} not found. Rows: {rows!r}"
    )


async def _wait_for_workspace_conversation_text(
    console,
    pilot,
    expected: str,
    *,
    selected: bool | None = None,
    attempts: int = 40,
) -> list[str]:
    """Wait for a rail row whose (wrap-normalized) label contains ``expected``.

    Returns the normalized label texts of every rail row. ``selected`` gates
    the match on the row's active state (the selected row class -- rows no
    longer carry a textual marker prefix).
    """
    for _ in range(attempts):
        rows = list(console.query(".console-workspace-conversation-row"))
        row_texts = [_normalized_row_text(row) for row in rows]
        for row in rows:
            if expected not in _row_match_text(row):
                continue
            if selected is None or _row_is_selected(row) == selected:
                return row_texts
        try:
            tree = console.query_one("#console-workspace-tree", ConsoleWorkspaceTree)
        except NoMatches:
            tree = None
        if tree is not None:
            tree_texts = [
                " ".join(node.label.plain.split())
                for node in tree.conversation_nodes.values()
            ]
            for node, text in zip(tree.conversation_nodes.values(), tree_texts):
                if expected not in text:
                    continue
                data = node.data
                if selected is None or bool(data and data.selected) == selected:
                    return [*row_texts, *tree_texts]
        await pilot.pause(0.05)
    raise AssertionError(
        f"Workspace conversation {expected!r} not found. "
        f"Rows: {_console_workspace_conversation_texts(console)!r}"
    )


async def _expand_console_workspace_tree(
    console,
    pilot,
    workspace_id: str,
    *,
    attempts: int = 40,
) -> ConsoleWorkspaceTree:
    """Expand one named workspace so its bounded conversation page loads."""

    tree = console.query_one("#console-workspace-tree", ConsoleWorkspaceTree)
    for _ in range(attempts):
        node = tree.workspace_nodes.get(workspace_id)
        if node is not None:
            if node.is_collapsed:
                node.expand()
                await pilot.pause()
            return tree
        await pilot.pause(0.05)
    raise AssertionError(f"Workspace tree node {workspace_id!r} not found")


async def _wait_for_console_rename_modal(host: ConsoleHarness, pilot):
    for _ in range(40):
        if (
            host.screen_stack
            and host.screen_stack[-1].query("#console-rename-session-modal")
            and host.screen_stack[-1].query("#console-rename-session-title")
        ):
            await pilot.pause()
            return host.screen_stack[-1]
        await pilot.pause(0.05)
    raise AssertionError("Console rename modal did not open")


async def _wait_for_console_screen(host: ConsoleHarness, console, pilot) -> None:
    for _ in range(40):
        if host.screen_stack and host.screen_stack[-1] is console:
            await pilot.pause()
            return
        await pilot.pause(0.05)
    raise AssertionError("Console modal did not dismiss")


async def _wait_for_workspace_switcher_modal(host: ConsoleHarness, pilot):
    for _ in range(40):
        if host.screen_stack and host.screen_stack[-1].query(
            "#console-workspace-switcher-modal"
        ):
            await pilot.pause()
            return host.screen_stack[-1]
        await pilot.pause(0.05)
    raise AssertionError("Console workspace switcher modal did not open")


#: How long _sync_console_control_bar_now keeps retrying a sync that defers.
_CONTROL_BAR_RENDER_TIMEOUT_S = 15.0


def _sync_under_config_locks(
    console: ChatScreen, deadline: float, rail_state: tuple[object, ...]
) -> bool | None:
    """Run one control-bar sync holding both config locks, waiting for them
    no later than ``deadline``.

    The locks are taken on the event-loop thread, in the order
    ``run_console_config_sync`` takes them, so a thread that keeps them must
    not stall the loop past the helper's bound.

    Returns:
        Whether the sync rendered, or None if the locks were not free in time.
    """
    taken = []
    try:
        for lock in (
            config_module._settings_rebuild_lock(),
            config_module._config_file_lock(),
        ):
            if not lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
                return None
            taken.append(lock)
        return bool(console._sync_console_control_bar(*rail_state))
    finally:
        for lock in reversed(taken):
            lock.release()


async def _sync_console_control_bar_now(console: ChatScreen, *rail_state: object) -> None:
    """Await the checked display owner, then render before the caller acts.

    Warming runs before either config lock so its real worker can acquire them.
    Holding both locks during the final sync retains the existing immediate
    render guarantee without racing a config rebuild (TASK-34415/34789).

    The sync renders from the proof the warm-up read, which is good for one
    second. A loop that resumes this helper later than that, after another
    display has started the next refresh, makes the sync defer instead
    (TASK-35660), and a late resume can leave the warm-up itself not current.
    So warm and sync again until the sync renders, and fail naming Send's
    state if it has not within the timeout. The timeout also bounds a warm-up
    that never settles and the wait for the config locks. A closing screen or
    a disposed runtime can never render, so that fails at once. A sync that
    defers on every attempt costs each caller the whole timeout before it
    fails.

    Args:
        console: The mounted ChatScreen to render.
        *rail_state: The optional pre-computed rail state the sync accepts.

    Raises:
        AssertionError: The owner is closing or disposed, or no sync rendered
            within ``_CONTROL_BAR_RENDER_TIMEOUT_S`` (the config locks
            included).
    """
    from tldw_chatbook.UI.Console_Modules.console_spend_projection import (
        ConsoleReadinessConfigProjection,
        _readiness_runtime,
    )

    deadline = time.monotonic() + _CONTROL_BAR_RENDER_TIMEOUT_S
    attempts = 0
    while True:
        attempts += 1
        # Resolved each attempt, so the warm-up is on the projection the sync reads.
        projection = ConsoleReadinessConfigProjection.for_screen(console)
        # asyncio.timeout, not wait_for: the warm-up stays in this task.
        warm_bound = asyncio.timeout(max(0.0, deadline - time.monotonic()))
        try:
            async with warm_bound:
                # A mount read may still belong to the pre-selection settings revision.
                current = await projection.warm()
        except TimeoutError:
            if not warm_bound.expired():
                raise
            last = "the readiness warm-up did not settle"
            break
        if not current:
            # The same two refusals warm() makes before it reads anything.
            assert not getattr(console, "_closing", False), "the Console is closing"
            assert not getattr(
                _readiness_runtime(console), "_disposed", False
            ), "the Console runtime is disposed"
            last = "the readiness warm-up was not current"
        else:
            rendered = _sync_under_config_locks(console, deadline, rail_state)
            if rendered is None:
                last = "another thread held the config locks"
                break
            if rendered:
                return
            last = "the control-bar sync deferred"
        if time.monotonic() >= deadline:
            break
        await asyncio.sleep(0.05)
        # Checked again: a warm-up started with no time left would time out at
        # once and be named instead of the refusal that used the bound up.
        if time.monotonic() >= deadline:
            break
    try:
        send = console.query_one("#console-send-message", Button)
        state = f"Send disabled={send.disabled} tooltip={send.tooltip!r}"
    except (AttributeError, NoMatches):
        state = "Send is not mounted"
    raise AssertionError(
        f"The Console control bar did not render within {_CONTROL_BAR_RENDER_TIMEOUT_S} s "
        f"({attempts} attempts; last: {last}). {state}"
    )


async def _select_llamacpp_console(console: ChatScreen) -> None:
    """Select the native llama.cpp path after mounted controls initialize.

    ``_console_control_provider``/``_console_control_model`` mirror the
    legacy compact-provider bar into Console's *display* labels only (see
    ``on_console_compact_provider_changed``'s docstring) -- they do not
    reach the active session's settings, which were already snapshotted
    when the screen mounted its first session (before this helper ever
    runs). Without also pushing the selection through
    ``_replace_active_console_session_settings`` (the same call the real
    Console Settings modal apply path and ``adopt_detected_local_server``
    use), the already-existing session stays on its mount-time default
    provider and every send this helper is meant to unblock stays gated
    behind the first-run setup modal.

    Args:
        console: The ChatScreen instance to configure with llama.cpp provider
            settings. Session settings are updated to route sends through the
            configured llama.cpp endpoint.
    """
    app_config = console.app_instance.app_config
    api_settings = app_config.setdefault("api_settings", {})
    llama_settings = api_settings.setdefault("llama_cpp", {})
    llama_settings.setdefault("api_url", "http://127.0.0.1:9099/v1")
    llama_settings.setdefault("model", "test-model")
    console._console_control_provider = "llama_cpp"
    console._console_control_model = "test-model"
    settings = console._session._ensure_active_console_session_settings()
    console._session._replace_active_console_session_settings(
        replace(
            settings,
            provider="llama_cpp",
            model="test-model",
            base_url=None,
            source="user",
        )
    )
    # Callers load a draft and press Send next: a deferred sync would leave
    # Send in its mount-time disabled state and make that press a no-op.
    await _sync_console_control_bar_now(console)


class _HoldingStreamGateway(_ReadyResolutionGateway):
    """Resolves ready immediately, then holds the stream open emitting NOTHING
    until released — so the only thing that can surface the user's own message
    in the transcript is an acceptance-time echo, never streamed content."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def stream_chat(self, resolution, messages, **kwargs):
        self.started.set()
        await self.release.wait()
        if False:  # pragma: no cover - async generator that yields no chunks
            yield ""


def _assert_recovery_stages_a_return_to(app, message, session_id: str) -> None:
    """TASK-33008.1: the recovery's route to Settings carries the way back."""
    assert message.screen_name == "settings"
    assert message.screen_context == {
        "category": SettingsCategoryId.PROVIDERS_MODELS.value,
        "provider": "huggingface",
        "model": "meta-llama/test-model",
        "field": "api_key",
        "return_revision": 1,
        "session_id": session_id,
    }
    claim = app.pending_handoffs.claim(HandoffChannel.CONVERSATION_SETTINGS_RETURN)
    assert claim is not None and claim.revision == 1
    # The handoff names the chat and nothing else: no key, endpoint or prompt.
    assert claim.value == ConsoleProviderReturnIntent(session_id)


def _assert_selector_hidden_or_absent(console, selector: str) -> None:
    """Assert a selector is either absent or mounted but not displayed."""
    for widget in console.query(selector):
        assert not widget.display, f"{selector} unexpectedly displayed"


class _CharacterHandoffStore(ConsoleChatStore):
    """Capture character-session identity at greeting persistence time.

    task-14920: this used to be a hand-rolled stub that implemented only
    ``create_session`` and ``append_message``. When TASK a6cc05d8b ("seed
    dynamic character chat templates") moved the greeting seam from
    ``store.append_message(...)`` to ``store.seed_character_roleplay(...)``,
    the stub silently lost the method -- and the handoff wraps the seed call
    in ``except Exception``, so the resulting ``AttributeError`` was swallowed
    and four tests observed "no greeting was ever appended" instead of a
    broken double. Subclassing the real ``ConsoleChatStore`` (persistence
    ``None`` = in-memory only) keeps the greeting rendering and the
    identity-at-append capture pinned to production behaviour rather than to
    a hand-copied imitation of it, so the next seam move fails loudly here.
    """

    def __init__(self) -> None:
        super().__init__()
        self.create_kwargs: dict | None = None
        self.session: ConsoleChatSession | None = None
        self.messages: list[dict] = []
        self.identity_at_append: dict | None = None

    def create_session(self, **kwargs):
        self.create_kwargs = dict(kwargs)
        self.session = super().create_session(**kwargs)
        return self.session

    def append_message(self, session_id, *, role, content, persist=False, **kwargs):
        assert self.session is not None
        self.identity_at_append = {
            "runtime_backend": self.session.runtime_backend,
            "assistant_kind": self.session.assistant_kind,
            "assistant_id": self.session.assistant_id,
            "assistant_authority_id": self.session.assistant_authority_id,
            "character_id": self.session.character_id,
            "character_ref": self.session.character_ref(),
        }
        self.messages.append(
            {
                "session_id": session_id,
                "role": role,
                "content": content,
                "persist": persist,
            }
        )
        return super().append_message(
            session_id,
            role=role,
            content=content,
            persist=persist,
            **kwargs,
        )


def _character_start_handoff(
    *,
    runtime_backend: str = "local",
    selected_kind: str = "character",
    source: str = "personas",
    active_server_profile_id: str | None = None,
    character_id: object = "7",
) -> ChatHandoffPayload:
    return ChatHandoffPayload(
        source=source,
        item_type=f"{selected_kind}-card",
        title="Elara",
        body="Character summary",
        runtime_backend=runtime_backend,
        source_owner=runtime_backend,
        source_selector_state=runtime_backend,
        active_server_profile_id=active_server_profile_id,
        metadata={
            "intent": "start_chat",
            "selected_kind": selected_kind,
            "selected_record_id": character_id,
            "selected_name": "Elara",
            "selected_target_id": (f"{runtime_backend}:{selected_kind}:{character_id}"),
            "backend": runtime_backend,
        },
    )


def _persona_start_handoff(
    *,
    runtime_backend: str = "local",
    active_server_profile_id: str | None = None,
    persona_id: object = "local-persona-abc",
) -> ChatHandoffPayload:
    return ChatHandoffPayload(
        source="personas",
        item_type="persona-card",
        title="Archivist",
        body="Persona summary",
        runtime_backend=runtime_backend,
        source_owner=runtime_backend,
        source_selector_state=runtime_backend,
        active_server_profile_id=active_server_profile_id,
        metadata={
            "intent": "start_chat",
            "selected_kind": "persona",
            "selected_record_id": persona_id,
            "selected_name": "Archivist",
            "selected_target_id": f"{runtime_backend}:persona:{persona_id}",
            "backend": runtime_backend,
        },
    )


def _character_card() -> dict:
    return {
        "id": 7,
        "name": "Elara",
        "first_message": "Hello {{user}}, I am {{char}}.",
        "system_prompt": "Stay curious.",
    }


def _persona_profile() -> dict:
    return {
        "id": "local-persona-abc",
        "name": "Archivist",
        "system_prompt": "Guide {{user}} as {{persona}}.",
    }


_DEFAULT_HANDOFF_VALUE = object()


def _character_handoff_runtime(
    *,
    active_server_id: str | None = None,
    local_authority: str | None = "local-authority",
    card=_DEFAULT_HANDOFF_VALUE,
    server_authority: object = "server-user-v1:" + ("a" * 64),
) -> SimpleNamespace:
    """Build a source-aware handoff runtime with inspectable boundaries."""
    scoped_card = _character_card() if card is _DEFAULT_HANDOFF_VALUE else card
    db = SimpleNamespace(
        get_local_authority_id=Mock(return_value=local_authority),
        # A usable legacy card makes forbidden fallback observable: if the
        # scoped lookup misses and production consults this seam, the test
        # would incorrectly create a session instead of failing closed.
        get_character_card_by_id=Mock(return_value=_character_card()),
    )
    scope_service = SimpleNamespace(
        get_character=AsyncMock(return_value=scoped_card),
    )
    resolver = AsyncMock(return_value=server_authority)
    initial_capture = SimpleNamespace(account="A")
    authority_context_state = {"current": initial_capture}
    capture_context = Mock(
        side_effect=lambda *, expected_server_id: authority_context_state["current"]
    )
    capture_is_current = Mock(
        side_effect=lambda capture: capture is authority_context_state["current"]
    )
    resolve_captures: list[object | None] = []

    async def resolve_character_authority_id(
        *,
        expected_server_id: str,
        context_capture: object | None = None,
    ):
        resolve_captures.append(context_capture)
        return await resolver(expected_server_id=expected_server_id)

    app = SimpleNamespace(
        app_config={},
        active_server_id=active_server_id,
        chachanotes_db=db,
        character_persona_scope_service=scope_service,
        server_context_provider=SimpleNamespace(
            capture_character_authority_context=capture_context,
            is_character_authority_context_current=capture_is_current,
            resolve_character_authority_id=resolve_character_authority_id,
        ),
    )
    return SimpleNamespace(
        app=app,
        db=db,
        scope_service=scope_service,
        resolver=resolver,
        initial_capture=initial_capture,
        authority_context_state=authority_context_state,
        capture_context=capture_context,
        capture_is_current=capture_is_current,
        resolve_captures=resolve_captures,
    )


def _persona_handoff_runtime(
    *,
    active_server_id: str | None = None,
    profile=_DEFAULT_HANDOFF_VALUE,
) -> SimpleNamespace:
    """Persona mirror of `_character_handoff_runtime` with sentinel seams."""
    scoped_profile = (
        _persona_profile() if profile is _DEFAULT_HANDOFF_VALUE else profile
    )
    scope_service = SimpleNamespace(
        get_persona_profile=AsyncMock(return_value=scoped_profile),
        # The persona flow must never touch the character fetch seam.
        get_character=AsyncMock(side_effect=AssertionError("character seam touched")),
    )
    db = SimpleNamespace(
        # Personas are authority-free: no local authority lookup either.
        get_local_authority_id=Mock(return_value="local-authority"),
    )
    initial_capture = SimpleNamespace(account="A")
    authority_context_state = {"current": initial_capture}
    capture_context = Mock(
        side_effect=lambda *, expected_server_id: authority_context_state["current"]
    )
    capture_is_current = Mock(
        side_effect=lambda capture: capture is authority_context_state["current"]
    )
    resolver = AsyncMock(
        side_effect=AssertionError("persona flow must not resolve authority")
    )
    app = SimpleNamespace(
        app_config={},
        active_server_id=active_server_id,
        chachanotes_db=db,
        character_persona_scope_service=scope_service,
        server_context_provider=SimpleNamespace(
            capture_character_authority_context=capture_context,
            is_character_authority_context_current=capture_is_current,
            resolve_character_authority_id=resolver,
        ),
    )
    return SimpleNamespace(
        app=app,
        db=db,
        scope_service=scope_service,
        resolver=resolver,
        authority_context_state=authority_context_state,
    )


def _handoff_chat_screen(monkeypatch, app, store: _CharacterHandoffStore) -> ChatScreen:
    # Patch before constructing: `build_console_controllers` reads the chat
    # store during `ChatScreen.__init__` (f8e1f930da), and the real one needs
    # a full ChaChaNotes DB that this runtime's stub does not have.
    monkeypatch.setattr(
        ChatScreen,
        "_ensure_console_chat_store",
        lambda self: store,
    )
    monkeypatch.setattr(
        ConsoleSessionController,
        "_default_console_session_settings",
        lambda self: ConsoleSessionSettings(
            provider="anthropic",
            model="claude-3-haiku",
        ),
    )
    monkeypatch.setattr(
        ChatScreen,
        "_sync_native_console_chat_ui",
        AsyncMock(),
    )
    monkeypatch.setattr(
        ChatScreen,
        "_focus_console_composer_if_needed",
        lambda self, **kwargs: None,
    )
    return ChatScreen(app)


async def _run_character_handoff(monkeypatch, runtime, payload):
    store = _CharacterHandoffStore()
    screen = _handoff_chat_screen(monkeypatch, runtime.app, store)
    started = await screen._session._start_character_console_session(payload)
    return started, store


def _install_console_save_service_fakes(app) -> None:
    """Give the test app callable handles for every Save-as destination."""
    app.notes_scope_service = SimpleNamespace(
        save_note=AsyncMock(return_value={"id": "note-1"})
    )
    app.media_db = SimpleNamespace(
        add_media_with_keywords=Mock(return_value=(7, "media-uuid-7", "Media added."))
    )
    app.prompts_db = SimpleNamespace(
        add_prompt=Mock(return_value=(5, "prompt-uuid-5", "Prompt added."))
    )
    app.local_chatbook_service = SimpleNamespace(
        create_chatbook=AsyncMock(return_value={"id": "1", "chatbook_id": 1})
    )


async def _open_save_as_modal_for_message(host, pilot, console, role, content):
    """Append one message, select it, and open its Save as modal."""
    store = console._ensure_console_chat_store()
    session = store.ensure_session()
    message = store.append_message(session.id, role=role, content=content)
    await console._sync_native_console_chat_ui()

    transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
    await _select_when_ingested(pilot, transcript, message.id)
    await console._sync_native_console_chat_ui()
    await _wait_for_selector(
        console, pilot, f"#console-message-action-more-{message.id}"
    )

    await _choose_message_more_action(console, pilot, message.id, "save-as")
    await _wait_for_modal(host, pilot, "#console-save-as-modal")
    return message, host.screen_stack[-1]


def _configure_grouped_browser_workspaces(app):
    app.app_config.setdefault("console", {}).setdefault("conversation_browser", {})[
        "collapsed_groups"
    ] = {}
    service = app.workspace_registry_service
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.create_workspace(workspace_id="ws-b", name="Workspace B")
    service.set_active_workspace("ws-a")
    return service


# TASK-20937.6 retired the mounted tests that projected named-workspace rows,
# Starred duplicates, and disclosure groups through the flat Conversations
# browser. The approved owners now have focused mounted coverage in
# test_console_workspace_{tree,controller,lifecycle}.py, while this file keeps
# the still-valid end-to-end native chat and Default/unassigned browser flows.


class _InputChangedEvent:
    def __init__(self, value: str) -> None:
        self.value = value

    def stop(self) -> None:
        return None


async def _set_console_conversation_browser_search(console, pilot, query: str) -> None:
    search = console.query_one("#console-workspace-conversation-search", Input)
    search.value = query
    console.on_console_workspace_conversation_search_changed(_InputChangedEvent(query))
    await pilot.pause(0.3)


def _resume_generation_variant_meta(seed: int) -> GenerationVariantMeta:
    return GenerationVariantMeta(
        prompt="a red dragon",
        negative_prompt="",
        backend="swarmui",
        model=None,
        seed=seed,
        style=None,
        params={},
    )


def _console_snapshot_with_sessions(screen: ChatScreen) -> dict | None:
    """The screen-state payload as it looked BEFORE task-15860 Task 3.

    Console message state stopped travelling through `ScreenStateStore`
    when the app-owned `ConsoleRuntime`'s store became the single source of
    truth for history: `_serialize_native_console_state` no longer emits
    `sessions`/`messages_by_session`/`active_session_id`, and
    `_restore_native_console_state` no longer calls
    `ConsoleChatStore.restore_state`.

    The per-session and per-message (de)serializers themselves are still
    live code with no production caller (retirement tracked as task-16520),
    and the tests below are about THEIR shape -- legacy-payload tolerance,
    character-provenance narrowing, byte-free message projection. So the
    round trip they need is spelled out here, next to them, instead of
    borrowed from a production method that no longer performs it.

    Returns:
        The live view-state payload with the retired session/message keys
        added back, or ``None`` when the screen has no sessions (the same
        condition the production serializer returns ``None`` for).
    """
    payload = screen._serialize_native_console_state()
    if payload is None:
        return None
    store = screen._console_chat_store
    payload["active_session_id"] = store.active_session_id
    payload["sessions"] = [
        screen._session._console_session_to_state(session)
        for session in store.sessions()
    ]
    payload["messages_by_session"] = {
        session.id: [
            ChatScreen._serialize_console_message(message)
            for message in store.messages_for_session(session.id)
        ]
        for session in store.sessions()
    }
    return payload


def _restore_console_snapshot_with_sessions(screen: ChatScreen, payload) -> None:
    """The mirror of `_console_snapshot_with_sessions` -- see its docstring.

    Reproduces the retired half of `_restore_native_console_state` in the
    same order it ran (rehydrate, `store.restore_state`, hydrate generation
    metadata) and then hands the payload to the LIVE method for the view
    state it still owns.
    """
    if not isinstance(payload, dict):
        screen._restore_native_console_state(payload)
        return
    raw_sessions = payload.get("sessions")
    if isinstance(raw_sessions, list) and raw_sessions:
        store = screen._ensure_console_chat_store()
        raw_messages = payload.get("messages_by_session")
        messages_by_session = raw_messages if isinstance(raw_messages, dict) else {}
        restored_sessions = []
        restored_messages: dict[str, list] = {}
        for raw_session in raw_sessions:
            if not isinstance(raw_session, dict):
                continue
            session = screen._session._console_session_from_state(raw_session)
            restored_sessions.append(session)
            restored_messages[session.id] = []
            raw_list = messages_by_session.get(session.id, [])
            if not isinstance(raw_list, list):
                continue
            for raw_message in raw_list:
                message = ChatScreen._restore_console_message(raw_message)
                if message is None:
                    continue
                screen._rehydrate_console_message_image(message)
                restored_messages[session.id].append(message)
        screen._rehydrate_console_message_attachments(
            [message for messages in restored_messages.values() for message in messages]
        )
        active_session_id = payload.get("active_session_id")
        store.restore_state(
            sessions=restored_sessions,
            messages_by_session=restored_messages,
            active_session_id=(
                str(active_session_id) if active_session_id is not None else ""
            ),
        )
        screen._rehydrate_console_message_generation_metadata(store, restored_messages)
    screen._restore_native_console_state(payload)


def _bare_console_screen(store: ConsoleChatStore) -> ChatScreen:
    """Build a native-console screen shell for direct serialize/restore calls.

    Bypasses ``ChatScreen.__init__`` (which requires a mounted Textual app)
    while still resolving the class's inherited serialize/restore helpers
    normally, so ``_serialize_native_console_state`` /
    ``_restore_native_console_state`` can be exercised as plain, fast
    unit-level round trips instead of a full pilot-driven screen.

    Args:
        store: The ConsoleChatStore instance to attach to the screen for
            state serialization and restoration testing.

    Returns:
        ChatScreen: A bare ChatScreen instance with minimal initialization,
            suitable for unit-level serialize/restore round-trip testing.
    """
    screen = ChatScreen.__new__(ChatScreen)
    screen._console_runtime_ref = ConsoleRuntime(None)
    screen._retrieval = SimpleNamespace(_capture_console_staged_rag=Mock())
    screen._skill = SimpleNamespace(
        _set_console_pending_skill_install=Mock(),
        _set_console_pending_skill_script=Mock(),
    )
    screen._console_chat_store = store
    # A bare, uninitialized `ConsoleSessionController` -- `__init__` was
    # never run, so every OTHER dependency is unset by default. Only the
    # two chat-store accessors are wired (reading back `screen._console_
    # chat_store`, which several tests using this helper reassign later):
    # `_console_session_to_state`/`_console_session_from_state` (this
    # helper's original whole point) tolerate a missing accessor via their
    # own `getattr`/staticmethod shape, but sibling staying methods this
    # file also drives through a bare screen (e.g. `_current_console_rail_
    # character_id` -> `_active_native_console_session`) read `self.
    # _console_chat_store` directly, with no such tolerance.
    screen._session = ConsoleSessionController.__new__(ConsoleSessionController)
    screen._session._chat_store_accessor = lambda: screen._console_chat_store
    screen._session._current_chat_store_accessor = lambda: screen._console_chat_store
    screen._character = ConsoleCharacterController.__new__(ConsoleCharacterController)
    screen._character._active_native_session_accessor = lambda: (
        screen._session._active_native_console_session()
    )
    # The screen attribute is a property over the session controller
    # (4de93c10dd), whose setter reads the controller's value first.
    screen._session._console_visible_draft_session_id = None
    screen._console_composer_or_none = lambda: None
    screen._task_resume_state = TaskResumeState()
    # `_rehydrate_console_message_image`/`_attachments` read `self.
    # app_instance.chachanotes_db` (best-effort; both tolerate `None`).
    screen.app_instance = SimpleNamespace(
        notify=lambda *a, **k: None, chachanotes_db=None
    )
    stub_image_controller(
        screen,
        context="test_console_native_chat_flow._bare_console_screen",
        ensure_console_image_view=lambda: screen._ensure_console_image_view(),
        recent_console_image_messages=(
            lambda messages: screen._recent_console_image_messages(messages)
        ),
        console_image_default_mode=lambda: screen._console_image_default_mode,
        console_generation_browse=lambda: screen._console_generation_browse(),
        sync_native_console_chat_ui=lambda: screen._sync_native_console_chat_ui(),
        ensure_console_chat_store=lambda: screen._ensure_console_chat_store(),
        build_console_provider_selection=(
            lambda: screen._build_console_provider_selection()
        ),
        ensure_console_provider_gateway=(
            lambda: screen._ensure_console_provider_gateway()
        ),
        console_image_preparing=(
            lambda: getattr(screen, "_console_image_preparing", None)
        ),
        current_console_chat_store=lambda: screen._console_chat_store,
        console_composer_or_none=lambda: screen._console_composer_or_none(),
        console_visible_draft_session_id=(
            lambda: screen._console_visible_draft_session_id
        ),
        append_native_console_system_message=(
            lambda *args, **kwargs: screen._append_native_console_system_message(
                *args, **kwargs
            )
        ),
        request_console_control_bar_sync=(
            lambda: screen._request_console_control_bar_sync()
        ),
        default_console_session_settings=(
            lambda: screen._session._default_console_session_settings()
        ),
        clear_console_composer_draft=(lambda: screen._clear_console_composer_draft()),
    )

    # `_restore_native_console_state`'s message-rehydration calls
    # (`_rehydrate_console_message_image`/`_attachments`/`_generation_
    # metadata`) and several tests using this helper directly
    # (`_save_console_message_image`, `_console_save_as_destinations`,
    # `_save_console_message_as_chatbook`) moved to `ConsoleMessageController`
    # (wave-3 console decomposition, task 1). `screen._message` is built
    # the same bare-`__new__` way `screen._session` already is above, with
    # every constructor callable wired for real -- unlike `_bare_generation_
    # screen` in `Tests/Chat/test_console_generation_actions.py`, this
    # helper's callers span enough of the cluster (serialize/restore,
    # save-as, save-image) that stubbing the "unreached" ones would just
    # move the maintenance burden, not reduce it.
    screen._message = ConsoleMessageController(
        screen,
        app_instance=screen.app_instance,
        chat_store_accessor=lambda: screen._console_chat_store,
        current_chat_store_accessor=lambda: screen._console_chat_store,
        ensure_console_chat_controller=lambda: screen._ensure_console_chat_controller(),
        current_chat_controller_accessor=lambda: getattr(
            screen, "_console_chat_controller", None
        ),
        generation_refusal_copy=lambda controller, session_id: (
            controller.send_refusal_copy(session_id)
            or screen._console_provider_blocker_copy()
        ),
        sync_native_console_chat_ui=lambda: screen._sync_native_console_chat_ui(),
        active_session_is_ephemeral=(
            lambda: screen._session._console_active_session_is_ephemeral()
        ),
        active_native_console_session=(
            lambda: screen._session._active_native_console_session()
        ),
        current_console_conversation_id=(
            lambda: screen._session._current_console_conversation_id()
        ),
        active_console_provider_model_display=(
            lambda: screen._active_console_provider_model_display()
        ),
        console_initial_session_title_for_workspace=lambda workspace_id: "",
        console_change_review_run_id=lambda store, message_id: None,
        open_change_review=lambda run_id: None,
        start_console_transcript_sync_timer=lambda: None,
        clear_native_console_message_selection=lambda: None,
        regenerate_console_generation_variant=(
            lambda message_id: screen._image._regenerate_console_generation_variant(
                message_id
            )
        ),
        select_console_generation_variant=(
            lambda message, direction: screen._image._select_console_generation_variant(
                message, direction=direction
            )
        ),
        keep_console_generation_variant=(
            lambda message: screen._image._keep_console_generation_variant(message)
        ),
        handle_console_toggle_image_view=(
            lambda message_id: screen._image._handle_console_toggle_image_view(
                message_id
            )
        ),
        invalidate_console_persisted_rows_cache=lambda: None,
    )
    return screen


def _staged_image_attachment():

    return PendingAttachment(
        file_path="/tmp/photo.png",
        display_name="photo.png",
        file_type="image",
        insert_mode="attachment",
        data=b"\x89PNG-bytes",
        mime_type="image/png",
        original_size=11,
        processed_size=11,
    )


# ---------------------------------------------------------------------------
# FB-07 (TASK-2154.17): success confirmations for save/retry/settings actions.
# ---------------------------------------------------------------------------


def _capture_notify_severities(app) -> list[tuple[str, str]]:
    """Replace app.notify with a (message, severity) capture list."""
    notifications: list[tuple[str, str]] = []
    app.notify = lambda message, **kwargs: notifications.append(
        (str(message), str(kwargs.get("severity", "information")))
    )
    return notifications
